"""Translate OpenCode 2's typed session records into the shared message model."""
from __future__ import annotations

from copy import deepcopy
import math
import re
from typing import Any

from ..tool_failure import tool_call_failed


FOREGROUND_SUBAGENT_JOIN = "opencode_v2_foreground_subagent"
FOREGROUND_SUBAGENT_RESUME = "opencode_v2_foreground_subagent_resume"
FOREGROUND_SUBAGENT_RECEIPTS = frozenset({FOREGROUND_SUBAGENT_JOIN, FOREGROUND_SUBAGENT_RESUME})
_FOREGROUND_VERSION = re.compile(r"2\.(?:1|2)\.[0-9]+")
_PARENT_SCOPE = "_opencode_v2_native_parent"


def _dict(value: object) -> dict:
    return value if isinstance(value, dict) else {}


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _error(value: object) -> str:
    return _text(_dict(value).get("message")) or _text(value)


def _is_step_interruption(value: object) -> bool:
    """The native runner's exact control-flow marker, not a provider abort.

    OpenCode's SessionStep uses this pair for runtime interruption or declined
    interactions. Extra status/response evidence, generic AbortError names,
    and other messages may describe real failures and must remain warnings.
    """
    return isinstance(value, dict) and value == {"type": "aborted", "message": "Step interrupted"}


def _tokens(value: dict) -> dict:
    tokens = deepcopy(value)
    cache = _dict(tokens.get("cache"))
    values = [tokens.get("input"), tokens.get("output"), tokens.get("reasoning"),
              cache.get("read"), cache.get("write")]
    # OpenCode 2's TokenUsage.total explicitly sums all five components.
    try:
        usable = all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values)
    except OverflowError:
        usable = False
    if usable:
        tokens["total"] = sum(values)
    return tokens


def _identifier(value: object) -> str:
    return value if isinstance(value, str) and 0 < len(value) <= 4096 and value.strip() == value else ""


def native_subagent_resume_requested(metadata: object) -> bool:
    """Find a native continuation input independently of its result."""
    native = _dict(_dict(metadata).get("opencode_v2_tool"))
    inputs = _dict(_dict(native.get("state")).get("input"))
    return (native.get("type") == "tool" and native.get("name") == "subagent"
            and "sessionID" in inputs and inputs["sessionID"] != "")


def _foreground_subagent_target(part: dict, *, resume: bool = False) -> str:
    """A successful foreground result from the released 2.1/2.2 tool."""
    if part.get("type") != "tool" or part.get("name") != "subagent" or not _identifier(part.get("id")):
        return ""
    state = _dict(part.get("state"))
    inputs = state.get("input")
    metadata = _dict(state.get("metadata"))
    if (state.get("status") != "completed" or state.get("error") or metadata.get("status") != "completed"
            or metadata.get("error") is True or metadata.get("timeout") is True or not isinstance(inputs, dict)):
        return ""
    if "background" in inputs and inputs["background"] is not False:
        return ""
    content = state.get("content")
    if not isinstance(content, list) or not any(
        isinstance(item, dict) and item.get("type") == "text"
        and isinstance(item.get("text"), str) and item["text"].strip() for item in content
    ):
        return ""
    target = _identifier(metadata.get("sessionID"))
    if not target or any(metadata[key] != target for key in ("sessionId", "session_id") if key in metadata):
        return ""
    if resume:
        return target if inputs.get("sessionID") == target else ""
    return target if "sessionID" not in inputs else ""


def foreground_subagent_target(call: dict, *, resume: bool = False) -> str:
    """Recheck the retained native result before interpreting a saved receipt."""
    metadata = _dict(call.get("metadata"))
    native = _dict(metadata.get("opencode_v2_tool"))
    basis = FOREGROUND_SUBAGENT_RESUME if resume else FOREGROUND_SUBAGENT_JOIN
    if (metadata.get(basis) is not True or call.get("tool_name") != "subagent"
            or call.get("tool_id") != native.get("id") or call.get("status") != "completed" or tool_call_failed(call)
            or metadata.get("error") is True or metadata.get("timeout") is True):
        return ""
    target = _foreground_subagent_target(native, resume=resume)
    inputs = call.get("input")
    if (not target or not isinstance(inputs, dict) or inputs.get("background", False) is not False
            or metadata.get("status", "completed") != "completed"
            or any(metadata[key] != target for key in ("sessionID", "sessionId", "session_id") if key in metadata)):
        return ""
    if resume:
        return target if inputs.get("sessionID") == target else ""
    return target if "sessionID" not in inputs else ""


def _content(part: dict, message_id: str, position: int, *, raw_index: int,
             foreground_profile: bool = False) -> dict:
    result = deepcopy(part)
    kind = part.get("type")
    if kind == "reasoning":
        time = _dict(part.get("time"))
        result["time"] = {"start": time.get("created"), "end": time.get("completed")}
    if kind != "tool":
        return result
    result["id"] = f"{message_id}:tool:{position}"
    result["callID"] = _text(part.get("id")) or _text(part.get("callID"))
    # Native v2 records name the tool as ``name``; desktop flat exports use ``tool``.
    result["tool"] = _text(part.get("name")) or _text(part.get("tool")) or "?"
    state = deepcopy(_dict(part.get("state")))
    time = _dict(part.get("time"))
    state["time"] = {"start": time.get("ran", time.get("created")), "end": time.get("completed")}
    content = state.get("content")
    if isinstance(content, list):
        state["output"] = "\n".join(_text(item.get("text")) for item in content
                                      if isinstance(item, dict) and item.get("type") == "text")
    if "error" in state:
        state["error"] = _error(state["error"])
    metadata = state.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
        state["metadata"] = metadata
    # A native tool invocation can complete while its result reports failure.
    # Only literal booleans carry this meaning; preserve the original evidence.
    if metadata.get("error") is True or metadata.get("timeout") is True:
        state["status"] = "error"
        if not state.get("error"):
            state["error"] = "Tool timed out" if metadata.get("timeout") is True else "Tool reported an error"
    if _text(state.get("status")) in {"streaming", "running"}:
        metadata["_outcome_observed"] = False
    from ..native_evidence import capture_tool_fields, field_evidence

    native_state = _dict(part.get("state"))
    source_call = {key: native_state[key] for key in ("input", "output", "status", "error") if key in native_state}
    if isinstance(native_state.get("content"), list):
        source_call["output"] = native_state["content"]
    if "ran" in time:
        source_call["time_start"] = time["ran"]
    if "completed" in time:
        source_call["time_end"] = time["completed"]
    fields = capture_tool_fields(source_call, format_id="opencode_v2")
    if "content" in native_state and not isinstance(native_state["content"], list) and "output" not in native_state:
        fields["tool_outputs"] = field_evidence(
            "unavailable", basis="opencode_tool_content_mapping", reason="unsupported_non_list_content",
        )
    if isinstance(content, list):
        fields["tool_outputs"] = field_evidence(
            "derived" if all(isinstance(item, dict) and item.get("type") == "text"
                             and isinstance(item.get("text"), str) for item in content) else "partial",
            basis="opencode_tool_text_content_projection",
            reason=None if all(isinstance(item, dict) and item.get("type") == "text" for item in content)
            else "non_text_content_not_in_text_output",
        )
    if metadata.get("error") is True or metadata.get("timeout") is True:
        fields["tool_outcomes"] = field_evidence("derived", basis="recorded_tool_error_metadata")
    ref = {"raw_index": raw_index, "part_index": position,
           "json_pointer": f"/messages/{raw_index}/content/{position}"}
    for evidence in fields.values():
        evidence["source_refs"] = [dict(ref)]
    metadata["field_evidence"] = fields
    metadata["opencode_v2_tool"] = deepcopy(part)
    metadata.pop(FOREGROUND_SUBAGENT_JOIN, None)
    metadata.pop(FOREGROUND_SUBAGENT_RESUME, None)
    if foreground_profile and _foreground_subagent_target(part):
        metadata[FOREGROUND_SUBAGENT_JOIN] = True
    elif foreground_profile and _foreground_subagent_target(part, resume=True):
        metadata[FOREGROUND_SUBAGENT_RESUME] = True
    result["state"] = state
    return result


def _uses_native_opencode_records(records: list, info: dict) -> bool:
    """Choose native v2 for typed records unless desktop fields identify them.

    A failed or short native turn may have no version, tools or streaming
    timestamp. Keep the existing native interpretation when fields overlap.
    """
    version = _text(info.get("version"))
    if version.startswith("2."):
        return True
    desktop = version.startswith("1.")
    for message in records:
        if not isinstance(message, dict) or isinstance(message.get("info"), dict):
            continue
        kind = _text(message.get("type"))
        if kind in {"shell", "synthetic", "skill"}:
            return True
        if any(key in message for key in ("isSubAgent", "parentSessionID", "sessionDepth")):
            return True
        if isinstance(message.get("snapshot"), dict) or _error(message.get("error")):
            return True
        if kind == "user" and isinstance(message.get("files"), list):
            return True
        if kind == "idle" and message.get("outcome") in ("failed", "interrupted"):
            return True
        if kind == "compaction" and "status" in message:
            return True
        if "streamed" in _dict(message.get("time")):
            return True
        metadata = _dict(message.get("metadata"))
        if kind == "user" and ("agent" in metadata or "model" in metadata):
            desktop = True
        content = message.get("content")
        if kind == "assistant" and (isinstance(content, str) or isinstance(message.get("text"), str)):
            desktop = True
        for part in content if isinstance(content, list) else []:
            if not isinstance(part, dict) or part.get("type") != "tool":
                continue
            if "name" in part:
                return True
            if "tool" in part:
                desktop = True
    return not desktop


def normalize_opencode_v2(raw: dict, *, capture_charges: bool = False) -> dict:
    """Normalize only native v2 records; retain the original capture as evidence.

    Lifecycle markers are preserved in raw data, rather than invented as
    conversation turns. Usage is kept per request, never copied from the
    cumulative session token counters.
    """
    records = raw.get("messages")
    if not isinstance(records, list) or not any(isinstance(m, dict) and "info" not in m
                                               and isinstance(m.get("type"), str) for m in records):
        return raw
    root_info = _dict(raw.get("info"))
    if not _uses_native_opencode_records(records, root_info):
        return raw
    raw["_opencode_v2_messages"] = deepcopy(records)
    root_id = _text(root_info.get("id"))
    versions = {root_id: {_text(root_info.get("version"))}}
    manifest = raw.get("session_manifest")
    for member in manifest if isinstance(manifest, list) else ():
        info = _dict(_dict(member).get("info"))
        if session := _identifier(info.get("id")):
            versions.setdefault(session, set()).add(_text(info.get("version")))
    root_info.setdefault("directory", _dict(root_info.get("location")).get("directory", ""))
    messages: list[dict[str, Any]] = []
    errors: list[str] = []
    warning_errors: list[str] = []
    terminal_error: str | None = None
    control_count = 0
    native_parents: dict[str, set[str]] = {}
    for raw_index, record in enumerate(records):
        if not isinstance(record, dict):
            continue
        if isinstance(record.get("info"), dict):
            from ..pricing_capture import capture_opencode_message, is_converter_charge_evidence

            if not capture_charges:
                record["info"].pop("_charge_evidence", None)
            elif not is_converter_charge_evidence(record["info"].get("_charge_evidence")):
                evidence = capture_opencode_message(record, raw_index=raw_index, session_id=root_id)
                record["info"].pop("_charge_evidence", None)
                if evidence["facts"] or evidence["truncated_facts"]:
                    record["info"]["_charge_evidence"] = evidence
            previous_index = record["info"].get("rawIndex")
            if type(previous_index) is int and previous_index >= 0:
                record["info"]["_opencode_legacy_raw_index"] = previous_index
            record["info"].update(rawIndex=raw_index, _opencode_native_record="wrapped")
            record["info"].pop(_PARENT_SCOPE, None)
            messages.append(record)
            continue
        kind = _text(record.get("type"))
        session_id = _text(record.get("sessionID")) or root_id
        native_session = _identifier(record.get("sessionID"))
        parent = _identifier(record.get("parentSessionID"))
        if kind and native_session and parent:
            # Lifecycle records keep their native parent assertion even though
            # they do not become normalized Workflow steps.
            native_parents.setdefault(native_session, set()).add(parent)
        if session_id == root_id and kind in {"user", "assistant", "shell", "compaction"}:
            # A resumed turn supersedes the preceding terminal outcome. Keep
            # that earlier failure in its native record and history warnings.
            terminal_error = _error(record.get("error")) or None
        if kind not in {"user", "assistant", "synthetic", "system", "skill", "shell", "compaction"}:
            control_count += 1
            if kind == "idle":
                outcome_error = None
                outcome = _text(record.get("outcome"))
                if outcome in {"failed", "interrupted"}:
                    outcome_error = _error(record.get("error")) or f"Session turn {outcome}."
                    errors.append(outcome_error)
                    normal_interruption = outcome == "interrupted" and (
                        not record.get("error") or _is_step_interruption(record["error"])
                    )
                    if not normal_interruption:
                        warning_errors.append(outcome_error)
                if session_id == root_id:
                    terminal_error = outcome_error
            continue
        role = kind if kind in {"user", "assistant"} else "system"
        if kind == "compaction" and record.get("status") == "completed":
            role = "compaction"
        info = {key: deepcopy(record[key]) for key in ("id", "time", "agent", "finish", "cost") if key in record}
        from ..pricing_capture import capture_opencode_message
        from ..pricing_identity import capture_opencode_pricing

        if capture_charges:
            evidence = capture_opencode_message(record, raw_index=raw_index, session_id=session_id, flat=True, native_v2=True)
            if evidence["facts"] or evidence["truncated_facts"]:
                info["_charge_evidence"] = evidence
            identity = capture_opencode_pricing(record, raw_index=raw_index, basis="opencode.v2_model")
            if identity is not None:
                info["_pricing_identity"] = identity
        info.update({"role": role, "sessionID": _text(record.get("sessionID")) or root_id,
                     "opencode_event_type": kind, "rawIndex": raw_index, "_opencode_native_record": "typed"})
        if kind == "compaction":
            status = _text(record.get("status"))
            info.update({"type": "compaction" if status == "completed" else f"compaction-{status or 'unknown'}",
                         "reason": record.get("reason", ""), "compaction_status": status})
        if native_session and parent and parent != native_session:
            info[_PARENT_SCOPE] = parent
        for key in ("isSubAgent", "parentSessionID", "sessionDepth", "sessionTitle"):
            if key in record:
                info[key] = record[key]
        if kind == "assistant":
            time = _dict(info.get("time"))
            created, streamed, completed = (time.get(key) for key in ("created", "streamed", "completed"))
            if (isinstance(streamed, (int, float)) and not isinstance(streamed, bool)
                    and math.isfinite(streamed) and isinstance(created, (int, float))
                    and not isinstance(created, bool) and math.isfinite(created) and streamed >= created
                    and (completed is None or (isinstance(completed, (int, float))
                         and not isinstance(completed, bool) and math.isfinite(completed) and streamed <= completed))):
                time["completed"] = streamed
                info["timing_source"] = "model_request"
        model = _dict(record.get("model"))
        if model:
            info["modelID"] = _text(model.get("id"))
            info["providerID"] = _text(model.get("providerID"))
            info["model"] = {"modelID": info["modelID"], "providerID": info["providerID"]}
        if isinstance(record.get("tokens"), dict):
            from .opencode import _opencode_field_evidence

            info["field_evidence"] = _opencode_field_evidence(record["tokens"], include_reasoning=True)
            info["tokens"] = _tokens(record["tokens"])
        parts = []
        if kind == "assistant":
            declared = versions.get(session_id, set())
            foreground_profile = len(declared) == 1 and bool(_FOREGROUND_VERSION.fullmatch(next(iter(declared))))
            parts = [_content(part, _text(record.get("id")), i, raw_index=raw_index, foreground_profile=foreground_profile)
                     for i, part in enumerate(record.get("content", []) if isinstance(record.get("content"), list) else [])
                     if isinstance(part, dict)]
        elif kind == "shell":
            status, exit_code = _text(record.get("status")), record.get("exit")
            has_exit = isinstance(exit_code, (int, float)) and not isinstance(exit_code, bool) and math.isfinite(exit_code)
            observed = status in {"timeout", "killed"} or (status == "exited" and has_exit)
            failed = status in {"timeout", "killed"} or (status == "exited" and has_exit and exit_code != 0)
            parts = [{"type": "tool", "tool": "bash", "callID": record.get("shellID", record.get("id", "")),
                      "state": {"status": "error" if failed else "completed" if observed else "running",
                                "input": {"command": record.get("command", "")},
                                "output": _dict(record.get("output")).get("output", ""),
                                "error": (f"Shell {status}" if status in {"timeout", "killed"} else f"exit {exit_code}") if failed else None,
                                "metadata": {"_outcome_observed": observed, "opencode_v2_shell": deepcopy(record)},
                                "time": {"start": _dict(record.get("time")).get("created"),
                                         "end": _dict(record.get("time")).get("completed")}}}]
            from ..native_evidence import capture_tool_fields, field_evidence

            source_call = {}
            if "command" in record:
                source_call["input"] = {"command": record["command"]}
            output = _dict(record.get("output"))
            if "output" in output:
                source_call["output"] = output["output"]
            time = _dict(record.get("time"))
            if "created" in time:
                source_call["time_start"] = time["created"]
            if "completed" in time:
                source_call["time_end"] = time["completed"]
            fields = capture_tool_fields(source_call, format_id="opencode_v2_shell")
            fields["tool_outcomes"] = field_evidence(
                "derived" if observed else "unavailable", basis="recorded_shell_exit",
                reason=None if observed else "terminal_exit_not_recorded",
            )
            ref = {"raw_index": raw_index, "part_index": None, "json_pointer": f"/messages/{raw_index}"}
            for evidence in fields.values():
                evidence["source_refs"] = [dict(ref)]
            parts[0]["state"]["metadata"]["field_evidence"] = fields
        else:
            text = record.get("summary") if kind == "compaction" else record.get("text")
            if isinstance(text, str):
                parts = [{"type": "text", "text": text}]
        if kind == "user" and isinstance(record.get("files"), list):
            parts.extend({"type": "file", "data": deepcopy(file)} for file in record["files"])
        if kind == "assistant" and isinstance(record.get("snapshot"), dict):
            parts.append({"type": "snapshot", "data": deepcopy(record["snapshot"])})
        if record.get("error"):
            info["error"] = deepcopy(record["error"])
            error = _error(record["error"])
            if error:
                errors.append(error)
                if not _is_step_interruption(record["error"]):
                    warning_errors.append(error)
            if kind == "assistant":
                info.setdefault("finish", "error")
        if kind == "assistant" and not info.get("finish") and not _dict(record.get("time")).get("completed"):
            parts.insert(0, {"type": "step-start"})
        messages.append({"info": info, "parts": parts})
    conflicting_parents = {session for session, parents in native_parents.items() if len(parents) > 1 or session in parents}
    if conflicting_parents:
        for message in messages:
            info = message["info"]
            if info.get(_PARENT_SCOPE) and info["sessionID"] in conflicting_parents:
                del info[_PARENT_SCOPE]
    raw["messages"] = messages
    raw["_opencode_v2"] = True
    raw["_opencode_v2_control_count"] = control_count
    raw["_opencode_v2_errors"] = [terminal_error] if terminal_error else []
    if errors:
        raw["_opencode_v2_history_errors"] = list(dict.fromkeys(errors))
    if warning_errors:
        warnings = raw.setdefault("_load_warnings", [])
        for error in dict.fromkeys(warning_errors):
            warning = f"OpenCode model/session error: {error}"
            if warning not in warnings:
                warnings.append(warning)
    return raw
