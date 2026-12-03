"""ICode / Chrys expanded-session JSON → internal trajectory."""

from __future__ import annotations

import json
import math
from typing import Any

from ..native_evidence import capture_step_fields, capture_tool_fields, field_evidence
from .common import _iso_to_epoch_ms
from .opencode import _convert_opencode_metadata

# ICode tools are lowercase (and `sh` for the shell). Map them onto the
# Claude Code / OpenCode vocabulary so charts, write detection, and spawn
# annotation work without a second set of aliases.
_ICODE_TOOL_NAMES = {
    "bash": "Bash",
    "sh": "Bash",
    "zsh": "Bash",
    "read": "Read",
    "read_file": "Read",
    "write": "Write",
    "write_file": "Write",
    "edit": "Edit",
    "edit_file": "Edit",
    "grep": "Grep",
    "glob": "Glob",
    "find": "Glob",
    "ls": "Glob",
    "explore_agent": "Agent",
    "explore": "Agent",
}

_ICODE_KIND_TOOLS = {
    "shell": "Bash",
    "sub_agent": "Agent",
    "filesystem.read": "Read",
    "filesystem.write": "Write",
    "filesystem.edit": "Edit",
}


def _icode_number(value: Any) -> bool:
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _icode_ref(raw_index: int | None, session_id: str, message_id: str = "", call_id: str = "") -> dict:
    values = {"raw_index": raw_index, "session_id": session_id or None,
              "message_id": message_id or None, "call_id": call_id or None}
    return {key: value for key, value in values.items()
            if key == "raw_index" and (value is None or type(value) is int and 0 <= value <= 2**53 - 1)
            or key != "raw_index" and (value is None or isinstance(value, str) and len(value) <= 4096)}


def _icode_refs(refs: list[dict]) -> list[dict]:
    return list({tuple(sorted(ref.items())): ref for ref in refs}.values())


def _icode_group_evidence(props: dict, source_ref: dict) -> dict:
    group = _icode_dict(props.get("_group"))
    tokens = {"total": group["token_count"]} if "token_count" in group else {}
    fact = capture_step_fields({"tokens": tokens}, format_id="icode")["tokens.total"]
    if fact["status"] == "observed":
        value = group["token_count"]
        return field_evidence(
            "derived" if int(value) != value else "observed", basis="icode.recorded_group_contribution",
            reason="The group counter records a message's context contribution, not separate provider input/output usage.",
            source_refs=[source_ref],
        )
    return fact


def _icode_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _icode_str(value: Any) -> str:
    return value if isinstance(value, str) else ""


def _icode_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _icode_list(value: Any) -> list:
    return value if isinstance(value, list) else []


def _icode_props(message: dict) -> dict:
    return _icode_dict(message.get("additional_properties"))


def _icode_group_token_count(props: dict) -> int:
    """Per-message contribution from Chrys ``_group.token_count`` (may be split)."""
    count = _icode_dict(props.get("_group")).get("token_count")
    if isinstance(count, bool) or not isinstance(count, (int, float)) or count <= 0:
        return 0
    return int(count)


def _icode_compaction_boundaries(
    messages: list,
    compressed_contexts: list,
) -> dict[int, dict]:
    """Map raw message index → compaction info applied at that boundary.

    Each Chrys compressed context replaces ``messages[start:end)`` with its
    summary, so the smaller window is live from message ``end`` onward.
    """
    boundaries: dict[int, dict] = {}
    for entry in compressed_contexts:
        if not isinstance(entry, dict):
            continue
        start = entry.get("message_start")
        end = entry.get("message_end")
        if isinstance(start, bool) or isinstance(end, bool):
            continue
        if not isinstance(start, int) or not isinstance(end, int):
            continue
        if not (0 <= start < end <= len(messages)):
            continue
        summary = entry.get("summary_text")
        summary = summary if isinstance(summary, str) else ""
        # Same ≈4 chars/token heuristic as context_usage.estimate_tokens.
        summary_tokens = max(1, (len(summary) + 3) // 4) if summary else 0
        replaced = sum(
            _icode_group_token_count(_icode_props(m))
            for m in messages[start:end]
            if isinstance(m, dict)
        )
        slot = boundaries.setdefault(end, {"delta": 0, "summaries": [], "estimated": False, "missing": False})
        slot["delta"] += summary_tokens - replaced
        slot["estimated"] |= bool(summary)
        slot["missing"] |= not isinstance(entry.get("summary_text"), str) or any(
            not isinstance(message, dict)
            or not _icode_number(_icode_dict(_icode_props(message).get("_group")).get("token_count"))
            for message in messages[start:end]
        )
        if summary:
            slot["summaries"].append(summary)
    return {
        idx: {"delta": slot["delta"], "summary": "\n".join(slot["summaries"]),
              "estimated": slot["estimated"], "missing": slot["missing"]}
        for idx, slot in boundaries.items()
    }


def _icode_parse_arguments(arguments: Any) -> dict:
    if isinstance(arguments, dict):
        return dict(arguments)
    if arguments is None or arguments == "":
        return {}
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except json.JSONDecodeError:
            return {"raw": arguments}
        return dict(parsed) if isinstance(parsed, dict) else {"raw": parsed}
    return {"raw": arguments}


def _icode_normalize_tool(name: Any, arguments: Any, tool_kind: str = "") -> tuple[str, dict]:
    raw_name = name if isinstance(name, str) else ""
    canonical = _ICODE_TOOL_NAMES.get(raw_name.lower(), raw_name) if raw_name else ""
    if not canonical and tool_kind:
        canonical = _ICODE_KIND_TOOLS.get(tool_kind, "")
    if not canonical:
        canonical = raw_name or "?"
    args = _icode_parse_arguments(arguments)
    if canonical in ("Read", "Write", "Edit") and "file_path" not in args and "path" in args:
        args["file_path"] = args["path"]
    if canonical == "Bash" and "command" not in args and "cmd" in args:
        args["command"] = args["cmd"]
    return canonical, args


def _icode_iter_contents(contents: Any):
    if isinstance(contents, str):
        if contents:
            yield {"type": "text", "text": contents}
        return
    if isinstance(contents, dict):
        yield contents
        return
    if not isinstance(contents, list):
        return
    for item in contents:
        if isinstance(item, str):
            if item:
                yield {"type": "text", "text": item}
        elif isinstance(item, dict):
            yield item


def _icode_tool_part(name: Any, arguments: Any, call_id: str, tool_kind: str = "", *,
                     input_recorded: bool = True, source_refs: list[dict] | None = None) -> dict:
    tool_name, tool_input = _icode_normalize_tool(name, arguments, tool_kind)
    metadata = {}
    if tool_kind:
        metadata["_chrys_tool_kind"] = tool_kind
    facts = capture_tool_fields({"input": arguments} if input_recorded else {}, format_id="icode")
    if facts["tool_inputs"]["status"] == "observed":
        facts["tool_inputs"] = field_evidence(
            "derived", basis="icode.normalized_tool_arguments", source_refs=source_refs or [],
        )
    metadata["field_evidence"] = facts
    return {
        "type": "tool",
        "tool": tool_name,
        "callID": call_id,
        "state": {
            "status": "pending",
            "input": tool_input,
            "output": "",
            "metadata": metadata,
        },
    }


def _icode_apply_tool_result(
    part: dict,
    *,
    output: str,
    is_error: bool,
    error_type: str | None,
    ts: int | None,
    extra_metadata: dict | None = None,
) -> None:
    status = "error" if is_error else "completed"
    state = part.setdefault("state", {})
    if not isinstance(state, dict):
        state = {}
        part["state"] = state
    state["status"] = status
    state["output"] = output
    if is_error:
        state["error"] = output
        part["error"] = output
        if error_type:
            part["error_type"] = error_type
    if ts:
        time_info = state.setdefault("time", {})
        # Keep a call's own recorded end (_chrys_timing); the result message's
        # timestamp is the fallback.
        if isinstance(time_info, dict) and "end" not in time_info:
            time_info["end"] = ts
    if extra_metadata:
        metadata = state.setdefault("metadata", {})
        if isinstance(metadata, dict):
            metadata.update(extra_metadata)


def _icode_child_session_id(child_meta: dict) -> str:
    for key in ("invocation_id", "session_id", "id"):
        value = child_meta.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _icode_spawn_metadata(
    result_props: dict,
    call_id: str,
    children_by_invocation: dict,
    children_by_call: dict,
) -> dict:
    result_meta = _icode_dict(result_props.get("_chrys_tool_result_metadata"))
    invocation = _icode_str(result_meta.get("sub_agent_invocation_id"))
    child = children_by_invocation.get(invocation) if invocation else None
    if child is None and call_id:
        child = children_by_call.get(call_id)
    if child is None:
        return {}
    child_meta = _icode_dict(child.get("meta"))
    extra: dict[str, Any] = {}
    child_id = _icode_child_session_id(child_meta)
    if child_id:
        extra["sessionId"] = child_id
    parent_id = _icode_str(child_meta.get("parent_session_id"))
    if parent_id:
        extra["parentSessionId"] = parent_id
    created = _iso_to_epoch_ms(child_meta.get("created_at"))
    ended = _iso_to_epoch_ms(child_meta.get("ended_at"))
    if created is not None and ended is not None and ended >= created:
        extra["totalDurationMs"] = ended - created
    return extra


def _icode_function_result_fields(item: dict) -> tuple[str, bool, str | None, dict]:
    props = _icode_dict(item.get("additional_properties"))
    result = item.get("result")
    output = result if isinstance(result, str) else (str(result) if result else "")
    exception = item.get("exception")
    exception_text = exception if isinstance(exception, str) else (str(exception) if exception else "")
    error_kind = props.get("tool_error_kind")
    error_message = _icode_str(props.get("tool_error_message"))
    failed = bool(props.get("failed")) or bool(exception_text) or bool(error_kind)
    if not output:
        output = exception_text or error_message
    error_type = error_kind if isinstance(error_kind, str) and error_kind else None
    return output, failed, error_type, props


def _icode_capture_result(part: dict, item: dict, source_ref: dict, extra: dict) -> None:
    """Keep recorded result facts separate from synthetic completion defaults."""
    state = part["state"]
    metadata = state["metadata"]
    facts = metadata["field_evidence"]
    props = _icode_dict(item.get("additional_properties"))
    result = item.get("result")
    if isinstance(result, str) and state["output"] == result:
        facts["tool_outputs"] = field_evidence("observed", basis="icode.function_result", source_refs=[source_ref])
    elif result is not None or item.get("exception") or props.get("tool_error_message"):
        facts["tool_outputs"] = field_evidence(
            "partial" if result is not None and not result and not state["output"] else "derived",
            basis="icode.rendered_result_or_diagnostic",
            reason="Non-text results or exception diagnostics are rendered into the normalized output.",
            source_refs=[source_ref],
        )
    outcome_known = (isinstance(props.get("failed"), bool) or bool(item.get("exception"))
                     or isinstance(props.get("tool_error_kind"), str) and bool(props["tool_error_kind"]))
    facts["tool_outcomes"] = field_evidence(
        "derived" if outcome_known else "estimated", basis="icode.result_failure_fields",
        reason=None if outcome_known else "The legacy completed status assumes success when no failure flag or exception was recorded.",
        source_refs=[source_ref],
    )
    if "totalDurationMs" in extra:
        facts["duration"] = field_evidence(
            "derived", basis="icode.child_session_endpoints",
            source_refs=[_icode_ref(None, _icode_str(extra.get("sessionId")))],
        )
    elif facts["duration"]["status"] == "unavailable":
        time_info = _icode_dict(state.get("time"))
        start, end = time_info.get("start"), time_info.get("end")
        if _icode_number(start) and _icode_number(end) and end >= start:
            facts["duration"] = field_evidence(
                "estimated", basis="icode.message_result_interval",
                reason="A message timestamp or result-delivery timestamp fills a missing call endpoint.",
                source_refs=[source_ref],
            )


def _convert_icode_messages(
    messages: list,
    *,
    session_id: str,
    parent_session_id: str = "",
    session_depth: int = 0,
    session_title: str = "",
    is_sub_agent: bool = False,
    agent: str = "",
    model_id: str = "",
    provider_id: str = "",
    children_by_invocation: dict[str, dict] | None = None,
    children_by_call: dict[str, dict] | None = None,
    converted_children: dict[str, list[dict]] | None = None,
    compressed_contexts: list | None = None,
    system_overhead_tokens: int = 0,
    system_overhead_observed: bool = False,
) -> list[dict]:
    """Convert one ICode session's messages into OpenCode-shaped records."""
    children_by_invocation = children_by_invocation or {}
    children_by_call = children_by_call or {}
    converted_children = converted_children or {}
    out: list[dict] = []
    pending_by_id: dict[str, list[dict]] = {}
    pending_anon: list[dict] = []
    inserts: dict[int, list[str]] = {}
    # ``tokens.total`` = this message's ``_group.token_count``; ``context_window``
    # = live occupancy (running contributions − compacteds + summaries + overhead).
    window_tokens = system_overhead_tokens
    part_owner: dict[int, dict] = {}
    boundaries = _icode_compaction_boundaries(messages, compressed_contexts or [])
    credited_groups: dict[int, set[int]] = {}
    window_refs: list[dict] = [_icode_ref(None, session_id)] if system_overhead_observed else []
    window_missing = not system_overhead_observed
    window_known = system_overhead_observed
    window_estimated = False
    window_credited: set[int] = set()
    previous_group: tuple[int, Any] | None = None

    def _context_evidence() -> dict:
        refs = _icode_refs(window_refs)
        status = ("estimated" if window_estimated else "partial" if window_known and (window_missing or len(refs) > 256)
                  else "derived" if window_known else "unavailable")
        reasons = ["Context is reconstructed from credited group contributions and supplied system overhead."]
        if window_estimated:
            reasons.append("Compaction summary tokens use approximately four characters per token.")
        if window_missing:
            reasons.append("Some group counters or system overhead were not recorded.")
        if len(refs) > 256:
            reasons.append("Source references are limited to the first 256 native messages.")
        return field_evidence(status, basis="icode.reconstructed_context_window", reason=" ".join(reasons),
                              source_refs=refs[:256])

    def _credit_evidence(record: dict | None) -> None:
        if record is None:
            return
        seen = credited_groups.setdefault(id(record), set())
        if raw_idx in seen:
            return
        current = _icode_group_evidence(props, source_ref)
        facts = record["info"]["field_evidence"]
        previous = facts["tokens.total"]
        refs = _icode_refs([*previous["source_refs"], *current["source_refs"]])
        known = {"observed", "derived"}
        status = ("derived" if previous["status"] in known and current["status"] in known
                  else "unavailable" if previous["status"] == current["status"] == "unavailable" else "partial")
        if len(refs) > 256:
            status = "partial"
        facts["tokens.total"] = field_evidence(
            status, basis="icode.group_contribution_sum",
            reason=("Summed call/result context contributions are not separate provider input/output usage."
                    if status == "derived" else "Some contributing group counters or their source references are unavailable."),
            source_refs=refs[:256],
        )
        seen.add(raw_idx)

    def _append(
        role: str,
        ts: int | None,
        parts: list,
        *,
        message_id: str = "",
        finish: str = "",
        native_message: bool = True,
    ) -> dict:
        info: dict[str, Any] = {
            "role": role,
            "time": {"created": ts or 0},
            "id": message_id,
            "sessionID": session_id,
            "agent": agent,
            "modelID": model_id,
            "providerID": provider_id,
            "isSubAgent": is_sub_agent,
        }
        if parent_session_id:
            info["parentSessionID"] = parent_session_id
        if session_depth:
            info["sessionDepth"] = session_depth
        if session_title:
            info["sessionTitle"] = session_title
        if finish:
            info["finish"] = finish
        facts = capture_step_fields({}, format_id="icode")
        if native_message:
            facts["tokens.total"] = _icode_group_evidence(props, source_ref)
            contents = message.get("contents")
            visible = isinstance(contents, str) or any(
                isinstance(item.get("text"), str) or isinstance(item.get("thinking"), str)
                for item in _icode_iter_contents(contents)
                if item.get("type") in {"text", "reasoning", "thinking", "text_reasoning"}
            )
            if visible:
                facts["text"] = field_evidence("observed", basis="icode.message_contents", source_refs=[source_ref])
        else:
            facts["text"] = field_evidence(
                "partial" if boundary["missing"] and boundary["summary"] else "unavailable" if boundary["missing"] else "derived",
                basis="icode.compressed_context_summaries",
                reason="This checkpoint combines summaries from compressed-context metadata.",
                source_refs=[_icode_ref(None, session_id)],
            )
        info["field_evidence"] = facts
        record = {"info": info, "parts": parts, "message_id": message_id}
        out.append(record)
        credited_groups[id(record)] = {raw_idx}
        for part in parts:
            if isinstance(part, dict) and part.get("type") == "tool":
                part_owner[id(part)] = record
        return record

    def _credit_tokens(delta: int, record: dict | None = None, *, source_group: bool = True) -> None:
        nonlocal window_tokens
        if delta:
            window_tokens += delta
            window_credited.add(raw_idx)
        if source_group and _icode_number(_icode_dict(props.get("_group")).get("token_count")):
            if len(window_refs) <= 256 and source_ref not in window_refs:
                window_refs.append(source_ref)
        if record is None:
            return
        tokens = record["info"].setdefault("tokens", {})
        if delta:
            tokens["total"] = int(tokens.get("total", 0) or 0) + delta
        tokens["context_window"] = window_tokens
        if source_group:
            _credit_evidence(record)
        record["info"]["field_evidence"]["context"] = _context_evidence()

    def _track(part: dict, call_id: str) -> None:
        if call_id:
            pending_by_id.setdefault(call_id, []).append(part)
        else:
            pending_anon.append(part)

    def _take(call_id: str) -> dict | None:
        if call_id:
            queued = pending_by_id.get(call_id)
            return queued.pop(0) if queued else None
        return pending_anon.pop(0) if pending_anon else None

    for raw_idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if previous_group is not None:
            prior_index, prior_count = previous_group
            if _icode_number(prior_count) and prior_count > 0 and prior_index not in window_credited:
                window_missing = True
        props = _icode_props(message)
        source_ref = _icode_ref(raw_idx, session_id, _icode_str(message.get("message_id")))
        boundary = boundaries.get(raw_idx)
        if boundary is not None:
            window_tokens += boundary["delta"]
            window_estimated |= boundary["estimated"]
            window_missing |= boundary["missing"]
            record = _append(
                "compaction",
                _iso_to_epoch_ms(props.get("_chrys_created_at")),
                [{"type": "compaction", "summary": boundary["summary"]}],
                native_message=False,
            )
            record["info"]["type"] = "compaction"
            _credit_tokens(0, record, source_group=False)
        if props.get("_chrys_kind") == "turn":
            continue
        count = _icode_dict(props.get("_group")).get("token_count")
        previous_group = (raw_idx, count)
        window_known |= _icode_number(count)
        window_missing |= not _icode_number(count)
        role = _icode_str(message.get("role"))
        ts = _iso_to_epoch_ms(props.get("_chrys_created_at"))
        token_delta = _icode_group_token_count(props)
        message_id = _icode_str(message.get("message_id"))

        if role == "user":
            parts = [
                {"type": "text", "text": item.get("text") or ""}
                for item in _icode_iter_contents(message.get("contents"))
                if item.get("type") == "text" and item.get("text")
            ]
            if parts:
                record = _append("user", ts, parts, message_id=message_id)
                if token_delta:
                    _credit_tokens(token_delta, record)
            elif token_delta:
                _credit_tokens(token_delta)
            continue

        if role == "assistant":
            parts = []
            has_tools = False
            # Named empty-args stub (approval) then anonymous call with real args.
            pending_stubs: list[tuple[str, str, dict]] = []
            for item in _icode_iter_contents(message.get("contents")):
                ctype = item.get("type")
                if ctype in ("reasoning", "thinking", "text_reasoning"):
                    parts.append({"type": "reasoning", "text": item.get("text") or item.get("thinking") or ""})
                elif ctype == "text":
                    text = item.get("text") or ""
                    if text:
                        parts.append({"type": "text", "text": text})
                elif ctype in ("function_call", "tool_call", "toolCall"):
                    call_id = _icode_str(item.get("call_id") or item.get("id"))
                    tool_kind = _icode_str(_icode_dict(item.get("additional_properties")).get("_chrys_tool_kind"))
                    name = item.get("name")
                    args = item.get("arguments")
                    name_s = _icode_str(name)
                    empty_args = not _icode_str(args).strip()
                    stub_part = None
                    if not name_s and not empty_args and pending_stubs:
                        name, tool_kind, stub_part = pending_stubs.pop(0)
                    part = _icode_tool_part(name, args, call_id, tool_kind,
                                            input_recorded="arguments" in item,
                                            source_refs=[_icode_ref(raw_idx, session_id, message_id, call_id)])
                    if stub_part is not None:
                        for key in ("command", "file_path", "path", "pattern", "description", "prompt"):
                            hint = part["state"]["input"].get(key)
                            if isinstance(hint, str) and hint:
                                stub_part["state"]["title"] = hint[:80]
                                break
                    elif name_s and empty_args:
                        pending_stubs.append((name_s, tool_kind, part))
                    # Each call records its own window in _chrys_timing; it is
                    # authoritative when present. The message group's timestamp
                    # is only the fallback start.
                    timing = _icode_dict(_icode_dict(item.get("additional_properties")).get("_chrys_timing"))
                    call_start = _iso_to_epoch_ms(timing.get("started_at"))
                    call_end = _iso_to_epoch_ms(timing.get("finished_at"))
                    if call_start is not None:
                        window = {"start": call_start}
                        if call_end is not None and call_end >= call_start:
                            window["end"] = call_end
                            part["state"]["metadata"]["field_evidence"]["duration"] = field_evidence(
                                "derived", basis="icode.recorded_call_endpoints",
                                source_refs=[_icode_ref(raw_idx, session_id, message_id, call_id)],
                            )
                        part["state"]["time"] = window
                    elif ts:
                        time_info = part["state"].setdefault("time", {})
                        if isinstance(time_info, dict) and "start" not in time_info:
                            time_info["start"] = ts
                    parts.append(part)
                    _track(part, call_id)
                    has_tools = True
            if not parts and not token_delta:
                continue
            record = _append(
                "assistant",
                ts,
                parts,
                message_id=message_id,
                finish="tool-calls" if has_tools else "stop",
            )
            _credit_tokens(token_delta, record)
            continue

        if role != "tool":
            continue

        for item in _icode_iter_contents(message.get("contents")):
            if item.get("type") not in ("function_result", "tool_result", "toolResult"):
                continue
            call_id = _icode_str(item.get("call_id") or item.get("id"))
            output, failed, error_type, result_props = _icode_function_result_fields(item)
            extra = _icode_spawn_metadata(result_props, call_id, children_by_invocation, children_by_call)
            part = _take(call_id)
            if part is None:
                part = _icode_tool_part("?", {}, call_id, input_recorded=False)
                record = _append(
                    "assistant",
                    ts,
                    [part],
                    message_id=message_id,
                    finish="stop",
                )
                _credit_tokens(token_delta, record)
                token_delta = 0
            _icode_apply_tool_result(
                part,
                output=output,
                is_error=failed,
                error_type=error_type,
                ts=ts,
                extra_metadata=extra,
            )
            _icode_capture_result(part, item, _icode_ref(raw_idx, session_id, message_id, call_id), extra)
            _credit_evidence(part_owner.get(id(part)))
            if token_delta:
                _credit_tokens(token_delta, part_owner.get(id(part)))
                token_delta = 0
            child_id = extra.get("sessionId")
            if child_id and converted_children.get(child_id):
                parent_idx = len(out) - 1
                bucket = inserts.setdefault(parent_idx, [])
                if child_id not in bucket:
                    bucket.append(child_id)

    for part in (*[p for queued in pending_by_id.values() for p in queued], *pending_anon):
        if _icode_dict(part.get("state")).get("status") == "pending":
            _icode_apply_tool_result(
                part, output="", is_error=True, error_type="missing_result", ts=None,
            )

    if not inserts:
        return out

    merged: list[dict] = []
    placed: set[str] = set()
    for idx, msg in enumerate(out):
        merged.append(msg)
        for child_id in inserts.get(idx, []):
            merged.extend(converted_children.get(child_id) or [])
            placed.add(child_id)
    for child_id, child_msgs in converted_children.items():
        if child_id not in placed:
            merged.extend(child_msgs)
    return merged


def _convert_icode_session(
    session: dict,
    *,
    parent_session_id: str = "",
    session_depth: int = 0,
    is_sub_agent: bool = False,
) -> list[dict]:
    meta = _icode_dict(session.get("meta"))
    state = _icode_dict(session.get("state"))
    export = _icode_dict(session.get("_chrys_export"))
    session_id = _icode_child_session_id(meta) or parent_session_id
    nested = _icode_list(session.get("_chrys_sub_agent_sessions"))
    by_invocation: dict[str, dict] = {}
    by_call: dict[str, dict] = {}
    converted_children: dict[str, list[dict]] = {}
    for child in nested:
        if not isinstance(child, dict):
            continue
        child_meta = _icode_dict(child.get("meta"))
        child_id = _icode_child_session_id(child_meta)
        invocation = _icode_str(child_meta.get("invocation_id"))
        call_id = _icode_str(child_meta.get("parent_provider_call_id"))
        if invocation:
            by_invocation[invocation] = child
        if call_id:
            by_call[call_id] = child
        if child_id:
            converted_children[child_id] = _convert_icode_session(
                child,
                parent_session_id=session_id,
                session_depth=session_depth + 1,
                is_sub_agent=True,
            )
    return _convert_icode_messages(
        _icode_list(state.get("messages")),
        session_id=session_id,
        parent_session_id=parent_session_id,
        session_depth=session_depth,
        session_title=_icode_str(meta.get("agent_display_name") or meta.get("generated_title")) if is_sub_agent else "",
        is_sub_agent=is_sub_agent,
        agent=_icode_str(meta.get("agent_profile")),
        model_id=_icode_str(meta.get("model_id")),
        provider_id=_icode_str(meta.get("model_provider")),
        children_by_invocation=by_invocation,
        children_by_call=by_call,
        converted_children=converted_children,
        compressed_contexts=_icode_list(export.get("compressed_contexts")),
        system_overhead_tokens=_icode_int(_icode_dict(state.get("last_usage")).get("system_overhead_tokens")),
        system_overhead_observed=_icode_number(_icode_dict(state.get("last_usage")).get("system_overhead_tokens")),
    )


def _fill_completed_times(messages: list[dict]) -> None:
    for i in range(len(messages) - 1):
        cur_t = messages[i]["info"]["time"].get("created")
        nxt_t = messages[i + 1]["info"]["time"].get("created")
        # ``created`` defaults to 0 when the source message has no timestamp;
        # filling ``completed`` from the next message would then produce a
        # duration equal to the absolute epoch time, so skip those.
        if (
            isinstance(cur_t, (int, float)) and cur_t > 0
            and isinstance(nxt_t, (int, float)) and nxt_t >= cur_t
        ):
            messages[i]["info"]["time"]["completed"] = nxt_t
            messages[i]["info"]["field_evidence"]["duration"] = field_evidence(
                "estimated", basis="icode.next_message_boundary",
                reason="The next flattened message timestamp approximates completion and may include idle time or a child session.",
            )


def _convert_icode_to_internal(raw: dict) -> dict:
    """Convert an ICode / Chrys expanded session into the TrajViz internal format.

    ICode exports a JSON object with ``meta`` + ``state.messages`` (user /
    assistant / tool roles, ``function_call`` / ``function_result`` contents)
    plus optional ``_chrys_sub_agent_sessions``.  Nested children are
    flattened into the OpenCode message/part shape used by ``parse_steps()``.
    """
    meta = _icode_dict(raw.get("meta"))
    state = _icode_dict(raw.get("state"))
    export = _icode_dict(raw.get("_chrys_export"))
    producer = _icode_dict(export.get("producer"))
    children = _icode_list(raw.get("_chrys_sub_agent_sessions"))

    messages = _convert_icode_session(raw, is_sub_agent=False, session_depth=0)
    _fill_completed_times(messages)

    session_id = _icode_str(meta.get("session_id"))
    directory = _icode_str(meta.get("primary_cwd"))
    created_iso = _icode_str(meta.get("created_at"))
    updated_iso = _icode_str(meta.get("updated_at"))
    created_ms = _iso_to_epoch_ms(created_iso) or 0
    updated_ms = _iso_to_epoch_ms(updated_iso) or created_ms
    if messages:
        last_time = _icode_dict(_icode_dict(messages[-1].get("info")).get("time"))
        if not last_time.get("completed"):
            last_created = last_time.get("created")
            if isinstance(last_created, (int, float)) and last_created > 0 and updated_ms >= last_created:
                last_time["completed"] = updated_ms
                messages[-1]["info"]["field_evidence"]["duration"] = field_evidence(
                    "estimated", basis="icode.session_updated_boundary",
                    reason="The session update timestamp approximates the final message completion.",
                )

    converted = {
        "info": {
            "id": session_id,
            "slug": "",
            "directory": directory,
            "title": _icode_str(meta.get("generated_title")),
            "version": _icode_str(meta.get("app_version")),
            "time": {"created": created_ms, "updated": updated_ms},
        },
        "messages": messages,
        "_chrys_export": export,
    }
    _convert_opencode_metadata(converted)
    metadata = converted["metadata"]

    metadata.update({
        "session_id": session_id,
        "title": _icode_str(meta.get("generated_title")),
        "directory": directory,
        "directory_name": directory.replace("\\", "/").rsplit("/", 1)[-1] if directory else "",
        "agent": "icode",
        "model": _icode_str(meta.get("model_id")),
        "model_provider": _icode_str(meta.get("model_provider")),
        "platform": _icode_str(meta.get("os_name")),
        "originator": "ICode",
        "generator_name": _icode_str(producer.get("name")) or "icode",
        "generator_version": _icode_str(producer.get("version") or meta.get("app_version")),
        "format_version": _icode_str(export.get("format") or meta.get("schema_version")),
        "sub_agent_count": max(metadata.get("sub_agent_count", 0), len(children)),
        "session_count": 1 + len(children),
        "timestamp_utc": created_iso,
        "export_complete": export.get("complete_relative_to_persisted_data"),
        "compressed_context_count": len(_icode_list(export.get("compressed_contexts"))),
        "agent_profile": _icode_str(meta.get("agent_profile")),
    })

    token_usage = {
        "total_tokens": _icode_int(state.get("total_session_tokens")),
        "prompt_tokens": _icode_int(state.get("total_session_input_tokens")),
        "completion_tokens": _icode_int(state.get("total_session_output_tokens")),
    }
    if token_usage["total_tokens"] == 0:
        token_usage["total_tokens"] = sum(
            _icode_int(_icode_dict(m.get("info", {}).get("tokens")).get("total"))
            for m in messages
            if isinstance(m, dict)
        )
    converted["token_usage"] = token_usage

    duration_seconds = 0.0
    if created_ms and updated_ms and updated_ms >= created_ms:
        duration_seconds = round((updated_ms - created_ms) / 1000.0, 3)
    converted["timing"] = {
        "total_duration": duration_seconds,
        "started_at": created_iso,
        "finished_at": updated_iso,
    }

    stats = converted["stats"]
    failed_tool_calls = 0
    reasoning_parts = 0
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        for part in _icode_list(msg.get("parts")):
            if not isinstance(part, dict):
                continue
            if part.get("type") == "reasoning":
                reasoning_parts += 1
                continue
            if part.get("type") != "tool":
                continue
            status = _icode_str(_icode_dict(part.get("state")).get("status"))
            if status == "error" or part.get("error"):
                failed_tool_calls += 1
    stats["failed_tool_calls"] = failed_tool_calls
    stats["sub_agent_count"] = metadata["sub_agent_count"]

    converted["_icode_format"] = True
    converted["_source_format"] = "icode"
    converted["_capabilities"] = {
        "has_timing": bool(created_ms),
        "has_tool_calls": bool(stats.get("total_tool_calls")),
        "has_runtime_token_usage": any(_icode_number(state.get(key)) for key in (
            "total_session_tokens", "total_session_input_tokens", "total_session_output_tokens",
        )) or any(message["info"]["field_evidence"]["tokens.total"]["status"] in {"observed", "derived", "partial"}
                  for message in messages),
        "has_reasoning_content": bool(reasoning_parts),
        "has_session_hierarchy": bool(metadata["sub_agent_count"]),
    }
    return converted
