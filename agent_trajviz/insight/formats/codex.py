"""Codex CLI JSONL → internal trajectory."""

import ast
import json
import re
import shlex
from collections.abc import Callable

from ...awe._engine.trajectory import _CODEX_EXIT_RE, _codex_result_parts
from ..native_evidence import capture_step_fields, capture_tool_fields, field_evidence
from ..execution_capture import MAX_RELATIONS, execution_evidence
from ..shell_cmd import _command_operands, _read_operands, _search_operands, _shell_segments
from .common import _iso_to_epoch_ms
from .codex_files import agent_path as _codex_agent_path
from .codex_files import own_codex_events, parent_thread_id, session_meta


_CODEX_CONTEXT_KINDS = ("environments.environment_context", "additional_content.codex_apps_open_page")
_CODEX_ATTACHMENTS = {
    "input_image": "image", "image": "image", "local_image": "image",
    "input_file": "file", "file": "file", "local_file": "file",
}
_CODEX_USAGE_ALIASES = {
    "total_tokens": "total", "input_tokens": "input", "output_tokens": "output",
    "reasoning_output_tokens": "reasoning", "cached_input_tokens": "cache_read",
}

# Tool input/output semantics, not runtime agent-version inference. Pinned to
# openai/codex 113e0c6d5e1559d7aa68caafc28203479f879788,
# codex-rs/core/src/tools/handlers/multi_agents_spec.rs.
_CODEX_TERMINAL = {"completed", "errored", "interrupted", "shutdown", "not_found"}
_CODEX_STATUS = _CODEX_TERMINAL | {"pending_init", "running"}
_MAX_CODEX_RELATION_BYTES = 524_288


def _codex_structured_output(value):
    def unique(pairs):
        result = {}
        for key, item in pairs:
            if key in result:
                raise ValueError("Duplicate result key")
            result[key] = item
        return result

    if isinstance(value, list) and len(value) == 1:
        block = value[0]
        if isinstance(block, dict) and block.get("type") in {"text", "input_text", "output_text"}:
            value = block.get("text")
    if isinstance(value, str):
        if len(value) > 262_144:
            return None
        try:
            value = json.loads(value, object_pairs_hook=unique)
        except (ValueError, RecursionError):
            return None
    return value if isinstance(value, dict) else None


def _codex_native_status(value):
    if isinstance(value, str) and value in _CODEX_STATUS:
        return value
    if isinstance(value, dict) and len(value) == 1:
        if "completed" in value and (value["completed"] is None or isinstance(value["completed"], str)):
            return "completed"
        if isinstance(value.get("errored"), str):
            return "errored"
    return None


def _codex_execution_capture(tc, *, output=None, result_ref=None, output_present=False):
    """Record strict source facts without turning mailbox activity into a join."""
    source_ref = tc.get("source_ref", {})
    refs = [source_ref] if source_ref else []
    if result_ref:
        refs.append(result_ref)
    relations = []
    truncated = 0
    relation_bytes = 0

    def add(kind, *, target=None, action, status="requested", profile="codex_lifecycle_other", result=False):
        nonlocal truncated, relation_bytes
        if len(relations) >= MAX_RELATIONS:
            truncated += 1
            return
        relation = {"kind": kind, "target": target, "basis": profile + "." + action,
                    "profile": profile, "action": action, "status": status,
                    "source_refs": refs if result else refs[:1], "blocking_prerequisite": False}
        size = len(json.dumps(relation, ensure_ascii=True))
        if relation_bytes + size > _MAX_CODEX_RELATION_BYTES:
            truncated += 1
            return
        relation_bytes += size
        relations.append(relation)

    def target(identity, *, kind="agent"):
        value = {"kind": kind, "id": identity}
        if source_ref.get("session_id"):
            value["scope_id"] = source_ref["session_id"]
        if kind == "call" and "raw_index" in source_ref:
            value["raw_index"] = source_ref["raw_index"]
        return value

    def identity(value):
        return isinstance(value, str) and bool(value) and len(value) <= 4096

    name = tc.get("name", "")
    name = name.removeprefix("functions.") if isinstance(name, str) else ""
    namespace = tc.get("namespace")
    if namespace == "multi_agent_v1" and "." not in name:
        name = namespace + "." + name
    args = tc.get("native_input", {})
    valid_match = not tc.get("ambiguous_call") and identity(tc.get("call_id"))
    if valid_match and output_present and result_ref:
        add("call_result", target=target(tc["call_id"], kind="call"), action="call_result", status="observed",
            profile="codex_call_result_v1", result=True)
    result = _codex_structured_output(output) if valid_match and output_present else None
    if not isinstance(args, dict) or not valid_match:
        return execution_evidence(producer="codex", profile="codex_native_v1", source_refs=refs, relations=relations)
    timeout_valid = "timeout_ms" not in args or type(args["timeout_ms"]) is int and 0 <= args["timeout_ms"] <= 2**63 - 1
    if name == "multi_agent_v1.wait_agent" and set(args) <= {"targets", "timeout_ms"} and timeout_valid:
        ids = args.get("targets")
        if isinstance(ids, list) and ids and all(identity(item) for item in ids) and len(set(ids)) == len(ids):
            profile = "codex_multi_agent_v1_terminal_wait"
            for item in ids:
                add("waits_for", target=target(item), action="wait_agent", profile=profile)
            if (isinstance(result, dict) and set(result) == {"status", "timed_out"}
                    and type(result["timed_out"]) is bool and isinstance(result["status"], dict)
                    and set(result["status"]) <= set(ids)
                    and all(_codex_native_status(value) in _CODEX_TERMINAL for value in result["status"].values())):
                if result["timed_out"]:
                    add("mailbox_wait", action="wait_agent", status="timed_out", profile=profile, result=True)
                else:
                    for item, value in result["status"].items():
                        add("completion_observed", target=target(item), action="wait_agent",
                            status=_codex_native_status(value), profile=profile, result=True)
    elif name == "wait_agent" and set(args) <= {"timeout_ms"} and timeout_valid:
        if (isinstance(result, dict) and set(result) == {"message", "timed_out"}
                and isinstance(result["message"], str) and type(result["timed_out"]) is bool):
            add("mailbox_wait", action="wait_agent", status="timed_out" if result["timed_out"] else "update_available",
                profile="codex_multi_agent_v2_mailbox_wait", result=True)
    elif (name in {"multi_agent_v1.spawn_agent", "spawn_agent"} and isinstance(result, dict)
          and isinstance(args.get("message"), str)
          and (name.startswith("multi_agent_v1.") or identity(args.get("task_name")))):
        key = "agent_id" if name.startswith("multi_agent_v1.") else "task_name"
        if (set(result) <= {key, "nickname"} and identity(result.get(key))
                and ("nickname" not in result or result["nickname"] is None or isinstance(result["nickname"], str))):
            add("spawns", target=target(result[key]), action="spawn_agent", status="acknowledged", result=True)
    elif name in {"multi_agent_v1.close_agent", "multi_agent_v1.resume_agent", "multi_agent_v1.send_input",
                  "interrupt_agent", "send_message", "followup_task"}:
        action = name.split(".")[-1]
        target_key = "id" if action == "resume_agent" else "target"
        allowed = ({target_key, "message", "items", "interrupt"} if action == "send_input" else
                   {target_key, "message"} if action in {"send_message", "followup_task"} else {target_key})
        if not identity(args.get(target_key)) or not set(args) <= allowed:
            return execution_evidence(producer="codex", profile="codex_native_v1", source_refs=refs, relations=relations)
        agent = target(args[target_key])
        if action in {"close_agent", "interrupt_agent"} and isinstance(result, dict) and set(result) == {"previous_status"}:
            status = _codex_native_status(result["previous_status"])
            if status:
                add("previous_status", target=agent, action=action, status=status, result=True)
        elif action == "resume_agent" and isinstance(result, dict) and set(result) == {"status"}:
            status = _codex_native_status(result["status"])
            if status:
                add("resume_status", target=agent, action=action, status=status, result=True)
        elif (action == "send_input" and isinstance(result, dict) and set(result) == {"submission_id"}
              and identity(result["submission_id"]) and isinstance(args.get("message"), str)
              and ("interrupt" not in args or type(args["interrupt"]) is bool)):
            add("submission", target=agent, action=action, status="acknowledged", result=True)
        elif action in {"send_message", "followup_task"} and isinstance(args.get("message"), str):
            add("message_sent" if action == "send_message" else "followup_requested", target=agent, action=action)
    return execution_evidence(producer="codex", profile="codex_native_v1", source_refs=refs,
                              relations=relations, truncated={"relations": truncated})


def _codex_ref(index: int, session_id: object, call_id: object = None) -> dict:
    return {key: value for key, value in {"raw_index": index, "session_id": session_id, "call_id": call_id}.items()
            if type(value) is int and key == "raw_index" and 0 <= value <= 2**53 - 1
            or key != "raw_index" and isinstance(value, str) and len(value) <= 4096}


def _codex_refs(refs: list[dict]) -> list[dict]:
    return list({tuple(sorted(ref.items())): ref for ref in refs}.values())


def _codex_usage_evidence(usage: dict, *, source_refs: list[dict], derived: bool = False,
                          baseline: dict | None = None) -> dict:
    captured = capture_step_fields(
        {"tokens": {target: usage[source] for source, target in _CODEX_USAGE_ALIASES.items() if source in usage}},
        format_id="codex",
    )
    fields = {key: fact for key, fact in captured.items() if key.startswith("tokens.")}
    for source, target in _CODEX_USAGE_ALIASES.items():
        fact = fields[f"tokens.{target}"]
        if fact["status"] != "unavailable":
            fact["source_refs"] = source_refs
            if derived:
                baseline_fact = None if baseline is None else capture_step_fields(
                    {"tokens": {target: baseline.get(source)}}, format_id="codex",
                )[f"tokens.{target}"]
                fields[f"tokens.{target}"] = field_evidence(
                    "partial" if baseline_fact is not None and baseline_fact["status"] == "unavailable" else "derived",
                    basis="codex.cumulative_usage_delta" if baseline is not None else "codex.initial_cumulative_usage",
                    reason=("The previous cumulative counter was unavailable; the normalized delta uses its zero placeholder."
                            if baseline_fact is not None and baseline_fact["status"] == "unavailable" else None),
                    source_refs=source_refs,
                )
    return fields


# codex-rs shell tools head their text result with "Exit code: N" and "Wall
# time: ..." lines before "Output:"; unified exec records "Process exited with
# code N" in the same header.
_CODEX_SHELL_EXIT_RE = re.compile(r"^Exit code:[ \t]*(-?\d+)[ \t]*\r?$", re.MULTILINE)


def _codex_header_exits(header: str) -> list[int]:
    """Exit codes in either Codex runtime-header form; pass only the header."""
    return [int(code) for pattern in (_CODEX_EXIT_RE, _CODEX_SHELL_EXIT_RE) for code in pattern.findall(header)]


def _codex_settled(value: dict) -> str | None:
    """State of an exact ``Promise.allSettled`` entry printed by a code-mode script.

    Only the exact entry shapes count, so tool JSON that merely has a
    ``status`` field is never read as a settled call.
    """
    status = value.get("status")
    if status == "fulfilled" and set(value) == {"status", "value"}:
        return status
    if status == "rejected" and set(value) == {"status", "reason"}:
        return status
    return None


def _codex_outcome_evidence(output: object, *, source_refs: list[dict]) -> dict:
    """Separate recorded exit/error facts from the legacy text-status heuristic."""
    pending = [(output, 0)]
    while pending:
        value, depth = pending.pop()
        if depth > 8:
            continue
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, (dict, list)):
                pending.append((decoded, depth + 1))
            elif _codex_header_exits(_codex_result_parts(value)[0]):
                return field_evidence("derived", basis="codex.recorded_exit_code", source_refs=source_refs)
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)
        elif isinstance(value, dict):
            settled = _codex_settled(value)
            if settled == "rejected":
                return field_evidence("derived", basis="codex.recorded_exit_or_error", source_refs=source_refs)
            if settled == "fulfilled":
                pending.append((value["value"], depth + 1))
                continue
            metadata = value.get("metadata")
            candidates = (value.get("exit_code"), metadata.get("exit_code") if isinstance(metadata, dict) else None)
            if any(isinstance(item, int) and not isinstance(item, bool) for item in candidates) or isinstance(value.get("isError"), bool):
                return field_evidence("derived", basis="codex.recorded_exit_or_error", source_refs=source_refs)
            if value.get("type") in ("input_text", "output_text", "text"):
                pending.append((value.get("text"), depth + 1))
            if isinstance(value.get("content"), list):
                pending.append((value["content"], depth + 1))
    return field_evidence(
        "estimated", basis="codex.output_status_heuristic",
        reason="The normalized status is inferred from result text; no structured exit or error flag was recorded.",
        source_refs=source_refs,
    )


def _codex_tool_status(output: object) -> str:
    """Read classic results and code-mode text blocks without inspecting stdout.

    Recent rollouts wrap tool results in ``input_text`` blocks. A code-mode
    invocation may report several shell results, directly or as
    ``Promise.allSettled`` entries; any nonzero exit or rejected entry fails
    that invocation. Exits come from structured fields or the runtime header
    before ``Output:``, and take precedence over incidental error wording.
    """
    pending = [(output, 0)]
    texts: list[str] = []
    exits: list[int] = []
    explicit_error = False
    explicit_success = False
    while pending:
        value, depth = pending.pop()
        if depth > 8:
            continue
        if isinstance(value, str):
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                decoded = None
            if isinstance(decoded, (dict, list)):
                pending.append((decoded, depth + 1))
                continue
            header, _body = _codex_result_parts(value)
            texts.append(header)
            exits.extend(_codex_header_exits(header))
            explicit_error |= bool(re.search(
                r"(?im)^(?:script failed\b|error executing code:|failed to spawn code-mode host\b)",
                header[:200],
            ))
        elif isinstance(value, list):
            pending.extend((item, depth + 1) for item in value)
        elif isinstance(value, dict):
            settled = _codex_settled(value)
            if settled == "rejected":
                explicit_error = True
                continue
            if settled == "fulfilled":
                pending.append((value["value"], depth + 1))
                continue
            metadata = value.get("metadata")
            for candidate in (value.get("exit_code"),
                              metadata.get("exit_code") if isinstance(metadata, dict) else None):
                if isinstance(candidate, int) and not isinstance(candidate, bool):
                    exits.append(candidate)
            explicit_error |= value.get("isError") is True
            explicit_success |= value.get("isError") is False
            if value.get("type") in ("input_text", "output_text", "text"):
                pending.append((value.get("text"), depth + 1))
            if isinstance(value.get("content"), list):
                pending.append((value["content"], depth + 1))
    if explicit_error or any(exits):
        return "error"
    if exits or explicit_success:
        return "success"
    for text in texts:
        if re.search(r"(?i)\b(?:error:|traceback \(most recent call last\))", text[:200]):
            return "error"
    return "success"


def _codex_spawn_info(meta: dict) -> dict:
    source = meta.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawned = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    return spawned if isinstance(spawned, dict) else {}


def _codex_declared_context_window(events: list[dict]) -> int | None:
    """First positive ``model_context_window`` the export declares, if any.

    Codex states its window on ``task_started`` (``payload.model_context_window``)
    and repeats it on every ``token_count`` (``payload.info.model_context_window``).
    No Codex message carries a model id, so this declaration is the only
    evidence of the real window size — without it every Codex run fell back to
    the 128k default while actually running in 258,400.
    """
    for event in events:
        if not isinstance(event, dict):
            continue
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        info = payload.get("info")
        for value in (
            payload.get("model_context_window"),
            info.get("model_context_window") if isinstance(info, dict) else None,
        ):
            if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
                return int(value)
    return None


def _codex_user_receipt(event: object, turn_id: object) -> list | None:
    """Return the content of the adjacent Desktop user submission, if recorded."""
    if not isinstance(event, dict) or event.get("type") != "event_msg":
        return None
    payload = event.get("payload")
    if not isinstance(payload, dict) or payload.get("type") != "item_completed":
        return None
    receipt_turn = payload.get("turn_id")
    if turn_id and receipt_turn and turn_id != receipt_turn:
        return None
    item = payload.get("item")
    if isinstance(item, dict) and item.get("type") == "UserMessage":
        content = item.get("content")
        if isinstance(content, list):
            return content
    return None


def _codex_message_parts(payload: dict, next_event: object) -> tuple[list[dict], bool]:
    """Retain protocol text and mark its source separately from user input."""
    user = payload.get("role") == "user"
    content = payload.get("content")
    content = content if isinstance(content, list) else []
    metadata = payload.get("internal_chat_message_metadata_passthrough")
    metadata = metadata if user and isinstance(metadata, dict) else {}
    kinds = metadata.get("content_item_kinds")
    aligned = isinstance(kinds, list) and len(kinds) == len(content)
    parts = []
    for index, item in enumerate(content):
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind in ("input_text", "output_text"):
            part = {"type": "text", "text": item.get("text", "")}
            if aligned and kinds[index] in _CODEX_CONTEXT_KINDS:
                part["synthetic"] = True
            parts.append(part)
        elif user and isinstance(kind, str) and kind in _CODEX_ATTACHMENTS:
            # A presence marker is enough for Tasks and avoids copying blobs or paths.
            part = {"type": _CODEX_ATTACHMENTS[kind]}
            if aligned and kinds[index] in _CODEX_CONTEXT_KINDS:
                part["synthetic"] = True
            parts.append(part)

    receipt = _codex_user_receipt(next_event, metadata.get("turn_id")) if user else None
    if receipt is None or (parts and all(part.get("synthetic") for part in parts)):
        return parts, False
    if not any(part["type"] in ("image", "file") for part in parts):
        for item in receipt:
            kind = item.get("type") if isinstance(item, dict) else None
            if isinstance(kind, str) and kind in _CODEX_ATTACHMENTS:
                parts.append({"type": _CODEX_ATTACHMENTS[kind]})
    return parts, True


def _convert_codex_to_internal(events: list[dict], *, source_path: str = "",
                               child_event_lists: dict[str, dict] | None = None,
                               child_warnings: list[str] | None = None,
                               normalize_member: Callable[[list[dict], str], dict] | None = None) -> dict:
    """Convert members and assemble the currently discovered Codex family."""
    normalize = normalize_member or _convert_codex_member
    result = normalize(events, source_path)
    if child_warnings:
        result["_load_warnings"] = [*child_warnings, *result["_load_warnings"]]
    if child_event_lists:
        _merge_codex_children(result, child_event_lists, result["info"]["id"], normalize)
    return result


def _convert_codex_member(events: list[dict], source_path: str = "", *, resume: dict | None = None,
                          seal: Callable[[dict, list[dict], int], None] | None = None) -> dict:
    """Convert Codex CLI JSONL events into the TrajViz internal format.

    Codex emits newline-delimited JSON with event types:
    - session_meta: session ID, cwd, model, version
    - turn_context: turn metadata
    - response_item: messages (user/assistant/developer), function_call, function_call_output, reasoning
    - event_msg: task_started, task_complete, token_count, agent_message

    We group these into "messages" matching the OpenCode internal format:
    each assistant turn = one message with parts (text, reasoning, tool calls).
    """
    events, history_warnings = own_codex_events(events)
    # The first owning header is authoritative; inherited histories can contain
    # another thread's header and must never replace the child's identity.
    meta = session_meta(events)
    model = (meta.get("model") if isinstance(meta.get("model"), str) else "") or next((
        event["payload"]["model"] for event in events
        if isinstance(event, dict) and event.get("type") == "turn_context"
        and isinstance(event.get("payload"), dict) and isinstance(event["payload"].get("model"), str)
    ), "")
    owner_id = meta.get("id", "")
    owner_parent = parent_thread_id(meta)
    agent_path = _codex_agent_path(meta)
    spawned = _codex_spawn_info(meta)
    depth = spawned.get("depth", 1 if owner_parent else 0) if isinstance(spawned, dict) else 0
    declared_window = _codex_declared_context_window(events)

    # Group events into assistant turns.
    # Pattern: user message → (reasoning → assistant text → function_calls → function_call_outputs)* → task_complete
    messages: list[dict] = []
    pending_tool_calls: dict[str, dict] = {}  # call_id -> function_call payload
    current_parts: list[dict] = []
    current_role = None
    current_timestamp = None
    current_tokens: dict | None = None
    current_token_evidence: dict | None = None
    current_text_refs: list[dict] = []
    current_raw_index: int | None = None
    current_model = model
    previous_cumulative_usage: dict | None = None
    previous_cumulative_source: dict | None = None
    previous_cumulative_ref: dict | None = None
    previous_usage_snapshot: tuple | None = None
    start = 0
    changed_from = 0
    if resume is not None and resume["seed"] == [model, declared_window] and resume["count"] <= len(events):
        # Only an already verified, completed prefix can supply this state.
        # Its stored messages precede the reversible EOF timing projections.
        start = resume["count"]
        messages = resume["messages"]
        changed_from = len(messages)
        current_model = resume["current_model"]
        previous_cumulative_usage = resume["cumulative_usage"]
        previous_cumulative_source = resume["cumulative_source"]
        previous_cumulative_ref = resume["cumulative_ref"]
        snapshot = resume["usage_snapshot"]
        previous_usage_snapshot = tuple(None if item is None else tuple(item) for item in snapshot) if snapshot is not None else None

    usage_fields = (
        "total_tokens", "input_tokens", "output_tokens",
        "reasoning_output_tokens", "cached_input_tokens",
    )

    def _usage_value(usage: dict, field: str) -> int | float:
        value = usage.get(field, 0)
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else 0

    def _flush_message():
        nonlocal current_parts, current_role, current_timestamp, current_tokens, current_raw_index
        nonlocal current_token_evidence, current_text_refs
        if current_parts and current_role:
            current_text_refs = _codex_refs(current_text_refs)
            info_block = {
                "role": current_role,
                "time": {"created": current_timestamp or 0},
                "modelID": current_model,
                "providerID": meta.get("model_provider", "openai"),
                "sessionID": owner_id, "parentSessionID": owner_parent,
                "sessionDepth": depth, "isSubAgent": bool(owner_parent),
                "agent": agent_path if owner_parent else "", "sourcePath": source_path,
                "rawIndex": current_raw_index if current_raw_index is not None else 0,
            }
            if current_tokens:
                info_block["tokens"] = current_tokens
            facts = capture_step_fields({"parts": current_parts}, format_id="codex")
            if current_token_evidence is not None:
                facts.update(current_token_evidence)
            facts["text"] = field_evidence(
                "partial" if len(current_text_refs) > 256 else "observed" if current_text_refs else "unavailable",
                basis="codex.response_content",
                reason=("Source references are limited to the first 256 native records." if len(current_text_refs) > 256
                        else None if current_text_refs else "No text or reasoning text was recorded for this message."),
                source_refs=current_text_refs[:256],
            )
            info_block["field_evidence"] = facts
            messages.append({"info": info_block, "parts": current_parts})
        current_parts = []
        current_role = None
        current_timestamp = None
        current_tokens = None
        current_token_evidence = None
        current_text_refs = []
        current_raw_index = None

    for raw_index in range(start, len(events)):
        event = events[raw_index]
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if etype == "turn_context" and isinstance(event.get("payload"), dict):
            candidate_model = event["payload"].get("model")
            if isinstance(candidate_model, str) and candidate_model:
                current_model = candidate_model
        ordinal = event.get("ordinal")
        event_index = ordinal if isinstance(ordinal, int) and not isinstance(ordinal, bool) else raw_index
        source_ref = _codex_ref(event_index, owner_id)
        # Codex records timestamps as ISO-8601 strings; the internal contract is
        # epoch milliseconds, so convert here (parse_steps and every timing
        # consumer discard non-numeric timestamps).
        ts = _iso_to_epoch_ms(event.get("timestamp"))

        if etype == "response_item":
            payload = event.get("payload", {}) if isinstance(event.get("payload"), dict) else {}
            item_type = payload.get("type", "")
            role = payload.get("role", "")

            if item_type == "message":
                next_event = events[raw_index + 1] if raw_index + 1 < len(events) else None
                parts, submitted = _codex_message_parts(payload, next_event)
                # A Desktop receipt confirms a new submission even if no assistant
                # message separated it from another user record.
                if current_parts and (role != current_role or submitted):
                    _flush_message()

                current_role = role
                if current_raw_index is None:
                    current_raw_index = event_index
                if not current_timestamp:
                    current_timestamp = ts
                current_parts.extend(parts)
                content = payload.get("content")
                if isinstance(content, list) and any(
                    isinstance(item, dict) and isinstance(item.get("text"), str) for item in content
                ):
                    current_text_refs.append(source_ref)

            elif item_type == "reasoning":
                # If we already have tool call parts, this reasoning starts a new turn
                has_tool_parts = any(p.get("type") in ("tool_call", "tool") for p in current_parts)
                if has_tool_parts and current_role == "assistant":
                    _flush_message()
                current_role = current_role or "assistant"
                if current_raw_index is None:
                    current_raw_index = event_index
                if not current_timestamp:
                    current_timestamp = ts
                summary = payload.get("summary", [])
                summary_text = " ".join(
                    s.get("text", "") for s in summary if isinstance(s, dict)
                ) if isinstance(summary, list) else ""
                current_parts.append({"type": "reasoning", "text": summary_text})
                if isinstance(summary, list) and any(isinstance(item, dict) and isinstance(item.get("text"), str) for item in summary):
                    current_text_refs.append(source_ref)

            elif item_type in ("function_call", "custom_tool_call"):
                if current_role != "assistant" and current_parts:
                    _flush_message()
                current_role = "assistant"
                if current_raw_index is None:
                    current_raw_index = event_index
                if not current_timestamp:
                    current_timestamp = ts

                call_id = payload.get("call_id", "")
                name = payload.get("name", "exec_command")
                args_str = payload.get("arguments") or payload.get("input") or "{}"
                try:
                    args = json.loads(args_str) if isinstance(args_str, str) else args_str
                except json.JSONDecodeError:
                    args = {"raw": args_str}
                if not isinstance(args, dict):
                    args = {"raw": args_str}

                # Determine tool name and build normalized input
                cmd = args.get("cmd") or args.get("command") or ""
                # The classic `shell` tool records argv (["bash", "-lc", "ls"]);
                # every downstream consumer treats a command as a shell string.
                if isinstance(cmd, list) and all(isinstance(x, str) for x in cmd):
                    cmd = shlex.join(cmd)
                elif not isinstance(cmd, str):
                    cmd = ""
                if not cmd and isinstance(args_str, str):
                    if name == "exec":
                        commands = _extract_codex_exec_commands(args_str)
                        cmd = " ; ".join(commands) if commands else args_str
                    elif name == "apply_patch":
                        # The JSON function tool wraps the patch as {"input": patch}.
                        body = args.get("input")
                        cmd = body if isinstance(body, str) and body else args_str
                tool_name = _classify_codex_command(name, cmd)
                normalized_input = _build_codex_tool_input(tool_name, cmd, args, name)
                # Keep the recorded working directory beside the normalized arguments.
                native_input = _codex_structured_output(args_str)
                workdir = native_input.get("workdir") if native_input is not None else None
                if not (isinstance(workdir, str) and 0 < len(workdir) <= 4096
                        and not re.search(r"[\x00-\x1f\x7f\ud800-\udfff]", workdir)):
                    workdir = None

                pending_tool_calls[call_id] = {
                    "name": name,
                    "tool_name": tool_name,
                    "call_id": call_id,
                    "input": normalized_input,
                    "native_input": native_input,
                    "namespace": payload.get("namespace"),
                    "ambiguous_call": call_id in pending_tool_calls,
                    "cmd": cmd,
                    "input_present": "arguments" in payload or "input" in payload,
                    "source_ref": _codex_ref(event_index, owner_id, call_id),
                    "workdir": workdir,
                }

            elif item_type in ("function_call_output", "custom_tool_call_output"):
                # An output can arrive after task_complete flushed the turn
                # (role/timestamp reset to None); restore them so the final
                # flush's role guard does not silently drop this part.
                current_role = current_role or "assistant"
                if current_raw_index is None:
                    current_raw_index = event_index
                current_timestamp = current_timestamp or ts
                call_id = payload.get("call_id", "")
                output = payload.get("output", "")
                tc = pending_tool_calls.pop(call_id, {})

                status = _codex_tool_status(output)
                facts = capture_tool_fields({"output": payload["output"]} if "output" in payload else {}, format_id="codex")
                result_ref = _codex_ref(event_index, owner_id, call_id)
                if tc.get("input_present"):
                    facts["tool_inputs"] = field_evidence(
                        "derived", basis="codex.normalized_tool_arguments", source_refs=[tc["source_ref"]],
                    )
                if "output" in payload:
                    facts["tool_outputs"]["source_refs"] = [result_ref]
                    facts["tool_outcomes"] = _codex_outcome_evidence(output, source_refs=[result_ref])

                metadata = {"native_tool_name": tc.get("name"), "field_evidence": facts}
                if tc.get("workdir"):
                    metadata["cwd"] = tc["workdir"]
                if tc:
                    metadata["_execution_evidence"] = _codex_execution_capture(
                        tc, output=output, result_ref=result_ref,
                        output_present="output" in payload and payload["output"] is not None,
                    )
                current_parts.append({
                    "type": "tool_call" if tc else "tool",
                    "tool_name": tc.get("tool_name", "Bash"),
                    "state": {"metadata": metadata},
                    "tool_id": call_id,
                    "status": status,
                    "input": tc.get("input", {}),
                    "output": output,
                })

        elif etype == "event_msg":
            payload = event.get("payload", {}) if isinstance(event.get("payload"), dict) else {}
            msg_type = payload.get("type", "")
            if msg_type == "token_count":
                # last_token_usage is the per-response delta. Codex can repeat an
                # identical notification, so use the cumulative + last snapshots
                # together to de-duplicate it. Cumulative counters alone are not a
                # safe key: parallel agents can report the same cumulative value
                # with different, legitimate last-usage deltas.
                usage = payload.get("info", {}) if isinstance(payload.get("info"), dict) else {}
                last_usage = usage.get("last_token_usage")
                cumulative = usage.get("total_token_usage")
                tu = None
                derived_usage = not isinstance(last_usage, dict)
                baseline = None
                cumulative_snapshot = (
                    tuple(_usage_value(cumulative, field) for field in usage_fields)
                    if isinstance(cumulative, dict) else None
                )
                last_snapshot = (
                    tuple(_usage_value(last_usage, field) for field in usage_fields)
                    if isinstance(last_usage, dict) else None
                )
                snapshot = (cumulative_snapshot, last_snapshot)
                if snapshot != (None, None):
                    if snapshot == previous_usage_snapshot:
                        # Equal numeric snapshots can differ in field presence:
                        # an omitted counter and a recorded zero both normalize
                        # to zero. Retain the stronger observation without
                        # charging the repeated notification a second time.
                        source_usage = last_usage if isinstance(last_usage, dict) else cumulative
                        if current_token_evidence is not None and isinstance(source_usage, dict):
                            repeated_facts = _codex_usage_evidence(
                                source_usage, source_refs=[source_ref], derived=derived_usage,
                            )
                            for key, fact in repeated_facts.items():
                                if current_token_evidence[key]["status"] == "unavailable" and fact["status"] != "unavailable":
                                    current_token_evidence[key] = fact
                        continue
                    previous_usage_snapshot = snapshot

                if isinstance(last_usage, dict):
                    tu = last_usage
                elif isinstance(cumulative, dict):
                    if previous_cumulative_usage is None or any(
                        _usage_value(cumulative, field)
                        < _usage_value(previous_cumulative_usage, field)
                        for field in usage_fields
                    ):
                        tu = cumulative
                    else:
                        baseline = previous_cumulative_source
                        tu = {
                            field: _usage_value(cumulative, field)
                            - _usage_value(previous_cumulative_usage, field)
                            for field in usage_fields
                        }

                refs = [source_ref]
                if baseline is not None and previous_cumulative_ref is not None:
                    refs.insert(0, previous_cumulative_ref)
                evidence_usage = last_usage if isinstance(last_usage, dict) else cumulative
                token_facts = (_codex_usage_evidence(evidence_usage, source_refs=refs, derived=derived_usage,
                                                    baseline=baseline)
                               if isinstance(evidence_usage, dict) else None)
                if isinstance(cumulative, dict):
                    previous_cumulative_usage = {
                        field: _usage_value(cumulative, field) for field in usage_fields
                    }
                    previous_cumulative_source = dict(cumulative)
                    previous_cumulative_ref = source_ref

                if isinstance(tu, dict):
                    token_delta = {
                        "total": _usage_value(tu, "total_tokens"),
                        "input": _usage_value(tu, "input_tokens"),
                        "output": _usage_value(tu, "output_tokens"),
                        "reasoning": _usage_value(tu, "reasoning_output_tokens"),
                        "cache": {"read": _usage_value(tu, "cached_input_tokens"), "write": 0},
                    }
                    # The prompt of THIS request (Codex input includes cached
                    # tokens). Occupancy needs the largest single request in the
                    # step, not the sum the usage totals rightly keep.
                    request_prompt = token_delta["input"]
                    request_cached = token_delta["cache"]["read"]
                    cache_recorded = (token_facts is not None
                                      and token_facts["tokens.cache_read"]["status"] in {"observed", "derived"}
                                      and 0 <= request_cached <= request_prompt)
                    new_peak = current_tokens is None or request_prompt > current_tokens.get("prompt_peak", 0)
                    if current_tokens is None:
                        current_tokens = token_delta
                        current_token_evidence = token_facts
                    else:
                        if current_token_evidence is not None and token_facts is not None:
                            for key, fact in token_facts.items():
                                previous = current_token_evidence[key]
                                known = {"observed", "derived"}
                                status = ("derived" if previous["status"] in known and fact["status"] in known
                                          else "unavailable" if previous["status"] == fact["status"] == "unavailable"
                                          else "partial")
                                refs = _codex_refs([*previous["source_refs"], *fact["source_refs"]])
                                if len(refs) > 256:
                                    status = "partial"
                                current_token_evidence[key] = field_evidence(
                                    status, basis="codex.message_usage_sum",
                                    reason=("Source references are limited to the first 256 native records." if len(refs) > 256
                                            else None if status == "derived" else "Not every response counter or source reference is available."),
                                    source_refs=refs[:256],
                                )
                        # A displayed step may contain several model responses
                        # (for example commentary followed by a tool call). Each
                        # response has its own last_token_usage delta, so retain
                        # all of them instead of replacing the earlier usage.
                        for field in ("total", "input", "output", "reasoning"):
                            current_tokens[field] += token_delta[field]
                        current_tokens["cache"]["read"] += token_delta["cache"]["read"]
                    if new_peak:
                        current_tokens["prompt_peak"] = request_prompt
                        if cache_recorded:
                            current_tokens["prompt_peak_cache_read"] = request_cached
                        else:
                            current_tokens.pop("prompt_peak_cache_read", None)
            elif msg_type == "task_complete":
                _flush_message()
                # Codex's own statement that the turn ended normally. Every
                # "did this run stop normally?" reader keys off the last assistant
                # step's finish, so record it as `stop`, the value the other
                # formats use. Only the turn's final assistant message is marked;
                # a rollout cut off before task_complete keeps an empty finish.
                # The event's timestamp is also the turn's only recorded end:
                # without it that message would run on to the next turn's start
                # and book the idle time between turns as its inference. A stamp
                # earlier than the message itself is no end at all.
                for prior_index in range(len(messages) - 1, -1, -1):
                    prior_info = messages[prior_index].get("info") or {}
                    if prior_info.get("role") == "user":
                        break
                    if prior_info.get("role") == "assistant":
                        changed_from = min(changed_from, prior_index)
                        prior_info.setdefault("finish", "stop")
                        turn_time = prior_info["time"]
                        created = turn_time.get("created")
                        if (isinstance(ts, int) and isinstance(created, (int, float))
                                and ts >= created):
                            turn_time.setdefault("completed", ts)
                            prior_info["field_evidence"]["duration"] = field_evidence(
                                "derived", basis="codex.turn_completion_interval", source_refs=[source_ref],
                                reason="Elapsed response-to-turn-completion timestamps are not a separately recorded model runtime.",
                            )
                        break

    if seal is not None and model and declared_window is not None and not pending_tool_calls and not current_parts:
        last = events[-1] if events else {}
        payload = last.get("payload") if isinstance(last, dict) and last.get("type") == "event_msg" else None
        if isinstance(payload, dict) and payload.get("type") == "task_complete":
            seal({"seed": [model, declared_window], "count": len(events),
                  "current_model": current_model, "cumulative_usage": previous_cumulative_usage,
                  "cumulative_source": previous_cumulative_source, "cumulative_ref": previous_cumulative_ref,
                  "usage_snapshot": ([None if item is None else list(item) for item in previous_usage_snapshot]
                                     if previous_usage_snapshot is not None else None)}, messages, changed_from)

    # Drain tool calls that never received a function_call_output (session
    # interrupted/truncated mid-command) so the final — often most diagnostic —
    # invocation is not silently dropped from the timeline.
    if pending_tool_calls:
        current_role = current_role or "assistant"
        for call_id, tc in pending_tool_calls.items():
            facts = capture_tool_fields({}, format_id="codex")
            if tc.get("input_present"):
                facts["tool_inputs"] = field_evidence(
                    "derived", basis="codex.normalized_tool_arguments", source_refs=[tc["source_ref"]],
                )
            metadata = {"native_tool_name": tc.get("name"), "field_evidence": facts,
                        "_execution_evidence": _codex_execution_capture(tc)}
            if tc.get("workdir"):
                metadata["cwd"] = tc["workdir"]
            current_parts.append({
                "type": "tool_call",
                "tool_name": tc.get("tool_name", "Bash"),
                "state": {"metadata": metadata},
                "tool_id": call_id,
                "status": "error",  # interrupted: call never produced an output
                "input": tc.get("input", {}),
                "output": "",
            })
        pending_tool_calls.clear()

    # Flush any remaining parts
    _flush_message()

    # Approximate each remaining completion as the next message's start so
    # per-step durations exist (Codex is single-session; parse_steps backfills
    # a final message left open from the session end timestamp). A completion
    # task_complete already recorded is never replaced: the next turn's start
    # would put the idle time between turns inside the earlier turn's step.
    for i in range(len(messages) - 1):
        cur_t = messages[i]["info"]["time"].get("created")
        nxt_t = messages[i + 1]["info"]["time"].get("created")
        if isinstance(cur_t, (int, float)) and isinstance(nxt_t, (int, float)) and nxt_t >= cur_t:
            if "completed" not in messages[i]["info"]["time"]:
                messages[i]["info"]["time"]["completed"] = nxt_t
                messages[i]["info"]["field_evidence"]["duration"] = field_evidence(
                    "estimated", basis="codex.next_message_boundary",
                    reason="The next message timestamp approximates completion and may include idle time.",
                )

    first_ts_iso = events[0].get("timestamp") if events and isinstance(events[0], dict) else None
    last_ts_iso = events[-1].get("timestamp") if events and isinstance(events[-1], dict) else None
    directory = meta.get("cwd", "") or ""
    start_ms = _iso_to_epoch_ms(first_ts_iso)
    end_ms = _iso_to_epoch_ms(last_ts_iso)
    total_duration = (
        round((end_ms - start_ms) / 1000.0, 3)
        if isinstance(start_ms, int) and isinstance(end_ms, int) else 0
    )
    total_tokens = sum(
        (m["info"].get("tokens") or {}).get("total", 0) for m in messages
    )

    # Build metadata
    info = {
        "id": owner_id,
        "slug": "",
        "projectID": "",
        "directory": directory,
        "title": "",
        "version": meta.get("cli_version", ""),
        "time": {"created": start_ms or 0, "updated": end_ms or 0},
    }

    result = {
        "info": info,
        "messages": messages,
        "metadata": {
            "session_id": owner_id,
            "directory": directory,
            "directory_name": directory.replace("\\", "/").rsplit("/", 1)[-1],
            "agent": "codex",
            "model": model,
            "context_window_limit": declared_window,
            "source": "codex",
            "model_provider": meta.get("model_provider", "openai"),
            "originator": meta.get("originator", "Codex CLI"),
            "server_version": meta.get("cli_version", ""),
            "timestamp_utc": first_ts_iso or "",
        },
        "timing": {
            "total_duration": total_duration,
            "started_at": first_ts_iso or "",
            "finished_at": last_ts_iso or "",
        },
        "output": {},
        "input": {},
        "token_usage": {"total_tokens": total_tokens},
        "stats": {},
        "_codex_format": True,
        "_load_warnings": history_warnings,
    }
    return result


def _merge_codex_children(result: dict, children: dict[str, dict], root_id: str,
                          normalize_member: Callable[[list[dict], str], dict]) -> None:
    """Merge verified child operations once; keep each owning session distinct."""
    messages = result["messages"]
    agents = []
    sessions = [{"id": root_id, "source_path": next((
        message["info"].get("sourcePath", "") for message in messages
    ), "")}]
    for identity, info in sorted(children.items()):
        child = normalize_member(info["events"], info.get("source_path", ""))
        result["_load_warnings"].extend(child.get("_load_warnings", []))
        meta = session_meta(info["events"])
        parent = info.get("parent_thread_id") or parent_thread_id(meta)
        if not child["messages"]:
            result["_load_warnings"].append(f"Codex child {identity} contained no own operations.")
            continue
        label = _codex_agent_path(meta) or identity
        spawned = _codex_spawn_info(meta)
        depth = spawned.get("depth") if isinstance(spawned, dict) else None
        if not isinstance(depth, int) or isinstance(depth, bool):
            depth = 1
        for message in child["messages"]:
            message["info"].update(sessionID=identity, parentSessionID=parent,
                                   sessionDepth=depth, agent=label, isSubAgent=True)
        # Retain this thread's own final bound before global interleaving;
        # the parent's later completion is not the child's duration.
        final_time = child["messages"][-1]["info"].get("time", {})
        child_end = _iso_to_epoch_ms(child.get("timing", {}).get("finished_at"))
        created = final_time.get("created")
        if isinstance(created, (int, float)) and isinstance(child_end, int) and child_end >= created:
            final_time.setdefault("completed", child_end)
        messages.extend(child["messages"])
        agents.append({"agent_id": identity, "agent_path": label,
                       "parent_agent_id": "" if parent == root_id else parent,
                       "session_id": identity, "parent_session_id": parent, "session_depth": depth,
                       "source_path": info.get("source_path", ""), "model": child["metadata"].get("model", ""),
                       "spawned_by": ""})
        sessions.append({"id": identity, "parent_thread_id": parent,
                         "source_path": info.get("source_path", ""), "sha256": info.get("sha256", ""),
                         "history_start_ordinal": meta.get("subagent_history_start_ordinal")})
    # Explicit tool-result identifiers correlate a logical spawn with its child.
    # Canonical task names are unique only within their verified parent thread.
    for message in messages:
        caller = message["info"].get("sessionID")
        for part in message.get("parts", []):
            if str(part.get("tool_name", "")).split(".")[-1] != "spawn_agent":
                continue
            output = part.get("output")
            try:
                output = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                continue
            if not isinstance(output, dict):
                continue
            target = output.get("agent_id") or output.get("thread_id") or output.get("task_name")
            matches = [agent for agent in agents if agent["parent_session_id"] == caller
                       and target in (agent["agent_id"], agent["agent_path"])]
            if len(matches) == 1:
                agent = matches[0]
                agent["spawned_by"] = part.get("tool_id", "")
                part.setdefault("state", {}).setdefault("metadata", {}).update(
                    sessionId=agent["agent_id"], parentSessionId=caller,
                )
    messages.sort(key=lambda message: (
        message["info"].get("time", {}).get("created", 0),
        message["info"].get("sessionID", ""), message["info"].get("rawIndex", 0),
    ))
    result["_codex_sub_agents"] = agents
    result["_codex_sessions"] = sessions
    result["metadata"]["sub_agent_count"] = len(agents)
    result["token_usage"]["total_tokens"] = sum((message["info"].get("tokens") or {}).get("total", 0)
                                               for message in messages)
    result["_load_warnings"] = list(dict.fromkeys(result["_load_warnings"]))

def _extract_codex_exec_commands(source: str) -> list[str]:
    """Extract literal quoted ``cmd`` values without evaluating code-mode input."""
    if not isinstance(source, str):
        return []
    pattern = re.compile(r"""(?:["']?cmd["']?)\s*:\s*("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
    commands = []
    for match in pattern.finditer(source):
        literal = match.group(1)
        try:
            command = json.loads(literal) if literal.startswith('"') else ast.literal_eval(literal)
        except (ValueError, SyntaxError, RecursionError):
            continue
        if isinstance(command, str):
            commands.append(command)
    return commands


def _classify_codex_command(func_name: str, cmd: str) -> str:
    """Map a Codex exec_command to a TrajViz tool name.

    Codex uses exec_command for everything; we infer the intent from the command.
    """
    func_lower = str(func_name).lower().strip()
    cmd_lower = str(cmd).lower().strip()

    if func_lower == "apply_patch" or "tools.apply_patch" in cmd_lower:
        return "Write"
    if not cmd_lower and func_lower not in ("exec", "exec_command"):
        # Preserve non-shell Codex tools (for example spawn_agent or wait)
        # instead of flattening every call into an empty Bash command.
        return str(func_name) or "Bash"

    # Direct cat redirection writes stdin; it must not enter the Read branch.
    if cmd_lower.startswith(("cat >", "cat >>")):
        return "Write"

    # File reading
    if any(cmd_lower.startswith(p) for p in ["cat ", "head ", "tail ", "sed -n", "less "]):
        return "Read"
    if cmd_lower.startswith("rg ") or cmd_lower.startswith("grep "):
        return "Grep"
    if cmd_lower.startswith("find ") or cmd_lower.startswith("ls "):
        return "Glob"

    # File writing
    for pattern in ["cat >", "cat >>", "tee ", "echo >", "echo >>",
                     "sed -i", "patch ", "git apply"]:
        if pattern in cmd_lower:
            return "Write"

    # Test, git, python, and all other shell commands are Bash
    return "Bash"


def _search_input(parts: list[str]) -> tuple[str, str]:
    pattern, paths = _search_operands(parts)
    return pattern, paths[-1] if paths else ""


def _build_codex_tool_input(
    tool_name: str,
    cmd: str,
    raw_args: dict,
    func_name: str = "",
) -> dict:
    """Build a normalized input dict for Codex commands.

    Maps the raw Codex exec_command args into the format that
    canonical.py expects for each tool type:
    - Read: {"file_path": "..."}
    - Write: {"file_path": "..."}
    - Grep/Glob: {"pattern": "...", "path": "..."}
    - Bash: {"command": "..."}
    """
    raw_text = raw_args.get("raw", "") if isinstance(raw_args, dict) else ""

    if tool_name in ("Read",):
        segments = _shell_segments(cmd)
        parts = segments[0] if segments else []
        operands = _read_operands(parts)
        return {"file_path": operands[-1] if operands else "", "command": cmd}

    elif tool_name in ("Write",):
        # Extract file path from: sed -i, cat >, patch, git apply. A moved
        # patch touches its Update File source and its Move to destination.
        patch_files = list(dict.fromkeys(
            path.strip() for path in re.findall(
                r"^\*\*\* (?:(?:Add|Update|Delete) File|Move to): (.+)$",
                cmd,
                flags=re.MULTILINE,
            ) if path.strip()
        ))
        if patch_files:
            file_path = patch_files[0]
        else:
            segments = _shell_segments(cmd)
            parts = segments[0] if segments else []
            file_path = ""
            for index, token in enumerate(parts):
                if token in {">", ">>", "1>", "1>>"} and index + 1 < len(parts):
                    file_path = parts[index + 1]
                    break
                match = re.match(r"^(?:1)?>>?(.+)$", token)
                if match:
                    file_path = match[1]
                    break
            if not file_path:
                for p in reversed(parts):
                    if not p.startswith("-") and ("." in p or "/" in p):
                        file_path = p
                        break
        result = {"file_path": file_path, "command": cmd}
        if len(patch_files) > 1:
            # One patch can touch several files; file_path stays the first.
            result["file_paths"] = patch_files
        if str(func_name).lower() == "apply_patch" or cmd.startswith("*** Begin Patch"):
            result["patch"] = raw_text or cmd
        return result

    elif tool_name in ("Grep",):
        segments = _shell_segments(cmd)
        pattern, path = _search_input(segments[0] if segments else [])
        return {"pattern": pattern, "path": path, "command": cmd}

    elif tool_name in ("Glob",):
        segments = _shell_segments(cmd)
        parts = segments[0] if segments else []
        if parts and parts[0].rsplit("/", 1)[-1] == "find":
            rest = parts[1:]
            while rest and rest[0] in {"-H", "-L", "-P"}:
                rest = rest[1:]
            path = rest[0] if rest and not rest[0].startswith("-") else ""
        else:
            operands = _command_operands(parts, frozenset({"-I", "--ignore", "--hide", "--sort", "--format", "--time-style", "--block-size", "-T", "--tabsize", "-w", "--width"}))
            path = operands[-1] if operands else ""
        return {"path": path, "command": cmd}

    else:
        # Bash — pass cmd as "command" so canonical.py can parse it
        if not cmd and isinstance(raw_args, dict) and raw_args:
            return dict(raw_args)
        result = {"command": cmd}
        if raw_text and raw_text != cmd:
            result["raw_input"] = raw_text
        return result
