"""DeepSeek Harness JSONL / zip export → internal trajectory."""

import io
import hashlib
import json
import math
import os
import re
import zipfile
import zlib
from dataclasses import dataclass
from datetime import datetime, UTC
from typing import Any

from ...errors import LoadError
from .common import as_text, decode_session_text
from .parse import _JSONL_LINE_RE, _normalize_payload, _parse_trajectory_text
from ..import_report import manifest_member
from ..native_evidence import capture_step_fields, capture_tool_fields, field_evidence

# DeepSeek Harness tools are lowercase with JSON-string arguments. Map them
# onto the Claude Code / OpenCode vocabulary so file-interaction charts,
# TodoWrite plan tracking, and spawn annotation work without extra aliases.
_DSH_TOOL_NAMES = {
    "bash": "Bash",
    "read": "Read",
    "write": "Write",
    "edit": "Edit",
    "glob": "Glob",
    "grep": "Grep",
    "todo_write": "TodoWrite",
    "subagent": "Agent",
    "subagent_fork": "Agent",
}


def _dsh_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return 0
    return int(value)


def _dsh_event_ts_ms(event: dict) -> int | None:
    """Epoch-ms from a DSH event envelope (``time`` / packed ``time0`` / header)."""
    for key in ("time", "time0", "createdAt"):
        value = event.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
            return int(value)
    return None


def _dsh_event_seq(event: dict) -> int | None:
    for key in ("seq", "seq0"):
        value = event.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return value
        if isinstance(value, float) and math.isfinite(value) and value == int(value):
            return int(value)
    return None


def _dsh_coerce_seed_length(value: Any) -> int:
    """Positive int from JSON ``seedLength`` (int, whole float, or numeric string)."""
    if isinstance(value, bool) or value is None:
        return 0
    if isinstance(value, int):
        return value if value > 0 else 0
    if isinstance(value, float):
        if math.isfinite(value) and value == int(value):
            return _dsh_coerce_seed_length(int(value))
        return 0
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return 0
        try:
            if any(marker in text.lower() for marker in (".", "e")):
                return _dsh_coerce_seed_length(float(text))
            return _dsh_coerce_seed_length(int(text))
        except ValueError:
            return 0
    return 0


def _dsh_drop_seed_prefix(events: list[dict], seed_length: Any) -> list[dict]:
    """Drop a forked child's inherited parent prefix.

    Persisted DSH child logs copy the parent's events and keep their original
    ``seq`` values; ``seedLength`` is the first seq that belongs to the child.
    Compact fixtures without seq numbers treat ``seedLength`` as a slice index.
    """
    seed_length = _dsh_coerce_seed_length(seed_length)
    if seed_length <= 0:
        return events
    seqs = [_dsh_event_seq(event) for event in events]
    if any(seq is not None for seq in seqs):
        return [event for event, seq in zip(events, seqs, strict=False) if seq is not None and seq >= seed_length]
    return events[seed_length:]


def _dsh_iter_content(content: Any):
    if isinstance(content, str):
        if content:
            yield {"type": "text", "text": content}
        return
    if isinstance(content, dict):
        yield content
        return
    if not isinstance(content, list):
        return
    for item in content:
        if isinstance(item, str):
            if item:
                yield {"type": "text", "text": item}
        elif isinstance(item, dict):
            yield item


def _dsh_blocks_text(content: Any) -> str:
    chunks: list[str] = []
    for item in _dsh_iter_content(content):
        ctype = item.get("type")
        if ctype in ("text", "reasoning"):
            text = item.get("text") or ""
            if text:
                chunks.append(str(text))
        elif ctype in ("tool-result", "tool_result"):
            nested = _dsh_blocks_text(item.get("content"))
            if nested:
                chunks.append(nested)
    return "\n".join(chunks)


def _dsh_parse_args(raw: Any) -> dict:
    if isinstance(raw, dict):
        return dict(raw)
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw} if raw else {}
        if isinstance(parsed, dict):
            return parsed
        return {"raw": parsed}
    if raw is None:
        return {}
    return {"raw": raw}


def _dsh_normalize_tool(name: str, arguments: Any) -> tuple[str, dict]:
    raw_name = name or "?"
    canonical = _DSH_TOOL_NAMES.get(str(raw_name).lower(), raw_name)
    args = _dsh_parse_args(arguments)
    if canonical in ("Read", "Write", "Edit") and "file_path" not in args:
        if "path" in args:
            args["file_path"] = args["path"]
        elif "filePath" in args:
            args["file_path"] = args["filePath"]
    if canonical == "Bash" and "command" not in args and "cmd" in args:
        args["command"] = args["cmd"]
    return canonical, args


def _dsh_tool_part(name: Any, arguments: Any, call_id: str) -> dict:
    tool_name, tool_input = _dsh_normalize_tool(
        name if isinstance(name, str) and name else "?",
        arguments,
    )
    recorded_args = arguments
    if isinstance(arguments, str):
        try:
            recorded_args = json.loads(arguments)
        except (ValueError, RecursionError):
            recorded_args = None
    fields = capture_tool_fields({"input": tool_input} if isinstance(recorded_args, dict) else {}, format_id="dsh")
    if arguments is not None and not isinstance(recorded_args, dict):
        fields["tool_inputs"] = field_evidence(
            "unavailable", basis="dsh_tool_arguments", reason="tool_arguments_invalid_or_unsupported",
        )
    return {
        "type": "tool_call",
        "tool_name": tool_name,
        "tool_id": call_id,
        "status": "pending",
        "input": tool_input,
        "output": "",
        "state": {
            "status": "pending",
            "input": tool_input,
            "output": "",
            "metadata": {"field_evidence": fields},
        },
        "metadata": {},
    }


def _dsh_stamp_tool_start(part: dict, ts: int | None) -> None:
    if not ts:
        return
    state = part.setdefault("state", {})
    if not isinstance(state, dict):
        return
    time_info = state.setdefault("time", {})
    if isinstance(time_info, dict) and "start" not in time_info:
        time_info["start"] = ts


def _dsh_apply_tool_result(
    part: dict,
    output: str,
    is_error: bool,
    ts: int | None,
    *,
    session_id: str,
    source_result: dict | None = None,
) -> None:
    status = "error" if is_error else "success"
    part["output"] = output
    part["status"] = status
    if is_error:
        part["error"] = output
    state = part.setdefault("state", {})
    if isinstance(state, dict):
        state["status"] = status
        state["output"] = output
        if ts:
            time_info = state.setdefault("time", {})
            if isinstance(time_info, dict):
                time_info["end"] = ts
                start = time_info.get("start")
                if isinstance(start, (int, float)) and not isinstance(start, bool) and start <= ts:
                    state.setdefault("metadata", {})["totalDurationMs"] = ts - start
        _dsh_capture_tool_result(state, output, source_result)
    child_id = _dsh_child_session_id_from_output(output)
    if not child_id:
        return
    for meta in (
        part.setdefault("metadata", {}),
        part.get("state", {}).setdefault("metadata", {}) if isinstance(part.get("state"), dict) else {},
    ):
        if isinstance(meta, dict):
            meta["sessionId"] = child_id
            if session_id:
                meta["parentSessionId"] = session_id


_DSH_JOB_EXIT_RE = re.compile(r"\bexit\s+code:\s*(-?\d+)\b", re.IGNORECASE)
_DSH_OUTPUT_EXIT_RE = re.compile(r"(?:^|\n)\[exit code:\s*(-?\d+)\]\s*\Z")


def _dsh_parse_exit_code_detail(detail: Any) -> int | None:
    if isinstance(detail, int) and not isinstance(detail, bool):
        return detail
    if not isinstance(detail, str):
        return None
    match = _DSH_JOB_EXIT_RE.search(detail)
    return int(match.group(1)) if match else None


def _dsh_parse_exit_code_output(output: str) -> int | None:
    if not output:
        return None
    match = _DSH_OUTPUT_EXIT_RE.search(output)
    return int(match.group(1)) if match else None


def _dsh_apply_exit_code(part: dict, exit_code: int, *, basis: str) -> None:
    """Record a Bash exit code and surface non-zero exits as tool errors."""
    state = part.setdefault("state", {})
    if isinstance(state, dict):
        metadata = state.setdefault("metadata", {})
        if isinstance(metadata, dict):
            metadata["exit"] = exit_code
            if exit_code != 0:
                metadata.setdefault("field_evidence", {})["tool_outcomes"] = field_evidence(
                    "observed" if basis == "dsh_job_settled_exit_code" else "derived",
                    basis=basis,
                )
        if exit_code != 0:
            state["status"] = "error"
            if not state.get("error"):
                state["error"] = state.get("output") or f"Command exited with code {exit_code}"
    if exit_code != 0:
        part["status"] = "error"
        if not part.get("error"):
            part["error"] = part.get("output") or f"Command exited with code {exit_code}"


def _dsh_capture_tool_result(state: dict, output: str, source_result: dict | None) -> None:
    """Capture result presence without inventing invocation clocks or ancestry."""
    metadata = state.setdefault("metadata", {})
    fields = metadata.setdefault("field_evidence", capture_tool_fields({}, format_id="dsh"))
    result = source_result if isinstance(source_result, dict) else {}
    message = result.get("message") if isinstance(result.get("message"), dict) else {}
    content = message.get("content")
    if _dsh_has_recorded_text(content):
        fields["tool_outputs"] = capture_tool_fields({"output": output}, format_id="dsh")["tool_outputs"]
    elif isinstance(result.get("error"), dict) and output:
        fields["tool_outputs"] = field_evidence("derived", basis="dsh_recorded_error_summary")
    else:
        fields["tool_outputs"] = field_evidence(
            "unavailable", basis="dsh_tool_result", reason="tool_output_not_recorded_or_unsupported",
        )
    explicit = type(message.get("isError")) is bool or bool(result.get("error"))
    explicit = explicit or any(type(item.get("isError")) is bool for item in _dsh_iter_content(content)
                               if item.get("type") in {"tool-result", "tool_result"})
    fields["tool_outcomes"] = field_evidence(
        "observed" if explicit else "derived", basis="dsh_recorded_error_flag" if explicit else "dsh_result_envelope",
        reason=None if explicit else "legacy_outcome_inferred_from_result_without_error_flag",
    )
    clock = state.get("time") if isinstance(state.get("time"), dict) else {}
    fields["duration"] = capture_tool_fields(
        {f"time_{key}": clock[key] for key in ("start", "end") if key in clock}, format_id="dsh",
    )["duration"]


def _dsh_extract_usage(usage: Any) -> dict | None:
    """Map DSH usage {inputTokens, outputTokens, cacheReadTokens, reasoningTokens}."""
    if not isinstance(usage, dict):
        return None
    inp = _dsh_int(usage.get("inputTokens", usage.get("input", 0)))
    out = _dsh_int(usage.get("outputTokens", usage.get("output", 0)))
    reasoning_raw = usage.get("reasoningTokens", usage.get("reasoning"))
    reasoning = _dsh_int(reasoning_raw)
    cache_read = _dsh_int(usage.get("cacheReadTokens", usage.get("cacheRead", 0)))
    cache_write = _dsh_int(usage.get("cacheWriteTokens", usage.get("cacheWrite", 0)))
    # Reasoning is a breakdown of output tokens, not an additional population.
    component_total = inp + out + cache_read + cache_write
    vendor_total = _dsh_int(usage.get("totalTokens", usage.get("total", 0)))
    total = max(component_total, vendor_total)
    if not any((total, inp, out, reasoning, cache_read, cache_write)):
        return None
    return {
        "total": total,
        "input": inp,
        "output": out,
        **({"reasoning": reasoning} if isinstance(reasoning_raw, (int, float))
           and not isinstance(reasoning_raw, bool) and math.isfinite(reasoning_raw) else {}),
        "cache": {"read": cache_read, "write": cache_write},
    }


def _dsh_has_recorded_text(value: Any) -> bool:
    """Whether a result records text, including a deliberately empty result."""
    if isinstance(value, str):
        return True
    if isinstance(value, list):
        return not value or any(_dsh_has_recorded_text(item) for item in value)
    if isinstance(value, dict):
        if value.get("type") in {"text", "reasoning"}:
            return isinstance(value.get("text"), str)
        if value.get("type") in {"tool-result", "tool_result"} and "content" in value:
            return _dsh_has_recorded_text(value["content"])
    return False


def _dsh_message_fields(usage: Any, content: Any, created: int | None, completed: int | None = None) -> dict:
    """Capture source usage before absent components become numeric zeroes."""
    usage = usage if isinstance(usage, dict) else {}
    aliases = {
        "total": ("totalTokens", "total"), "input": ("inputTokens", "input"),
        "output": ("outputTokens", "output"), "reasoning": ("reasoningTokens", "reasoning"),
        "cache_read": ("cacheReadTokens", "cacheRead"), "cache_write": ("cacheWriteTokens", "cacheWrite"),
    }
    flat = {}
    for key, choices in aliases.items():
        present = next((alias for alias in choices if alias in usage), None)
        if present is not None:
            flat[key] = usage[present]
    given = {"tokens": flat, "parts": list(_dsh_iter_content(content))}
    if created is not None:
        given["time_created_ms"] = created
    if completed is not None:
        given["time_completed_ms"] = completed
    fields = capture_step_fields(given, format_id="dsh")
    required = ("input", "output", "cache_read", "cache_write")
    valid = [key for key in required if isinstance(flat.get(key), (int, float))
             and not isinstance(flat[key], bool) and math.isfinite(flat[key]) and flat[key] >= 0]
    normalized_total = (_dsh_extract_usage(usage) or {}).get("total", 0)
    raw_total = flat.get("total")
    total_observed = (isinstance(raw_total, (int, float)) and not isinstance(raw_total, bool)
                      and math.isfinite(raw_total) and raw_total >= 0 and _dsh_int(raw_total) == normalized_total)
    if not total_observed and valid:
        complete = len(valid) == len(required)
        fields["tokens.total"] = field_evidence(
            "derived" if complete else "partial", basis="dsh_disjoint_usage_components",
            reason=None if complete else "usage_components_missing_or_invalid",
        )
    return fields


def _dsh_child_session_id_from_output(output: str) -> str:
    if not isinstance(output, str) or not output:
        return ""
    match = re.search(r"started subagent\s+(\S+)", output, flags=re.IGNORECASE)
    if not match:
        return ""
    return match.group(1).rstrip(".,;")


def _dsh_is_human_user_source(source: Any) -> bool:
    """True when a ``user/message`` is a human prompt, not a runtime notice.

    DSH tags sandbox snapshots as ``plugin`` and background-child notices as
    ``subagent-report`` / ``subagent-settled``. Compact fixtures omit ``kind``.
    """
    if not isinstance(source, dict):
        return True
    kind = source.get("kind")
    if not isinstance(kind, str) or not kind:
        return True
    return kind == "user"


def _dsh_tool_result_payload(data: dict) -> tuple[str, str, bool]:
    """Return ``(call_id, output_text, is_error)`` from a ``tool/result`` event."""
    message = data.get("message") if isinstance(data.get("message"), dict) else {}
    call_id = str(message.get("toolCallId") or "")
    source = message.get("source")
    if isinstance(source, dict) and source.get("callId"):
        call_id = str(source.get("callId"))
    is_error = bool(message.get("isError") or data.get("error"))
    chunks: list[str] = []
    for item in _dsh_iter_content(message.get("content")):
        if item.get("type") in ("tool-result", "tool_result"):
            if not call_id and item.get("toolCallId"):
                call_id = str(item.get("toolCallId"))
            if item.get("isError"):
                is_error = True
            text = _dsh_blocks_text(item.get("content"))
            if text:
                chunks.append(text)
        elif item.get("type") in ("text", "reasoning") and item.get("text"):
            chunks.append(str(item.get("text")))
    output = "\n".join(chunks)
    if not output and isinstance(data.get("error"), dict):
        err = data["error"]
        name = err.get("name") or err.get("code") or "error"
        output = str(name)
        is_error = True
    return call_id, output, is_error


# A failed model request writes no ``assistant/message``: its failed attempt
# or ``turn/end`` is the only trace, and the helpers below read it.


def _dsh_turn(data: dict) -> int | None:
    turn = data.get("turn")
    return turn if isinstance(turn, int) and not isinstance(turn, bool) else None


def _dsh_attempt_finish_reason(data: dict) -> Any:
    """The ``reason`` of an ``assistant/attempt`` or ``assistant/message`` finish chunk."""
    stream = data.get("stream")
    for entry in reversed(stream) if isinstance(stream, list) else ():
        chunk = entry.get("chunk") if isinstance(entry, dict) else None
        if isinstance(chunk, dict) and chunk.get("type") == "finish":
            return chunk.get("reason")
    return None


def _dsh_finish_kind(reason: Any) -> str:
    """Normalize a DSH finish / turn-end reason into TrajViz's step finish label."""
    kind = reason.get("kind") if isinstance(reason, dict) else reason
    if not isinstance(kind, str):
        return ""
    norm = kind.strip().lower()
    if not norm:
        return ""
    if norm in ("stop", "completed", "end_turn"):
        return "stop"
    if norm in ("tool-calls", "tool_calls", "tool_use"):
        return "tool-calls"
    if norm in ("length", "max_tokens"):
        return "length"
    if norm in ("interrupted", "aborted", "cancelled", "canceled"):
        return "interrupted"
    if norm in ("error", "failed"):
        return "error"
    return kind.strip()


def _dsh_failure_code(reason: Any) -> str | None:
    """The error code when a finish or ``turn/end`` *reason* is an error, else None.

    An attempt's finish chunk keeps the details under ``failure``, a
    ``turn/end`` under ``error``. A reason without details is still a failure,
    with the code ``unknown``. The recorded message is not read: see
    :func:`_dsh_failure_texts`.
    """
    if not isinstance(reason, dict) or reason.get("kind") != "error":
        return None
    details = next((value for value in (reason.get("failure"), reason.get("error"))
                    if isinstance(value, dict)), {})
    return as_text(details.get("code")).strip() or "unknown"


def _dsh_failure_texts(turn: int | None, code: str) -> tuple[str, str]:
    """The step text and the load warning for one failed model request.

    Both name the recorded code, never the recorded message: the message can
    come from the provider, and provider messages can carry URLs, hostnames,
    keys or response bodies, which TrajViz's error texts never repeat. The
    code (for example ``NO_ADAPTER``) already says which failure it was.
    """
    turn_label = "?" if turn is None else turn
    return f"Model request failed ({code})", f"DSH turn {turn_label} ended with error {code}"


def _dsh_headless_to_messages(
    events: list[dict],
    *,
    warnings: list[str] | None = None,
) -> tuple[dict, list[dict], str, str, str]:
    """Convert ``dsh headless --json`` NDJSON run events into internal messages."""
    header = events[0] if events and isinstance(events[0], dict) else {}
    session_id = str(header.get("sessionId") or "")
    cwd = str(header.get("cwd") or "")
    session: dict[str, Any] = {"type": "session", "id": session_id, "cwd": cwd}

    messages: list[dict] = []
    pending_tools: dict[str, dict] = {}
    current_parts: list[dict] = []
    current_has_tools = False
    in_step = False
    last_text = ""

    def _flush(usage: Any = None, *, finish: str = "") -> None:
        nonlocal current_parts, current_has_tools, in_step, last_text
        if not current_parts and not usage:
            in_step = False
            return
        tokens = _dsh_extract_usage(usage)
        step_finish = finish or ("tool-calls" if current_has_tools else "stop")
        source_content = [
            {"type": p["type"], "text": p.get("text", "")}
            for p in current_parts
            if p.get("type") in ("text", "reasoning")
        ]
        fields = _dsh_message_fields(usage, source_content, None, None)
        info: dict[str, Any] = {
            "role": "assistant",
            "time": {"created": 0},
            "sessionID": session_id,
            "isSubAgent": False,
            "agent": "",
            "finish": step_finish,
            "field_evidence": fields,
        }
        if cwd:
            info["path"] = {"cwd": cwd}
        if tokens:
            info["tokens"] = tokens
        messages.append({"info": info, "parts": current_parts})
        for p in reversed(current_parts):
            if p.get("type") == "text" and p.get("text"):
                last_text = str(p["text"])
                break
        current_parts = []
        current_has_tools = False
        in_step = False

    for event in events[1:]:
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if etype == "status":
            phase = event.get("phase")
            if phase == "step_start":
                if in_step:
                    _flush()
                in_step = True
            elif phase == "step_end":
                _flush(usage=event.get("usage"))
            elif phase == "turn_end":
                if in_step:
                    _flush()
                reason = event.get("reason")
                code = _dsh_failure_code(reason)
                if code:
                    turn = _dsh_turn(event)
                    text_msg, warning = _dsh_failure_texts(turn, code)
                    fields = _dsh_message_fields(None, None, None, None)
                    fields["text"] = field_evidence("derived", basis="dsh_recorded_failure_summary")
                    messages.append({
                        "info": {
                            "role": "assistant", "time": {"created": 0}, "sessionID": session_id,
                            "isSubAgent": False, "agent": "", "finish": "error",
                            "field_evidence": fields, **({"path": {"cwd": cwd}} if cwd else {}),
                        },
                        "parts": [{"type": "text", "text": text_msg}],
                    })
                    if warnings is not None:
                        warnings.append(warning)
                else:
                    turn_finish = _dsh_finish_kind(reason)
                    if turn_finish and messages and messages[-1]["info"].get("role") == "assistant":
                        messages[-1]["info"]["finish"] = turn_finish
            continue
        if etype == "thinking":
            text_val = event.get("text")
            if isinstance(text_val, str) and text_val:
                in_step = True
                current_parts.append({"type": "reasoning", "text": text_val})
            continue
        if etype == "text":
            text_val = event.get("text")
            if isinstance(text_val, str) and text_val:
                in_step = True
                current_parts.append({"type": "text", "text": text_val})
            continue
        if etype == "tool_call":
            in_step = True
            current_has_tools = True
            call_id = str(event.get("callId") or "")
            part = _dsh_tool_part(event.get("tool") or "?", event.get("input"), call_id)
            current_parts.append(part)
            if call_id:
                pending_tools[call_id] = part
            continue
        if etype == "tool_result":
            call_id = str(event.get("callId") or "")
            raw_res = event.get("result")
            output = raw_res if isinstance(raw_res, str) else (
                json.dumps(raw_res, ensure_ascii=False) if raw_res is not None else ""
            )
            status_val = str(event.get("status") or "").lower()
            is_error = bool(event.get("isError")) or status_val in ("error", "failed")
            part = pending_tools.pop(call_id, None) if call_id else None
            source_payload = {"message": {"content": [{"type": "text", "text": output}], "isError": is_error}}
            if part is not None:
                _dsh_apply_tool_result(part, output, is_error, None, session_id=session_id, source_result=source_payload)
                if part.get("tool_name") == "Bash":
                    exit_code = _dsh_parse_exit_code_output(output)
                    if exit_code is not None:
                        _dsh_apply_exit_code(part, exit_code, basis="dsh_bash_output_exit_code")
            continue
        if etype == "final":
            if in_step:
                _flush()
            text_val = event.get("text")
            if isinstance(text_val, str) and text_val and text_val != last_text:
                current_parts = [{"type": "text", "text": text_val}]
                _flush(finish="stop")
            continue

    if in_step:
        _flush(finish="tool-calls" if current_has_tools else "")

    for part in pending_tools.values():
        if part.get("status") == "pending":
            part["status"] = "error"
            state = part.get("state")
            if isinstance(state, dict):
                state["status"] = "error"
                state.setdefault("metadata", {}).setdefault("field_evidence", {})["tool_outcomes"] = field_evidence(
                    "unavailable", basis="dsh_unfinished_tool", reason="tool_result_not_recorded",
                )

    return session, messages, "", "", ""


def _dsh_session_to_messages(
    events: list[dict],
    *,
    warnings: list[str] | None = None,
) -> tuple[dict, list[dict], str, str, str]:
    """Convert one DSH session's events into internal messages.

    Returns ``(session_header, messages, last_model, last_provider, title)``.

    A model request that failed -- an ``assistant/attempt`` whose finish reason
    is an error, or a ``turn/end`` error that no such attempt in that turn
    already shows -- becomes an assistant message with ``finish == "error"``,
    which ``step_errors`` counts as a system error, and its warning is added
    to *warnings*. Without it a run whose only request failed looked healthy.
    """
    from .sniff import _looks_like_dsh_headless_jsonl

    if _looks_like_dsh_headless_jsonl(events):
        return _dsh_headless_to_messages(events, warnings=warnings)

    session: dict = {}
    body: list[dict] = []
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "session" and not session:
            session = event
            continue
        body.append(event)
    if session.get("isSeeded") is True:
        boundary = next((i for i in range(len(body) - 1, -1, -1)
                         if body[i].get("type") == "session/end-seed"
                         and isinstance(body[i].get("data"), dict)
                         and body[i]["data"].get("inherited") is True), None)
        if boundary is not None:
            body = body[boundary:]
    else:
        body = _dsh_drop_seed_prefix(body, session.get("seedLength"))

    session_id = session.get("id", "") if isinstance(session.get("id"), str) else ""
    parent_session_id = session.get("parentSession", "") if isinstance(session.get("parentSession"), str) else ""
    is_sub_agent = session.get("origin") == "subagent" or bool(parent_session_id)
    agent = session.get("agentPreset") or ""
    cwd = session.get("cwd") or ""

    messages: list[dict] = []
    pending_tools: dict[str, dict] = {}
    applied_tools: dict[str, dict] = {}
    settled_exit_codes: dict[str, int] = {}
    early_calls: dict[str, dict] = {}
    current_model = ""
    current_provider = ""
    title = ""
    version = session.get("version")
    modern = isinstance(version, int) and version >= 4
    legacy_turn_finish = not (isinstance(version, int) and version >= 3)
    request_starts: dict[tuple[Any, Any], int | None] = {}
    failed_turns: set[int | None] = set()
    last_assistant_by_turn: dict[int | None, dict] = {}
    last_assistant: dict | None = None

    def _append(role: str, ts: int | None, parts: list, tokens: dict | None = None, extra: dict | None = None,
                *, usage: Any = None, source_content: Any = None) -> None:
        clock = extra.get("time") if isinstance(extra, dict) and isinstance(extra.get("time"), dict) else {}
        fields = _dsh_message_fields(usage, source_content, clock.get("created", ts), clock.get("completed"))
        info: dict[str, Any] = {
            "role": role,
            "time": {"created": ts or 0},
            "sessionID": session_id,
            "isSubAgent": is_sub_agent,
            "agent": agent,
            "field_evidence": fields,
        }
        if modern:
            info["eventTime"] = ts
        if parent_session_id:
            info["parentSessionID"] = parent_session_id
        if cwd:
            info["path"] = {"cwd": cwd}
        if tokens:
            info["tokens"] = tokens
        if extra:
            info.update(extra)
        messages.append({"info": info, "parts": parts})

    def _append_failure(ts: int | None, turn: int | None, code: str,
                        tokens: dict | None = None, *, usage: Any = None) -> None:
        text, warning = _dsh_failure_texts(turn, code)
        _append("assistant", ts, [{"type": "text", "text": text}], tokens=tokens, extra={
            "modelID": current_model, "providerID": current_provider, "finish": "error",
        }, usage=usage)
        messages[-1]["info"]["field_evidence"]["text"] = field_evidence(
            "derived", basis="dsh_recorded_failure_summary",
        )
        # One warning per failure, even when two read the same: the text names
        # no session, so a parent and a sub-agent failing alike stay two lines.
        if warnings is not None:
            warnings.append(warning)

    for event in body:
        etype = event.get("type")
        ts = _dsh_event_ts_ms(event)
        data = event.get("data") if isinstance(event.get("data"), dict) else {}

        if modern and etype == "step/start":
            request_starts[(data.get("turn"), data.get("step"))] = ts
            continue

        if etype == "session/title":
            candidate = data.get("title")
            if isinstance(candidate, str) and candidate:
                title = candidate
            continue
        if etype == "request/context":
            if data.get("model"):
                current_model = str(data.get("model"))
            if data.get("provider"):
                current_provider = str(data.get("provider"))
            continue
        if etype == "request/header":
            header = data.get("header") if isinstance(data.get("header"), dict) else {}
            config = header.get("config") if isinstance(header.get("config"), dict) else {}
            if config.get("model"):
                current_model = str(config.get("model"))
            if config.get("provider"):
                current_provider = str(config.get("provider"))
            continue
        if etype == "tool/call":
            call_id = str(data.get("callId") or "")
            if not call_id:
                continue
            part = pending_tools.get(call_id)
            if part is not None:
                _dsh_stamp_tool_start(part, ts)
            else:
                early_calls[call_id] = {
                    "name": data.get("name") or "?",
                    "arguments": data.get("arguments"),
                    "start": ts,
                }
            continue
        if etype == "job/settled":
            tool_call = data.get("toolCall")
            call_id = str(tool_call.get("callId") or "") if isinstance(tool_call, dict) else ""
            exit_code = _dsh_parse_exit_code_detail(data.get("exitCode") if "exitCode" in data else data.get("detail"))
            if call_id and exit_code is not None:
                applied = applied_tools.get(call_id)
                if applied is not None:
                    _dsh_apply_exit_code(applied, exit_code, basis="dsh_job_settled_exit_code")
                else:
                    settled_exit_codes[call_id] = exit_code
            continue
        if etype == "tool/result":
            call_id, output, is_error = _dsh_tool_result_payload(data)
            part = pending_tools.pop(call_id, None) if call_id else None
            settled_exit = settled_exit_codes.pop(call_id, None) if call_id else None
            if part is None and call_id:
                early = early_calls.pop(call_id, None)
                if early:
                    part = _dsh_tool_part(early.get("name"), early.get("arguments"), call_id)
                    _dsh_stamp_tool_start(part, early.get("start"))
                    _dsh_apply_tool_result(
                        part,
                        output,
                        is_error,
                        ts,
                        session_id=session_id,
                        source_result=data,
                    )
                    if settled_exit is not None:
                        _dsh_apply_exit_code(part, settled_exit, basis="dsh_job_settled_exit_code")
                    elif part.get("tool_name") == "Bash":
                        parsed_exit = _dsh_parse_exit_code_output(output)
                        if parsed_exit is not None:
                            _dsh_apply_exit_code(part, parsed_exit, basis="dsh_bash_output_exit_code")
                    applied_tools[call_id] = part
                    _append("assistant", ts, [part])
                    continue
            if part is not None:
                _dsh_apply_tool_result(
                    part,
                    output,
                    is_error,
                    ts,
                    session_id=session_id,
                    source_result=data,
                )
                if settled_exit is not None:
                    _dsh_apply_exit_code(part, settled_exit, basis="dsh_job_settled_exit_code")
                elif part.get("tool_name") == "Bash":
                    parsed_exit = _dsh_parse_exit_code_output(output)
                    if parsed_exit is not None:
                        _dsh_apply_exit_code(part, parsed_exit, basis="dsh_bash_output_exit_code")
                if call_id:
                    applied_tools[call_id] = part
            else:
                unmatched = {
                    "type": "tool", "tool_name": "?", "tool_id": call_id,
                    "status": "error" if is_error else "success", "input": {}, "output": output,
                    **({"error": output} if is_error else {}),
                    "state": {"status": "error" if is_error else "success", "output": output,
                              "metadata": {"field_evidence": capture_tool_fields({}, format_id="dsh")}},
                }
                _dsh_capture_tool_result(unmatched["state"], output, data)
                if settled_exit is not None:
                    _dsh_apply_exit_code(unmatched, settled_exit, basis="dsh_job_settled_exit_code")
                if call_id:
                    applied_tools[call_id] = unmatched
                _append(
                    "assistant",
                    ts,
                    [unmatched],
                )
            continue
        if etype == "user/message":
            source = data.get("source") if isinstance(data.get("source"), dict) else {}
            if not _dsh_is_human_user_source(source):
                continue
            parts = []
            for item in _dsh_iter_content(data.get("content")):
                ctype = item.get("type")
                if ctype in ("text", "reasoning") and item.get("text"):
                    parts.append({"type": "text", "text": item.get("text", "")})
            if parts:
                extra = {"id": data.get("id") or ""}
                _append("user", ts, parts, extra=extra, source_content=data.get("content"))
            continue
        if etype == "assistant/attempt":
            # A request that succeeded is persisted as ``assistant/message``;
            # one that failed leaves only its attempt.
            code = _dsh_failure_code(_dsh_attempt_finish_reason(data))
            if code:
                turn = _dsh_turn(data)
                failed_turns.add(turn)
                _append_failure(ts, turn, code, _dsh_extract_usage(data.get("usage")), usage=data.get("usage"))
            continue
        if etype == "turn/end":
            code = _dsh_failure_code(data.get("reason"))
            turn = _dsh_turn(data)
            if code and turn not in failed_turns:
                _append_failure(ts, turn, code)
            elif not code and legacy_turn_finish:
                turn_finish = _dsh_finish_kind(data.get("reason"))
                target = last_assistant_by_turn.get(turn) or last_assistant
                if turn_finish and target is not None and not target["info"].get("finish"):
                    target["info"]["finish"] = turn_finish
            continue
        if etype != "assistant/message":
            continue

        message = data.get("message") if isinstance(data.get("message"), dict) else {}
        msg_source = message.get("source") if isinstance(message.get("source"), dict) else {}
        if msg_source.get("model"):
            current_model = str(msg_source.get("model"))
        if msg_source.get("provider"):
            current_provider = str(msg_source.get("provider"))
        parts = []
        for item in _dsh_iter_content(message.get("content")):
            ctype = item.get("type")
            if ctype == "reasoning":
                parts.append({"type": "reasoning", "text": item.get("text") or ""})
            elif ctype == "text":
                parts.append({"type": "text", "text": item.get("text") or ""})
            elif ctype in ("tool-call", "tool_call", "toolCall"):
                call_id = str(item.get("id") or "")
                part = _dsh_tool_part(item.get("name", "?"), item.get("arguments"), call_id)
                early = early_calls.pop(call_id, None) if call_id else None
                if early:
                    _dsh_stamp_tool_start(part, early.get("start"))
                parts.append(part)
                if call_id:
                    pending_tools[call_id] = part
        tokens = _dsh_extract_usage(data.get("usage"))
        extra = {
            "id": message.get("id") or "",
            "modelID": current_model,
            "providerID": current_provider,
        }
        finish = (
            _dsh_finish_kind(_dsh_attempt_finish_reason(data))
            or _dsh_finish_kind(message.get("stopReason") or data.get("finishReason"))
        )
        if finish:
            extra["finish"] = finish
        if modern:
            # A v4 message is persisted after its model stream settles and
            # before its tools execute. The enclosing step starts the request
            # segment; following messages can include tools and human idle.
            start = request_starts.pop((data.get("turn"), data.get("step")), None)
            if start is not None and ts is not None and start <= ts:
                extra["time"] = {"created": start, "completed": ts}
                extra["timing_source"] = "model_request"
        if parts or tokens:
            _append("assistant", ts, parts, tokens=tokens, extra=extra,
                    usage=data.get("usage"), source_content=message.get("content"))
            last_assistant = messages[-1]
            last_assistant_by_turn[_dsh_turn(data)] = messages[-1]

    for part in pending_tools.values():
        if part.get("status") == "pending":
            part["status"] = "error"
            state = part.get("state")
            if isinstance(state, dict):
                state["status"] = "error"
                state.setdefault("metadata", {}).setdefault("field_evidence", {})["tool_outcomes"] = field_evidence(
                    "unavailable", basis="dsh_unfinished_tool", reason="tool_result_not_recorded",
                )

    return session, messages, current_model, current_provider, title


_DSH_CHILD_WALK_MAX_DEPTH = 8


def _dsh_child_paths_in_subagents_dir(
    sub_root: str,
    *,
    _depth: int = 0,
) -> list[str]:
    """Collect ``<id>/session.jsonl`` under a ``subagents/`` directory.

    Walks nested ``<id>/subagents/`` trees (grandchildren) up to
    ``_DSH_CHILD_WALK_MAX_DEPTH`` so a parent export that stores deeper
    delegations still merges.
    """
    from ..._fileio import allow_family_directory, source_directory_entries, source_read_scope
    if not allow_family_directory(sub_root):
        return []
    if _depth > _DSH_CHILD_WALK_MAX_DEPTH or not os.path.isdir(sub_root):
        return []
    paths: list[str] = []
    try:
        names = sorted(name for name, _ in source_directory_entries(sub_root, max_entries=1024)) if source_read_scope() is not None else sorted(os.listdir(sub_root))
    except OSError:
        return []
    seen: set[str] = set()
    for name in names:
        if any(sep in name for sep in ("/", "\\")) or name in (".", ".."):
            continue
        child_dir = os.path.join(sub_root, name)
        session = os.path.join(child_dir, "session.jsonl")
        if os.path.isfile(session):
            real = os.path.realpath(session)
            if real not in seen:
                seen.add(real)
                paths.append(session)
        nested = os.path.join(child_dir, "subagents")
        for nested_path in _dsh_child_paths_in_subagents_dir(
            nested,
            _depth=_depth + 1,
        ):
            real = os.path.realpath(nested_path)
            if real not in seen:
                seen.add(real)
                paths.append(nested_path)
    return paths


def _dsh_sibling_child_paths(source_path: str | None) -> list[str]:
    if not source_path:
        return []
    parent_dir = source_path if os.path.isdir(source_path) else os.path.dirname(os.path.abspath(source_path))
    return _dsh_child_paths_in_subagents_dir(os.path.join(parent_dir, "subagents"))


def _dsh_safe_session_id(session_id: str) -> str:
    """Reject session ids that could escape a search root as a folder name."""
    if not isinstance(session_id, str) or not session_id:
        return ""
    if any(sep in session_id for sep in ("/", "\\")) or ".." in session_id:
        return ""
    if len(session_id) > 200:
        return ""
    return session_id


def _dsh_export_dir_names(session_id: str) -> list[str]:
    """Folder names used by DSH GUI / zip exports for one session id."""
    session_id = _dsh_safe_session_id(session_id)
    if not session_id:
        return []
    names = [f"dsh-session-{session_id}"]
    if session_id.startswith("session-") and len(session_id) > 8:
        names.append(f"dsh-session-{session_id[len('session-') :]}")
    seen: set[str] = set()
    ordered: list[str] = []
    for name in names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _dsh_jsonl_session_id(path: str) -> str:
    """Session id from the first JSONL line, or empty if it is not a DSH header."""
    try:
        from ..._fileio import open_source
        with open_source(path) as handle:
            encoding = "utf-16" if handle.peek(2).startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
            with io.TextIOWrapper(handle, encoding=encoding) as text:
                line = text.readline(65536)
        payload = json.loads(line)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return ""
    if isinstance(payload, dict) and payload.get("type") == "session":
        ident = payload.get("id")
        if isinstance(ident, str) and ident:
            return ident
    return ""


def _dsh_export_root_child_paths(session_id: str) -> list[str]:
    """Child logs under ``TRAJVIZ_DSH_EXPORT_ROOT`` only (same-machine / tests).

    A hosted dashboard never sees the uploader's home directory; do not crawl
    cwd or ``~/Downloads``. A bare ``root/subagents/`` tree is used only when
    ``root/session.jsonl`` belongs to *this* session id.
    """
    extra = os.environ.get("TRAJVIZ_DSH_EXPORT_ROOT")
    if not extra:
        return []
    root = os.path.abspath(os.path.expanduser(extra))
    if not os.path.isdir(root):
        return []
    header_id = _dsh_jsonl_session_id(os.path.join(root, "session.jsonl"))
    if header_id and header_id == session_id:
        found = _dsh_child_paths_in_subagents_dir(os.path.join(root, "subagents"))
        if found:
            return found
    for name in _dsh_export_dir_names(session_id):
        found = _dsh_child_paths_in_subagents_dir(os.path.join(root, name, "subagents"))
        if found:
            return found
    return []


def _dsh_discover_child_log_paths(
    session_id: str,
    source_path: str | None,
    *,
    allow_export_root: bool = True,
) -> list[str]:
    """Find ``subagents/<id>/session.jsonl`` next to the loaded file.

    Hosted uploads are a single temp file (or a zip). Children come from a
    sibling ``subagents/`` tree, from zip members, or from an explicit
    ``TRAJVIZ_DSH_EXPORT_ROOT`` on this host (parent logs only).
    """
    from ..._fileio import source_read_scope
    if source_read_scope() is not None:
        allow_export_root = False
    paths = _dsh_sibling_child_paths(source_path)
    if paths:
        return paths
    if allow_export_root:
        return _dsh_export_root_child_paths(session_id)
    return []


def _dsh_member_name(path: str, source_path: str | None) -> str | None:
    """A discovered child log's import-member name, without a host path.

    The name is relative to the loaded log's directory, else to
    ``TRAJVIZ_DSH_EXPORT_ROOT``, each made absolute exactly as discovery makes
    it. A relative load then names nested logs as an absolute load does, and
    same-named grandchildren in different subtrees stay distinct. None for a
    path under neither root. Computes names only; never touches the filesystem.
    """
    from pathlib import PurePath

    roots = [os.path.dirname(os.path.abspath(source_path))] if source_path else []
    export_root = os.environ.get("TRAJVIZ_DSH_EXPORT_ROOT")
    if export_root:
        roots.append(os.path.abspath(os.path.expanduser(export_root)))
    target = PurePath(os.path.abspath(path))
    for root in roots:
        try:
            return target.relative_to(root).as_posix()
        except ValueError:
            continue
    return None


def _dsh_child_label(path: str) -> str:
    """``subagents/<id>/session.jsonl`` — enough to find the file, no host path."""
    parts = path.replace("\\", "/").split("/")
    return "/".join(parts[-3:]) if len(parts) >= 3 else path


def _dsh_child_events_from_text(text: str, label: str) -> tuple[list[dict], str | None]:
    """Events of a CHILD log, and a warning when anything had to be skipped.

    A well-formed log goes through the strict parser exactly as before. The
    strict parser treats an interior decode error as fatal, which suits the
    parent (the load then fails visibly), but for a child that failure used to
    be swallowed: the whole sub-agent vanished and the trajectory still looked
    complete. A malformed child keeps every line that parses instead, and the
    caller surfaces the warning.
    """
    payload, err = _parse_trajectory_text(text, label)
    if not err:
        payload = _normalize_payload(payload, label)
        events = [e for e in payload if isinstance(e, dict)] if isinstance(payload, list) else []
        return events, None
    kept: list[dict] = []
    dropped = 0
    for raw_line in _JSONL_LINE_RE.findall(text):
        line = raw_line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except (ValueError, RecursionError):
            dropped += 1
            continue
        if isinstance(obj, dict):
            kept.append(obj)
        else:
            dropped += 1
    if not kept:
        return [], f"Sub-agent log {label} could not be read ({err}); it is missing from this view."
    payload = _normalize_payload(kept, label)
    events = [e for e in payload if isinstance(e, dict)] if isinstance(payload, list) else kept
    noun = "line" if dropped == 1 else "lines"
    return events, f"Sub-agent log {label}: {dropped} malformed {noun} skipped."


def _dsh_read_event_list(path: str, *, source_hashes: dict[str, str] | None = None,
                         source_members: dict[str, dict] | None = None,
                         member_name: str | None = None) -> tuple[list[dict], str | None]:
    label = _dsh_child_label(path)
    data = None
    try:
        from .dsh_native import decode_dsh_native_bytes

        from ..._fileio import open_source
        with open_source(path) as handle:
            data = handle.read()
        text = decode_session_text(decode_dsh_native_bytes(data, path))
        if source_hashes is not None:
            source_hashes[path] = hashlib.sha256(data).hexdigest()
    except (OSError, UnicodeDecodeError, LoadError) as exc:
        if source_members is not None:
            source_members[path] = manifest_member(member_name or label, "child", data=data,
                                                   status="skipped", reason="unreadable")
        return [], f"Sub-agent log {label} could not be read ({type(exc).__name__}); it is missing from this view."
    events, warning = _dsh_child_events_from_text(text, label)
    if source_members is not None:
        header = _dsh_session_header(events)
        source_members[path] = manifest_member(
            member_name or label, "child", data=data, payload=events if not warning else None,
            session_id=header.get("id"), parent_id=header.get("parentSession"),
            status="included" if events else "skipped", reason="malformed_records" if warning else None,
        )
    return events, warning


def _fill_message_completion_times(messages: list[dict]) -> None:
    """Set ``time.completed`` from the next message in the *same* session.

    Parent and child logs are merged then sorted by timestamp. Filling from
    the globally next row attributes a parallel child's start to the parent
    (and sibling children to each other).
    """
    by_session: dict[str, list[dict]] = {}
    for msg in messages:
        info = msg.get("info") if isinstance(msg.get("info"), dict) else {}
        sid = info.get("sessionID")
        key = sid if isinstance(sid, str) else ""
        by_session.setdefault(key, []).append(msg)
    for group in by_session.values():
        for i in range(len(group) - 1):
            cur_info = group[i].get("info")
            nxt_info = group[i + 1].get("info")
            if not isinstance(cur_info, dict) or not isinstance(nxt_info, dict):
                continue
            cur_time = cur_info.get("time") if isinstance(cur_info.get("time"), dict) else None
            nxt_time = nxt_info.get("time") if isinstance(nxt_info.get("time"), dict) else None
            if not cur_time or not nxt_time:
                continue
            cur_t = cur_time.get("created")
            nxt_t = nxt_time.get("created")
            if (
                isinstance(cur_t, (int, float))
                and not isinstance(cur_t, bool)
                and isinstance(nxt_t, (int, float))
                and not isinstance(nxt_t, bool)
                and nxt_t >= cur_t
            ):
                cur_time["completed"] = nxt_t
                cur_info.setdefault("field_evidence", {})["duration"] = field_evidence(
                    "estimated" if cur_t > 0 and nxt_t > 0 else "unavailable",
                    basis="dsh_next_message_interval",
                    reason="legacy_duration_uses_next_message_not_model_request_clock"
                    if cur_t > 0 and nxt_t > 0 else "message_clock_not_recorded",
                )


def _dsh_ms_to_iso(ms: int | None) -> str:
    if not isinstance(ms, int) or ms <= 0:
        return ""
    try:
        return datetime.fromtimestamp(ms / 1000.0, tz=UTC).isoformat()
    except (OSError, OverflowError, ValueError):
        return ""


def _dsh_session_header(events: list[dict]) -> dict:
    for event in events:
        if isinstance(event, dict) and event.get("type") == "session":
            return event
    return {}


def _dsh_keep_descendant_children(
    parent_id: str,
    child_logs: list[tuple[str | None, list[dict]]],
) -> list[tuple[str | None, list[dict]]]:
    """Drop logs whose ``parentSession`` is not this session or a discovered sibling.

    Each entry is ``(path, events)``; the path is the file the events were read
    from, or None for zip members (whose bytes are already inside the archive
    hash). It travels with the events so the caller can report which FILES were
    merged — the parent log's sha alone is not the identity of a merged tree.
    """
    if not parent_id:
        return [(path, events) for path, events in child_logs if events]
    parsed: list[tuple[str, str, str | None, list[dict]]] = []
    for path, events in child_logs:
        if not events:
            continue
        header = _dsh_session_header(events)
        child_id = header.get("id") if isinstance(header.get("id"), str) else ""
        parent_session = header.get("parentSession") if isinstance(header.get("parentSession"), str) else ""
        parsed.append((child_id, parent_session, path, events))
    child_ids = {child_id for child_id, _, _, _ in parsed if child_id}
    allowed_parents = {parent_id} | child_ids
    kept: list[tuple[str | None, list[dict]]] = []
    for _child_id, parent_session, path, events in parsed:
        if parent_session and parent_session not in allowed_parents:
            continue
        kept.append((path, events))
    return kept


def _dsh_merged_source_key(child_id: str, path: str) -> str:
    """Stable key for one merged child log inside the tree digest.

    The child's SESSION ID, not a path: it keeps the digest unchanged when the
    export is relocated, and children may come from ``TRAJVIZ_DSH_EXPORT_ROOT``
    rather than from next to the parent, where a relative path would be
    ``../..``-shaped. Falls back to the trailing ``subagents/<dir>/session.jsonl``
    components for a child log with no id in its header.
    """
    if child_id:
        return child_id
    parts = [part for part in path.replace("\\", "/").split("/") if part]
    return "/".join(parts[-3:])


def _dsh_message_sort_key(msg: dict) -> tuple[float, int]:
    info = msg.get("info") if isinstance(msg.get("info"), dict) else {}
    time_info = info.get("time") if isinstance(info.get("time"), dict) else {}
    # Preserve message order when a v4 request starts just before its prompt
    # is persisted. Request timing still uses the original step boundary.
    created = info.get("eventTime") or time_info.get("created") or 0
    try:
        created_n = float(created)
    except (TypeError, ValueError):
        created_n = 0.0
    return (created_n, 1 if info.get("isSubAgent") else 0)


def _convert_dsh_to_internal(
    events: list[dict],
    *,
    source_path: str | None = None,
    child_event_lists: list[list[dict]] | None = None,
    child_warnings: list[str] | None = None,
) -> dict:
    """Convert DeepSeek Harness JSONL events into the TrajViz internal format.

    DSH emits newline-delimited JSON with a ``session`` header and slash-typed
    body events (``user/message``, ``assistant/message``, ``tool/call``,
    ``tool/result``). Streaming chunk rows are ignored in favour of the
    completed ``assistant/message`` (which carries usage), except a failed
    request's: it has no message, so its error becomes the step (see
    :func:`_dsh_session_to_messages`) and a load warning. Child sessions live
    under a sibling ``subagents/<id>/session.jsonl`` directory (or the same
    layout inside an export zip, including nested ``subagents/<id>/subagents/``)
    and are merged when present.
    """
    load_warnings: list[str] = list(child_warnings or [])
    session, messages, model, provider, title = _dsh_session_to_messages(
        events, warnings=load_warnings,
    )
    session_id = session.get("id", "") if isinstance(session.get("id"), str) else ""
    child_logs: list[tuple[str | None, list[dict]]]
    child_hashes: dict[str, str] = {}
    hashes_by_path: dict[str, str] = {}
    source_members: dict[str, dict] = {}
    if child_event_lists is None:
        origin = session.get("origin")
        parent_session = session.get("parentSession")
        is_child_log = origin == "subagent" or (isinstance(parent_session, str) and bool(parent_session))
        version = session.get("version")
        from .dsh_native import discover_native_dsh_children, looks_like_native_dsh_source

        if (isinstance(version, int) and not isinstance(version, bool) and version >= 4
                and source_path and looks_like_native_dsh_source(source_path, b"")):
            discovered, child_hashes, warnings = discover_native_dsh_children(
                events, source_path, source_members=source_members,
            )
            child_logs = list(discovered)
            load_warnings.extend(warnings)
        else:
            child_logs = []
            for path in _dsh_discover_child_log_paths(
                session_id,
                source_path,
                allow_export_root=not is_child_log,
            ):
                child_events, warning = _dsh_read_event_list(
                    path, source_hashes=hashes_by_path, source_members=source_members,
                    member_name=_dsh_member_name(path, source_path),
                )
                if warning:
                    load_warnings.append(warning)
                child_logs.append((path, child_events))
    else:
        # Zip members: their bytes are already covered by the archive's own hash,
        # so there is no separate file to report.
        child_logs = [(None, child_events) for child_events in child_event_lists]
    child_logs = _dsh_keep_descendant_children(session_id, child_logs)
    sub_agent_ids: set[str] = set()
    merged_sources: list[tuple[str, str]] = []
    source_positions = {id(child): position for position, child in enumerate(child_event_lists or [])}
    merged_positions = []
    for child_path, child_events in child_logs:
        if not child_events:
            continue
        child_failures: list[str] = []
        child_session, child_messages, child_model, child_provider, child_title = (
            _dsh_session_to_messages(child_events, warnings=child_failures)
        )
        child_id = child_session.get("id")
        if isinstance(child_id, str) and child_id:
            if child_id in sub_agent_ids:
                continue
            sub_agent_ids.add(child_id)
        # Only a child whose messages are merged reports its failed requests.
        load_warnings.extend(child_failures)
        if id(child_events) in source_positions:
            merged_positions.append(source_positions[id(child_events)])
        if child_path:
            # Recorded only AFTER the dedupe above, so the list names the files
            # whose events actually reach `messages` — nothing else.
            key = _dsh_merged_source_key(child_id if isinstance(child_id, str) else "", child_path)
            merged_sources.append((key, child_path))
            if child_path in hashes_by_path:
                child_hashes[key] = hashes_by_path[child_path]
        if child_model and not model:
            model = child_model
        if child_provider and not provider:
            provider = child_provider
        if child_title:
            for msg in child_messages:
                info = msg.get("info") if isinstance(msg.get("info"), dict) else None
                if info is not None and not info.get("sessionTitle"):
                    info["sessionTitle"] = child_title
        messages.extend(child_messages)

    merged_paths = {path for _, path in merged_sources}
    for path, member in source_members.items():
        if member["status"] == "included" and path not in merged_paths:
            member.update(status="skipped", reason="unrelated_or_duplicate_session")

    messages.sort(key=_dsh_message_sort_key)
    if not (isinstance(session.get("version"), int) and session["version"] >= 4):
        _fill_message_completion_times(messages)

    directory = session.get("cwd", "") or ""
    start_ms = _dsh_int(session.get("createdAt"))
    if not start_ms:
        for msg in messages:
            created = msg.get("info", {}).get("time", {}).get("created")
            if isinstance(created, (int, float)) and created:
                start_ms = int(created)
                break
    end_ms = 0
    for event in reversed(events):
        if isinstance(event, dict):
            ts = _dsh_event_ts_ms(event)
            if ts:
                end_ms = ts
                break
    if messages:
        last_info = messages[-1].get("info") if isinstance(messages[-1].get("info"), dict) else {}
        last_time = last_info.get("time") if isinstance(last_info.get("time"), dict) else {}
        last_created = last_time.get("created") or 0
        last_completed = last_time.get("completed") or 0
        end_ms = max(end_ms, int(last_created or 0), int(last_completed or 0))
    total_duration = round((end_ms - start_ms) / 1000.0, 3) if start_ms and end_ms and end_ms >= start_ms else 0
    total_tokens = sum(
        (m["info"].get("tokens") or {}).get("total", 0) for m in messages if isinstance(m.get("info"), dict)
    )
    started_at = _dsh_ms_to_iso(start_ms or None)
    finished_at = _dsh_ms_to_iso(end_ms or None)
    version = session.get("version")
    version_str = "" if version is None else str(version)

    info = {
        "id": session_id,
        "slug": "",
        "projectID": "",
        "directory": directory,
        "title": title,
        "version": version_str,
        "time": {"created": start_ms or 0, "updated": end_ms or 0},
    }

    return {
        "info": info,
        "messages": messages,
        "metadata": {
            "session_id": session_id,
            "directory": directory,
            "directory_name": directory.replace("\\", "/").rsplit("/", 1)[-1] if directory else "",
            "agent": "dsh",
            "model": model,
            "source": "dsh",
            "model_provider": provider,
            "originator": "DeepSeek Harness",
            "server_version": version_str,
            "timestamp_utc": started_at,
            "title": title,
            "sub_agent_count": len(sub_agent_ids),
            "agent_preset": session.get("agentPreset") or "",
        },
        "timing": {
            "total_duration": total_duration,
            "started_at": started_at,
            "finished_at": finished_at,
        },
        "output": {},
        "input": {},
        "token_usage": {"total_tokens": total_tokens},
        "stats": {},
        "_dsh_format": True,
        "_dsh_native_v4": isinstance(session.get("version"), int) and session["version"] >= 4,
        # Keep v4 surface replacement and provenance events intact alongside
        # the execution history, including events with no normalized step.
        **({"_dsh_events": {session_id: events, **{
            str(_dsh_session_header(child).get("id", "")): child for _, child in child_logs
        }}} if isinstance(session.get("version"), int) and session["version"] >= 4 else {}),
        "_dsh_child_hashes": child_hashes,
        "_import_members": list(source_members.values()),
        "_import_child_positions": merged_positions,
        # Files merged into the trajectory above, besides the one the loader
        # read. The loader pops this and folds it into the content identity
        # (`_source_sha256`); nothing downstream of that sees the key.
        "_dsh_merged_sources": merged_sources,
        # What the load had to skip, shown above the dashboard and in reports.
        **({"_load_warnings": load_warnings} if load_warnings else {}),
    }


_DSH_ZIP_MAX_MEMBER_BYTES = 32 * 1024 * 1024
_DSH_ZIP_MAX_TOTAL_BYTES = 128 * 1024 * 1024
_DSH_ZIP_MAX_CHILD_MEMBERS = 64


def _zip_normalize_member(name: str) -> str:
    name = name.replace("\\", "/")
    while name.startswith("./"):
        name = name[2:]
    return name


def _zip_session_generation(name: str) -> int | None:
    """Return canonical DSH generation number for a zip member basename, or None."""
    from .dsh_native import MAX_VERSION, _GENERATION

    clean = _zip_normalize_member(name).rstrip("/")
    basename = clean.rsplit("/", 1)[-1]
    match = _GENERATION.fullmatch(basename)
    if not match:
        return None
    version = int(match[1] or 0)
    return version if version <= MAX_VERSION else None


def _zip_is_session_jsonl(name: str) -> bool:
    return _zip_session_generation(name) is not None


def _zip_subagent_suffix(name: str) -> str | None:
    """Path after a ``subagents`` directory component, or None if not a child log."""
    parts = [part for part in _zip_normalize_member(name).split("/") if part]
    try:
        idx = parts.index("subagents")
    except ValueError:
        return None
    rest = parts[idx + 1 :]
    return "/".join(rest) if rest else None


def _zip_nested_child_id(rest: str) -> str:
    """Child id from the path after the first ``subagents/`` component.

    Accepts ``<id>/session*.jsonl[.zstd]`` and nested
    ``<id>/subagents/<id>/session*.jsonl[.zstd]``. Rejects extra path segments
    (``<id>/extra/session.jsonl``) and ``..``.
    """
    parts = [part for part in rest.split("/") if part]
    if len(parts) < 2 or _zip_session_generation(parts[-1]) is None:
        return ""
    body = parts[:-1]
    if len(body) % 2 != 1:
        return ""
    for i, part in enumerate(body):
        if i % 2 == 1:
            if part != "subagents":
                return ""
        elif part in (".", "..", "subagents"):
            return ""
    return body[-1]


def _zip_member_rank(name: str) -> tuple[int, int, int, str]:
    """Prefer higher DSH generation within a folder, then shallower/shorter paths."""
    gen = _zip_session_generation(name)
    return (-(gen if gen is not None else -1), name.count("/"), len(name), name)


def _zip_dsh_members(names: list[str]) -> tuple[str | None, list[tuple[str, str]]]:
    """Pick the parent session log and ``subagents/<id>/session*`` members.

    Parent is the shortest path whose basename is a canonical DSH session file
    (``session.jsonl``, ``session.v4.jsonl.zstd``, etc.) and that is not under a
    ``subagents`` directory. Children are ``subagents/<id>/session*`` or nested
    ``.../subagents/<id>/subagents/<id>/session*``. Duplicate child ids keep the
    highest generation and shortest path deterministically.
    """
    jsonl_members = [
        _zip_normalize_member(name) for name in names if _zip_is_session_jsonl(name) and not name.endswith("/")
    ]
    parents = [name for name in jsonl_members if _zip_subagent_suffix(name) is None]
    parents.sort(key=lambda name: (name.count("/"), -(_zip_session_generation(name) or 0), len(name), name))
    parent = parents[0] if parents else None
    by_id: dict[str, str] = {}
    for name in jsonl_members:
        rest = _zip_subagent_suffix(name)
        if not rest:
            continue
        child_id = _zip_nested_child_id(rest)
        if not child_id:
            continue
        prev = by_id.get(child_id)
        if prev is None or _zip_member_rank(name) < _zip_member_rank(prev):
            by_id[child_id] = name
    children = sorted(by_id.items(), key=lambda item: item[0])
    return parent, children


def _zip_folder_members(names: list[str]) -> dict[tuple[str, str], str]:
    """Map ``(project_prefix, session_folder) -> newest canonical member`` for sibling v4 discovery."""
    by_dir: dict[str, str] = {}
    for raw_name in names:
        if raw_name.endswith("/") or not _zip_is_session_jsonl(raw_name):
            continue
        norm = _zip_normalize_member(raw_name)
        if _zip_subagent_suffix(norm) is not None or "/" not in norm:
            continue
        folder_path = norm.rsplit("/", 1)[0]
        prev = by_dir.get(folder_path)
        if prev is None or _zip_member_rank(norm) < _zip_member_rank(prev):
            by_dir[folder_path] = norm
    out: dict[tuple[str, str], str] = {}
    for folder_path, member in by_dir.items():
        if "/" in folder_path:
            prefix, folder = folder_path.rsplit("/", 1)
        else:
            prefix, folder = "", folder_path
        out[(prefix, folder)] = member
    return out


def _zip_member_over_budget(archive: zipfile.ZipFile, member: str, used: list[int]) -> bool:
    try:
        info = archive.getinfo(member)
    except KeyError:
        return True
    size = info.file_size
    if size < 0 or size > _DSH_ZIP_MAX_MEMBER_BYTES:
        return True
    if used[0] + size > _DSH_ZIP_MAX_TOTAL_BYTES:
        return True
    used[0] += size
    return False


def resolve_dsh_session_path(file_path: str) -> tuple[str, str | None]:
    """If *file_path* is a DSH session directory, return its ``session.jsonl``.

    Returns ``(path, error)``. Directories without ``session.jsonl`` error:
    there is no session header to anchor ids, ``createdAt`` or the descendant
    filter, so a bare ``subagents/`` tree cannot be loaded on its own.

    The returned path is the PARENT log only. The sub-agent logs under the
    sibling ``subagents/`` tree also feed the analysed trajectory (they are
    discovered later, in :func:`_dsh_discover_child_log_paths`), so this one
    path is not a complete identity for the load — see
    ``_dsh_tree_sha256`` in ``loaders.py``, which is why
    :func:`_convert_dsh_to_internal` reports ``_dsh_merged_sources``.
    """
    if os.path.isdir(file_path):
        from .dsh_native import resolve_native_dsh_path

        nested = resolve_native_dsh_path(file_path)
        if nested is not None:
            return nested, None
        return file_path, f"Directory has no session.jsonl: {file_path}"
    return file_path, None


def _read_zip_member(archive: zipfile.ZipFile, member: str) -> bytes:
    """A member's bytes, inflating no more than its declared size.

    ``ZipFile.read`` decompresses a deflate stream in one unbounded call and
    only then trims it to the declared size, so a member declaring 1 KB could
    allocate gigabytes before the budget, which reads that declared size,
    applies. A sized read bounds every decompression call to it instead.
    """
    info = archive.getinfo(member)
    with archive.open(info) as handle:
        return handle.read(info.file_size)


# A damaged member fails with any of these: zipfile raises a BARE RuntimeError
# for an encrypted member, BadZipFile for a bad CRC, and the deflate stream
# itself raises zlib.error.
_ZIP_MEMBER_ERRORS = (KeyError, RuntimeError, zipfile.BadZipFile, OSError, EOFError, zlib.error)


def _decode_zip_member_bytes(raw: bytes, member: str, expanded_budget: list[int] | None = None) -> bytes:
    """Decompress a ``.zstd`` zip member with strict expanded-size budgets."""
    from .dsh_native import decode_dsh_native_bytes

    decoded = decode_dsh_native_bytes(raw, member)
    if expanded_budget is not None:
        if len(decoded) > _DSH_ZIP_MAX_MEMBER_BYTES or expanded_budget[0] + len(decoded) > _DSH_ZIP_MAX_TOTAL_BYTES:
            raise LoadError("Zip member exceeds expanded size limit", code="size_limit", path=member)
        expanded_budget[0] += len(decoded)
    return decoded


def _parse_zip_member_events(archive: zipfile.ZipFile, member: str,
                              source_members: list[dict] | None = None,
                              *, expanded_budget: list[int] | None = None) -> list[dict]:
    # Every failure mode of a single member degrades to "no events" here, which
    # the callers turn into a clean `_error` for the parent and a skipped child;
    # one escaping would break the never-raise ingest contract over one damaged
    # member of an otherwise readable export.
    try:
        raw = _read_zip_member(archive, member)
    except _ZIP_MEMBER_ERRORS:
        if source_members is not None:
            source_members.append(manifest_member(member, "parent", status="skipped", reason="unreadable"))
        return []
    try:
        decoded = _decode_zip_member_bytes(raw, member, expanded_budget)
        text = decode_session_text(decoded)
    except (UnicodeDecodeError, LoadError):
        if source_members is not None:
            source_members.append(manifest_member(member, "parent", data=raw, status="skipped", reason="invalid_encoding"))
        return []
    payload, err = _parse_trajectory_text(text, member.removesuffix(".zstd"))
    if err:
        if source_members is not None:
            source_members.append(manifest_member(member, "parent", data=raw, status="skipped", reason="invalid_json"))
        return []
    source_records = len(payload) if isinstance(payload, list) else None
    payload = _normalize_payload(payload, member.removesuffix(".zstd"))
    if isinstance(payload, list):
        events = [event for event in payload if isinstance(event, dict)]
        if source_members is not None:
            header = _dsh_session_header(events)
            source_members.append(manifest_member(member, "parent", data=raw, records=source_records,
                                                  session_id=header.get("id"), parent_id=header.get("parentSession")))
        return events
    return []


def _parse_zip_child_events(archive: zipfile.ZipFile, member: str,
                             source_members: list[dict] | None = None,
                             *, expanded_budget: list[int] | None = None) -> tuple[list[dict], str | None]:
    """A child member's events plus a warning, with the same tolerance as on disk."""
    label = _dsh_child_label(member)
    raw = None
    try:
        raw = _read_zip_member(archive, member)
        decoded = _decode_zip_member_bytes(raw, member, expanded_budget)
        text = decode_session_text(decoded)
    except (*_ZIP_MEMBER_ERRORS, UnicodeDecodeError, LoadError) as exc:
        if source_members is not None:
            source_members.append(manifest_member(member, "child", data=raw, status="skipped", reason="unreadable"))
        return [], f"Sub-agent log {label} could not be read ({type(exc).__name__}); it is missing from this view."
    events, warning = _dsh_child_events_from_text(text, label.removesuffix(".zstd"))
    if source_members is not None:
        header = _dsh_session_header(events)
        source_members.append(manifest_member(member, "child", data=raw, payload=events if not warning else None,
                                              session_id=header.get("id"), parent_id=header.get("parentSession"),
                                              status="included" if events else "skipped",
                                              reason="malformed_records" if warning else None))
    return events, warning


def _discover_zip_v4_children(
    archive: zipfile.ZipFile,
    parent_member: str,
    parent_events: list[dict],
    folder_members: dict[tuple[str, str], str],
    budget: list[int],
    expanded_budget: list[int],
    parsed_cache: dict[str, tuple[list[dict], list[dict]]] | None = None,
) -> tuple[list[list[dict]], list[str], list[dict]]:
    """Follow ``subagent/catalog`` sibling folders inside a zipped v4 DSH session tree."""
    from .dsh_native import MAX_DEPTH, _encode_segment

    header = _dsh_session_header(parent_events)
    if header.get("version", 0) < 4 or "/" not in parent_member:
        return [], [], []
    folder_path = parent_member.rsplit("/", 1)[0]
    prefix = folder_path.rsplit("/", 1)[0] if "/" in folder_path else ""
    child_lists: list[list[dict]] = []
    warnings: list[str] = []
    child_sources: list[dict] = []
    seen = {header.get("id")}
    pending = [(parent_events, header.get("id"), 0)]
    while pending:
        ev_list, parent_id, depth = pending.pop(0)
        for event in ev_list:
            if event.get("type") != "subagent/catalog":
                continue
            data = event.get("data")
            child_id = data.get("childId") if isinstance(data, dict) else None
            if not isinstance(child_id, str) or not child_id or child_id in seen:
                continue
            seen.add(child_id)
            if depth >= MAX_DEPTH or len(child_lists) >= _DSH_ZIP_MAX_CHILD_MEMBERS:
                warnings.append("DeepSeek child discovery limit reached; additional descendants were omitted")
                continue
            member = folder_members.get((prefix, _encode_segment(child_id)))
            if not member:
                warnings.append(f"DeepSeek child {child_id!r} was omitted: Referenced child session is missing")
                child_sources.append(manifest_member(
                    f"{_encode_segment(child_id)}/<missing>", "child",
                    session_id=child_id, parent_id=parent_id, status="skipped", reason="missing_file",
                ))
                continue
            if parsed_cache is not None and member in parsed_cache:
                child_events, cached_sources = parsed_cache[member]
                warning = None
                member_sources = [dict(cached_sources[0], role="child")] if cached_sources else []
            else:
                if _zip_member_over_budget(archive, member, budget):
                    warnings.append(f"Sub-agent log {_dsh_child_label(member)} exceeds the zip size limit; skipped.")
                    child_sources.append(manifest_member(member, "child", status="skipped", reason="size_limit"))
                    continue
                member_sources = []
                child_events, warning = _parse_zip_child_events(
                    archive, member, member_sources, expanded_budget=expanded_budget,
                )
            if warning:
                warnings.append(warning)
            child_header = _dsh_session_header(child_events)
            if child_events and (
                child_header.get("id") != child_id or child_header.get("parentSession") != parent_id
            ):
                warnings.append(f"DeepSeek child {child_id!r} was omitted: Child session header does not match catalog lineage")
                if member_sources:
                    member_sources[0]["status"] = "skipped"
                    member_sources[0]["reason"] = "invalid_lineage"
                    child_sources.append(member_sources[0])
                continue
            child_lists.append(child_events)
            if member_sources:
                entry = member_sources[0]
                entry["_child_position"] = len(child_lists) - 1
                child_sources.append(entry)
            if child_events:
                pending.append((child_events, child_id, depth + 1))
    return child_lists, warnings, child_sources


@dataclass(frozen=True)
class DshZipContents:
    """Parent JSONL events and optional child-session event lists from a zip."""

    parent_events: list[dict]
    child_event_lists: list[list[dict]] | None
    child_warnings: tuple[str, ...] = ()
    parent_members: tuple[dict, ...] = ()
    child_members: tuple[dict, ...] = ()


def parse_dsh_zip(file_path: str, *, data: bytes | None = None) -> DshZipContents | dict:
    """Open a DSH export zip and parse its parent session plus child members.

    Supports both legacy ``session.jsonl`` + ``subagents/<id>/session.jsonl``
    archives and native v1/v3/v4 ``session*.jsonl[.zstd]`` archives (including
    v4 sibling child directories referenced by ``subagent/catalog``).

    Returns ``DshZipContents`` or ``{"_error": ...}``. Format detection and
    conversion stay in the loaders facade so this module does not import it.
    """
    try:
        archive = zipfile.ZipFile(io.BytesIO(data) if data is not None else file_path)
    except (OSError, zipfile.BadZipFile) as exc:
        return {"_error": f"Invalid zip archive: {exc}"}
    with archive:
        names = archive.namelist()
        parent_member, child_members = _zip_dsh_members(names)
        if not parent_member:
            return {"_error": "Zip archive has no session.jsonl."}
        folder_members = _zip_folder_members(names) if not child_members else {}
        # When a zip packs sibling v4 session folders (root + children) without
        # a ``subagents/`` directory, choose the root session rather than a
        # lexically shorter child UUID folder.
        parsed_cache: dict[str, tuple[list[dict], list[dict]]] = {}
        budget = [0]
        expanded_budget = [0]
        if not child_members and len(folder_members) > 1:
            candidates: list[tuple[int, int, int, str, str]] = []
            for (_prefix, _folder), member in sorted(folder_members.items(), key=lambda kv: kv[1]):
                probe_budget = [budget[0]]
                probe_expanded = [expanded_budget[0]]
                if _zip_member_over_budget(archive, member, probe_budget):
                    continue
                msrc: list[dict] = []
                evs = _parse_zip_member_events(archive, member, msrc, expanded_budget=probe_expanded)
                if not evs:
                    continue
                hdr = _dsh_session_header(evs)
                is_root = 0 if not hdr.get("parentSession") else 1
                catalog_children = sum(1 for e in evs if e.get("type") == "subagent/catalog")
                candidates.append((is_root, -catalog_children, -len(evs), member, member))
                parsed_cache[member] = (evs, msrc)
                budget[0] = probe_budget[0]
                expanded_budget[0] = probe_expanded[0]
            if candidates:
                candidates.sort()
                parent_member = candidates[0][3]
        if parent_member in parsed_cache:
            events, parent_sources = parsed_cache[parent_member]
        else:
            if _zip_member_over_budget(archive, parent_member, budget):
                return {"_error": f"Zip member too large: {parent_member}"}
            parent_sources = []
            events = _parse_zip_member_events(archive, parent_member, parent_sources, expanded_budget=expanded_budget)
        if not events:
            return {"_error": f"Could not parse {parent_member} from zip."}
        child_lists: list[list[dict]] | None
        warnings: list[str] = []
        child_sources: list[dict] = []
        if child_members:
            child_lists = []
            if len(child_members) > _DSH_ZIP_MAX_CHILD_MEMBERS:
                warnings.append(
                    f"Only the first {_DSH_ZIP_MAX_CHILD_MEMBERS} of {len(child_members)} sub-agent logs "
                    "in this zip were read."
                )
            for _child_id, member in child_members[:_DSH_ZIP_MAX_CHILD_MEMBERS]:
                if _zip_member_over_budget(archive, member, budget):
                    warnings.append(f"Sub-agent log {_dsh_child_label(member)} exceeds the zip size limit; skipped.")
                    child_sources.append(manifest_member(member, "child", status="skipped", reason="size_limit"))
                    continue
                member_sources = []
                child_events, warning = _parse_zip_child_events(
                    archive, member, member_sources, expanded_budget=expanded_budget,
                )
                if warning:
                    warnings.append(warning)
                child_lists.append(child_events)
                entry = member_sources[0]
                entry["_child_position"] = len(child_lists) - 1
                child_sources.append(entry)
        elif folder_members:
            v4_children, v4_warnings, v4_sources = _discover_zip_v4_children(
                archive, parent_member, events, folder_members, budget, expanded_budget, parsed_cache,
            )
            child_lists = v4_children if v4_children else None
            warnings.extend(v4_warnings)
            child_sources.extend(v4_sources)
        else:
            child_lists = None
    return DshZipContents(parent_events=events, child_event_lists=child_lists, child_warnings=tuple(warnings),
                          parent_members=tuple(parent_sources), child_members=tuple(child_sources))
