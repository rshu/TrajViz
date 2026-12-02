"""Source-presence annotations for native recordings, without reading source paths.

Call capture helpers before filling normalized defaults. A sidecar describes
how a saved value is known; it never grants permission to use a referenced path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import math
from typing import Any

STATES = ("observed", "derived", "estimated", "partial", "unavailable", "unknown")
STEP_FIELDS = (
    "tokens.total", "tokens.input", "tokens.output", "tokens.reasoning",
    "tokens.cache_read", "tokens.cache_write", "duration", "text", "context",
)
TOOL_FIELDS = ("tool_inputs", "tool_outputs", "tool_outcomes", "duration")
_COORDINATES = {"step_position", "workflow_index", "raw_index", "part_index", "tool_call_index"}
_IDENTITIES = {"session_id", "thread_id", "message_id", "call_id", "member_id", "trajectory_id", "json_pointer"}
_MAX_COORDINATE = 2**53 - 1


def atif_metadata(step: dict) -> dict:
    """Return source-scoped ATIF metadata only when it has the mapped layout."""
    metadata = step.get("_atif")
    return metadata if isinstance(metadata, dict) else {}


def spans_atif_archive_members(steps) -> bool:
    """Whether a timestamp population spans independent ATIF member clocks."""
    members = {member for step in steps if not is_copied_context(step)
               and isinstance(member := atif_metadata(step).get("archive_member_id"), str) and member}
    return len(members) > 1


def atif_named_child_references(step: dict[str, Any], call: dict[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Return scoped child IDs and exact ATIF results that name them."""
    step_pointer = atif_metadata(step).get("step_pointer")
    call_id = call.get("tool_id")
    metadata = call.get("metadata")
    if not isinstance(step_pointer, str) or not isinstance(call_id, str) or not isinstance(metadata, dict):
        return {}
    call_pointer = atif_metadata(metadata).get("json_pointer")
    prefix = f"{step_pointer}/tool_calls/"
    if not isinstance(call_pointer, str) or not call_pointer.startswith(prefix):
        return {}
    call_slot = call_pointer[len(prefix):]
    if not call_slot.isascii() or not call_slot.isdecimal():
        return {}
    facts = get_field_evidence(call, "tool_inputs", tool=True)
    if facts["status"] not in {"observed", "derived"} or not any(
        ref.get("call_id") == call_id and ref.get("json_pointer") == call_pointer + "/arguments"
        for ref in facts["source_refs"]
    ):
        return {}
    observations = metadata.get("_atif_observations")
    if not isinstance(observations, list):
        return {}
    prefix = f"{step_pointer}/observation/results/"
    found: dict[str, list[dict[str, str]]] = {}
    for result in observations:
        if not isinstance(result, dict) or result.get("source_call_id") != call_id:
            continue
        where, children = result.get("json_pointer"), result.get("subagent_trajectory_ref")
        if not isinstance(where, str) or not where.startswith(prefix) or not isinstance(children, list):
            continue
        result_slot = where[len(prefix):]
        if not result_slot.isascii() or not result_slot.isdecimal():
            continue
        for index, child in enumerate(children):
            identity = child.get("trajectory_id") if isinstance(child, dict) else None
            pointer = f"{where}/subagent_trajectory_ref/{index}"
            if isinstance(identity, str) and 0 < len(identity) <= 4096 and len(pointer) <= 4096:
                refs = found.setdefault(identity, [])
                if len(refs) < 4:
                    refs.append({"call_id": call_id, "json_pointer": pointer})
    return found


def is_deterministic_step(step: dict) -> bool:
    """Whether a saved ATIF step explicitly records zero model calls."""
    count = atif_metadata(step).get("llm_call_count")
    return type(count) is int and count == 0


def is_copied_context(step: dict) -> bool:
    """Whether ATIF explicitly identifies this row as inherited context."""
    return atif_metadata(step).get("is_copied_context") is True


def _number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    try:
        return math.isfinite(value) and value >= 0
    except OverflowError:
        return False


def _clock(value: Any) -> bool:
    return _number(value) and 0 < value <= 253_402_300_799_999


def field_evidence(
    status: str, *, basis: str, reason: str | None = None, source_refs=(),
) -> dict[str, Any]:
    """Build an owned, bounded six-state annotation with validated coordinates."""
    if not isinstance(status, str) or status not in STATES:
        raise ValueError("Unsupported field evidence status")
    if not isinstance(basis, str) or not basis.strip() or len(basis) > 4096:
        raise ValueError("Field evidence basis must be a nonempty bounded string")
    if reason is not None and (not isinstance(reason, str) or len(reason) > 4096):
        raise ValueError("Field evidence reason must be a bounded string or None")
    if not isinstance(source_refs, (list, tuple)) or len(source_refs) > 256:
        raise ValueError("Field evidence source_refs must be a bounded list or tuple")
    refs: list[dict[str, Any]] = []
    for ref in source_refs:
        if not isinstance(ref, Mapping) or set(ref) - (_COORDINATES | _IDENTITIES):
            raise ValueError("Invalid field evidence source reference")
        copied: dict[str, Any] = {}
        for key, value in ref.items():
            if key in {"step_position", "thread_id", "json_pointer"} and value is None:
                raise ValueError("Invalid non-null field evidence source identity")
            if key == "json_pointer" and (
                not isinstance(value, str) or value and not value.startswith("/")
                or isinstance(value, str) and any(
                    index + 1 >= len(value) or value[index + 1] not in "01"
                    for index, character in enumerate(value) if character == "~"
                )
            ):
                raise ValueError("Invalid JSON source pointer")
            if key in _COORDINATES:
                if value is not None and (type(value) is not int or not 0 <= value <= _MAX_COORDINATE):
                    raise ValueError("Invalid field evidence source coordinate")
            elif value is not None and (not isinstance(value, str) or len(value) > 4096):
                raise ValueError("Invalid field evidence source identity")
            copied[key] = value
        refs.append(copied)
    return {"status": status, "basis": basis, "reason": reason, "source_refs": refs}


def _saved_field(sidecar: Any, field: str) -> dict | None:
    if isinstance(sidecar, dict) and field in sidecar:
        entry = sidecar[field]
        if isinstance(entry, dict):
            try:
                return field_evidence(
                    entry.get("status"), basis=entry.get("basis"), reason=entry.get("reason"),
                    source_refs=entry.get("source_refs", ()),
                )
            except (TypeError, ValueError):
                pass
        return field_evidence("unknown", basis="invalid_evidence_metadata", reason="malformed_field_evidence")
    return None


def get_field_evidence(record: dict, field: str, *, tool: bool = False) -> dict[str, Any]:
    """Read copied provenance, falling back to unknown for unstamped snapshots."""
    owner = record.get("metadata") if tool else record
    owner = owner if isinstance(owner, dict) else {}
    telemetry = owner.get("_otel")
    # Old normalized OTLP exports may have a generic tool sidecar inferred
    # from placeholder input/output. The telemetry adapter is authoritative.
    captured_telemetry = isinstance(telemetry, dict) and telemetry.get("profile") == "claude_code"
    checked = _saved_field(telemetry.get("field_evidence") if captured_telemetry else owner.get("field_evidence"), field)
    if checked is not None:
        return checked
    if isinstance(telemetry, dict):
        fields = telemetry.get("fields")
        reasons = telemetry.get("reasons")
        state = fields.get(field, "unknown") if isinstance(fields, dict) else "unknown"
        reason = reasons.get(field) if isinstance(reasons, dict) else None
        try:
            return field_evidence(
                state if isinstance(state, str) and state in STATES else "unknown",
                basis="captured_operation", reason=reason if isinstance(reason, str) else None,
            )
        except (TypeError, ValueError):
            return field_evidence("unknown", basis="invalid_evidence_metadata", reason="malformed_field_evidence")
    return field_evidence("unknown", basis="unstamped_normalized_snapshot", reason="source_presence_not_retained")


def _captured(value: Any, *, present: bool, basis: str, numeric: bool = False) -> dict:
    valid = _number(value) if numeric else value is not None
    return field_evidence(
        "observed" if present and valid else "unavailable", basis=basis,
        reason=None if present and valid else "invalid_source_value" if present else "not_recorded",
    )


def capture_step_fields(
    given: dict, *, format_id: str = "custom", tokens_estimated: bool = False,
) -> dict[str, dict]:
    """Capture partial canonical fields before placeholder values are inserted."""
    if format_id == "otlp" and isinstance(given.get("_otel"), dict):
        return {key: get_field_evidence(given, key) for key in STEP_FIELDS}
    basis = f"{format_id}:source_field"
    tokens = given.get("tokens")
    tokens = tokens if isinstance(tokens, dict) else {}
    result = {}
    for key in STEP_FIELDS[:6]:
        token = key[7:]
        entry = _captured(tokens.get(token), present=token in tokens, basis=basis, numeric=True)
        if tokens_estimated and entry["status"] == "observed":
            entry = field_evidence("estimated", basis=f"{format_id}:token_estimate", reason="heuristic_token_estimate")
        result[key] = entry
    context = tokens.get("context_window")
    result["context"] = _captured(context, present="context_window" in tokens, basis=basis, numeric=True)
    if "duration" in given and _number(given["duration"]):
        result["duration"] = field_evidence("observed", basis=basis)
    elif given.get("duration") is None and _clock(given.get("time_created_ms")) and _clock(given.get("time_completed_ms")) and given["time_completed_ms"] >= given["time_created_ms"]:
        result["duration"] = field_evidence("derived", basis=f"{format_id}:recorded_endpoints", reason="recorded_clock_difference")
    else:
        result["duration"] = _captured(given.get("duration"), present="duration" in given, basis=basis, numeric=True)
    parts = given.get("parts")
    text_parts = [p for p in parts if isinstance(p, dict) and p.get("type") in ("text", "reasoning", "compaction")] if isinstance(parts, list) else []
    visible = [p for p in text_parts if isinstance(p.get("text"), str) and not _hidden(p)]
    hidden = any(_hidden(p) for p in text_parts)
    if hidden:
        result["text"] = field_evidence("partial" if visible else "unavailable", basis=basis, reason="source_text_redacted")
    elif isinstance(given.get("text_preview"), str) or visible:
        result["text"] = field_evidence("observed", basis=basis)
    else:
        result["text"] = field_evidence("unavailable", basis=basis, reason="not_recorded")
    return result


def _hidden(part: dict) -> bool:
    metadata = part.get("metadata") if isinstance(part.get("metadata"), dict) else {}
    return any(part.get(key) is True or metadata.get(key) is True for key in ("hidden", "redacted", "encrypted")) or part.get("observability") == "hidden" or metadata.get("observability") == "hidden"


def capture_tool_fields(given: dict, *, format_id: str = "custom") -> dict[str, dict]:
    """Capture tool I/O and outcome independently, including recorded empty values."""
    metadata = given.get("metadata")
    metadata = metadata if isinstance(metadata, dict) else {}
    if format_id == "otlp" and isinstance(metadata.get("_otel"), dict):
        return {key: get_field_evidence(given, key, tool=True) for key in TOOL_FIELDS}
    basis = f"{format_id}:source_field"
    result = {}
    for field, key, flag in (("tool_inputs", "input", "_input_observed"), ("tool_outputs", "output", "_output_observed")):
        missing = metadata.get(flag) is False or field == "tool_outputs" and metadata.get("output_available") is False
        valid = isinstance(given.get(key), (str, dict, list))
        result[field] = _captured(given.get(key) if valid else None, present=key in given and not missing, basis=basis)
    status = given.get("status")
    terminal = isinstance(status, str) and status.lower() in {"completed", "complete", "success", "succeeded", "error", "failed", "failure", "cancelled", "canceled", "interrupted"}
    error = given.get("error")
    outcome = metadata.get("_outcome_observed") is not False and (terminal or bool(error))
    result["tool_outcomes"] = field_evidence("observed" if outcome else "unavailable", basis=basis, reason=None if outcome else "terminal_outcome_not_recorded")
    if "duration_ms" in given and _number(given["duration_ms"]):
        result["duration"] = field_evidence("observed", basis=basis)
    elif given.get("duration_ms") is None and _clock(given.get("time_start")) and _clock(given.get("time_end")) and given["time_end"] >= given["time_start"]:
        result["duration"] = field_evidence("derived", basis=f"{format_id}:recorded_endpoints", reason="recorded_clock_difference")
    else:
        result["duration"] = _captured(given.get("duration_ms"), present="duration_ms" in given, basis=basis, numeric=True)
    return result


def _identity(value: Any) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= 4096 else None


def _member_id(step: dict, raw: dict | None) -> str | None:
    manifest = (raw or {}).get("_import_manifest")
    members = manifest.get("members", []) if isinstance(manifest, dict) else []
    members = [member for member in members if isinstance(member, dict) and isinstance(member.get("id"), str)
               and member.get("status") == "included" and member.get("role") != "container"]
    # The adapter records this pointer only for a message in the loaded
    # buffer. Consolidated child messages share that buffer with the root.
    if (raw or {}).get("_source_format") == "opencode" and len(members) == 1:
        pointer = f"/messages/{step.get('raw_index')}"
        if any(ref.get("json_pointer") == pointer for ref in get_field_evidence(step, "text")["source_refs"]):
            return _identity(members[0]["id"])
    source = step.get("source_path")
    session = _identity(step.get("session_id"))
    candidates = []
    if isinstance(source, str) and source:
        name = source.split("!/", 1)[-1].replace("\\", "/")
        candidates = [m for m in members if m.get("name") == name]
    if len(candidates) != 1 and session:
        candidates = [m for m in (candidates or members) if m.get("session_id") == session]
    return _identity(candidates[0]["id"]) if len(candidates) == 1 else None


def attach_source_refs(steps: list[dict], *, raw: dict | None = None) -> None:
    """Attach loaded-snapshot coordinates; never resolve or read declared paths."""
    indices = Counter(step.get("index") for step in steps if type(step.get("index")) is int)
    for position, step in enumerate(steps):
        index = step.get("index")
        ref = {
            "step_position": position,
            "workflow_index": index if type(index) is int and 0 <= index <= _MAX_COORDINATE and indices[index] == 1 else None,
            "session_id": _identity(step.get("session_id")),
            "thread_id": _identity(step.get("thread_id")) or _identity(step.get("agent")) or _identity(step.get("session_id")) or "main",
            "message_id": _identity(step.get("message_id")) or _identity(step.get("id")),
            "raw_index": step.get("raw_index") if type(step.get("raw_index")) is int and 0 <= step["raw_index"] <= _MAX_COORDINATE else None,
            "member_id": _member_id(step, raw),
        }
        _attach(step, ref)
        for call_position, call in enumerate(step.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            metadata = call.get("metadata")
            if not isinstance(metadata, dict):
                continue
            call_id = _identity(call.get("tool_id")) or _identity(call.get("id"))
            parts = step.get("parts") if isinstance(step.get("parts"), list) else []
            matches = [part_position for part_position, part in enumerate(parts) if isinstance(part, dict)
                       and (part is call or call_id and (part.get("tool_id") == call_id or part.get("id") == call_id))]
            tool_ref = dict(ref, tool_call_index=call_position, call_id=call_id,
                            part_index=matches[0] if len(matches) == 1 else None)
            _attach(metadata, tool_ref)


def _attach(owner: dict, ref: dict) -> None:
    telemetry = owner.get("_otel")
    captured_telemetry = isinstance(telemetry, dict) and telemetry.get("profile") == "claude_code"
    fields = (telemetry if captured_telemetry else owner).get("field_evidence")
    if not isinstance(fields, dict):
        return
    for key in list(fields):
        entry = fields[key]
        if not isinstance(entry, dict):
            continue
        try:
            copied = field_evidence(entry.get("status"), basis=entry.get("basis"), reason=entry.get("reason"), source_refs=entry.get("source_refs", ()))
            refs = copied["source_refs"]
            if refs:
                copied["source_refs"] = [{**ref, **item, "step_position": ref["step_position"],
                                          "workflow_index": ref["workflow_index"],
                                          **({"tool_call_index": ref["tool_call_index"]} if "tool_call_index" in ref else {})}
                                         for item in refs]
            elif not captured_telemetry:
                copied["source_refs"] = [dict(ref)]
            fields[key] = field_evidence(**copied)
        except (TypeError, ValueError):
            fields[key] = field_evidence("unknown", basis="invalid_evidence_metadata", reason="malformed_field_evidence",
                                         source_refs=[] if captured_telemetry else [ref])
