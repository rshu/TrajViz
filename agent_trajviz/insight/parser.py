"""Data loading, parsing, and aggregate metrics."""

import copy
import json
import math
from collections.abc import Iterable, Mapping
from typing import Any

from .formats.common import as_text
from .loaders import safe_get

# Fields whose absence makes the whole Metrics table unavailable. Reasoning is
# optional: many formats never report it (show per-row N/A instead of fake 0).
_TOKEN_METRIC_FIELDS = {
    "total": "Total Tokens",
    "input": "Input Tokens",
    "output": "Output Tokens",
}


def _optional_token_count(tokens: dict, key: str) -> int | None:
    """Return an int token count when *key* was reported, else None.

    NaN/Infinity are rejected: JSON permits those literals and ``int(inf)``
    raises ``OverflowError``, which would escape ``parse_steps``.
    """
    value = _as_number(tokens.get(key))
    return int(value) if value is not None else None


def usable_token_count(value) -> int | None:
    """A token count that can be summed, or ``None`` when it cannot.

    A token count is a physical quantity: it is a finite, non-negative
    integer. Some exports violate that — OpenCode subtracts the cache read
    from the prompt size, which double-subtracts against providers whose
    ``input_tokens`` is already cache-exclusive, and writes a NEGATIVE input.
    Such a record cannot be repaired without guessing, so it is reported as
    unknown rather than summed into a total or clamped to a false zero.
    """
    value = _as_number(value)
    return int(value) if value is not None and value >= 0 else None


def _finite_token(value) -> int | float:
    """A reported token value with unusable numbers replaced by 0."""
    value = _as_number(value)
    return value if value is not None else 0


def cache_read_share(cache_read_tokens, total_tokens) -> float | None:
    """Cache-read share of one step's tokens, or ``None`` when that is not a share.

    Every supported format keeps the cache read INSIDE the step total —
    OpenCode and Claude Code as an addend, Codex nested inside ``input`` — so
    a self-consistent record satisfies ``0 <= cache_read <= total``. When it
    does not, the quotient is not a fraction and must not be rendered as a
    percentage: a corrupt OpenCode record produced a share above 25,000%
    reported as "strong cache reuse". The condition is per-step, not per-format.
    """
    cache_read = usable_token_count(cache_read_tokens)
    total = usable_token_count(total_tokens)
    if cache_read is None or total is None or total <= 0:
        return None
    if cache_read > total:
        return None
    return cache_read / total


def _missing_token_metric_fields(tokens_info: dict) -> list[str]:
    """Return display labels for token fields absent from the source payload."""
    missing = [
        label
        for key, label in _TOKEN_METRIC_FIELDS.items()
        if key not in tokens_info or tokens_info.get(key) is None
    ]
    cache = tokens_info.get("cache")
    if not isinstance(cache, dict) or "read" not in cache or cache.get("read") is None:
        missing.append("Cache Read")
    if not isinstance(cache, dict) or "write" not in cache or cache.get("write") is None:
        missing.append("Cache Write")
    return missing


def token_segments(
    total_tokens: int,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int = 0,
) -> dict:
    """Disjoint token segments that add up to the step's reported total.

    Formats disagree about how their fields nest, and so do models inside one
    format: Claude Code reports input, cache read, cache write and output as
    disjoint fields; Codex puts the cache read inside input and reasoning
    inside output; OpenCode/Opus keeps reasoning disjoint while OpenCode/GLM
    nests it inside output. Hard-coding any one reading drew the others wrong.

    Four readings, each with the total it implies:

    ==============================  ==============================
    fresh input, reasoning disjoint  input+output+reasoning+cache_read+cache_write
    fresh input, reasoning nested    input+output+cache_read+cache_write
    input incl. cache, disjoint      input+output+reasoning
    input incl. cache, nested        input+output
    ==============================  ==============================

    The reading whose implied total is closest to the observed total wins;
    ties go to the earlier row, which keeps the previous preference for a
    cache-exclusive input. Returns ``fresh``, ``cache_read``, ``cache_write``,
    ``output`` (excluding reasoning), ``reasoning`` and the chosen ``reading``.
    Segments are clamped at zero, so a corrupt step cannot draw a negative bar.
    """
    total = total_tokens or 0
    inp = input_tokens or 0
    out = output_tokens or 0
    rea = reasoning_tokens or 0
    cr = cache_read_tokens or 0
    cw = cache_write_tokens or 0

    if total > 0 and inp == 0 and out == 0 and rea == 0 and cr == 0 and cw == 0:
        # No breakdown at all: the whole total is all we know.
        return {"fresh": total, "cache_read": 0, "cache_write": 0, "output": 0,
                "reasoning": 0, "reading": "total_only"}

    readings = (
        ("fresh_disjoint", inp + out + rea + cr + cw),
        ("fresh_nested", inp + out + cr + cw),
        ("cached_disjoint", inp + out + rea),
        ("cached_nested", inp + out),
    )
    reading = min(readings, key=lambda r: abs(total - r[1]))[0]
    cache_exclusive = reading.startswith("fresh")
    nested = reading.endswith("nested")
    return {
        "fresh": max(0, inp if cache_exclusive else inp - cr),
        "cache_read": max(0, cr),
        "cache_write": max(0, cw) if cache_exclusive else 0,
        "output": max(0, out - rea if nested else out),
        "reasoning": max(0, rea),
        "reading": reading,
    }


def infer_non_cache_input(
    total_tokens: int,
    input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    cache_read_tokens: int,
    cache_write_tokens: int = 0,
) -> int:
    """Fresh (non-cache-read, non-cache-write) input tokens; see :func:`token_segments`."""
    return token_segments(total_tokens, input_tokens, output_tokens, reasoning_tokens,
                          cache_read_tokens, cache_write_tokens)["fresh"]


def step_token_segments(tokens: dict) -> dict:
    """Apply the canonical disjoint breakdown to a step's recorded usage."""
    return token_segments(
        tokens.get("total", 0), tokens.get("input", 0), tokens.get("output", 0),
        tokens.get("reasoning", 0), tokens.get("cache_read", 0), tokens.get("cache_write", 0),
    )


def _retained_visibility(value: Mapping[str, Any]) -> dict:
    """Preserve explicit restrictions through native message normalization."""
    flags: dict[str, Any] = {}
    for owner in (value, value.get("metadata")):
        if not isinstance(owner, Mapping):
            continue
        for key in ("hidden", "redacted", "encrypted", "inherited", "is_copied_context"):
            if key in owner and owner[key] is not None and owner[key] is not False:
                flags[key] = True
        for key in ("observability", "visibility"):
            status = owner.get(key)
            if status is not None and status not in ("recorded", "visible", "public"):
                flags[key] = status if isinstance(status, str) and status in (
                    "hidden", "redacted", "encrypted", "inherited", "withheld", "private"
                ) else "unknown"
    return flags


def _parse_parts(
    parts_raw: list, *, opencode_part_source: tuple[int, str, list[int] | None] | None = None,
) -> tuple[list, list, int, bool, str]:
    """Parse raw parts into structured parts, tool calls, error count, reasoning flag, and preview."""
    from .tool_failure import tool_call_reports_failure

    parts = []
    tool_calls = []
    errors = 0
    has_reasoning = False
    text_preview = ""
    synthetic_text_preview = ""

    for part_index, p in enumerate(parts_raw):
        if not isinstance(p, dict):
            continue
        ptype = p.get("type", "unknown")

        if ptype == "text":
            txt = p.get("text", "")
            parts.append({
                "type": "text", "text": txt,
                "synthetic": bool(p.get("synthetic", False)),
                "metadata": p.get("metadata", {}) if isinstance(p.get("metadata"), dict) else {},
                "time": p.get("time", {}) if isinstance(p.get("time"), dict) else {},
                "part_id": p.get("id", ""),
                "session_id": p.get("sessionID", ""),
                "message_id": p.get("messageID", ""),
                **_retained_visibility(p),
            })
            if p.get("synthetic") and not synthetic_text_preview:
                synthetic_text_preview = txt
            elif not p.get("synthetic") and not text_preview:
                text_preview = txt
        elif ptype == "reasoning":
            parts.append({
                "type": "reasoning", "text": p.get("text", ""),
                "time": p.get("time", {}) if isinstance(p.get("time"), dict) else {},
                "part_id": p.get("id", ""),
                "session_id": p.get("sessionID", ""),
                "message_id": p.get("messageID", ""),
            })
            has_reasoning = True
            if not text_preview:
                text_preview = p.get("text", "")
        elif ptype in ("tool_call", "tool"):
            state = p.get("state", {})
            if not isinstance(state, dict):
                state = {"status": str(state)}
            tool_name = p.get("tool_name", p.get("name", p.get("tool", "?")))
            status = state.get("status", p.get("status", "?"))
            tool_input = state.get("input", p.get("input", p.get("arguments", {})))
            tool_output = state.get("output", p.get("output", ""))
            compacted_at = safe_get(state, "time", "compacted", default=None)
            tc = {
                "type": "tool_call", "tool_name": tool_name,
                "tool_id": p.get("tool_id", p.get("callID", p.get("id", ""))), "status": status,
                "title": state.get("title", ""),
                "input": tool_input,
                "output": tool_output,
                "error": p.get("error") or state.get("error") or None,
                "error_type": p.get("error_type"),
                "time_created": safe_get(p, "time", "created", default=None),
                "time_updated": safe_get(p, "time", "updated", default=None),
                "time_start": safe_get(state, "time", "start", default=None),
                "time_end": safe_get(state, "time", "end", default=None),
                "time_compacted": compacted_at,
                "duration_ms": safe_get(state, "metadata", "totalDurationMs", default=None),
                "metadata": state.get("metadata", {}),
                "part_id": p.get("id", ""),
                "session_id": p.get("sessionID", ""),
                "message_id": p.get("messageID", ""),
            }
            # Read presence before the normalized call supplies empty values.
            # Adapter-specific entries describe transformations that cannot
            # be recovered from this common message layout.
            from .native_evidence import capture_tool_fields

            source_call = {}
            for key, aliases in (("input", ("input", "arguments")), ("output", ("output",)),
                                 ("status", ("status",)), ("error", ("error",))):
                for candidate in (state, p):
                    found = next((alias for alias in aliases if alias in candidate), None)
                    if found is not None:
                        source_call[key] = candidate[found]
                        break
            for key in ("time_start", "time_end", "duration_ms"):
                if tc.get(key) is not None:
                    source_call[key] = tc[key]
            metadata = dict(tc["metadata"]) if isinstance(tc["metadata"], dict) else {}
            source_call["metadata"] = metadata
            fields = capture_tool_fields(source_call, format_id="message_record")
            if isinstance(metadata.get("field_evidence"), dict):
                fields.update(metadata["field_evidence"])
            if opencode_part_source is not None:
                raw_index, part_key, source_positions = opencode_part_source
                native_part = part_index if source_positions is None else source_positions[part_index]
                ref = {"raw_index": raw_index, "part_index": native_part,
                       "json_pointer": f"/messages/{raw_index}/{part_key}/{native_part}"}
                for evidence in fields.values():
                    evidence["source_refs"] = [dict(ref)]
            metadata["field_evidence"] = fields
            tc["metadata"] = metadata
            parts.append(tc)
            tool_calls.append(tc)
            if tool_call_reports_failure(tc):
                errors += 1
            if not text_preview:
                text_preview = f"[Tool: {tool_name}] {tc['title']}"
        elif ptype in ("step_start", "step-start"):
            parts.append({
                "type": "step_start", "name": p.get("name", ""),
                "time": p.get("time", {}) if isinstance(p.get("time"), dict) else {},
                "part_id": p.get("id", ""),
            })
        elif ptype in ("step_finish", "step-finish"):
            parts.append({
                "type": "step_finish", "name": p.get("name", ""),
                "reason": p.get("reason", ""),
                "tokens": p.get("tokens", {}) if isinstance(p.get("tokens"), dict) else {},
                "cost": p.get("cost"),
                "time": p.get("time", {}) if isinstance(p.get("time"), dict) else {},
                "part_id": p.get("id", ""),
            })
        elif ptype == "compaction":
            summary_text = p.get("summary") or p.get("text") or ""
            if not isinstance(summary_text, str):
                summary_text = str(summary_text) if summary_text else ""
            parts.append({
                "type": "compaction",
                "summary": summary_text,
                "reason": p.get("reason", ""),
                "recent": p.get("recent", ""),
                "time": p.get("time", {}) if isinstance(p.get("time"), dict) else {},
                "part_id": p.get("id", ""),
                "session_id": p.get("sessionID", ""),
                "message_id": p.get("messageID", ""),
            })
            if not text_preview and summary_text:
                text_preview = summary_text
        elif ptype == "snapshot":
            parts.append({"type": "snapshot", "data": p.get("data", p.get("snapshot", {}))})
        elif ptype == "patch":
            patch_raw = p.get("raw", p)
            if not isinstance(patch_raw, dict):
                patch_raw = {}
            parts.append({
                "type": "patch", "hash": patch_raw.get("hash", ""),
                "files": patch_raw.get("files", []), "id": patch_raw.get("id", ""),
                "session_id": patch_raw.get("sessionID", ""),
                "message_id": patch_raw.get("messageID", ""),
                "diff_content": patch_raw.get("diff", patch_raw.get("diff_content", "")),
            })
        else:
            # Presence markers (images/files and future content types) retain
            # declared generated-context provenance just like text parts.
            parts.append({"type": ptype, "raw": p,
                          **({"synthetic": bool(p["synthetic"])} if "synthetic" in p else {})})

    return parts, tool_calls, errors, has_reasoning, text_preview or synthetic_text_preview


# ---------------------------------------------------------------------------
# Step-model type contract
# ---------------------------------------------------------------------------
# Converters copy these fields from the export as found, so a value of the
# wrong type (an id recorded as a list, a finish reason as a number, a tool
# output as a boolean) used to travel into every consumer that assumes a string
# and break the whole load at whichever one touched it first. The contract is
# enforced once, here, so the step model has stable types regardless of format.
# Real exports already satisfy it: normalisation is a no-op on well-formed data.
_STEP_TEXT_FIELDS = (
    "finish", "model_id", "provider_id", "agent", "mode", "message_id", "id",
    "parent_id", "session_id", "cwd", "root", "parent_session_id", "session_title",
    "text_preview", "message_type", "compaction_reason",
)
_STEP_TIME_FIELDS = ("time_created_ms", "time_completed_ms")
_TOOL_TEXT_FIELDS = ("tool_id", "title", "part_id", "session_id", "message_id")
_TOOL_TIME_FIELDS = ("time_created", "time_updated", "time_start", "time_end", "time_compacted")
# 9999-12-31T23:59:59.999Z, the last instant ``datetime`` can represent. A larger
# or non-positive epoch is not a clock reading, and formatting it raises.
_MAX_EPOCH_MS = 253_402_300_799_999


def _as_epoch_ms(value):
    """A plausible epoch-milliseconds number, else ``None``."""
    value = _as_number(value)
    if value is None or value <= 0 or value > _MAX_EPOCH_MS:
        return None
    return value


def _as_number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return value if math.isfinite(value) else None
    except OverflowError:
        # Python ints are unbounded; statistics and charts still need values
        # representable by the finite numeric domain used by the model.
        return None


def _normalize_tool_call(tc: dict) -> None:
    tc["tool_name"] = as_text(tc.get("tool_name")) or "?"
    tc["status"] = as_text(tc.get("status")) or "?"
    for key in _TOOL_TEXT_FIELDS:
        if key in tc:
            tc[key] = as_text(tc[key])
    for key in _TOOL_TIME_FIELDS:
        if key in tc:
            tc[key] = _as_epoch_ms(tc[key])
    if "duration_ms" in tc:
        tc["duration_ms"] = _as_number(tc["duration_ms"])
    inp = tc.get("input")
    if not isinstance(inp, (dict, str, list)):
        tc["input"] = as_text(inp) or {}
    out = tc.get("output")
    if not isinstance(out, (str, dict, list)):
        tc["output"] = as_text(out)
    err = tc.get("error")
    if isinstance(err, (dict, list)):
        # Keep the failure signal (truthiness) and its detail, as text.
        tc["error"] = json.dumps(err, default=str, ensure_ascii=False)[:2000]
    elif isinstance(err, bool):
        tc["error"] = "true" if err else None
    elif err is not None and not isinstance(err, str):
        tc["error"] = as_text(err) or None
    if "error_type" in tc and tc["error_type"] is not None and not isinstance(tc["error_type"], str):
        tc["error_type"] = as_text(tc["error_type"]) or None
    if "metadata" in tc and not isinstance(tc["metadata"], dict):
        tc["metadata"] = {}


def _normalize_step(step: dict) -> None:
    """Enforce the step model's field types in place (see the block comment above)."""
    role = step.get("role")
    if not isinstance(role, str) or not role:
        step["role"] = as_text(role) or "?"
    for key in (*_STEP_TEXT_FIELDS, "source_path", "parent_agent_id"):
        if key in step:
            step[key] = as_text(step[key])
    for key in _STEP_TIME_FIELDS:
        if key in step:
            step[key] = _as_epoch_ms(step[key])
    if "duration" in step:
        step["duration"] = _as_number(step["duration"])
    if "session_depth" in step and (isinstance(step["session_depth"], bool)
                                    or not isinstance(step["session_depth"], int)):
        step["session_depth"] = None
    # Only coerced when present: custom steps may omit this flag and the
    # metrics layer branches on its absence. `summary` is deliberately left
    # alone — OpenCode records a dict there and consumers test `is True`.
    if "is_sub_agent" in step and not isinstance(step["is_sub_agent"], bool):
        flag = step["is_sub_agent"]
        step["is_sub_agent"] = bool(flag) if isinstance(flag, int) else False
    parts = step.get("parts")
    if not isinstance(parts, list):
        step["parts"] = parts = []
    for part in parts:
        if isinstance(part, dict):
            if "type" in part:
                part["type"] = as_text(part["type"])
            if "text" in part and not isinstance(part["text"], str):
                part["text"] = as_text(part["text"])
    calls = step.get("tool_calls")
    if not isinstance(calls, list):
        step["tool_calls"] = calls = []
    calls[:] = [tc for tc in calls if isinstance(tc, dict)]
    for tc in calls:
        _normalize_tool_call(tc)
    step["tool_call_count"] = len(calls)


_STEP_DEFAULTS = {
    **dict.fromkeys(_STEP_TEXT_FIELDS, ""),
    **dict.fromkeys(_STEP_TIME_FIELDS),
    "duration": None, "session_depth": None, "summary": False,
}
_TOOL_DEFAULTS = {
    "type": "tool_call", "input": {}, "output": "", "error": None, "error_type": None,
    "duration_ms": None, "metadata": {},
    **dict.fromkeys(_TOOL_TEXT_FIELDS, ""),
    **dict.fromkeys(_TOOL_TIME_FIELDS),
}
_TOKEN_FIELDS = (("input", "Input Tokens"), ("output", "Output Tokens"),
                 ("cache_read", "Cache Read"), ("cache_write", "Cache Write"))
_TOKEN_EXTRAS = ("context_window", "prompt_peak", "prompt_peak_cache_read")


def _complete_tokens(given: object) -> tuple[dict, list[str]]:
    """A caller's token counts as the step model holds them, and the fields it did not report."""
    given = given if isinstance(given, Mapping) else {}
    tokens = {key: _finite_token(given.get(key, 0)) for key, _ in _TOKEN_FIELDS}
    missing = [label for key, label in _TOKEN_FIELDS if _optional_token_count(given, key) is None]
    reasoning = _optional_token_count(given, "reasoning")
    if reasoning is not None:
        tokens["reasoning"] = reasoning
    total = _optional_token_count(given, "total")
    if total is None and len(missing) < len(_TOKEN_FIELDS):
        # Every reported field counted once, as the model defines ``total``.
        total = sum(tokens.values())
    if total is None:
        missing.insert(0, "Total Tokens")
    tokens["total"] = total or 0
    for key in _TOKEN_EXTRAS:
        value = _optional_token_count(given, key)
        if value is not None and value >= 0:
            tokens[key] = value
    return {"total": tokens.pop("total"), **tokens}, missing


def complete_steps(steps: Iterable[Any], *, tokens_estimated: bool = False) -> list[dict]:
    """Steps a caller parsed (``Trajectory.from_steps``), completed to the step model.

    Each step is copied, never modified. Every key a loader fills is filled
    with the value a format that does not record it gets, then the model's
    types are enforced as for loaded steps (:func:`_normalize_step`). Beyond
    defaults: ``index`` is the position; a tool call without ``status`` is
    ``"error"`` when it records a failure, else ``"completed"``;
    ``error_count`` counts recorded failure markers; a step without ``parts`` gets
    its ``text_preview`` and tool calls as parts; ``tokens["total"]`` defaults
    to the sum of the reported fields; ``duration`` to the span between
    ``time_created_ms`` and ``time_completed_ms``. With *tokens_estimated*,
    ``field_evidence`` records the reported token counts, and a total summed
    from them, as estimates rather than observations.

    Raises :class:`TypeError` for a step that is not a mapping.
    """
    from .tool_failure import tool_call_reports_failure
    from .native_evidence import attach_source_refs, capture_step_fields, capture_tool_fields

    completed = []
    for position, given in enumerate(steps):
        if not isinstance(given, Mapping):
            raise TypeError(f"step {position} is a {type(given).__name__}, not a mapping")
        step = copy.deepcopy(dict(given))
        if not isinstance(step.get("_otel"), dict):
            fields = capture_step_fields(step, tokens_estimated=tokens_estimated)
            if isinstance(step.get("field_evidence"), dict):
                fields.update(step["field_evidence"])
            step["field_evidence"] = fields
        for key, default in _STEP_DEFAULTS.items():
            step.setdefault(key, copy.copy(default))
        step["index"] = position
        if not isinstance(step.get("raw_index"), int) or isinstance(step.get("raw_index"), bool):
            step["raw_index"] = position
        given_tokens = step.get("tokens")
        step["tokens"], missing = _complete_tokens(given_tokens)
        step.setdefault("_metrics_unavailable_fields", missing)
        reported_total = usable_token_count(given_tokens.get("total")) if isinstance(given_tokens, Mapping) else None
        if not isinstance(step.get("_otel"), dict) and reported_total is None and "Total Tokens" not in missing:
            from .native_evidence import field_evidence

            supplied = given.get("field_evidence")
            if not isinstance(supplied, Mapping) or "tokens.total" not in supplied:
                component_states = [step["field_evidence"][f"tokens.{key}"]["status"] for key, _ in _TOKEN_FIELDS]
                if "estimated" in component_states:
                    # A sum with a heuristic addend is itself an estimate.
                    status, reason = "estimated", "heuristic_token_estimate"
                elif all(state == "observed" for state in component_states):
                    status, reason = "derived", None
                else:
                    status, reason = "partial", "usage_components_missing_or_invalid"
                step["field_evidence"]["tokens.total"] = field_evidence(
                    status, basis="normalized_reported_component_sum", reason=reason,
                )
        # Persist provenance even on an empty row so completing it again
        # cannot mistake its normalized zero for an explicitly reported one.
        step.setdefault("_token_total_observed", reported_total is not None or not any(
            label in missing for label in ("Total Tokens", "Input Tokens", "Output Tokens")
        ))
        calls = step.get("tool_calls")
        calls = [tc for tc in calls if isinstance(tc, dict)] if isinstance(calls, list) else []
        for tc in calls:
            metadata = dict(tc["metadata"]) if isinstance(tc.get("metadata"), dict) else {}
            # As for steps above: a captured operation's flags are its evidence.
            # Its converter fills absent I/O with placeholders, not recordings.
            if not isinstance(metadata.get("_otel"), dict):
                fields = capture_tool_fields(tc)
                if isinstance(metadata.get("field_evidence"), dict):
                    fields.update(metadata["field_evidence"])
                metadata["field_evidence"] = fields
            tc["metadata"] = metadata
            for key, default in _TOOL_DEFAULTS.items():
                tc.setdefault(key, copy.copy(default))
            if not tc.get("status"):
                tc["status"] = "error" if tool_call_reports_failure(tc) else "completed"
            # Preview construction below reads tool_name before the final
            # normalization pass; incomplete custom calls still need a name.
            _normalize_tool_call(tc)
        step["tool_calls"] = calls
        if "parts" in step:
            parts = step["parts"]
            step["parts"] = [part for part in parts if isinstance(part, dict)] if isinstance(parts, list) else []
        if "parts" not in step:
            text = step.get("text_preview")
            step["parts"] = ([{"type": "text", "text": text, "synthetic": False,
                               "metadata": {"derived_from_text_preview": True}, "time": {},
                               "part_id": "", "session_id": "", "message_id": ""}]
                             if isinstance(text, str) and text else []) + calls
        if not step.get("text_preview"):
            *_, preview = _parse_parts([p for p in step["parts"] if isinstance(p, dict)
                                        and p.get("type") in ("text", "reasoning", "compaction")])
            if not preview and calls:
                preview = f"[Tool: {calls[0]['tool_name']}] {calls[0].get('title') or ''}"
            step["text_preview"] = preview
        if not isinstance(step.get("has_reasoning"), bool):
            step["has_reasoning"] = any(isinstance(p, dict) and p.get("type") == "reasoning" for p in step["parts"])
        errors = step.get("error_count")
        if not isinstance(errors, int) or isinstance(errors, bool) or errors < 0:
            step["error_count"] = sum(1 for tc in calls if tool_call_reports_failure(tc))
        step.setdefault("message_type", "")
        step.setdefault("is_compaction_checkpoint",
                        step.get("message_type") == "compaction" or step.get("role") == "compaction")
        start, end = step.get("time_created_ms"), step.get("time_completed_ms")
        if step.get("duration") is None and _as_epoch_ms(start) and _as_epoch_ms(end) and end >= start:
            step["duration"] = round((end - start) / 1000.0, 2)
        _normalize_step(step)
        completed.append(step)
    attach_source_refs(completed)
    return completed


def parse_steps(raw: dict) -> list[dict]:
    """Normalize each message in trajectory[] into a step dict."""
    if raw.get("_atif_format") and isinstance(raw.get("_atif_parsed_steps"), list):
        # ATIF timestamps identify individual events. Do not infer request or
        # tool runtimes from subsequent steps or a session's final timestamp.
        steps = complete_steps(raw["_atif_parsed_steps"])
        from .native_evidence import attach_source_refs

        attach_source_refs(steps, raw=raw)
        return steps
    if raw.get("_otlp_format") and isinstance(raw.get("_otlp_parsed_steps"), list):
        return complete_steps(raw["_otlp_parsed_steps"])
    # Native Claude timestamps bound observed blocks/tool results. A final
    # response's timestamp alone does not reveal its generation duration.
    if raw.get("_claude_code_format") and "_claude_code_parsed_steps" in raw:
        steps = raw["_claude_code_parsed_steps"]
        for step in steps:
            _normalize_step(step)
        from .native_evidence import attach_source_refs

        attach_source_refs(steps, raw=raw)
        return steps

    trajectory = raw.get("trajectory", [])
    if not isinstance(trajectory, list) or not trajectory:
        trajectory = raw.get("messages", [])
    if not isinstance(trajectory, list):
        return []

    steps = []
    for idx, msg in enumerate(trajectory):
        if not isinstance(msg, dict):
            continue
        info = msg.get("info") if isinstance(msg.get("info"), dict) else {}
        message_type = msg.get("type") or info.get("type") or ""
        if not isinstance(message_type, str):
            message_type = ""
        is_compaction_checkpoint = message_type == "compaction"
        role = msg.get("role") or safe_get(info, "role", default="")
        if not role:
            role = "compaction" if is_compaction_checkpoint else "?"
        summary_flag = info.get("summary", False)

        tokens_info = safe_get(info, "tokens", default={})
        if not isinstance(tokens_info, dict):
            tokens_info = {}
        metrics_unavailable_fields = _missing_token_metric_fields(tokens_info)
        reasoning = _optional_token_count(tokens_info, "reasoning")
        # NaN/Infinity are dropped here rather than downstream: JSON permits
        # the bare literals, and a non-finite token count propagates into
        # every aggregate before raising deep inside statistics.median().
        # A NEGATIVE value is preserved — it is a real signal that the export
        # is self-inconsistent, and the metrics layer counts those steps
        # instead of silently summing them.
        tokens = {
            "total": _finite_token(tokens_info.get("total", 0)),
            "input": _finite_token(tokens_info.get("input", 0)),
            "output": _finite_token(tokens_info.get("output", 0)),
            "cache_read": _finite_token(safe_get(tokens_info, "cache", "read", default=0)),
            "cache_write": _finite_token(safe_get(tokens_info, "cache", "write", default=0)),
        }
        if reasoning is not None:
            tokens["reasoning"] = reasoning
        # Formats that log per-message window contributions (ICode) resolve
        # the live context-window occupancy in their converter; per-step
        # totals are that step's own tokens, not the window size.
        window = _optional_token_count(tokens_info, "context_window")
        if window is not None and window >= 0:
            tokens["context_window"] = window
        # A step that merged several model responses (Codex) also records its
        # largest single request: totals sum the responses, occupancy must not.
        peak = _optional_token_count(tokens_info, "prompt_peak")
        if peak is not None and peak >= 0:
            tokens["prompt_peak"] = peak
            peak_cached = _optional_token_count(tokens_info, "prompt_peak_cache_read")
            if peak_cached is not None and 0 <= peak_cached <= peak:
                tokens["prompt_peak_cache_read"] = peak_cached

        t_created = safe_get(info, "time", "created", default=None)
        t_completed = safe_get(info, "time", "completed", default=None)
        duration = None
        if (
            isinstance(t_created, (int, float)) and t_created > 0
            and isinstance(t_completed, (int, float))
        ):
            duration = round((t_completed - t_created) / 1000.0, 2)

        raw_parts = msg.get("parts", [])
        if not isinstance(raw_parts, list):
            raw_parts = []
        source_index = info.get("rawIndex")
        native_record = info.get("_opencode_native_record")
        opencode_index = source_index if (
            native_record in ("typed", "wrapped", "desktop") and type(source_index) is int and source_index >= 0
        ) else None
        part_source = None
        if opencode_index is not None and native_record == "wrapped":
            part_source = (opencode_index, "parts", None)
        if opencode_index is not None and native_record == "desktop":
            positions = info.get("_opencode_content_positions")
            if isinstance(positions, list) and len(positions) == len(raw_parts):
                part_source = (opencode_index, "content", positions)
        parts, tool_calls, errors, has_reasoning, text_preview = _parse_parts(raw_parts, opencode_part_source=part_source)

        from .native_evidence import capture_step_fields, field_evidence

        flat_source_tokens = {key: tokens_info[key] for key in ("total", "input", "output", "reasoning", "context_window")
                              if key in tokens_info}
        source_cache = tokens_info.get("cache")
        if isinstance(source_cache, dict):
            flat_source_tokens.update({f"cache_{key}": source_cache[key] for key in ("read", "write") if key in source_cache})
        field_states = capture_step_fields(
            {"tokens": flat_source_tokens, "parts": raw_parts,
             "time_created_ms": t_created, "time_completed_ms": t_completed},
            format_id=str(raw.get("_source_format") or "message_record"),
            tokens_estimated=bool(raw.get("_cursor_format") or raw.get("_cursor_stream_format")),
        )
        if "total" not in tokens_info:
            # This path preserves the recorder's numeric layout; unlike
            # complete_steps it does not synthesize an absent total.
            field_states["tokens.total"] = field_evidence(
                "unavailable", basis="message_usage_fields", reason="total_not_recorded",
            )
        if isinstance(info.get("field_evidence"), dict):
            field_states.update(info["field_evidence"])
        if opencode_index is not None:
            ref = {"raw_index": opencode_index, "json_pointer": f"/messages/{opencode_index}"}
            for evidence in field_states.values():
                evidence["source_refs"] = [dict(ref)]

        finish = safe_get(info, "finish", default="")
        path_info = safe_get(info, "path", default={})
        if not isinstance(path_info, dict):
            path_info = {}
        steps.append({
            "index": idx, "raw_index": idx, "role": role, "tokens": tokens, "duration": duration,
            "parts": parts, "tool_calls": tool_calls,
            "tool_call_count": len(tool_calls), "error_count": errors,
            "has_reasoning": has_reasoning, "text_preview": text_preview,
            **_retained_visibility(msg), **_retained_visibility(info),
            "finish": finish,
            "model_id": safe_get(info, "modelID", default=""),
            "provider_id": safe_get(info, "providerID", default=""),
            "time_created_ms": t_created, "time_completed_ms": t_completed,
            "agent": safe_get(info, "agent", default=""),
            "mode": safe_get(info, "mode", default=""),
            "message_id": (
                msg.get("message_id", "")
                or (info.get("id", "") if raw.get("_codearts_format") else "")
            ),
            "id": safe_get(info, "id", default=""),
            "parent_id": safe_get(info, "parentID", default=""),
            "session_id": safe_get(info, "sessionID", default=""),
            "cwd": path_info.get("cwd", ""), "root": path_info.get("root", ""),
            "is_sub_agent": info.get("isSubAgent", False),
            "parent_session_id": info.get("parentSessionID", ""),
            "session_depth": info.get("sessionDepth"),
            "session_title": info.get("sessionTitle", ""),
            "summary": summary_flag,
            "message_type": message_type,
            "is_compaction_checkpoint": is_compaction_checkpoint,
            "compaction_reason": info.get("reason", "") if is_compaction_checkpoint else "",
            "_metrics_unavailable_fields": metrics_unavailable_fields,
            "field_evidence": field_states,
        })
        if raw.get("_opencode_v2") is True and native_record == "typed" and info.get("_opencode_v2_native_parent"):
            steps[-1]["_opencode_v2_native_parent"] = info["_opencode_v2_native_parent"]
        if isinstance(info.get("sourcePath"), str):
            steps[-1]["source_path"] = info["sourcePath"]
        from .pricing_capture import is_converter_charge_evidence, validate_charge_evidence
        from .pricing_identity import is_converter_pricing_identity, validate_pricing_identity

        if is_converter_charge_evidence(info.get("_charge_evidence")):
            steps[-1]["_charge_evidence"] = validate_charge_evidence(info["_charge_evidence"])
        identity = info.get("_pricing_identity")
        if is_converter_pricing_identity(identity):
            steps[-1]["_pricing_identity"] = validate_pricing_identity(identity, identity["basis"].split(".", 1)[0])
        if isinstance(source_index, int) and not isinstance(source_index, bool) and source_index >= 0:
            steps[-1]["raw_index"] = source_index
        if opencode_index is not None:
            previous = info.get("_opencode_legacy_raw_index", idx)
            # Portable review files written before source recovery used this
            # position. The public ref above always names the actual source.
            if previous != opencode_index:
                steps[-1]["_opencode_legacy_raw_index"] = previous

    for step in steps:
        _normalize_step(step)
    if raw.get("_pi_format") or raw.get("_dsh_native_v4") or raw.get("_opencode_v2"):
        for step, message in zip(steps, (m for m in trajectory if isinstance(m, dict)), strict=True):
            info = message.get("info") or {}
            if info.get("timing_source") == "model_request":
                step["timing_source"] = "model_request"
            if isinstance(info.get("compaction_metadata"), dict):
                step["compaction_metadata"] = info["compaction_metadata"]
    else:
        _fill_missing_last_step_duration(steps, raw)
    _annotate_spawned_subagents(steps, raw)
    from .native_evidence import attach_source_refs

    attach_source_refs(steps, raw=raw)
    return steps


def spawned_child_session_id(
    metadata: object,
    *,
    caller_session_id: str = "",
    root_session_id: str = "",
) -> str:
    """Child session id from Task-tool metadata, or '' if this is not a spawn.

    Ignores self-spawns and (when given) the trajectory root session, which
    nested tool parts sometimes echo incorrectly.
    """
    if not isinstance(metadata, dict):
        return ""
    from .formats.opencode_v2 import native_subagent_resume_requested

    if native_subagent_resume_requested(metadata):
        return ""
    child_id = (
        metadata.get("sessionId")
        or metadata.get("sessionID")
        or metadata.get("session_id")
    )
    if not isinstance(child_id, str) or not child_id:
        return ""
    if caller_session_id and child_id == caller_session_id:
        return ""
    if root_session_id and child_id == root_session_id:
        return ""
    return child_id


def _annotate_spawned_subagents(steps: list[dict], raw: dict | None = None) -> None:
    """Mark child sessions spawned via Task/agent tools as sub-agents.

    OpenCode exports often leave ``isSubAgent`` unset on child messages while
    recording ``metadata.sessionId`` / ``parentSessionId`` on the parent's
    task tool part. Infer those links so timelines, agent cards, and
    sub-agent session grouping see the real hierarchy.

    Never treats the trajectory root session as a spawned child (nested tool
    parts can incorrectly echo the parent session id).
    """
    root_sid = ""
    if isinstance(raw, dict):
        info = raw.get("info") if isinstance(raw.get("info"), dict) else {}
        candidate = info.get("id") or ""
        if isinstance(candidate, str):
            root_sid = candidate
    if not root_sid:
        for step in steps:
            if isinstance(step, dict) and step.get("session_id"):
                root_sid = str(step["session_id"])
                break

    child_to_parent: dict[str, str] = {}
    for step in steps:
        if not isinstance(step, dict):
            continue
        parent_sid = step.get("session_id") or ""
        for tc in step.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            meta = tc.get("metadata") if isinstance(tc.get("metadata"), dict) else {}
            child_id = spawned_child_session_id(
                meta,
                caller_session_id=str(parent_sid or ""),
                root_session_id=root_sid,
            )
            if not child_id:
                continue
            parent_from_meta = (
                meta.get("parentSessionId")
                or meta.get("parentSessionID")
                or meta.get("parent_session_id")
                or parent_sid
            )
            if (
                isinstance(parent_from_meta, str)
                and parent_from_meta
                and parent_sid
                and parent_from_meta != parent_sid
            ):
                # Metadata disagrees with the calling session — skip.
                continue
            if child_id not in child_to_parent:
                child_to_parent[child_id] = (
                    parent_from_meta if isinstance(parent_from_meta, str) else ""
                )

    if not child_to_parent:
        return

    for step in steps:
        if not isinstance(step, dict):
            continue
        sid = step.get("session_id") or ""
        if sid not in child_to_parent:
            continue
        step["is_sub_agent"] = True
        if not step.get("parent_session_id"):
            parent = child_to_parent[sid]
            if parent:
                step["parent_session_id"] = parent


def _fill_missing_last_step_duration(steps: list[dict], raw: dict) -> None:
    """Backfill duration on the final step when its completion timestamp is missing.

    Trajectory recorders sometimes close the session before writing the last
    message's ``time.completed``, leaving the step with ``duration=None`` even
    though it took real wall time. We substitute the trajectory's end timestamp
    (from ``raw.timing.finished_at`` or the latest completion seen across
    sibling steps) as a best-effort finish.
    """
    if not steps:
        return
    last = steps[-1]
    # OpenCode's open step-start without a finish is positive evidence that
    # the response is unfinished. A session/DB write clock is not its end.
    incomplete = raw.get("_opencode_incomplete_indices")
    previous_index = last.get("_opencode_legacy_raw_index", last.get("raw_index"))
    if isinstance(incomplete, list) and previous_index in incomplete:
        return
    if last.get("duration") is not None:
        return
    start_ms = last.get("time_created_ms")
    if not isinstance(start_ms, (int, float)) or start_ms <= 0:
        return

    # Prefer the session's finished_at timestamp (authoritative when present).
    end_ms: float | None = None
    timing = raw.get("timing") if isinstance(raw.get("timing"), dict) else {}
    finished_at = timing.get("finished_at")
    if isinstance(finished_at, str) and finished_at:
        try:
            from datetime import datetime
            dt = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
            end_ms = dt.timestamp() * 1000
        except (ValueError, TypeError):
            end_ms = None

    # Fall back to the latest completion timestamp observed on earlier steps.
    if end_ms is None:
        completed = [s.get("time_completed_ms") for s in steps[:-1]
                     if isinstance(s.get("time_completed_ms"), (int, float))]
        if completed:
            end_ms = max(completed)

    if end_ms is None or end_ms <= start_ms:
        return

    last["duration"] = round((end_ms - start_ms) / 1000.0, 2)
    from .native_evidence import field_evidence

    last.setdefault("field_evidence", {})["duration"] = field_evidence(
        "estimated", basis="session_finish_or_sibling_clock",
        reason="response_completion_not_recorded",
    )
    if not last.get("time_completed_ms"):
        last["time_completed_ms"] = end_ms
