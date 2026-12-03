"""Evidence coverage for imported telemetry, independent of placeholder values.

The normalized step model uses numeric zero internally. OTel evidence flags
are authoritative: an absent observation must never become a measured zero.
Native formats retain their established analysis behavior.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .native_evidence import STATES, atif_metadata, get_field_evidence, is_copied_context, is_deterministic_step

TOKEN_FIELDS = ("total", "input", "output", "reasoning", "cache_read", "cache_write")
QUALITY_FIELDS = tuple(f"tokens.{key}" for key in TOKEN_FIELDS) + (
    "duration", "text", "tool_inputs", "tool_outputs", "tool_outcomes", "context",
)


def is_otel_step(step: dict) -> bool:
    return isinstance(step.get("_otel"), dict)


def is_atif_step(step: dict) -> bool:
    """Whether the normalized recording retains ATIF document metadata."""
    return isinstance(step.get("_atif"), dict)


def is_evidence_step(step: dict) -> bool:
    return is_otel_step(step) or is_atif_step(step)


def measurement_step(step: dict) -> bool:
    """Eligible model-usage population, excluding declared copied context."""
    if is_otel_step(step):
        return step["_otel"].get("kind") == "model_request"
    if is_atif_step(step):
        return (step.get("role") == "assistant" and not is_deterministic_step(step)
                and atif_metadata(step).get("is_copied_context") is not True)
    return True


def evidence_quality(quality: dict) -> bool:
    return quality.get("source") == "otlp" or quality.get("profile") == "atif"


def usable_count(quality: dict, field: str) -> int:
    entry = quality.get("fields", {}).get(field, {})
    return entry.get("observed", 0) + (entry.get("derived", 0) if quality.get("profile") == "atif" else 0)


def complete_field(quality: dict, field: str) -> bool:
    entry = quality.get("fields", {}).get(field, {})
    return bool(entry.get("total")) and usable_count(quality, field) == entry["total"]


def field_observed(step: dict, field: str) -> bool:
    """Numeric guard: ATIF permits observed/derived; legacy natives are unchanged.

    The original six-state sidecar is retained. A derived value becoming usable
    here does not relabel it as a direct source observation.
    """
    if is_atif_step(step):
        if (field.startswith("tokens.") or field in {"duration", "context"}) and (
            is_deterministic_step(step) or atif_metadata(step).get("is_copied_context") is True
        ):
            return False
        return get_field_evidence(step, field)["status"] in {"observed", "derived"}
    metadata = step.get("_otel")
    return not isinstance(metadata, dict) or metadata.get("fields", {}).get(field) == "observed"


def tool_field_observed(tool: dict, field: str) -> bool:
    native_metadata = tool.get("metadata") or {}
    if field == "tool_outcomes" and native_metadata.get("_outcome_observed") is False:
        return False
    if field == "tool_inputs" and native_metadata.get("_input_observed") is False:
        return False
    if field == "tool_outputs" and native_metadata.get("_output_observed") is False:
        return False
    if isinstance(native_metadata.get("_atif"), dict):
        if native_metadata["_atif"].get("is_copied_context") is True:
            return False
        return get_field_evidence(tool, field, tool=True)["status"] in {"observed", "derived"}
    metadata = native_metadata.get("_otel")
    return not isinstance(metadata, dict) or metadata.get("fields", {}).get(field) == "observed"


def _items(steps: list[dict], field: str) -> list[dict]:
    if field.startswith("tool_"):
        return [
            (tool.get("metadata") or {}).get("_otel", {})
            for step in steps for tool in step.get("tool_calls", [])
        ]
    if field.startswith("tokens.") or field in {"duration", "context"}:
        return [step["_otel"] for step in steps if (step.get("_otel") or {}).get("kind") == "model_request"]
    return [step["_otel"] for step in steps if (step.get("_otel") or {}).get("kind") in {"prompt", "model_request"}]


def _native_items(steps: list[dict], field: str) -> list[dict]:
    if field.startswith("tool_"):
        key = "duration" if field == "tool_duration" else field
        return [get_field_evidence(call, key, tool=True)
                for step in steps if not is_copied_context(step)
                for call in step.get("tool_calls", []) if isinstance(call, dict)]
    if field.startswith("tokens.") or field in {"duration", "context"}:
        # User placeholders are not model requests. Include an unusual row only
        # when its source sidecar actually records usage, occupancy or timing.
        items = []
        for step in steps:
            if is_deterministic_step(step) or atif_metadata(step).get("is_copied_context") is True:
                continue
            entry = get_field_evidence(step, field)
            if step.get("role") == "assistant" or entry["status"] in {"observed", "derived", "estimated", "partial"}:
                items.append(entry)
        return items
    return [get_field_evidence(step, field) for step in steps
            if step.get("role") in {"user", "assistant", "compaction"}]


def _aggregate(items: list[dict]) -> dict:
    states = Counter(item["status"] for item in items)
    if not items:
        status = "unknown"
    elif states["observed"] == len(items):
        status = "observed"
    elif any(states[state] for state in ("observed", "derived", "estimated", "partial")):
        status = "partial"
    elif states["unknown"]:
        status = "unknown"
    else:
        status = "unavailable"
    reasons = Counter(item["reason"] or item["basis"] for item in items if item["status"] != "observed")
    return {"status": status, **{state: states[state] for state in STATES}, "total": len(items),
            "reasons": dict(sorted(reasons.items()))}


def data_quality(steps: list[dict], raw: dict | None = None) -> dict[str, Any]:
    """Describe coverage over captured operations, without claiming capture completeness."""
    metadata = (raw or {}).get("_otel")
    otel = isinstance(metadata, dict) or any(is_otel_step(step) for step in steps)
    if not otel:
        fields = {field: _aggregate(_native_items(steps, field)) for field in (*QUALITY_FIELDS, "tool_duration")}
        result = {"source": "native", "basis": "source_records", "capture_complete": None, "fields": fields}
        if (raw or {}).get("_atif_format") or any(is_atif_step(step) for step in steps):
            result["profile"] = "atif"
        return result
    metadata = metadata if isinstance(metadata, dict) else {}
    fields: dict[str, dict] = {}
    for field in QUALITY_FIELDS:
        items = _items(steps, field)
        states = Counter(item.get("fields", {}).get(field, "unknown") for item in items)
        observed = states["observed"]
        if not items:
            status = "unknown"
        elif observed == len(items):
            status = "observed"
        elif observed or states["partial"]:
            status = "partial"
        elif states["unknown"]:
            status = "unknown"
        else:
            status = "unavailable"
        reasons = Counter(
            str(item.get("reasons", {}).get(field) or "not_recorded")
            for item in items if item.get("fields", {}).get(field) != "observed"
        )
        fields[field] = {
            "status": status, "observed": observed, "partial": states["partial"], "total": len(items),
            "derived": 0, "estimated": 0, "unavailable": states["unavailable"], "unknown": states["unknown"],
            "reasons": dict(sorted(reasons.items())),
        }
    return {
        "source": "otlp", "profile": metadata.get("profile", "claude_code"),
        "profile_version": metadata.get("profile_version", 1),
        "basis": "captured_operations", "capture_complete": None,
        "fields": fields,
        "limitations": list(metadata.get("limitations", [])),
    }


def supports(steps: list[dict], field: str, *, require_complete: bool = True) -> bool:
    """Whether evidence is sufficient for an analysis depending on *field*."""
    if not any(is_otel_step(step) for step in steps):
        if not any(is_atif_step(step) for step in steps):
            return True
        items = _native_items(steps, field)
        usable = sum(item["status"] in {"observed", "derived"} for item in items)
        return bool(items) and usable == len(items) if require_complete else usable > 0
    items = _items(steps, field)
    observed = sum(item.get("fields", {}).get(field) == "observed" for item in items)
    return bool(items) and observed == len(items) if require_complete else observed > 0


def public_token_totals(totals: dict, quality: dict) -> dict:
    if not evidence_quality(quality):
        return totals
    return {
        key: value if usable_count(quality, f"tokens.{key}") else None
        for key, value in totals.items()
    }


def view_availability(view_id: str, quality: dict, steps: list[dict] | None = None) -> dict:
    """Typed view-envelope availability, including dependencies for empty results."""
    dependencies = {
        "context_pressure": ("context",), "context_usage": ("context", "text", "tool_inputs", "tool_outputs"),
        "premature_compactions": ("context",),
        "file_interactions": ("tool_inputs",), "tool_selection": ("tool_inputs",),
        "skill_calls": ("tool_inputs",),
        "edit_thrash": ("tool_inputs",), "repeated_searches": ("tool_inputs",),
        "fruitless_streaks": ("tool_inputs", "tool_outputs", "tool_outcomes"),
        "error_clusters": ("tool_outputs", "tool_outcomes"),
        "failure_patterns": ("tool_outcomes",), "failure_chains": ("tool_outcomes",),
        "plan": ("tool_inputs", "tool_outputs"), "phases": ("tool_inputs",),
        "phase_regressions": ("tool_inputs",), "tool_outcomes": ("tool_outcomes",),
        "token_usage": ("tokens.total",), "agent_tokens": ("tokens.total",),
        "step_durations": ("duration",),
        "bottlenecks": ("duration",),
    }.get(view_id, ())
    if quality["source"] != "otlp":
        if view_id in {"token_usage", "agent_tokens"}:
            dependencies = tuple(f"tokens.{key}" for key in TOKEN_FIELDS)
        elif view_id == "tool_durations":
            dependencies = ("tool_duration",)
        fields = {field: quality["fields"][field] for field in dependencies if field in quality["fields"]}
        if not fields:
            status = "unknown"
        elif all(field["status"] == "observed" for field in fields.values()):
            status = "observed"
        elif any(field["observed"] or field["derived"] or field["estimated"] or field["partial"] for field in fields.values()):
            status = "partial"
        elif any(field["status"] == "unknown" for field in fields.values()):
            status = "unknown"
        else:
            status = "unavailable"
        return {"status": status, "basis": quality["basis"], "fields": fields}
    if view_id in {"token_usage", "agent_tokens"}:
        fields = {f"tokens.{key}": quality["fields"][f"tokens.{key}"] for key in TOKEN_FIELDS}
        complete = all(field["status"] == "observed" for field in fields.values())
        available = any(field["observed"] or field["partial"] for field in fields.values())
        status = "observed" if complete else "partial" if available else "unavailable"
        return {"status": status, "basis": quality["basis"], "fields": fields}
    if view_id == "tool_durations":
        items = [(call.get("metadata") or {}).get("_otel", {})
                 for step in (steps or []) for call in step.get("tool_calls", [])]
        observed = sum(item.get("fields", {}).get("duration") == "observed" for item in items)
        partial = sum(item.get("fields", {}).get("duration") == "partial" for item in items)
        status = ("observed" if items and observed == len(items) else "partial" if observed or partial
                  else "unavailable")
        reasons = Counter(str(item.get("reasons", {}).get("duration") or "not_recorded")
                          for item in items if item.get("fields", {}).get("duration") != "observed")
        return {"status": status, "basis": quality["basis"], "fields": {"tool_duration": {
            "status": status, "observed": observed, "partial": partial, "total": len(items),
            "derived": 0, "estimated": 0, "unavailable": sum(item.get("fields", {}).get("duration") == "unavailable" for item in items),
            "unknown": sum(item.get("fields", {}).get("duration", "unknown") == "unknown" for item in items),
            "reasons": dict(sorted(reasons.items())),
        }}}
    fields = {field: quality["fields"][field] for field in dependencies}
    statuses = {field["status"] for field in fields.values()}
    status = ("unavailable" if statuses & {"unavailable", "unknown"}
              else "partial" if "partial" in statuses else "observed")
    if view_id == "bottlenecks" or (
        status == "partial" and view_id not in {"tool_outcomes", "token_usage", "agent_tokens", "step_durations"}
    ):
        status = "unavailable"
    return {"status": status, "basis": quality["basis"], "fields": fields}
