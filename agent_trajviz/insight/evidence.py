"""Read-only, bounded inspection of one loaded step's field provenance."""

from __future__ import annotations

import math

from .telemetry_quality import QUALITY_FIELDS

_TOOL_FIELDS = ("tool_inputs", "tool_outputs", "tool_outcomes", "duration")


def _fields(record: dict, keys, *, tool: bool = False) -> dict:
    from .native_evidence import get_field_evidence

    return {key: get_field_evidence(record, key, tool=tool) for key in keys}


def field_evidence_view(steps: list[dict], *, step_position: int = 0) -> dict:
    """Inspect one position without reading files or treating padded zero as evidence."""
    if isinstance(step_position, bool) or not isinstance(step_position, int):
        raise TypeError("step_position must be an integer")
    if step_position < 0 or steps and step_position >= len(steps) or not steps and step_position != 0:
        raise ValueError("step_position is outside the loaded trajectory")
    result = {"evidence_version": 1, "steps_total": len(steps), "step_position": None,
              "workflow_index": None, "fields": {}, "values": {}, "tool_calls": [],
              "limitations": [
                  "Source presence describes the saved recording, not independently verified runtime behavior.",
                  "Derived and estimated values remain distinct from direct source observations.",
                  "Unknown legacy fields are not promoted from normalized placeholder values.",
                  "Values are normalized display projections; text is a preview, not a complete model request. Source coordinates identify the saved evidence.",
                  "This inspection never reads a referenced path or establishes capture completeness.",
              ]}
    if not steps:
        return result
    step = steps[step_position]
    index = step.get("index")
    unique_index = type(index) is int and sum(other.get("index") == index for other in steps) == 1
    fields = _fields(step, [key for key in QUALITY_FIELDS if not key.startswith("tool_")])
    values = {}
    for key, entry in fields.items():
        value = None
        if entry["status"] in {"observed", "derived", "estimated", "partial"}:
            if key.startswith("tokens."):
                value = (step.get("tokens") or {}).get(key[7:])
            elif key == "duration":
                value = step.get("duration")
            elif key == "context":
                value = (step.get("tokens") or {}).get("context_window")
            elif key == "text":
                value = step.get("text_preview")
        if isinstance(value, float) and not math.isfinite(value):
            value = None
        values[key] = value
    tools = []
    for position, call in enumerate(step.get("tool_calls") or []):
        tools.append({"tool_call_index": position, "call_id": call.get("tool_id") or None,
                      "tool_name": call.get("tool_name") or "?", "fields": _fields(call, _TOOL_FIELDS, tool=True)})
    result.update(step_position=step_position, workflow_index=index if unique_index else None,
                  fields=fields, values=values, tool_calls=tools)
    return result
