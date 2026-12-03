"""Compare an explicit label sidecar with recorded structure at exact positions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING, Any

from ..errors import TrajVizError
from .labels import _label_identity_conflict, _label_position, _step_positions, validate_labeled_json
from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes
from .review_notes import _use_opencode_review_coordinates

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_LABEL_BYTES = 8_388_608
MAX_LABEL_RECORDS = 100_000
_MAX_COORDINATE = 2**53 - 1
_IDENTITIES = ("role", "session_id", "message_id", "thread_id", "model_id", "agent", "executor_id", "text_preview")


class WorkflowLabelsError(TrajVizError, ValueError):
    """The optional sidecar could not be read or safely projected."""


def _display(value: Any, maximum: int = 256, *, multiline: bool = False) -> str | None:
    if not isinstance(value, str) or not 0 < len(value) <= maximum or not value.strip():
        return None
    if any((ord(ch) < 32 and not (multiline and ch in "\r\n\t"))
           or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in value):
        return None
    return value


def _index(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= _MAX_COORDINATE else None


def prepare_workflow_labels(labels: Mapping[str, Any]) -> dict[str, Any]:
    """Keep only the declared captions and identity fields needed for comparison."""
    try:
        validate_labeled_json(labels)
        all_records = labels["steps"]
        if len(all_records) > MAX_LABEL_RECORDS:
            raise ValueError("label count exceeds the limit")
        taxonomy = _display(labels["taxonomy_version"], 120)
        if taxonomy is None:
            raise ValueError("invalid taxonomy version")
    except (KeyError, TypeError, ValueError) as error:
        raise WorkflowLabelsError("Invalid workflow labels document.") from error
    steps = []
    for item in all_records:
        if not isinstance(item, Mapping):
            steps.append({})
            continue
        row = {name: _display(item.get(name)) if item.get(name) != "unknown" else None
               for name in ("phase", "action", "label_source")}
        for name in ("index", "step_position", "raw_index"):
            if name in item:
                value = item[name]
                coordinate = _index(value)
                row[name] = False if coordinate is None and value is not None else coordinate
        for name in _IDENTITIES:
            value = item.get(name)
            if value not in (None, ""):
                row[name] = _display(value, 4096, multiline=name == "text_preview") or False
        steps.append(row)
    return {"taxonomy_version": taxonomy, "steps": steps}


def read_workflow_labels_file(path: str | PathLike[str]) -> dict[str, Any]:
    """Read one bounded local sidecar. Any recorded trajectory path stays inert."""
    try:
        decoded = _decode_pricing_json(_load_local_bytes(path, max_bytes=MAX_LABEL_BYTES))
    except PricingTermsError:
        raise WorkflowLabelsError("Invalid workflow labels file.") from None
    return prepare_workflow_labels(decoded)


def build_workflow_label_comparison(
    run: Trajectory, labels: Mapping[str, Any], phases: Mapping[int, dict[str, Any]], *,
    offset: int, limit: int, total: int,
) -> dict[str, Any]:
    """Resolve declared coordinates and distinguish comparisons without comparable source identity."""
    document = prepare_workflow_labels(labels)
    records = document["steps"]
    indices = _step_positions(run.steps)
    resolved = [_label_position(record, run.steps, indices) for record in records]
    counts = Counter(position for position, _ in resolved if position is not None)
    outcomes = Counter(aligned=0, position_only=0, ambiguous=0, conflicting=0, unmatched=0, invalid=0)
    by_position = {}
    ambiguous_indices = set()
    opencode_coordinates = _use_opencode_review_coordinates(run)
    for record_position, (record, (position, error)) in enumerate(zip(records, resolved, strict=True)):
        declared = None
        if error == "ambiguous_step_index":
            ambiguous_indices.add(record["index"])
            status = "ambiguous"
        elif position is None:
            coordinate = "step_position" if "step_position" in record else "index"
            status = "unmatched" if _index(record.get(coordinate)) is not None else "invalid"
        elif counts[position] > 1:
            status = "ambiguous"
        else:
            step = run.steps[position]
            available = {name: step[name] for name in (*_IDENTITIES, "agent_id", "raw_index", "_opencode_legacy_raw_index")
                         if step.get(name) not in (None, "")}
            if (error or any(record.get(key) is False for key in (*_IDENTITIES, "raw_index"))
                    or _label_identity_conflict(record, available, opencode_coordinates=opencode_coordinates,
                                                partial_source=True)):
                status = "conflicting"
            else:
                has_identity = any(isinstance(record.get(key), str) and record[key] == available.get(key)
                                   for key in ("session_id", "message_id"))
                status = "aligned" if has_identity else "position_only"
                declared = {"phase": record["phase"], "action": record["action"], "label_source": record["label_source"],
                            "record_position": record_position, "json_pointer": f"/steps/{record_position}"}
        outcomes[status] += 1
        if position is not None:
            by_position[position] = status, declared
    rows = []
    for position, structural in phases.items():
        index = _index(run.steps[position].get("index"))
        fallback = "ambiguous" if index in ambiguous_indices else "missing"
        status, declared = by_position.get(position, (fallback, None))
        rows.append({"step_position": position, "workflow_index": index if len(indices.get(index, ())) == 1 else None,
                     "alignment": status, "declared": declared, "structural": structural})
    next_offset = offset + len(rows) if offset + len(rows) < total else None
    return {"taxonomy_version": document["taxonomy_version"], "basis": "declared_workflow_coordinate_and_recorded_identity",
            "label_records": len(records), "alignment_counts": dict(outcomes), "rows": rows,
            "window": {"offset": offset, "limit": limit, "returned": len(rows), "total": total,
                       "has_more": next_offset is not None, "next_offset": next_offset}}
