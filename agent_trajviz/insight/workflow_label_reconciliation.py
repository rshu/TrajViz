"""Compare an explicit label sidecar with recorded structure at exact positions."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from os import PathLike
from typing import TYPE_CHECKING, Any

from ..errors import TrajVizError
from .labels import _label_identity_conflict, validate_labeled_json
from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes
from .review_notes import _use_opencode_review_coordinates

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_LABEL_BYTES = 8_388_608
MAX_LABEL_RECORDS = 100_000
_MAX_COORDINATE = 2**53 - 1


class WorkflowLabelsError(TrajVizError, ValueError):
    """The optional sidecar could not be read or safely projected."""


def _display(value: Any, maximum: int = 256) -> str | None:
    if not isinstance(value, str) or not 0 < len(value) <= maximum or not value.strip():
        return None
    if any(ord(ch) < 32 or ord(ch) == 127 or 0xD800 <= ord(ch) <= 0xDFFF for ch in value):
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
        row = {"index": _index(item.get("index")),
               **{name: _display(item.get(name)) if item.get(name) != "unknown" else None
                  for name in ("phase", "action", "label_source")}}
        if "raw_index" in item:
            row["raw_index"] = _index(item["raw_index"])
        for name in ("role", "session_id"):
            if name in item and item[name] is not None and item[name] != "":
                row[name] = _display(item[name], 4096) or False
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
    """Resolve only unique declared indices whose retained identity facts agree."""
    document = prepare_workflow_labels(labels)
    records = document["steps"]
    counts = Counter(row["index"] for row in records if row.get("index") is not None)
    loaded = Counter(index for step in run.steps if (index := _index(step.get("index"))) is not None)
    positions = {index: pos for pos, step in enumerate(run.steps)
                 if (index := _index(step.get("index"))) is not None and loaded[index] == 1}
    outcomes = Counter(aligned=0, ambiguous=0, conflicting=0, unmatched=0, invalid=0)
    by_index = {}
    opencode_coordinates = _use_opencode_review_coordinates(run)
    for record_position, record in enumerate(records):
        index = record.get("index")
        if index is None:
            outcomes["invalid"] += 1
            continue
        position = positions.get(index)
        declared = None
        if counts[index] > 1 or loaded[index] > 1:
            status = "ambiguous"
        elif position is None:
            status = "unmatched"
        elif (any(record.get(key) is False for key in ("role", "session_id"))
              or "raw_index" in record and record["raw_index"] is None
              or _label_identity_conflict(record, run.steps[position], opencode_coordinates=opencode_coordinates)):
            status = "conflicting"
        else:
            status = "aligned"
            declared = {"phase": record["phase"], "action": record["action"], "label_source": record["label_source"],
                        "record_position": record_position, "json_pointer": f"/steps/{record_position}"}
        outcomes[status] += 1
        if position is not None:
            by_index[index] = status, declared
    rows = []
    for position, structural in phases.items():
        index = _index(run.steps[position].get("index"))
        fallback = "ambiguous" if counts[index] and loaded[index] != 1 else "missing"
        status, declared = by_index.get(index, (fallback, None))
        rows.append({"step_position": position, "workflow_index": index if loaded[index] == 1 else None,
                     "alignment": status, "declared": declared, "structural": structural})
    next_offset = offset + len(rows) if offset + len(rows) < total else None
    return {"taxonomy_version": document["taxonomy_version"], "basis": "unique_workflow_index_and_recorded_identity",
            "label_records": len(records), "alignment_counts": dict(outcomes), "rows": rows,
            "window": {"offset": offset, "limit": limit, "returned": len(rows), "total": total,
                       "has_more": next_offset is not None, "next_offset": next_offset}}
