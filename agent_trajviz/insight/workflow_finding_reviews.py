"""Local observations review, pinned to one recording and detector result."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib.resources import files
import json
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from ..errors import TrajVizError
from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes
from .review_notes import _sha, _text, _timestamp
from .workflow_diagnostics import _build_workflow_diagnostics_index, _digest

if TYPE_CHECKING:
    from ..api import Trajectory

_KIND = "agent-trajviz-workflow-finding-reviews"
_PREFIX = "workflow-finding:"
MAX_REVIEWS = 200
MAX_BYTES = 1_048_576
_MAX_SAFE_INTEGER = (1 << 53) - 1
DECISIONS = ("confirmed", "dismissed", "needs_context")


class WorkflowFindingReviewsError(TrajVizError, ValueError):
    """A safe review error with a machine-readable code."""

    def __init__(self, code: str = "invalid_reviews") -> None:
        self.code = code
        super().__init__("Invalid source-bound workflow finding reviews.")


def _require(condition: bool, code: str = "invalid_reviews") -> None:
    if not condition:
        raise WorkflowFindingReviewsError(code)


def _finding_id(value: Any) -> bool:
    return isinstance(value, str) and value.startswith(_PREFIX) and _sha(value[len(_PREFIX):])


def _check_document(document: Mapping[str, Any]) -> None:
    _require(isinstance(document, Mapping) and set(document) == {"type", "schema_version", "source", "reviews"})
    _require(document["type"] == _KIND and type(document["schema_version"]) is int and document["schema_version"] == 1)
    source = document["source"]
    _require(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _require(_sha(source["snapshot_sha256"]) and type(source["step_count"]) is int
             and 0 <= source["step_count"] <= _MAX_SAFE_INTEGER)
    items = document["reviews"]
    _require(isinstance(items, list) and len(items) <= MAX_REVIEWS, "review_limit")
    seen: set[str] = set()
    for item in items:
        _require(isinstance(item, dict) and set(item) == {
            "finding_id", "finding_sha256", "detector_version", "decision", "reviewer", "reason", "timestamp",
        })
        _require(_finding_id(item["finding_id"]) and item["finding_id"] not in seen, "invalid_or_duplicate_finding")
        _require(_sha(item["finding_sha256"]) and type(item["detector_version"]) is int
                 and 0 < item["detector_version"] <= _MAX_SAFE_INTEGER)
        _require(isinstance(item["decision"], str) and item["decision"] in DECISIONS
                 and _text(item["reviewer"], 80) and _text(item["reason"], 1000, multiline=True))
        _require(_timestamp(item["timestamp"]) and item["timestamp"].endswith("Z"))
        seen.add(item["finding_id"])


@dataclass(frozen=True, init=False)
class WorkflowFindingReviews:
    """Immutable validated portable document of current local reviewer opinions."""

    _encoded: bytes = field(repr=False)
    _input_sources: tuple[str, ...] = field(repr=False)

    def __init__(self, document: Mapping[str, Any]) -> None:
        _check_document(document)
        encoded = json.dumps(dict(document), sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        _require(len(encoded) <= MAX_BYTES, "review_limit")
        object.__setattr__(self, "_encoded", encoded)
        object.__setattr__(self, "_input_sources", ())

    def to_dict(self) -> dict[str, Any]:
        """Return an independent JSON copy."""
        return cast("dict[str, Any]", json.loads(self._encoded))


def _source(index: Mapping[str, Any]) -> dict[str, Any]:
    scope = index["scope"]
    return {"snapshot_sha256": scope["snapshot_sha256"], "step_count": scope["total_source_steps"]}


def _version(row: Mapping[str, Any]) -> str:
    return _digest({key: value for key, value in row.items() if key not in {"review", "review_status"}})


def _matched_reviews(
    index: Mapping[str, Any], reviews: WorkflowFindingReviews | Mapping[str, Any],
) -> dict[str, dict[str, Any]]:
    document = reviews if isinstance(reviews, WorkflowFindingReviews) else WorkflowFindingReviews(reviews)
    values = document.to_dict()
    _require(values["source"] == _source(index), "snapshot_mismatch")
    findings = {row["id"]: row for row in index["rows"]}
    by_id = {}
    for item in values["reviews"]:
        row = findings.get(item["finding_id"])
        _require(row is not None and row["detector_version"] == item["detector_version"]
                 and _version(row) == item["finding_sha256"], "finding_version_mismatch")
        by_id[item["finding_id"]] = item
    return by_id


def validate_workflow_finding_reviews(
    run: Trajectory, reviews: WorkflowFindingReviews | Mapping[str, Any],
) -> WorkflowFindingReviews:
    """Check every opinion against the exact loaded recording and detector output."""
    document = reviews if isinstance(reviews, WorkflowFindingReviews) else WorkflowFindingReviews(reviews)
    _matched_reviews(_build_workflow_diagnostics_index(run), document)
    return document


def record_workflow_finding_review(
    run: Trajectory, finding_id: str, *, decision: str, reviewer: str, reason: str,
    reviews: WorkflowFindingReviews | Mapping[str, Any] | None = None, timestamp: str | None = None,
) -> WorkflowFindingReviews:
    """Set one current opinion for a supported finding, preserving other opinions."""
    index = _build_workflow_diagnostics_index(run)
    items = _matched_reviews(index, reviews) if reviews is not None else {}
    row = next((finding for finding in index["rows"] if finding["id"] == finding_id), None)
    if row is None:
        raise WorkflowFindingReviewsError("unknown_finding")
    items[finding_id] = {
        "finding_id": finding_id, "finding_sha256": _version(row), "detector_version": row["detector_version"],
        "decision": decision, "reviewer": reviewer, "reason": reason,
        "timestamp": timestamp if timestamp is not None else datetime.now(UTC).isoformat().replace("+00:00", "Z"),
    }
    document = WorkflowFindingReviews({
        "type": _KIND, "schema_version": 1, "source": _source(index),
        "reviews": list(items.values()),
    })
    if isinstance(reviews, WorkflowFindingReviews):
        object.__setattr__(document, "_input_sources", reviews._input_sources)
    return document


def read_workflow_finding_reviews_file(path: str | PathLike[str]) -> WorkflowFindingReviews:
    """Read an explicitly selected bounded regular JSON file without following references."""
    try:
        value = _decode_pricing_json(_load_local_bytes(path, max_bytes=MAX_BYTES))
    except PricingTermsError:
        raise WorkflowFindingReviewsError("review_file_unavailable") from None
    document = WorkflowFindingReviews(value)
    local = Path(path)
    object.__setattr__(document, "_input_sources", (str(local.absolute()), str(local.resolve())))
    return document


def workflow_finding_reviews_schema() -> dict[str, Any]:
    """Return a copy of the installed closed review document schema."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath(
        "schemas", "review", "workflow_finding_reviews.schema.json",
    ).read_text(encoding="utf-8")))
