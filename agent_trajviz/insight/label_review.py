"""Immutable human corrections over a pinned, unchanged label baseline.

Labels and reviewer aliases are recorded assertions. Corrections do not modify
source steps, task ownership, usage, or the classifier's original sidecar.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
from typing import TYPE_CHECKING, Any, cast

from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from .._json_contracts import copy_json
from ..errors import TrajVizError
from .native_evidence import is_copied_context, is_deterministic_step
from .review_notes import ReviewNotesError, _digest, _freeze, _plain, _sha, _text, _timestamp, review_snapshot_sha256

if TYPE_CHECKING:
    from ..api import Trajectory

TYPE = "agent-trajviz-label-review"
MAX_BYTES = 1_048_576
MAX_CORRECTIONS = 500
MAX_REVISIONS = 2000
MAX_CORRECTION_REVISIONS = 100
MAX_STEPS = 100_000
MAX_BASELINE_BYTES = 16_777_216
MAX_BASELINE_NODES = 2_000_000
_CODES = frozenset({"invalid_label_review", "invalid_label_baseline", "label_baseline_limit", "label_review_limit",
    "unsupported_label_review", "label_review_source_mismatch", "invalid_label_review_position", "unreviewable_label_row",
    "invalid_label_review_revision", "label_review_revision_conflict", "label_review_import_conflict",
    "label_review_missing_correction", "label_review_already_withdrawn", "invalid_label_review_label",
    "invalid_label_review_json"})

# The shipped v1 taxonomy is fixed here so review operations perform no I/O.
# A conformance test checks it against the packaged taxonomy document.
_V1 = {
    "understand": ("spec_intake", "scope_clarification", "constraint_extraction", "tool_discovery", "delegated_research",
                   "external_research", "file_discovery", "code_reading", "context_synthesis"),
    "plan": ("plan_management", "task_breakdown", "sequencing", "dependency_mapping", "risk_planning"),
    "implement": ("implement_api_schema", "implement_runtime_logic", "implement_tests", "implement_generated_artifacts",
                  "implement_config", "implement_docs", "implement_refactor", "implement_migration"),
    "debug": ("debug_reproduction", "debug_root_cause", "debug_hypothesis_test", "debug_fix_selection"),
    "validate": ("validation_run", "validation_review", "validation_lint", "validation_build", "validation_unit_tests",
                 "validation_integration_tests", "validation_e2e_tests", "validation_regression", "validation_performance"),
    "report": ("progress_update", "final_reporting", "change_summary", "blockers_risks", "next_steps_handoff"),
}
V1_LABEL_PAIRS = frozenset((phase, action) for phase, actions in _V1.items() for action in actions)


class LabelReviewError(TrajVizError, ValueError):
    """Fixed-safe errors without source content, reviewer text or paths."""

    def __init__(self, code: str = "invalid_label_review") -> None:
        self.code = code if code in _CODES else "invalid_label_review"
        super().__init__("Invalid source-bound label review.")


def _check(condition: bool, code: str = "invalid_label_review") -> None:
    if not condition:
        raise LabelReviewError(code)


def _label(value: Any) -> bool:
    return _text(value, 128) and value == value.strip()


def _visible(owner: Mapping[str, Any]) -> bool:
    metadata = owner.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    return not any(item.get(key) is True for item in (owner, metadata) for key in ("hidden", "redacted", "encrypted")) \
        and all(item.get("observability") not in {"hidden", "redacted", "unknown", "unavailable", "encrypted"}
                if isinstance(item.get("observability"), str) else True for item in (owner, metadata))


def _baseline(run: Trajectory, labels: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    _check(isinstance(labels, Mapping) and len(run.steps) <= MAX_STEPS, "invalid_label_baseline")
    try:
        data = copy_json({key: value for key, value in labels.items() if key != "_labeled_path"}, name="label baseline",
                         max_bytes=MAX_BASELINE_BYTES, max_nodes=MAX_BASELINE_NODES, max_depth=24)
        # Reject invalid Unicode before hashing or returning recorded fields.
        encoded = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        source_pin = review_snapshot_sha256(run)
    except (TypeError, ValueError, OverflowError, RecursionError, UnicodeError, ReviewNotesError):
        raise LabelReviewError("label_baseline_limit") from None
    _check(isinstance(data, dict) and isinstance(data.get("steps"), list)
           and len(data["steps"]) <= MAX_STEPS and _label(data.get("taxonomy_version")), "invalid_label_baseline")
    _check(len(encoded) <= MAX_BASELINE_BYTES, "label_baseline_limit")
    source = {"snapshot_sha256": source_pin, "step_count": len(run.steps), "baseline_sha256": _digest(data)}
    indices: dict[int, list[int]] = {}
    for step_position, step in enumerate(run.steps):
        if type(step.get("index")) is int:
            indices.setdefault(step["index"], []).append(step_position)
    rows: list[dict[str, Any]] = []
    for label_index, record in enumerate(data["steps"]):
        _check(isinstance(record, dict), "invalid_label_baseline")
        reasons: list[str] = []
        position: int | None = None
        index = record.get("index")
        if "step_position" in record:
            candidate = record["step_position"]
            if type(candidate) is int and 0 <= candidate < len(run.steps):
                position = candidate
                if "index" in record and (type(index) is not int or index != run.steps[position].get("index")):
                    reasons.append("step_index_conflict")
            else:
                reasons.append("invalid_step_position")
        elif type(index) is int and len(indices.get(index, ())) == 1:
            position = indices[index][0]
        else:
            reasons.append("ambiguous_step_index" if type(index) is int and index in indices else "invalid_step_index")
        if position is not None:
            step = run.steps[position]
            if step.get("role") != "assistant":
                reasons.append("not_assistant_step")
            for key in ("role", "raw_index", "session_id", "message_id", "thread_id", "model_id", "agent"):
                if key in record and record[key] not in (None, "") and record[key] != step.get(key):
                    reasons.append("source_identity_conflict")
            if "raw_index" in record and record["raw_index"] is not None and type(record["raw_index"]) is not int:
                reasons.append("source_identity_conflict")
            parts = step.get("parts")
            if not _visible(step) or isinstance(parts, (list, tuple)) and parts and not any(
                    isinstance(part, Mapping) and _visible(part) for part in parts):
                reasons.append("source_not_visible")
            source_step = dict(step)
            if (is_copied_context(source_step) or is_deterministic_step(source_step) or step.get("is_compaction_checkpoint")
                    or step.get("message_type") == "compaction" or step.get("agent") == "compaction"):
                reasons.append("copied_or_deterministic_step")
        phase, action = record.get("phase"), record.get("action")
        if not _label(phase) or not _label(action):
            reasons.append("invalid_label_pair")
        rows.append({"label_index": label_index, "step_position": position,
                     "index": index if type(index) is int else None,
                     "phase": phase if isinstance(phase, str) else None,
                     "action": action if isinstance(action, str) else None,
                     "label_source": record.get("label_source") if isinstance(record.get("label_source"), str) else None,
                     "editable": not reasons, "reason_codes": list(dict.fromkeys(reasons))})
    counts = Counter(row["step_position"] for row in rows if row["step_position"] is not None)
    for row in rows:
        if counts[row["step_position"]] > 1:
            row["reason_codes"].append("duplicate_label_position")
            row["editable"] = False
    return source, rows, cast("dict[str, Any]", data)


def label_review_baseline(run: Trajectory, labels: Mapping[str, Any]) -> dict[str, Any]:
    """Return owned baseline labels and exact positions eligible for correction.

    The hash includes all JSON declarations except the injected local
    ``_labeled_path``. A recorded ``trajectory_file`` is inert and never opened.
    Ambiguous legacy indices remain uneditable; explicit positions can resolve
    them only when every supplied identity agrees with the canonical row.
    """
    source, rows, _data = _baseline(run, labels)
    return {"source": source, "rows": rows}


def _document(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="label review", max_bytes=MAX_BYTES, max_nodes=50_000, max_depth=12)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise LabelReviewError("label_review_limit") from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "corrections"})
    _check(data["type"] == TYPE and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "unsupported_label_review")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count", "baseline_sha256"})
    _check(_sha(source["snapshot_sha256"]) and _sha(source["baseline_sha256"])
           and type(source["step_count"]) is int and 0 <= source["step_count"] <= MAX_STEPS)
    corrections = data["corrections"]
    _check(isinstance(corrections, list) and len(corrections) <= MAX_CORRECTIONS, "label_review_limit")
    positions: set[int] = set()
    total = 0
    for correction in corrections:
        _check(isinstance(correction, dict) and set(correction) == {"step_position", "revisions"})
        position = correction["step_position"]
        _check(type(position) is int and 0 <= position < source["step_count"] and position not in positions,
               "invalid_label_review_position")
        positions.add(position)
        revisions = correction["revisions"]
        _check(isinstance(revisions, list) and 1 <= len(revisions) <= MAX_CORRECTION_REVISIONS, "label_review_limit")
        total += len(revisions)
        _check(total <= MAX_REVISIONS, "label_review_limit")
        parent = None
        for number, revision in enumerate(revisions, 1):
            common = {"revision", "parent_sha256", "state", "reviewer", "timestamp"}
            _check(isinstance(revision, dict))
            current = revision.get("state") == "current"
            _check(set(revision) == (common | {"phase", "action", "rationale"} if current else common))
            _check(type(revision["revision"]) is int and revision["revision"] == number
                   and revision["parent_sha256"] == parent, "invalid_label_review_revision")
            _check(isinstance(revision["state"], str) and revision["state"] in {"current", "withdrawn"}
                   and (number > 1 or current))
            _check(_text(revision["reviewer"], 128) and revision["reviewer"] == revision["reviewer"].strip()
                   and _timestamp(revision["timestamp"]))
            if current:
                _check(_label(revision["phase"]) and _label(revision["action"]), "invalid_label_review_label")
                _check(_text(revision["rationale"], 4096, multiline=True))
            parent = _digest(revision)
    return cast("dict[str, Any]", data)


@dataclass(frozen=True)
class LabelReview:
    """Owned closed journal; source-aware operations revalidate its pin."""

    document: Mapping[str, Any] = field(repr=False)
    sha256: str = field(init=False)
    _payload: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        data = _document(self.document)
        payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        _check(len(payload) <= MAX_BYTES, "label_review_limit")
        object.__setattr__(self, "document", _freeze(data))
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "sha256", hashlib.sha256(payload).hexdigest())

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON including all retained revision rationales."""
        return cast("dict[str, Any]", _plain(self.document))

    def to_json_bytes(self) -> bytes:
        """Return deterministic UTF-8 bytes for explicit offline export."""
        return self._payload

    def __deepcopy__(self, memo: dict[int, Any]) -> LabelReview:
        return self


def _validate(source: Mapping[str, Any], rows: list[dict[str, Any]], value: LabelReview | Mapping[str, Any]) -> LabelReview:
    review = value if isinstance(value, LabelReview) else LabelReview(value)
    _check(review.document["source"] == source, "label_review_source_mismatch")
    editable = {row["step_position"] for row in rows if row["editable"]}
    pairs = V1_LABEL_PAIRS | {("unknown", "unknown")} | {
        (row["phase"], row["action"]) for row in rows if _label(row["phase"]) and _label(row["action"])}
    pairs -= {("user", "user_prompt")}
    for correction in review.document["corrections"]:
        _check(correction["step_position"] in editable, "unreviewable_label_row")
        for revision in correction["revisions"]:
            if revision["state"] == "current":
                _check((revision["phase"], revision["action"]) in pairs, "invalid_label_review_label")
    return review


def create_label_review(run: Trajectory, labels: Mapping[str, Any]) -> LabelReview:
    """Create an empty immutable journal pinned to source and baseline labels."""
    source, _rows, _data = _baseline(run, labels)
    return LabelReview({"type": TYPE, "schema_version": 1, "source": source, "corrections": []})


def validate_label_review(run: Trajectory, labels: Mapping[str, Any], doc: LabelReview | Mapping[str, Any]) -> LabelReview:
    """Validate every correction against the exact source and editable baseline."""
    source, rows, _data = _baseline(run, labels)
    return _validate(source, rows, doc)


def read_label_review(run: Trajectory, labels: Mapping[str, Any], data: bytes) -> LabelReview:
    """Decode bounded selected JSON bytes and bind them without opening paths."""
    try:
        value = decode_bundle_json(data, max_bytes=MAX_BYTES, max_nodes=50_000, max_depth=12)
    except BundleArchiveError:
        raise LabelReviewError("invalid_label_review_json") from None
    return validate_label_review(run, labels, value)


def revise_label_review(
    run: Trajectory, labels: Mapping[str, Any], doc: LabelReview | Mapping[str, Any], *, step_position: int,
    reviewer: str, timestamp: str, phase: str | None = None, action: str | None = None, rationale: str | None = None,
    withdraw: bool = False, expected_document_sha256: str | None = None,
) -> LabelReview:
    """Append one reviewer revision or a body-free withdrawal, without mutation."""
    source, rows, _data = _baseline(run, labels)
    previous = _validate(source, rows, doc)
    if expected_document_sha256 is not None:
        _check(_sha(expected_document_sha256) and previous.sha256 == expected_document_sha256,
               "label_review_revision_conflict")
    _check(type(step_position) is int and 0 <= step_position < len(run.steps), "invalid_label_review_position")
    _check(type(withdraw) is bool)
    data = previous.to_dict()
    correction = next((row for row in data["corrections"] if row["step_position"] == step_position), None)
    if correction is None:
        _check(not withdraw, "label_review_missing_correction")
        correction = {"step_position": step_position, "revisions": []}
        data["corrections"].append(correction)
    elif withdraw:
        _check(correction["revisions"][-1]["state"] != "withdrawn", "label_review_already_withdrawn")
    revisions = correction["revisions"]
    revision = {"revision": len(revisions) + 1, "parent_sha256": _digest(revisions[-1]) if revisions else None,
                "state": "withdrawn" if withdraw else "current", "reviewer": reviewer, "timestamp": timestamp}
    if withdraw:
        _check(phase is None and action is None and rationale is None)
    else:
        revision.update(phase=phase, action=action, rationale=rationale)
    revisions.append(revision)
    data["corrections"].sort(key=lambda row: row["step_position"])
    return _validate(source, rows, data)


def apply_label_review(run: Trajectory, labels: Mapping[str, Any], doc: LabelReview | Mapping[str, Any]) -> dict[str, Any]:
    """Copy the baseline and change only phase/action for current corrections."""
    source, rows, data = _baseline(run, labels)
    review = _validate(source, rows, doc)
    positions = {row["step_position"]: row["label_index"] for row in rows if row["editable"]}
    for correction in review.document["corrections"]:
        head = correction["revisions"][-1]
        if head["state"] == "current":
            record = data["steps"][positions[correction["step_position"]]]
            record["phase"], record["action"] = head["phase"], head["action"]
    return data


def validate_label_review_import(
    run: Trajectory, labels: Mapping[str, Any], doc: LabelReview | Mapping[str, Any],
    previous: LabelReview | Mapping[str, Any] | None = None,
) -> LabelReview:
    """Accept only an extension that preserves every already-applied revision."""
    source, rows, _data = _baseline(run, labels)
    selected = _validate(source, rows, doc)
    if previous is None:
        return selected
    prior = _validate(source, rows, previous)
    new = {row["step_position"]: row for row in selected.to_dict()["corrections"]}
    for old in prior.to_dict()["corrections"]:
        candidate = new.get(old["step_position"])
        _check(candidate is not None and candidate["revisions"][:len(old["revisions"])] == old["revisions"],
               "label_review_import_conflict")
    return selected


def label_review_schema() -> dict[str, Any]:
    """Return an independent copy of the packaged closed journal schema."""
    resource = files("agent_trajviz").joinpath("schemas", "review", "label_review.schema.json")
    return cast("dict[str, Any]", json.loads(resource.read_text(encoding="utf-8")))
