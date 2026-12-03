"""Revision history for reviewed task groups and intent segments."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
from typing import TYPE_CHECKING, Any, Literal, cast

from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from .._json_contracts import copy_json
from ..errors import TrajVizError
from .review_notes import _digest, _freeze, _plain, _sha, _text, _timestamp
from .task_definitions import MAX_STEPS, _document as _definition_document, task_definitions_snapshot_sha256, validate_task_definitions
from .task_intents import (
    TYPE as INTENTS_TYPE,
    TaskIntents,
    _context as _intent_context,
    _document as _intent_document,
    _legacy_intents_binding,
    _validate as _validate_intents,
)
from .tasks import build_task_usage_ledger

if TYPE_CHECKING:
    from ..api import Trajectory

TYPE = "agent-trajviz-task-review-history"
MAX_BYTES = 8 * 1024 * 1024
MAX_REVISIONS = 100
_MAX_NODES = 1_000_000
_MAX_DEPTH = 12
_TYPES = {"definitions": "agent-trajviz-task-definitions", "intents": INTENTS_TYPE}
_FIELDS = {"definitions": "groups", "intents": "segments"}
_CODES = frozenset({
    "invalid_task_review_history", "invalid_task_review_history_json", "task_review_history_limit",
    "task_review_history_snapshot_mismatch", "task_review_history_kind_mismatch",
    "invalid_task_review_history_result", "invalid_task_review_history_revision",
    "invalid_task_review_history_reviewer", "invalid_task_review_history_timestamp",
    "invalid_task_review_history_reason", "task_review_history_revision_conflict",
    "task_review_history_import_conflict",
})

TaskReviewKind = Literal["definitions", "intents"]
_Result = Mapping[str, Any] | TaskIntents
_ResultValidator = Callable[[_Result], dict[str, Any]]


class TaskReviewHistoryError(TrajVizError, ValueError):
    """A safe error containing a fixed message and a machine-readable code."""

    def __init__(self, code: str = "invalid_task_review_history") -> None:
        self.code = code if code in _CODES else "invalid_task_review_history"
        super().__init__("Invalid source-bound task review history.")


def _check(condition: bool, code: str = "invalid_task_review_history") -> None:
    if not condition:
        raise TaskReviewHistoryError(code)


def _metadata(reviewer: Any, timestamp: Any, reason: Any) -> None:
    _check(_text(reviewer, 128) and reviewer.strip() == reviewer, "invalid_task_review_history_reviewer")
    _check(_timestamp(timestamp), "invalid_task_review_history_timestamp")
    _check(_text(reason, 4096, multiline=True), "invalid_task_review_history_reason")


def _snapshot(value: Any, kind: str, source: Mapping[str, Any]) -> None:
    _check(isinstance(value, dict) and set(value) == {"type", "schema_version", "source", _FIELDS[kind]}
           and value["type"] == _TYPES[kind] and type(value["schema_version"]) is int
           and value["schema_version"] == 1 and isinstance(value[_FIELDS[kind]], list),
           "invalid_task_review_history_result")
    pin = value["source"]
    _check(isinstance(pin, dict) and set(pin) == {"snapshot_sha256", "step_count"}
           and type(pin["step_count"]) is int and pin == source, "task_review_history_snapshot_mismatch")
    validator = _definition_document if kind == "definitions" else _intent_document
    try:
        validator(value)
    except (TypeError, ValueError, KeyError):
        raise TaskReviewHistoryError("invalid_task_review_history_result") from None


def _document(value: Any) -> dict[str, Any]:
    try:
        data = copy_json(value, name="task review history", max_bytes=MAX_BYTES, max_nodes=_MAX_NODES,
                         max_depth=_MAX_DEPTH)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise TaskReviewHistoryError("task_review_history_limit") from None
    _check(isinstance(data, dict)
           and set(data) == {"type", "schema_version", "kind", "source", "baseline", "revisions"})
    _check(data["type"] == TYPE and type(data["schema_version"]) is int and data["schema_version"] == 1)
    kind = data["kind"]
    _check(isinstance(kind, str) and kind in _TYPES, "task_review_history_kind_mismatch")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"}
           and _sha(source["snapshot_sha256"]) and type(source["step_count"]) is int
           and 0 <= source["step_count"] <= MAX_STEPS, "task_review_history_snapshot_mismatch")
    previous = data["baseline"]
    _snapshot(previous, kind, source)
    parent = _digest(previous)
    entries = data["revisions"]
    _check(isinstance(entries, list) and len(entries) <= MAX_REVISIONS, "task_review_history_limit")
    for number, entry in enumerate(entries, 1):
        _check(isinstance(entry, dict)
               and set(entry) == {"revision", "parent_sha256", "reviewer", "timestamp", "reason", "result"}
               and type(entry["revision"]) is int and entry["revision"] == number
               and entry["parent_sha256"] == parent, "invalid_task_review_history_revision")
        _metadata(entry["reviewer"], entry["timestamp"], entry["reason"])
        result = entry["result"]
        _snapshot(result, kind, source)
        _check(result != previous, "invalid_task_review_history_revision")
        previous, parent = result, _digest(entry)
    return cast("dict[str, Any]", data)


@dataclass(frozen=True)
class TaskReviewHistory:
    """Immutable revision history that can be validated against a loaded recording."""

    document: Mapping[str, Any] = field(repr=False)
    sha256: str = field(init=False)
    _payload: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        data = _document(self.document)
        payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        object.__setattr__(self, "document", _freeze(data))
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "sha256", hashlib.sha256(payload).hexdigest())

    @property
    def kind(self) -> TaskReviewKind:
        """Return the editor whose v1 documents the history contains."""
        return cast("TaskReviewKind", self.document["kind"])

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON document with all retained revisions."""
        return cast("dict[str, Any]", _plain(self.document))

    def to_json_bytes(self) -> bytes:
        """Return the canonical UTF-8 JSON bytes for explicit export."""
        return self._payload

    def __deepcopy__(self, memo: dict[int, Any]) -> TaskReviewHistory:
        return self


def _context(
    run: Trajectory, kind: TaskReviewKind, *, source_pin: str | None = None,
) -> tuple[dict[str, Any], _ResultValidator]:
    _check(isinstance(kind, str) and kind in _TYPES, "task_review_history_kind_mismatch")
    _check(len(run.steps) <= MAX_STEPS, "task_review_history_limit")
    try:
        if kind == "definitions":
            ledger = build_task_usage_ledger(run)
            positions = {task["prompt_ref"]["step_position"] for task in ledger["tasks"]}
            digest = task_definitions_snapshot_sha256(run, ledger=ledger)

            def validate(value: _Result) -> dict[str, Any]:
                _check(isinstance(value, Mapping), "invalid_task_review_history_result")
                return validate_task_definitions(cast("Mapping[str, Any]", value), snapshot_sha256=digest,
                                                 step_count=len(run.steps), prompt_positions=positions)
        else:
            ledger, units, owners, digest = _intent_context(run)
            if source_pin is not None and source_pin != digest:
                _check(source_pin == _legacy_intents_binding(run, ledger), "task_review_history_snapshot_mismatch")
                digest = source_pin

            def validate(value: _Result) -> dict[str, Any]:
                selected = value if isinstance(value, TaskIntents) else TaskIntents(value)
                _check(selected.document["source"]["snapshot_sha256"] == digest, "task_review_history_snapshot_mismatch")
                return _validate_intents(run, selected, units, owners, digest, ledger).to_dict()
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise TaskReviewHistoryError("task_review_history_snapshot_mismatch") from None
    return {"snapshot_sha256": digest, "step_count": len(run.steps)}, validate


def _checked_result(result: _Result, validate: _ResultValidator) -> dict[str, Any]:
    try:
        return validate(result)
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise TaskReviewHistoryError("invalid_task_review_history_result") from None


def _coerce(doc: TaskReviewHistory | Mapping[str, Any]) -> TaskReviewHistory:
    return doc if isinstance(doc, TaskReviewHistory) else TaskReviewHistory(doc)


def _validate(
    review: TaskReviewHistory, source: Mapping[str, Any], validator: _ResultValidator,
) -> TaskReviewHistory:
    _check(review.document["source"] == source, "task_review_history_snapshot_mismatch")
    _checked_result(review.document["baseline"], validator)
    for entry in review.document["revisions"]:
        _checked_result(entry["result"], validator)
    return review


def _validated(
    run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any],
) -> tuple[TaskReviewHistory, _ResultValidator]:
    review = _coerce(doc)
    source, validator = _context(run, review.kind, source_pin=review.document["source"]["snapshot_sha256"])
    return _validate(review, source, validator), validator


def create_task_review_history(
    run: Trajectory, *, kind: TaskReviewKind, baseline: Mapping[str, Any] | TaskIntents | None = None,
) -> TaskReviewHistory:
    """Start a review from an empty or explicitly provided v1 baseline."""
    document = baseline.document if isinstance(baseline, TaskIntents) else baseline
    declared = document.get("source") if isinstance(document, Mapping) else None
    pin = declared.get("snapshot_sha256") if isinstance(declared, Mapping) else None
    source, validator = _context(run, kind, source_pin=pin if _sha(pin) else None)
    initial = ({"type": _TYPES[kind], "schema_version": 1, "source": source, _FIELDS[kind]: []}
               if baseline is None else _checked_result(baseline, validator))
    return TaskReviewHistory({"type": TYPE, "schema_version": 1, "kind": kind, "source": source,
                              "baseline": initial, "revisions": []})


def validate_task_review_history(run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any]) -> TaskReviewHistory:
    """Verify the source pin and every v1 document against recorded ownership."""
    return _validated(run, doc)[0]


def read_task_review_history(run: Trajectory, data: bytes) -> TaskReviewHistory:
    """Decode bounded JSON bytes and bind the review to the loaded recording."""
    try:
        value = decode_bundle_json(data, max_bytes=MAX_BYTES, max_nodes=_MAX_NODES, max_depth=_MAX_DEPTH)
    except BundleArchiveError:
        raise TaskReviewHistoryError("invalid_task_review_history_json") from None
    return validate_task_review_history(run, value)


def _result(review: TaskReviewHistory, revision: int | None) -> dict[str, Any]:
    entries = review.document["revisions"]
    number = len(entries) if revision is None else revision
    _check(type(number) is int and 0 <= number <= len(entries), "invalid_task_review_history_revision")
    value = review.document["baseline"] if number == 0 else entries[number - 1]["result"]
    return cast("dict[str, Any]", _plain(value))


def replay_task_review_revision(
    run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any], *, revision: int | None = None,
) -> dict[str, Any]:
    """Return a detached v1 snapshot for revision zero, a saved revision, or the current head."""
    return _result(validate_task_review_history(run, doc), revision)


def _append(
    review: TaskReviewHistory, result: dict[str, Any], *, reviewer: str, timestamp: str, reason: str,
    expected_document_sha256: str | None,
) -> TaskReviewHistory:
    if expected_document_sha256 is not None:
        _check(_sha(expected_document_sha256) and expected_document_sha256 == review.sha256,
               "task_review_history_revision_conflict")
    _metadata(reviewer, timestamp, reason)
    if result == _result(review, None):
        return review
    data = review.to_dict()
    entries = data["revisions"]
    _check(len(entries) < MAX_REVISIONS, "task_review_history_limit")
    parent = _digest(entries[-1] if entries else data["baseline"])
    entries.append({"revision": len(entries) + 1, "parent_sha256": parent,
                    "reviewer": reviewer, "timestamp": timestamp, "reason": reason, "result": result})
    return TaskReviewHistory(data)


def append_task_review_revision(
    run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any], *, result: Mapping[str, Any] | TaskIntents, reviewer: str,
    timestamp: str, reason: str, expected_document_sha256: str | None = None,
) -> TaskReviewHistory:
    """Record a changed, valid v1 result with locally declared reviewer provenance."""
    review, validator = _validated(run, doc)
    return _append(review, _checked_result(result, validator), reviewer=reviewer, timestamp=timestamp,
                   reason=reason, expected_document_sha256=expected_document_sha256)


def restore_task_review_revision(
    run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any], *, revision: int, reviewer: str,
    timestamp: str, reason: str, expected_document_sha256: str | None = None,
) -> TaskReviewHistory:
    """Restore an earlier v1 result by recording a new revision of the same history."""
    review = validate_task_review_history(run, doc)
    _check(type(revision) is int, "invalid_task_review_history_revision")
    return _append(review, _result(review, revision), reviewer=reviewer, timestamp=timestamp, reason=reason,
                   expected_document_sha256=expected_document_sha256)


def validate_task_review_history_import(
    run: Trajectory, doc: TaskReviewHistory | Mapping[str, Any],
    previous: TaskReviewHistory | Mapping[str, Any] | None = None, *, expected_kind: TaskReviewKind | None = None,
) -> TaskReviewHistory:
    """Accept same-editor import and require a preserved baseline and revision prefix."""
    selected = _coerce(doc)
    _check(expected_kind is None or expected_kind == selected.kind, "task_review_history_kind_mismatch")
    source, validator = _context(run, selected.kind, source_pin=selected.document["source"]["snapshot_sha256"])
    _validate(selected, source, validator)
    if previous is None:
        return selected
    prior = _coerce(previous)
    _check(prior.kind == selected.kind, "task_review_history_kind_mismatch")
    _validate(prior, source, validator)
    old = prior.document
    new = selected.document
    _check(old["baseline"] == new["baseline"] and new["revisions"][:len(old["revisions"])] == old["revisions"],
           "task_review_history_import_conflict")
    return selected


def task_review_history_schema() -> dict[str, Any]:
    """Return an independent copy of the packaged history schema."""
    resource = files("agent_trajviz").joinpath("schemas", "review", "task_review_history.schema.json")
    return cast("dict[str, Any]", json.loads(resource.read_text(encoding="utf-8")))
