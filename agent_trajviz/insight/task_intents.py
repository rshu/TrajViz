"""Reviewer-defined intent segments within unchanged recorded request units.

Membership selects exact already-owned source positions. Labels are local
reviewer assertions; no source work, outcomes or execution are inferred.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from .._json_contracts import SnapshotDigest, copy_json
from ..errors import TrajVizError
from .native_evidence import get_field_evidence
from .parser import usable_token_count
from .review_notes import _portable_review_snapshot_sha256
from .task_definitions import TaskDefinitionsError, task_definitions_snapshot_sha256
from .tasks import _count_usage, _empty_usage, _usage_breakdown, build_task_usage_ledger

if TYPE_CHECKING:
    from ..api import Trajectory

TYPE = "agent-trajviz-task-intents"
MAX_BYTES = 1_048_576
MAX_SEGMENTS = 500
MAX_TITLE_CHARACTERS = 120
MAX_STEPS = 100_000
MAX_POSITIONS = 100_000
_MAX_NODES = 120_000
_MAX_DEPTH = 8
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_CODES = frozenset({
    "invalid_task_intents", "unsupported_task_intents", "task_intents_limit", "invalid_task_intents_json",
    "invalid_task_intents_source", "task_intents_snapshot_mismatch", "invalid_task_intent_id",
    "duplicate_task_intent_id", "invalid_task_intent_title", "invalid_task_intent_prompt",
    "invalid_task_intent_positions", "overlapping_task_intent_positions", "task_intent_position_not_owned",
    "task_intent_not_found",
})


class TaskIntentsError(TrajVizError, ValueError):
    """Fixed-safe errors without source text, local titles or paths."""

    def __init__(self, code: str = "invalid_task_intents") -> None:
        self.code = code if code in _CODES else "invalid_task_intents"
        super().__init__("Invalid source-bound task intent segments.")


def _check(condition: bool, code: str = "invalid_task_intents") -> None:
    if not condition:
        raise TaskIntentsError(code)


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _title(value: Any) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= MAX_TITLE_CHARACTERS and bool(value.strip())
            and all(ord(character) >= 32 and ord(character) != 127
                    and not 0xD800 <= ord(character) <= 0xDFFF for character in value))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _positions(value: Any, step_count: int) -> None:
    _check(isinstance(value, list) and 1 <= len(value) <= MAX_POSITIONS, "invalid_task_intent_positions")
    previous = -1
    for position in value:
        _check(type(position) is int and previous < position < step_count, "invalid_task_intent_positions")
        previous = position


def _document(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="task intent segments", max_bytes=MAX_BYTES,
                         max_nodes=_MAX_NODES, max_depth=_MAX_DEPTH)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise TaskIntentsError("invalid_task_intents_json") from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "segments"})
    _check(data["type"] == TYPE and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "unsupported_task_intents")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(isinstance(source["snapshot_sha256"], str) and _SHA.fullmatch(source["snapshot_sha256"]) is not None)
    _check(type(source["step_count"]) is int and 0 <= source["step_count"] <= MAX_STEPS)
    rows = data["segments"]
    _check(isinstance(rows, list))
    _check(len(rows) <= MAX_SEGMENTS, "task_intents_limit")
    ids: set[str] = set()
    used: set[int] = set()
    for row in rows:
        _check(isinstance(row, dict) and set(row) == {"id", "title", "prompt_position", "step_positions"})
        _check(_identifier(row["id"]), "invalid_task_intent_id")
        _check(row["id"] not in ids, "duplicate_task_intent_id")
        _check(_title(row["title"]), "invalid_task_intent_title")
        _check(type(row["prompt_position"]) is int and 0 <= row["prompt_position"] < source["step_count"],
               "invalid_task_intent_prompt")
        _positions(row["step_positions"], source["step_count"])
        _check(len(used) + len(row["step_positions"]) <= MAX_POSITIONS, "task_intents_limit")
        for position in row["step_positions"]:
            _check(position not in used, "overlapping_task_intent_positions")
            used.add(position)
        ids.add(row["id"])
    return cast("dict[str, Any]", data)


@dataclass(frozen=True)
class TaskIntents:
    """Owned closed sidecar with no automatic prompt text or source labels."""

    document: Mapping[str, Any] = field(repr=False)
    sha256: str = field(init=False)
    _payload: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        data = _document(self.document)
        payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        _check(len(payload) <= MAX_BYTES, "task_intents_limit")
        object.__setattr__(self, "document", _freeze(data))
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "sha256", hashlib.sha256(payload).hexdigest())

    def to_dict(self) -> dict[str, Any]:
        """Return an independent copy of the snapshot-bound review document."""
        return cast("dict[str, Any]", _plain(self.document))

    def to_json_bytes(self) -> bytes:
        """Return canonical UTF-8 JSON bytes for restoring the review."""
        return self._payload

    def __deepcopy__(self, memo: dict[int, Any]) -> TaskIntents:
        return self


def _legacy_intents_binding(run: Trajectory, ledger: Mapping[str, Any]) -> str:
    try:
        digest = task_definitions_snapshot_sha256(run, ledger=ledger)
    except (TaskDefinitionsError, TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise TaskIntentsError("invalid_task_intents_source") from None
    return hashlib.sha256(b"trajviz_task_intents_snapshot_v1\0" + digest.encode("ascii")).hexdigest()


def task_intents_snapshot_sha256(run: Trajectory, *, ledger: Mapping[str, Any] | None = None) -> str:
    """Pin portable recording rows and the exact recorded task partition."""
    try:
        if ledger is None:
            ledger = build_task_usage_ledger(run)
        source = _portable_review_snapshot_sha256(run)
        digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=TaskIntentsError)
        digest.add(["trajviz_task_intents_portable_v1", source, run.tokens_estimated])
        for task in ledger["tasks"]:
            digest.add([task["prompt_ref"]["step_position"], task["step_positions"]])
        digest.add(ledger["unassigned_step_positions"])
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise TaskIntentsError("invalid_task_intents_source") from None
    return digest.hash.hexdigest()


def _context(run: Trajectory) -> tuple[dict[str, Any], dict[int, dict[str, Any]], dict[int, int], str]:
    _check(len(run.steps) <= MAX_STEPS, "task_intents_limit")
    try:
        ledger = build_task_usage_ledger(run)
        units = {task["prompt_ref"]["step_position"]: task for task in ledger["tasks"]}
        owners = {position: prompt for prompt, task in units.items() for position in task["step_positions"]}
        digest = task_intents_snapshot_sha256(run, ledger=ledger)
    except TaskIntentsError:
        raise
    except (TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise TaskIntentsError("invalid_task_intents_source") from None
    return ledger, units, owners, digest


def _coerce(value: TaskIntents | Mapping[str, Any]) -> TaskIntents:
    return value if isinstance(value, TaskIntents) else TaskIntents(value)


def _validate(
    run: Trajectory, selected: TaskIntents, units: dict[int, dict[str, Any]], owners: dict[int, int],
    digest: str, ledger: Mapping[str, Any],
) -> TaskIntents:
    source = selected.document["source"]
    _check(source["step_count"] == len(run.steps), "task_intents_snapshot_mismatch")
    pin = source["snapshot_sha256"]
    if pin != digest:
        _check(pin == _legacy_intents_binding(run, ledger), "task_intents_snapshot_mismatch")
    for segment in selected.document["segments"]:
        prompt = segment["prompt_position"]
        _check(prompt in units, "invalid_task_intent_prompt")
        _check(all(owners.get(position) == prompt for position in segment["step_positions"]),
               "task_intent_position_not_owned")
    return selected


def create_task_intents(run: Trajectory) -> TaskIntents:
    """Start an empty explicitly reviewed overlay for the current ownership pin."""
    _, _, _, digest = _context(run)
    return TaskIntents({"type": TYPE, "schema_version": 1,
                       "source": {"snapshot_sha256": digest, "step_count": len(run.steps)}, "segments": []})


def validate_task_intents(run: Trajectory, doc: TaskIntents | Mapping[str, Any]) -> TaskIntents:
    """Check the snapshot pin and verify ownership of every selected position."""
    selected = _coerce(doc)
    ledger, units, owners, digest = _context(run)
    return _validate(run, selected, units, owners, digest, ledger)


def read_task_intents(run: Trajectory, data: bytes) -> TaskIntents:
    """Read only supplied strict JSON bytes; never open a named path."""
    _check(type(data) is bytes, "invalid_task_intents_json")
    _check(len(data) <= MAX_BYTES, "task_intents_limit")
    try:
        decoded = decode_bundle_json(data, max_bytes=MAX_BYTES, max_nodes=_MAX_NODES, max_depth=_MAX_DEPTH)
    except BundleArchiveError:
        raise TaskIntentsError("invalid_task_intents_json") from None
    _check(isinstance(decoded, Mapping), "invalid_task_intents_json")
    return validate_task_intents(run, decoded)


def save_task_intent_segment(
    run: Trajectory, doc: TaskIntents | Mapping[str, Any], *, prompt_position: int,
    step_positions: Sequence[int], title: str, segment_id: str | None = None,
) -> TaskIntents:
    """Add/update exact owned positions; input order must already be canonical."""
    _check(type(prompt_position) is int and 0 <= prompt_position < len(run.steps), "invalid_task_intent_prompt")
    _check(_title(title), "invalid_task_intent_title")
    _check(segment_id is None or _identifier(segment_id), "invalid_task_intent_id")
    _check(isinstance(step_positions, Sequence) and not isinstance(step_positions, (str, bytes, bytearray)),
           "invalid_task_intent_positions")
    _check(1 <= len(step_positions) <= MAX_POSITIONS, "invalid_task_intent_positions")
    positions = list(step_positions)
    _positions(positions, len(run.steps))
    selected = _coerce(doc)
    ledger, units, owners, digest = _context(run)
    _validate(run, selected, units, owners, digest, ledger)
    data = selected.to_dict()
    existing = {row["id"]: index for index, row in enumerate(data["segments"])}
    identifier = segment_id
    if identifier is None:
        identifier = next(f"intent-{number}" for number in range(1, MAX_SEGMENTS + 2)
                          if f"intent-{number}" not in existing)
    row = {"id": identifier, "title": title, "prompt_position": prompt_position, "step_positions": positions}
    if identifier in existing:
        data["segments"][existing[identifier]] = row
    else:
        _check(len(data["segments"]) < MAX_SEGMENTS, "task_intents_limit")
        data["segments"].append(row)
    return _validate(run, TaskIntents(data), units, owners, digest, ledger)


def remove_task_intent_segment(
    run: Trajectory, doc: TaskIntents | Mapping[str, Any], *, segment_id: str,
) -> TaskIntents:
    """Remove the given segment from a matching review, returning a new document."""
    _check(_identifier(segment_id), "invalid_task_intent_id")
    selected = validate_task_intents(run, doc)
    data = selected.to_dict()
    _check(any(row["id"] == segment_id for row in data["segments"]), "task_intent_not_found")
    data["segments"] = [row for row in data["segments"] if row["id"] != segment_id]
    return TaskIntents(data)


def _population(run: Trajectory, positions: Sequence[int]) -> dict[str, Any]:
    usage = _empty_usage()
    rows = cast("list[dict[str, Any]]", [run.steps[position] for position in positions])
    estimates: int | None = None
    estimated_rows = missing_estimates = 0
    for step in rows:
        before = usage["observed"] + usage["partial"] + usage["missing"]
        _count_usage(step, usage, estimated=run.tokens_estimated, format_id=run.format)
        counted = usage["observed"] + usage["partial"] + usage["missing"] > before
        if counted and (run.tokens_estimated or get_field_evidence(step, "tokens.total")["status"] == "estimated"):
            estimated_rows += 1
            tokens = step.get("tokens")
            retained_total = (get_field_evidence(step, "tokens.total")["status"] in {"observed", "derived", "estimated"}
                              or step.get("_token_total_observed") is True)
            total = usable_token_count(tokens.get("total")) if retained_total and isinstance(tokens, Mapping) else None
            if total is None:
                missing_estimates += 1
            else:
                estimates = (estimates or 0) + total
    return {"step_count": len(positions), "usage": usage,
            "usage_breakdown": _usage_breakdown(rows, estimated=run.tokens_estimated),
            "estimates": {"tokens": estimates, "rows": estimated_rows, "missing_total_rows": missing_estimates,
                          "included_in_usage": False, "basis": "recorded_total_estimates"}}


def _reconcile(session: Mapping[str, int], reviewed: Mapping[str, int],
               unreviewed: Mapping[str, int], unassigned: Mapping[str, int]) -> dict[str, Any]:
    fields = [{"field": field, "session": total, "reviewed": reviewed[field], "unreviewed": unreviewed[field],
               "unassigned": unassigned[field],
               "difference": total - reviewed[field] - unreviewed[field] - unassigned[field]}
              for field, total in session.items()]
    return {"status": "reconciled" if all(row["difference"] == 0 for row in fields) else "mismatch", "fields": fields}


def build_task_intent_review(run: Trajectory, doc: TaskIntents | Mapping[str, Any]) -> dict[str, Any]:
    """Project reviewer labels and a conserved partition, without work judgments."""
    selected = _coerce(doc)
    ledger, units, owners, digest = _context(run)
    _validate(run, selected, units, owners, digest, ledger)
    segments = []
    by_prompt: dict[int, list[str]] = {}
    used: set[int] = set()
    for row in selected.to_dict()["segments"]:
        used.update(row["step_positions"])
        by_prompt.setdefault(row["prompt_position"], []).append(row["id"])
        population = _population(run, row["step_positions"])
        segments.append({**row, "usage": population["usage"], "usage_breakdown": population["usage_breakdown"],
                         "estimates": population["estimates"]})
    unreviewed_positions = sorted(owners.keys() - used)
    reviewed = _population(run, sorted(used))
    unreviewed = _population(run, unreviewed_positions)
    projected_units = []
    for prompt in sorted(by_prompt):
        task = units[prompt]
        residual = [position for position in task["step_positions"] if position not in used]
        projected_units.append({"prompt_position": prompt, "unit_id": task["stable_id"],
            "step_count": len(task["step_positions"]), "usage": dict(task["usage"]),
            "segment_ids": by_prompt[prompt], "unreviewed": {"step_positions": residual, **_population(run, residual)}})
    unassigned = {"step_count": len(ledger["unassigned_step_positions"]), "usage": dict(ledger["unassigned_usage"])}
    return {
        "schema_version": 1, "basis": "reviewed_within_request_intents", "labels_basis": "reviewer_assertion",
        "source": dict(selected.document["source"]), "document_sha256": selected.sha256,
        "usage": dict(ledger["usage"]), "segments": segments, "units": projected_units,
        "reviewed": reviewed, "unreviewed": unreviewed, "unassigned": unassigned,
        "coverage": {"source_steps": len(run.steps), "assigned_steps": len(owners),
                     "unassigned_steps": len(ledger["unassigned_step_positions"]), "reviewed_steps": len(used),
                     "unreviewed_steps": len(unreviewed_positions), "total_units": len(units),
                     "reviewed_units": len(by_prompt), "untouched_units": len(units) - len(by_prompt)},
        "reconciliation": _reconcile(ledger["usage"], reviewed["usage"], unreviewed["usage"], ledger["unassigned_usage"]),
    }


def task_intents_schema() -> dict[str, Any]:
    """Return the packaged JSON Schema for a saved intent review."""
    resource = files("agent_trajviz").joinpath("schemas", "review", "task_intents.schema.json")
    return cast("dict[str, Any]", json.loads(resource.read_text(encoding="utf-8")))
