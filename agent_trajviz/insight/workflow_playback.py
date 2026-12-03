"""Owned navigation sequences over recorded rows; never execute recorded work."""
from __future__ import annotations

from bisect import bisect_right
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
import weakref

from ..errors import TrajVizError
from .review_notes import ReviewNotesError, review_snapshot_sha256
from .tasks import build_task_usage_ledger

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_STEPS = 100_000
MAX_WINDOW = 200
_MAX_EPOCH_MS = 253_402_300_799_999
_PROFILE = "opencode_single_member_epoch_ms_v1"


class WorkflowPlaybackError(TrajVizError, ValueError):
    """Fixed-safe selection failures without source text or physical paths."""

    def __init__(self, code: str = "invalid_playback_request") -> None:
        self.code = code
        super().__init__("Invalid recorded Workflow playback request.")


def _check(condition: bool, code: str = "invalid_playback_request") -> None:
    if not condition:
        raise WorkflowPlaybackError(code)


@dataclass(frozen=True)
class _Chapter:
    number: int
    start_position: int
    stop_position: int


@dataclass(frozen=True)
class WorkflowPlaybackIndex:
    """Frozen source coordinates and timing observations, without row bodies."""

    source_snapshot_sha256: str
    step_count: int
    recorded_positions: tuple[int, ...] = field(repr=False)
    timestamps_ms: tuple[int | float | None, ...] = field(repr=False)
    timestamp_states: tuple[str, ...] = field(repr=False)
    clock_declarations: tuple[tuple[str, ...], ...] = field(repr=False)
    copied_positions: frozenset[int] = field(repr=False)
    chapters: tuple[_Chapter, ...] = field(repr=False)
    profile_reason_codes: tuple[str, ...]
    _owner: weakref.ReferenceType[Trajectory] = field(repr=False, compare=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> WorkflowPlaybackIndex:
        return self


@dataclass(frozen=True)
class WorkflowPlaybackSequence:
    """Cache once per filter/order revision; cursor lookups then cost O(1)."""

    positions: tuple[int, ...] = field(repr=False)
    requested_order: str
    applied_order: str
    reason_codes: tuple[str, ...]
    timestamp_order_available: bool
    timestamp_known: int
    timestamp_missing: int
    timestamp_invalid: int
    filter_applied: bool
    chapter_matching_counts: tuple[int, ...] = field(repr=False)
    _ordinals: Mapping[int, int] = field(repr=False, compare=False)
    _index: WorkflowPlaybackIndex = field(repr=False, compare=False)

    def __deepcopy__(self, memo: dict[int, Any]) -> WorkflowPlaybackSequence:
        return self


def _timestamp(value: Any) -> tuple[int | float | None, str]:
    if value is None:
        return None, "missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, "invalid"
    try:
        valid = math.isfinite(value) and 0 < value <= _MAX_EPOCH_MS
    except OverflowError:
        valid = False
    return (value, "known") if valid else (None, "invalid")


def _clock_claims(step: Mapping[str, Any]) -> tuple[str, ...]:
    claims: list[str] = []
    owners = [step, *(value for key in ("metadata", "_otel")
                     if isinstance(value := step.get(key), Mapping))]
    for owner in owners:
        for key in ("clock_domain", "clock_id", "clock_origin"):
            if key in owner:
                value = owner[key]
                claims.append(value if isinstance(value, str) and 0 < len(value) <= 512 else "<invalid>")
    return tuple(sorted(set(claims)))


def _native_profile(run: Trajectory) -> tuple[str, ...]:
    # Format names or native-looking extensions alone are insufficient.
    if run.format != "opencode":
        return ("unsupported_native_clock_profile",)
    try:
        report = run.import_report
        adapter, source = report["adapter"], report["source"]
        if (adapter["id"] != "opencode" or adapter["version"] != "1"
                or adapter["api_version"] != 1 or report["declarations"]["basis"] != "unspecified"
                or source["format"] != "opencode" or source["container"] != "file"
                or not isinstance(source["sha256"], str)):
            return ("native_source_provenance_unavailable",)
        members = [member for member in report["members"]
                   if member["status"] == "included" and member["role"] != "container"]
        if len(members) != 1:
            return ("multiple_or_missing_source_members",)
        if members[0]["sha256"] != source["sha256"]:
            return ("native_source_provenance_unavailable",)
    except (KeyError, TypeError, ValueError, OverflowError, RecursionError):
        return ("native_source_provenance_unavailable",)
    return ()


def build_workflow_playback_index(run: Trajectory) -> WorkflowPlaybackIndex:
    """Snapshot source positions and genuine ledger boundaries, without views."""
    _check(len(run.steps) <= MAX_STEPS, "playback_source_limit")
    try:
        snapshot = review_snapshot_sha256(run)
        ledger = build_task_usage_ledger(run)
    except (ReviewNotesError, TypeError, ValueError, KeyError, OverflowError, RecursionError):
        raise WorkflowPlaybackError("invalid_playback_source") from None
    _check(ledger.get("boundary_basis") == "recorded_user_turn", "unsupported_chapter_basis")
    boundaries: list[int] = []
    for task in ledger["tasks"]:
        ref = task.get("prompt_ref")
        position = ref.get("step_position") if isinstance(ref, Mapping) else None
        _check(type(position) is int and 0 <= position < len(run.steps), "invalid_chapter_boundary")
        assert isinstance(position, int)
        _check(not boundaries or position > boundaries[-1], "invalid_chapter_boundary")
        boundaries.append(position)
    chapters = tuple(_Chapter(number + 1, start, boundaries[number + 1] if number + 1 < len(boundaries)
                              else len(run.steps)) for number, start in enumerate(boundaries))
    values, states, declarations, copied = [], [], [], set()
    for position, step in enumerate(run.steps):
        _check(isinstance(step, Mapping), "invalid_playback_source")
        value, state = _timestamp(step.get("time_created_ms"))
        values.append(value)
        states.append(state)
        declarations.append(_clock_claims(step))
        atif = step.get("_atif")
        if step.get("is_copied_context") is True or step.get("inherited") is True or (
                isinstance(atif, Mapping) and atif.get("is_copied_context") is True):
            copied.add(position)
    return WorkflowPlaybackIndex(snapshot, len(run.steps), tuple(range(len(run.steps))),
        tuple(values), tuple(states), tuple(declarations), frozenset(copied), chapters,
        _native_profile(run), weakref.ref(run))


def _filter_positions(index: WorkflowPlaybackIndex, positions: Sequence[int] | None) -> tuple[int, ...]:
    if positions is None:
        return index.recorded_positions
    _check(isinstance(positions, Sequence) and not isinstance(positions, (str, bytes, bytearray)),
           "invalid_playback_filter")
    _check(len(positions) <= index.step_count, "invalid_playback_filter")
    previous = -1
    copied: list[int] = []
    for position in positions:
        _check(type(position) is int and previous < position < index.step_count, "invalid_playback_filter")
        previous = position
        copied.append(position)
    return tuple(copied)


def build_workflow_playback_sequence(
    index: WorkflowPlaybackIndex, *, order: str = "recorded", filter_positions: Sequence[int] | None = None,
) -> WorkflowPlaybackSequence:
    """Freeze one exact filtered population; timestamp refusal falls back visibly."""
    _check(isinstance(index, WorkflowPlaybackIndex), "invalid_playback_index")
    _check(order in ("recorded", "timestamp"))
    positions = _filter_positions(index, filter_positions)
    known = sum(index.timestamp_states[position] == "known" for position in positions)
    missing = sum(index.timestamp_states[position] == "missing" for position in positions)
    invalid = len(positions) - known - missing
    reasons = list(index.profile_reason_codes)
    if not positions:
        reasons.append("empty_playback_population")
    if missing:
        reasons.append("missing_recorded_timestamps")
    if invalid:
        reasons.append("invalid_recorded_timestamps")
    claims = [index.clock_declarations[position] for position in positions]
    declared = [claim for claim in claims if claim]
    if declared:
        reasons.append("unsupported_clock_declaration")
        if len(declared) != len(claims):
            reasons.append("incomplete_clock_declaration")
        if len({value for claim in declared for value in claim}) > 1:
            reasons.append("conflicting_clock_declarations")
    if index.copied_positions.intersection(positions):
        reasons.append("inherited_timestamp_semantics")
    available = not reasons
    applied = "timestamp" if order == "timestamp" and available else "recorded"
    if applied == "timestamp":
        positions = tuple(sorted(positions, key=lambda position: (index.timestamps_ms[position], position)))
    boundaries = [chapter.start_position for chapter in index.chapters]
    counts = [0] * len(boundaries)
    for position in positions:
        chapter = bisect_right(boundaries, position) - 1
        if chapter >= 0:
            counts[chapter] += 1
    return WorkflowPlaybackSequence(positions, order, applied, tuple(dict.fromkeys(reasons)), available,
        known, missing, invalid, filter_positions is not None, tuple(counts),
        MappingProxyType({position: ordinal for ordinal, position in enumerate(positions)}), index)


def playback_position_at(sequence: WorkflowPlaybackSequence, ordinal: int) -> int | None:
    """Resolve a strict sequence ordinal; empty population has no selection."""
    _check(isinstance(sequence, WorkflowPlaybackSequence), "invalid_playback_sequence")
    _check(type(ordinal) is int and 0 <= ordinal <= MAX_STEPS, "invalid_playback_ordinal")
    if not sequence.positions:
        _check(ordinal == 0, "invalid_playback_ordinal")
        return None
    _check(ordinal < len(sequence.positions), "invalid_playback_ordinal")
    return sequence.positions[ordinal]


def playback_ordinal_for_position(sequence: WorkflowPlaybackSequence, position: int) -> int | None:
    """An excluded exact position returns None, never a neighboring match."""
    _check(isinstance(sequence, WorkflowPlaybackSequence), "invalid_playback_sequence")
    _check(type(position) is int and 0 <= position < sequence._index.step_count, "invalid_playback_position")
    return sequence._ordinals.get(position)


def build_workflow_playback(
    run: Trajectory, *, order: str = "recorded", filter_positions: Sequence[int] | None = None,
    ordinal: int = 0, offset: int = 0, limit: int = 100, index: WorkflowPlaybackIndex | None = None,
    sequence: WorkflowPlaybackSequence | None = None,
) -> dict[str, Any]:
    """Project one cursor and a bounded chapter page; prepared sequences avoid scans."""
    _check(type(offset) is int and 0 <= offset <= MAX_STEPS and type(limit) is int and 1 <= limit <= MAX_WINDOW)
    _check(order in ("recorded", "timestamp"))
    _check(type(ordinal) is int and 0 <= ordinal <= MAX_STEPS, "invalid_playback_ordinal")
    if sequence is not None:
        _check(isinstance(sequence, WorkflowPlaybackSequence), "invalid_playback_sequence")
        _check(filter_positions is None and order == sequence.requested_order, "playback_sequence_mismatch")
        _check(index is None or sequence._index is index, "playback_sequence_mismatch")
        selected_index = sequence._index
    else:
        selected_index = index if index is not None else build_workflow_playback_index(run)
        sequence = build_workflow_playback_sequence(selected_index, order=order, filter_positions=filter_positions)
    _check(selected_index._owner() is run, "playback_index_mismatch")
    position = playback_position_at(sequence, ordinal)
    total = len(sequence.positions)
    previous = ordinal - 1 if position is not None and ordinal else None
    following = ordinal + 1 if position is not None and ordinal + 1 < total else None
    chapters = [{
        "id": f"chapter-{chapter.number}", "number": chapter.number, "start_position": chapter.start_position,
        "stop_position": chapter.stop_position, "prompt_ref": {"step_position": chapter.start_position},
        "start_ordinal": sequence._ordinals.get(chapter.start_position),
        "matching_steps": sequence.chapter_matching_counts[chapter.number - 1],
    } for chapter in selected_index.chapters[offset:offset + limit]]
    applied_timestamp = sequence.applied_order == "timestamp"
    return {
        "schema_version": 1,
        "source": {"snapshot_sha256": selected_index.source_snapshot_sha256, "step_count": selected_index.step_count,
                   "identity_basis": "canonical_snapshot"},
        "scope": {"total_steps": selected_index.step_count, "matching_steps": total,
                  "filter_applied": sequence.filter_applied, "filtered_out": selected_index.step_count - total,
                  "chapter_basis": "recorded_user_turn", "chapter_span_basis": "source_position"},
        "order": {"requested": order, "applied": sequence.applied_order,
                  "status": "fallback" if order != sequence.applied_order else "available",
                  "basis": _PROFILE if applied_timestamp else "recorded_source_position",
                  "clock_comparability": "native_single_source" if applied_timestamp else
                      "unavailable" if order == "timestamp" else "not_applicable",
                  "reason_codes": list(sequence.reason_codes)},
        "cursor": {"ordinal": ordinal if position is not None else None, "step_position": position,
                   "previous_ordinal": previous, "next_ordinal": following,
                   "previous_position": sequence.positions[previous] if previous is not None else None,
                   "next_position": sequence.positions[following] if following is not None else None,
                   "recorded_timestamp_ms": selected_index.timestamps_ms[position] if position is not None else None,
                   "at_start": position is not None and previous is None, "at_end": position is not None and following is None},
        "coverage": {"timestamps": {"known": sequence.timestamp_known, "missing": sequence.timestamp_missing,
                                   "invalid": sequence.timestamp_invalid, "total": total},
                     "timestamp_order_available": sequence.timestamp_order_available},
        "chapters": chapters,
        "window": {"offset": offset, "limit": limit, "total": len(selected_index.chapters), "returned": len(chapters),
                   "has_more": offset + len(chapters) < len(selected_index.chapters)},
    }
