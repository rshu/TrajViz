"""Explicit, snapshot-pinned monotonic timing captures, without source I/O.

``trajviz_monotonic_v1`` describes recorded offsets in one monotonic origin.
The recording explicitly owns leaf states and blocking joins. Validation checks
that contract; it does not authenticate the producer or infer it from native
metadata, OTLP timestamps, source order, or labels. Attach only an explicitly
selected recording. No recorded action or referenced resource is executed.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Collection, Mapping
from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field, replace
import hashlib
from importlib.resources import files
import json
from types import MappingProxyType
from typing import Any, cast

from .._json_contracts import copy_json
from .native_evidence import field_evidence
from .wait_intervals import (
    MAX_NS, ClockIdentity, EventEdge, EventVertex, IntervalScope, LeafInterval,
    account_intervals, longest_prerequisite_path,
)

PROFILE = "trajviz_monotonic_v1"
CAPTURE_TYPE = "trajviz-monotonic-wait-capture"
MAX_BYTES = 8 * 1024 * 1024
MAX_NODES = 500_000
MAX_DEPTH = 24
MAX_INTERVALS = 10_000
MAX_EVENTS = 20_000
MAX_SEGMENTS = 20_000
MAX_PREREQUISITES = 20_000
MAX_JOINS = 10_000
MAX_TARGETS = 128
MAX_WINDOW = 200
_STATES = {"observed", "derived", "estimated", "partial", "unavailable", "unknown"}


# The pin covers the step count, so only a pin mismatch means other steps. A
# count that disagrees with a matching pin is a flaw in the capture itself.
# Every caller shares these texts, so they give no load-specific advice.
_MESSAGES = {
    "capture_snapshot_mismatch": (
        "The timing capture does not match these trajectory steps; it may belong to another recording, "
        "or the steps may have been edited or read differently by this TrajViz version."
    ),
}


class WaitCaptureError(ValueError):
    """Fixed-message rejection; messages never echo recorded values."""

    def __init__(self, code: str = "invalid_wait_capture"):
        self.code = code
        super().__init__(_MESSAGES.get(code, "Invalid explicit monotonic timing capture."))


def _check(condition: bool, code: str = "invalid_wait_capture") -> None:
    if not condition:
        raise WaitCaptureError(code)


def _id(value: Any) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= 512 and value == value.strip()
            and not any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in value))


def _count(value: Any, maximum: int = MAX_NS) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _sha(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(char in "0123456789abcdef" for char in value)


def _enum(value: Any, choices: set[str]) -> bool:
    return isinstance(value, str) and value in choices


def _object(value: Any, keys: set[str]) -> dict[str, Any]:
    _check(isinstance(value, dict) and set(value) == keys)
    return cast("dict[str, Any]", value)


def _array(value: Any, maximum: int) -> list[Any]:
    _check(isinstance(value, list) and len(value) <= maximum)
    return cast("list[Any]", value)


def _refs(value: Any, step_count: int) -> tuple[Mapping[str, Any], ...]:
    _check(isinstance(value, list) and 1 <= len(value) <= 4)
    try:
        refs = field_evidence("derived", basis=PROFILE, source_refs=value)["source_refs"]
    except (TypeError, ValueError) as exc:
        raise WaitCaptureError() from exc
    _check(all(type(ref.get("step_position")) is int and 0 <= ref["step_position"] < step_count for ref in refs))
    return tuple(MappingProxyType(ref) for ref in refs)


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _is_copied(refs: Collection[Mapping[str, Any]], positions: frozenset[int]) -> bool:
    return any(ref["step_position"] in positions for ref in refs)


def _unique(rows: list[dict[str, Any]]) -> None:
    _check(all(_id(row.get("id")) for row in rows))
    _check(len({row["id"] for row in rows}) == len(rows), "conflicting_capture_identity")


def _union(intervals: list[tuple[int, int]]) -> int:
    total = 0
    end = -1
    for lo, hi in sorted(intervals):
        total += max(0, hi - max(lo, end))
        end = max(end, hi)
    return total


def _overlap_index(windows: list[tuple[int, int]]) -> tuple[list[int], list[int]]:
    positive = [(lo, hi) for lo, hi in windows if lo < hi]
    return sorted(lo for lo, _ in positive), sorted(hi for _, hi in positive)


def _overlap_count(window: tuple[int, int], index: tuple[list[int], list[int]]) -> int:
    lo, hi = window
    return bisect_left(index[0], hi) - bisect_right(index[1], lo) if lo < hi else 0


def _join_edge_id(identity: str, label: str, target: str) -> str:
    return "join:" + hashlib.sha256((identity + "\0" + label + "\0" + target).encode()).hexdigest()


def _scoped_edge_id(array: str, identity: Any) -> str:
    # IDs are unique only within their own array, so a segment and a
    # prerequisite may share one. Name each edge inside its array.
    _check(_id(identity))
    return array + ":" + hashlib.sha256(identity.encode()).hexdigest()


def _wait_totals(joins: list[dict[str, Any]], *, complete: bool) -> dict[str, Any]:
    eligible = [row for row in joins if row["blocking_continuation"] and not row["copied"]]
    known = [row for row in eligible if row["exclusive_blocked_ns"] is not None]
    is_complete = complete and len(known) == len(eligible)
    has_known = bool(known) or is_complete
    subtotal = sum(row["exclusive_blocked_ns"] for row in known) if has_known else None
    union = _union([(row["wait_start_ns"], row["resume_ns"]) for row in known]) if has_known else None
    return {"status": "complete" if is_complete else "partial" if has_known else "unavailable",
            "additive_scope": "cumulative_per_owner_waits", "cumulative_ns": subtotal if is_complete else None,
            "known_cumulative_ns": subtotal, "union_ns": union if is_complete else None, "known_union_ns": union,
            "waits_total": len(eligible), "known_waits": len(known), "unknown_waits": len(eligible) - len(known),
            "reason_codes": sorted({reason for row in eligible for reason in row["blocking_reason_codes"]}
                                   | ({"scope_population_incomplete"} if not complete else set()))}


@dataclass(frozen=True)
class WaitCapture:
    """Validated immutable capture and arithmetic, pinned to a loaded snapshot.

    Direct construction validates too. Export ``to_dict()`` to retain the
    original recorded document; canonical copied positions come from the
    loaded trajectory and are reapplied on every attachment/replay.
    """

    document: Mapping[str, Any] = field(repr=False)
    expected_snapshot_sha256: str
    step_count: int
    copied_positions: Collection[int] = field(default=(), repr=False)
    sha256: str = field(init=False)
    scope: IntervalScope = field(init=False, repr=False)
    intervals: tuple[LeafInterval, ...] = field(init=False, repr=False)
    events: tuple[EventVertex, ...] = field(init=False, repr=False)
    edges: tuple[EventEdge, ...] = field(init=False, repr=False)
    accounting: Mapping[str, Any] = field(init=False, repr=False)
    path: Mapping[str, Any] = field(init=False, repr=False)
    rows: tuple[Mapping[str, Any], ...] = field(init=False, repr=False)
    joins: tuple[Mapping[str, Any], ...] = field(init=False, repr=False)
    blocked_waits: Mapping[str, Any] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        try:
            _initialize(self)
        except WaitCaptureError:
            raise
        except (TypeError, ValueError, KeyError, OverflowError, RecursionError) as exc:
            raise WaitCaptureError() from exc

    @property
    def capture_id(self) -> str:
        return cast("str", self.document["capture_id"])

    @property
    def profile(self) -> str:
        return PROFILE

    def to_dict(self) -> dict[str, Any]:
        return cast("dict[str, Any]", _plain(self.document))


def _initialize(capture: WaitCapture) -> None:
    _check(_sha(capture.expected_snapshot_sha256), "invalid_snapshot_pin")
    _check(type(capture.step_count) is int and 1 <= capture.step_count <= 1_000_000)
    _check(isinstance(capture.copied_positions, Collection) and len(capture.copied_positions) <= capture.step_count)
    _check(all(type(pos) is int and 0 <= pos < capture.step_count for pos in capture.copied_positions))
    copied_positions = frozenset(capture.copied_positions)
    _check(isinstance(capture.document, Mapping))
    document = copy_json(capture.document, name="timing capture", max_depth=MAX_DEPTH,
                         max_nodes=MAX_NODES, max_bytes=MAX_BYTES)
    # An unpaired UTF-16 surrogate (a JavaScript string cut through an emoji) is
    # not text and cannot be sent as UTF-8. Reject it: replacing it could merge ids.
    try:
        json.dumps(document, ensure_ascii=False).encode("utf-8")
    except UnicodeEncodeError:
        raise WaitCaptureError("invalid_capture_text") from None
    _object(document, {"type", "schema_version", "profile", "capture_id", "source", "clock", "scope",
                       "intervals", "events", "segments", "prerequisites", "joins"})
    _check(document["type"] == CAPTURE_TYPE)
    _check(type(document["schema_version"]) is int and document["schema_version"] == 1
           and document["profile"] == PROFILE, "unsupported_wait_capture_profile")
    _check(_id(document["capture_id"]))
    source = _object(document["source"], {"snapshot_sha256", "step_count", "complete", "omitted_intervals",
                                          "omitted_events", "omitted_dependencies"})
    _check(_sha(source["snapshot_sha256"]))
    _check(source["snapshot_sha256"] == capture.expected_snapshot_sha256, "capture_snapshot_mismatch")
    _check(type(source["step_count"]) is int and source["step_count"] == capture.step_count, "capture_step_count_mismatch")
    _check(type(source["complete"]) is bool)
    _check(all(_count(source[key]) for key in ("omitted_intervals", "omitted_events", "omitted_dependencies")))
    _check(not source["complete"] or not any(source[key] for key in (
        "omitted_intervals", "omitted_events", "omitted_dependencies",
    )), "contradictory_capture_completeness")
    clock_value = _object(document["clock"], {"domain_id", "origin_id", "kind", "unit"})
    _check(clock_value["kind"] == "monotonic" and clock_value["unit"] == "ns")
    _check(_id(clock_value["domain_id"]) and _id(clock_value["origin_id"]))
    clock = ClockIdentity(PROFILE, clock_value["domain_id"], clock_value["origin_id"])
    selected = _object(document["scope"], {"id", "kind", "start_ns", "end_ns", "source_event_id", "sink_event_id", "source_refs"})
    _check(_id(selected["id"]) and _enum(selected["kind"], {"response", "joined_workflow", "tool_operation"}))
    _check(_id(selected["source_event_id"]) and _id(selected["sink_event_id"]))
    selected_refs = _refs(selected["source_refs"], capture.step_count)
    scope = IntervalScope(selected["id"], source["snapshot_sha256"], clock, selected["start_ns"], selected["end_ns"],
                          source["complete"], selected_refs)
    interval_rows = _array(document["intervals"], MAX_INTERVALS)
    event_rows = _array(document["events"], MAX_EVENTS)
    segment_rows = _array(document["segments"], MAX_SEGMENTS)
    dependency_rows = _array(document["prerequisites"], MAX_PREREQUISITES)
    join_rows = _array(document["joins"], MAX_JOINS)
    intervals: dict[str, LeafInterval] = {}
    for row in interval_rows:
        _object(row, {"id", "operation_id", "owner_id", "kind", "start_ns", "end_ns", "evidence", "exclusive",
                      "copied", "envelope", "alias_of", "source_refs"})
        _check(_id(row["operation_id"]) and _id(row["owner_id"])
               and _enum(row["kind"], {"execution", "permission_wait"}) and _enum(row["evidence"], _STATES))
        refs = _refs(row["source_refs"], capture.step_count)
        value = LeafInterval(row["id"], row["operation_id"], row["owner_id"], scope.scope_id, scope.snapshot_id,
            clock, row["start_ns"], row["end_ns"], category=row["kind"], evidence=row["evidence"],
            exclusive=row["exclusive"], copied=row["copied"] or _is_copied(refs, copied_positions),
            envelope=row["envelope"], alias_of=row["alias_of"], source_refs=refs)
        _check(type(row["copied"]) is bool)
        intervals[row["id"]] = value
    _unique(interval_rows)
    events: dict[str, EventVertex] = {}
    copied_events: set[str] = set()
    for row in event_rows:
        _object(row, {"id", "at_ns", "source_refs"})
        refs = _refs(row["source_refs"], capture.step_count)
        vertex = EventVertex(row["id"], row["at_ns"], scope.scope_id, scope.snapshot_id, clock, refs)
        events[row["id"]] = vertex
        if _is_copied(refs, copied_positions):
            copied_events.add(row["id"])
    _unique(event_rows)
    _check(selected["source_event_id"] in events and selected["sink_event_id"] in events, "missing_capture_boundary")
    segments: dict[str, tuple[dict[str, Any], LeafInterval, EventVertex, EventVertex]] = {}
    segmented_roots: set[str] = set()
    for row in segment_rows:
        _object(row, {"id", "interval_id", "from_event_id", "to_event_id", "source_refs"})
        _check(_id(row["interval_id"]) and _id(row["from_event_id"]) and _id(row["to_event_id"]))
        segment_refs = _refs(row["source_refs"], capture.step_count)
        _check(row["interval_id"] in intervals and row["from_event_id"] in events and row["to_event_id"] in events,
               "missing_capture_endpoint")
        interval, left, right = intervals[row["interval_id"]], events[row["from_event_id"]], events[row["to_event_id"]]
        _check(interval.start_ns == left.at_ns and interval.end_ns == right.at_ns, "conflicting_segment_endpoints")
        root = interval.alias_of or interval.interval_id
        _check(root not in segmented_roots, "conflicting_capture_identity")
        segmented_roots.add(root)
        if left.event_id in copied_events or right.event_id in copied_events or _is_copied(segment_refs, copied_positions):
            intervals[interval.interval_id] = replace(interval, copied=True)
        segments[row["id"]] = row, interval, left, right
    _unique(segment_rows)
    for identity, interval in list(intervals.items()):
        if interval.alias_of is not None:
            _check(interval.alias_of in intervals and intervals[interval.alias_of].alias_of is None, "invalid_capture_alias")
            if intervals[interval.alias_of].copied:
                intervals[identity] = replace(interval, copied=True)
    accounting = account_intervals(scope, intervals.values())
    hard = set(accounting["reason_codes"]) - {"scope_population_incomplete", "missing_positioned_intervals"}
    _check(not hard, "conflicting_capture_timing")
    if source["complete"]:
        _check(all((row.alias_of or row.interval_id) in segmented_roots
                   for row in intervals.values() if not row.copied and not row.envelope and row.exclusive),
               "missing_capture_segment")
    edges: list[EventEdge] = []
    for row, _, left, right in segments.values():
        interval = intervals[row["interval_id"]]
        if interval.copied or interval.envelope or not interval.exclusive or left.event_id in copied_events or right.event_id in copied_events:
            continue
        if interval.evidence not in {"observed", "derived"} or left.at_ns is None or right.at_ns is None:
            continue
        edges.append(EventEdge(_scoped_edge_id("segment", row["id"]), left.event_id, right.event_id, interval.category,
                               "exclusive_leaf", interval.operation_id, interval.owner_id,
                               _refs(row["source_refs"], capture.step_count)))
    for row in dependency_rows:
        _object(row, {"id", "from_event_id", "to_event_id", "semantics", "source_refs"})
        _check(_id(row["from_event_id"]) and _id(row["to_event_id"]) and row["semantics"] == "specific")
        _check(row["from_event_id"] in events and row["to_event_id"] in events, "missing_capture_endpoint")
        refs = _refs(row["source_refs"], capture.step_count)
        if row["from_event_id"] not in copied_events and row["to_event_id"] not in copied_events and not _is_copied(refs, copied_positions):
            edges.append(EventEdge(_scoped_edge_id("prerequisite", row["id"]), row["from_event_id"], row["to_event_id"],
                                   "prerequisite", "specific", source_refs=refs))
    _unique(dependency_rows)
    joins: list[dict[str, Any]] = []
    for row in join_rows:
        _object(row, {"id", "owner_id", "request_event_id", "wait_start_event_id", "resume_event_id", "wait_mode",
                      "targets", "satisfied_by", "outcome", "blocking_continuation", "source_refs"})
        _check(_id(row["owner_id"]) and type(row["blocking_continuation"]) is bool)
        _check(_enum(row["wait_mode"], {"all", "any", "specific"})
               and _enum(row["outcome"], {"satisfied", "timed_out", "cancelled", "unknown"}))
        targets, actual = _array(row["targets"], MAX_TARGETS), _array(row["satisfied_by"], MAX_TARGETS)
        _check(bool(targets) and all(_id(value) for value in [*targets, *actual]))
        _check(len(set(targets)) == len(targets) and len(set(actual)) == len(actual))
        if row["wait_mode"] == "specific":
            _check(len(targets) == 1)
        if row["outcome"] == "satisfied":
            _check(set(actual) == set(targets) if row["wait_mode"] in {"all", "specific"}
                   else len(actual) == 1 and actual[0] in targets, "invalid_actual_join")
        else:
            _check(not actual, "invalid_actual_join")
        named = [row[key] for key in ("request_event_id", "wait_start_event_id", "resume_event_id")]
        _check(all(_id(value) and value in events for value in named), "missing_capture_endpoint")
        _check(all(value in events for value in actual), "missing_capture_endpoint")
        request, start, resume = (events[value] for value in named)
        known_times = [event.at_ns for event in (request, start, resume) if event.at_ns is not None]
        _check(known_times == sorted(known_times), "conflicting_join_time")
        for identity in actual:
            target_time = events[identity].at_ns
            _check(target_time is None or resume.at_ns is None or target_time <= resume.at_ns, "conflicting_join_time")
        refs = _refs(row["source_refs"], capture.step_count)
        copied = _is_copied(refs, copied_positions) or bool(set(named + actual) & copied_events)
        joined = {**row, "source_refs": [dict(ref) for ref in refs], "copied": copied,
                  "wait_start_ns": start.at_ns, "resume_ns": resume.at_ns,
                  "observed_window_ns": resume.at_ns - start.at_ns if start.at_ns is not None and resume.at_ns is not None else None,
                  "exclusive_blocked_ns": None, "blocking_status": "unavailable", "blocking_reason_codes": []}
        joins.append(joined)
        if not copied:
            if request.event_id != start.event_id:
                edges.append(EventEdge(_join_edge_id(row["id"], "caller_request", start.event_id), request.event_id, start.event_id,
                                       "prerequisite", "specific", source_refs=refs))
            # The actual continuation requires both the caller's arrival and
            # the observed satisfier(s). This conjunction is distinct from
            # the declared target selection mode of the recorded wait.
            for target in sorted({start.event_id, *actual} - {resume.event_id}):
                edges.append(EventEdge(_join_edge_id(row["id"], "resume", target), target, resume.event_id,
                                       "prerequisite", "all", source_refs=refs))
    _unique(join_rows)
    _check(len({edge.edge_id for edge in edges}) == len(edges), "conflicting_capture_identity")
    owner_states: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    incomplete_owners: set[str] = set()
    for interval in intervals.values():
        if interval.copied or interval.envelope or not interval.exclusive:
            continue
        assert interval.owner_id is not None
        if interval.evidence not in {"observed", "derived"} or interval.start_ns is None or interval.end_ns is None:
            incomplete_owners.add(interval.owner_id)
        else:
            owner_states[interval.owner_id, interval.category].append((interval.start_ns, interval.end_ns))
    blocking_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for joined in joins:
        if joined["copied"] or not joined["blocking_continuation"]:
            continue
        if joined["observed_window_ns"] is None:
            incomplete_owners.add(joined["owner_id"])
        else:
            blocking_windows[joined["owner_id"]].append((joined["wait_start_ns"], joined["resume_ns"]))
    state_index = {key: _overlap_index(windows) for key, windows in owner_states.items()}
    blocking_index = {key: _overlap_index(windows) for key, windows in blocking_windows.items()}
    empty_index: tuple[list[int], list[int]] = [], []
    for joined in joins:
        reasons: set[str] = set()
        if joined["copied"]:
            reasons.add("copied_context_excluded")
        if not source["complete"]:
            reasons.add("scope_population_incomplete")
        if not joined["blocking_continuation"]:
            reasons.add("blocking_continuation_not_recorded")
        if joined["outcome"] == "unknown":
            reasons.add("wait_outcome_unknown")
        if joined["observed_window_ns"] is None:
            reasons.add("missing_wait_window")
        else:
            window = joined["wait_start_ns"], joined["resume_ns"]
            identity = joined["owner_id"]
            if identity in incomplete_owners:
                reasons.add("owner_timing_incomplete")
            if _overlap_count(window, state_index.get((identity, "execution"), empty_index)):
                reasons.add("same_owner_execution_overlaps_wait")
            if _overlap_count(window, state_index.get((identity, "permission_wait"), empty_index)):
                reasons.add("conflicting_owner_blocking_state")
            self_count = int(joined["blocking_continuation"] and not joined["copied"] and window[0] < window[1])
            if _overlap_count(window, blocking_index.get(identity, empty_index)) > self_count:
                reasons.add("conflicting_owner_blocking_state")
        joined["blocking_reason_codes"] = sorted(reasons)
        if not reasons:
            joined["exclusive_blocked_ns"] = joined["observed_window_ns"]
            joined["blocking_status"] = "qualified"
    by_owner: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for joined in joins:
        if joined["blocking_continuation"] and not joined["copied"]:
            by_owner[joined["owner_id"]].append(joined)
    blocked = _wait_totals(joins, complete=source["complete"])
    blocked["owner_rows"] = [{"owner_id": identity, **_wait_totals(by_owner[identity], complete=source["complete"])}
                             for identity in sorted(by_owner)[:MAX_WINDOW]]
    blocked["owners_total"] = len(by_owner)
    blocked["owners_truncated"] = len(by_owner) > MAX_WINDOW
    live_events = tuple(event for identity, event in events.items() if identity not in copied_events)
    _check(all(event.at_ns is None or scope.start_ns <= event.at_ns <= scope.end_ns for event in live_events),
           "conflicting_capture_timing")
    unknown_join_outcome = any(row["outcome"] == "unknown" and not row["copied"] for row in joins)
    path = longest_prerequisite_path(replace(scope, complete=False) if unknown_join_outcome else scope, live_events, edges,
        source_id=selected["source_event_id"], sink_id=selected["sink_event_id"])
    if unknown_join_outcome:
        path["reason_codes"] = sorted(set(path["reason_codes"]) | {"incomplete_join_outcome"})
    output_rows = [{"id": row.interval_id, "operation_id": row.operation_id, "owner_id": row.owner_id,
                    "kind": row.category, "start_ns": row.start_ns, "end_ns": row.end_ns,
                    "duration_ns": row.end_ns - row.start_ns if row.start_ns is not None and row.end_ns is not None else None,
                    "evidence": row.evidence, "exclusive": row.exclusive, "copied": row.copied, "envelope": row.envelope,
                    "alias_of": row.alias_of, "source_refs": [dict(ref) for ref in row.source_refs]}
                   for row in intervals.values()]
    encoded = json.dumps(document, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()
    for name, value in {
        "document": _freeze(document), "copied_positions": copied_positions,
        "sha256": hashlib.sha256(encoded).hexdigest(), "scope": scope,
        "intervals": tuple(intervals.values()), "events": tuple(events.values()), "edges": tuple(edges),
        "accounting": _freeze(accounting), "path": _freeze(path), "rows": _freeze(output_rows),
        "joins": _freeze(joins), "blocked_waits": _freeze(blocked),
    }.items():
        object.__setattr__(capture, name, value)


def decode_wait_capture(value: Mapping[str, Any], *, expected_snapshot_sha256: str, step_count: int,
                        copied_positions: Collection[int] = ()) -> WaitCapture:
    """Validate explicit recorded data, copying it without any source reads."""
    return WaitCapture(value, expected_snapshot_sha256, step_count, copied_positions)


def project_wait_capture(capture: WaitCapture, *, focus_position: int | None = None,
                         offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """Page detail records while preserving the full pinned-scope arithmetic."""
    _check(type(capture) is WaitCapture)
    _check(type(offset) is int and offset >= 0 and type(limit) is int and 1 <= limit <= MAX_WINDOW, "invalid_capture_window")
    _check(focus_position is None or type(focus_position) is int and 0 <= focus_position < capture.step_count,
           "invalid_capture_focus")
    event_map = {event.event_id: event for event in capture.events}
    def touches(row: Mapping[str, Any]) -> bool:
        if focus_position is None or any(ref.get("step_position") == focus_position for ref in row["source_refs"]):
            return True
        if "request_event_id" in row:
            identities = [row[key] for key in ("request_event_id", "wait_start_event_id", "resume_event_id")]
            identities.extend(row["satisfied_by"])
            return any(ref.get("step_position") == focus_position for identity in identities
                       if identity in event_map for ref in event_map[identity].source_refs)
        return False
    rows = [row for row in capture.rows if touches(row)]
    joins = [row for row in capture.joins if touches(row)]
    total = max(len(rows), len(joins))
    start = min(offset, total)
    row_page, join_page = rows[start:start + limit], joins[start:start + limit]
    document = capture.document
    selected, source = document["scope"], document["source"]
    def event_row(identity: str) -> dict[str, Any]:
        event = event_map[identity]
        return {"id": identity, "at_ns": event.at_ns, "source_refs": [dict(ref) for ref in event.source_refs]}
    path = _plain(capture.path)
    clock = capture.scope.clock
    assert clock is not None
    return {"schema_version": 1, "capture": {
        "id": capture.capture_id, "profile": PROFILE, "sha256": capture.sha256,
        "source_snapshot_sha256": source["snapshot_sha256"], "step_count": capture.step_count,
        "complete": source["complete"], "omitted": {"intervals": source["omitted_intervals"],
            "events": source["omitted_events"], "dependencies": source["omitted_dependencies"]},
        "canonical_copied_intervals": sum(row.copied and not original["copied"]
            for row, original in zip(capture.intervals, document["intervals"], strict=True)),
    }, "scope": {"id": capture.scope.scope_id, "kind": selected["kind"], "start_ns": capture.scope.start_ns,
        "end_ns": capture.scope.end_ns, "source_event_id": selected["source_event_id"], "sink_event_id": selected["sink_event_id"],
        "source_refs": [dict(ref) for ref in capture.scope.source_refs],
        "clock": {"profile": clock.profile, "domain_id": clock.domain_id, "origin_id": clock.origin_id}},
        "accounting": _plain(capture.accounting), "blocked_waits": _plain(capture.blocked_waits), "path": path,
        "rows": _plain(tuple(row_page)), "joins": _plain(tuple(join_page)),
        "path_events": [event_row(identity) for identity in path["representative_event_ids"]],
        "critical_events": [event_row(identity) for identity in path["critical_event_ids"]],
        "boundary_events": {"source": event_row(selected["source_event_id"]), "sink": event_row(selected["sink_event_id"])},
        "window": {"focus_position": focus_position, "offset": start, "limit": limit,
            "returned": max(len(row_page), len(join_page)), "total": total, "has_more": start + limit < total,
            "intervals_total": len(rows), "intervals_returned": len(row_page), "joins_total": len(joins), "joins_returned": len(join_page)}}


def wait_capture_schema() -> dict[str, Any]:
    """Read only the installed, inert input schema; never a capture resource."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath("schemas", "timing", "wait_capture.schema.json").read_text(encoding="utf-8")))
