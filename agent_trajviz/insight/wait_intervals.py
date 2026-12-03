"""Exact interval arithmetic for caller-qualified captured timing facts.

This module cannot establish a producer's clock or capture completeness. The
caller must validate those prerequisites before constructing these inputs.
Names and references are inert data; no source or external resource is read.
Stock execution-v1 profiles deliberately cannot supply a qualified clock here.
"""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import heapq
import json
from itertools import chain
from types import MappingProxyType
from typing import Any, Literal, TypedDict

from .native_evidence import field_evidence

MAX_INTERVALS = 100_000
MAX_LANES = 200
MAX_REFS = 32
MAX_NS = 2**64 - 1
MAX_EDGES = 200_000
MAX_PATH_ITEMS = 200
_STATES = {"observed", "derived", "estimated", "partial", "unavailable", "unknown"}
_UNQUALIFIED_PROFILES = {"codex_native_v1", "claude_code_otlp_v1"}


class IntervalAccountingError(ValueError):
    """A bounded input failed validation; messages never include source text."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid qualified interval accounting input.")


def _require(condition: bool, code: str = "invalid_input") -> None:
    if not condition:
        raise IntervalAccountingError(code)


def _identity(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip()) and len(value) <= 512


def _ns(value: Any, *, optional: bool = False) -> bool:
    return optional and value is None or type(value) is int and 0 <= value <= MAX_NS


def _refs(values: Any) -> tuple[Mapping[str, Any], ...]:
    try:
        _require(isinstance(values, (tuple, list)) and len(values) <= 4, "invalid_source_refs")
        copied = field_evidence("derived", basis="qualified_interval_input", source_refs=values)["source_refs"]
    except (TypeError, ValueError) as exc:
        raise IntervalAccountingError("invalid_source_refs") from exc
    return tuple(MappingProxyType(ref) for ref in copied)


@dataclass(frozen=True)
class ClockIdentity:
    """Identity of a common monotonic clock already qualified by the caller.

    Constructing this object or naming a profile does not verify a runtime.
    The source-profile auditor owns that decision; arbitrary native metadata
    must never be forwarded as qualified clock input.
    """

    profile: str
    domain_id: str
    origin_id: str

    def __post_init__(self) -> None:
        _require(all(_identity(value) for value in (self.profile, self.domain_id, self.origin_id)), "invalid_clock")
        _require(self.profile not in _UNQUALIFIED_PROFILES, "unsupported_clock_profile")


@dataclass(frozen=True)
class IntervalScope:
    scope_id: str
    snapshot_id: str
    clock: ClockIdentity | None
    start_ns: int
    end_ns: int
    complete: bool = False
    source_refs: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _require(_identity(self.scope_id) and _identity(self.snapshot_id), "invalid_scope")
        _require(self.clock is None or type(self.clock) is ClockIdentity, "invalid_clock")
        _require(_ns(self.start_ns) and _ns(self.end_ns) and self.end_ns >= self.start_ns, "invalid_scope_time")
        _require(type(self.complete) is bool, "invalid_scope")
        object.__setattr__(self, "source_refs", _refs(self.source_refs))


@dataclass(frozen=True)
class LeafInterval:
    interval_id: str
    operation_id: str
    owner_id: str | None
    scope_id: str
    snapshot_id: str
    clock: ClockIdentity | None
    start_ns: int | None
    end_ns: int | None
    category: Literal["execution", "permission_wait"] = "execution"
    evidence: str = "observed"
    exclusive: bool = True
    copied: bool = False
    envelope: bool = False
    alias_of: str | None = None
    source_refs: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _require(all(_identity(value) for value in (
            self.interval_id, self.operation_id, self.scope_id, self.snapshot_id,
        )), "invalid_identity")
        _require(self.owner_id is None or _identity(self.owner_id), "invalid_owner")
        _require(self.alias_of is None or _identity(self.alias_of), "invalid_alias")
        _require(self.alias_of != self.interval_id, "invalid_alias")
        _require(self.clock is None or type(self.clock) is ClockIdentity, "invalid_clock")
        _require(_ns(self.start_ns, optional=True) and _ns(self.end_ns, optional=True), "invalid_interval_time")
        _require(self.start_ns is None or self.end_ns is None or self.end_ns >= self.start_ns, "invalid_interval_time")
        _require(isinstance(self.category, str) and self.category in {"execution", "permission_wait"}, "invalid_category")
        _require(isinstance(self.evidence, str) and self.evidence in _STATES, "invalid_evidence")
        _require(all(type(value) is bool for value in (self.exclusive, self.copied, self.envelope)), "invalid_participation")
        object.__setattr__(self, "source_refs", _refs(self.source_refs))


class HistogramBin(TypedDict):
    active_operations: int
    duration_ns: int


class IntervalTotals(TypedDict):
    permission_union_ns: int
    execution_union_ns: int
    permission_only_ns: int
    execution_only_ns: int
    overlap_ns: int
    unclassified_ns: int
    permission_cumulative_ns: int
    execution_cumulative_ns: int
    concurrent_execution_ns: int
    peak_execution_concurrency: int
    execution_histogram: list[HistogramBin]
    average_concurrency_numerator: int
    average_concurrency_denominator: int | None


class LaneAccounting(TypedDict):
    owner_id: str
    status: str
    totals: IntervalTotals | None
    known_totals: IntervalTotals | None
    eligible_intervals: int
    known_intervals: int
    missing_intervals: int
    reason_codes: list[str]
    source_refs: list[dict[str, Any]]


class IntervalAccounting(TypedDict):
    schema_version: int
    basis: str
    status: str
    scope: dict[str, Any]
    coverage: dict[str, int]
    totals: IntervalTotals | None
    known_totals: IntervalTotals | None
    lanes: list[LaneAccounting]
    total_lanes: int
    lanes_truncated: bool
    source_refs: list[dict[str, Any]]
    source_refs_truncated: bool
    reason_codes: list[str]


def _bounded_refs(rows: Iterable[LeafInterval | EventVertex | EventEdge],
                  scope_refs: tuple[Mapping[str, Any], ...] = (),
                  *, limit: int = MAX_REFS) -> tuple[list[dict[str, Any]], bool]:
    kept: dict[str, dict[str, Any]] = {}
    truncated = False
    for refs in chain((scope_refs,), (row.source_refs for row in rows)):
        for ref in refs:
            value = dict(ref)
            key = json.dumps(value, sort_keys=True, ensure_ascii=True)
            if key in kept:
                continue
            if len(kept) < limit:
                kept[key] = value
            else:
                truncated = True
    return [kept[key] for key in sorted(kept)], truncated


def _same_fact(left: LeafInterval, right: LeafInterval) -> bool:
    # Observed/derived aliases with identical coordinates describe one fact.
    left_state = "usable" if left.evidence in {"observed", "derived"} else left.evidence
    right_state = "usable" if right.evidence in {"observed", "derived"} else right.evidence
    return (left.operation_id, left.owner_id, left.scope_id, left.snapshot_id, left.clock,
            left.start_ns, left.end_ns, left.category, left_state) == (
            right.operation_id, right.owner_id, right.scope_id, right.snapshot_id, right.clock,
            right.start_ns, right.end_ns, right.category, right_state)


def _sweep(scope: IntervalScope, rows: list[LeafInterval]) -> IntervalTotals:
    events: dict[int, list[int]] = {scope.start_ns: [0, 0], scope.end_ns: [0, 0]}
    cumulative = [0, 0]
    for row in rows:
        assert row.start_ns is not None and row.end_ns is not None
        column = 0 if row.category == "execution" else 1
        cumulative[column] += row.end_ns - row.start_ns
        events.setdefault(row.start_ns, [0, 0])[column] += 1
        events.setdefault(row.end_ns, [0, 0])[column] -= 1
    execution = permission = 0
    previous = scope.start_ns
    histogram: dict[int, int] = defaultdict(int)
    partition = {"permission_only_ns": 0, "execution_only_ns": 0, "overlap_ns": 0, "unclassified_ns": 0}
    for point in sorted(events):
        duration = point - previous
        if duration:
            histogram[execution] += duration
            key = ("overlap_ns" if permission and execution else "permission_only_ns" if permission
                   else "execution_only_ns" if execution else "unclassified_ns")
            partition[key] += duration
        execution += events[point][0]
        permission += events[point][1]
        previous = point
    busy = partition["execution_only_ns"] + partition["overlap_ns"]
    return {
        "permission_union_ns": partition["permission_only_ns"] + partition["overlap_ns"],
        "execution_union_ns": busy,
        "permission_only_ns": partition["permission_only_ns"],
        "execution_only_ns": partition["execution_only_ns"],
        "overlap_ns": partition["overlap_ns"],
        "unclassified_ns": partition["unclassified_ns"],
        "permission_cumulative_ns": cumulative[1], "execution_cumulative_ns": cumulative[0],
        "concurrent_execution_ns": sum(duration for active, duration in histogram.items() if active >= 2),
        "peak_execution_concurrency": max(histogram, default=0),
        "execution_histogram": [{"active_operations": active, "duration_ns": histogram[active]}
                                for active in sorted(histogram)],
        "average_concurrency_numerator": cumulative[0], "average_concurrency_denominator": busy or None,
    }


def account_intervals(scope: IntervalScope, intervals: Iterable[LeafInterval], *,
                      max_intervals: int = MAX_INTERVALS, max_lanes: int = MAX_LANES) -> IntervalAccounting:
    """Partition already-qualified leaf intervals without inferring missing time.

    ``totals`` describes only a closed valid input population. ``known_totals``
    separately describes its positioned captured subset. Conflicting aliases,
    ownership, clocks or exclusive states suppress both; no unsafe prefix is
    returned. Owner lanes partition the same window independently and must not
    be added together. A complete empty population is an explicit known zero.
    """
    _require(type(scope) is IntervalScope, "invalid_scope")
    _require(isinstance(intervals, Iterable), "invalid_interval")
    _require(type(max_intervals) is int and 0 < max_intervals <= MAX_INTERVALS, "invalid_limit")
    _require(type(max_lanes) is int and 0 < max_lanes <= MAX_LANES, "invalid_limit")
    groups: dict[str, list[LeafInterval]] = defaultdict(list)
    alias_roots: dict[str, str] = {}
    coverage = dict.fromkeys(("input_intervals", "eligible_intervals", "known_intervals", "missing_intervals",
                             "estimated_intervals", "excluded_copied", "excluded_envelopes",
                             "excluded_nonexclusive", "aliases_excluded", "conflicts"), 0)
    reasons: set[str] = set()
    if scope.clock is None:
        reasons.add("clock_not_qualified")
    for count, row in enumerate(intervals):
        _require(count < max_intervals, "interval_limit")
        _require(type(row) is LeafInterval, "invalid_interval")
        coverage["input_intervals"] += 1
        if row.copied:
            coverage["excluded_copied"] += 1
        elif row.envelope:
            coverage["excluded_envelopes"] += 1
        elif not row.exclusive:
            coverage["excluded_nonexclusive"] += 1
        else:
            root = row.alias_of or row.interval_id
            if row.interval_id in alias_roots and alias_roots[row.interval_id] != root:
                reasons.add("conflicting_alias")
                coverage["conflicts"] += 1
            alias_roots[row.interval_id] = root
            groups[root].append(row)
    representatives: list[LeafInterval] = []
    evidence_rows: list[LeafInterval] = []
    for identity in sorted(groups):
        aliases = sorted(groups[identity], key=lambda row: row.interval_id)
        evidence_rows.extend(aliases)
        representative = aliases[0]
        coverage["aliases_excluded"] += len(aliases) - 1
        if not any(row.interval_id == identity and row.alias_of is None for row in aliases):
            reasons.add("missing_alias_target")
            coverage["conflicts"] += 1
        if any(not _same_fact(representative, row) for row in aliases[1:]):
            reasons.add("conflicting_alias")
            coverage["conflicts"] += 1
        representatives.append(representative)
    usable: list[LeafInterval] = []
    owners: dict[str, list[LeafInterval]] = defaultdict(list)
    operation_rows: dict[str, list[LeafInterval]] = defaultdict(list)
    for row in representatives:
        coverage["eligible_intervals"] += 1
        if row.scope_id != scope.scope_id or row.snapshot_id != scope.snapshot_id:
            reasons.add("scope_or_snapshot_mismatch")
        if row.clock != scope.clock or row.clock is None:
            reasons.add("clock_not_qualified")
        if row.owner_id is None:
            reasons.add("ambiguous_owner")
        else:
            owners[row.owner_id].append(row)
        operation_rows[row.operation_id].append(row)
        if any(point is not None and not scope.start_ns <= point <= scope.end_ns
               for point in (row.start_ns, row.end_ns)):
            reasons.add("interval_outside_scope")
        if row.evidence not in {"observed", "derived"} or row.start_ns is None or row.end_ns is None:
            coverage["missing_intervals"] += 1
            coverage["estimated_intervals"] += row.evidence == "estimated"
        else:
            usable.append(row)
            coverage["known_intervals"] += 1
    known_ids = {id(row) for row in usable}
    for rows in operation_rows.values():
        if len({row.owner_id for row in rows}) != 1:
            reasons.add("conflicting_operation_owner")
            coverage["conflicts"] += 1
        positioned = sorted((row for row in rows if id(row) in known_ids),
                            key=lambda row: (row.start_ns or 0, row.end_ns or 0))
        end = -1
        for row in positioned:
            assert row.start_ns is not None and row.end_ns is not None
            if row.start_ns != row.end_ns and row.start_ns < end:
                reasons.add("overlapping_exclusive_operation_states")
                coverage["conflicts"] += 1
            end = max(end, row.end_ns)
    hard_failure = bool(reasons)
    complete = not hard_failure and scope.complete and not coverage["missing_intervals"]
    known = not hard_failure and (bool(usable) or complete)
    totals = _sweep(scope, usable) if known else None
    if not scope.complete:
        reasons.add("scope_population_incomplete")
    if coverage["missing_intervals"]:
        reasons.add("missing_positioned_intervals")
    lanes: list[LaneAccounting] = []
    for owner_id in sorted(owners)[:max_lanes]:
        rows = owners[owner_id]
        selected = [row for row in rows if id(row) in known_ids]
        lane_complete = not hard_failure and scope.complete and len(selected) == len(rows)
        lane_known = not hard_failure and (bool(selected) or lane_complete)
        lane_totals = _sweep(scope, selected) if lane_known else None
        refs, _ = _bounded_refs(rows, limit=4)
        lanes.append({"owner_id": owner_id, "status": "complete" if lane_complete else "partial" if lane_known else "unavailable",
                      "totals": lane_totals if lane_complete else None,
                      "known_totals": _sweep(scope, selected) if lane_known else None,
                      "eligible_intervals": len(rows), "known_intervals": len(selected),
                      "missing_intervals": len(rows) - len(selected),
                      "reason_codes": sorted(reasons) if not lane_complete else [], "source_refs": refs})
    refs, refs_truncated = _bounded_refs(evidence_rows, scope.source_refs)
    return {
        "schema_version": 1, "basis": "caller_qualified_exclusive_leaf_intervals",
        "status": "complete" if complete else "partial" if known else "unavailable",
        "scope": {"scope_id": scope.scope_id, "snapshot_id": scope.snapshot_id,
                  "start_ns": scope.start_ns, "end_ns": scope.end_ns, "complete": scope.complete,
                  "clock": None if scope.clock is None else {
                      "profile": scope.clock.profile, "domain_id": scope.clock.domain_id, "origin_id": scope.clock.origin_id,
                  }},
        "coverage": coverage, "totals": totals if complete else None,
        "known_totals": _sweep(scope, usable) if known else None,
        "lanes": lanes, "total_lanes": len(owners), "lanes_truncated": len(owners) > max_lanes,
        "source_refs": refs, "source_refs_truncated": refs_truncated, "reason_codes": sorted(reasons),
    }


@dataclass(frozen=True)
class EventVertex:
    """An already-bound event boundary in one caller-qualified scope."""

    event_id: str
    at_ns: int | None
    scope_id: str
    snapshot_id: str
    clock: ClockIdentity | None
    source_refs: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _require(all(_identity(value) for value in (self.event_id, self.scope_id, self.snapshot_id)), "invalid_vertex")
        _require(_ns(self.at_ns, optional=True), "invalid_event_time")
        _require(self.clock is None or type(self.clock) is ClockIdentity, "invalid_clock")
        object.__setattr__(self, "source_refs", _refs(self.source_refs))


@dataclass(frozen=True)
class EventEdge:
    """Exclusive measured state or an explicitly supported satisfied barrier.

    ``any_satisfied`` denotes only the actual satisfying event, never all
    requested candidates. The caller binds and validates producer semantics.
    Source-order, parent and mailbox relations are intentionally unsupported.
    """

    edge_id: str
    from_event_id: str
    to_event_id: str
    kind: Literal["execution", "permission_wait", "prerequisite"]
    semantics: Literal["exclusive_leaf", "all", "specific", "any_satisfied"]
    operation_id: str | None = None
    owner_id: str | None = None
    source_refs: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        _require(all(_identity(value) for value in (self.edge_id, self.from_event_id, self.to_event_id)), "invalid_edge")
        _require(isinstance(self.kind, str) and self.kind in {"execution", "permission_wait", "prerequisite"}, "invalid_edge_kind")
        if self.kind == "prerequisite":
            _require(isinstance(self.semantics, str) and self.semantics in {"all", "specific", "any_satisfied"},
                     "unsupported_prerequisite_semantics")
            _require(self.operation_id is None and self.owner_id is None, "invalid_edge_owner")
        else:
            _require(self.semantics == "exclusive_leaf", "unsupported_segment_semantics")
            _require(_identity(self.operation_id) and _identity(self.owner_id), "invalid_edge_owner")
        object.__setattr__(self, "source_refs", _refs(self.source_refs))


class PrerequisitePath(TypedDict):
    schema_version: int
    basis: str
    status: str
    longest_chain_ns: int | None
    complete_elapsed_ns: int | None
    source_to_sink_ns: int | None
    unclassified_gap_ns: int | None
    representative_event_ids: list[str]
    path_events_total: int
    path_truncated: bool
    critical_event_ids: list[str]
    critical_events_total: int
    critical_events_truncated: bool
    unique_path: bool | None
    permission_on_representative_chain_ns: int | None
    coverage: dict[str, int]
    source_refs: list[dict[str, Any]]
    source_refs_truncated: bool
    reason_codes: list[str]


def longest_prerequisite_path(
    scope: IntervalScope, vertices: Iterable[EventVertex], edges: Iterable[EventEdge], *,
    source_id: str, sink_id: str, max_vertices: int = MAX_INTERVALS, max_edges: int = MAX_EDGES,
) -> PrerequisitePath:
    """Find an exact longest measured chain over already-bound event facts.

    Positive state weights equal their recorded boundary difference;
    prerequisites carry zero weight. A complete elapsed result additionally
    requires closed scope and a chain covering its entire source/sink span.
    This condition does not prove source completeness: the caller's supported
    recording contract must establish that first. No path implies task success
    or the counterfactual time saved by removing one of its states.
    """
    _require(type(scope) is IntervalScope, "invalid_scope")
    _require(_identity(source_id) and _identity(sink_id), "invalid_boundary")
    _require(isinstance(vertices, Iterable) and isinstance(edges, Iterable), "invalid_graph")
    _require(type(max_vertices) is int and 0 < max_vertices <= MAX_INTERVALS, "invalid_limit")
    _require(type(max_edges) is int and 0 < max_edges <= MAX_EDGES, "invalid_limit")
    nodes: dict[str, EventVertex] = {}
    edge_map: dict[str, EventEdge] = {}
    reasons: set[str] = set()
    coverage = dict.fromkeys(("input_vertices", "input_edges", "vertices", "edges", "vertex_aliases_excluded",
                             "edge_aliases_excluded", "semantic_aliases_excluded", "relevant_vertices"), 0)
    if scope.clock is None:
        reasons.add("clock_not_qualified")
    for count, vertex in enumerate(vertices):
        _require(count < max_vertices, "vertex_limit")
        _require(type(vertex) is EventVertex, "invalid_vertex")
        coverage["input_vertices"] += 1
        previous = nodes.get(vertex.event_id)
        if previous is not None:
            coverage["vertex_aliases_excluded"] += 1
            if (previous.at_ns, previous.scope_id, previous.snapshot_id, previous.clock) != (
                vertex.at_ns, vertex.scope_id, vertex.snapshot_id, vertex.clock,
            ):
                reasons.add("conflicting_event_identity")
        else:
            nodes[vertex.event_id] = vertex
        if vertex.scope_id != scope.scope_id or vertex.snapshot_id != scope.snapshot_id:
            reasons.add("scope_or_snapshot_mismatch")
        if vertex.clock != scope.clock or vertex.clock is None:
            reasons.add("clock_not_qualified")
        if vertex.at_ns is None:
            reasons.add("missing_event_time")
        elif not scope.start_ns <= vertex.at_ns <= scope.end_ns:
            reasons.add("event_outside_scope")
    for count, edge in enumerate(edges):
        _require(count < max_edges, "edge_limit")
        _require(type(edge) is EventEdge, "invalid_edge")
        coverage["input_edges"] += 1
        previous_edge = edge_map.get(edge.edge_id)
        if previous_edge is not None:
            coverage["edge_aliases_excluded"] += 1
            if (previous_edge.from_event_id, previous_edge.to_event_id, previous_edge.kind,
                previous_edge.semantics, previous_edge.operation_id, previous_edge.owner_id) != (
                    edge.from_event_id, edge.to_event_id, edge.kind, edge.semantics, edge.operation_id, edge.owner_id,
            ):
                reasons.add("conflicting_edge_identity")
        else:
            edge_map[edge.edge_id] = edge
    coverage["vertices"], coverage["edges"] = len(nodes), len(edge_map)
    if source_id not in nodes or sink_id not in nodes:
        reasons.add("missing_source_or_sink")
    elif nodes[source_id].at_ns != scope.start_ns or nodes[sink_id].at_ns != scope.end_ns:
        reasons.add("scope_boundary_mismatch")
    adjacency: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    incoming: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    indegree = dict.fromkeys(nodes, 0)
    seen_arcs: set[tuple[str, str, str, str, str | None, str | None]] = set()
    barrier_modes: dict[str, set[str]] = defaultdict(set)
    barrier_sources: dict[str, set[str]] = defaultdict(set)
    measured: list[LeafInterval] = []
    for edge_id in sorted(edge_map):
        edge = edge_map[edge_id]
        left, right = nodes.get(edge.from_event_id), nodes.get(edge.to_event_id)
        if left is None or right is None:
            reasons.add("missing_dependency_endpoint")
            continue
        if left.at_ns is None or right.at_ns is None:
            continue
        if left.at_ns > right.at_ns:
            reasons.add("backward_dependency_time")
            continue
        fact = (edge.from_event_id, edge.to_event_id, edge.kind, edge.semantics, edge.operation_id, edge.owner_id)
        if fact in seen_arcs:
            coverage["semantic_aliases_excluded"] += 1
            continue
        seen_arcs.add(fact)
        weight = 0 if edge.kind == "prerequisite" else right.at_ns - left.at_ns
        adjacency[left.event_id].append((right.event_id, weight, edge_id))
        incoming[right.event_id].append((left.event_id, weight, edge_id))
        indegree[right.event_id] += 1
        if edge.kind != "prerequisite":
            assert edge.operation_id is not None
            measured.append(LeafInterval(edge.edge_id, edge.operation_id, edge.owner_id, scope.scope_id,
                scope.snapshot_id, scope.clock, left.at_ns, right.at_ns, category=edge.kind, source_refs=edge.source_refs))
        else:
            barrier_modes[right.event_id].add(edge.semantics)
            barrier_sources[right.event_id].add(left.event_id)
    for identity, modes in barrier_modes.items():
        if len(modes) != 1:
            reasons.add("contradictory_prerequisite_semantics")
        elif not modes <= {"all"} and len(barrier_sources[identity]) != 1:
            reasons.add("ambiguous_satisfied_prerequisite")
    # Reuse only ownership/state validation, not a UI or source-profile claim.
    segment_check = account_intervals(scope, measured)
    reasons.update(reason for reason in segment_check["reason_codes"] if reason != "scope_population_incomplete")
    ready = [identity for identity, degree in indegree.items() if not degree]
    heapq.heapify(ready)
    ordered: list[str] = []
    while ready:
        identity = heapq.heappop(ready)
        ordered.append(identity)
        for target, _, _ in adjacency[identity]:
            indegree[target] -= 1
            if not indegree[target]:
                heapq.heappush(ready, target)
    if len(ordered) != len(nodes):
        reasons.add("dependency_cycle")
    refs, truncated = _bounded_refs(chain(nodes.values(), edge_map.values()), scope.source_refs)
    result: PrerequisitePath = {
        "schema_version": 1, "basis": "caller_bound_exclusive_state_prerequisites", "status": "unavailable",
        "longest_chain_ns": None, "complete_elapsed_ns": None, "source_to_sink_ns": None,
        "unclassified_gap_ns": None, "representative_event_ids": [], "path_events_total": 0,
        "path_truncated": False, "critical_event_ids": [], "critical_events_total": 0,
        "critical_events_truncated": False, "unique_path": None,
        "permission_on_representative_chain_ns": None, "coverage": coverage, "source_refs": refs,
        "source_refs_truncated": truncated, "reason_codes": sorted(reasons),
    }
    if reasons:
        return result
    distances: dict[str, int] = {source_id: 0}
    ways = {source_id: 1}
    predecessors: dict[str, tuple[str, str]] = {}
    for identity in ordered:
        if identity not in distances:
            continue
        # Parallel proofs of the same weighted vertex arc are one vertex path.
        path_arcs: dict[tuple[str, int], str] = {}
        for target, weight, edge_id in adjacency[identity]:
            path_arcs.setdefault((target, weight), edge_id)
        for (target, weight), edge_id in sorted(path_arcs.items()):
            candidate = distances[identity] + weight
            if target not in distances or candidate > distances[target]:
                distances[target], ways[target] = candidate, ways[identity]
                predecessors[target] = (identity, edge_id)
            elif candidate == distances[target]:
                ways[target] = min(2, ways[target] + ways[identity])
                if (identity, edge_id) < predecessors[target]:
                    predecessors[target] = (identity, edge_id)
    if sink_id not in distances:
        result["reason_codes"] = ["no_source_to_sink_path"]
        return result
    remaining = {sink_id: 0}
    for identity in reversed(ordered):
        for target, weight, _ in adjacency[identity]:
            if target in remaining:
                remaining[identity] = max(remaining.get(identity, -1), weight + remaining[target])
    best = distances[sink_id]
    elapsed = scope.end_ns - scope.start_ns
    assert best <= elapsed
    path = [sink_id]
    permission = 0
    while path[-1] != source_id:
        previous_id, edge_id = predecessors[path[-1]]
        edge = edge_map[edge_id]
        if edge.kind == "permission_wait":
            left_time, right_time = nodes[previous_id].at_ns, nodes[path[-1]].at_ns
            assert left_time is not None and right_time is not None
            permission += right_time - left_time
        path.append(previous_id)
    path.reverse()
    critical = sorted(identity for identity in nodes if identity in distances and identity in remaining
                      and distances[identity] + remaining[identity] == best)
    coverage["relevant_vertices"] = sum(identity in distances and identity in remaining for identity in nodes)
    if not scope.complete:
        reasons.add("scope_population_incomplete")
    if best != elapsed:
        reasons.add("unclassified_elapsed_gap")
    result["status"] = "complete" if not reasons else "partial"
    result["longest_chain_ns"] = best
    result["complete_elapsed_ns"] = best if not reasons else None
    result["source_to_sink_ns"] = elapsed
    result["unclassified_gap_ns"] = elapsed - best
    result["representative_event_ids"] = path[:MAX_PATH_ITEMS]
    result["path_events_total"] = len(path)
    result["path_truncated"] = len(path) > MAX_PATH_ITEMS
    result["critical_event_ids"] = critical[:MAX_PATH_ITEMS]
    result["critical_events_total"] = len(critical)
    result["critical_events_truncated"] = len(critical) > MAX_PATH_ITEMS
    result["unique_path"] = ways[sink_id] == 1
    result["permission_on_representative_chain_ns"] = permission
    result["reason_codes"] = sorted(reasons)
    return result
