"""Bounded wait observations from one immutable recorded execution index.

Requested targets, returned statuses and permission intervals are source facts,
not continuation dependencies. The supported native profiles establish neither
blocked continuation time nor comparable clocks. This module performs no I/O,
does not inspect result prose and never executes a recorded action.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypedDict

from .execution_evidence import ExecutionIndex, _freeze, _safe_reference
from .formats.opencode_v2 import FOREGROUND_SUBAGENT_RECEIPTS

MAX_OBSERVATIONS = 100_000
MAX_TARGETS = 64
MAX_REFS = 4
MAX_FINDINGS = 50
_TERMINAL = frozenset({"completed", "errored", "interrupted", "shutdown", "not_found"})
_WAIT_NAMES = frozenset({"wait_agent", "multi_agent_v1.wait_agent", "functions.wait_agent", "functions.multi_agent_v1.wait_agent"})
_V1 = "codex_multi_agent_v1_terminal_wait.wait_agent"
_V2 = "codex_multi_agent_v2_mailbox_wait.wait_agent"
_REF_FIELDS = frozenset({"step_position", "workflow_index", "member_id", "session_id", "thread_id", "message_id",
                         "raw_index", "part_index", "tool_call_index", "call_id", "trajectory_id", "json_pointer"})
REASON_CODES = (
    "no_supported_blocking_wait_profile", "unknown_or_incomparable_clock", "join_semantics_not_recorded",
    "request_targets_not_recorded", "wait_result_missing", "ambiguous_call_identity", "conflicting_wait_observations",
    "terminal_status_not_recorded", "unqualified_wait_profile", "missing_target", "ambiguous_target", "external_target",
    "missing_child_capture", "copied_context_excluded", "timing_not_recorded", "timing_not_source_qualified",
    "inclusive_call_envelope_not_blocked_time", "permission_interval_not_continuation_blocking",
    "duplicate_observation_suppressed", "observations_truncated", "target_preview_truncated",
    "terminal_preview_truncated", "source_refs_truncated", "source_index_incomplete", "incomplete_source_capture",
    "conflicting_terminal_statuses", "unsupported_wait_fact", "result_without_wait_outcome",
)


class WaitObservationsError(ValueError):
    """Invalid internal index input, without echoing recorded values."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Wait observations require a bounded recorded execution index.")


class WaitTarget(TypedDict):
    native_identity: str | None
    context_id: str | None
    resolution: str
    child_capture_status: str
    source_refs: list[dict[str, Any]]
    capture_refs: list[dict[str, Any]]


class WaitTerminal(WaitTarget):
    status: str


class WaitRow(TypedDict):
    id: str
    source_node_id: str
    owner_context_id: str | None
    source_ref: dict[str, Any]
    request_refs: list[dict[str, Any]]
    result_refs: list[dict[str, Any]]
    attempt_id: str | None
    kind: str
    join_semantics: str
    requested_targets: list[WaitTarget]
    requested_target_count: int
    observed_terminals: list[WaitTerminal]
    observed_terminal_count: int
    result_status: str
    outcome: str
    timing: dict[str, Any]
    timing_basis: str
    call_elapsed_ns: int | None
    timing_kind: str
    blocked_ns: int | None
    blocked_status: str
    participates_in_runtime: bool
    truncated: dict[str, int]
    reason_codes: list[str]


@dataclass(frozen=True)
class WaitObservationIndex:
    """Immutable observations; source-level omission counts stay explicit."""

    owner_ref: Any
    scope: Mapping[str, Any]
    observations: tuple[Mapping[str, Any], ...]
    coverage: Mapping[str, int]
    recorded_categories: Mapping[str, Any]
    findings: tuple[Mapping[str, Any], ...]


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= 4096 else None


def _integer(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**64 - 1 else None


def _reference(value: Mapping[str, Any]) -> dict[str, Any]:
    return _safe_reference({key: item for key, item in value.items() if key in _REF_FIELDS})


def _references(values: Iterable[Any]) -> tuple[list[dict[str, Any]], int]:
    retained: list[dict[str, Any]] = []
    seen = set()
    for value in values:
        if not isinstance(value, Mapping):
            continue
        copied = _reference(value)
        key = tuple(sorted(copied.items()))
        if key in seen:
            continue
        seen.add(key)
        if len(retained) < MAX_REFS:
            retained.append(copied)
    return retained, max(0, len(seen) - len(retained))


def _duration(node: Mapping[str, Any]) -> int | None:
    timing = node.get("timing", {})
    if timing.get("evidence") not in {"observed", "derived"}:
        return None
    return _integer(timing.get("duration_ns"))


def _target(edge: Mapping[str, Any], contexts: Mapping[str, Mapping[str, Any]]) -> tuple[WaitTarget, int]:
    cid = _text(edge.get("target_context_id"))
    context = contexts.get(cid) if cid else None
    resolution = str(edge.get("resolution") or "unresolved")
    capture = ("captured" if context is not None else "missing" if resolution == "missing"
               else "ambiguous" if resolution == "ambiguous" else "unknown")
    source_refs, source_dropped = _references(edge.get("source_refs", ()))
    capture_refs, capture_dropped = _references(context.get("source_refs", ()) if context else ())
    return {"native_identity": _text(edge.get("target_native_identity")), "context_id": cid,
            "resolution": resolution, "child_capture_status": capture,
            "source_refs": source_refs, "capture_refs": capture_refs}, source_dropped + capture_dropped


def _target_key(target: Mapping[str, Any]) -> tuple[Any, ...]:
    return target["native_identity"], target["context_id"], target["resolution"]


def _valid_wait_edge(edge: Mapping[str, Any]) -> bool:
    if edge.get("blocking_prerequisite") is not False:
        return False
    kind, status, basis = (edge.get(key) for key in ("kind", "status", "basis"))
    if isinstance(basis, str) and basis in FOREGROUND_SUBAGENT_RECEIPTS:
        return (edge.get("action") == "subagent" and edge.get("resolution") == "resolved"
                and _text(edge.get("target_native_identity")) is not None
                and (kind, status) in {("waits_for", "requested"), ("completion_observed", "completed")})
    if edge.get("action") != "wait_agent":
        return False
    if basis == _V1:
        return ((kind == "waits_for" and status == "requested" and _text(edge.get("target_native_identity")) is not None)
                or (kind == "completion_observed" and status in _TERMINAL and _text(edge.get("target_native_identity")) is not None)
                or (kind == "mailbox_wait" and status == "timed_out"))
    return basis == _V2 and kind == "mailbox_wait" and status in {"timed_out", "update_available"}


def _row(node: Mapping[str, Any], facts: Sequence[Mapping[str, Any]], results: Sequence[Mapping[str, Any]],
         contexts: Mapping[str, Mapping[str, Any]], nodes: Mapping[str, Mapping[str, Any]], *,
         anchor: Mapping[str, Any], duplicate_call: bool, incomplete: bool) -> tuple[WaitRow, Counter[str]]:
    reasons = {"no_supported_blocking_wait_profile", "unknown_or_incomparable_clock"}
    permission = node["timing"]["kind"] == "permission_wait"
    accepted = [fact for fact in facts if _valid_wait_edge(fact)]
    if len(accepted) != len(facts):
        reasons.add("unsupported_wait_fact")
    requested: dict[tuple[Any, ...], WaitTarget] = {}
    terminals: dict[tuple[Any, ...], WaitTerminal] = {}
    duplicates = 0
    nested_refs_dropped = 0
    mailbox_statuses = set()
    for fact in accepted:
        if fact["kind"] == "mailbox_wait":
            mailbox_statuses.add(fact["status"])
            continue
        target, target_refs_dropped = _target(fact, contexts)
        nested_refs_dropped += target_refs_dropped
        key = _target_key(target)
        if fact["kind"] == "completion_observed":
            terminal: WaitTerminal = {**target, "status": fact["status"]}
            terminal_key = (*key, fact["status"])
            if terminal_key in terminals:
                duplicates += 1
            else:
                terminals[terminal_key] = terminal
        else:
            if key in requested:
                duplicates += 1
            else:
                requested[key] = target
    kind = "permission_wait" if permission else "target_wait" if requested else "mailbox_wait" if mailbox_statuses else "other_wait"
    join = "mailbox" if kind == "mailbox_wait" else "unknown"
    if kind == "target_wait" and any(fact["basis"] in FOREGROUND_SUBAGENT_RECEIPTS for fact in accepted):
        join = "specific"
    if join == "unknown":
        reasons.add("join_semantics_not_recorded")
    if kind == "other_wait":
        reasons.update({"unqualified_wait_profile", "request_targets_not_recorded"})
    terminal_statuses: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for terminal in terminals.values():
        terminal_statuses[_target_key(terminal)].add(terminal["status"])
    conflict = any(len(statuses) > 1 for statuses in terminal_statuses.values())
    if conflict:
        reasons.add("conflicting_terminal_statuses")
    outcomes = ({"terminal_observed"} if terminals else set()) | mailbox_statuses
    if len(outcomes) > 1:
        reasons.add("conflicting_wait_observations")
    outcome = next(iter(outcomes)) if len(outcomes) == 1 and not conflict else "unknown"
    if requested and not terminals and not mailbox_statuses:
        reasons.add("terminal_status_not_recorded")
    result_status = "unknown" if permission else "observed" if results else "missing"
    if not permission and not results:
        reasons.add("wait_result_missing")
    if not permission and results and outcome == "unknown":
        reasons.add("result_without_wait_outcome")
    if duplicate_call:
        reasons.add("ambiguous_call_identity")
        result_status, outcome = "ambiguous", "unknown"
    request_values: list[Any] = [anchor["source_ref"]]
    for fact in accepted:
        if fact["kind"] == "waits_for":
            request_values.extend(fact["source_refs"])
    result_values: list[Any] = []
    for result in results:
        refs = result.get("source_refs", ())
        if result.get("basis") == "codex_call_result_v1.call_result" and len(refs) == 2:
            result_values.append(refs[1])
        elif result.get("to_node_id") in nodes:
            result_values.append(nodes[result["to_node_id"]]["source_ref"])
        else:
            result_values.extend(refs)
    # Native wait return facts retain the call and return coordinates even if
    # a bounded graph omitted the separate result node.
    for fact in accepted:
        if fact["kind"] != "waits_for" and len(fact["source_refs"]) >= 2:
            result_values.extend(fact["source_refs"][1:])
    request_refs, request_dropped = _references(request_values)
    result_refs, result_dropped = _references(result_values)
    timing = {key: value for key, value in node["timing"].items() if key != "source_refs"}
    timing["source_refs"], timing_dropped = _references(node["timing"].get("source_refs", ()))
    elapsed = _duration(node)
    if elapsed is None:
        reasons.add("timing_not_recorded" if _integer(node["timing"].get("duration_ns")) is None else "timing_not_source_qualified")
    timing_kind = str(timing.get("kind") or "unknown")
    timing_basis = "recorded_permission_interval" if permission else "recorded_call_envelope"
    if permission:
        reasons.add("permission_interval_not_continuation_blocking")
    elif timing_kind in {"receipt_envelope", "inclusive_envelope"}:
        reasons.add("inclusive_call_envelope_not_blocked_time")
    runtime = node.get("participates_in_runtime") is True
    if not runtime:
        reasons.add("copied_context_excluded")
    if incomplete:
        reasons.add("source_index_incomplete")
    if duplicates:
        reasons.add("duplicate_observation_suppressed")
    missing = sum(target["resolution"] == "missing" for target in requested.values())
    ambiguous = sum(target["resolution"] == "ambiguous" for target in requested.values())
    if missing:
        reasons.update({"missing_target", "missing_child_capture"})
    if ambiguous:
        reasons.add("ambiguous_target")
    if any(target["resolution"] == "external" for target in requested.values()):
        reasons.add("external_target")
    truncated = {"requested_targets": max(0, len(requested) - MAX_TARGETS),
                 "observed_terminals": max(0, len(terminals) - MAX_TARGETS),
                 "source_refs": request_dropped + result_dropped + timing_dropped + nested_refs_dropped}
    for truncation_key, code in (("requested_targets", "target_preview_truncated"), ("observed_terminals", "terminal_preview_truncated"),
                      ("source_refs", "source_refs_truncated")):
        if truncated[truncation_key]:
            reasons.add(code)
    row: WaitRow = {"id": "wait:" + node["id"], "source_node_id": node["id"], "owner_context_id": node.get("context_id"),
        "source_ref": _reference(anchor["source_ref"]), "request_refs": request_refs, "result_refs": result_refs,
        "attempt_id": None, "kind": kind, "join_semantics": join,
        "requested_targets": list(requested.values())[:MAX_TARGETS], "requested_target_count": len(requested),
        "observed_terminals": list(terminals.values())[:MAX_TARGETS], "observed_terminal_count": len(terminals),
        "result_status": result_status, "outcome": outcome, "timing": timing, "timing_basis": timing_basis,
        "call_elapsed_ns": elapsed, "timing_kind": timing_kind, "blocked_ns": None, "blocked_status": "unavailable",
        "participates_in_runtime": runtime, "truncated": truncated, "reason_codes": sorted(reasons)}
    counts = Counter({"observations": 1, "runtime_observations": int(runtime), "copied_excluded": int(not runtime),
                      "duplicate_observations": duplicates, "preview_omissions": sum(truncated.values())})
    if runtime:
        counts.update({"wait_requests": int(not permission), "matched_call_results": int(result_status == "observed"),
            "terminal_observations": len(terminals), "mailbox_updates": int(outcome == "update_available"),
            "timeouts": int(outcome == "timed_out"), "unknown_outcomes": int(outcome == "unknown"),
            "missing_targets": missing, "ambiguous_targets": ambiguous, "missing_child_captures": missing,
            "missing_timings": int(elapsed is None)})
    return row, counts


def _quantity(nodes: Sequence[Mapping[str, Any]], *, basis: str, ambiguous_nodes: frozenset[str] = frozenset()) -> dict[str, Any]:
    active = [node for node in nodes if node.get("participates_in_runtime") is True]
    durations = [None if node["id"] in ambiguous_nodes else _duration(node) for node in active]
    known = [value for value in durations if value is not None]
    refs, _ = _references(ref for node, duration in zip(active, durations, strict=True) if duration is not None
                          for ref in node["timing"].get("source_refs", ()))
    return {"value": sum(known) if known else None, "unit": "ns",
        "status": "unavailable" if not known else "derived" if len(known) == len(active) else "partial", "basis": basis,
        "population": {"eligible": len(active), "known": len(known), "missing": len(active) - len(known),
                       "estimated": sum(node["timing"].get("evidence") == "estimated" for node in active)},
        "additive_scope": "cumulative_per_captured_operation", "clock_comparability": "unknown", "source_refs": refs,
        "numerator": None, "denominator": None}


def build_wait_observations(index: ExecutionIndex) -> WaitObservationIndex:
    """Extract source observations without resolving new identities or clocks.

    One row is retained per recorded wait invocation or permission interval.
    At most 100,000 rows, 64 targets/terminals per row and four references per
    list are retained; full known counts and preview omissions remain visible.
    ``dropped_facts`` counts only explicit upstream omission units and omitted
    whole rows, never guesses the number of facts in an invalid capture.
    """
    if not isinstance(index, ExecutionIndex) or len(index.nodes) > 100_000 or len(index.relations) > 200_000:
        raise WaitObservationsError("invalid_execution_index")
    nodes = {node["id"]: node for node in index.nodes}
    contexts = {context["id"]: context for context in index.contexts}
    facts: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    results: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    permission_owners: dict[str, set[str]] = defaultdict(set)
    for relation in index.relations:
        owner = relation.get("from_node_id")
        if not isinstance(owner, str) or owner not in nodes:
            continue
        if relation["kind"] in {"waits_for", "completion_observed", "mailbox_wait"}:
            facts[owner].append(relation)
        elif relation["kind"] == "call_result" and relation.get("resolution") == "resolved":
            results[owner].append(relation)
        elif (relation["kind"] == "contains_permission_wait" and relation.get("resolution") == "resolved"
              and relation.get("to_node_id") in nodes):
            permission_owners[relation["to_node_id"]].add(owner)
    call_identities = Counter((node.get("context_id"), node["source_ref"].get("call_id"))
                             for node in index.nodes if node["kind"] == "tool_call" and node["source_ref"].get("call_id"))
    ambiguous_calls = frozenset(node["id"] for node in index.nodes if node["kind"] == "tool_call"
        and node["source_ref"].get("call_id") and call_identities[node.get("context_id"), node["source_ref"]["call_id"]] > 1)
    incomplete = index.scope.get("index_complete") is not True
    rows = []
    coverage = Counter(dict.fromkeys(("observations", "runtime_observations", "wait_requests", "matched_call_results",
        "terminal_observations", "mailbox_updates", "timeouts", "unknown_outcomes", "missing_targets", "ambiguous_targets",
        "missing_child_captures", "missing_timings", "copied_excluded", "duplicate_observations", "dropped_facts", "preview_omissions"), 0))
    reasons: Counter[str] = Counter()
    candidates = [node for node in index.nodes if node["timing"]["kind"] == "permission_wait"
                  or node["id"] in facts or node["kind"] == "tool_call" and node.get("label") in _WAIT_NAMES]
    for node in candidates[:MAX_OBSERVATIONS]:
        key = node.get("context_id"), node["source_ref"].get("call_id")
        # A span's own reference only says where its record is stored (the
        # first step for OTLP). Cite the one recorded operation that waited.
        owners = permission_owners.get(node["id"], set())
        anchor = (nodes[next(iter(owners))] if len(owners) == 1 and node["timing"]["kind"] == "permission_wait"
                  and node.get("source_ref_basis") == "portable_storage_anchor" else node)
        row, counts = _row(node, facts[node["id"]], results[node["id"]], contexts, nodes, anchor=anchor,
                           duplicate_call=bool(key[1]) and call_identities[key] > 1, incomplete=incomplete)
        rows.append(row)
        coverage.update(counts)
        reasons.update(row["reason_codes"])
    dropped_rows = max(0, len(candidates) - len(rows))
    upstream_dropped = sum(value for value in index.coverage.get("truncated", {}).values() if type(value) is int and value > 0)
    coverage["dropped_facts"] = upstream_dropped + dropped_rows
    if incomplete or dropped_rows:
        reasons["source_index_incomplete"] += 1
    if dropped_rows:
        reasons["observations_truncated"] += dropped_rows
    if any(item.get("count", 0) for item in index.coverage.get("incomplete_reasons", ())
           if item.get("code") in {"invalid_sidecar", "dropped_links_count", "dropped_events_count", "conflicting_span_identity"}):
        reasons["incomplete_source_capture"] += 1
    rows.sort(key=lambda row: (row["source_ref"].get("step_position") if type(row["source_ref"].get("step_position")) is int else 2**53,
                              row["source_ref"].get("tool_call_index") if type(row["source_ref"].get("tool_call_index")) is int else -1,
                              row["source_node_id"]))
    categories = {"execution": _quantity([node for node in index.nodes if node["timing"]["kind"] == "execution"],
                                        basis="cumulative_recorded_execution_intervals"),
                  "permission_wait": _quantity([node for node in index.nodes if node["timing"]["kind"] == "permission_wait"],
                                               basis="cumulative_recorded_permission_intervals"),
                  "wait_call_envelope": _quantity([node for node in candidates if node["timing"]["kind"] != "permission_wait"],
                                                  basis="cumulative_recorded_wait_call_envelopes", ambiguous_nodes=ambiguous_calls)}
    scope = {"identity_scope": "loaded_snapshot", "total_source_steps": index.scope.get("total_steps", 0),
             "indexed_steps": index.scope.get("indexed_steps", 0), "index_complete": not incomplete and not dropped_rows,
             "capture_complete": None, "qualified_profile_scope": None}
    return WaitObservationIndex(index.owner_ref, _freeze(scope), _freeze(rows), _freeze(dict(coverage)), _freeze(categories),
        _freeze([{"code": code, "count": count, "source_refs": []} for code, count in sorted(reasons.items()) if count][:MAX_FINDINGS]))
