"""Independent endpoint-grid oracles for caller-qualified interval arithmetic."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import json
import random
import socket
import subprocess
import urllib.request

import pytest

from agent_trajviz.insight.wait_intervals import (
    MAX_NS, ClockIdentity, EventEdge, EventVertex, IntervalAccountingError, IntervalScope,
    LeafInterval, account_intervals, longest_prerequisite_path,
)


CLOCK = ClockIdentity("synthetic_monotonic_contract_v1", "shared-domain", "capture-origin")


def scope(start=0, end=20, *, complete=True, clock=CLOCK, refs=()):
    return IntervalScope("selected-scope", "immutable-source-generation", clock, start, end, complete, refs)


def interval(identity, start, end, *, category="execution", owner=None, **kwargs):
    return LeafInterval(identity, kwargs.pop("operation_id", identity), owner or f"owner-{identity}",
                        kwargs.pop("scope_id", "selected-scope"),
                        kwargs.pop("snapshot_id", "immutable-source-generation"),
                        kwargs.pop("clock", CLOCK), start, end, category=category, **kwargs)


def grid(window, rows):
    """Small integer-unit enumeration, independent of the production sweep."""
    permission_only = execution_only = both = unclassified = 0
    histogram = {}
    for tick in range(*window):
        active_execution = [row for row in rows if row.category == "execution" and row.start_ns <= tick < row.end_ns]
        active_permission = [row for row in rows if row.category == "permission_wait" and row.start_ns <= tick < row.end_ns]
        count = len(active_execution)
        histogram[count] = histogram.get(count, 0) + 1
        if active_execution and active_permission:
            both += 1
        elif active_execution:
            execution_only += 1
        elif active_permission:
            permission_only += 1
        else:
            unclassified += 1
    return {
        "permission_union_ns": permission_only + both,
        "execution_union_ns": execution_only + both,
        "permission_only_ns": permission_only, "execution_only_ns": execution_only,
        "overlap_ns": both, "unclassified_ns": unclassified,
        "permission_cumulative_ns": sum(row.end_ns - row.start_ns for row in rows if row.category == "permission_wait"),
        "execution_cumulative_ns": sum(row.end_ns - row.start_ns for row in rows if row.category == "execution"),
        "concurrent_execution_ns": sum(duration for active, duration in histogram.items() if active >= 2),
        "peak_execution_concurrency": max(histogram, default=0),
        "execution_histogram": [{"active_operations": active, "duration_ns": histogram[active]} for active in sorted(histogram)],
        "average_concurrency_numerator": sum(row.end_ns - row.start_ns for row in rows if row.category == "execution"),
        "average_concurrency_denominator": execution_only + both or None,
    }


def test_permission_execution_partition_and_scope_oracle():
    rows = [interval("p1", 0, 6, category="permission_wait"), interval("p2", 5, 9, category="permission_wait"),
            interval("x1", 4, 10), interval("x2", 8, 14)]
    value = account_intervals(scope(), rows)
    expected = {"permission_union_ns": 9, "execution_union_ns": 10, "permission_only_ns": 4,
                "execution_only_ns": 5, "overlap_ns": 5, "unclassified_ns": 6,
                "permission_cumulative_ns": 10, "execution_cumulative_ns": 12,
                "concurrent_execution_ns": 2, "peak_execution_concurrency": 2,
                "execution_histogram": [{"active_operations": 0, "duration_ns": 10},
                                        {"active_operations": 1, "duration_ns": 8},
                                        {"active_operations": 2, "duration_ns": 2}],
                "average_concurrency_numerator": 12, "average_concurrency_denominator": 10}
    assert value["status"] == "complete" and value["totals"] == expected == grid((0, 20), rows)
    assert value["known_totals"] == expected and value["reason_codes"] == []
    assert sum(value["totals"][key] for key in ("permission_only_ns", "execution_only_ns", "overlap_ns", "unclassified_ns")) == 20


def test_basic_tool_residual_is_unclassified_and_not_inferred_compute():
    value = account_intervals(scope(), [interval("p", 0, 4, category="permission_wait", operation_id="tool"),
                                       interval("e", 4, 15, operation_id="tool", owner="owner-p")])
    assert value["totals"]["permission_only_ns"] == 4
    assert value["totals"]["execution_only_ns"] == 11
    assert value["totals"]["unclassified_ns"] == 5
    assert "critical_path" not in value and "compute_ns" not in value["totals"]


def test_nested_envelopes_aliases_and_copied_history_do_not_add_work():
    rows = [interval("a", 2, 8, source_refs=({"step_position": 2104},)), interval("b", 6, 12),
            interval("parent", 0, 20, envelope=True), interval("receipt", 0, 20, exclusive=False),
            interval("old", 0, 1000, copied=True),
            interval("alias-a", 2, 8, operation_id="a", owner="owner-a", alias_of="a",
                     source_refs=({"step_position": 2},))]
    value = account_intervals(scope(), rows)
    assert value["totals"]["execution_union_ns"] == 10
    assert value["totals"]["execution_cumulative_ns"] == 12
    assert value["totals"]["concurrent_execution_ns"] == 2
    assert value["totals"]["unclassified_ns"] == 10
    assert value["coverage"] == {"input_intervals": 6, "eligible_intervals": 2, "known_intervals": 2,
        "missing_intervals": 0, "estimated_intervals": 0, "excluded_copied": 1, "excluded_envelopes": 1,
        "excluded_nonexclusive": 1, "aliases_excluded": 1, "conflicts": 0}
    assert {ref["step_position"] for ref in value["source_refs"]} == {2, 2104}


def test_and_join_interval_oracle_does_not_add_parent_wait_envelope():
    rows = [interval("a", 0, 2), interval("b", 2, 8), interval("c", 2, 6), interval("d", 8, 10),
            interval("wait-parent", 2, 8, category="permission_wait", envelope=True)]
    totals = account_intervals(scope(end=10), rows)["totals"]
    assert totals["execution_cumulative_ns"] == 14 and totals["execution_union_ns"] == 10
    assert totals["concurrent_execution_ns"] == 4 and totals["permission_cumulative_ns"] == 0


def test_global_permission_only_differs_from_a_waiting_branch():
    rows = [interval("a", 0, 2), interval("b-permission", 2, 5, category="permission_wait", owner="b", operation_id="b"),
            interval("b-execution", 5, 9, owner="b", operation_id="b"), interval("c", 2, 7), interval("d", 9, 10)]
    value = account_intervals(scope(end=10), rows)
    assert value["totals"]["permission_only_ns"] == 0 and value["totals"]["permission_union_ns"] == 3
    lane_b = next(row for row in value["lanes"] if row["owner_id"] == "b")
    assert lane_b["totals"]["permission_only_ns"] == 3
    assert value["totals"]["execution_cumulative_ns"] == 12
    assert value["totals"]["execution_union_ns"] == 10


def test_lanes_partition_the_same_scope_independently_not_additively():
    rows = [interval("p", 0, 6, owner="first", category="permission_wait"), interval("e", 4, 10, owner="second")]
    value = account_intervals(scope(), rows)
    assert len(value["lanes"]) == 2
    for lane in value["lanes"]:
        selected = [row for row in rows if row.owner_id == lane["owner_id"]]
        assert lane["totals"] == grid((0, 20), selected)
    assert value["totals"]["unclassified_ns"] == 10
    assert sum(lane["totals"]["unclassified_ns"] for lane in value["lanes"]) == 28


@pytest.mark.parametrize("complete", [False, True])
def test_missing_known_zero_and_explicit_empty_population_are_distinct(complete):
    missing = account_intervals(scope(complete=complete), [interval("missing", None, None)])
    assert missing["status"] == "unavailable" and missing["totals"] is None and missing["known_totals"] is None
    assert missing["coverage"]["missing_intervals"] == 1
    zero = account_intervals(scope(complete=complete), [interval("zero", 4, 4)])
    assert zero["known_totals"]["execution_cumulative_ns"] == 0
    assert zero["known_totals"]["peak_execution_concurrency"] == 0
    assert zero["known_totals"]["unclassified_ns"] == 20
    assert zero["status"] == ("complete" if complete else "partial")
    empty = account_intervals(scope(complete=complete), [])
    assert empty["status"] == ("complete" if complete else "unavailable")
    assert (empty["totals"] is not None) == complete


def test_scope_defaults_to_incomplete_and_zero_length_window_remains_exact():
    selected = IntervalScope("scope", "snapshot", CLOCK, 0, 0)
    assert not selected.complete
    empty = account_intervals(replace(selected, complete=True), [])
    assert empty["totals"]["execution_cumulative_ns"] == 0
    assert empty["totals"]["execution_histogram"] == []
    assert empty["totals"]["average_concurrency_denominator"] is None


@pytest.mark.parametrize("evidence", ["estimated", "partial", "unavailable", "unknown"])
def test_unknown_estimated_and_partial_intervals_do_not_enter_exact_totals(evidence):
    value = account_intervals(scope(), [interval("known", 0, 5), interval("other", 5, 20, evidence=evidence)])
    assert value["status"] == "partial" and value["totals"] is None
    assert value["known_totals"]["execution_cumulative_ns"] == 5
    assert value["coverage"]["known_intervals"] == 1 and value["coverage"]["missing_intervals"] == 1
    assert value["coverage"]["estimated_intervals"] == (1 if evidence == "estimated" else 0)


@pytest.mark.parametrize("other,reason", [
    ({"clock": ClockIdentity("synthetic_monotonic_contract_v1", "different-domain", "capture-origin")}, "clock_not_qualified"),
    ({"clock": ClockIdentity("synthetic_monotonic_contract_v1", "shared-domain", "different-origin")}, "clock_not_qualified"),
    ({"clock": None}, "clock_not_qualified"), ({"scope_id": "different"}, "scope_or_snapshot_mismatch"),
    ({"snapshot_id": "different"}, "scope_or_snapshot_mismatch"),
])
def test_clock_and_scope_mismatches_refuse_all_accounting(other, reason):
    value = account_intervals(scope(), [interval("known", 0, 5), interval("other", 5, 10, **other)])
    assert value["status"] == "unavailable" and value["totals"] is None and value["known_totals"] is None
    assert reason in value["reason_codes"]
    assert all(lane["known_totals"] is None for lane in value["lanes"])


def test_unqualified_clock_does_not_turn_closed_empty_population_into_zero():
    value = account_intervals(scope(clock=None), [])
    assert value["totals"] is None and value["status"] == "unavailable"
    assert value["reason_codes"] == ["clock_not_qualified"]


@pytest.mark.parametrize("profile", ["codex_native_v1", "claude_code_otlp_v1"])
def test_stock_v1_profiles_cannot_be_upgraded_by_naming_an_invented_domain(profile):
    with pytest.raises(IntervalAccountingError) as caught:
        ClockIdentity(profile, "invented", "invented")
    assert caught.value.code == "unsupported_clock_profile"


@pytest.mark.parametrize("change,reason", [
    ({"end_ns": 6}, "conflicting_alias"), ({"owner_id": "other"}, "conflicting_alias"),
    ({"category": "permission_wait"}, "conflicting_alias"), ({"operation_id": "other"}, "conflicting_alias"),
])
def test_conflicting_aliases_never_produce_a_partial_lower_bound(change, reason):
    original = interval("native", 0, 5)
    alias = replace(original, interval_id="alias", alias_of="native", **change)
    value = account_intervals(scope(), [original, alias, interval("independent", 10, 15)])
    assert value["known_totals"] is None and value["totals"] is None
    assert reason in value["reason_codes"]


def test_exact_duplicate_and_observed_derived_aliases_count_once():
    original = interval("native", 0, 5)
    alias = replace(original, interval_id="alias", alias_of="native", evidence="derived")
    value = account_intervals(scope(), [original, original, alias])
    assert value["coverage"]["aliases_excluded"] == 2
    assert value["totals"]["execution_cumulative_ns"] == 5


def test_missing_alias_target_alias_chains_and_duplicated_alias_identity_refuse():
    original = interval("native", 0, 5)
    alias = replace(original, interval_id="alias", alias_of="native")
    chain_alias = replace(original, interval_id="third", alias_of="alias")
    for rows in ([alias], [original, alias, chain_alias],
                 [original, alias, replace(original, interval_id="alias", alias_of=None)]):
        value = account_intervals(scope(), rows)
        assert value["known_totals"] is None
        assert {"missing_alias_target", "conflicting_alias"} & set(value["reason_codes"])


def test_exclusive_states_of_one_operation_cannot_overlap_even_if_category_differs():
    rows = [interval("permission", 0, 6, owner="tool", operation_id="tool", category="permission_wait"),
            interval("execution", 5, 10, owner="tool", operation_id="tool")]
    value = account_intervals(scope(), rows)
    assert value["known_totals"] is None and "overlapping_exclusive_operation_states" in value["reason_codes"]


def test_adjacent_states_and_zero_events_are_not_overlaps():
    rows = [interval("permission", 0, 5, owner="tool", operation_id="tool", category="permission_wait"),
            interval("execution", 5, 10, owner="tool", operation_id="tool"),
            interval("instant", 6, 6, owner="tool", operation_id="tool")]
    totals = account_intervals(scope(), rows)["totals"]
    assert totals["overlap_ns"] == 0 and totals["peak_execution_concurrency"] == 1


def test_ambiguous_ownership_and_operation_owner_conflict_refuse():
    unknown = replace(interval("unknown", 0, 5), owner_id=None)
    value = account_intervals(scope(), [unknown])
    assert value["known_totals"] is None and "ambiguous_owner" in value["reason_codes"]
    value = account_intervals(scope(), [interval("a", 0, 5, operation_id="same", owner="one"),
                                       interval("b", 5, 10, operation_id="same", owner="two")])
    assert value["known_totals"] is None and "conflicting_operation_owner" in value["reason_codes"]


def test_intervals_outside_scope_are_not_silently_clipped():
    for row in [interval("a", 0, 21), interval("a", 0, 5), interval("a", 0, None), interval("a", None, 21)]:
        value = account_intervals(scope(start=1), [row])
        assert value["totals"] is None and "interval_outside_scope" in value["reason_codes"]


def test_exact_large_integer_timestamps_are_never_converted_to_float():
    start = MAX_NS - 20
    rows = [interval("a", start, start + 11), interval("b", start + 7, MAX_NS)]
    totals = account_intervals(scope(start=start, end=MAX_NS), rows)["totals"]
    assert totals["execution_union_ns"] == 20 and totals["execution_cumulative_ns"] == 24
    assert totals["concurrent_execution_ns"] == 4
    assert type(totals["execution_cumulative_ns"]) is int


@pytest.mark.parametrize("value", [True, -1, 1.0, float("nan"), float("inf"), MAX_NS + 1, "1"])
def test_invalid_numeric_inputs_fail_with_fixed_message(value):
    with pytest.raises(IntervalAccountingError) as caught:
        interval("private-value", value, 10)
    assert str(caught.value) == "Invalid qualified interval accounting input."
    assert "private-value" not in str(caught.value)
    with pytest.raises(IntervalAccountingError):
        scope(start=value)


@pytest.mark.parametrize("kwargs", [{"category": []}, {"category": "model"}, {"evidence": []},
                                    {"evidence": "invented"}, {"exclusive": 1}, {"copied": "false"},
                                    {"envelope": None}, {"alias_of": "a"}])
def test_invalid_record_shapes_fail_without_unhashable_crashes(kwargs):
    with pytest.raises(IntervalAccountingError):
        interval("a", 0, 1, **kwargs)


@pytest.mark.parametrize("limit", [0, -1, True, 1.0, 100_001])
def test_invalid_limits_are_rejected(limit):
    with pytest.raises(IntervalAccountingError):
        account_intervals(scope(), [], max_intervals=limit)


def test_streaming_input_is_bounded_without_accounting_an_unsafe_prefix():
    reads = []
    def rows():
        for index in range(1000):
            reads.append(index)
            yield interval(f"row-{index}", 0, 1)
    with pytest.raises(IntervalAccountingError) as caught:
        account_intervals(scope(), rows(), max_intervals=3)
    assert caught.value.code == "interval_limit" and reads == [0, 1, 2, 3]


def test_lane_projection_bound_does_not_change_full_scope_totals():
    rows = [interval(f"row-{index:03d}", 0, 10) for index in range(205)]
    value = account_intervals(scope(), rows, max_lanes=2)
    full = account_intervals(scope(), rows)
    assert value["totals"] == full["totals"]
    assert value["total_lanes"] == 205 and value["lanes_truncated"]
    assert len(value["lanes"]) == 2 and len(full["lanes"]) == 200
    assert value["totals"]["peak_execution_concurrency"] == 205


def test_random_small_intervals_match_independent_unit_grid_and_permutation_invariants():
    randomizer = random.Random(6138)
    for case in range(80):
        rows = []
        for index in range(randomizer.randrange(16)):
            lo = randomizer.randrange(21)
            rows.append(interval(f"case-{case}-{index}", lo, randomizer.randrange(lo, 21),
                                 category=randomizer.choice(["execution", "permission_wait"])))
        expected = grid((0, 20), rows)
        result = account_intervals(scope(), rows)
        assert result["totals"] == expected
        randomizer.shuffle(rows)
        assert account_intervals(scope(), rows) == result


def test_source_refs_are_frozen_copied_bounded_exact_and_not_actions(monkeypatch):
    source = {"step_position": 2104, "workflow_index": 7, "member_id": "https://example.invalid/file",
              "json_pointer": "/steps/0/tool_calls/0"}
    row = interval("read", 0, 1, source_refs=(source,))
    source["step_position"] = 0
    def forbidden(*args, **kwargs):
        raise AssertionError("No external actions")
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    value = account_intervals(scope(), [row])
    assert value["source_refs"][0]["step_position"] == 2104
    assert value["source_refs"][0]["workflow_index"] == 7
    value["source_refs"][0]["step_position"] = 99
    assert row.source_refs[0]["step_position"] == 2104
    with pytest.raises(TypeError):
        row.source_refs[0]["step_position"] = 99
    with pytest.raises(FrozenInstanceError):
        row.start_ns = 1
    assert json.loads(json.dumps(account_intervals(scope(), [row])))["scope"]["clock"]["domain_id"] == "shared-domain"


@pytest.mark.parametrize("refs", [({"step_position": None},), ({"step_position": True},),
                                  ({"json_pointer": "/bad~escape"},), ({"unrecognized": "x"},),
                                  tuple({"step_position": x} for x in range(5))])
def test_source_reference_contract_is_bounded_and_validated(refs):
    with pytest.raises(IntervalAccountingError):
        interval("x", 0, 1, source_refs=refs)


def test_global_refs_are_bounded_with_explicit_truncation():
    rows = [interval(f"row-{p:03d}", 0, 1, source_refs=({"step_position": p},)) for p in range(40)]
    value = account_intervals(scope(), rows)
    assert len(value["source_refs"]) == 32 and value["source_refs_truncated"]
    assert value["totals"]["execution_cumulative_ns"] == 40


def test_many_sparse_intervals_do_not_materialize_all_pairs():
    rows = [interval(f"row-{index:05d}", index * 2, index * 2 + 1) for index in range(10_000)]
    value = account_intervals(scope(end=20_000), rows, max_lanes=1)
    assert value["totals"]["execution_cumulative_ns"] == 10_000
    assert value["totals"]["peak_execution_concurrency"] == 1
    assert len(value["totals"]["execution_histogram"]) == 2


def event(identity, at, *, clock=CLOCK, **kwargs):
    return EventVertex(identity, at, "selected-scope", "immutable-source-generation", clock, **kwargs)


def segment(identity, left, right, *, category="execution", operation=None, owner=None):
    return EventEdge(identity, left, right, category, "exclusive_leaf", operation or identity, owner or identity)


def prerequisite(identity, left, right, mode="all"):
    return EventEdge(identity, left, right, "prerequisite", mode)


def enumerate_paths(vertices, edges, source, sink):
    """Independent exhaustive path enumeration, only for tiny DAG fixtures."""
    times = {vertex.event_id: vertex.at_ns for vertex in vertices}
    def visit(identity):
        if identity == sink:
            return [(0, [identity])]
        values = []
        for edge in edges:
            if edge.from_event_id == identity:
                weight = 0 if edge.kind == "prerequisite" else times[edge.to_event_id] - times[identity]
                for total, tail in visit(edge.to_event_id):
                    values.append((weight + total, [identity, *tail]))
        return values
    paths = visit(source)
    longest = max(total for total, _ in paths)
    return longest, [path for total, path in paths if total == longest]


def test_exact_and_join_path_matches_independent_enumeration_without_wait_double_count():
    vertices = [event("start", 0), event("fork", 2), event("b-end", 8), event("c-end", 6),
                event("join", 8), event("sink", 10)]
    edges = [segment("a", "start", "fork"), segment("b", "fork", "b-end"),
             segment("c", "fork", "c-end"), prerequisite("join-b", "b-end", "join"),
             prerequisite("join-c", "c-end", "join"), segment("d", "join", "sink")]
    expected, paths = enumerate_paths(vertices, edges, "start", "sink")
    value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="start", sink_id="sink")
    assert expected == 10 and value["longest_chain_ns"] == value["complete_elapsed_ns"] == 10
    assert value["representative_event_ids"] == paths[0] == ["start", "fork", "b-end", "join", "sink"]
    assert value["unique_path"] and value["unclassified_gap_ns"] == 0
    assert "c-end" not in value["critical_event_ids"]
    assert value["permission_on_representative_chain_ns"] == 0


def test_permission_critical_chain_is_not_global_permission_only_or_counterfactual_savings():
    vertices = [event("start", 0), event("fork", 2), event("permission-end", 5),
                event("b-end", 9), event("c-end", 7), event("join", 9), event("sink", 10)]
    edges = [segment("a", "start", "fork"), segment("permission", "fork", "permission-end", category="permission_wait",
                                                   operation="b", owner="b"),
             segment("b", "permission-end", "b-end", operation="b", owner="b"),
             segment("c", "fork", "c-end"), prerequisite("join-b", "b-end", "join"),
             prerequisite("join-c", "c-end", "join"), segment("d", "join", "sink")]
    value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="start", sink_id="sink")
    assert value["longest_chain_ns"] == enumerate_paths(vertices, edges, "start", "sink")[0] == 10
    assert value["permission_on_representative_chain_ns"] == 3
    assert "savings_ns" not in value and value["status"] == "complete"


def test_explicit_any_satisfier_response_sink_does_not_infer_all_join():
    # Background B ends at7 in the full capture. The caller selected response
    # scope0..6 and its actual satisfied-by-C dependency, not an all-work sink.
    vertices = [event("start", 0), event("fork", 1), event("c-end", 4), event("join", 4), event("sink", 6)]
    edges = [segment("a", "start", "fork"), segment("c", "fork", "c-end"),
             prerequisite("any-c", "c-end", "join", "any_satisfied"), segment("d", "join", "sink")]
    value = longest_prerequisite_path(scope(end=6), vertices, edges, source_id="start", sink_id="sink")
    assert value["longest_chain_ns"] == value["complete_elapsed_ns"] == 6
    assert value["unique_path"] and value["path_events_total"] == 5


def test_elapsed_gaps_and_incomplete_scopes_do_not_become_complete_critical_paths():
    vertices = [event("start", 0), event("first-end", 2), event("resume", 8), event("sink", 10)]
    edges = [segment("first", "start", "first-end"), prerequisite("bound", "first-end", "resume", "specific"),
             segment("final", "resume", "sink")]
    value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="start", sink_id="sink")
    assert value["status"] == "partial" and value["longest_chain_ns"] == 4
    assert value["complete_elapsed_ns"] is None and value["unclassified_gap_ns"] == 6
    assert value["reason_codes"] == ["unclassified_elapsed_gap"]
    value = longest_prerequisite_path(scope(end=10, complete=False), vertices, edges, source_id="start", sink_id="sink")
    assert value["longest_chain_ns"] == 4 and "scope_population_incomplete" in value["reason_codes"]


def test_equal_paths_have_deterministic_representative_and_all_critical_vertices():
    vertices = [event("source", 0), event("a", 5), event("b", 5), event("sink", 10)]
    edges = [segment("sa", "source", "a"), segment("sb", "source", "b"),
             segment("at", "a", "sink"), segment("bt", "b", "sink")]
    expected, paths = enumerate_paths(vertices, edges, "source", "sink")
    value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="source", sink_id="sink")
    assert expected == 10 and len(paths) == 2 and not value["unique_path"]
    assert value["critical_event_ids"] == ["a", "b", "sink", "source"]
    assert value == longest_prerequisite_path(scope(end=10), reversed(vertices), reversed(edges), source_id="source", sink_id="sink")


@pytest.mark.parametrize("semantics", ["source_order", "span_parent", "mailbox_wait", "any", [], None])
def test_unsupported_or_unsatisfied_prerequisite_semantics_are_rejected(semantics):
    with pytest.raises(IntervalAccountingError):
        EventEdge("edge", "a", "b", "prerequisite", semantics)


def test_missing_targets_cycles_and_unknown_clocks_never_return_a_path():
    vertices = [event("a", 0), event("b", 0), event("sink", 10)]
    cases = [
        ([prerequisite("ab", "a", "b"), prerequisite("ba", "b", "a")], "dependency_cycle"),
        ([prerequisite("missing", "a", "foreign")], "missing_dependency_endpoint"),
        ([], "no_source_to_sink_path"),
    ]
    for edges, reason in cases:
        value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="a", sink_id="sink")
        assert value["longest_chain_ns"] is None and value["complete_elapsed_ns"] is None
        assert reason in value["reason_codes"]
    value = longest_prerequisite_path(scope(end=10, clock=None), [replace(v, clock=None) for v in vertices], [],
                                     source_id="a", sink_id="sink")
    assert value["longest_chain_ns"] is None and "clock_not_qualified" in value["reason_codes"]


def test_missing_time_backward_edge_and_boundary_mismatch_are_explicit():
    base = [event("source", 0), event("sink", 10)]
    edge = segment("work", "source", "sink")
    for vertices, edges, reason in [
        ([base[0], replace(base[1], at_ns=None)], [edge], "missing_event_time"),
        (base, [replace(edge, from_event_id="sink", to_event_id="source")], "backward_dependency_time"),
        ([base[0], replace(base[1], at_ns=9)], [edge], "scope_boundary_mismatch"),
    ]:
        value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="source", sink_id="sink")
        assert value["longest_chain_ns"] is None and reason in value["reason_codes"]


def test_conflicting_vertex_or_edge_identity_refuses_chain():
    vertices = [event("source", 0), event("sink", 10)]
    edge = segment("work", "source", "sink")
    for added_vertices, edges, reason in [
        ([event("source", 1)], [edge], "conflicting_event_identity"),
        ([], [edge, replace(edge, owner_id="foreign")], "conflicting_edge_identity"),
    ]:
        value = longest_prerequisite_path(scope(end=10), vertices + added_vertices, edges, source_id="source", sink_id="sink")
        assert value["longest_chain_ns"] is None and reason in value["reason_codes"]


def test_exact_graph_aliases_do_not_create_false_multiple_vertex_paths():
    source, sink = event("source", 0), event("sink", 10)
    work = segment("work", "source", "sink")
    value = longest_prerequisite_path(scope(end=10), [source, source, sink], [work, work, replace(work, edge_id="alias")],
                                     source_id="source", sink_id="sink")
    assert value["complete_elapsed_ns"] == 10 and value["unique_path"]
    assert value["coverage"]["vertex_aliases_excluded"] == 1
    assert value["coverage"]["edge_aliases_excluded"] == 1
    assert value["coverage"]["semantic_aliases_excluded"] == 1


@pytest.mark.parametrize("mode,reason", [("specific", "ambiguous_satisfied_prerequisite"),
                                          ("any_satisfied", "ambiguous_satisfied_prerequisite"),
                                          ("mixed", "contradictory_prerequisite_semantics")])
def test_inconsistent_or_multiple_actual_satisfiers_do_not_invent_barrier_semantics(mode, reason):
    vertices = [event("source", 0), event("a", 4), event("b", 5), event("join", 5), event("sink", 10)]
    first_mode, second_mode = ("all", "any_satisfied") if mode == "mixed" else (mode, mode)
    edges = [segment("a", "source", "a"), segment("b", "source", "b"),
             prerequisite("ja", "a", "join", first_mode), prerequisite("jb", "b", "join", second_mode),
             segment("final", "join", "sink")]
    value = longest_prerequisite_path(scope(end=10), vertices, edges, source_id="source", sink_id="sink")
    assert value["longest_chain_ns"] is None and reason in value["reason_codes"]


def test_zero_observed_boundary_path_is_distinct_from_missing_source():
    value = longest_prerequisite_path(scope(end=0), [event("same", 0)], [], source_id="same", sink_id="same")
    assert value["complete_elapsed_ns"] == 0 and value["unique_path"]
    assert value["representative_event_ids"] == ["same"]
    missing = longest_prerequisite_path(scope(end=0), [], [], source_id="same", sink_id="same")
    assert missing["complete_elapsed_ns"] is None and missing["reason_codes"] == ["missing_source_or_sink"]


def test_long_chain_full_summary_is_exact_but_path_projection_is_bounded():
    vertices = [event(f"e{index:04d}", index) for index in range(1001)]
    edges = [segment(f"s{index}", f"e{index:04d}", f"e{index+1:04d}") for index in range(1000)]
    value = longest_prerequisite_path(scope(end=1000), vertices, edges, source_id="e0000", sink_id="e1000")
    assert value["complete_elapsed_ns"] == 1000 and value["unique_path"]
    assert len(value["representative_event_ids"]) == 200 and value["path_events_total"] == 1001
    assert value["path_truncated"] and value["critical_events_truncated"]
    with pytest.raises(IntervalAccountingError) as caught:
        longest_prerequisite_path(scope(end=1000), vertices, edges, source_id="e0000", sink_id="e1000", max_vertices=10)
    assert caught.value.code == "vertex_limit"
