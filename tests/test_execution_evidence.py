"""Source-scoped execution facts, bounded projections and honest timing gates."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.execution_capture import execution_evidence
from agent_trajviz.insight.execution_evidence import (
    ExecutionEvidenceError, build_execution_evidence, build_execution_index,
)
from agent_trajviz.insight.native_evidence import field_evidence


def _fact(status="observed"):
    return field_evidence(status, basis="controlled_recorded_fixture")


def _run(count=4, *, format_id="opencode"):
    run = tv.Trajectory.from_steps([
        {"role": "user" if position == 0 else "assistant", "session_id": "root", "id": f"m{position}",
         "parts": [{"type": "text", "text": f"recorded {position}"}], "tokens": {"total": 10, "cache_read": 4}}
        for position in range(count)
    ], format=format_id)
    for row in run.steps:
        row["field_evidence"] = {"tokens.total": _fact(), "tokens.cache_read": _fact(), "duration": _fact("unavailable")}
    return run


def _call(name="recorded", identity="reused", *, output=True):
    return {"tool_name": name, "tool_id": identity, "input": {}, "output": "" if output else None,
            "status": "unknown", "duration_ms": None, "time_start": None, "time_end": None,
            "metadata": {"field_evidence": {"tool_inputs": _fact(), "tool_outputs": _fact("observed" if output else "unavailable"),
                                             "tool_outcomes": _fact("unavailable"), "duration": _fact("unavailable")}}}


def _set_call(run, position, call):
    run.steps[position]["tool_calls"] = [call]
    run.steps[position]["tool_call_count"] = 1


def _span(identity, *, parent="", start=1000, end=2000, kind="execution", links=(), conflict=False):
    return {"trace_id": "trace", "span_id": identity, "parent_span_id": parent, "span_kind": kind,
            "links": [{"trace_id": "trace", "span_id": target} for target in links],
            "timing": {"start_ns": start, "end_ns": end, "duration_ns": end - start,
                       "kind": "execution" if kind == "execution" else "permission_wait" if kind == "permission_wait" else "inclusive_envelope",
                       "evidence": "observed", "clock_domain": None, "source_refs": []},
            "source_refs": [], "dropped_links_count": 0, "dropped_events_count": 0,
            "dropped_attributes_count": 0, "conflicting_identity": conflict}


def _stamp_spans(run, spans):
    run.steps[0]["_execution_evidence"] = execution_evidence(producer="otlp", profile="claude_code_otlp_v1", spans=spans)


def test_basic_graph_has_distinct_order_membership_and_result_not_completion():
    run = _run()
    _set_call(run, 1, _call())
    before = copy.deepcopy(run.to_dict())
    result = build_execution_evidence(run)
    assert result["schema_version"] == 1 and result["identity_scope"] == "loaded_snapshot"
    assert result["scope"]["total_steps"] == 4 and result["scope"]["index_complete"] is True
    kinds = [edge["kind"] for edge in result["relations"]]
    assert kinds.count("source_order") == 3 and kinds.count("call_result") == 1
    assert not {"waits_for", "completion_observed"} & set(kinds)
    assert all(edge["blocking_prerequisite"] is False for edge in result["relations"])
    assert result["critical_path"]["duration_ns"] is None
    assert result["contexts"][0]["recorded_usage"]["tokens"] == 30
    assert run.to_dict() == before


def test_explicit_empty_result_is_present_but_missing_and_unknown_are_separate():
    run = _run()
    _set_call(run, 1, _call(output=True))
    _set_call(run, 2, _call(output=False))
    unknown = _call()
    unknown["metadata"].pop("field_evidence")
    _set_call(run, 3, unknown)
    result = build_execution_evidence(run)
    assert [node["id"] for node in result["nodes"] if node["kind"] == "result"] == ["result:1:0"]
    reasons = {row["code"]: row["count"] for row in result["coverage"]["incomplete_reasons"]}
    assert reasons["missing_result"] == reasons["result_presence_unknown"] == 1


def test_message_ids_are_scoped_and_duplicate_native_indices_have_no_alias():
    run = _run(4)
    run.steps[1].update(id="same", index=55)
    run.steps[2].update(id="same", index=55, session_id="other")
    run.steps[3].update(parent_id="same", session_id="other")
    result = build_execution_evidence(run)
    parent, = [edge for edge in result["relations"] if edge["kind"] == "message_parent"]
    assert parent["from_node_id"] == "step:2" and parent["to_node_id"] == "step:3"
    aliases = [node["source_ref"]["workflow_index"] for node in result["nodes"] if node["id"] in {"step:1", "step:2"}]
    assert aliases == [None, None]


def test_duplicate_parent_ids_are_ambiguous_and_never_first_match():
    run = _run(4)
    run.steps[1]["id"] = run.steps[2]["id"] = "same"
    run.steps[3]["parent_id"] = "same"
    parent, = [edge for edge in build_execution_evidence(run)["relations"] if edge["kind"] == "message_parent"]
    assert parent["resolution"] == "ambiguous" and parent["from_node_id"] is None


def test_named_spawn_without_target_never_invents_child_or_join():
    run = _run()
    _set_call(run, 1, _call("spawn_agent"))
    assert not any(edge["kind"] == "spawns" for edge in build_execution_evidence(run)["relations"])


def test_explicit_missing_child_has_inert_branch_placeholder():
    run = _run()
    call = _call("Task")
    call["metadata"]["sessionId"] = "uncaptured"
    _set_call(run, 1, call)
    result = build_execution_evidence(run)
    edge, = [edge for edge in result["relations"] if edge["kind"] == "spawns"]
    assert edge["resolution"] == "missing" and edge["to_node_id"] is None
    branch, = result["branches"]
    assert branch["context_id"] is None and branch["child_capture_status"] == "missing"
    assert branch["own_recorded_usage"] is None
    assert "missing_child_capture" in result["critical_path"]["reason_codes"]


def test_multiple_launch_owners_are_all_ambiguous():
    run = _run(5)
    for position in (1, 2):
        call = _call("Task", str(position))
        call["metadata"]["sessionId"] = "child"
        _set_call(run, position, call)
    for row in run.steps[3:]:
        row.update(session_id="child", parent_session_id="root", is_sub_agent=True)
    result = build_execution_evidence(run)
    launches = [edge for edge in result["relations"] if edge["kind"] == "spawns"]
    assert len(launches) == 2 and all(edge["resolution"] == "ambiguous" for edge in launches)
    assert all(edge["to_node_id"] is None for edge in launches)
    branch, = result["branches"]
    assert branch["launch_resolution"] == "ambiguous" and branch["launch_ref"] is None


def test_atif_scope_and_copied_work_do_not_collapse(tmp_path):
    from test_atif_workflow_spawn import _family
    run = _family(tmp_path)
    result = build_execution_evidence(run)
    docs = [context["native_scope"]["document_pointer"] for context in result["contexts"]]
    assert set(docs) == {"", "/subagent_trajectories/0", "/subagent_trajectories/1", "/subagent_trajectories/2"}
    launches = [edge for edge in result["relations"] if edge["kind"] == "spawns"]
    assert len([edge for edge in launches if edge["resolution"] == "resolved"]) == 2
    assert result["scope"]["copied_context_rows"] == 1
    copied = [node for node in result["nodes"] if node["kind"] == "step" and not node["participates_in_runtime"]]
    assert len(copied) == 1
    assert all(node["timing"]["duration_ns"] is None for node in result["nodes"])


def test_native_format_metadata_is_inert_in_unrelated_format():
    run = _run(2, format_id="custom")
    for position, row in enumerate(run.steps):
        row["_atif"] = {"document_pointer": f"/foreign/{position}", "is_copied_context": True}
        row["_otel"] = {"trace_id": "fake", "span_id": str(position), "start_time_unix_nano": 1,
                        "end_time_unix_nano": 100, "fields": {"duration": "observed"}}
    result = build_execution_evidence(run)
    assert result["scope"]["total_contexts"] == 1 and result["scope"]["copied_context_rows"] == 0
    assert all(node["native_span"] is None for node in result["nodes"])
    assert not result["recorded_timestamp_overlaps"]["pairs"]


def test_otlp_parent_link_execution_and_wait_remain_separate_nonblocking_facts():
    run = _run(1, format_id="otlp")
    _stamp_spans(run, [_span("wall", start=1000, end=4000, kind="operation"),
                       _span("permission", parent="wall", start=1000, end=2000, kind="permission_wait"),
                       _span("execute", parent="wall", start=2000, end=4000, links=("missing",))])
    result = build_execution_evidence(run)
    assert result["coverage"]["relations"]["contains_execution"] == 1
    assert result["coverage"]["relations"]["contains_permission_wait"] == 1
    link, = [edge for edge in result["relations"] if edge["kind"] == "span_link"]
    assert link["resolution"] == "external" and link["to_node_id"] is None
    timings = {node["native_span"]["span_id"]: node["timing"] for node in result["nodes"] if node["native_span"]}
    assert timings["wall"]["duration_ns"] == 3000
    assert timings["permission"]["duration_ns"] == 1000 and timings["execute"]["duration_ns"] == 2000
    assert result["recorded_timestamp_overlaps"]["total_pairs"] == 2
    assert result["parallel_intervals"]["status"] == "unavailable"
    assert result["critical_path"]["status"] == "unavailable"
    assert not any(edge["blocking_prerequisite"] for edge in result["relations"])


def test_span_aliases_do_not_duplicate_the_same_operation():
    run = _run(1, format_id="otlp")
    run.steps[0]["_otel"] = {"trace_id": "trace", "span_id": "one", "fields": {"duration": "observed"}}
    _stamp_spans(run, [_span("one", kind="operation")])
    result = build_execution_evidence(run)
    native = [node for node in result["nodes"] if node["native_span"]]
    assert len(native) == 1 and native[0]["id"] == "step:0"
    assert not any(row["code"] == "span_parent_cycle" for row in result["coverage"]["incomplete_reasons"])


def test_conflicting_spans_and_dropped_evidence_prevent_complete_timing():
    run = _run(1, format_id="otlp")
    span = _span("one", conflict=True)
    span["dropped_links_count"] = 2
    _stamp_spans(run, [span])
    result = build_execution_evidence(run)
    node, = [node for node in result["nodes"] if node["kind"] == "span"]
    assert node["timing"]["evidence"] == "partial"
    assert not result["recorded_timestamp_overlaps"]["pairs"]
    assert {"conflicting_span_identity", "incomplete_relation_capture"} <= set(result["critical_path"]["reason_codes"])


def test_generic_links_and_arbitrary_blocking_claim_never_qualify_prerequisite():
    run = _run(1, format_id="otlp")
    _stamp_spans(run, [_span("one", links=("two",)), _span("two", start=4000, end=5000)])
    run.steps[0]["_execution_evidence"]["relations"] = [{"kind": "waits_for", "blocking_prerequisite": True}]
    result = build_execution_evidence(run)
    assert any(row["code"] == "invalid_sidecar" for row in result["coverage"]["incomplete_reasons"])
    assert not result["coverage"]["relations"].get("span_link")
    assert result["critical_path"]["status"] == "unavailable"


@pytest.mark.parametrize("duration_status", ["estimated", "partial", "unavailable", "unknown"])
def test_unqualified_native_timing_never_enters_overlap_candidates(duration_status):
    run = _run(2)
    for row in run.steps:
        row.update(time_created_ms=1000, time_completed_ms=2000, duration=1)
        row["field_evidence"]["duration"] = _fact(duration_status)
    result = build_execution_evidence(run)
    assert not result["recorded_timestamp_overlaps"]["pairs"]


def test_native_recorded_envelopes_show_timestamp_overlap_without_parallel_claim():
    run = _run(2)
    for row in run.steps:
        row.update(time_created_ms=1000, time_completed_ms=2000, duration=1)
        row["field_evidence"]["duration"] = _fact("derived")
    result = build_execution_evidence(run)
    pair, = result["recorded_timestamp_overlaps"]["pairs"]
    assert pair["duration_ns"] == 1_000_000_000 and pair["clock_qualified"] is False
    assert pair["left_kind"] == pair["right_kind"] == "inclusive_envelope"
    assert result["parallel_intervals"]["status"] == "unavailable"


def test_overlap_sweep_counts_without_quadratic_pair_materialization():
    run = _run(1000)
    for row in run.steps:
        row.update(time_created_ms=1000, time_completed_ms=2000, duration=1)
        row["field_evidence"]["duration"] = _fact("observed")
    result = build_execution_evidence(run, limit=10)
    overlap = result["recorded_timestamp_overlaps"]
    assert overlap["total_pairs"] == 1000 * 999 // 2
    assert overlap["returned_pairs"] == len(overlap["pairs"]) == 100
    assert overlap["truncated"] is True
    assert result["scope"]["total_steps"] == 1000


def test_immutable_index_and_public_projection_are_isolated_and_run_scoped():
    run = _run()
    index = build_execution_index(run)
    with pytest.raises(TypeError):
        index.nodes[0]["label"] = "modified"
    first = build_execution_evidence(run, index=index)
    first["nodes"][0]["source_ref"]["thread_id"] = "modified"
    first["critical_path"]["reason_codes"].clear()
    second = build_execution_evidence(run, index=index)
    assert second["nodes"][0]["source_ref"]["thread_id"] != "modified"
    assert second["critical_path"]["reason_codes"]
    with pytest.raises(ExecutionEvidenceError, match="Invalid execution"):
        build_execution_evidence(_run(), index=index)


@pytest.mark.parametrize("options", [
    {"offset": -1}, {"offset": True}, {"offset": 1.5}, {"limit": 0}, {"limit": 201},
    {"limit": True}, {"focus_position": True}, {"focus_position": -1}, {"focus_position": 4},
])
def test_invalid_options_fail_with_fixed_safe_message(options):
    with pytest.raises(ExecutionEvidenceError, match="^Invalid execution evidence option.$"):
        build_execution_evidence(_run(), **options)


def test_late_full_run_position_is_visible_without_renumbering_or_window_qualification():
    run = _run(2105)
    index = build_execution_index(run)
    result = build_execution_evidence(run, focus_position=2104, limit=100, index=index)
    assert result["window"]["returned_nodes"] == 100 and result["window"]["focus_available"] is True
    assert any(node["id"] == "step:2104" and node["source_ref"]["step_position"] == 2104 for node in result["nodes"])
    assert result["scope"]["total_steps"] == 2105
    assert result["critical_path"] == build_execution_evidence(run, limit=1, index=index)["critical_path"]
    assert all("from_in_window" in edge and "to_in_window" in edge for edge in result["relations"])


def test_index_hard_bound_never_leaves_dangling_context_rows():
    run = _run(10)
    for position, row in enumerate(run.steps):
        row["session_id"] = f"s{position}"
    with patch("agent_trajviz.insight.execution_evidence.MAX_NODES", 5):
        index = build_execution_index(run)
    result = build_execution_evidence(run, index=index)
    assert result["scope"]["index_complete"] is False
    assert result["scope"]["indexed_steps"] == 2
    assert len(result["contexts"]) == 2
    assert "scope_truncated" in result["critical_path"]["reason_codes"]
    assert all(context["source_refs"][0]["step_position"] < 2 for context in result["contexts"])


def test_native_codex_current_fixture_has_one_call_result_edge_per_exact_match():
    path = Path(__file__).parent / "fixtures" / "codex_current" / "root.jsonl"
    run = tv.load(path)
    result = build_execution_evidence(run)
    associations = [edge for edge in result["relations"] if edge["kind"] == "call_result"]
    assert len({(edge["from_node_id"], edge["to_node_id"]) for edge in associations}) == len(associations)
    assert all(edge["action"] == "call_result" for edge in associations)
    assert any(edge["kind"] == "spawns" and edge["resolution"] == "resolved" for edge in result["relations"])


@pytest.mark.parametrize("duplicate", [False, True])
def test_codex_explicit_capture_controls_empty_result_and_ambiguous_reuse(duplicate):
    from agent_trajviz.insight.formats.codex import _convert_codex_to_internal
    from agent_trajviz.insight.parser import parse_steps
    from test_execution_native_evidence import _codex
    raw = _convert_codex_to_internal(_codex("recorded", {}, "", duplicate=duplicate))
    run = tv.Trajectory(format="codex", steps=parse_steps(raw), raw=raw)
    result = build_execution_evidence(run)
    assert sum(edge["kind"] == "call_result" for edge in result["relations"]) == (0 if duplicate else 1)


def test_full_and_lightweight_replay_preserve_graph_and_do_not_read_sources(tmp_path):
    from test_atif_workflow_spawn import _family
    run = _family(tmp_path)
    expected = build_execution_evidence(run)
    for include_raw in (False, True):
        saved = json.loads(json.dumps(run.to_dict(include_raw=include_raw)))
        with patch("builtins.open", side_effect=AssertionError("no source reads")):
            restored = tv.Trajectory.from_dict(saved)
            actual = build_execution_evidence(restored)
        assert actual == expected



def test_orphan_otlp_tool_wrapper_is_not_another_timed_operation():
    run = _run(1, format_id="otlp")
    run.steps[0]["role"] = "assistant"
    run.steps[0]["_otel"] = {"kind": "tool", "trace_id": "trace", "span_id": "one", "fields": {"duration": "observed"},
                             "start_time_unix_nano": 1000, "end_time_unix_nano": 2000}
    call = _call()
    call["metadata"]["_otel"] = {"trace_id": "trace", "span_id": "one", "fields": {"duration": "observed"}}
    call["metadata"]["_execution_evidence"] = execution_evidence(producer="otlp", profile="claude_code_otlp_v1",
                                                                spans=[_span("one", kind="operation")])
    _set_call(run, 0, call)
    result = build_execution_evidence(run)
    native = [node for node in result["nodes"] if node["native_span"]]
    assert len(native) == 1 and native[0]["id"] == "call:0:0"
    step, = [node for node in result["nodes"] if node["kind"] == "step"]
    assert step["timing"]["kind"] == "unknown"
    assert result["recorded_timestamp_overlaps"]["eligible_intervals"] == 1
    assert "missing_positioned_execution_time" not in result["critical_path"]["reason_codes"]


def test_result_groups_do_not_make_complete_operational_time_look_missing():
    run = _run(2)
    run.steps[1].update(time_created_ms=1000, time_completed_ms=2000, duration=1)
    run.steps[1]["field_evidence"]["duration"] = _fact()
    call = _call()
    call.update(time_start=1100, time_end=1500, duration_ms=400)
    call["metadata"]["field_evidence"]["duration"] = _fact()
    _set_call(run, 1, call)
    result = build_execution_evidence(run)
    assert any(node["kind"] == "result" and node["timing"]["kind"] == "unknown" for node in result["nodes"])
    assert "missing_positioned_execution_time" not in result["critical_path"]["reason_codes"]
    assert "inclusive_envelope_only" in result["critical_path"]["reason_codes"]



def test_copied_old_spawn_is_inspectable_but_not_current_branch_owner():
    run = _run(4, format_id="atif")
    for position, row in enumerate(run.steps):
        row["_atif"] = {"document_pointer": "" if position < 3 else "/subagent_trajectories/0",
                        "parent_document_pointer": None if position < 3 else "", "is_copied_context": position == 1}
    run.steps[3].update(session_id="child", parent_session_id="root", is_sub_agent=True)
    for position in (1, 2):
        call = _call("Task", f"launch-{position}")
        call["metadata"]["sessionId"] = "child"
        _set_call(run, position, call)
    result = build_execution_evidence(run)
    launches = [edge for edge in result["relations"] if edge["kind"] == "spawns"]
    assert len(launches) == 2
    assert [edge["participates_in_runtime"] for edge in launches] == [False, True]
    branch, = result["branches"]
    assert branch["launch_resolution"] == "resolved" and branch["launch_ref"]["step_position"] == 2


def test_finite_counter_components_cannot_export_infinite_new_usage_sum():
    run = _run(3)
    run.steps[1]["tokens"]["total"] = run.steps[2]["tokens"]["total"] = 1e308
    result = build_execution_evidence(run)
    assert result["contexts"][0]["recorded_usage"]["tokens"] is None
    assert result["contexts"][0]["recorded_usage"]["status"] == "unavailable"
    assert any(row["code"] == "usage_aggregate_overflow" for row in result["coverage"]["incomplete_reasons"])
    json.dumps(result, allow_nan=False)



def test_invalid_normalized_identity_values_cannot_escape_source_ref_contract():
    run = _run(2, format_id="atif")
    run.steps[1].update(session_id={"untrusted": "x" * 100_000}, agent=["invalid"], index=-1, raw_index=-9,
                        _atif={"document_pointer": "", "trajectory_id": {"invalid": True}, "step_pointer": "/invalid~"})
    result = build_execution_evidence(run)
    node, = [node for node in result["nodes"] if node["id"] == "step:1"]
    ref = node["source_ref"]
    assert ref["step_position"] == 1
    assert ref["session_id"] is None and ref["thread_id"] == "unknown"
    assert ref["workflow_index"] is None and ref["raw_index"] is None and ref["trajectory_id"] is None
    assert "json_pointer" not in ref
    assert len(json.dumps(result)) < 20_000
