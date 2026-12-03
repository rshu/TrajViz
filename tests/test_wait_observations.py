"""Wait requests and returns stay source-backed, scoped and nonblocking."""
from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.execution_evidence import _freeze, _plain, build_execution_index
from agent_trajviz.insight.formats.codex import _convert_codex_to_internal
from agent_trajviz.insight.parser import parse_steps
from agent_trajviz.insight import wait_observations as waits
from test_execution_native_evidence import _codex, _otlp


def _native(name="multi_agent_v1.wait_agent", arguments=None, output=None, **options):
    rows = _codex(name, arguments if arguments is not None else {"targets": ["a", "b"]}, output, **options)
    return tv.Trajectory.from_steps(parse_steps(_convert_codex_to_internal(rows)), format="codex")


def _inspect(run):
    return waits.build_wait_observations(run._execution_index)


def _project(index):
    return {key: _plain(getattr(index, key)) for key in ("scope", "observations", "coverage", "recorded_categories", "findings")}


def _call(*, name="wait_agent", call_id="native-call", duration=..., **fields):
    result = {"tool_name": name, "tool_id": call_id, "input": {}, "output": "Recorded update; worker-a completed.", **fields}
    if duration is not ...:
        result["duration_ms"] = duration
    return result


@pytest.mark.parametrize("status", ["completed", "errored", "interrupted", "shutdown", "not_found"])
def test_native_target_wait_keeps_requested_and_actual_terminal_populations_separate(status):
    native_status = {status: "recorded payload"} if status in {"completed", "errored"} else status
    run = _native(output={"status": {"a": native_status}, "timed_out": False})
    index = _inspect(run)
    row, = index.observations
    assert row["kind"] == "target_wait" and row["join_semantics"] == "unknown"
    assert [target["native_identity"] for target in row["requested_targets"]] == ["a", "b"]
    terminal, = row["observed_terminals"]
    assert terminal["native_identity"] == "a" and terminal["status"] == status
    assert row["observed_terminal_count"] == 1 and row["requested_target_count"] == 2
    assert row["result_status"] == "observed" and row["outcome"] == "terminal_observed"
    assert [ref["raw_index"] for ref in row["request_refs"]] == [2]
    assert [ref["raw_index"] for ref in row["result_refs"]] == [3]
    assert terminal["resolution"] == "missing" and terminal["child_capture_status"] == "missing"
    assert row["source_ref"]["step_position"] == 1
    assert row["attempt_id"] is None and row["blocked_ns"] is None and row["blocked_status"] == "unavailable"
    assert index.owner_ref() is run
    assert index.coverage["terminal_observations"] == 1 and index.coverage["missing_child_captures"] == 2


def test_target_timeout_does_not_promote_stale_status_values_to_terminal_results():
    row, = _inspect(_native(output={"status": {"a": {"completed": "old"}}, "timed_out": True})).observations
    assert row["kind"] == "target_wait" and row["outcome"] == "timed_out"
    assert row["observed_terminal_count"] == 0 and row["observed_terminals"] == ()
    assert row["result_status"] == "observed" and row["result_refs"][0]["raw_index"] == 3


@pytest.mark.parametrize("timed_out,outcome", [(False, "update_available"), (True, "timed_out")])
def test_mailbox_result_never_recovers_a_target_or_success_from_returned_prose(timed_out, outcome):
    run = _native("wait_agent", {"timeout_ms": 30_000}, {"message": "a completed; b has an update", "timed_out": timed_out})
    index = _inspect(run)
    row, = index.observations
    assert row["kind"] == "mailbox_wait" and row["join_semantics"] == "mailbox" and row["outcome"] == outcome
    assert row["requested_target_count"] == row["observed_terminal_count"] == 0
    assert row["result_status"] == "observed" and row["result_refs"][0]["raw_index"] == 3
    assert "a completed" not in json.dumps(_project(index))
    assert index.coverage["timeouts"] == int(timed_out)
    assert index.coverage["mailbox_updates"] == int(not timed_out)


@pytest.mark.parametrize("output", ["a completed successfully", {"status": {"a": "running"}, "timed_out": False}])
def test_unknown_return_status_stays_unknown_even_with_an_exact_call_result(output):
    row, = _inspect(_native(output=output)).observations
    assert row["kind"] == "target_wait" and row["result_status"] == "observed"
    assert row["outcome"] == "unknown" and row["observed_terminal_count"] == 0
    assert "terminal_status_not_recorded" in row["reason_codes"]


def test_missing_result_retains_the_request_without_inventing_a_timeout_or_completion():
    row, = _inspect(_native(output_present=False)).observations
    assert row["requested_target_count"] == 2 and row["result_status"] == "missing"
    assert row["outcome"] == "unknown" and not row["result_refs"]
    assert "wait_result_missing" in row["reason_codes"]


def test_duplicate_native_call_cannot_recover_result_or_target_semantics_from_name():
    row, = _inspect(_native(output={"status": {"a": "shutdown"}, "timed_out": False}, duplicate=True)).observations
    assert row["kind"] == "other_wait" and row["outcome"] == "unknown"
    assert row["observed_terminal_count"] == row["requested_target_count"] == 0
    assert "unqualified_wait_profile" in row["reason_codes"]


@pytest.mark.parametrize("name,args,output", [
    ("multi_agent_v1.close_agent", {"target": "a"}, {"previous_status": {"completed": "old"}}),
    ("multi_agent_v1.resume_agent", {"id": "a"}, {"status": "running"}),
    ("multi_agent_v1.send_input", {"target": "a", "message": "inert"}, {"submission_id": "saved"}),
])
def test_close_resume_and_submission_do_not_create_wait_or_completion_rows(name, args, output):
    index = _inspect(_native(name, args, output))
    assert not index.observations and index.coverage["wait_requests"] == 0
    assert index.recorded_categories["wait_call_envelope"]["value"] is None


def test_unqualified_named_call_is_inspectable_but_has_no_native_wait_semantics():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(duration=2)]}])
    row, = _inspect(run).observations
    assert row["kind"] == "other_wait" and row["outcome"] == "unknown"
    assert row["result_status"] == "observed" and row["call_elapsed_ns"] == 2_000_000
    assert row["timing_kind"] == "inclusive_envelope" and row["blocked_ns"] is None
    assert row["requested_targets"] == row["observed_terminals"] == ()


@pytest.mark.parametrize("duration,expected", [(0, 0), (0.0007, 700), (..., None)])
def test_known_zero_and_submillisecond_envelopes_differ_from_missing_timing(duration, expected):
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(duration=duration)]}])
    index = _inspect(run)
    row, = index.observations
    assert row["call_elapsed_ns"] == expected and row["blocked_ns"] is None
    quantity = index.recorded_categories["wait_call_envelope"]
    assert quantity["value"] == expected and quantity["population"]["known"] == int(expected is not None)
    assert index.coverage["missing_timings"] == int(expected is None)


@pytest.mark.parametrize("evidence", ["estimated", "partial", "unknown", "unavailable"])
def test_estimated_or_unknown_envelope_values_are_retained_but_not_source_qualified(evidence):
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(duration=5)]}])
    execution = build_execution_index(run)
    nodes = _plain(execution.nodes)
    call = next(node for node in nodes if node["kind"] == "tool_call")
    call["timing"]["evidence"] = evidence
    index = waits.build_wait_observations(replace(execution, nodes=_freeze(nodes)))
    row, = index.observations
    assert row["timing"]["duration_ns"] == 5_000_000 and row["call_elapsed_ns"] is None
    assert index.recorded_categories["wait_call_envelope"]["value"] is None


def test_copied_wait_is_visible_but_excluded_from_runtime_counts_and_cumulative_time():
    run = tv.Trajectory.from_steps([{"role": "assistant", "_atif": {"is_copied_context": True}, "tool_calls": [_call(duration=5)]}], format="atif")
    index = _inspect(run)
    row, = index.observations
    assert not row["participates_in_runtime"] and row["call_elapsed_ns"] == 5_000_000
    assert index.coverage["copied_excluded"] == 1 and index.coverage["wait_requests"] == 0
    assert index.recorded_categories["wait_call_envelope"]["value"] is None


def test_two_same_scope_call_ids_are_kept_separate_and_marked_ambiguous():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(duration=1), _call(duration=2)]}])
    index = _inspect(run)
    rows = index.observations
    assert len(rows) == 2 and len({row["id"] for row in rows}) == 2
    assert all(row["result_status"] == "ambiguous" and row["outcome"] == "unknown" for row in rows)
    assert all("ambiguous_call_identity" in row["reason_codes"] for row in rows)
    assert index.recorded_categories["wait_call_envelope"]["value"] is None
    assert index.recorded_categories["wait_call_envelope"]["population"]["missing"] == 2


def test_ambiguous_call_aliases_do_not_double_count_other_known_wait_envelopes():
    calls = [_call(duration=1), _call(duration=2), _call(call_id="separate", duration=3)]
    index = _inspect(tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": calls}]))
    assert [row["call_elapsed_ns"] for row in index.observations] == [1_000_000, 2_000_000, 3_000_000]
    quantity = index.recorded_categories["wait_call_envelope"]
    assert quantity["value"] == 3_000_000 and quantity["status"] == "partial"
    assert quantity["population"]["eligible"] == 3 and quantity["population"]["known"] == 1


def test_same_native_call_id_in_distinct_contexts_is_not_a_duplicate():
    run = tv.Trajectory.from_steps([{"role": "assistant", "session_id": sid, "tool_calls": [_call(duration=1)]} for sid in ("root", "other")])
    rows = _inspect(run).observations
    assert len(rows) == 2 and rows[0]["owner_context_id"] != rows[1]["owner_context_id"]
    assert not any("ambiguous_call_identity" in row["reason_codes"] for row in rows)


def test_otlp_permission_and_execution_are_distinct_cumulative_categories_not_added_wall_time(tmp_path):
    path = tmp_path / "captured-intervals.json"
    path.write_text(json.dumps(_otlp()), encoding="utf-8")
    run = tv.load(path, format="otlp")
    index = _inspect(run)
    permission, = index.observations
    assert permission["kind"] == permission["timing_kind"] == "permission_wait"
    assert permission["call_elapsed_ns"] == 700 and permission["blocked_ns"] is None
    assert permission["outcome"] == "unknown" and permission["result_status"] == "unknown"
    assert index.recorded_categories["permission_wait"]["value"] == 700
    assert index.recorded_categories["execution"]["value"] == 700
    assert index.recorded_categories["wait_call_envelope"]["value"] is None
    assert all(q["clock_comparability"] == "unknown" and q["additive_scope"] == "cumulative_per_captured_operation"
               for q in index.recorded_categories.values())
    assert any(row["code"] == "incomplete_source_capture" for row in index.findings)


@pytest.mark.parametrize("fixture,permission,execution", [("otlp", 2_000_000_000, 7_000_000_000),
    ("otlp_claude_2_1_310", 5_333_291, 775_868_792)])
def test_existing_controlled_otlp_recordings_keep_exact_native_nanoseconds(fixture, permission, execution):
    run = tv.load(Path(__file__).parent / "fixtures" / fixture, format="otlp")
    index = _inspect(run)
    assert index.recorded_categories["permission_wait"]["value"] == permission
    assert index.recorded_categories["execution"]["value"] == execution
    assert all(row["blocked_ns"] is None for row in index.observations)


def test_late_exact_position_survives_duplicate_workflow_indexes_and_child_capture_resolution():
    native = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    prefix = [{"role": "assistant", "session_id": "native-parent", "text_preview": f"Recorded {i}"} for i in range(125)]
    child = {"role": "assistant", "session_id": "a", "parent_session_id": "native-parent", "is_sub_agent": True}
    run = tv.Trajectory.from_steps([*prefix, native.steps[1], child], format="codex")
    for step in run.steps:
        step["index"] = 7
    index = _inspect(run)
    row, = index.observations
    assert row["source_ref"]["step_position"] == 125 and row["source_ref"]["workflow_index"] is None
    assert row["source_ref"]["raw_index"] == 2  # Native location remains distinct from Workflow position.
    a, b = row["requested_targets"]
    assert a["resolution"] == "resolved" and a["child_capture_status"] == "captured"
    assert a["capture_refs"][0]["step_position"] == 126
    assert b["resolution"] == "missing" and b["child_capture_status"] == "missing"
    assert index.scope["total_source_steps"] == 127


def test_ambiguous_native_target_is_not_resolved_by_closeness_or_basename():
    native = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    children = [{"role": "assistant", "session_id": "a", "thread_id": thread, "parent_session_id": "native-parent", "is_sub_agent": True}
                for thread in ("first", "second")]
    row, = _inspect(tv.Trajectory.from_steps([*native.steps, *children], format="codex")).observations
    target = row["requested_targets"][0]
    assert target["resolution"] == "ambiguous" and target["context_id"] is None
    assert target["child_capture_status"] == "ambiguous" and not target["capture_refs"]
    assert row["observed_terminals"][0]["status"] == "shutdown"


def test_bounded_target_preview_keeps_full_counts_and_never_truncates_native_identity(monkeypatch):
    monkeypatch.setattr(waits, "MAX_TARGETS", 2)
    targets = ["source-target-" + str(i) + "x" * 200 for i in range(5)]
    run = _native(arguments={"targets": targets}, output={"status": {target: "shutdown" for target in targets}, "timed_out": False})
    index = _inspect(run)
    row, = index.observations
    assert row["requested_target_count"] == row["observed_terminal_count"] == 5
    assert len(row["requested_targets"]) == len(row["observed_terminals"]) == 2
    assert row["requested_targets"][0]["native_identity"] == targets[0]
    assert row["truncated"]["requested_targets"] == row["truncated"]["observed_terminals"] == 3
    assert index.coverage["terminal_observations"] == 5 and index.coverage["preview_omissions"] == 6
    assert index.scope["index_complete"] is True


def test_whole_row_bound_discloses_omissions_without_changing_full_category_sum(monkeypatch):
    monkeypatch.setattr(waits, "MAX_OBSERVATIONS", 1)
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(call_id="a", duration=1), _call(call_id="b", duration=2)]}])
    index = _inspect(run)
    assert len(index.observations) == 1 and not index.scope["index_complete"]
    assert index.coverage["dropped_facts"] == 1
    assert index.recorded_categories["wait_call_envelope"]["value"] == 3_000_000


def test_reference_preview_bound_is_disclosed_while_request_and_return_remain_distinct(monkeypatch):
    monkeypatch.setattr(waits, "MAX_REFS", 1)
    run = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    row, = _inspect(run).observations
    assert row["request_refs"][0]["raw_index"] == 2 and row["result_refs"][0]["raw_index"] == 3
    assert len(row["observed_terminals"][0]["source_refs"]) == 1
    assert row["truncated"]["source_refs"] == 1 and "source_refs_truncated" in row["reason_codes"]


def test_exact_duplicate_observations_are_suppressed_and_conflicting_terminals_remain_explicit():
    run = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    execution = build_execution_index(run)
    facts = _plain(execution.relations)
    terminal = next(edge for edge in facts if edge["kind"] == "completion_observed")
    repeated = {**terminal, "id": "duplicate-source-fact"}
    conflict = {**terminal, "id": "conflicting-source-fact", "status": "interrupted"}
    index = waits.build_wait_observations(replace(execution, relations=_freeze([*facts, repeated, conflict])))
    row, = index.observations
    assert row["observed_terminal_count"] == 2 and row["outcome"] == "unknown"
    assert {item["status"] for item in row["observed_terminals"]} == {"shutdown", "interrupted"}
    assert index.coverage["duplicate_observations"] == 1
    assert "conflicting_terminal_statuses" in row["reason_codes"]


def test_native_loaded_full_and_light_source_deleted_replay_is_identical_without_io(tmp_path):
    source = tmp_path / "recorded-wait.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in _codex("multi_agent_v1.wait_agent", {"targets": ["a", "b"]},
        {"status": {"a": {"completed": None}}, "timed_out": False})), encoding="utf-8")
    run = tv.load(source)
    baseline = _project(_inspect(run))
    snapshots = [json.loads(json.dumps(run.to_dict(include_raw=raw))) for raw in (False, True)]
    source.unlink()
    def no_io(*args, **kwargs):
        raise AssertionError("Wait inspection must not read sources or execute recorded actions")
    for snapshot in snapshots:
        with patch("builtins.open", no_io), patch("os.open", no_io), patch("subprocess.run", no_io), patch("subprocess.Popen", no_io):
            restored = tv.Trajectory.from_dict(snapshot)
            assert _project(_inspect(restored)) == baseline


def test_extractor_uses_only_immutable_execution_snapshot_not_mutable_steps():
    run = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    execution = build_execution_index(run)
    before = _project(waits.build_wait_observations(execution))
    run.steps.clear()
    assert _project(waits.build_wait_observations(execution)) == before
    index = waits.build_wait_observations(execution)
    with pytest.raises(TypeError):
        index.observations[0]["outcome"] = "completed"
    with pytest.raises(TypeError):
        index.coverage["wait_requests"] = 99


def test_invalid_index_is_rejected_without_echoing_supplied_data():
    with pytest.raises(waits.WaitObservationsError) as caught:
        waits.build_wait_observations({"private": "not an execution index"})
    assert caught.value.code == "invalid_execution_index" and "private" not in str(caught.value)
