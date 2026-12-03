"""Recorded verification facts remain distinct from revision/outcome claims."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.presenters.repository_evidence import _test_row
from agent_trajviz.insight.verification_lineage import build_verification_lineage


def _call(*, state=None, typed=None, output="1 passed in 0.1s", code=0, input_state=None, **extra):
    metadata = {"exit_code": code}
    if state is not None:
        metadata["verification_state"] = state
    if typed is not None:
        metadata["verification_tests"] = typed
    inputs = {"command": "python -m pytest tests/test_lineage.py -q"}
    if input_state is not None:
        inputs["verification_state"] = input_state
    return {"tool_name": "bash", "tool_id": "recorded-call", "input": inputs,
            "output": output, "status": "completed", "metadata": metadata, **extra}


# Helper for root's view/presenter E2E. It is controlled data, not an agent run.
def controlled_verification_run():
    steps = [{"index": i, "role": "user" if i == 0 else "assistant",
              "text_preview": "Review recorded verification" if i == 0 else f"Recorded step {i}",
              "session_id": "controlled-verification"} for i in range(145)]
    cases = {
        10: _call(),
        40: _call(state={"revision": "b" * 40, "cwd": "/controlled", "dirty": True}),
        80: _call(state={"revision": "c" * 40, "cwd": "/controlled"}),
        120: _call(state={"revision": "a" * 40, "dirty": False, "cwd": "/controlled/workspace"},
                      typed={"complete": True, "results": [{"test_id": "tests/test_lineage.py::test_saved", "status": "passed"}]}),
        140: _call(input_state={"revision": "d" * 40, "cwd": "/controlled", "dirty": False},
                      state={"revision": "e" * 40, "cwd": "/controlled", "dirty": False}),
    }
    for position, call in cases.items():
        steps[position]["tool_calls"] = [call]
    return tv.Trajectory.from_steps(steps, format="opencode")


def run_call(call, **extra):
    return tv.Trajectory.from_steps([{"index": 7, "role": "assistant", "tool_calls": [call], **extra}])


def row(call):
    return build_verification_lineage(run_call(call))["rows"][0]


def test_controlled_long_run_has_exact_positions_and_no_official_outcome():
    run = controlled_verification_run()
    before = copy.deepcopy(run.to_dict(include_raw=True))
    result = build_verification_lineage(run)
    assert result["scope"]["total_source_steps"] == 145
    assert [r["source_ref"]["step_position"] for r in result["rows"]] == [10, 40, 80, 120, 140]
    assert result["coverage"]["revision_bound_runs"] == 1
    assert result["coverage"]["unknown_revision_runs"] == 4
    assert result["rows"][3]["revision_binding"]["revision"] == "a" * 40
    assert all(r["process"]["status"] == "zero_exit" for r in result["rows"])
    assert all(r["official_result"]["status"] == "not_established" for r in result["rows"])
    assert all(r["independent_artifact"]["status"] == "not_supplied" for r in result["rows"])
    assert run.to_dict(include_raw=True) == before


@pytest.mark.parametrize(("code", "process", "output", "summary"), [
    (0, "zero_exit", "", "unknown"), (1, "nonzero_exit", "1 passed in 0.1s", "reported"),
    (True, "unknown", "no tests ran in 0.1s", "reported"),
    (None, "unknown", "1 failed in 0.1s", "reported"),
])
def test_process_exit_and_runner_summary_are_separate(code, process, output, summary):
    value = row(_call(code=code, output=output))
    assert value["process"]["status"] == process
    assert value["summary"]["status"] == summary
    assert value["revision_binding"]["status"] == "unavailable"


@pytest.mark.parametrize(("state", "expected"), [
    ({"revision": "a", "dirty": False}, "recorded_clean_revision"),
    ({"revision": "a", "workspace_dirty": False}, "recorded_clean_revision"),
    ({"revision": "a", "worktree_clean": True}, "recorded_clean_revision"),
    ({"revision": "a", "dirty": True}, "unavailable"),
    ({"revision": "a"}, "unavailable"),
    ({"dirty": False}, "unavailable"),
    ({"revision": "a", "dirty": False, "worktree_clean": False}, "conflicting"),
    ({"revision": "a", "dirty": "false"}, "unavailable"),
    ({"revision": "a", "dirty": False, "artifact_hashes": {"path": "recorded-hash"}}, "recorded_clean_revision"),
])
def test_revision_binding_requires_a_compatible_explicit_clean_state(state, expected):
    state = {**state, "revision": "a" * 40, "cwd": "/controlled"} if expected == "recorded_clean_revision" else state
    value = row(_call(state=state))
    assert value["revision_binding"]["status"] == expected
    assert value["independent_artifact"]["status"] == "not_supplied"


def test_conflicting_call_and_result_state_is_not_merged_into_a_revision():
    value = row(_call(input_state={"revision": "a", "dirty": False}, state={"revision": "b", "dirty": False}))
    assert value["verification_state"]["status"] == "conflicting"
    assert value["verification_state"]["conflicts"]
    assert value["revision_binding"] == {"status": "conflicting", "revision": None,
        "basis": "unavailable", "reason_codes": ["verification_state_conflicting"]}


@pytest.mark.parametrize("revision", ["HEAD", "main", "abcdef0", "a" * 39, "a" * 41])
def test_revision_aliases_and_abbreviations_remain_recorded_but_unbound(revision):
    value = row(_call(state={"revision": revision, "cwd": "/controlled", "dirty": False}))
    assert value["verification_state"]["status"] == "recorded"
    assert value["revision_binding"]["reason_codes"] == ["revision_not_exact_object_id"]


def test_exact_revision_without_workspace_identity_stays_unbound():
    value = row(_call(state={"revision": "a" * 40, "dirty": False}))
    assert value["revision_binding"]["reason_codes"] == ["workspace_identity_missing"]


def test_state_records_keep_call_and_result_source_refs_separate():
    call = _call(input_state={"revision": "a" * 40, "cwd": "/controlled", "dirty": False},
                 state={"revision": "b" * 40, "cwd": "/controlled", "dirty": False})
    call["metadata"]["field_evidence"] = {
        "tool_inputs": field_evidence("observed", basis="controlled_input", source_refs=[{"raw_index": 10}]),
        "tool_outputs": field_evidence("observed", basis="controlled_output", source_refs=[{"raw_index": 20}]),
    }
    state = row(call)["verification_state"]
    assert state["status"] == "conflicting"
    assert {record["source"] for record in state["records"]} == {"call", "result"}
    for record in state["records"] + state["conflicts"]:
        from_call = record["source"] == "call"
        assert [ref["raw_index"] for ref in record["source_refs"]] == ([10] if from_call else [20])
        assert record["fields"]["revision"] == ("a" if from_call else "b") * 40


def test_result_metadata_does_not_disguise_itself_as_call_input():
    report = row(_call(state={"revision": "a" * 40, "cwd": "/controlled", "dirty": False}))
    assert [record["source"] for record in report["verification_state"]["records"]] == ["result"]
    assert report["revision_binding"]["status"] == "recorded_clean_revision"


def test_native_codex_ambiguous_result_is_not_promoted_to_exact_verification(tmp_path):
    rows = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    for _ in range(2):
        rows.append({"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
            "call_id": "duplicate", "arguments": json.dumps({"cmd": "pytest tests/test_lineage.py"})}})
    rows.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "duplicate",
        "output": "Process exited with code 0\nFinal output:\n1 passed in 0.1s"}})
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in rows))
    result = build_verification_lineage(tv.load(path))
    assert result["rows"]
    assert all(value["result_source_ref"] is None for value in result["rows"])
    assert all(value["summary"]["status"] == "unknown" for value in result["rows"])


# from_steps pads a missing tool status to "completed" while recording that no
# outcome was observed, so the padding is never reported as a recorded status.
def test_padded_placeholder_status_is_not_recorded_status():
    padded = _call(code=None, output="")
    del padded["status"]
    assert run_call(padded).steps[0]["tool_calls"][0]["status"] == "completed"
    value = row(padded)
    assert value["process"]["recorded_status"] is None
    assert "Recorded tool status" not in _test_row(value)[1]
    recorded = row(_call(code=None, output="", status="error"))
    assert recorded["process"]["recorded_status"] == "error"
    assert "Recorded tool status: error" in _test_row(recorded)[1]
    # An exit code is the process fact shown; the tool status stays in the data.
    exited = row(_call(code=1, output="", status="error"))
    assert exited["process"]["recorded_status"] == "error"
    assert "Recorded tool status" not in _test_row(exited)[1]


def _unstamped(call):
    exported = run_call(call).to_dict()
    for tool in exported["steps"][0]["tool_calls"]:
        tool["metadata"].pop("field_evidence", None)
    return tv.Trajectory.from_dict(exported)


def test_unstamped_or_unlinked_status_is_reported_only_when_recorded(tmp_path):
    snapshot = build_verification_lineage(_unstamped(_call(code=None, status="error")))["rows"][0]
    assert snapshot["process"]["recorded_status"] == "error"
    placeholder = _call(code=None, status="unknown")
    placeholder["metadata"]["_outcome_observed"] = False
    snapshot = build_verification_lineage(_unstamped(placeholder))["rows"][0]
    assert snapshot["process"]["recorded_status"] is None
    # A Codex result without an exact call link may carry another call's status.
    rows = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    for _ in range(2):
        rows.append({"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
            "call_id": "duplicate", "arguments": json.dumps({"cmd": "pytest tests/test_lineage.py"})}})
    rows.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "duplicate",
        "output": "Process exited with code 1\nFinal output:\n1 failed in 0.1s"}})
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in rows), encoding="utf-8")
    result = build_verification_lineage(tv.load(path))
    assert [value["linkage"] for value in result["rows"]] == ["missing_exact_native_result"]
    assert result["rows"][0]["process"]["recorded_status"] is None


def test_typed_results_can_report_zero_execution_without_a_process_exit():
    typed = {"complete": True, "results": [{"test_id": "case", "status": "not_run"}]}
    value = row(_call(typed=typed, code=None, output=""))
    assert value["typed_tests"]["status"] == "recorded"
    assert value["summary"]["runner"] == "explicit_test_records"
    assert value["summary"]["counts"]["executed"] == 0
    assert value["process"]["status"] == "unknown"


def test_typed_summary_conflicts_do_not_invent_counts_or_success():
    typed = {"complete": True, "results": [{"test_id": "case", "status": "failed"}]}
    value = row(_call(typed=typed))
    assert value["summary"]["status"] == "unknown"
    assert value["summary"]["reason"] == "conflicting_summary_and_tests"
    assert value["typed_tests"]["results"] == typed["results"]


def test_conflicting_typed_records_are_retained_as_bounded_conflicts():
    call = _call(typed={"complete": True, "results": [{"test_id": "case", "status": "failed"}]})
    call["input"]["verification_tests"] = {"complete": True, "results": [{"test_id": "case", "status": "passed"}]}
    value = row(call)
    assert value["typed_tests"]["status"] == "unknown"
    assert value["typed_tests"]["conflicts"]
    assert value["summary"]["status"] == "unknown"


def test_missing_or_hidden_result_has_no_result_ref_or_revision_binding():
    call = _call(state={"revision": "a", "dirty": False})
    call["output"] = None
    call["status"] = "running"
    value = row(call)
    assert value["result_source_ref"] is None
    assert value["revision_binding"]["status"] == "unavailable"
    call = _call()
    call["metadata"]["field_evidence"] = {"tool_outputs": field_evidence("unavailable", basis="source_hidden")}
    assert row(call)["result_source_ref"] is None


def test_duplicate_indices_and_reused_native_ids_remain_distinct_canonical_operations():
    run = tv.Trajectory.from_steps([{"index": 7, "role": "assistant", "tool_calls": [_call()]},
                                   {"index": 7, "role": "assistant", "tool_calls": [_call()]}])
    for step in run.steps:
        step["index"] = 7
    rows = build_verification_lineage(run)["rows"]
    assert len({r["id"] for r in rows}) == 2
    assert [r["source_ref"]["step_position"] for r in rows] == [0, 1]
    assert all(r["source_ref"]["workflow_index"] is None for r in rows)


def test_full_light_replay_preserves_state_tests_and_provenance_without_source_reads():
    run = controlled_verification_run()
    expected = build_verification_lineage(run)
    for raw in (False, True):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=raw))
        with patch("builtins.open", side_effect=AssertionError("No source reads")), \
             patch("os.system", side_effect=AssertionError("No commands")), \
             patch("subprocess.run", side_effect=AssertionError("No subprocesses")):
            assert build_verification_lineage(replay) == expected


def test_typed_result_preview_and_row_limits_are_explicit(monkeypatch):
    import agent_trajviz.insight.verification_lineage as module
    monkeypatch.setattr(module, "MAX_TESTS", 2)
    monkeypatch.setattr(module, "MAX_ROWS", 2)
    typed = {"complete": True, "results": [{"test_id": f"case-{i}", "status": "passed"} for i in range(3)]}
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [_call(typed=typed, output="")]}] * 3)
    result = build_verification_lineage(run)
    assert result["scope"]["rows_truncated"] == 1 and result["coverage"]["test_runs"] == 3
    assert result["rows"][0]["typed_tests"]["truncated_results"] == 1
    assert result["rows"][0]["summary"]["counts"]["passed"] == 3


@pytest.mark.skipif(os.environ.get("TRAJVIZ_REAL_SESSION_TESTS") != "1", reason="Explicit real-session opt-in")
@pytest.mark.parametrize("name", ["opencode-run-1.json", "opencode-run-2.json"])
def test_real_opencode_does_not_infer_tested_revisions_from_commands_or_success(name):
    path = Path("/Users/rshu/Desktop") / name
    if not path.is_file():
        pytest.skip("Approved real fixture unavailable")
    result = build_verification_lineage(tv.load(path))
    assert result["coverage"]["test_runs"] > 0
    assert result["coverage"]["revision_bound_runs"] == 0
    assert all(row["revision_binding"]["revision"] is None for row in result["rows"])
    assert all(row["official_result"]["status"] == "not_established" for row in result["rows"])
