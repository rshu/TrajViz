"""Workflow observations retain scope, unknowns and exact source positions."""
from __future__ import annotations

import copy
import json
import os
from unittest.mock import patch

import pytest

import agent_trajviz as tv
import agent_trajviz.insight.workflow_diagnostics as diagnostics
from agent_trajviz.insight.execution_capture import execution_evidence
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.workflow_diagnostics import build_workflow_diagnostics


def tool(name="grep", *, pattern="needle", output="", status="completed", **extra):
    inputs = {"pattern": pattern, "path": "src"} if name == "grep" else {"command": "pytest tests/test_a.py"}
    return {"tool_name": name, "input": inputs, "output": output, "status": status, **extra}


def controlled_workflow_run():
    steps = [{"role": "user" if i in (0, 90) else "assistant", "session_id": "main",
              "text_preview": "First task" if i == 0 else "Second task" if i == 90 else f"Recorded step {i}"}
             for i in range(145)]
    for position in (10, 20, 30):
        steps[position]["tool_calls"] = [tool()]
    for position in (45, 55):
        steps[position]["tool_calls"] = [tool("bash", status="failed", output="Recorded error")]
    steps[70]["tool_calls"] = [{"tool_name": "write", "input": {"path": "src/a.py", "content": "x"}, "output": "", "status": "completed"}]
    steps[71]["tool_calls"] = [tool("bash", output="1 passed in 0.1s")]
    steps[72]["tool_calls"] = [tool("read", output="source")]
    for position in (100, 110):
        steps[position]["tool_calls"] = [tool()]
    return tv.Trajectory.from_steps(steps)


def run_tools(calls, *, format="custom"):
    return tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}] + [
        {"role": "assistant", "tool_calls": [call]} for call in calls], format=format)


def test_long_controlled_fixture_has_two_exact_repeat_observations():
    run = controlled_workflow_run()
    before = copy.deepcopy(run.to_dict(include_raw=True))
    report = build_workflow_diagnostics(run)
    assert report["scope"]["total_source_steps"] == 145
    assert [row["kind"] for row in report["rows"]] == ["repeated_empty_search", "repeated_failed_invocation"]
    assert [row["operation_count"] for row in report["rows"]] == [3, 2]
    assert [ref["step_position"] for ref in report["rows"][0]["source_refs"]] == [10, 20, 30]
    assert all(row["task_id"].startswith("task:") for row in report["rows"])
    assert all(row["cause_status"] == "unknown" and row["review_status"] == "unreviewed" for row in report["rows"])
    assert all("changed_external_state" in row["alternatives"] for row in report["rows"])
    assert run.to_dict(include_raw=True) == before


def test_structural_return_and_text_only_gaps_do_not_assert_intent():
    report = build_workflow_diagnostics(controlled_workflow_run())
    phases = report["phases"]
    assert phases["basis"] == "recorded_tool_structure_v1"
    names = [segment["name"] for segment in phases["segments"]]
    assert {"modify", "verify", "explore", "unknown"}.issubset(names)
    assert all("intent" not in segment for segment in phases["segments"])
    assert report["coverage"]["unknown_steps"] > 0
    assert "unintentional" not in str(phases)


@pytest.mark.parametrize("change", ["missing_output", "hidden_output", "failed_search", "changed_flags", "nonempty_dict"])
def test_unknown_or_different_search_evidence_is_not_counted_as_empty(change):
    calls = [tool(), tool(), tool()]
    if change == "missing_output":
        calls[-1].pop("output")
    elif change == "hidden_output":
        calls[-1]["metadata"] = {"field_evidence": {"tool_outputs": field_evidence("unavailable", basis="hidden")}}
    elif change == "failed_search":
        calls[-1]["status"] = "failed"
    elif change == "changed_flags":
        calls[-1]["input"]["case_sensitive"] = False
    else:
        calls[-1]["output"] = {"error": "No output recorded"}
    assert build_workflow_diagnostics(run_tools(calls))["rows"] == []


def test_known_empty_list_and_structured_result_are_usable():
    report = build_workflow_diagnostics(run_tools([tool(output=[]), tool(output={"matches": []}), tool()]))
    assert report["rows"][0]["operation_count"] == 3


@pytest.mark.parametrize("difference", [
    "output", "input", "workspace", "estimated", "hidden", "redacted", "oversized",
    "no_target", "ambiguous_target", "hidden_metadata", "nested_redaction", "truncated", "directory",
])
def test_matching_file_reads_require_qualified_equal_evidence(difference):
    first = tool("read", input={"filePath": "src/read.py", "limit": 20}, output="recorded file content")
    second = copy.deepcopy(first)
    if difference == "output":
        second["output"] = "changed content"
    elif difference == "input":
        second["input"]["limit"] = 5
    elif difference == "workspace":
        second["metadata"] = {"cwd": "/other"}
    elif difference in {"estimated", "hidden"}:
        second["metadata"] = {"field_evidence": {"tool_outputs": field_evidence(
            "estimated" if difference == "estimated" else "unavailable", basis="controlled",
        )}}
    elif difference == "redacted":
        first["output"] = second["output"] = "<REDACTED>"
    elif difference == "no_target":
        first["input"] = second["input"] = {"limit": 20}
    elif difference == "ambiguous_target":
        first["input"]["path"] = second["input"]["path"] = "src/another.py"
    elif difference == "hidden_metadata":
        first["metadata"] = second["metadata"] = {"visibility": "hidden"}
    elif difference == "nested_redaction":
        first["output"] = second["output"] = {"content": [{"type": "text", "text": "[REDACTED]"}]}
    elif difference == "truncated":
        first["output"] = second["output"] = {"content": "only this prefix", "truncated": True}
    elif difference == "directory":
        first["output"] = second["output"] = "<path>src</path>\n<type>directory</type>\n<entries>file.py</entries>"
    else:
        first["output"] = second["output"] = "a" * (diagnostics.MAX_INPUT_BYTES + 1)
    assert build_workflow_diagnostics(run_tools([first, second]))["rows"] == []


def test_task_context_and_workspace_changes_do_not_merge_operations():
    steps = []
    for sid in ("one", "two"):
        steps += [{"role": "user", "session_id": sid, "text_preview": "Task"}]
        steps += [{"role": "assistant", "session_id": sid, "tool_calls": [tool()]} for _ in range(2)]
    assert build_workflow_diagnostics(tv.Trajectory.from_steps(steps))["rows"] == []
    calls = [tool(), tool(), tool(metadata={"cwd": "/different"})]
    assert build_workflow_diagnostics(run_tools(calls))["rows"] == []


@pytest.mark.parametrize("field", ["cwd", "root"])
def test_recorded_step_workspace_change_prevents_merging(field):
    run = run_tools([tool(), tool(), tool()])
    for position, value in enumerate(("/one", "/one", "/two"), 1):
        run.steps[position][field] = value
    assert build_workflow_diagnostics(run)["rows"] == []


def test_result_verification_state_change_prevents_merging_failed_requests():
    calls = [tool("bash", status="failed", output={"verification_state": {"revision": revision}})
             for revision in ("a" * 40, "b" * 40)]
    assert build_workflow_diagnostics(run_tools(calls))["rows"] == []


def test_mixed_known_evidence_is_derived_and_all_matching_operation_refs_survive():
    run = run_tools([tool(), tool(), tool()])
    for position in (1, 2, 3):
        call = run.steps[position]["tool_calls"][0]
        facts = call["metadata"]["field_evidence"]
        for field in ("tool_inputs", "tool_outputs", "tool_outcomes"):
            facts[field] = field_evidence("derived" if position == 3 else "observed", basis="controlled", source_refs=[
                {"raw_index": position * 2 if field == "tool_inputs" else position * 2 + 1,
                 "json_pointer": "/input" if field == "tool_inputs" else "/result"}])
    row, = build_workflow_diagnostics(run)["rows"]
    assert row["evidence"] == {"inputs": "derived", "outputs": "derived", "outcomes": "derived"}
    assert row["source_ref_count"] == 6 and row["source_refs_truncated"] == 2
    assert [ref["raw_index"] for ref in row["source_refs"]] == [2, 3, 4, 5]
    assert row["source_refs"][0]["json_pointer"] == "/input"
    assert row["source_refs"][1]["json_pointer"] == "/result"
    # Every operation position stays linkable after the reference preview is cut.
    assert row["step_positions"] == [1, 2, 3] and row["step_positions_truncated"] == 0


@pytest.mark.parametrize("status", ["unknown", "unavailable", "estimated", "partial"])
def test_incomplete_or_estimated_field_evidence_cannot_certify_repetition(status):
    run = run_tools([tool(), tool(), tool()])
    for step in run.steps[1:]:
        step["tool_calls"][0]["metadata"]["field_evidence"]["tool_outcomes"] = field_evidence(status, basis="controlled")
    report = build_workflow_diagnostics(run)
    assert report["rows"] == []
    assert report["coverage"]["known_outcomes"] == 0


def test_native_codex_requires_unambiguous_call_result_evidence():
    run = run_tools([tool(), tool(), tool()], format="codex")
    assert build_workflow_diagnostics(run)["rows"] == []
    for position, step in enumerate(run.steps[1:], 1):
        call = step["tool_calls"][0]
        identity, scope = f"call-{position}", step.get("session_id") or "controlled-root"
        call["tool_id"] = identity
        call_ref = {"raw_index": position * 2, "session_id": scope, "call_id": identity}
        result_ref = {**call_ref, "raw_index": position * 2 + 1}
        call["metadata"]["field_evidence"] = {
            field: field_evidence("observed", basis="controlled", source_refs=[ref])
            for field, ref in (("tool_inputs", call_ref), ("tool_outputs", result_ref), ("tool_outcomes", result_ref))
        }
        call["metadata"]["_execution_evidence"] = execution_evidence(producer="codex", profile="codex_native_v1", relations=[
            {"kind": "call_result", "target": {"kind": "call", "id": identity, "scope_id": scope, "raw_index": position * 2},
             "basis": "controlled", "profile": "codex_call_result_v1", "action": "call_result", "status": "observed",
             "source_refs": [call_ref, result_ref], "blocking_prerequisite": False}])
    assert build_workflow_diagnostics(run)["rows"][0]["operation_count"] == 3
    graph = run.view("execution_evidence").data
    assert sum(edge["kind"] == "call_result" for edge in graph["relations"]) == 3

    portable = run.to_dict(include_raw=True)
    relations = portable["steps"][3]["tool_calls"][0]["metadata"]["_execution_evidence"]["relations"]
    relations[0]["target"]["scope_id"] = "foreign-owner"
    reloaded = tv.Trajectory.from_dict(portable)
    report = build_workflow_diagnostics(reloaded)
    assert report["rows"] == [] and report["coverage"]["known_outcomes"] == 2
    assert report["coverage"]["known_outputs"] == 2
    assert sum(edge["kind"] == "call_result" for edge in reloaded.view("execution_evidence").data["relations"]) == 2


def test_native_codex_outcome_receipts_do_not_substitute_for_read_output_receipts():
    read_call = tool("read_file", input={"path": "src/report.py"}, output="Recorded read body")
    run = run_tools([copy.deepcopy(read_call) for _ in range(2)], format="codex")
    for position, step in enumerate(run.steps[1:], 1):
        call = step["tool_calls"][0]
        identity = call["tool_id"] = f"recorded-read-{position}"
        scope = "recorded-context"
        call_ref = {"raw_index": position * 2, "session_id": scope, "call_id": identity}
        result_ref = {**call_ref, "raw_index": position * 2 + 1}
        call["metadata"]["field_evidence"] = {
            field: field_evidence("observed", basis="controlled", source_refs=[reference])
            for field, reference in (("tool_inputs", call_ref), ("tool_outcomes", result_ref), ("tool_outputs", result_ref))
        }
        call["metadata"]["_execution_evidence"] = execution_evidence(producer="codex", profile="codex_native_v1", relations=[
            {"kind": "call_result", "target": {"kind": "call", "id": identity, "scope_id": scope, "raw_index": position * 2},
             "basis": "controlled", "profile": "codex_call_result_v1", "action": "call_result", "status": "observed",
             "source_refs": [call_ref, result_ref], "blocking_prerequisite": False}])

    report = build_workflow_diagnostics(run)
    assert report["rows"][0]["kind"] == "repeated_matching_read"
    assert "Recorded read body" not in json.dumps(report)
    for step in run.steps[1:]:
        tool_outputs = step["tool_calls"][0]["metadata"]["field_evidence"]["tool_outputs"]
        tool_outputs["source_refs"][0]["raw_index"] += 20
    report = build_workflow_diagnostics(run)
    assert not report["rows"]
    assert report["coverage"]["known_outcomes"] == 2 and report["coverage"]["known_outputs"] == 0


def test_different_native_telemetry_traces_do_not_merge():
    run = run_tools([tool(), tool(), tool()], format="otlp")
    for position, trace in enumerate(("a" * 32, "a" * 32, "b" * 32), 1):
        run.steps[position]["_otel"] = {"trace_id": trace}
    assert build_workflow_diagnostics(run)["rows"] == []


@pytest.mark.parametrize("output", [{"matches": [], "files": ["controlled-file"]},
                                   {"matches": [], "error": "Result unavailable"}, {"matches": [], "results": "hidden"}])
def test_conflicting_result_containers_are_not_counted_as_empty(output):
    assert build_workflow_diagnostics(run_tools([tool(output=output) for _ in range(3)]))["rows"] == []


def test_explicit_copied_and_non_model_atif_operations_are_inspectable_but_not_new_work():
    run = run_tools([tool(), tool(), tool(), tool(), tool()], format="atif")
    run.steps[3]["_atif"] = {"document_pointer": "", "is_copied_context": True}
    run.steps[4]["_atif"] = {"document_pointer": "", "llm_call_count": 0}
    run.steps[5]["tool_calls"] = []
    report = build_workflow_diagnostics(run)
    assert report["rows"] == []
    assert report["scope"]["copied_steps_excluded"] == 1
    assert report["scope"]["deterministic_steps_excluded"] == 1
    assert report["coverage"]["tool_calls"] == 2
    assert len(run.steps[3]["tool_calls"]) == 1


def test_foreign_telemetry_metadata_does_not_create_known_source_fields():
    run = run_tools([tool(), tool(), tool()])
    for step in run.steps[1:]:
        call = step["tool_calls"][0]
        call["metadata"].pop("field_evidence")
        call["metadata"]["_otel"] = {"fields": {key: "observed" for key in ("tool_inputs", "tool_outputs", "tool_outcomes")}}
    result = build_workflow_diagnostics(run)
    assert result["rows"] == [] and result["coverage"]["known_inputs"] == 0


@pytest.mark.parametrize("marker", ["Output:", "Final output:"])
def test_native_codex_quoted_failure_header_does_not_create_failed_retry_findings(tmp_path, marker):
    events = [{"type": "session_meta", "payload": {"id": "quoted-header"}}]
    for index in range(3):
        events.extend([
            {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
             "call_id": str(index), "arguments": json.dumps({"cmd": "cat controlled.md"})}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": str(index),
             "output": f"Process exited with code 0\n{marker}\nDocumentation example: Process exited with code 1"}},
        ])
    path = tmp_path / "quoted-header.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    run = tv.load(path)
    report = build_workflow_diagnostics(run)
    assert report["rows"] == []
    assert report["coverage"]["known_outcomes"] == 3
    assert sum(step["error_count"] for step in run.steps) == 0
    assert all(call["status"] == "success" for step in run.steps for call in step["tool_calls"])
    assert tv.Trajectory.from_dict(run.to_dict(include_raw=False)).view("workflow_diagnostics").data == report


_CODEX_HEADER = "Chunk ID: 1a\nWall time: 0.1 seconds\nProcess exited with code 0\nOriginal token count: 0\n{marker}\n"


def codex_search_run(tmp_path, command, outputs):
    events = [{"type": "session_meta", "payload": {"id": "codex-search"}}]
    for index, output in enumerate(outputs):
        events.extend([
            {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
             "call_id": f"search-{index}", "arguments": json.dumps({"cmd": command})}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"search-{index}",
             "output": output}},
        ])
    path = tmp_path / "codex-search.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    return tv.load(path)


@pytest.mark.parametrize(("command", "marker", "newline"), [
    ("rg -n needle src || true", "Output:", "\n"),
    ("grep -rn needle src || true", "Final output:", "\n"),
    ("find src -name '*.needle'", "Output:", "\r\n"),
])
def test_native_codex_search_with_empty_recorded_body_is_an_empty_result(tmp_path, command, marker, newline):
    # The runtime header is metadata; only the command's own output can be empty.
    run = codex_search_run(tmp_path, command, [_CODEX_HEADER.format(marker=marker).replace("\n", newline)] * 3)
    report = build_workflow_diagnostics(run)
    row, = report["rows"]
    assert row["kind"] == "repeated_empty_search" and row["operation_count"] == 3
    assert row["evidence"]["outputs"] == "observed" and row["evidence"]["outcomes"] == "derived"
    assert row["operation_ids"] == ["call:0:0", "call:0:1", "call:0:2"] and row["source_ref_count"] == 6
    assert [(ref["raw_index"], ref["call_id"]) for ref in row["source_refs"]] == [
        (1, "search-0"), (2, "search-0"), (3, "search-1"), (4, "search-1")]
    assert tv.Trajectory.from_dict(run.to_dict(include_raw=False)).view("workflow_diagnostics").data == report


@pytest.mark.parametrize("output", [_CODEX_HEADER.format(marker="Output:") + "src/a.py:1:needle\n",
                                    "Process exited with code 0\n"])
def test_native_codex_search_with_recorded_or_unseparated_body_is_not_empty(tmp_path, output):
    run = codex_search_run(tmp_path, "rg -n needle src || true", [output] * 3)
    assert build_workflow_diagnostics(run)["rows"] == []
    empty = _CODEX_HEADER.format(marker="Output:")
    run = codex_search_run(tmp_path, "rg -n needle src || true", [empty, empty, output, empty, empty])
    assert build_workflow_diagnostics(run)["rows"] == []


def codex_failure_run(tmp_path, tool, workdirs):
    events = [{"type": "session_meta", "payload": {"id": "codex-workdirs"}}]
    command = "pytest -q" if tool == "exec_command" else ["bash", "-lc", "pytest -q"]
    for index, workdir in enumerate(workdirs):
        arguments = {"cmd" if tool == "exec_command" else "command": command, "workdir": workdir}
        events.extend([
            {"type": "response_item", "payload": {"type": "function_call", "name": tool,
             "call_id": f"test-{index}", "arguments": json.dumps(arguments)}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"test-{index}",
             "output": "Process exited with code 1\nOutput:\n1 failed\n"}},
        ])
    path = tmp_path / "codex-workdirs.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    return tv.load(path)


@pytest.mark.parametrize("tool", ["exec_command", "shell"])
def test_native_codex_failures_in_different_recorded_workdirs_do_not_merge(tmp_path, tool):
    run = codex_failure_run(tmp_path, tool, ["/w/packages/a", "/w/packages/b"])
    assert build_workflow_diagnostics(run)["rows"] == []
    run = codex_failure_run(tmp_path, tool, ["/w/packages/a", "/w/packages/a"])
    row, = build_workflow_diagnostics(run)["rows"]
    assert row["kind"] == "repeated_failed_invocation" and row["operation_count"] == 2
    for raw in (True, False):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=raw))
        assert build_workflow_diagnostics(replay)["rows"] == [row]


def test_runtime_header_is_stripped_only_from_native_codex_results():
    assert build_workflow_diagnostics(run_tools([tool(output="Results\nOutput:\n") for _ in range(3)]))["rows"] == []


def test_known_nonempty_or_successful_result_closes_prior_episode():
    calls = [tool(), tool(), tool(output="src/found.py"), tool(), tool()]
    assert build_workflow_diagnostics(run_tools(calls))["rows"] == []
    calls = [tool("bash", status="failed"), tool("bash"), tool("bash", status="failed")]
    assert build_workflow_diagnostics(run_tools(calls))["rows"] == []


def test_duplicate_indices_and_multiple_same_step_calls_have_exact_distinct_ids():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Search"},
        {"role": "assistant", "tool_calls": [tool(), tool(), tool()]}])
    for step in run.steps:
        step["index"] = 7
    row = build_workflow_diagnostics(run)["rows"][0]
    assert row["operation_ids"] == ["call:1:0", "call:1:1", "call:1:2"]
    assert row["step_positions"] == [1] and row["step_positions_truncated"] == 0
    assert all(ref["workflow_index"] is None and ref["step_position"] == 1 for ref in row["source_refs"])
    assert [ref["tool_call_index"] for ref in row["source_refs"]] == [0, 1, 2]


def test_oversized_signature_is_not_compared_as_a_truncated_prefix():
    calls = [tool(), tool(), tool()]
    for call in calls:
        call["input"]["extra"] = "x" * 40_000
    report = build_workflow_diagnostics(run_tools(calls))
    assert report["rows"] == [] and report["coverage"]["signature_limited_calls"] == 3


def test_paging_does_not_change_global_coverage_phases_or_recording():
    run = controlled_workflow_run()
    full = build_workflow_diagnostics(run)
    page = build_workflow_diagnostics(run, offset=1, limit=1)
    assert page["rows"] == full["rows"][1:2]
    assert page["window"]["total"] == 2
    for key in ("scope", "coverage", "phases", "limits"):
        assert page[key] == full[key]
    assert build_workflow_diagnostics(run, limit=1)["window"]["next_offset"] == 1


def test_operation_and_source_previews_keep_exact_full_counts():
    report = build_workflow_diagnostics(run_tools([tool() for _ in range(25)]))
    row, = report["rows"]
    assert row["operation_count"] == row["source_ref_count"] == 25
    assert len(row["operation_ids"]) == 20 and row["operation_ids_truncated"] == 5
    assert len(row["source_refs"]) == 4 and row["source_refs_truncated"] == 21
    assert row["step_positions"] == list(range(1, 21)) and row["step_positions_truncated"] == 5
    phase, = report["phases"]["segments"]
    assert phase["step_count"] == phase["operation_count"] == phase["source_ref_count"] == 25
    assert len(phase["step_positions"]) == 20 and phase["step_positions_truncated"] == 5
    assert phase["source_refs_truncated"] == 21


def test_one_large_tool_group_retains_only_bounded_phase_ref_preview():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [tool() for _ in range(1000)]}])
    report = build_workflow_diagnostics(run)
    phase, = report["phases"]["segments"]
    assert phase["source_ref_count"] == 1000
    assert len(phase["source_refs"]) == 4 and phase["source_refs_truncated"] == 996


@pytest.mark.parametrize(("option", "value", "unindexed_steps", "unindexed_tools"), [
    ("MAX_STEPS", 2, 2, 2), ("MAX_TOOLS", 2, 0, 1)])
def test_analysis_boundaries_report_exact_unindexed_populations(monkeypatch, option, value, unindexed_steps, unindexed_tools):
    monkeypatch.setattr(diagnostics, option, value)
    report = build_workflow_diagnostics(run_tools([tool(), tool(), tool()]))
    assert report["rows"] == []
    assert report["coverage"]["unindexed_steps"] == unindexed_steps
    assert report["coverage"]["unindexed_tool_calls"] == unindexed_tools
    assert report["scope"]["index_complete"] is False
    assert report["coverage"]["tool_calls"] == 3


def test_findings_and_phase_preview_caps_disclose_exact_omissions(monkeypatch):
    monkeypatch.setattr(diagnostics, "MAX_FINDINGS", 1)
    monkeypatch.setattr(diagnostics, "MAX_PHASES", 2)
    report = build_workflow_diagnostics(controlled_workflow_run())
    assert report["coverage"]["repeat_candidates"] == 2
    assert report["scope"]["findings_truncated"] == 1 and report["scope"]["index_complete"] is False
    assert report["window"]["total"] == 1 and len(report["rows"]) == 1
    phases = report["phases"]
    assert phases["returned_segments"] == len(phases["segments"]) == 2
    assert phases["truncated_segments"] == phases["total_segments"] - 2


def test_embedded_native_atif_scopes_with_same_session_id_stay_separate():
    run = run_tools([tool(), tool(), tool(), tool()], format="atif")
    for position, pointer in enumerate(("/subagent_trajectories/0", "/subagent_trajectories/0",
                                        "/subagent_trajectories/1", "/subagent_trajectories/1"), 1):
        run.steps[position]["_atif"] = {"document_pointer": pointer}
    result = build_workflow_diagnostics(run)
    assert result["rows"] == []
    assert len({phase["context_id"] for phase in result["phases"]["segments"]}) == 2


def test_source_deleted_full_light_replay_and_no_execution():
    run = controlled_workflow_run()
    expected = build_workflow_diagnostics(run)
    for raw in (True, False):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=raw))
        with patch("builtins.open", side_effect=AssertionError("No source reads")), \
             patch("subprocess.run", side_effect=AssertionError("No commands")), \
             patch("os.system", side_effect=AssertionError("No commands")):
            assert build_workflow_diagnostics(replay) == expected


@pytest.mark.parametrize(("offset", "limit"), [(-1, 10), (True, 10), (0, 0), (0, 201), (0, True), ("0", 1)])
def test_invalid_windows_have_fixed_safe_errors(offset, limit):
    with pytest.raises(ValueError, match="Invalid workflow diagnostics"):
        build_workflow_diagnostics(run_tools([]), offset=offset, limit=limit)


@pytest.mark.parametrize("number", [1, 2])
def test_approved_real_opencode_offline_replay_preserves_accounting(number):
    selected = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not selected:
        pytest.skip("Explicit approved real-session opt-in")
    run = tv.load(selected)
    before = run.view("session_tasks").data
    result = build_workflow_diagnostics(run)
    assert result["scope"]["total_source_steps"] == (204 if number == 1 else 104)
    assert all(row["cause_status"] == "unknown" for row in result["rows"])
    assert run.view("session_tasks").data == before
