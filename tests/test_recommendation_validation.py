"""Reviewed finding/check associations remain pinned, inert recorded facts."""
from __future__ import annotations

import copy
import json
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import recommendation_validation as validation
from agent_trajviz.insight import workflow_diagnostics
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.presenters.recommendations import render_recommendations
from agent_trajviz.insight.recommendations import build_diagnostic_recommendations
from agent_trajviz.insight.verification_lineage import build_verification_lineage
from agent_trajviz.insight.workflow_diagnostics import _build_workflow_diagnostics_index
from tests.test_workflow_diagnostics import controlled_workflow_run, tool


def receipt(run, *, check_position=71, finding_number=1):
    diagnostics = _build_workflow_diagnostics_index(run)
    check = next(row for row in build_verification_lineage(run)["rows"]
                 if row["source_ref"]["step_position"] == check_position)
    return {"type": "agent-trajviz-recommendation-validation-links", "schema_version": 1,
            "source": {"snapshot_sha256": diagnostics["scope"]["snapshot_sha256"], "step_count": len(run.steps)},
            "links": [{"finding_id": diagnostics["rows"][finding_number]["id"], "verification_id": check["id"]}]}


def test_long_recording_resolves_exact_defensive_check_facts_without_effect_claims():
    run = controlled_workflow_run()
    source = copy.deepcopy(run.to_dict(include_raw=True))
    value = receipt(run)
    before = copy.deepcopy(value)
    result = validation.validate_recommendation_links(run, value)
    link, = result["links"]
    assert result["source"] == value["source"] and result["schema_version"] == 1
    assert link["association"] == "reviewer_supplied"
    assert link["status"] == "recorded_check_observed"
    check = next(row for row in build_verification_lineage(run)["rows"] if row["id"] == link["verification_id"])
    assert link["verification"] == check
    assert check["source_ref"]["step_position"] == check["result_source_ref"]["step_position"] == 71
    assert check["summary"]["counts"]["passed"] == 1
    assert check["official_result"]["status"] == "not_established"
    assert check["revision_binding"]["status"] == "unavailable"
    assert "effect" not in link and "execution" not in link
    link["verification"]["summary"]["counts"]["passed"] = 999
    link["verification"]["source_ref"]["step_position"] = 1
    result["source"]["step_count"] = 0
    assert validation.validate_recommendation_links(run, value)["links"][0]["verification"] == check
    assert run.to_dict(include_raw=True) == source and value == before


def test_packaged_input_schema_is_valid_and_independent():
    schema = validation.recommendation_validation_links_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(receipt(controlled_workflow_run()))
    schema["properties"]["source"]["required"].clear()
    assert validation.recommendation_validation_links_schema()["properties"]["source"]["required"] == [
        "snapshot_sha256", "step_count"]


def test_snapshot_checksum_schema_also_rejects_trailing_newline():
    run = controlled_workflow_run()
    value = receipt(run)
    value["source"]["snapshot_sha256"] += "\n"
    assert not Draft202012Validator(validation.recommendation_validation_links_schema()).is_valid(value)
    with pytest.raises(validation.RecommendationValidationError):
        validation.validate_recommendation_links(run, value)


@pytest.mark.parametrize("absence", ["running", "hidden"])
def test_unobserved_result_is_a_linked_attempt_not_observed_check(absence):
    run = controlled_workflow_run()
    call = run.steps[71]["tool_calls"][0]
    if absence == "running":
        call["status"], call["output"] = "running", None
    else:
        call["metadata"]["field_evidence"]["tool_outputs"] = field_evidence("unavailable", basis="source_hidden")
    result = validation.validate_recommendation_links(run, receipt(run))
    link, = result["links"]
    assert link["status"] == "recorded_attempt_linked"
    assert link["verification"]["result_source_ref"] is None
    assert link["verification"]["summary"]["status"] == "unknown"


@pytest.mark.parametrize("acknowledgement", ["run_in_background", "background_task_metadata", "shell_background",
                                             "shell_background_with_exit", "cancelled_parallel_call", "interrupted"])
def test_launch_cancellation_or_interruption_is_a_linked_attempt_not_an_observed_check(acknowledgement):
    run = controlled_workflow_run()
    call = run.steps[71]["tool_calls"][0]
    if acknowledgement == "run_in_background":
        call["input"]["run_in_background"] = True
        call["output"] = "Command running in background with ID: bash_1"
    elif acknowledgement == "background_task_metadata":
        call["metadata"]["backgroundTaskId"] = "bash_1"
        call["output"] = "Command running in background with ID: bash_1"
    elif acknowledgement.startswith("shell_background"):
        call["input"]["command"], call["output"] = "pytest tests/test_a.py > log.txt 2>&1 &", ""
        if acknowledgement.endswith("with_exit"):
            call["metadata"]["exit_code"] = 0  # The launching shell's exit, not the check's.
    elif acknowledgement == "cancelled_parallel_call":
        call["output"] = "<tool_use_error>Cancelled: parallel tool call Bash(ls) errored</tool_use_error>"
    else:
        call["metadata"]["interrupted"] = True
    value = receipt(run, finding_number=0)
    link, = validation.validate_recommendation_links(run, value)["links"]
    assert link["verification"]["result_source_ref"] is not None
    assert link["status"] == "recorded_attempt_linked"
    html = render_recommendations(build_diagnostic_recommendations(run, validation_links=value))
    assert "Related recorded attempt" in html and "Related recorded check" not in html


@pytest.mark.parametrize("command", ["pytest tests/test_a.py 2>&1 | tail -5", "pytest tests/test_a.py && echo done",
                                     "pytest tests/test_a.py -k 'a & b'", "pytest tests/test_a.py &> log.txt; cat log.txt",
                                     "& pytest tests/test_a.py"])
def test_foreground_checks_with_redirects_quoted_ampersands_or_a_call_operator_stay_observed(command):
    run = controlled_workflow_run()
    run.steps[71]["tool_calls"][0]["input"]["command"] = command
    link, = validation.validate_recommendation_links(run, receipt(run, finding_number=0))["links"]
    assert link["status"] == "recorded_check_observed"


@pytest.mark.parametrize(("command", "launched"), [
    ("pytest -q &", True), ("(pytest -q) &", True), ("{ pytest -q; } &", True), ("pytest -q |& tee log &", True),
    ("# Let's run it\npytest -q > out.log 2>&1 &\n# Don't wait", True), ("pytest -k 'a", True),
    ("pytest -q |& tee log", False), ("pytest -q &>> log", False), ("pytest -q 1>&2 <&0", False),
    ("pytest -q # a & b", False), ("cd repo; & pytest -q", False), ("pytest -k a\\&b", False),
])
def test_shell_background_operator_needs_an_unquoted_ampersand_after_a_command(command, launched):
    # An unterminated quote leaves the command unparsed; it never counts as a foreground check.
    assert validation._background_job(command) is launched


def _native_claude_checks(tmp_path):
    records = []

    def add(role, content, **extra):
        number = len(records)
        message = {"role": role, "content": content, **({"id": f"msg-{number}", "model": "claude-test"}
                                                         if role == "assistant" else {})}
        records.append({"type": role, "sessionId": "controlled-claude", "uuid": f"uuid-{number}",
                        "parentUuid": f"uuid-{number - 1}" if number else None, "cwd": "/controlled",
                        "timestamp": f"2026-01-01T00:00:{number:02d}Z", "message": message, **extra})

    def bash(tool_id, command, **extra):
        return {"type": "tool_use", "id": tool_id, "name": "Bash", "input": {"command": command, **extra}}

    def result(tool_id, content, error=False):
        return {"type": "tool_result", "tool_use_id": tool_id, "content": content, "is_error": error}

    def shell(stdout, **extra):
        return {"stdout": stdout, "stderr": "", "interrupted": False, "isImage": False, **extra}

    add("user", "Find the handler, then check it")
    add("assistant", [{"type": "tool_use", "id": f"search-{number}", "name": "Grep",
                       "input": {"pattern": "needle", "path": "src"}} for number in range(3)])
    for number in range(3):
        add("user", [result(f"search-{number}", "No files found")])
    add("assistant", [bash("launch", "python -m pytest tests/test_a.py -q", run_in_background=True)])
    add("user", [result("launch", "Command running in background with ID: bash_1")],
        toolUseResult=shell("", backgroundTaskId="bash_1"))
    add("assistant", [{"type": "tool_use", "id": "poll", "name": "BashOutput", "input": {"bash_id": "bash_1"}}])
    add("user", [result("poll", "<status>completed</status>\n<exit_code>1</exit_code>\n<stdout>1 failed in 0.1s</stdout>")])
    add("assistant", [bash("sibling", "ls missing"), bash("cancelled", "python -m pytest tests/test_b.py -q")])
    add("user", [result("sibling", "ls: missing: No such file or directory", True)])
    add("user", [result("cancelled", "<tool_use_error>Cancelled: parallel tool call Bash(ls missing) errored</tool_use_error>",
                        True)])
    add("assistant", [bash("interrupted", "python -m pytest tests/test_c.py -q")])
    add("user", [result("interrupted", "tests/test_c.py ..", True)], toolUseResult=shell("tests/test_c.py ..", interrupted=True))
    add("assistant", [bash("foreground", "python -m pytest tests/test_d.py -q 2>&1 | tail -5")])
    add("user", [result("foreground", "1 passed in 0.1s")], toolUseResult=shell("1 passed in 0.1s"))
    path = tmp_path / "claude.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(path)


def _link_every_check(run):
    diagnostics = _build_workflow_diagnostics_index(run)
    finding, = diagnostics["rows"]
    value = {"type": "agent-trajviz-recommendation-validation-links", "schema_version": 1,
             "source": {"snapshot_sha256": diagnostics["scope"]["snapshot_sha256"], "step_count": len(run.steps)},
             "links": [{"finding_id": finding["id"], "verification_id": check["id"]}
                       for check in build_verification_lineage(run)["rows"]]}
    return {link["verification"]["command"]: link["status"]
            for link in validation.validate_recommendation_links(run, value)["links"]}


def test_native_claude_code_launch_cancellation_and_interruption_remain_attempts(tmp_path):
    run = _native_claude_checks(tmp_path)
    statuses = _link_every_check(run)
    # The later BashOutput poll that reports the failure is not a verification row.
    assert statuses == {"python -m pytest tests/test_a.py -q": "recorded_attempt_linked",
                        "python -m pytest tests/test_b.py -q": "recorded_attempt_linked",
                        "python -m pytest tests/test_c.py -q": "recorded_attempt_linked",
                        "python -m pytest tests/test_d.py -q 2>&1 | tail -5": "recorded_check_observed"}
    for include_raw in (False, True):
        assert _link_every_check(tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))) == statuses


def test_native_codex_shell_background_launch_with_zero_exit_remains_an_attempt(tmp_path):
    native = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    calls = [("grep", f"search-{number}", {"pattern": "needle", "path": "src"}, {"matches": [], "exit_code": 0})
             for number in range(3)]
    calls += [("exec_command", "launch", {"cmd": "pytest tests/test_saved.py > pytest.log 2>&1 &"},
               "Process exited with code 0\nOutput:\n"),
              ("exec_command", "foreground", {"cmd": "pytest tests/test_saved.py"},
               "Process exited with code 0\nOutput:\n1 passed in 0.1s")]
    for name, call_id, arguments, output in calls:
        native += [{"type": "response_item", "payload": {"type": "function_call", "name": name, "call_id": call_id,
                                                         "arguments": json.dumps(arguments)}},
                   {"type": "response_item", "payload": {"type": "function_call_output", "call_id": call_id,
                                                         "output": output}}]
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in native), encoding="utf-8")
    run = tv.load(path)
    assert all(row["process"]["exit_code"] == 0 for row in build_verification_lineage(run)["rows"])
    assert _link_every_check(run) == {"pytest tests/test_saved.py > pytest.log 2>&1 &": "recorded_attempt_linked",
                                      "pytest tests/test_saved.py": "recorded_check_observed"}


@pytest.mark.parametrize("check_position", [5, 45, 50, 55])
def test_check_recorded_before_or_during_the_finding_is_rejected(check_position):
    # Finding 1 repeats a failed invocation at 45 and 55. A check at 5 precedes it,
    # 45 and 55 are its own failed calls, and 50 falls between them.
    run = controlled_workflow_run()
    if check_position in {5, 50}:
        # A different command, so this passing check does not end the repeated failure.
        run.steps[check_position]["tool_calls"] = [dict(tool("bash", output="1 passed in 0.1s"),
                                                        input={"command": "pytest tests/test_b.py"})]
    value = receipt(run, check_position=check_position)
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "verification_precedes_finding"
    assert error.value.__cause__ is None


def _native_codex(tmp_path, calls):
    native = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    for name, call_id, arguments, output in calls:
        native += [{"type": "response_item", "payload": {"type": "function_call", "name": name, "call_id": call_id,
                                                         "arguments": json.dumps(arguments)}},
                   {"type": "response_item", "payload": {"type": "function_call_output", "call_id": call_id,
                                                         "output": output}}]
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in native), encoding="utf-8")
    return tv.load(path)


@pytest.mark.parametrize(("order", "follows"), [("after", True), ("before", False), ("between", False),
                                                ("after_unlisted_operations", False)])
def test_calls_in_one_codex_step_keep_their_recorded_order(tmp_path, monkeypatch, order, follows):
    searches = [("grep", f"search-{number}", {"pattern": "needle", "path": "src"}, {"matches": [], "exit_code": 0})
                for number in range(3)]
    check = ("exec_command", "check", {"cmd": "pytest tests/test_saved.py"},
             "Process exited with code 0\nOutput:\n1 passed in 0.1s")
    calls = {"before": [check, *searches], "between": [*searches[:2], check, searches[2]]}.get(order, [*searches, check])
    if order == "after_unlisted_operations":
        # Past the operation-id preview, the last search's place in the step is unknown.
        monkeypatch.setattr(workflow_diagnostics, "_OPERATIONS", 2)
    run = _native_codex(tmp_path, calls)
    assert len(run.steps) == 1  # Native Codex records these sequential calls in one step.
    diagnostics = _build_workflow_diagnostics_index(run)
    verification, = build_verification_lineage(run)["rows"]
    value = {"type": "agent-trajviz-recommendation-validation-links", "schema_version": 1,
             "source": {"snapshot_sha256": diagnostics["scope"]["snapshot_sha256"], "step_count": len(run.steps)},
             "links": [{"finding_id": diagnostics["rows"][0]["id"], "verification_id": verification["id"]}]}
    if follows:
        link, = validation.validate_recommendation_links(run, value)["links"]
        assert link["status"] == "recorded_check_observed"
    else:
        with pytest.raises(validation.RecommendationValidationError) as error:
            validation.validate_recommendation_links(run, value)
        assert error.value.code == "verification_precedes_finding"


@pytest.mark.parametrize("delayed", ("search-0", "search-2"))
@pytest.mark.parametrize("replay", ("native", "light", "full"))
def test_same_step_codex_link_requires_earlier_results(tmp_path, delayed, replay):
    searches = [("grep", f"search-{number}", {"pattern": "needle", "path": "src"}, {"matches": [], "exit_code": 0})
                for number in range(3)]
    check = ("exec_command", "check", {"cmd": "pytest tests/test_saved.py"},
             "Process exited with code 0\nOutput:\n1 passed in 0.1s")
    _native_codex(tmp_path, [*searches, check])
    path = tmp_path / "codex.jsonl"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    delayed_result = next(record for record in records if record["payload"].get("call_id") == delayed
                          and record["payload"]["type"] == "function_call_output")
    records.remove(delayed_result)
    records.insert(len(records) - 1, delayed_result)  # After the check call, before its result.
    path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    run = tv.load(path)
    if replay != "native":
        run = tv.Trajectory.from_dict(run.to_dict(include_raw=replay == "full"))
    assert len(run.steps) == 1
    value = receipt(run, check_position=0, finding_number=0)
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "verification_precedes_finding"


def test_normalized_tool_list_does_not_establish_same_step_result_order():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [
        tool(), tool(), tool(), tool("bash", output="1 passed in 0.1s"),
    ]}])
    value = receipt(run, check_position=0, finding_number=0)
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "verification_precedes_finding"


def test_explicit_association_across_request_units_preserves_exact_recorded_scope():
    run = controlled_workflow_run()
    run.steps[120]["tool_calls"] = [tool("bash", output="1 passed in 0.1s")]
    value = receipt(run, check_position=120)
    result = validation.validate_recommendation_links(run, value)
    assert result["links"][0]["verification"]["source_ref"]["step_position"] == 120
    assert result["links"][0]["association"] == "reviewer_supplied"


def test_unique_canonical_positions_survive_duplicate_native_indices():
    run = controlled_workflow_run()
    for step in run.steps:
        step["index"] = 7
    value = receipt(run)
    check = validation.validate_recommendation_links(run, value)["links"][0]["verification"]
    assert check["source_ref"]["step_position"] == 71
    assert check["source_ref"]["workflow_index"] is None


def test_same_check_can_be_reviewed_for_multiple_findings_without_becoming_two_checks():
    run = controlled_workflow_run()
    value = receipt(run)
    first = _build_workflow_diagnostics_index(run)["rows"][0]["id"]
    value["links"].append({"finding_id": first, "verification_id": value["links"][0]["verification_id"]})
    result = validation.validate_recommendation_links(run, value)
    assert len(result["links"]) == 2
    assert result["links"][0]["verification"] == result["links"][1]["verification"]
    result["links"][0]["verification"]["source_ref"]["step_position"] = 0
    assert result["links"][1]["verification"]["source_ref"]["step_position"] == 71


def test_empty_receipt_resets_links_without_building_findings_or_checks():
    run = controlled_workflow_run()
    value = receipt(run)
    value["links"] = []
    with patch("agent_trajviz.insight.workflow_diagnostics._build_workflow_diagnostics_index", side_effect=AssertionError), \
            patch("agent_trajviz.insight.verification_lineage.build_verification_lineage", side_effect=AssertionError):
        assert validation.validate_recommendation_links(run, value) == {
            "schema_version": 1, "source": value["source"], "links": []}


@pytest.mark.parametrize("change,code", [
    ("hash", "validation_snapshot_mismatch"), ("count", "validation_snapshot_mismatch"),
    ("finding", "unknown_validation_finding"), ("verification", "unknown_validation_verification"),
    ("duplicate", "duplicate_validation_link"), ("version", "unsupported_validation_links"),
    ("type", "unsupported_validation_links"), ("root_action", "invalid_validation_links"),
    ("source_path", "invalid_validation_links"), ("link_facts", "invalid_validation_links"),
    ("bool_count", "invalid_validation_links"), ("bool_version", "unsupported_validation_links"),
    ("float_count", "invalid_validation_links"), ("negative_count", "invalid_validation_links"),
    ("large_count", "invalid_validation_links"), ("uppercase_hash", "invalid_validation_links"),
    ("control_id", "invalid_validation_links"), ("surrogate_id", "invalid_validation_links"),
    ("space_id", "invalid_validation_links"), ("long_id", "invalid_validation_links"),
    ("nonfinite", "invalid_validation_links"), ("cycle", "invalid_validation_links"),
    ("object", "invalid_validation_links"), ("links_object", "invalid_validation_links"),
    ("precedes", "verification_precedes_finding"),
])
def test_closed_pinned_receipt_rejects_untrusted_or_stale_claims_with_fixed_error(change, code):
    run = controlled_workflow_run()
    value = receipt(run)
    if change == "hash":
        value["source"]["snapshot_sha256"] = "0" * 64
    elif change == "count":
        value["source"]["step_count"] -= 1
    elif change in {"finding", "verification"}:
        value["links"][0][change + "_id"] = "foreign-recording-id"
    elif change == "duplicate":
        value["links"] *= 2
    elif change == "version":
        value["schema_version"] = 2
    elif change == "type":
        value["type"] = "untrusted-action"
    elif change == "root_action":
        value["execute"] = "never run this"
    elif change == "source_path":
        value["source"]["path"] = "/not-read"
    elif change == "link_facts":
        value["links"][0]["verification"] = {"efficacy": "established"}
    elif change in {"bool_count", "float_count", "negative_count", "large_count"}:
        value["source"]["step_count"] = {"bool_count": True, "float_count": 145.0,
                                         "negative_count": -1, "large_count": 2**53}[change]
    elif change == "bool_version":
        value["schema_version"] = True
    elif change == "uppercase_hash":
        value["source"]["snapshot_sha256"] = "A" * 64
    elif change.endswith("_id"):
        value["links"][0]["finding_id"] = {"control_id": "x\n", "surrogate_id": "x\ud800",
                                             "space_id": " x", "long_id": "x" * 257}[change]
    elif change == "nonfinite":
        value["source"]["step_count"] = float("nan")
    elif change == "cycle":
        value["links"].append(value)
    elif change == "object":
        value["links"][0]["finding_id"] = Path("/not-read")
    elif change == "links_object":
        value["links"] = {}
    elif change == "precedes":
        value["links"][0]["verification_id"] = receipt(run, check_position=45)["links"][0]["verification_id"]
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert isinstance(error.value, (TrajVizError, ValueError))
    assert error.value.code == code
    assert str(error.value) == "Invalid reviewed validation links."
    assert error.value.__cause__ is None


def test_changed_current_recording_invalidates_old_receipt_even_after_prior_resolution():
    run = controlled_workflow_run()
    value = receipt(run)
    validation.validate_recommendation_links(run, value)
    run.steps[0]["text_preview"] = "New request in the recording"
    with pytest.raises(validation.RecommendationValidationError, match="Invalid reviewed") as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "validation_snapshot_mismatch"


def test_unknown_finding_fails_before_verification_projection():
    run = controlled_workflow_run()
    value = receipt(run)
    value["links"][0]["finding_id"] = "unknown"
    with patch("agent_trajviz.insight.verification_lineage.build_verification_lineage", side_effect=AssertionError), \
            pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "unknown_validation_finding"


def test_unhashable_recording_snapshot_has_no_raw_error_or_cause():
    run = controlled_workflow_run()
    value = receipt(run)
    run.steps[0]["private_non_json"] = object()
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "validation_snapshot_unavailable"
    assert error.value.__cause__ is None
    assert str(error.value) == "Invalid reviewed validation links."


def test_input_and_output_budgets_fail_with_fixed_safe_codes(monkeypatch):
    run = controlled_workflow_run()
    value = receipt(run)
    with monkeypatch.context() as scoped:
        scoped.setattr(validation, "MAX_LINKS", 0)
        with pytest.raises(validation.RecommendationValidationError) as error:
            validation.validate_recommendation_links(run, value)
        assert error.value.code == "invalid_validation_links"
    with monkeypatch.context() as scoped:
        scoped.setattr(validation, "MAX_INPUT_BYTES", 10)
        with pytest.raises(validation.RecommendationValidationError) as error:
            validation.validate_recommendation_links(run, value)
        assert error.value.code == "invalid_validation_links"
    monkeypatch.setattr(validation, "MAX_OUTPUT_BYTES", 10)
    with pytest.raises(validation.RecommendationValidationError) as error:
        validation.validate_recommendation_links(run, value)
    assert error.value.code == "validation_evidence_limit"


def test_portable_full_and_light_replay_need_no_files_processes_or_network():
    run = controlled_workflow_run()
    value = receipt(run)
    expected = validation.validate_recommendation_links(run, value)
    exports = [run.to_dict(include_raw=include_raw) for include_raw in (False, True)]
    with patch.object(Path, "open", side_effect=AssertionError("no source read")), \
            patch("builtins.open", side_effect=AssertionError("no file read")), \
            patch.object(subprocess, "Popen", side_effect=AssertionError("no process")), \
            patch("socket.socket", side_effect=AssertionError("no network")):
        for document in exports:
            replay = tv.Trajectory.from_dict(document)
            assert validation.validate_recommendation_links(replay, value) == expected


def test_native_codex_ambiguous_call_result_remains_an_attempt(tmp_path):
    native = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    # A separate known repeated-empty-search finding supplies a legitimate ID.
    for position in range(3):
        native += [{"type": "response_item", "payload": {"type": "function_call", "name": "grep",
                    "call_id": f"search-{position}", "arguments": json.dumps({"pattern": "needle", "path": "src"})}},
                   {"type": "response_item", "payload": {"type": "function_call_output", "call_id": f"search-{position}",
                    "output": {"matches": [], "exit_code": 0}}}]
    for _ in range(2):
        native.append({"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
                       "call_id": "duplicate", "arguments": json.dumps({"cmd": "pytest tests/test_saved.py"})}})
    native.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "duplicate",
                   "output": "Process exited with code 0\nFinal output:\n1 passed in 0.1s"}})
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(record) for record in native))
    run = tv.load(path)
    diagnostics = _build_workflow_diagnostics_index(run)
    assert len(diagnostics["rows"]) == 1
    checks = build_verification_lineage(run)["rows"]
    assert checks and all(row["result_source_ref"] is None for row in checks)
    value = {"type": "agent-trajviz-recommendation-validation-links", "schema_version": 1,
             "source": {"snapshot_sha256": diagnostics["scope"]["snapshot_sha256"], "step_count": len(run.steps)},
             "links": [{"finding_id": diagnostics["rows"][0]["id"], "verification_id": check["id"]} for check in checks]}
    links = validation.validate_recommendation_links(run, value)["links"]
    assert all(row["status"] == "recorded_attempt_linked" for row in links)
    assert all(row["verification"]["process"]["status"] == "unknown" for row in links)
    assert all(row["verification"]["official_result"]["status"] == "not_established" for row in links)
