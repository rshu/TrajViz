"""Result-side evaluator identities require an exact observable operation."""
from __future__ import annotations

import copy
import json
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.evaluator_receipt import validate_evaluator_receipt
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.verification_lineage import build_verification_lineage


def receipt(**changes):
    return {"profile": "swebench_report_v1", "instance_id": "controlled__project-123",
            "report_sha256": "a" * 64, "repository_id": "controlled/project",
            "base_revision": "b" * 40, "patch_sha256": "c" * 64, **changes}


def tool(*, state=None, input_state=None, output="1 passed in 0.1s", **changes):
    metadata = {"exit_code": 0, "verification_state": state if state is not None else {"scorer_receipt": receipt()}}
    inputs = {"command": "python -m pytest tests/test_controlled.py -q"}
    if input_state is not None:
        inputs["verification_state"] = input_state
    return {"tool_name": "bash", "tool_id": "controlled-call", "input": inputs,
            "output": output, "status": "completed", "metadata": metadata, **changes}


def run_tool(value=None, **step):
    return tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [tool() if value is None else value], **step}],
                                    format="opencode")


def report(run):
    return build_verification_lineage(run, include_evaluator_receipts=True)


def normalized_receipt(run):
    return report(run)["rows"][0]["evaluator_receipt"]


def test_default_contract_unchanged_and_receipt_does_not_establish_an_independent_outcome():
    run = run_tool()
    original = build_verification_lineage(run)
    opted = report(run)
    assert "evaluator_receipt" not in original["rows"][0]
    assert opted["rows"][0].pop("evaluator_receipt") == receipt()
    assert opted == original
    assert original["rows"][0]["independent_artifact"]["status"] == "not_supplied"
    assert original["rows"][0]["official_result"]["status"] == "not_established"


def test_validated_record_is_a_defensive_copy():
    source = receipt()
    value = validate_evaluator_receipt(source)
    assert value == source and value is not source
    value["instance_id"] = "other"
    assert source["instance_id"] == "controlled__project-123"


@pytest.mark.parametrize("change", [
    {"profile": "other"}, {"profile": None}, {"unknown": "extra"},
    {"instance_id": ""}, {"instance_id": "a" * 257}, {"instance_id": "../instance"},
    {"instance_id": "line\nbreak"}, {"instance_id": "实例"},
    {"repository_id": "https://example.invalid/project"}, {"repository_id": "../project"},
    {"repository_id": "owner/project/more"}, {"repository_id": "owner/"},
    {"repository_id": "owner/" + "a" * 129},
    {"report_sha256": "A" * 64}, {"report_sha256": "a" * 63}, {"report_sha256": 0},
    {"patch_sha256": "not-a-hash"}, {"base_revision": "HEAD"}, {"base_revision": "abc123"},
    {"base_revision": "B" * 40}, {"instance_id": {"nested": "bad"}},
])
def test_closed_receipt_rejects_unknown_or_unsafe_formats(change):
    assert validate_evaluator_receipt(receipt(**change)) is None


@pytest.mark.parametrize("missing", list(receipt()))
def test_all_six_receipt_fields_are_required(missing):
    value = receipt()
    del value[missing]
    assert validate_evaluator_receipt(value) is None


@pytest.mark.parametrize("value", [None, [], "receipt", True, 123])
def test_non_object_receipts_remain_unavailable(value):
    assert validate_evaluator_receipt(value) is None


def test_sha256_git_object_id_is_supported_without_rewriting_it():
    assert validate_evaluator_receipt(receipt(base_revision="d" * 64)) == receipt(base_revision="d" * 64)


def test_call_input_and_stdout_do_not_supply_receipts():
    for value in (tool(state={}, input_state={"scorer_receipt": receipt()}),
                  tool(state={}, output=json.dumps({"metadata": {"verification_state": {"scorer_receipt": receipt()}}}))):
        assert normalized_receipt(run_tool(value)) is None


def test_result_receipt_does_not_borrow_or_trust_call_receipt():
    value = tool(input_state={"scorer_receipt": receipt(report_sha256="d" * 64)})
    assert normalized_receipt(run_tool(value)) == receipt()


@pytest.mark.parametrize("field,value", [("repository_id", "other/repository"), ("base_revision", "d" * 40),
    ("patch_sha256", "d" * 64), ("report_sha256", "d" * 64), ("instance_id", "other-instance")])
@pytest.mark.parametrize("side", ["call", "result"])
def test_same_named_operation_identity_contradictions_fail_closed(field, value, side):
    state = {"scorer_receipt": receipt()}
    if side == "result":
        state[field] = value
    call = tool(state=state, input_state={field: value} if side == "call" else None)
    assert normalized_receipt(run_tool(call)) is None


def test_benchmark_base_and_clean_tested_revision_remain_independent():
    state = {"scorer_receipt": receipt(), "revision": "e" * 40, "repository_id": "controlled/project",
             "cwd": "/controlled/workspace", "dirty": False}
    row = report(run_tool(tool(state=state)))["rows"][0]
    assert row["evaluator_receipt"]["base_revision"] == "b" * 40
    assert row["revision_binding"] == {"status": "recorded_clean_revision", "revision": "e" * 40,
                                       "basis": "same_operation_state", "reason_codes": []}


@pytest.mark.parametrize("status", ["unavailable", "partial", "estimated", "unknown"])
def test_unobserved_or_partial_result_fact_cannot_authorize_receipt(status):
    value = tool()
    value["metadata"]["field_evidence"] = {"tool_outputs": field_evidence(status, basis="controlled_output")}
    assert normalized_receipt(run_tool(value)) is None


def test_missing_result_has_no_receipt():
    value = tool(output=None, status="running")
    assert normalized_receipt(run_tool(value)) is None


@pytest.mark.parametrize("side", ["step", "tool", "metadata"])
@pytest.mark.parametrize("flag,value", [("hidden", True), ("redacted", True), ("encrypted", True),
                                       ("observability", "hidden")])
def test_explicit_visibility_flags_cannot_authorize_receipts(side, flag, value):
    call = tool()
    extra = {}
    if side == "step":
        extra[flag] = value
    elif side == "tool":
        call[flag] = value
    else:
        call["metadata"][flag] = value
    assert normalized_receipt(run_tool(call, **extra)) is None


def test_conflicting_result_state_or_typed_summary_cannot_authorize_receipt():
    top_conflict = tool(verification_state={"scorer_receipt": receipt(report_sha256="d" * 64)})
    assert normalized_receipt(run_tool(top_conflict)) is None
    typed_conflict = tool()
    typed_conflict["metadata"]["verification_tests"] = {"complete": True, "results": [{"test_id": "controlled", "status": "failed"}]}
    assert normalized_receipt(run_tool(typed_conflict)) is None


@pytest.mark.parametrize("owner", ["metadata", "tool"])
@pytest.mark.parametrize("key", ["verification_state_conflicts", "verification_tests_conflicts"])
def test_explicit_result_conflict_markers_remain_fail_closed(owner, key):
    value = tool()
    target = value["metadata"] if owner == "metadata" else value
    target[key] = [{"scorer_receipt": receipt(report_sha256="d" * 64)}]
    assert normalized_receipt(run_tool(value)) is None


@pytest.mark.parametrize("field", ["tool_inputs", "tool_outputs"])
@pytest.mark.parametrize("claim", [{"call_id": "other-call"}, {"session_id": "other-session"}])
def test_explicit_foreign_result_provenance_cannot_authorize_receipt(field, claim):
    value = tool()
    value["metadata"]["field_evidence"] = {
        field: field_evidence("observed", basis="controlled_foreign", source_refs=[claim])}
    assert normalized_receipt(run_tool(value, session_id="controlled-session")) is None


def test_copied_context_is_excluded_not_reinterpreted_as_current_verification():
    run = run_tool(_atif={"is_copied_context": True})
    assert report(run)["rows"] == []


def test_duplicate_indices_and_native_ids_retain_distinct_tool_result_owners():
    run = tv.Trajectory.from_steps([
        {"index": 7, "role": "assistant", "tool_calls": [tool()]},
        {"index": 7, "role": "assistant", "tool_calls": [tool(state={"scorer_receipt": receipt(instance_id="second")})]},
    ], format="opencode")
    for step in run.steps:
        step["index"] = 7
    rows = report(run)["rows"]
    assert [row["source_ref"]["step_position"] for row in rows] == [0, 1]
    assert [row["result_source_ref"]["step_position"] for row in rows] == [0, 1]
    assert [row["evaluator_receipt"]["instance_id"] for row in rows] == ["controlled__project-123", "second"]


@pytest.mark.parametrize("duplicate", [False, True])
def test_codex_native_result_relation_controls_receipt_attribution(tmp_path, duplicate):
    rows = [{"type": "session_meta", "payload": {"id": "controlled-codex", "cwd": "/controlled"}}]
    for _ in range(2 if duplicate else 1):
        rows.append({"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
            "call_id": "controlled-call", "arguments": json.dumps({"cmd": "pytest tests/test_controlled.py"})}})
    rows.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "controlled-call",
        "output": "Process exited with code 0\nFinal output:\n1 passed in 0.1s"}})
    path = tmp_path / "controlled-codex.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in rows), encoding="utf-8")
    run = tv.load(path)
    # Explicit canonical result metadata is a recorded assertion. The native
    # relation must still establish which call owns this returned output.
    for step in run.steps:
        for call in step["tool_calls"]:
            call["metadata"]["verification_state"] = {"scorer_receipt": receipt()}
    values = [row["evaluator_receipt"] for row in report(run)["rows"]]
    assert values and all(value is None if duplicate else value == receipt() for value in values)


def native_opencode_document(value):
    return {"info": {"id": "controlled-native"}, "messages": [
        {"info": {"id": "controlled-message", "role": "assistant", "sessionID": "controlled-native"},
         "parts": [{"type": "tool", "tool": "bash", "callID": value["tool_id"],
                    "state": {"status": value["status"], "input": value["input"],
                              "output": value["output"], "metadata": value["metadata"]}}]}]}


def test_native_opencode_receipt_exact_result_refs_and_source_deleted_full_light_replay(tmp_path):
    path = tmp_path / "controlled-native.json"
    path.write_text(json.dumps(native_opencode_document(tool())), encoding="utf-8")
    run = tv.load(path)
    expected = report(run)
    assert expected["rows"][0]["evaluator_receipt"] == receipt()
    row = expected["rows"][0]
    assert row["source_ref"]["step_position"] == row["result_source_ref"]["step_position"] == 0
    assert row["source_ref"]["tool_call_index"] == row["result_source_ref"]["tool_call_index"] == 0
    path.unlink()
    for include_raw in (False, True):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
        before = copy.deepcopy(replay.to_dict(include_raw=True))
        with patch("builtins.open", side_effect=AssertionError("No source reads")), \
             patch("subprocess.run", side_effect=AssertionError("No execution")), \
             patch("socket.create_connection", side_effect=AssertionError("No network")):
            assert report(replay) == expected
        assert replay.to_dict(include_raw=True) == before
