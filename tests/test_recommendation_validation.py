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
from agent_trajviz.insight.native_evidence import field_evidence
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
