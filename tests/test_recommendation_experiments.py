"""Receipt identity and a saved pair through the normal recommendation entry points."""
from __future__ import annotations

import copy
import json

from gradio_client import Client
import httpx
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard
from test_view_schemas import _strict
from test_workflow_diagnostics import controlled_workflow_run
from test_workflow_finding_reviews_http import _queue


def _pair():
    baseline = controlled_workflow_run()
    baseline.steps[0]["parts"] = [{"type": "text", "text": "First task"}]
    baseline.steps[71]["tool_calls"][0]["output"] = "1 failed in 0.1s"
    candidate = tv.Trajectory.from_steps(copy.deepcopy(baseline.steps))
    candidate.steps[70]["tool_calls"][0]["input"]["content"] = "changed"
    candidate.steps[71]["tool_calls"][0]["output"] = "1 passed in 0.1s"
    return baseline, candidate


def _receipt(baseline, candidate, intervention=70):
    proposal = baseline.view("diagnostic_recommendations").data["rows"][1]
    return tv.recommendation_experiment_receipt(
        baseline, candidate, proposal_id=proposal["id"], baseline_check=71,
        candidate_check=71, intervention=intervention,
    )


def test_observed_check_comparison_is_snapshot_pinned_and_validates_schema():
    baseline, candidate = _pair()
    receipt = _receipt(baseline, candidate)
    result = baseline.view("diagnostic_recommendations", candidate=candidate, experiment=receipt).to_dict()
    validator = Draft202012Validator(_strict(tv.view_schema("diagnostic_recommendations")))
    validator.validate(result)
    first, second = result["data"]["rows"]
    assert "experiment" not in first
    pair = second["experiment"]
    assert pair["baseline"]["summary"]["counts"]["failed"] == 1
    assert pair["candidate"]["summary"]["counts"]["passed"] == 1
    assert pair["baseline"]["source_ref"]["step_position"] == 71
    assert pair["candidate"]["result_source_ref"]["step_position"] == 71
    assert pair["intervention_source_ref"]["step_position"] == 70
    assert second["effect"] == {"status": "not_established", "basis": "reviewer_linked_observed_checks",
                                "reason_codes": ["paired_checks_do_not_establish_causality"]}
    assert second["acceptance_plan"]["status"] == "not_run"
    assert pair["receipt"] == receipt and pair["receipt"] is not receipt


@pytest.mark.parametrize("mismatch,code", [
    ("snapshot", "snapshot_mismatch"),
    ("command", "check_command_mismatch"),
    ("request", "request_text_mismatch"),
    ("order", "recorded_order_mismatch"),
    ("unobserved", "check_outcome_unavailable"),
    ("proposal", "proposal_missing_or_changed"),
    ("boolean", "invalid_receipt"),
])
def test_qualifies_distinct_and_compatible_recorded_pairs(mismatch, code):
    baseline, candidate = _pair()
    if mismatch == "command":
        candidate.steps[71]["tool_calls"][0]["input"]["command"] = "pytest tests/test_other.py"
    elif mismatch == "request":
        candidate.steps[0]["parts"][0]["text"] = "Other task"
    elif mismatch == "unobserved":
        candidate.steps[71]["tool_calls"][0].update(output=None, status="running")
    receipt = _receipt(baseline, candidate, intervention=71 if mismatch == "order" else 70)
    if mismatch == "snapshot":
        candidate.steps[70]["tool_calls"][0]["input"]["content"] = "changed again"
    elif mismatch == "proposal":
        receipt["proposal_id"] = "recommendation:" + "0" * 64
    elif mismatch == "boolean":
        receipt["candidate_intervention_position"] = True
    with pytest.raises(tv.RecommendationExperimentError) as error:
        baseline.view("diagnostic_recommendations", candidate=candidate, experiment=receipt)
    assert error.value.code == code


def test_served_report_compares_selected_observed_checks_and_clears(tasks_dashboard, tmp_path):
    baseline, candidate = _pair()
    first, second = tmp_path / "baseline.json", tmp_path / "candidate.json"
    for run, path in ((baseline, first), (candidate, second)):
        path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    client = Client(tasks_dashboard.local_url, verbose=False)
    _load(tasks_dashboard, client, first)
    initial = _queue(tasks_dashboard, client, "suggested-checks-inspect")
    selected = initial["suggested-checks-finding"]["choices"][1][1]
    with httpx.Client(base_url=tasks_dashboard.local_url, timeout=30) as http, second.open("rb") as file:
        [uploaded] = http.post("/gradio_api/upload", files={"files": (second.name, file)}).raise_for_status().json()
    result = _queue(tasks_dashboard, client, "suggested-checks-compare", values={
        "suggested-checks-finding": selected, "suggested-checks-position": 71,
        "suggested-checks-candidate": {"path": uploaded, "orig_name": second.name, "meta": {"_type": "gradio.FileData"}},
        "suggested-checks-intervention": 70, "suggested-checks-followup": 71,
    })
    markup = result["suggested-checks-result"]
    assert "Linked both observed verification results" in result["suggested-checks-status"]
    assert all(text in markup for text in ("Reviewer-linked recorded experiment", "1 failed", "1 passed"))
    reset = _queue(tasks_dashboard, client, "suggested-checks-clear")
    assert "Reviewer-linked recorded experiment" not in reset["suggested-checks-result"]
    assert _load(tasks_dashboard, client, None)["suggested-checks-result"] == ""
