"""End-to-end suggested checks and explicit browser review links."""
from __future__ import annotations

import json

from gradio_client import Client
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.recommendations import render_recommendations
from test_diagnostic_recommendations import linked_observation
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard
from test_view_schemas import _strict
from test_workflow_diagnostics import controlled_workflow_run


def test_recommendation_view_validates_with_inert_and_reviewed_results():
    run = controlled_workflow_run()
    links = linked_observation(run)
    Draft202012Validator(tv.recommendation_validation_links_schema()).validate(links)
    schema = Draft202012Validator(_strict(tv.view_schema("diagnostic_recommendations")))
    before = run.view("diagnostic_recommendations").to_dict()
    after = run.view("diagnostic_recommendations", validation_links=links).to_dict()
    schema.validate(before)
    schema.validate(after)
    row = after["data"]["rows"][1]
    assert row["validation"]["execution"] == "not_run" and row["effect"]["status"] == "not_established"
    html = render_recommendations(after["data"])
    assert "Acceptance observations" in html and "Check not run" in html
    assert "Related recorded check" in html and "1 passed" in html
    assert "href='#tv-position-71'" in html
    assert translate("Suggested checks", "zh-CN") == "建议检查"


def test_conflicting_linked_test_details_remain_visible_beside_a_zero_exit():
    run = controlled_workflow_run()
    metadata = run.steps[71]["tool_calls"][0]["metadata"]
    metadata.update(exit_code=0, verification_state={"revision": "a" * 40, "cwd": "/controlled", "dirty": False},
                    verification_tests={"complete": True, "results": [{"test_id": "controlled::case", "status": "failed"}]})
    data = run.view("diagnostic_recommendations", validation_links=linked_observation(run)).data
    html = render_recommendations(data)
    assert "Exit code 0" in html and "Recorded clean revision" in html
    assert "The runner summary conflicts with explicit test records." in html
    assert "Recorded failures or errors shown · 1" in html and "controlled::case" in html
    assert "Check not run · Effect unmeasured" in html


def test_served_review_associates_exact_recorded_check_and_clears_by_client(tasks_dashboard, tmp_path):
    run = controlled_workflow_run()
    path = tmp_path / "suggested-checks.json"
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    a, b = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    assert _load(tasks_dashboard, a, path)["suggested-checks-result"] == ""
    _load(tasks_dashboard, b, path)
    suggestions = _session_review(tasks_dashboard, a, "inspect_recommendations")
    assert "Review search scope" in suggestions["suggested-checks-result"]
    assert "Reviewer-linked checks from this recording" not in suggestions["suggested-checks-result"]
    finding = suggestions["suggested-checks-finding"]["choices"][1][1]
    checks = _session_review(tasks_dashboard, a, "find_recorded_checks", {"suggested-checks-position": 71})
    chosen = checks["suggested-checks-choice"]["choices"][0][1]
    assert checks["suggested-checks-link"]["interactive"]
    selection = {"suggested-checks-finding": finding, "suggested-checks-choice": chosen}
    stale = _session_review(tasks_dashboard, a, "link_recorded_check", {**selection, "suggested-checks-position": 70})
    assert "Find a recorded check" in stale["suggested-checks-status"]
    linked = _session_review(tasks_dashboard, a, "link_recorded_check", {**selection, "suggested-checks-position": 71})
    text = linked["suggested-checks-result"]
    assert "Related recorded check" in text and "Effect unmeasured" in text and "#tv-position-71" in text
    assert "Linked the recorded check" in linked["suggested-checks-status"]
    other = _session_review(tasks_dashboard, b, "inspect_recommendations")
    assert "Related recorded check" not in other["suggested-checks-result"]
    reset = _session_review(tasks_dashboard, a, "reset_recommendations")
    assert "Related recorded check" not in reset["suggested-checks-result"]
    assert _load(tasks_dashboard, a, None)["suggested-checks-result"] == ""
