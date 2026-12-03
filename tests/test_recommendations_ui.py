"""End-to-end suggested checks and explicit browser review links."""
from __future__ import annotations

import json
import logging
import re
from types import SimpleNamespace

import gradio as gr
import pytest
from gradio_client import Client
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight import verification_lineage, workflow_diagnostics
from agent_trajviz.insight.presenters.recommendations import render_recommendations
from agent_trajviz.insight.ui import recommendation_panel
from agent_trajviz.insight.ui.shared import SharedState
from test_diagnostic_recommendations import linked_observation
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard
from test_view_schemas import _strict
from test_workflow_diagnostics import controlled_workflow_run, tool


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
    assert "Recorded failures or errors · 1" in html and "controlled::case" in html
    assert "Check not run · Effect unmeasured" in html


def _linked_typed_results(statuses):
    run = controlled_workflow_run()
    results = [{"test_id": f"controlled::case_{number}", "status": status} for number, status in enumerate(statuses)]
    run.steps[71]["tool_calls"][0]["metadata"].update(
        exit_code=0, verification_tests={"complete": True, "results": results})
    html = render_recommendations(run.view("diagnostic_recommendations", validation_links=linked_observation(run)).data)
    failing = [item["test_id"] for item in results if item["status"] in {"failed", "error"}]
    others = [item["test_id"] for item in results if item["status"] not in {"failed", "error"}]
    return html, failing, others


@pytest.mark.parametrize("statuses", [["passed"] * 5 + ["failed"], ["passed"] * 2 + ["failed", "error"] * 3])
def test_failures_after_the_fifth_typed_result_are_counted_and_listed_first(statuses):
    html, failing, others = _linked_typed_results(statuses)
    assert "Exit code 0" in html and "The runner summary conflicts with explicit test records." in html
    assert f"Recorded failures or errors · {len(failing)}<" in html
    assert re.findall(r"<code>(controlled::case_\d+)</code>", html) == (failing + others)[:5]
    assert translate("Recorded failures or errors · {count}", "zh-CN", count=1) == "已记录的失败或错误 · 1"


def test_failure_count_over_capped_typed_results_is_a_lower_bound(monkeypatch):
    monkeypatch.setattr(verification_lineage, "MAX_TESTS", 6)
    html, failing, _others = _linked_typed_results(["passed"] * 5 + ["failed", "failed"])
    assert failing == ["controlled::case_5", "controlled::case_6"]
    assert "Recorded failures or errors · at least 1<" in html
    assert "Recorded failures or errors · 1<" not in html
    assert translate("Recorded failures or errors · at least {count}", "zh-CN", count=1) == "已记录的失败或错误 · 至少 1"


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


@pytest.fixture(scope="module")
def panel():
    """The bound Suggested checks callbacks, called directly without a browser session."""
    with gr.Blocks() as app:
        refs = recommendation_panel.layout()
        recommendation_panel.bind(refs, SharedState(*[gr.State(None) for _ in range(7)]))
    callbacks = {entry.fn.__name__: entry.fn for entry in app.fns.values() if entry.fn is not None}
    fields = [key for key in recommendation_panel.RecommendationRefs.__dataclass_fields__ if key != "inspect"]

    def call(name, run, state=None, *values, locale="en"):
        updates = callbacks[name](run, state, locale, {"epoch": "recommendation-test"}, *values,
                                  SimpleNamespace(session_hash=None))
        return dict(zip(fields, updates, strict=True))

    try:
        yield call
    finally:
        app.close()


def _repeated_parallel_searches(*calls):
    steps = [{"role": "user", "text_preview": "Find the handlers"}]
    steps += [{"role": "assistant", "tool_calls": [dict(call, input=dict(call["input"])) for call in calls]}
              for _ in range(3)]
    return tv.Trajectory.from_steps(steps)


def _finding_labels(shown):
    previews = {row["finding_ids"][0]: row["recorded_preview"] for row in shown["state"]["proposals"]}
    return {previews[finding]: label for label, finding in shown["finding"]["choices"]}


@pytest.mark.parametrize("locale", ["en", "zh-CN"])
def test_parallel_same_kind_findings_have_distinct_labels_and_visible_previews(panel, locale):
    run = _repeated_parallel_searches(tool(pattern="alpha_handler"), tool(pattern="beta_handler"))
    shown = panel("inspect_recommendations", run, locale=locale)
    assert [row["source_ref"]["step_position"] for row in shown["state"]["proposals"]] == [1, 1]
    title = translate("Review search scope", locale)
    assert _finding_labels(shown) == {"alpha_handler": f"#1 · {title} · alpha_handler",
                                      "beta_handler": f"#1 · {title} · beta_handler"}
    assert "<code>alpha_handler</code>" in shown["result"] and "<code>beta_handler</code>" in shown["result"]


def test_recorded_preview_is_escaped_in_the_card_and_one_short_line_in_the_label(panel):
    marker = "<b>x</b>\n\t" + "y" * 100
    shown = panel("inspect_recommendations", _repeated_parallel_searches(tool(pattern=marker)))
    (label, _finding), = shown["finding"]["choices"]
    assert label == "#1 · Review search scope · <b>x</b> " + "y" * 50 + "…"
    assert "&lt;b&gt;x&lt;/b&gt;" in shown["result"] and "<b>x</b>" not in shown["result"]


def test_findings_with_one_preview_at_one_position_still_have_distinct_labels(panel):
    other_path = dict(tool(), input={"pattern": "needle", "path": "lib"})
    shown = panel("inspect_recommendations", _repeated_parallel_searches(tool(), other_path))
    labels = [label for label, _finding in shown["finding"]["choices"]]
    assert labels == ["#1 · Review search scope · needle", "#1 · Review search scope · needle (2)"]


@pytest.mark.parametrize("failure", ["unsupported_value", "over_budget"])
def test_review_reports_an_unpinnable_recording_instead_of_a_link_failure(panel, monkeypatch, caplog, failure):
    run = controlled_workflow_run()
    if failure == "unsupported_value":
        run.steps[3]["plugin_value"] = object()  # A plugin step value without a JSON form.
    else:
        digest = workflow_diagnostics.SnapshotDigest
        monkeypatch.setattr(workflow_diagnostics, "SnapshotDigest",
                            lambda **limits: digest(**{**limits, "max_bytes": 1024}))
    with caplog.at_level(logging.ERROR):
        shown = panel("inspect_recommendations", run)
    assert "Suggested checks cannot pin this recording." in shown["status"]
    assert "could not be linked" not in shown["status"]
    assert not caplog.records  # An expected limit, not a server fault.
    assert translate("Suggested checks cannot pin this recording. It is too large or contains unsupported values.",
                     "zh-CN") == "建议检查无法固定此记录：记录过大或包含不支持的值。"


def test_a_link_the_current_recording_rejects_keeps_the_link_failure_message(panel):
    run = controlled_workflow_run()
    shown = panel("inspect_recommendations", run)
    finding = shown["finding"]["choices"][1][1]
    found = panel("find_recorded_checks", run, shown["state"], 71)
    check = found["check"]["choices"][0][1]
    run.steps[0]["text_preview"] = "A changed recording"  # The pinned receipt no longer matches.
    linked = panel("link_recorded_check", run, found["state"], finding, check, 71)
    assert "The selected check could not be linked to this recording." in linked["status"]


def test_a_check_recorded_before_the_finding_is_not_linked(panel):
    run = controlled_workflow_run()
    shown = panel("inspect_recommendations", run)
    label, finding = shown["finding"]["choices"][1]
    assert label.startswith("#45 · Inspect failure prerequisites")  # Repeated failures at 45 and 55.
    found = panel("find_recorded_checks", run, shown["state"], 45)
    check = found["check"]["choices"][0][1]  # The finding's own first failed call.
    rejected = panel("link_recorded_check", run, found["state"], finding, check, 45)
    assert "Choose a recorded check made after this finding." in rejected["status"]
    assert rejected["state"] == rejected["result"] == gr.skip()  # The receipt and cards stay unchanged.
    assert translate("Choose a recorded check made after this finding.", "zh-CN") == "请选择在此发现之后记录的检查。"
