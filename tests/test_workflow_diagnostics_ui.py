"""Public workflow observations and their on-demand Diagnostics panel."""
from __future__ import annotations

import json

from gradio_client import Client
import jsonschema

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.issues import _issue_title_html, _localize_issue_text
from agent_trajviz.insight.issues import OverviewIssue
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.presenters.workflow_diagnostics import render_workflow_diagnostics
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard


def _attempt(index, tool, arguments, output, *, failed=False):
    facts = {field: field_evidence("observed", basis="controlled_recording", source_refs=[{"raw_index": index}])
             for field in ("tool_inputs", "tool_outputs", "tool_outcomes")}
    return {"role": "assistant", "session_id": "local-recorded", "tool_calls": [{
        "tool_name": tool, "tool_id": f"recorded-{index}", "input": arguments, "output": output,
        "status": "failed" if failed else "completed",
        "metadata": {"exit_code": int(failed), "field_evidence": facts},
    }]}


def _workflow():
    steps = [{"role": "user", "session_id": "local-recorded", "text_preview": "Inspect recorded workflow."}]
    steps.extend(_attempt(index, "grep", {"pattern": "parser <literal>"}, "No matches found") for index in range(1, 4))
    for index in range(26):
        for attempt in range(2):
            arguments = {"command": f"python -m pytest tests/test_example_{index}.py"}
            steps.append(_attempt(4 + index * 2 + attempt, "bash", arguments, "Recorded failure", failed=True))
    steps.extend({"role": "assistant", "session_id": "local-recorded"} for _ in range(75))
    return tv.Trajectory.from_steps(steps, format="opencode")


def test_public_workflow_observations_keep_coverage_and_refs_on_each_page():
    run = _workflow()
    assert len(run.steps) == 131
    schema = jsonschema.Draft202012Validator(tv.view_schema("workflow_diagnostics"))
    first = run.view("workflow_diagnostics", limit=20).to_dict()
    second = run.view("workflow_diagnostics", offset=20, limit=20).to_dict()
    schema.validate(first)
    schema.validate(second)
    a, b = first["data"], second["data"]
    assert a["scope"] == b["scope"] and a["coverage"] == b["coverage"]
    assert a["window"]["total"] == 27 and a["window"]["next_offset"] == 20
    assert b["window"]["returned"] == 7 and not b["window"]["has_more"]
    assert a["rows"][0]["kind"] == "repeated_empty_search"
    assert [position["step_position"] for position in a["rows"][0]["source_refs"]][:3] == [1, 2, 3]
    assert {row["cause_status"] for row in a["rows"] + b["rows"]} == {"unknown"}
    html = render_workflow_diagnostics(a)
    assert "Repeated searches with empty results" in html and "Repeated failed invocations" in html
    assert "#tv-position-1" in html and "parser &lt;literal&gt;" in html
    assert "Cause unavailable in the recording." in html
    assert translate("Workflow observations", "zh-CN") == "工作流观察"


def test_localize_observed_performance_cards_without_reintroducing_cache_causality():
    title = "Long step with recorded context at #131 (18.1s)"
    why = ("A large recorded prompt or context accompanies this long step. The contributions "
           "of context size and cache reuse to its duration are unknown.")
    issue = OverviewIssue(kind="performance", title=title, detail="Step 131: 18.1s — 18.1s model request elapsed",
                          steps=[131], source_id="bottleneck:context:0:131", why=why)
    translated = _localize_issue_text(issue)
    assert "步骤 #131" in translated[0] and "模型请求耗时" in translated[1]
    assert "缓存复用对耗时的影响未知" in translated[2]
    assert "data-tv-i18n" in _issue_title_html(title)


def test_served_workflow_observations_page_and_clear_by_browser_session(tasks_dashboard, tmp_path):
    path = tmp_path / "workflow-observations.json"
    path.write_text(json.dumps(_workflow().to_dict(include_raw=True)), encoding="utf-8")
    a, b = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    assert _load(tasks_dashboard, a, path)["workflow-observations-result"] == ""
    first = _session_review(tasks_dashboard, a, "inspect_workflow_diagnostics")
    assert "Repeated searches with empty results" in first["workflow-observations-result"]
    assert first["workflow-observations-next"]["interactive"]
    second = _session_review(tasks_dashboard, a, "next_workflow_diagnostics")
    assert "Repeated searches with empty results" not in second["workflow-observations-result"]
    assert second["workflow-observations-previous"]["interactive"]
    assert not second["workflow-observations-next"]["interactive"]
    clear_b = _session_review(tasks_dashboard, b, "inspect_workflow_diagnostics")
    assert clear_b["workflow-observations-result"].get("__type__") == "update"
    assert _load(tasks_dashboard, a, None)["workflow-observations-result"] == ""
