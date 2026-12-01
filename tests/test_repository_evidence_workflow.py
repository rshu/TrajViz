"""Joint repository and verification evidence through the public view and Tasks."""
from __future__ import annotations

import json

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.repository_evidence import render_repository_evidence
from agent_trajviz.insight.repository_evidence import _request_owner
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard


def _tool(name, identifier, arguments, *, output="Completed", metadata=None):
    return {"tool_name": name, "tool_id": identifier, "input": arguments, "output": output,
            "status": "completed", "metadata": metadata or {}}


def _step(tool=None):
    return {"role": "assistant", "tool_calls": [tool] if tool else [],
            "tokens": {"input": 3, "output": 2, "cache_read": 0, "total": 5}}


def _run():
    steps = [{"role": "user", "text_preview": "Update parser and check initial behavior."}]
    for i in range(32):
        steps.append(_step(_tool("edit", f"change-{i}", {"filePath": f"src/change{i}.py",
                                   "oldString": "old <before>", "newString": "new <after>", "cwd": "/workspace"})))
    steps.append(_step(_tool("bash", "test-clean", {
        "command": "pytest -q",
        "verification_state": {"revision": "a" * 40, "worktree_clean": True, "cwd": "/workspace"},
        "verification_tests": {"complete": True, "results": [
            {"test_id": "test_parser <literal>", "status": "passed"},
            {"test_id": "test_boundary", "status": "passed"},
        ]},
    }, output="2 passed in 0.12s", metadata={"exit_code": 0})))
    steps.extend(_step() for _ in range(45))
    steps.append({"role": "user", "text_preview": "Recheck the behavior in another request."})
    for i in range(30):
        steps.append(_step(_tool("bash", f"test-unknown-{i}", {"command": "pytest tests/test_example.py -q"},
                                 output="1 passed in 0.06s", metadata={"exit_code": 0})))
    steps.extend(_step() for _ in range(20))
    return tv.Trajectory.from_steps(steps)


def test_repository_evidence_schema_paging_and_request_references():
    run = _run()
    assert len(run.steps) == 130
    validator = jsonschema.Draft202012Validator(tv.view_schema("repository_evidence"))
    first = run.view("repository_evidence", limit=25).to_dict()
    validator.validate(first)
    rows = first["data"]
    assert rows["window"] == {"offset": 0, "limit": 25, "total_changes": 32, "total_tests": 31, "next_offset": 25}
    change = rows["changes"]["rows"][0]
    assert change["source_ref"]["step_position"] == change["result_source_ref"]["step_position"] == 1
    assert change["task"]["prompt_ref"]["step_position"] == 0
    assert change["fragments"][0]["old_text"] == "old <before>"
    clean, unknown = rows["verification"]["rows"][:2]
    assert clean["source_ref"]["step_position"] == 33 and clean["task"]["prompt_ref"]["step_position"] == 0
    assert clean["revision_binding"]["status"] == "recorded_clean_revision"
    assert unknown["task"]["prompt_ref"]["step_position"] == 79
    assert unknown["revision_binding"]["status"] == "unavailable"
    assert {row["official_result"]["status"] for row in rows["verification"]["rows"]} == {"not_established"}

    second = run.view("repository_evidence", offset=rows["window"]["next_offset"], limit=25).to_dict()
    validator.validate(second)
    assert second["data"]["window"]["next_offset"] is None
    assert len(second["data"]["changes"]["rows"]) == 7
    assert len(second["data"]["verification"]["rows"]) == 6
    beyond = run.view("repository_evidence", offset=10_000).data
    assert beyond["window"]["offset"] == 32 and not beyond["changes"]["rows"]
    assert run.view("session_tasks").data["usage"]["tokens"] == 640


@pytest.mark.parametrize("options", [{"limit": 0}, {"limit": 201}, {"offset": -1}, {"offset": True}, {"limit": 1.5}])
def test_invalid_repository_evidence_windows(options):
    with pytest.raises(ValueError):
        _run().view("repository_evidence", **options)


def test_repository_evidence_render_marks_local_labels_and_escapes_recorded_fragments():
    html = render_repository_evidence(_run().view("repository_evidence", limit=3).data)
    assert "Recorded change evidence" in html and "Recorded verification evidence" in html
    assert "#tv-position-1" in html and "#tv-position-33" in html and "#tv-position-79" in html
    assert "old &lt;before&gt;" in html and "new &lt;after&gt;" in html
    assert "test_parser &lt;literal&gt;" in html
    assert "Recorded clean revision" in html and "Revision not established" in html
    assert "No independent evaluator result was supplied" in html
    assert translate("Recorded change evidence", "zh-CN") == "已记录的改动证据"
    assert translate("Request", "zh-CN") == "请求"


def test_joint_row_cannot_join_two_different_request_owners():
    first, second = {"id": "task-1"}, {"id": "task-2"}
    owners = {1: first, 2: first, 5: second}
    row = {"source_ref": {"step_position": 1}, "result_source_ref": {"step_position": 2}}
    assert _request_owner(row, owners) is first
    for conflicting in (5, 8):
        assert _request_owner({**row, "result_source_ref": {"step_position": conflicting}}, owners) is None


def test_served_repository_evidence_is_on_demand_paged_and_cleared(tasks_dashboard, tmp_path):
    path = tmp_path / "repository-evidence.json"
    path.write_text(json.dumps(_run().to_dict(include_raw=True)), encoding="utf-8")
    a, b = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    initial = _load(tasks_dashboard, a, path)
    assert initial["repository-evidence-result"] == ""
    first = _session_review(tasks_dashboard, a, "inspect_repository_evidence")
    assert "src/change0.py" in first["repository-evidence-result"]
    assert "Recorded clean revision" in first["repository-evidence-result"]
    assert first["repository-evidence-next"]["interactive"]
    second = _session_review(tasks_dashboard, a, "next_repository_evidence")
    assert "src/change25.py" in second["repository-evidence-result"]
    assert "src/change0.py" not in second["repository-evidence-result"]
    assert second["repository-evidence-previous"]["interactive"] and not second["repository-evidence-next"]["interactive"]
    assert _session_review(tasks_dashboard, b, "inspect_repository_evidence")["repository-evidence-result"].get("__type__") == "update"
    cleared = _load(tasks_dashboard, a, None)
    assert cleared["repository-evidence-result"] == ""
