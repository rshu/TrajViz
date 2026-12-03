"""Joint repository and verification evidence through the public view and Tasks."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight import repository_evolution, verification_lineage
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


def _edits_and_tests(edits, tests=0):
    steps = [{"role": "user", "text_preview": "Edit every module, then test."}]
    steps.extend(_step(_tool("edit", f"edit-{i}", {"filePath": f"src/f{i}.py", "oldString": "a", "newString": "b"}))
                 for i in range(edits))
    steps.extend(_step(_tool("bash", f"test-{i}", {"command": "pytest -q"}, output="1 passed in 0.01s",
                             metadata={"exit_code": 0})) for i in range(tests))
    return tv.Trajectory.from_steps(steps)


# The latest edit is usually the final fix, so paging must reach it.
def test_every_recorded_change_is_pageable_and_counted():
    run = _edits_and_tests(260)
    first = run.view("repository_evidence", limit=200).data
    assert first["window"]["total_changes"] == 260 and first["window"]["next_offset"] == 200
    assert not first["changes"]["coverage"]["rows_truncated"]
    last = run.view("repository_evidence", offset=200, limit=200).data
    assert len(last["changes"]["rows"]) == 60 and last["changes"]["rows"][-1]["paths"] == ["src/f259.py"]
    assert last["window"]["next_offset"] is None
    html = render_repository_evidence(last)
    assert "260 recorded changes · 0 recorded tests" in html
    assert "This view reached its recorded evidence limit." not in html


def test_bounded_rows_keep_real_totals_in_headline(monkeypatch):
    monkeypatch.setattr(repository_evolution, "MAX_ROWS", 5)
    monkeypatch.setattr(verification_lineage, "MAX_ROWS", 2)
    data = _edits_and_tests(8, tests=3).view("repository_evidence", limit=25).data
    # The window pages the bounded rows; the headline counts every recorded attempt.
    assert data["window"]["total_changes"] == 5 and data["window"]["total_tests"] == 2
    assert data["window"]["next_offset"] is None
    assert data["changes"]["coverage"]["change_attempts"] == 8 and data["changes"]["coverage"]["rows_truncated"]
    assert data["verification"]["scope"]["total_rows"] == 3
    html = render_repository_evidence(data)
    assert "8 recorded changes · 3 recorded tests" in html
    assert "This view reached its recorded evidence limit." in html


def test_multiedit_and_notebook_fragments_validate_and_render():
    steps = [{"role": "user", "text_preview": "Edit the module and the notebook.", "cwd": "/workspace"}]
    for tool in (_tool("MultiEdit", "multi", {"file_path": "/workspace/src/a.py", "edits": [
                     {"old_string": "a = 1", "new_string": "a = 2"}, {"old_string": "b = 1", "new_string": "b = 2"}]}),
                 _tool("NotebookEdit", "notebook", {"notebook_path": "/workspace/nb/a.ipynb", "cell_id": "cell-1",
                                                    "new_source": "print(<cell>)", "edit_mode": "insert"})):
        steps.append({**_step(tool), "cwd": "/workspace"})
    document = tv.Trajectory.from_steps(steps, format="claude_code").view("repository_evidence").to_dict()
    jsonschema.Draft202012Validator(tv.view_schema("repository_evidence")).validate(document)
    rows = document["data"]["changes"]["rows"]
    assert [[fragment["kind"] for fragment in row["fragments"]] for row in rows] == [["replace", "replace"],
                                                                                     ["notebook_cell"]]
    html = render_repository_evidence(document["data"])
    assert "nb/a.ipynb" in html and "print(&lt;cell&gt;)" in html and "b = 2" in html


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


_RULE = "-" * 70
_IMPORT_ERROR = ("E\n" + "=" * 70 + "\nERROR: test_missing (unittest.loader._FailedTest.test_missing)\n" + _RULE
                 + "\nImportError: Failed to import test module: test_missing\n"
                 + "ModuleNotFoundError: No module named 'missing_dependency'\n\n" + _RULE
                 + "\nRan 1 test in 0.000s\n\nFAILED (errors=1)")


def _verification_labels(command, output, code):
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Run the test suite."},
                                    _step(_tool("bash", "test-run", {"command": command},
                                                output=output, metadata={"exit_code": code}))])
    data = run.view("repository_evidence").data
    html = render_repository_evidence(data)
    cells = re.findall(r"<td>(.*?)</td>", html.split("Recorded verification evidence", 1)[1], re.S)
    return data["verification"]["rows"][0]["summary"], re.findall(r'data-tv-i18n-en="([^"]*)"', cells[1])


# unittest's "Ran N" total also counts skipped tests and failed imports, so the
# cell names it as the runner's total and shows execution only when it is known.
@pytest.mark.parametrize("command,output,code,expected", [
    ("python -m unittest", f"....\n{_RULE}\nRan 4 tests in 0.004s\n\nOK", 0,
     ["Exit code 0", "4 executed", "Runner total: 4 (including skipped)"]),
    ("python -m unittest", f"...s\n{_RULE}\nRan 4 tests in 0.004s\n\nOK (skipped=1)", 0,
     ["Exit code 0", "3 executed", "Runner total: 4 (including skipped)", "1 skipped"]),
    ("python -m unittest",
     f"xu\n{_RULE}\nRan 2 tests in 0.002s\n\nFAILED (expected failures=1, unexpected successes=1)", 1,
     ["Exit code 1", "2 executed", "Runner total: 2 (including skipped)", "1 expected failures",
      "1 unexpected passes"]),
    ("python runtests.py", f"F.E\n{_RULE}\nRan 3 tests in 0.003s\n\nFAILED (failures=1, errors=1)", 1,
     ["Exit code 1", "Runner total: 3 (including skipped)", "1 failed", "1 errors"]),
    ("python manage.py test", f"ss\n{_RULE}\nRan 2 tests in 0.002s\n\nOK (skipped=2)", 0,
     ["Exit code 0", "No tests executed", "Runner total: 2 (including skipped)", "2 skipped"]),
    ("python -m unittest", _IMPORT_ERROR, 1,
     ["Exit code 1", "Runner total: 1 (including skipped)", "1 errors"]),
], ids=["ok", "skipped", "expected-and-unexpected", "runtests-failures-and-errors", "manage-all-skipped",
        "import-error"])
def test_unittest_summary_counts_render(command, output, code, expected):
    summary, labels = _verification_labels(command, output, code)
    assert summary["status"] == "reported" and summary["runner"] == "unittest"
    assert labels == expected
    assert translate("Runner total: {count} (including skipped)", "zh-CN", count=4) == "测试运行器总数：4（含跳过项）"
    assert translate("{count} executed", "zh-CN", count=3) == "3 项已执行"


@pytest.mark.parametrize("output,code,expected", [
    ("3 passed, 1 skipped in 0.12s", 0, ["Exit code 0", "3 passed", "1 skipped"]),
    ("============ no tests ran in 0.01s ============", 5, ["Exit code 5", "No tests executed"]),
], ids=["passed-and-skipped", "no-tests-ran"])
def test_pytest_summary_counts_render_without_runner_total(output, code, expected):
    summary, labels = _verification_labels("pytest -q", output, code)
    assert summary["status"] == "reported" and summary["runner"] == "pytest"
    assert labels == expected


_CLAUDE_CODE_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "native_claude_code" / "astropy__astropy-13033.jsonl"


# These piped pytest calls record no exit code. Claude Code cancelled two with
# their parallel batch (tool status "error") and recorded six as successful calls.
def test_recorded_tool_error_is_visible_without_exit_code():
    html = render_repository_evidence(tv.load(_CLAUDE_CODE_FIXTURE).view("repository_evidence").data)
    cells = re.findall(r"<tr><td>.*?</td><td>(.*?)</td>", html.split("Recorded verification evidence", 1)[1], re.S)
    statuses = []
    for cell in cells:
        first, status, last = re.findall(r'data-tv-i18n-en="([^"]*)"', cell)
        assert (first, last) == ("Exit code not recorded", "Runner summary not attributable")
        statuses.append(status)
    assert Counter(statuses) == {"Recorded tool status: error": 2, "Recorded tool status: success": 6}
    assert translate("Recorded tool status: {status}", "zh-CN", status="error") == "记录的工具状态：error"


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
