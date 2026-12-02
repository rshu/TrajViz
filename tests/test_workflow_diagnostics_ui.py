"""Public workflow observations and their on-demand Diagnostics panel."""
from __future__ import annotations

import copy
import json

from gradio_client import Client
import jsonschema

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.diagnostics import detect_performance_bottlenecks
from agent_trajviz.insight.presenters.issues import _issue_title_html, _localize_issue_text, render_overview_issues_html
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


def _split_workflow(count):
    """Repeated failures whose input and result come from different source records."""
    steps = [{"role": "user", "session_id": "local-recorded", "text_preview": "Inspect recorded workflow."}]
    for index in range(1, count + 1):
        step = _attempt(index, "bash", {"command": "python -m pytest tests/test_split.py"}, "Recorded failure",
                        failed=True)
        facts = step["tool_calls"][0]["metadata"]["field_evidence"]
        for field in ("tool_outputs", "tool_outcomes"):
            facts[field] = field_evidence("observed", basis="controlled_recording",
                                          source_refs=[{"raw_index": 1000 + index}])
        steps.append(step)
    return tv.Trajectory.from_steps(steps, format="opencode").view("workflow_diagnostics").to_dict()


def _finding_html(report):
    # The phase table links its own positions; inspect only the finding.
    html = render_workflow_diagnostics(report)
    return html[html.index("<article>"):html.index("</article>")]


def test_finding_links_every_operation_position_beyond_the_reference_preview():
    report = _split_workflow(3)["data"]
    row, = report["rows"]
    assert row["source_ref_count"] == 6 and row["source_refs_truncated"] == 2
    article = _finding_html(report)
    assert all(f"href='#tv-position-{position}'" in article for position in (1, 2, 3))
    assert "more recorded" not in article


def test_finding_discloses_positions_beyond_the_position_preview():
    report = _split_workflow(25)["data"]
    article = _finding_html(report)
    assert "href='#tv-position-20'" in article and "href='#tv-position-21'" not in article
    assert "5 more recorded positions" in article
    assert translate("{count} more recorded positions", "zh-CN", count=5) == "另有 5 个记录位置"
    row, = report["rows"]
    assert row["step_positions"] == list(range(1, 21)) and row["step_positions_truncated"] == 5


def test_finding_positions_are_part_of_the_view_schema():
    view = _split_workflow(3)
    schema = jsonschema.Draft202012Validator(tv.view_schema("workflow_diagnostics"))
    schema.validate(view)
    for field in ("step_positions", "step_positions_truncated"):
        incomplete = copy.deepcopy(view)
        incomplete["data"]["rows"][0].pop(field, None)
        assert not schema.is_valid(incomplete), field
    oversized = copy.deepcopy(view)
    oversized["data"]["rows"][0]["step_positions"] = list(range(21))
    assert not schema.is_valid(oversized)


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


_TOOL_TIME_TITLE = "Long recorded tool time: {label} ({seconds}s)"
_TOOL_TIME_WHY = ("Recorded tool durations are the largest measured component. Exclusive wait and the cause "
                  "of the duration are unknown.")


def _assert_localized_tool_time_card(issue, label, seconds):
    title, detail, why = _localize_issue_text(issue)
    assert title == translate(_TOOL_TIME_TITLE, "zh-CN", label=label, seconds=seconds)
    assert title.startswith("记录中的工具耗时较长：")
    assert why == translate(_TOOL_TIME_WHY, "zh-CN") != _TOOL_TIME_WHY
    assert f'data-tv-i18n="{_TOOL_TIME_TITLE}"' in _issue_title_html(issue.title)
    return detail


def test_localize_long_tool_time_card_whose_target_spans_lines():
    # A tool target is the first 50 characters of the command, newlines included.
    label = "Bash: cd /repo &&\n  pytest -x tests"
    issue = OverviewIssue(kind="bottleneck", title=f"Long recorded tool time: {label} (19.0s)", detail="",
                          steps=(4,), source_id="bottleneck:tool:0:4", why=_TOOL_TIME_WHY)
    _assert_localized_tool_time_card(issue, label, "19.0")


def test_detected_multi_line_command_card_renders_in_chinese():
    command = "cd /repo &&\n  pytest -x tests"
    steps = [{"index": index, "role": "assistant", "duration": 2.0, "tool_calls": []} for index in range(4)]
    steps.append({"index": 4, "role": "assistant", "duration": 21.0, "tool_calls": [
        {"tool_name": "Bash", "input": {"command": command}, "status": "success", "duration_ms": 19_000}]})
    found, = detect_performance_bottlenecks(steps, [{"index": index, "idle_before_s": 0} for index in range(5)])
    assert found["cause"] == "tool" and "\n" in found["title"] and found["why"] == _TOOL_TIME_WHY
    issue = OverviewIssue(kind="bottleneck", title=found["title"], detail=found["detail"], why=found["why"],
                          steps=(4,), source_id="bottleneck:tool:0:4")
    detail = _assert_localized_tool_time_card(issue, f"Bash: {command}", "19.0")
    assert "用于执行工具" in detail and "未归因的步骤耗时" in detail
    card = render_overview_issues_html([issue])
    assert 'data-tv-i18n-zh="记录中的工具耗时较长：Bash: cd /repo &amp;&amp;\n  pytest -x tests（19.0 秒）"' in card
    assert f'data-tv-i18n-zh="{translate(_TOOL_TIME_WHY, "zh-CN")}"' in card


def test_served_matching_file_reads_retain_exact_positions_and_unknown_cause(tasks_dashboard, tmp_path):
    arguments = {"filePath": "src/parser.py", "offset": 1, "limit": 20}
    steps = [{"role": "user", "session_id": "local-recorded", "text_preview": "Inspect recorded file reads."}]
    steps.extend(_attempt(index, "read", arguments, output)
                 for index, output in enumerate(("same exact result", "other result", "same exact result"), 1))
    run = tv.Trajectory.from_steps(steps, format="opencode")
    view = run.view("workflow_diagnostics").to_dict()
    jsonschema.Draft202012Validator(tv.view_schema("workflow_diagnostics")).validate(view)
    row, = view["data"]["rows"]
    assert row["kind"] == "repeated_matching_read"
    assert row["evidence"]["outputs"] == "observed" and row["cause_status"] == "unknown"
    assert len(row["result_sha256"]) == 64
    assert [ref["step_position"] for ref in row["source_refs"]] == [1, 3]
    suggestions = run.view("diagnostic_recommendations").data
    assert suggestions["coverage"]["diagnostic_findings"] == 1 and suggestions["rows"] == []
    assert translate("Repeated file reads with matching results", "zh-CN") == "结果相同的重复文件读取"

    path = tmp_path / "matching-reads.json"
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    viewer = Client(tasks_dashboard.local_url, verbose=False)
    _load(tasks_dashboard, viewer, path)
    report = _session_review(tasks_dashboard, viewer, "inspect_workflow_diagnostics")["workflow-observations-result"]
    assert "Repeated file reads with matching results" in report
    assert "#tv-position-1" in report and "#tv-position-3" in report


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
