"""Tasks rendering and private downloads share canonical evidence safely."""

import json
from html.parser import HTMLParser
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace

import pytest

from agent_trajviz.insight.presenters import tasks
from agent_trajviz.insight.ui import tasks_tab, upload
from agent_trajviz.insight.ui.shared import record_latest_run


def _usage(tokens=100, *, observed=1, missing=0):
    return {"tokens": tokens, "observed": observed, "partial": 0, "missing": missing,
            "cached_input": 30, "cached_input_observed": observed}


def _report():
    ref = {"workflow_index": 2, "step_position": 1}
    evidence = {
        "summary": {"tool_calls": 2},
        "files": [{"path": "src/cache.py", "actions": ["WRITE"], "step_indices": [2],
                   "attempts": 1, "succeeded": 0, "failed": 0, "unknown": 1}],
        "tests": [{"command": "pytest tests/test_cache.py -q", "exit_code": 0, "counts": None,
                   "summary_status": "unknown", "status": "unknown", "source_ref": ref}],
        "failures": [], "recovery": [], "latest_reply": {"text": "Done according to the agent.", "source_ref": ref},
        "outcome": {"status": "not_established", "official_result": {"status": "not_recorded"},
                    "tests": {"runs": 1, "passed_summaries": 0, "failed_summaries": 0, "unknown_summaries": 1}},
        "advisory": {"status": "review", "execution": "not_run"},
        "followup": [{"text": "Run the integration checks", "source_ref": ref, "command": None}],
    }
    return {"tasks": [{"id": "task-1", "prompt": "Fix the cache", "prompt_step": 1,
                       "prompt_ref": {"workflow_index": 1}, "usage": _usage(), "evidence": evidence}],
            "usage": _usage(), "unassigned_usage": _usage(0, observed=0)}


def _run():
    # Deliberately has conflicting raw details: presentation must use the
    # canonical report and never re-inspect or open this missing source file.
    return SimpleNamespace(steps=[{"index": 1}, {"index": 2, "tool_calls": [{"input": {"path": "wrong.py"}}]}],
                           source="/does/not/exist.jsonl")


def test_presenter_uses_only_canonical_evidence_and_keeps_outcome_dimensions():
    rendered = tasks.build_tasks_html(_run(), _report())
    assert "src/cache.py" in rendered and "wrong.py" not in rendered
    assert "Task outcome not independently established" in rendered
    assert "Exit code 0" in rendered and "Test summary not established" in rendered
    assert "without an attributed summary" in rendered
    assert "Task completed" not in rendered
    assert "Tool outcomes: 0 success, 0 failed, 1 unknown" in rendered
    assert "href='#tv-position-1'" in rendered


def test_bilingual_prose_keeps_recorded_prompt_command_and_reply_literal():
    report = _report()
    task = report["tasks"][0]
    task["prompt"] = 'Keep <widget> & "raw" English'
    task["evidence"]["latest_reply"]["text"] = "原始回复 <literal>"
    rendered = tasks.build_tasks_html(_run(), report)
    assert 'data-tv-i18n-zh="任务 1"' in rendered
    assert "任务结果尚未经过独立确认" in rendered
    assert "Keep &lt;widget&gt; &amp; &quot;raw&quot; English" in rendered
    assert "原始回复 &lt;literal&gt;" in rendered
    assert "pytest tests/test_cache.py -q" in rendered
    assert '<widget>' not in rendered and '<literal>' not in rendered


def test_exact_source_position_remains_routable_when_legacy_index_is_ambiguous():
    run = SimpleNamespace(steps=[{"index": 1}, {"index": 2}, {"index": 2}])
    report = _report()
    report["tasks"][0]["evidence"]["tests"][0]["source_ref"]["workflow_index"] = None
    rendered = tasks.build_tasks_html(run, report)
    assert "href='#tv-position-0'" in rendered
    assert "href='#tv-position-1'" in rendered
    assert "href='#tv-position-2'" not in rendered
    assert "tvGotoWorkflowStep(" not in rendered


def test_file_test_associations_keep_failed_attempts_and_unverified_revision_explicit():
    report = _report()
    evidence = report["tasks"][0]["evidence"]
    evidence["files"][0]["related_tests"] = [
        {"relation": "named_test_target", "source_ref": {"workflow_index": 2}},
    ]
    evidence["tests"][0].update(
        test_targets=["tests/test_cache.py::test_hit"],
        preceding_writes=[{"path": "src/cache.py", "recorded_outcome": "failed",
                           "source_ref": {"workflow_index": 1}}],
        revision_status="not_recorded",
    )
    rendered = tasks.build_tasks_html(_run(), report)
    assert "Named test target" in rendered
    assert "tests/test_cache.py::test_hit" in rendered
    assert "Earlier recorded task writes" in rendered
    assert "tool-reported failure" in rendered and "工具报告失败" in rendered
    assert "The tested code revision is not recorded" in rendered
    assert "href='#tv-position-0'" in rendered
    assert "covers src/cache.py" not in rendered


def test_result_source_and_capture_coverage_remain_visible():
    report = _report()
    evidence = report["tasks"][0]["evidence"]
    evidence["tests"][0]["result_source_ref"] = {"workflow_index": 3, "step_position": 2}
    evidence["coverage"] = {"tool_outputs": {"observed": 0, "total": 2},
                            "test_summaries": {"observed": 0, "total": 1}}
    run = _run()
    run.steps.append({"index": 3})
    rendered = tasks.build_tasks_html(run, report)
    assert "href='#tv-position-2'" in rendered
    assert "0/2 tool outputs" in rendered and "0/1 test summaries" in rendered
    assert "已捕获字段" in rendered


def test_detail_and_task_preview_caps_do_not_change_accounting(monkeypatch):
    monkeypatch.setattr(tasks, "_DETAIL_LIMIT", 2)
    monkeypatch.setattr(tasks, "_TASK_LIMIT", 1)
    report = _report()
    first = report["tasks"][0]
    first["evidence"]["tests"] *= 3
    report["tasks"].append({**first, "id": "task-2"})
    rendered = tasks.build_tasks_html(_run(), report)
    assert "Showing 2 of 3 rows" in rendered
    assert "Showing 1 of 2 task cards" in rendered
    assert "100 observed tokens" in rendered
    assert 'id="session-task-2"' not in rendered and "id='session-task-2'" not in rendered
    assert len(report["tasks"]) == 2 and len(first["evidence"]["tests"]) == 3


def test_navigation_distinguishes_zero_missing_and_lower_bound():
    assert tasks._nav_usage(_usage(0)) == "0"
    assert tasks._nav_usage(_usage(0, observed=0, missing=1)) == "—"
    assert tasks._nav_usage(_usage(100, missing=1)) == "≥ 100"


def test_usage_breakdown_keeps_unknown_zero_and_derived_components_separate():
    rendered = tasks._breakdown({
        "input": {"tokens": 0, "observed": 1, "derived": 0, "missing": 0},
        "fresh_input": {"tokens": 12, "observed": 0, "derived": 1, "missing": 0},
        "output": {"tokens": None, "observed": 0, "derived": 0, "missing": 1},
    })
    assert "<strong>0</strong>" in rendered and "<strong>12</strong>" in rendered
    assert "Derived fresh input" in rendered and "Unavailable" in rendered
    assert "1 missing" in rendered and "not added again to the total" in rendered


def test_usage_details_are_collapsed_while_headline_totals_and_cache_stay_visible():
    report = _report()
    breakdown = {"input": {"tokens": 70, "observed": 1, "derived": 0, "missing": 0}}
    report["usage_breakdown"] = breakdown
    report["tasks"][0]["usage_breakdown"] = breakdown
    rendered = tasks.build_tasks_html(_run(), report)

    class DetailsParser(HTMLParser):
        def __init__(self):
            super().__init__()
            self.usage_details = []

        def handle_starttag(self, tag, attrs):
            values = dict(attrs)
            if tag == "details" and "task-usage" in values.get("class", "").split():
                self.usage_details.append(values)

    parser = DetailsParser()
    parser.feed(rendered)
    assert len(parser.usage_details) == 2
    assert all("open" not in detail for detail in parser.usage_details)
    assert "Usage breakdown" in rendered and "用量明细" in rendered
    article = rendered.split("<article", 1)[1]
    assert article.index("100 observed tokens") < article.index("<details class='task-usage'>")
    assert article.index("30 cached input tokens") < article.index("<details class='task-usage'>")


def test_partial_totals_note_and_output_excerpt_are_explicit_in_both_languages():
    report = _report()
    report["tasks"][0]["evidence"]["tests"][0]["output_excerpt"] = "A bounded runner output"
    rendered = tasks.build_tasks_html(_run(), report)
    assert "do not add it again to complete reported totals" in rendered
    assert "Partial totals remain lower bounds" in rendered and "不完整总量仍是下限" in rendered
    assert "Cached input is already included in those totals" not in rendered
    assert "Recorded output excerpt" in rendered and "记录中的输出片段" in rendered
    assert "A bounded runner output" in rendered


class _DownloadRun:
    def __init__(self, marker, started=None, release=None):
        self.steps = [{"index": 0}]
        self.marker = marker
        self.started, self.release = started, release

    def view(self, key):
        assert key == "session_tasks"
        if self.started:
            self.started.set()
            assert self.release.wait(5)
        return SimpleNamespace(to_dict=lambda: {"id": key, "data": {"marker": self.marker}})


@pytest.fixture
def export_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(upload.gr.utils, "get_upload_folder", lambda: str(tmp_path))
    monkeypatch.setattr(upload, "_last_temp_export_dirs", {})
    yield tmp_path
    upload._cleanup_temp_exports()
    for session in ("tasks-one", "tasks-two"):
        record_latest_run(session, None)


def _request(session="tasks-one"):
    return SimpleNamespace(session_hash=session)


def test_download_stages_canonical_json_and_clear_is_scoped_to_kind_and_session(export_cache):
    one, two = _DownloadRun("one"), _DownloadRun("two")
    record_latest_run("tasks-one", one)
    record_latest_run("tasks-two", two)
    first = Path(tasks_tab.prepare_tasks_download(one, _request())["value"])
    second = Path(tasks_tab.prepare_tasks_download(two, _request("tasks-two"))["value"])
    assert json.loads(first.read_text()) == {"id": "session_tasks", "data": {"marker": "one"}}

    def write(directory):
        path = Path(directory) / "report.html"
        path.write_text("keep this")
        return str(path)

    other = Path(upload.stage_gradio_download(write, request=_request())["value"])
    record_latest_run("tasks-one", None)
    cleared = tasks_tab.prepare_tasks_download(None, _request())
    assert cleared["value"] is None and not cleared["interactive"]
    assert not first.exists() and second.exists() and other.exists()


def test_stale_export_cannot_replace_or_delete_a_newer_download(export_cache):
    started, release = Event(), Event()
    first = _DownloadRun("old", started, release)
    second = _DownloadRun("new")
    record_latest_run("tasks-one", first)
    results = {}
    old = Thread(target=lambda: results.update(old=tasks_tab.prepare_tasks_download(first, _request())))
    old.start()
    assert started.wait(5)
    record_latest_run("tasks-one", second)
    new = Thread(target=lambda: results.update(new=tasks_tab.prepare_tasks_download(second, _request())))
    new.start()
    release.set()
    old.join(5)
    new.join(5)
    assert not old.is_alive() and not new.is_alive()
    assert "value" not in results["old"]
    path = Path(results["new"]["value"])
    assert path.exists() and json.loads(path.read_text())["data"]["marker"] == "new"
    # An old clear event must not disarm or unlink the new selection.
    assert "value" not in tasks_tab.prepare_tasks_download(None, _request())
    assert path.exists()


def test_download_failure_disarms_and_removes_previous_task_export(export_cache):
    run = _DownloadRun("first")
    record_latest_run("tasks-one", run)
    previous = Path(tasks_tab.prepare_tasks_download(run, _request())["value"])

    class Broken(_DownloadRun):
        def view(self, key):
            raise ValueError("broken view")

    broken = Broken("broken")
    record_latest_run("tasks-one", broken)
    result = tasks_tab.prepare_tasks_download(broken, _request())
    assert result["value"] is None and result["interactive"] is False
    assert not previous.exists()
    assert not list(export_cache.glob("trajviz-tasks-*"))


def test_unknown_download_kind_cannot_cleanup_other_directories(export_cache):
    with pytest.raises(ValueError, match="unknown export temp prefix"):
        upload.clear_staged_download(prefix="anything-", request=_request())


def test_empty_load_always_disarms_task_download():
    empty = tasks_tab.pack_load()
    assert "Load a session" in empty["session_tasks_html"]
    assert empty["session_tasks_export"]["value"] is None
    assert empty["session_tasks_export"]["interactive"] is False
