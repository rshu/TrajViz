"""Tasks and AWE cite immutable full-snapshot positions, independent of labels."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
from types import SimpleNamespace

import pytest

from agent_trajviz import awe
from agent_trajviz.awe.inspection_render import inspection_html
from agent_trajviz.insight.presenters.tasks import build_tasks_html
from test_awe_trajectory_inspection import call, run, step
from test_tasks_ui import _report


class _PositionLinks(HTMLParser):
    def __init__(self, rendered):
        super().__init__()
        self.positions = []
        self.feed(rendered)

    def handle_starttag(self, tag, attrs):
        target = dict(attrs).get("href", "")
        if tag == "a" and target.startswith("#tv-position-"):
            self.positions.append(int(target.removeprefix("#tv-position-")))


def _positions(rendered):
    return set(_PositionLinks(rendered).positions)


def test_tasks_preserve_exact_file_test_result_recovery_and_reply_coordinates():
    sample = SimpleNamespace(steps=[{"index": 7}, {"index": 7}, {"index": 99}, {"index": 7}])
    report = _report()
    task = report["tasks"][0]
    task["prompt_ref"] = {"workflow_index": None, "step_position": 0}
    evidence = task["evidence"]
    evidence["files"][0].update(step_indices=[], step_positions=[1, 3], events=[
        {"source_ref": {"workflow_index": None, "step_position": 1}},
        {"source_ref": {"workflow_index": None, "step_position": 3}},
    ])
    evidence["tests"][0].update(source_ref={"workflow_index": None, "step_position": 1},
                                result_source_ref={"workflow_index": 99, "step_position": 2})
    evidence["latest_reply"]["source_ref"] = {"workflow_index": None, "step_position": 3}
    evidence["followup"] = []
    evidence["recovery"] = [{"command": "pytest tests/test_cache.py", "source_ref": {"step_position": 1},
                             "recovery_source_ref": {"step_position": 3}, "recovery_workflow_index": None}]
    before = copy.deepcopy(report)
    rendered = build_tasks_html(sample, report)
    assert _positions(rendered) == {0, 1, 2, 3}
    assert "#tv-step-7" not in rendered and "tvGotoWorkflowStep(" not in rendered
    assert report == before


def test_tasks_link_late_rows_and_resolve_only_unique_legacy_indices():
    sample = SimpleNamespace(steps=[{"index": 8}] * 2105)
    sample.steps[2050] = {"index": 60000}
    report = _report()
    task = report["tasks"][0]
    task["prompt_ref"] = {"workflow_index": 8}
    task["evidence"]["files"] = []
    task["evidence"]["tests"][0]["source_ref"] = {"step_position": 2104, "workflow_index": None}
    task["evidence"]["latest_reply"]["source_ref"] = {"workflow_index": 60000}
    task["evidence"]["followup"] = []
    assert _positions(build_tasks_html(sample, report)) == {2050, 2104}


@pytest.mark.parametrize("position", [-1, 3, True, "1", {}, []])
def test_invalid_exact_task_position_does_not_fall_back_to_another_row(position):
    sample = SimpleNamespace(steps=[{"index": 1}, {"index": 2}])
    report = _report()
    task = report["tasks"][0]
    task["prompt_ref"] = {"step_position": position, "workflow_index": 1}
    evidence = task["evidence"]
    evidence.update(files=[], tests=[], latest_reply=None, followup=[], failures=[], recovery=[])
    assert not _positions(build_tasks_html(sample, report))


def test_awe_duplicate_native_indices_keep_scoped_call_result_and_recovery_positions():
    sample = run(step(7, [call(code=1, output="1 failed in 0.02s")]),
                 step(7, [call(code=0)]), step(99, [call("cat src/app.py", name="Read")]))
    before = copy.deepcopy(sample.steps)
    report = awe.inspect_trajectory(sample)
    assert report["workflow_indices"] == [99]
    assert report["workflow_positions"] == [0, 1, 2]
    assert report["failures"][0]["workflow_index"] is None
    assert report["failures"][0]["step_position"] == 0
    assert report["failures"][0]["result_step_position"] == 0
    assert report["recovery"][0]["step_positions"] == [0, 1]
    assert report["recovery"][0]["recovery_step_position"] == 1
    assert [row["step_position"] for row in report["tests"]] == [0, 1]
    assert report["files"][0]["step_positions"] == [2]
    assert {0, 1, 2} <= _positions(inspection_html(report))
    assert sample.steps == before


def test_awe_late_file_test_failure_timing_and_finding_links_use_full_positions():
    rows = [step(7) for _ in range(2105)]
    rows[2104] = step(7, [call(code=1, output="1 failed in 0.02s"), call("cat src/late.py", name="Read", identity="read")],
                      duration=18, timing_source="recorded")
    report = awe.inspect_trajectory(run(*rows))
    assert report["workflow_indices"] == []
    assert report["files"][0]["step_positions"] == [2104]
    assert report["timing"][0]["step_position"] == 2104
    assert all(row["step_position"] == 2104 for row in report["tests"] + report["failures"])
    assert any(row["step_positions"] == [2104] for row in report["findings"])
    assert _positions(inspection_html(report)) == {2104}


def test_position_inspection_links_are_inert_for_static_exports_and_invalid_targets():
    report = awe.inspect_trajectory(run(step(9, [call(code=1)])))
    before = copy.deepcopy(report)
    static = inspection_html(report, workflow_links=False)
    assert "Step 0" in static and not _positions(static) and "onclick=" not in static
    report["workflow_positions"] = [-1, True, "0", 999]
    assert not _positions(inspection_html(report))
    assert before["workflow_positions"] == [0]
