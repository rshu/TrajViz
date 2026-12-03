"""Revalidated task snapshots and draft edits with bounded work."""
from __future__ import annotations

import copy

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import task_evidence
from agent_trajviz.insight.task_definitions import TaskDefinitionsError
from agent_trajviz.insight.tasks import analyze_session_tasks
from agent_trajviz.insight.ui import task_review
from test_task_review_ui import applied, call, editor as editor, initial, run_with_units, staged


def _record(monkeypatch, module, name):
    """Record the run each call of a module function receives, keeping its result."""
    runs = []
    function = getattr(module, name)

    def recorded(run, *args, **kwargs):
        runs.append(run)
        return function(run, *args, **kwargs)

    monkeypatch.setattr(module, name, recorded)
    return runs


def _definitions(run, pin):
    return {"type": "agent-trajviz-task-definitions", "schema_version": 1,
            "source": {"snapshot_sha256": pin, "step_count": len(run.steps)},
            "groups": [{"id": "pinned", "title": "Pinned requests", "prompt_positions": [0, 2]}]}


def test_direct_task_analysis_stays_uncached(monkeypatch):
    run = run_with_units()
    builds = _record(monkeypatch, task_evidence, "build_task_evidence")
    first = analyze_session_tasks(run)
    second = analyze_session_tasks(run)
    # A direct call analyzes the steps itself and reads no per-run report.
    assert len(first["tasks"]) == 3 and len(builds) == 2 * len(first["tasks"])
    assert second == first and second["tasks"][0]["evidence"] is not first["tasks"][0]["evidence"]
    assert "_session_tasks_report" not in vars(tv.Trajectory)


def test_public_pin_and_review_keep_replay_bound_to_exact_steps():
    run = run_with_units()
    pin = run.task_definitions_snapshot_sha256
    document = _definitions(run, pin)
    restored = tv.Trajectory.from_dict(run.to_dict(include_raw=True))
    assert restored.task_definitions_snapshot_sha256 == pin
    assert restored.view("session_tasks", definitions=document).data == run.view("session_tasks", definitions=document).data

    run.steps[-1]["text_preview"] = "Changed normalized response"
    assert run.task_definitions_snapshot_sha256 != pin
    with pytest.raises(TaskDefinitionsError) as error:
        run.view("session_tasks", definitions=document)
    assert error.value.code == "task_definitions_snapshot_mismatch"


def test_stage_split_upload_validate_without_building_evidence(editor, monkeypatch):
    run = run_with_units()
    state, req = initial(run)  # the load renders the Tasks view
    # Definitions applied earlier, as the download offers them for a later upload.
    document = applied(editor, run, staged(editor, run, state, req)["state"], req)["state"]["applied"]
    monkeypatch.setattr(task_review, "_read_upload", lambda *_: copy.deepcopy(document))
    builds = _record(monkeypatch, task_evidence, "build_task_evidence")
    stage = staged(editor, run, state, req, members=(4,), title="Later request")
    after_stage = len(builds)
    split = call(editor, "review_split", run, stage["state"], req)
    after_split = len(builds)
    upload = call(editor, "review_upload", run, split["state"], req, "controlled.json")
    # Editing a draft only checks it against the loaded request units.
    assert (after_stage, after_split, len(builds)) == (0, 0, 0)
    for result in (stage, split, upload):
        assert "Draft changes are not applied." in result["status"]
    assert stage["state"]["draft"]["groups"][0]["prompt_positions"] == [4]
    assert split["state"]["draft"]["groups"] == [] and upload["state"]["draft"] == document


def test_apply_revalidates_the_draft_against_the_current_steps(editor):
    run = run_with_units()
    state, req = initial(run)
    stage = staged(editor, run, state, req)
    preview = call(editor, "review_preview", run, stage["state"], req)
    assert "Preview ready" in preview["status"]

    run.steps[-1]["text_preview"] = "Changed after preview"
    result = call(editor, "review_apply", run, preview["state"], req)
    assert "Task definitions do not match this trajectory." in result["status"]
    assert not editor[2]
