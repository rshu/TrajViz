"""A loaded run pins its steps once; direct Tasks analysis and draft edits stay plain work."""
from __future__ import annotations

import copy

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import task_definitions, task_evidence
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


def test_task_definitions_pin_is_memoized_with_its_failure(monkeypatch):
    run = run_with_units()
    pin = task_definitions.task_definitions_snapshot_sha256(run)  # the module function keeps no memo
    document = _definitions(run, pin)
    pins = _record(monkeypatch, task_definitions, "task_definitions_snapshot_sha256")
    assert [run.task_definitions_snapshot_sha256 for _ in range(2)] == [pin, pin]
    for _ in range(2):
        assert run.view("session_tasks", definitions=document).data["reviewed"]["reviewed_units"] == 2
    assert pins == [run]
    # A reloaded copy is another object, so it pins its own steps once.
    restored = tv.Trajectory.from_dict(run.to_dict(include_raw=True))
    assert [restored.task_definitions_snapshot_sha256 for _ in range(2)] == [pin, pin]
    assert pins == [run, restored]

    fresh = run_with_units()
    monkeypatch.setattr(task_definitions, "MAX_STEPS", len(fresh.steps) - 1)
    errors = []
    for _ in range(2):
        for read in (lambda: fresh.task_definitions_snapshot_sha256,
                     lambda: fresh.view("session_tasks", definitions=document)):
            with pytest.raises(TaskDefinitionsError) as error:
                read()
            errors.append(error.value)
    assert [error.code for error in errors] == ["snapshot_limit"] * 4
    assert pins == [run, restored, fresh]
    # Each read raises a new error, so no stored error collects tracebacks.
    assert len({id(error) for error in errors}) == len(errors)


def test_unexpected_pin_errors_are_not_memoized(monkeypatch):
    run = run_with_units()
    pin = task_definitions.task_definitions_snapshot_sha256(run)
    attempts = []

    def interrupted(target, **kwargs):
        attempts.append(target)
        if len(attempts) == 1:
            raise RuntimeError("interrupted")
        return pin

    monkeypatch.setattr(task_definitions, "task_definitions_snapshot_sha256", interrupted)
    with pytest.raises(RuntimeError):
        _ = run.task_definitions_snapshot_sha256
    # Only a reason the steps cannot be pinned is remembered; anything else is retried.
    assert [run.task_definitions_snapshot_sha256 for _ in range(2)] == [pin, pin]
    assert attempts == [run, run]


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
