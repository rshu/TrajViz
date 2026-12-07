"""Expected shell no-match exits agree across derived analysis surfaces."""
from __future__ import annotations

import copy

import pytest

import agent_trajviz as tv
from agent_trajviz.converge.canonical import assign_effect_labels, canonicalize_steps
from agent_trajviz.insight.metrics import _compute_command_metrics
from agent_trajviz.insight.review_notes import review_snapshot_sha256
from agent_trajviz.insight.workflow_diagnostics import build_workflow_diagnostics


def _call(**changes):
    return {
        "tool_name": "shell", "status": "completed",
        "input": {"command": "grep needle file"}, "output": "",
        "metadata": {"exit": 1}, **changes,
    }


def _run(call):
    return tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "Inspect"}]},
        *[{"role": "assistant", "tool_calls": [copy.deepcopy(call)]} for _ in range(3)],
    ])


def _pins(run):
    return (
        run.request_capture_snapshot_sha256, run.task_definitions_snapshot_sha256,
        run.wait_capture_snapshot_sha256, review_snapshot_sha256(run),
    )


@pytest.mark.parametrize("output", ["", "(no output)\nExited with code 1"])
def test_search_misses_agree_without_changing_recorded_rows_or_snapshot_pins(output):
    run = _run(_call(output=output))
    before, pins = copy.deepcopy(run.to_dict(include_raw=True)), _pins(run)
    assert [step["error_count"] for step in run.steps] == [0, 1, 1, 1]

    metrics = _compute_command_metrics(run.steps)
    assert metrics == {"command_success_rate": 1.0, "command_call_count": 3, "command_failures": 0}
    actions = canonicalize_steps(run.steps)
    assign_effect_labels(actions, run.steps)
    actions = [action for action in actions if action.action_type != "REASON"]
    assert len(actions) == 3
    assert all(action.effect_label == "unknown" for action in actions)
    report = build_workflow_diagnostics(run)
    assert [(row["kind"], row["operation_count"]) for row in report["rows"]] == [
        ("repeated_empty_search", 3),
    ]

    assert run.to_dict(include_raw=True) == before
    assert _pins(run) == pins
    assert all(step["tool_calls"][0]["metadata"]["exit"] == 1 for step in run.steps[1:])


@pytest.mark.parametrize("changes", [
    {"status": "error"},
    {"error": "Recorded command error"},
    {"metadata": {"exit": 2}},
    {"metadata": {"exit": 1, "stderr": "Recorded diagnostic"}},
    {"metadata": {"exit": 1, "output_available": False}},
    {"input": {"command": "grep needle file | head"}},
])
def test_real_failure_evidence_keeps_precedence_in_all_derived_paths(changes):
    run = _run(_call(**changes))
    assert _compute_command_metrics(run.steps)["command_failures"] == 3
    actions = canonicalize_steps(run.steps)
    assign_effect_labels(actions, run.steps)
    actions = [action for action in actions if action.action_type != "REASON"]
    assert all(action.effect_label == "failed" for action in actions)
    assert [(row["kind"], row["operation_count"]) for row in build_workflow_diagnostics(run)["rows"]] == [
        ("repeated_failed_invocation", 3),
    ]


def test_workflow_diagnostics_keeps_conflicting_primary_exit_failure():
    run = _run(_call(metadata={"exit": 1, "exit_code": 2}))
    assert [row["kind"] for row in build_workflow_diagnostics(run)["rows"]] == ["repeated_failed_invocation"]


def test_command_exit_none_and_zero_keep_their_legacy_accounting():
    steps = [{"tool_calls": [_call(metadata={"exit": None}), _call(metadata={"exit": 0})]}]
    assert _compute_command_metrics(steps) == {
        "command_success_rate": 1.0, "command_call_count": 2, "command_failures": 0,
    }
