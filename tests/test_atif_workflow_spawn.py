"""Workflow launch links and labels follow embedded document identity."""

from __future__ import annotations

import copy
import html
import json
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.rendering import _spawn_child_key, _spawn_step_map, render_workflow_html
from agent_trajviz.insight.timeline_agents import bind_timeline_agents


def _document(identity: str, steps: list[dict]) -> dict:
    return {"schema_version": "ATIF-v1.8", "session_id": "shared", "trajectory_id": identity,
            "agent": {"name": "Worker", "version": "1"}, "steps": steps}


def _step(step_id: int, source: str = "agent", **values) -> dict:
    return {"step_id": step_id, "source": source, "message": f"Recorded row {step_id}", **values}


def _launch(step_id: int, child: str | None, *, name: str = "delegate_custom") -> dict:
    result = {"source_call_id": "reused", "content": "Recorded delegation"}
    if child:
        result["subagent_trajectory_ref"] = [{"trajectory_id": child}]
    return _step(step_id, tool_calls=[{"tool_call_id": "reused", "function_name": name,
                                       "arguments": {}}], observation={"results": [result]})


def _family(tmp_path: Path, *, ambiguous: bool = False):
    root = _document("root", [_step(1, "user"), _launch(2, "first"), _step(3, "user"),
                               _launch(4, "first" if ambiguous else "second"), _launch(5, None, name="Task")])
    root["subagent_trajectories"] = [
        _document("first", [_step(1, is_copied_context=True), _step(2, "user"), _step(3)]),
        _document("second", [_step(1, "user"), _step(2)]),
        _document("unlinked", [_step(1, "user"), _step(2)]),
    ]
    source = tmp_path / "scoped.json"
    source.write_text(json.dumps(root), encoding="utf-8")
    return tv.load(source)


def _header(rendered: str, index: int) -> str:
    return rendered.split(f'id="wf-card-{index}"', 1)[1].split('<div class="wf-meta">', 1)[0]


def test_explicit_document_launches_win_over_shared_sessions_and_nearby_calls(tmp_path: Path) -> None:
    run = _family(tmp_path)
    before = copy.deepcopy(run.steps)
    links = _spawn_step_map(run.steps)
    assert links == {"atif:/subagent_trajectories/0": 1, "atif:/subagent_trajectories/1": 6}
    assert "shared" not in links
    nearby = next(step["index"] for step in run.steps if step["_atif"]["step_pointer"] == "/steps/4")
    rendered = render_workflow_html(run.steps)
    for step in run.steps:
        pointer = step["_atif"]["document_pointer"]
        if not pointer:
            continue
        header = _header(rendered, step["index"])
        if pointer.endswith("/2"):
            assert "spawned by" not in header  # Container nesting alone proves no launch.
        else:
            expected = 1 if pointer.endswith("/0") else 6
            assert links[_spawn_child_key(step)] == expected
            assert f"spawned by #{expected}" in header
            assert f"tvGotoWorkflowStep({expected})" in header
            assert f"spawned by #{nearby}" not in header
    assert run.steps == before


def test_ambiguous_or_absent_native_launch_is_never_guessed_from_order(tmp_path: Path) -> None:
    run = _family(tmp_path, ambiguous=True)
    assert _spawn_step_map(run.steps) == {}
    assert "spawned by" not in render_workflow_html(run.steps)


def test_duplicate_workflow_parent_identity_does_not_create_an_ambiguous_link(tmp_path: Path) -> None:
    run = _family(tmp_path)
    duplicate = copy.deepcopy(run.steps[1])
    duplicate["index"] = 99
    assert _spawn_step_map([*run.steps, duplicate]) == {"atif:/subagent_trajectories/1": 6}


def test_nested_child_launch_is_scoped_to_its_recorded_parent_document(tmp_path: Path) -> None:
    root = _document("root", [_step(1, "user"), _launch(2, "child")])
    child = _document("child", [_step(1, "user"), _launch(2, "grandchild")])
    child["subagent_trajectories"] = [_document("grandchild", [_step(1, "user"), _step(2)])]
    root["subagent_trajectories"] = [child]
    source = tmp_path / "nested.json"
    source.write_text(json.dumps(root), encoding="utf-8")
    run = tv.load(source)
    assert _spawn_step_map(run.steps) == {
        "atif:/subagent_trajectories/0": 1,
        "atif:/subagent_trajectories/0/subagent_trajectories/0": 3,
    }


def test_child_user_cards_share_their_document_agent_label_without_changing_roles(tmp_path: Path) -> None:
    run = _family(tmp_path)
    _colors, labels, agent_id = bind_timeline_agents(run.steps)
    rendered = render_workflow_html(run.steps)
    assert agent_id(run.steps[0]) == ""  # Actual root requests keep the main lane.
    for step in run.steps:
        if step["role"] != "user" or not step["is_sub_agent"]:
            continue
        siblings = [row for row in run.steps if row["thread_id"] == step["thread_id"] and row["role"] == "assistant"]
        assert agent_id(step) == agent_id(siblings[-1]) != ""
        assert labels[agent_id(step)] != "main"
        header = _header(rendered, step["index"])
        assert html.escape(labels[agent_id(step)]) in header
        assert 'data-wf-role="task"' in header
        assert step["role"] == "user"


@pytest.mark.parametrize("include_raw", [False, True])
def test_workflow_document_launches_and_labels_survive_portable_export(tmp_path: Path, include_raw: bool) -> None:
    run = _family(tmp_path)
    replay = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=include_raw))))
    assert _spawn_step_map(replay.steps) == _spawn_step_map(run.steps)
    assert render_workflow_html(replay.steps) == render_workflow_html(run.steps)


def test_long_145_step_workflow_links_every_child_to_its_actual_launcher(tmp_path: Path) -> None:
    pytest.importorskip("gradio_client")
    from test_atif_long_workflow import build_long_atif

    run = tv.load(build_long_atif(tmp_path))
    before = run.view("session_tasks").data
    assert [task["usage"]["tokens"] for task in before["tasks"]] == [63405, 104805, 140360]
    links = _spawn_step_map(run.steps)
    assert links == {"atif:/subagent_trajectories/0": 14, "atif:/subagent_trajectories/1": 65}
    rendered = render_workflow_html(run.steps)
    _colors, labels, agent_id = bind_timeline_agents(run.steps)
    for step in run.steps:
        if not step["is_sub_agent"]:
            continue
        expected = 14 if step["_atif"]["document_pointer"].endswith("/0") else 65
        assert links[_spawn_child_key(step)] == expected
        header = _header(rendered, step["index"])
        assert f"spawned by #{expected}" in header
        assert f"tvGotoWorkflowStep({expected})" in header
        if step["role"] == "user":
            assert labels[agent_id(step)] != "main"
            assert html.escape(labels[agent_id(step)]) in header
    assert run.view("session_tasks").data == before
    assert run.metrics["tokens"]["total"] == 308570
