"""Qualified branch identity, missing captures and causal task accounting."""
from __future__ import annotations

import builtins
import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.rendering import _spawn_child_key, _spawn_step_map, render_workflow_html
from test_atif_workflow_spawn import _document, _launch, _step

FIXTURES = Path(__file__).parent / "fixtures"


def _save(path, native):
    path.write_text(json.dumps(native), encoding="utf-8")
    return path


def _edges(graph):
    return [edge for edge in graph["relations"] if edge["kind"] == "spawns"]


def _task_totals(run):
    data = run.view("session_tasks").data
    return ([task["usage"]["tokens"] for task in data["tasks"]],
            data["unassigned_usage"]["tokens"], data["usage"]["tokens"])


@pytest.mark.parametrize(("source", "expected_rows"), [
    ("claude_current/session-current.jsonl", 6),
    ("codex_current/root.jsonl", 4),
])
def test_native_root_defaults_do_not_materialize_a_phantom_child(source, expected_rows):
    run = tv.load(FIXTURES / source)
    assert len(run.steps) == expected_rows
    graph = run.view("execution_evidence").data
    assert len(graph["contexts"]) == 2
    [branch] = graph["branches"]
    context = next(context for context in graph["contexts"] if context["id"] == branch["context_id"])
    assert context["parent_context_id"] is not None
    assert branch["child_capture_status"] == "captured" and branch["launch_resolution"] == "resolved"
    assert branch["launch_ref"]["step_position"] == 1
    assert not any(reason["code"] == "missing_branch_launch" for reason in graph["coverage"]["incomplete_reasons"])
    assert run.view("session_tasks").data["tasks"][0]["step_positions"] == list(range(expected_rows))
    candidates = {_spawn_child_key(step) for step in run.steps if step.get("is_sub_agent")}
    assert _spawn_step_map(run.steps) == {child: 1 for child in candidates}
    html = render_workflow_html(run.steps)
    assert "spawned by #1" in html and "Possible launch" not in html


def test_atif_missing_child_ref_is_exact_deduplicated_and_inert(tmp_path):
    absent = str(tmp_path / "never-read-child.json")
    launch = _launch(2, "not-in-recording")
    children = launch["observation"]["results"][0]["subagent_trajectory_ref"]
    children[0]["trajectory_path"] = absent
    children.extend((copy.deepcopy(children[0]), {"trajectory_path": absent}))
    path = _save(tmp_path / "native.json", _document("root", [_step(1, "user"), launch]))
    run = tv.load(path)
    before = run.to_dict()
    with patch.object(builtins, "open", side_effect=AssertionError("no source access during projection")):
        graph = run.view("execution_evidence").data
    [edge] = _edges(graph)
    assert edge["from_node_id"] == "call:1:0" and edge["to_node_id"] is None
    assert edge["target_native_identity"] == "not-in-recording" and edge["resolution"] == "missing"
    assert [ref["json_pointer"] for ref in edge["source_refs"]] == [
        f"/steps/1/observation/results/0/subagent_trajectory_ref/{index}" for index in (0, 1)
    ]
    assert all(ref["step_position"] == 1 and ref["tool_call_index"] == 0 for ref in edge["source_refs"])
    assert not edge["blocking_prerequisite"]
    [branch] = graph["branches"]
    assert branch["launch_ref"] == edge["source_refs"][0]
    assert branch["child_capture_status"] == "missing" and branch["own_recorded_usage"] is None
    assert branch["completion_observations"] == []
    assert "missing_child_capture" in graph["critical_path"]["reason_codes"]
    assert absent not in json.dumps(graph)
    assert run.to_dict() == before
    replay = tv.Trajectory.from_dict(before)
    assert _edges(replay.view("execution_evidence").data) == [edge]


def _overlapping_launches(copied):
    old = _launch(2, "child")
    new = _launch(4, "child")
    old.update(is_copied_context=copied, metrics={"prompt_tokens": 100, "completion_tokens": 15, "cached_tokens": 30})
    new.update(metrics={"prompt_tokens": 3, "completion_tokens": 2, "cached_tokens": 0})
    root = _document("root", [_step(1, "user"), old, _step(3, "user"), new])
    root["subagent_trajectories"] = [_document("child", [
        _step(1, is_copied_context=True, metrics={"prompt_tokens": 100, "completion_tokens": 33, "cached_tokens": 32}),
        _step(2, metrics={"prompt_tokens": 8, "completion_tokens": 3, "cached_tokens": 1}),
    ])]
    return root


def test_two_runtime_atif_launches_keep_the_captured_child_ambiguous(tmp_path):
    run = tv.load(_save(tmp_path / "ambiguous.json", _overlapping_launches(False)))
    graph = run.view("execution_evidence").data
    assert [(edge["from_node_id"], edge["resolution"], edge["to_node_id"]) for edge in _edges(graph)] == [
        ("call:1:0", "ambiguous", None), ("call:5:0", "ambiguous", None),
    ]
    assert [edge["source_refs"][0]["json_pointer"] for edge in _edges(graph)] == [
        f"/steps/{position}/observation/results/0/subagent_trajectory_ref/0" for position in (1, 3)
    ]
    [branch] = graph["branches"]
    assert branch["launch_resolution"] == "ambiguous" and branch["child_capture_status"] == "captured"
    assert branch["launch_ref"] is None and branch["missing_or_ambiguous_refs"] == 2
    assert branch["own_recorded_usage"]["tokens"] == 11
    assert _task_totals(run) == ([115, 5], 11, 131)
    assert _spawn_step_map(run.steps) == {}


@pytest.mark.parametrize("include_raw", [True, False])
def test_live_atif_launch_owns_child_without_recounting_copied_usage(tmp_path, include_raw):
    run = tv.load(_save(tmp_path / "live.json", _overlapping_launches(True)))
    graph = run.view("execution_evidence").data
    assert [(edge["from_node_id"], edge["resolution"], edge["participates_in_runtime"]) for edge in _edges(graph)] == [
        ("call:1:0", "resolved", False), ("call:3:0", "resolved", True),
    ]
    [branch] = graph["branches"]
    assert branch["launch_ref"]["step_position"] == 3 and branch["launch_resolution"] == "resolved"
    assert branch["own_recorded_usage"]["tokens"] == 11 and branch["own_recorded_usage"]["cached_input"] == 1
    assert graph["scope"]["copied_context_rows"] == 2
    assert _task_totals(run) == ([0, 16], 0, 16)
    assert _spawn_step_map(run.steps) == {"atif:/subagent_trajectories/0": 3}
    portable = run.to_dict(include_raw=include_raw)
    assert _task_totals(tv.Trajectory.from_dict(portable)) == ([0, 16], 0, 16)
    # Simulate pre-change portable output, which retained the source references
    # but couldn't choose a launch because it counted the copied call.
    for step in portable["steps"]:
        if step.get("is_sub_agent"):
            step.pop("_spawn_call_id", None)
            step.pop("parent_id", None)
            for key in ("launch_parent_document_pointer", "launch_parent_message_id", "launch_parent_step_id"):
                step["_atif"].pop(key, None)
    resumed = tv.Trajectory.from_dict(portable)
    assert _task_totals(resumed) == ([0, 16], 0, 16)
    keys = ("from_node_id", "to_node_id", "resolution", "source_refs", "participates_in_runtime")
    assert [tuple(edge[key] for key in keys) for edge in _edges(resumed.view("execution_evidence").data)] == [
        tuple(edge[key] for key in keys) for edge in _edges(graph)
    ]
    assert _spawn_step_map(resumed.steps) == _spawn_step_map(run.steps)
    assert "spawned by #3" in render_workflow_html(resumed.steps)


def test_two_atif_calls_in_one_step_do_not_identify_the_launcher(tmp_path):
    launch = _launch(2, "child")
    other = copy.deepcopy(launch)
    other["tool_calls"][0]["tool_call_id"] = "second"
    other["observation"]["results"][0]["source_call_id"] = "second"
    launch["tool_calls"].extend(other["tool_calls"])
    launch["observation"]["results"].extend(other["observation"]["results"])
    root = _document("root", [_step(1, "user"), launch])
    root["subagent_trajectories"] = [_document("child", [
        _step(1, metrics={"prompt_tokens": 3, "completion_tokens": 2}),
    ])]
    run = tv.load(_save(tmp_path / "parallel.json", root))
    graph = run.view("execution_evidence").data
    assert {edge["from_node_id"] for edge in _edges(graph)} == {"call:1:0", "call:1:1"}
    assert all(edge["resolution"] == "ambiguous" for edge in _edges(graph))
    assert _task_totals(run) == ([0], 5, 5)


def test_atif_incomplete_index_does_not_claim_child_missing(tmp_path, monkeypatch):
    root = _document("root", [_step(1, "user"), _launch(2, "child")])
    root["subagent_trajectories"] = [_document("child", [_step(1)])]
    run = tv.load(_save(tmp_path / "budget.json", root))
    monkeypatch.setattr("agent_trajviz.insight.execution_evidence.MAX_NODES", 5)
    view = run.view("execution_evidence").to_dict()
    graph = view["data"]
    assert not graph["scope"]["index_complete"]
    [edge] = _edges(graph)
    [branch] = graph["branches"]
    assert edge["resolution"] == branch["child_capture_status"] == "unresolved"
    assert "missing_child_capture" not in graph["critical_path"]["reason_codes"]
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(tv.view_schema("execution_evidence")).validate(view)


def test_atif_child_evidence_cannot_borrow_observation_from_a_different_step(tmp_path):
    native = _document("root", [_step(1, "user"), _launch(2, "not-in-recording")])
    run = tv.load(_save(tmp_path / "misbound.json", native))
    portable = run.to_dict()
    for call in portable["steps"][1]["tool_calls"]:
        call["metadata"]["_atif_observations"][0]["json_pointer"] = "/steps/0/observation/results/0"
    assert not _edges(tv.Trajectory.from_dict(portable).view("execution_evidence").data)


def test_same_trajectory_id_and_call_id_are_scoped_to_immediate_atif_parent(tmp_path):
    root = _document("root", [_step(1, "user"), _launch(2, "parent-a"), _launch(3, "parent-b")])
    parents = [_document(f"parent-{label}", [_launch(1, "repeat")]) for label in ("a", "b")]
    for parent in parents:
        parent["subagent_trajectories"] = [_document("repeat", [_step(1)])]
    root["subagent_trajectories"] = parents
    run = tv.load(_save(tmp_path / "scoped.json", root))
    result = run.view("execution_evidence").data
    contexts = {context["id"]: context["native_scope"]["document_pointer"] for context in result["contexts"]}
    targets = [contexts[edge["target_context_id"]] for edge in _edges(result) if edge["target_native_identity"] == "repeat"]
    assert targets == [f"/subagent_trajectories/{index}/subagent_trajectories/0" for index in (0, 1)]


def test_parent_alias_cache_preserves_both_native_references_for_later_children():
    def child(session, parent_agent):
        return {
            "role": "assistant", "session_id": session, "agent": session,
            "parent_session_id": "root-session", "parent_agent_id": parent_agent, "is_sub_agent": True,
        }

    run = tv.Trajectory.from_steps([
        {"role": "user", "session_id": "root-session", "agent": "root-agent"},
        child("multi-alias", ""),
        child("multi-alias", "root-agent"),
        child("session-alias", ""),
        child("agent-alias", "root-agent"),
    ])
    contexts = {row["native_scope"]["session_id"]: row for row in run.view("execution_evidence").data["contexts"]}
    parent = contexts.pop("root-session")["id"]
    assert len(contexts) == 3
    assert {row["parent_context_id"] for row in contexts.values()} == {parent}


@pytest.mark.parametrize("tool", ["Agent", "delegate_custom"])
def test_claude_child_message_ancestry_does_not_replace_its_recorded_launch_call(tool):
    run = tv.Trajectory.from_steps([
        {"role": "user", "session_id": "shared"},
        {"role": "assistant", "session_id": "shared", "id": "parent-launch",
         "tool_calls": [{"tool_name": tool, "tool_id": "recorded-launch"}]},
        {"role": "user", "session_id": "shared", "id": "child-request", "parent_id": "child-earlier-event",
         "agent": "child", "parent_session_id": "shared", "parent_agent_id": "", "is_sub_agent": True,
         "_spawn_call_id": "recorded-launch"},
        {"role": "assistant", "session_id": "shared", "parent_id": "child-request",
         "agent": "child", "parent_session_id": "shared", "parent_agent_id": "", "is_sub_agent": True,
         "_spawn_call_id": "recorded-launch"},
    ], format="claude_code")
    graph = run.view("execution_evidence").data
    branch, = graph["branches"]
    assert branch["launch_resolution"] == "resolved"
    assert branch["launch_ref"]["step_position"] == 1
    edge, = _edges(graph)
    assert edge["from_node_id"] == "call:1:0"
    assert _spawn_step_map(run.steps) == {("shared", "child"): 1}
