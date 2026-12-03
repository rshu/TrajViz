"""A native foreground follow-up carries a new receipt for an existing child."""

from __future__ import annotations

import copy
import json

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.formats.opencode_v2 import FOREGROUND_SUBAGENT_JOIN, FOREGROUND_SUBAGENT_RESUME
from agent_trajviz.insight.rendering import render_workflow_html
from test_opencode_native_joins import _family, _load_native
from test_tasks_workflow_http import _call, _load, tasks_dashboard as tasks_dashboard


def _continued_family(version="2.2.5"):
    data = _family(version)
    original = data["messages"][2]
    resume = copy.deepcopy(original)
    resume.update(id="msg_resume", time={"created": 3040, "streamed": 3060, "completed": 4600})
    note, tool = resume["content"]
    note["text"] = "Follow-up review."
    tool.update(id="call_continue", time={"created": 3060, "ran": 3080, "completed": 4600})
    tool["state"]["input"]["sessionID"] = "ses_child"
    tool["state"]["input"]["prompt"] = "Follow up on the review."
    tool["state"]["content"][0]["text"] = "Recorded foreground follow-up receipt."
    child_request = copy.deepcopy(data["messages"][3])
    child_request.update(id="msg_child_next", text="Follow up on the review.", time={"created": 3090})
    child_reply = copy.deepcopy(data["messages"][4])
    child_reply.update(id="msg_child_next_reply", time={"created": 3150, "streamed": 4000, "completed": 4010},
                       content=[{"type": "text", "text": "Child follow-up returned."}])
    data["messages"].extend([
        {"id": "msg_follow_up", "type": "user", "sessionID": "ses_root", "time": {"created": 3000},
         "text": "Check the second case."},
        resume, child_request, child_reply,
        {"id": "msg_child_next_idle", "type": "idle", "sessionID": "ses_child", "parentSessionID": "ses_root",
         "time": {"created": 4020}, "outcome": "succeeded"},
    ])
    data["info"]["time"]["updated"] = 4700
    return data


def _relations(run, basis):
    return [edge for edge in run.view("execution_evidence").data["relations"] if edge["basis"] == basis]


@pytest.mark.parametrize("version", ["2.1.4", "2.2.5"])
def test_resume_adds_an_exact_completion_without_a_second_spawn(tmp_path, version):
    run, _ = _load_native(tmp_path, _continued_family(version))
    assert [step["raw_index"] for step in run.steps] == [0, 2, 3, 4, 7, 8, 9, 10]
    graph = run.view("execution_evidence")
    assert len(_relations(run, FOREGROUND_SUBAGENT_JOIN)) == 2
    resumed = _relations(run, FOREGROUND_SUBAGENT_RESUME)
    request, receipt = resumed
    assert (request["kind"], receipt["kind"]) == ("waits_for", "completion_observed")
    assert request["from_node_id"] == receipt["from_node_id"] == "call:5:0"
    assert request["target_context_id"] == receipt["target_context_id"]
    assert request["to_node_id"].startswith("context:")
    assert all(row["resolution"] == "resolved" and not row["blocking_prerequisite"] for row in resumed)
    assert [ref["json_pointer"] for ref in request["source_refs"]] == [
        "/messages/8/content/1/state/input", "/messages/3/parentSessionID", "/messages/2/content/1/state/metadata",
    ]
    assert [ref["json_pointer"] for ref in receipt["source_refs"]] == [
        "/messages/8/content/1/state/input", "/messages/8/content/1/state/metadata", "/messages/2/content/1/state/metadata",
    ]
    spawns = [edge for edge in graph.data["relations"] if edge["kind"] == "spawns"]
    spawn, = spawns
    assert spawn["from_node_id"] == "call:1:0" and spawn["resolution"] == "resolved"
    branch, = graph.data["branches"]
    assert branch["launch_ref"]["step_position"] == 1 and branch["launch_resolution"] == "resolved"
    assert len(branch["completion_observations"]) == 2
    first, second = run.view("session_tasks").data["tasks"]
    assert {1, 2, 3} <= set(first["step_positions"])
    assert {4, 5} <= set(second["step_positions"])
    assert not {2, 3, 6, 7}.intersection(second["step_positions"])

    waits = run.view("wait_accounting")
    assert [row["source_ref"]["step_position"] for row in waits.data["waits"]] == [1, 5]
    follow_up = waits.data["waits"][1]
    assert follow_up["join_semantics"] == "specific" and follow_up["outcome"] == "terminal_observed"
    assert follow_up["observed_terminals"][0]["status"] == "completed"
    assert follow_up["blocked_ns"] is None and follow_up["blocked_status"] == "unavailable"
    assert waits.data["critical_path"]["duration_ns"] is None
    for name, view in (("execution_evidence", graph), ("wait_accounting", waits)):
        Draft202012Validator(tv.view_schema(name)).validate(view.to_dict())
    for full in (False, True):
        restored = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=full))))
        assert restored.view("execution_evidence").data == graph.data
        assert restored.view("wait_accounting").data == waits.data
        assert restored.view("session_tasks").data == run.view("session_tasks").data

    previous = run.to_dict(include_raw=False)
    for row in previous["steps"]:
        for item in row["parts"] + row["tool_calls"]:
            item.get("metadata", {}).pop(FOREGROUND_SUBAGENT_RESUME, None)
    previous = tv.Trajectory.from_dict(previous)
    notes = tv.revise_review_note(
        previous, tv.create_review_notes(previous, review_id="before-resume"),
        step_position=5, note_id="recorded-work", reviewer="local",
        body="Reviewed the follow-up.", timestamp="2026-12-01T12:00:00Z",
    )
    assert tv.validate_review_notes(run, notes).to_dict() == notes.to_dict()


@pytest.mark.parametrize("variant", [
    "missing_launch", "background_launch", "background_follow_up", "asynchronous_return", "failed_result",
    "mismatched_child", "invalid_target_type", "conflicting_parent", "missing_independent_parent", "different_caller",
    "same_row", "before_launch", "overlapping_receipts", "duplicate_launch", "duplicate_follow_up", "future_version",
])
def test_resume_needs_independent_parent_and_an_earlier_distinct_receipt(tmp_path, variant):
    data = _continued_family()
    original, resume = data["messages"][2], data["messages"][8]
    launch, follow_up = original["content"][1], resume["content"][1]
    if variant == "missing_launch":
        original["content"].pop()
    elif variant == "background_launch":
        launch["state"]["input"]["background"] = True
        launch["state"]["metadata"]["status"] = "running"
    elif variant == "background_follow_up":
        follow_up["state"]["input"]["background"] = True
    elif variant == "asynchronous_return":
        follow_up["state"]["metadata"]["status"] = "running"
    elif variant == "failed_result":
        follow_up["state"]["metadata"]["error"] = True
    elif variant == "mismatched_child":
        follow_up["state"]["input"]["sessionID"] = "ses_another"
    elif variant == "invalid_target_type":
        follow_up["state"]["input"]["sessionID"] = None
    elif variant in {"conflicting_parent", "missing_independent_parent"}:
        for step in data["messages"]:
            if step["sessionID"] == "ses_child":
                step.pop("parentSessionID", None)
        if variant == "conflicting_parent":
            data["messages"][3]["parentSessionID"] = "ses_root"
            data["messages"][9]["parentSessionID"] = "ses_another"
    elif variant == "different_caller":
        resume["sessionID"] = "ses_another"
        data["session_manifest"] = [{"info": {"id": "ses_another", "version": "2.2.5"}}]
    elif variant == "same_row":
        original["content"].append(resume["content"].pop())
    elif variant == "before_launch":
        data["messages"].insert(2, data["messages"].pop(8))
    elif variant == "overlapping_receipts":
        launch["time"]["completed"] = 3500
    elif variant in {"duplicate_launch", "duplicate_follow_up"}:
        if variant == "duplicate_launch":
            second = copy.deepcopy(launch)
            second["id"] = "call_unrelated_launch"
            original["content"].append(second)
        else:
            second = copy.deepcopy(follow_up)
            second["name"] = "shell"
            second["state"]["metadata"] = {}
            resume["content"].append(second)
    else:
        data["info"]["version"] = "2.3.0"
    run, _ = _load_native(tmp_path, data)
    assert not _relations(run, FOREGROUND_SUBAGENT_RESUME)
    assert all(ref.get("call_id") != "call_continue"
               for edge in run.view("execution_evidence").data["relations"] if edge["kind"] == "spawns"
               for ref in edge["source_refs"])
    assert all(row["source_ref"].get("call_id") != "call_continue" for row in run.view("wait_accounting").data["waits"])


def test_follow_up_only_workflow_does_not_suggest_the_resume_as_a_launch(tmp_path):
    run, _ = _load_native(tmp_path, _continued_family())
    tail = run.steps[4:]
    before = render_workflow_html(tail)
    assert any(row["is_sub_agent"] for row in tail)
    assert "spawned by" not in before and "Possible launch" not in before


@pytest.mark.parametrize(("position", "path", "value", "original_edges"), [
    (5, ("status",), "error", 2),
    (5, ("error",), "The retained normalized tool outcome failed.", 2),
    (5, ("input", "background"), True, 2),
    (5, ("metadata", "status"), "running", 2),
    (5, ("metadata", "sessionID"), "ses_other", 2),
    (1, ("input", "sessionID"), "ses_other", 0),
    # A JSON pointer can name a different row in two source members.
    (5, ("metadata", "field_evidence", "tool_outcomes", "source_refs", 0, "member_id"), "child:other-member.json", 2),
])
def test_replay_refuses_a_receipt_with_conflicting_evidence(tmp_path, position, path, value, original_edges):
    run, _ = _load_native(tmp_path, _continued_family())
    assert len(_relations(run, FOREGROUND_SUBAGENT_RESUME)) == 2
    for include_raw in (False, True):
        saved = run.to_dict(include_raw=include_raw)
        field = saved["steps"][position]["tool_calls"][0]
        for key in path[:-1]:
            field = field[key]
        field[path[-1]] = value
        restored = tv.Trajectory.from_dict(saved)
        assert len(_relations(restored, FOREGROUND_SUBAGENT_JOIN)) == original_edges
        assert _relations(restored, FOREGROUND_SUBAGENT_RESUME) == []


def test_conflicting_lifecycle_parent_stays_unqualified_in_full_and_light_replay(tmp_path):
    data = _continued_family()
    data["messages"][-1]["parentSessionID"] = "ses_other"
    native, _ = _load_native(tmp_path, data)
    assert native.raw["_opencode_v2_messages"][-1]["parentSessionID"] == "ses_other"
    full = tv.Trajectory.from_dict(native.to_dict(include_raw=True))
    light = tv.Trajectory.from_dict(native.to_dict())
    for run in (native, full, light):
        assert not _relations(run, FOREGROUND_SUBAGENT_JOIN)
        assert not _relations(run, FOREGROUND_SUBAGENT_RESUME)


def test_served_follow_up_wait_opens_its_own_workflow_position(tasks_dashboard, tmp_path):
    _, path = _load_native(tmp_path, _continued_family())
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, path)
    waits = client.predict(False, api_name="/wait_accounting_inspect")
    assert waits.count("Terminal status observed") >= 2
    assert 'href="#tv-position-1"' in waits and 'href="#tv-position-5"' in waits
    config = next(fn for fn in app.fns.values() if fn.api_name == "wait_accounting_inspect")
    navigation = app.state_holder[client.session_hash][config.inputs[1]._id]
    intent = {"epoch": navigation["epoch"], "kind": "position", "value": 5, "request_id": 1}
    selected = _call(app, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert "Follow-up review." in selected["wf-detail-panel"]
