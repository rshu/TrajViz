"""Source-bound foreground joins in the released OpenCode 2.1/2.2 profile."""
from __future__ import annotations

import copy
import json

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.formats.opencode_v2 import FOREGROUND_SUBAGENT_JOIN
from test_tasks_workflow_http import _call, _load, tasks_dashboard as tasks_dashboard


def _family(version="2.2.5"):
    tool = {"type": "tool", "id": "call_review", "name": "subagent", "executed": False,
            "state": {"status": "completed", "input": {"agent": "explore", "description": "Review logic", "prompt": "Review focus."},
                      "content": [{"type": "text", "text": "Recorded foreground receipt"}],
                      "metadata": {"sessionID": "ses_child", "status": "completed"}},
            "time": {"created": 1060, "ran": 1080, "completed": 2600}}
    model = {"id": "example", "providerID": "example"}
    tokens = {"input": 12, "output": 3, "reasoning": 0, "cache": {"read": 7, "write": 0}}
    return {"info": {"id": "ses_root", "version": version, "location": {"directory": "/virtual"},
                     "time": {"created": 1000, "updated": 2900}},
            "messages": [
                {"id": "msg_request", "type": "user", "sessionID": "ses_root", "time": {"created": 1000}, "text": "Review task."},
                {"id": "msg_idle", "type": "idle", "sessionID": "ses_root", "time": {"created": 1020}, "outcome": "succeeded"},
                {"id": "msg_owner", "type": "assistant", "sessionID": "ses_root", "agent": "build", "model": model,
                 "content": [{"type": "text", "text": "Foreground review."}, tool],
                 "time": {"created": 1040, "streamed": 1060, "completed": 2600}, "finish": "stop", "tokens": tokens},
                {"id": "msg_child_user", "type": "user", "sessionID": "ses_child", "parentSessionID": "ses_root",
                 "isSubAgent": True, "time": {"created": 1090}, "text": "Recorded child request."},
                {"id": "msg_child_reply", "type": "assistant", "sessionID": "ses_child",
                 "parentSessionID": "ses_root", "isSubAgent": True, "agent": "explore", "model": model,
                 "content": [{"type": "text", "text": "Child review returned."}],
                 "time": {"created": 1150, "streamed": 1820, "completed": 1840}, "finish": "stop", "tokens": tokens},
                {"id": "msg_child_idle", "type": "idle", "sessionID": "ses_child", "parentSessionID": "ses_root",
                 "time": {"created": 1860}, "outcome": "succeeded"},
                {"id": "msg_root_idle", "type": "idle", "sessionID": "ses_root", "time": {"created": 2800}, "outcome": "succeeded"},
            ]}


def _load_native(tmp_path, data):
    path = tmp_path / "native.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return tv.load(path), path


def _joins(run):
    return [edge for edge in run.view("execution_evidence").data["relations"]
            if edge["basis"] == FOREGROUND_SUBAGENT_JOIN]


@pytest.mark.parametrize("version", ["2.1.4", "2.2.5"])
def test_native_foreground_wait_has_exact_original_coords_and_untimed_blocking(tmp_path, version):
    captured = _family(version)
    run, _path = _load_native(tmp_path, captured)
    assert len(run.steps) == 4 and [row["raw_index"] for row in run.steps] == [0, 2, 3, 4]
    assert run.raw["_opencode_v2_messages"] == captured["messages"]
    wait_edge, completion = _joins(run)
    assert wait_edge["kind"] == "waits_for" and completion["kind"] == "completion_observed"
    assert wait_edge["target_context_id"] == completion["target_context_id"]
    assert not any(edge["blocking_prerequisite"] for edge in (wait_edge, completion))
    request, child = wait_edge["source_refs"]
    original, receipt = completion["source_refs"]
    assert original == request
    assert (request["step_position"], request["raw_index"], request["part_index"], request["tool_call_index"]) == (1, 2, 1, 0)
    assert request["json_pointer"] == "/messages/2/content/1/state/input"
    assert receipt["json_pointer"] == "/messages/2/content/1/state/metadata"
    assert child["step_position"] == 2 and child["json_pointer"] == "/messages/3/parentSessionID"
    view = run.view("wait_accounting")
    wait, = view.data["waits"]
    assert wait["join_semantics"] == "specific" and wait["outcome"] == "terminal_observed"
    assert wait["observed_terminals"][0]["status"] == "completed"
    assert wait["blocked_ns"] is None and view.data["critical_path"]["duration_ns"] is None
    assert any(ref.get("json_pointer") == receipt["json_pointer"] for ref in wait["result_refs"])
    for name in ("execution_evidence", "wait_accounting"):
        Draft202012Validator(tv.view_schema(name)).validate(run.view(name).to_dict())
    for raw in (False, True):
        restored = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=raw))))
        assert _joins(restored) == _joins(run)
        assert restored.view("wait_accounting").data == view.data
    basic = run.to_dict(include_raw=False)
    for row in basic["steps"]:
        row.pop("_opencode_v2_native_parent", None)
        for item in row["parts"] + row["tool_calls"]:
            item.get("metadata", {}).pop(FOREGROUND_SUBAGENT_JOIN, None)
    before = tv.Trajectory.from_dict(basic)
    notes = tv.revise_review_note(
        before, tv.create_review_notes(before, review_id="before-join"), step_position=1,
        note_id="recorded-work", reviewer="local", body="Reviewed the request.", timestamp="2026-12-01T12:00:00Z",
    )
    assert tv.validate_review_notes(run, notes).to_dict() == notes.to_dict()
    assert not _joins(before)
    assert before.view("session_tasks").data["usage"] == run.view("session_tasks").data["usage"]
    assert before.view("execution_evidence").data["critical_path"] == run.view("execution_evidence").data["critical_path"]


@pytest.mark.parametrize("variant", [
    "background", "background_conflict", "tool_error", "tool_unsettled", "prose_only", "unrecorded", "unscoped",
    "different_parent", "conflicting_parent", "lifecycle_parent_conflict", "lifecycle_self_parent", "invalid_content",
    "missing_child", "conflicting_id", "duplicate_launch", "duplicate_call",
    "continuation", "future_profile", "unknown_profile", "typed_scope_collision",
])
def test_nonqualifying_receipt_retains_raw_child_turn_with_no_foreground_join(tmp_path, variant):
    data = _family()
    parent, child_user, child_reply = data["messages"][2:5]
    tool = parent["content"][1]
    state = tool["state"]
    if variant == "background":
        state["input"]["background"] = True
        state["metadata"]["status"] = "running"
    elif variant == "background_conflict":
        state["input"]["background"] = True
    elif variant == "tool_error":
        state["metadata"]["error"] = True
    elif variant == "tool_unsettled":
        state["status"] = "running"
    elif variant == "prose_only":
        state["content"][0]["text"] = '<subagent sessionID="ses_child" state="completed">A turn</subagent>'
        del state["metadata"]["status"]
    elif variant == "unrecorded":
        del state["content"]
    elif variant == "unscoped":
        child_user.pop("parentSessionID")
        child_reply.pop("parentSessionID")
    elif variant == "different_parent":
        child_user["parentSessionID"] = child_reply["parentSessionID"] = "ses_another"
    elif variant == "conflicting_parent":
        child_reply["parentSessionID"] = "ses_another"
    elif variant in {"lifecycle_parent_conflict", "lifecycle_self_parent"}:
        data["messages"][5]["parentSessionID"] = "ses_child" if variant == "lifecycle_self_parent" else "ses_another"
    elif variant == "invalid_content":
        state["content"] = [None, {"type": "text", "text": ""}]
    elif variant == "missing_child":
        del data["messages"][3:5]
    elif variant == "conflicting_id":
        state["metadata"]["sessionId"] = "ses_mismatched"
    elif variant == "duplicate_launch":
        twice = copy.deepcopy(tool)
        twice["id"] = "call_second"
        parent["content"].append(twice)
    elif variant == "duplicate_call":
        twice = copy.deepcopy(tool)
        twice["name"] = "shell"
        twice["state"]["metadata"] = {}
        parent["content"].append(twice)
    elif variant == "continuation":
        state["input"]["sessionID"] = "ses_child"
    elif variant == "future_profile":
        data["info"]["version"] = "2.3.0"
    elif variant == "unknown_profile":
        del data["info"]["version"]
    elif variant == "typed_scope_collision":
        data["session_manifest"] = [{"info": {"id": "ses_root", "version": "2.1.4"}}]
    run, _path = _load_native(tmp_path, data)
    assert any(row["id"] == "msg_child_idle" and row["outcome"] == "succeeded"
               for row in run.raw["_opencode_v2_messages"])
    assert _joins(run) == []
    assert run.view("wait_accounting").data["waits"] == []


@pytest.mark.parametrize(("path", "value"), [
    (("status",), "error"),
    (("input", "sessionID"), "ses_other"),
    (("input", "background"), True),
    (("metadata", "status"), "running"),
    (("metadata", "sessionID"), "ses_other"),
    (("metadata", "field_evidence", "tool_outcomes", "source_refs", 0, "member_id"), "child:other-member.json"),
])
def test_replay_rejects_a_launch_with_conflicting_evidence(tmp_path, path, value):
    run, _ = _load_native(tmp_path, _family())
    assert len(_joins(run)) == 2
    for include_raw in (False, True):
        saved = run.to_dict(include_raw=include_raw)
        field = saved["steps"][1]["tool_calls"][0]
        for key in path[:-1]:
            field = field[key]
        field[path[-1]] = value
        replay = tv.Trajectory.from_dict(saved)
        assert _joins(replay) == []
        assert replay.view("wait_accounting").data["waits"] == []


def test_served_native_join_can_navigate_to_original_parent_call(tasks_dashboard, tmp_path):
    _, path = _load_native(tmp_path, _family())
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, path)
    waits = client.predict(False, api_name="/wait_accounting_inspect")
    assert "Specific target" in waits and "Terminal status observed" in waits
    assert 'href="#tv-position-1"' in waits and 'href="#tv-position-2"' in waits
    config = next(fn for fn in app.fns.values() if fn.api_name == "wait_accounting_inspect")
    navigation = app.state_holder[client.session_hash][config.inputs[1]._id]
    intent = {"epoch": navigation["epoch"], "kind": "position", "value": 1, "request_id": 1}
    selected = _call(app, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert "Foreground review." in selected["wf-detail-panel"]
