"""OpenCode field links identify original records after normalization."""
from __future__ import annotations

import json

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from test_tasks_workflow_http import _call, _load, tasks_dashboard as tasks_dashboard


def _document():
    return {
        "info": {"id": "ses-main", "version": "2.2.5", "time": {"created": 1000, "updated": 6000}},
        "messages": [
            {"id": "initial", "type": "user", "text": "Inspect the local recording.", "time": {"created": 1000}},
            {"id": "idle", "type": "idle", "outcome": "succeeded"},
            None,
            {"id": "typed", "type": "assistant", "time": {"created": 2000}, "content": [
                {"type": "text", "text": "Recorded text."}, None, False,
                {"id": "typed-call", "type": "tool", "name": "read", "state": {
                    "status": "completed", "input": {"filePath": "source.py"}, "content": [{"type": "text", "text": ""}],
                }},
            ]},
            {"info": {"id": "wrapped", "role": "assistant", "sessionID": "ses-child", "isSubAgent": True,
                      "parentSessionID": "ses-main", "rawIndex": 9000, "time": {"created": 3000, "completed": 4000}},
             "parts": [None, "not a recorded part", {"type": "tool", "callID": "wrapped-call", "tool": "read",
                                                     "state": {"status": "completed", "input": {}, "output": ""}}]},
            {"id": "standalone", "type": "shell", "shellID": "standalone-call", "command": "true",
             "status": "exited", "exit": 0, "output": {"output": ""}, "time": {"created": 5000, "completed": 6000}},
        ],
    }


def _write(tmp_path, document=None, name="native-opencode.json"):
    path = tmp_path / name
    path.write_text(json.dumps(document if document is not None else _document()), encoding="utf-8")
    return path


def _assert_refs(items, *, step, raw_index, pointer, member, part=None, call_id=None):
    for fact in items.values():
        [ref] = fact["source_refs"]
        assert (ref["step_position"], ref["workflow_index"], ref["raw_index"]) == (step, step, raw_index)
        assert (ref["json_pointer"], ref["member_id"]) == (pointer, member)
        if call_id is not None:
            assert (ref["part_index"], ref["tool_call_index"], ref["call_id"]) == (part, 0, call_id)


def _assert_exact_coordinates(run, member):
    assert run.format == "opencode"
    assert [item["id"] for item in run.steps] == ["initial", "typed", "wrapped", "standalone"]
    assert [item["index"] for item in run.steps] == list(range(4))
    assert [item["raw_index"] for item in run.steps] == [0, 3, 4, 5]
    assert run.steps[1]["parts"][0]["type"] == "step_start"
    assert run.steps[2]["session_id"] == "ses-child"
    schema = jsonschema.Draft202012Validator(tv.view_schema("field_evidence"))
    for position, raw_index in enumerate((0, 3, 4, 5)):
        evidence = run.view("field_evidence", step_position=position).to_dict()
        schema.validate(evidence)
        row = evidence["data"]
        _assert_refs(row["fields"], step=position, raw_index=raw_index, pointer=f"/messages/{raw_index}", member=member)
        if position:
            [tool] = row["tool_calls"]
            native = {1: ("content/3", 3, "typed-call"), 2: ("parts/2", 2, "wrapped-call"),
                      3: ("", None, "standalone-call")}
            suffix, part, call_id = native[position]
            pointer = f"/messages/{raw_index}" + (f"/{suffix}" if suffix else "")
            assert tool["call_id"] == call_id
            _assert_refs(tool["fields"], step=position, raw_index=raw_index, pointer=pointer, member=member,
                         part=part, call_id=call_id)


@pytest.mark.parametrize("include_raw", [False, True])
def test_native_coordinates_and_portable_replay_after_source_removed(tmp_path, include_raw):
    path = _write(tmp_path)
    run = tv.load(path)
    [member] = run.import_report["members"]
    _assert_exact_coordinates(run, member["id"])
    assert run.raw["_opencode_v2_messages"] == _document()["messages"]
    portable = _write(tmp_path, run.to_dict(include_raw=include_raw), "portable.json")
    path.unlink()
    replayed = tv.load(portable)
    assert replayed.import_report == run.import_report
    _assert_exact_coordinates(replayed, member["id"])


def test_native_input_cannot_claim_an_adapter_owned_record_coordinate(tmp_path):
    doc = {"info": {"id": "ses-older", "version": "1.0.0"}, "messages": [
        {"info": {"id": "user", "role": "user", "sessionID": "ses-older",
                  "_opencode_native_record": "wrapped", "rawIndex": 123},
         "parts": [{"type": "text", "text": "Earlier wrapped format."}]},
    ]}
    run = tv.load(_write(tmp_path, doc))
    refs = run.view("field_evidence").data["fields"]["text"]["source_refs"]
    assert refs and "json_pointer" not in refs[0]


def test_served_field_evidence_preserves_native_pointer_and_works_with_portable_replay(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    path = _write(tmp_path)
    client = Client(app.local_url, verbose=False)
    loaded = _load(app, client, path)
    original = json.loads(loaded["field-evidence-json"])
    assert original["fields"]["text"]["source_refs"][0]["json_pointer"] == "/messages/0"
    selected = _call(app, client, "inspect_evidence", {"field-evidence-position": 1})
    expected = tv.load(path).view("field_evidence", step_position=1).data
    assert json.loads(selected["field-evidence-json"]) == expected
    html = selected["field-evidence-details"]
    assert "/messages/3/content/3" in html
    assert "href='#tv-position-1'" in html
    portable = _write(tmp_path, tv.load(path).to_dict(), "portable.json")
    _load(app, client, portable)
    reopened = _call(app, client, "inspect_evidence", {"field-evidence-position": 1})
    assert json.loads(reopened["field-evidence-json"]) == expected
