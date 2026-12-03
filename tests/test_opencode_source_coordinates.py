"""OpenCode field links identify original records after normalization."""
from __future__ import annotations

import json

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight import review_notes
from agent_trajviz.insight.formats.opencode import _convert_opencode_metadata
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


def _legacy_desktop():
    return {"info": {"id": "desktop-root", "version": "1.18.31", "time": {"created": 1000, "updated": 9000}},
            "messages": [
        {"id": "prompt", "type": "user", "text": "Review the recording.",
         "metadata": {"agent": "build"}, "time": {"created": 1000}},
        {"id": "idle", "type": "idle", "outcome": "succeeded", "time": {"created": 1500}},
        None,
        {"id": "unfinished", "type": "assistant", "time": {"created": 2000},
         "content": [{"type": "text", "text": "Reading the source."}, None, {"type": "step-start"},
                     {"type": "tool", "tool": "read", "callID": "read-legacy",
                      "state": {"status": "completed", "input": {"filePath": "source.py"}, "output": "Recorded result."}}]},
    ]}


def test_legacy_desktop_tracks_original_indices_without_changing_duration(tmp_path):
    document = _legacy_desktop()
    # Only the native file-loader path opts in. Other format converters reusing
    # this adapter can be transforming their own envelope.
    converted = _convert_opencode_metadata(_legacy_desktop())
    assert "rawIndex" not in converted["messages"][1]["info"]
    run = tv.load(_write(tmp_path, document))
    assert [step["raw_index"] for step in run.steps] == [0, 3]
    assert run.steps[1]["duration"] is None
    assert any("capture ends before" in warning for warning in run.warnings)
    [member] = run.import_report["members"]
    details = run.view("field_evidence", step_position=1).data
    _assert_refs(details["fields"], step=1, raw_index=3, pointer="/messages/3", member=member["id"])
    [call] = details["tool_calls"]
    _assert_refs(call["fields"], step=1, raw_index=3, pointer="/messages/3/content/3", member=member["id"],
                 part=3, call_id="read-legacy")


def test_legacy_desktop_sidecars_keep_their_pre_update_bindings(tmp_path):
    path = _write(tmp_path, _legacy_desktop())
    run = tv.load(path)
    note = review_notes.revise_review_note(run, review_notes.create_review_notes(run, review_id="desktop-review"),
        note_id="note", reviewer="local", body="Review the final tool step.", timestamp="2026-12-01T12:00:00Z",
        step_position=1)
    bookmark = tv.save_workflow_bookmark(run, tv.create_workflow_bookmarks(run), step_position=1, title="Final step")
    intent = tv.save_task_intent_segment(run, tv.create_task_intents(run), prompt_position=0,
                                         step_positions=[1], title="Review work")
    assert note.document["source"]["snapshot_sha256"] == "acfd990ae8065b10346cc75a0240013d555d30fa593d5dfdc1be4958ba6a6cea"
    assert note.document["notes"][0]["anchor"]["step_sha256"] == "9936b16d1308f5f7b19dc875aa02eb66d67016501249a85e9cbb8cd90320acb7"
    assert bookmark.document["source"]["snapshot_sha256"] == "1e5875e9c42a670e01a81310c7f2ba1d772dbd9581ae32a23360a1855dba4ab9"
    assert intent.document["source"]["snapshot_sha256"] == "331324c79432fd6b0db827b14ae7db52ddda510d0cfc754ce3c0778349fdb489"
    replay = tv.Trajectory.from_dict(run.to_dict())
    path.unlink()
    assert [step["raw_index"] for step in replay.steps] == [0, 3]
    assert review_notes.validate_review_notes(replay, note.to_dict()).sha256 == note.sha256
    assert tv.read_workflow_bookmarks(replay, bookmark.to_json_bytes()).sha256 == bookmark.sha256
    assert tv.read_task_intents(replay, intent.to_json_bytes()).sha256 == intent.sha256


def test_legacy_wrapped_anchors_unambiguous_rows_but_keeps_declared_coordinates(tmp_path):
    document = {"info": {"id": "root", "version": "1.18.31"}, "messages": [
        {"info": {"id": "prompt", "role": "user", "sessionID": "root"},
         "parts": [{"type": "text", "text": "Inspect the source."}]},
        {"info": {"id": "child", "role": "assistant", "sessionID": "worker", "isSubAgent": True},
         "parts": [None, {"type": "tool", "tool": "read", "callID": "child-legacy",
                          "state": {"status": "completed", "input": {}, "output": "Result."}}]},
        {"info": {"id": "external", "role": "assistant", "sessionID": "root",
                  "rawIndex": 901, "sourcePath": "producer-envelope.json"},
         "parts": [{"type": "text", "text": "Producer coordinate retained."}]},
    ]}
    run = tv.load(_write(tmp_path, document, "legacy-wrapped.json"))
    [member] = run.import_report["members"]
    child = run.view("field_evidence", step_position=1).data
    _assert_refs(child["fields"], step=1, raw_index=1, pointer="/messages/1", member=member["id"])
    [tool] = child["tool_calls"]
    _assert_refs(tool["fields"], step=1, raw_index=1, pointer="/messages/1/parts/1", member=member["id"],
                 part=1, call_id="child-legacy")
    assert run.steps[2]["source_path"] == "producer-envelope.json"
    external = run.view("field_evidence", step_position=2).data
    [ref] = external["fields"]["text"]["source_refs"]
    assert ref["raw_index"] == 901
    assert "json_pointer" not in ref


def test_pre_coordinate_sidecars_reopen_on_same_native_and_portable_recordings(tmp_path):
    path = _write(tmp_path)
    run = tv.load(path)
    assert [step["raw_index"] for step in run.steps] == [0, 3, 4, 5]

    # Frozen bindings from the same JSON bytes on the previous collector and
    # parser. In that release typed response 1 used raw_index 1 and the wrapped
    # response 2 used its declared index 9000.
    notes = review_notes.create_review_notes(run, review_id="before-coordinate-update")
    for position in (1, 2):
        notes = review_notes.revise_review_note(run, notes, note_id=f"n{position}", reviewer="local",
            body=f"Note about step {position}.", timestamp="2026-12-01T12:00:00Z", step_position=position)
    bookmarks = tv.save_workflow_bookmark(run, tv.create_workflow_bookmarks(run), step_position=2, title="Saved position")
    intents = tv.save_task_intent_segment(run, tv.create_task_intents(run), prompt_position=0, step_positions=[1],
                                          title="Saved intent")
    assert notes.document["source"]["snapshot_sha256"] == "4b68c80376460475a70e3bea4bbfada9701c7334fa53cf688cc3fa4a76c940f6"
    assert [row["anchor"]["step_sha256"] for row in notes.document["notes"]] == [
        "e654b397bf007d15d1000a37f42192d28f98917852483194e818da39197575dd",
        "76bda8997da23811ef32e1f50abb6d0beb9f6aff0179a7f0f043cb32288983b3",
    ]
    assert bookmarks.document["source"]["snapshot_sha256"] == "dc04ebd50d8af54f18db2921e89566a2e2901b62d6a52e5202c554cd38c48ad1"
    assert intents.document["source"]["snapshot_sha256"] == "a2b70c63bc9f1f920b64ac784cbeea92977aa821ee4a28f8fef055fa77a369d8"

    changed = _document()
    changed["messages"][3]["content"][0]["text"] = "A different recorded response."
    changed_source = tv.load(_write(tmp_path, changed, "changed.json"))
    portable = [tv.Trajectory.from_dict(run.to_dict(include_raw=keep_raw)) for keep_raw in (False, True)]
    bundle = tv.read_analysis_bundle(tv.prepare_analysis_bundle(run, notes=notes).to_zip_bytes())
    assert bundle.notes.to_dict() == notes.to_dict()
    path.unlink()
    for replay in (run, *portable, bundle.run):
        assert [step["raw_index"] for step in replay.steps] == [0, 3, 4, 5]
        assert review_notes.validate_review_notes(replay, notes.to_dict()).sha256 == notes.sha256
        assert tv.read_workflow_bookmarks(replay, bookmarks.to_json_bytes()).sha256 == bookmarks.sha256
        assert tv.read_task_intents(replay, intents.to_json_bytes()).sha256 == intents.sha256
        assert tv.build_task_intent_review(replay, intents)["units"][0]["prompt_position"] == 0

    changed_portable = run.to_dict()
    changed_portable["steps"][1]["text_preview"] = "Different normalized payload with the same origin digest."
    for changed_run in (changed_source, tv.Trajectory.from_dict(changed_portable)):
        with pytest.raises(review_notes.ReviewNotesError, match="Invalid source-bound"):
            review_notes.validate_review_notes(changed_run, notes)
        with pytest.raises(tv.WorkflowBookmarksError):
            tv.validate_workflow_bookmarks(changed_run, bookmarks)
        with pytest.raises(tv.TaskIntentsError):
            tv.validate_task_intents(changed_run, intents)


def test_old_request_capture_reopens_for_the_same_opencode_recording(tmp_path):
    path = _write(tmp_path)
    run = tv.load(path)
    old_pin = "db39d2de26d888f412124140b3e3cad801e3a541ac668c0a7bded3b08b660e63"
    saved = {
        "type": "trajviz-client-json-capture",
        "profile": "trajviz_client_json_v1",
        "schema_version": 1,
        "capture_id": "previous-open-code-review",
        "source": {"snapshot_sha256": old_pin, "step_count": 4},
        "requests": [{"request_id": "saved", "canonical_position": 1, "body": {"system": "Recorded instructions"}}],
    }
    assert run.request_capture_snapshot_sha256 != old_pin
    copies = [tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw)) for include_raw in (False, True)]
    for source in [run, *copies]:
        attached = source.with_request_capture(saved)
        assert attached.request_capture["source"]["snapshot_sha256"] == source.request_capture_snapshot_sha256
        assert attached.request_capture["requests"] == saved["requests"]
        assert source.request_capture is None
        bundle = tv.prepare_analysis_bundle(attached, include_request_capture=True)
        replay = tv.read_analysis_bundle(bundle.to_zip_bytes()).run
        assert replay.request_capture == attached.request_capture
    assert saved["source"]["snapshot_sha256"] == old_pin

    other = run.to_dict(include_raw=False)
    other["steps"][1]["text_preview"] = "A changed step with the old recording digest."
    different = tv.Trajectory.from_dict(other)
    with pytest.raises(tv.RequestCaptureError) as captured:
        different.with_request_capture(saved)
    assert captured.value.code == "capture_snapshot_mismatch"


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
