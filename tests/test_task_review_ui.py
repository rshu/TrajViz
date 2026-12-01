"""Reviewed grouping is staged, source-bound and separate from originals."""
from __future__ import annotations

import copy
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest
import httpx
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.presenters.task_review import render_reviewed_groups
from agent_trajviz.insight.ui import task_review, tasks_tab
from agent_trajviz.insight.ui.shared import record_latest_run
from test_tasks_workflow_http import (
    _download, _load, tasks_dashboard as tasks_dashboard,
)
from test_task_evidence_e2e import build_mixed_codex_session


def run_with_units(count=3):
    return tv.Trajectory.from_steps([row for i in range(count) for row in (
        {"index": 7, "role": "user", "text_preview": f"Recorded request {i} 原文 <literal>"},
        {"index": 7, "role": "assistant", "text_preview": f"Recorded reply {i}",
         "tokens": {"total": (i + 1) * 10, "input": (i + 1) * 8, "output": (i + 1) * 2, "cache_read": 0}},
    )])


@pytest.fixture
def editor():
    exports = []
    def export(run, request, *, definitions=None):
        report = run.view("session_tasks", **({"definitions": definitions} if definitions is not None else {})).to_dict()
        exports.append(report)
        return {"value": "controlled-tasks.json", "interactive": True}

    with gr.Blocks() as app:
        state_run = gr.State(None)
        language = gr.State("en")
        refs = tasks_tab.layout()
        task_review.bind(refs.review, SimpleNamespace(state_run=state_run), refs, export=export, language=language)
    functions = {fn.fn.__name__: fn.fn for fn in app.fns.values() if fn.fn is not None}
    try:
        yield functions, refs, exports
    finally:
        app.close()


def initial(run, name="review-one"):
    record_latest_run(name, run)
    return task_review.pack_load(run, run.view("session_tasks").data)["tasks_review_state"], gr.Request(session_hash=name)


def call(editor, name, run, state, request, *values):
    result = editor[0][name](run, state, *values, request)
    names = [*task_review.ReviewRefs.__dataclass_fields__, "task_result", "task_export"]
    return dict(zip(names, result, strict=True))


def staged(editor, run, state, request, members=(0, 2), title="Reviewed intent"):
    return call(editor, "review_stage", run, state, request, list(members), title)


def applied(editor, run, state, request):
    preview = call(editor, "review_preview", run, state, request)
    return call(editor, "review_apply", run, preview["state"], request)


def test_stage_preview_apply_preserve_originals_and_export_same_review(editor):
    run = run_with_units()
    original = copy.deepcopy(run.view("session_tasks").data)
    state, req = initial(run)
    stage = staged(editor, run, state, req, title='Reviewed <img src=x onerror="steal()"> 意图')
    assert stage["task_result"] == gr.skip() and not editor[2]
    assert "not applied" in stage["status"]
    preview = call(editor, "review_preview", run, stage["state"], req)
    assert "Review preview" in preview["result"] and "&lt;img" in preview["result"]
    assert '<img src=x' not in preview["result"] and preview["task_result"] == gr.skip()
    result = call(editor, "review_apply", run, preview["state"], req)
    report = editor[2][-1]["data"]
    assert report["usage"] == original["usage"] and report["tasks"] == original["tasks"]
    assert report["reviewed"]["reviewed_units"] == 2 and report["reviewed"]["automatic_units"] == 1
    assert report["reviewed"]["groups"][0]["usage"]["tokens"] == 30
    assert "Reviewed task groups" in result["task_result"] and "Original request units" in result["task_result"]
    assert result["result"] == ""
    assert "Recorded reply 0" in result["task_result"] and "Recorded reply 2" in result["task_result"]
    assert "href='#tv-position-2'" in result["task_result"] and "#tv-step-7" not in result["task_result"]
    assert run.view("session_tasks").data == original
    assert json.loads(result["payload"]) == result["state"]["applied"]
    assert result["download"]["interactive"] is True


def test_split_reverts_whole_group_members_to_automatic_and_reset_clears_review(editor):
    run = run_with_units()
    state, req = initial(run)
    result = applied(editor, run, staged(editor, run, state, req)["state"], req)
    split = call(editor, "review_split", run, result["state"], req)
    assert split["task_result"] == gr.skip()
    assert split["state"]["draft"]["groups"] == [] and split["state"]["applied"]["groups"]
    result = applied(editor, run, split["state"], req)
    assert editor[2][-1]["data"]["reviewed"]["automatic_units"] == 3
    reset = call(editor, "review_reset", run, result["state"], req)
    assert "reviewed" not in editor[2][-1]["data"]
    assert "Reviewed task groups" not in reset["task_result"]
    assert reset["state"]["applied"] is None
    assert reset["payload"] == "" and reset["download"]["interactive"] is False


def test_invalid_overlap_and_import_preserve_applied_state(editor, monkeypatch):
    run = run_with_units()
    state, req = initial(run)
    result = applied(editor, run, staged(editor, run, state, req)["state"], req)
    state = result["state"]
    new = call(editor, "review_group", run, state, req, "")["state"]
    bad = staged(editor, run, new, req, members=(2, 4), title="Overlapping")
    assert bad["state"] == gr.skip() and bad["task_result"] == gr.skip()
    assert state["applied"]["groups"][0]["prompt_positions"] == [0, 2]
    document = copy.deepcopy(state["applied"])
    document["source"]["snapshot_sha256"] = "0" * 64
    monkeypatch.setattr(task_review, "_read_upload", lambda *_: document)
    invalid = call(editor, "review_upload", run, state, req, "controlled.json")
    assert "do not match" in invalid["status"] and invalid["state"] == gr.skip()
    assert len(editor[2]) == 1


def test_paged_multiselect_preserves_members_and_finds_late_units(editor):
    run = run_with_units(130)
    state, req = initial(run)
    selected = call(editor, "review_members", run, state, req, [0, 198])["state"]
    following = call(editor, "review_following", run, selected, req)
    assert len(following["members"]["choices"]) == 30
    selected = call(editor, "review_members", run, following["state"], req, [258])["state"]
    previous = call(editor, "review_previous", run, selected, req)
    assert previous["members"]["value"] == [0, 198]
    stage = staged(editor, run, previous["state"], req, members=(0, 198))
    assert stage["state"]["draft"]["groups"][0]["prompt_positions"] == [0, 198, 258]
    filtered = call(editor, "review_query", run, stage["state"], req, "request 129")
    assert len(filtered["members"]["choices"]) == 1 and filtered["members"]["value"] == [258]


def test_locale_preserves_literal_group_titles_and_reset_language(editor):
    run = run_with_units()
    state, req = initial(run)
    stage = staged(editor, run, state, req, title="Keep English 原文")
    translated_state, dropdown = editor[0]["review_locale"](run, stage["state"], "zh-CN", req)
    assert dropdown["choices"][0] == ("新建分组", "")
    assert dropdown["choices"][1][0] == "Keep English 原文"
    result = applied(editor, run, translated_state, req)
    reset = call(editor, "review_reset", run, result["state"], req)
    assert reset["group"]["choices"][0] == ("新建分组", "")


def test_unstaged_editor_changes_cannot_apply_an_older_preview(editor):
    run = run_with_units()
    state, req = initial(run)
    stage = staged(editor, run, state, req)
    preview = call(editor, "review_preview", run, stage["state"], req)
    title = call(editor, "review_title", run, preview["state"], req, "Unstaged new title")
    assert title["apply"]["interactive"] is False
    attempt = call(editor, "review_apply", run, title["state"], req)
    assert "Stage the edited group" in attempt["status"]
    assert attempt["task_result"] == gr.skip() and not editor[2]


def test_imported_groups_are_staged_and_keep_literal_titles(editor, monkeypatch):
    run = run_with_units()
    state, req = initial(run)
    document = {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": run.task_definitions_snapshot_sha256, "step_count": len(run.steps)},
        "groups": [{"id": "provided", "title": "用户定义 English <literal>", "prompt_positions": [0, 4]}]}
    monkeypatch.setattr(task_review, "_read_upload", lambda *_: document)
    loaded = call(editor, "review_upload", run, state, req, "ignored.json")
    assert not editor[2] and loaded["state"]["applied"] is None
    selected = call(editor, "review_group", run, loaded["state"], req, "provided")
    assert selected["title"] == document["groups"][0]["title"]
    result = applied(editor, run, selected["state"], req)
    assert "用户定义 English &lt;literal&gt;" in result["task_result"]


def test_old_callbacks_and_other_browser_state_cannot_change_current_review(editor):
    run, other = run_with_units(), run_with_units(2)
    state_a, req_a = initial(run, "review-a")
    state_b, req_b = initial(run, "review-b")
    staged_a = staged(editor, run, state_a, req_a)
    assert state_b["draft"] is None
    record_latest_run(req_a.session_hash, other)
    stale = call(editor, "review_preview", run, staged_a["state"], req_a)
    assert all(value == gr.skip() for value in stale.values())
    current_b = staged(editor, run, state_b, req_b, members=(4,), title="独立分组")
    assert current_b["state"]["draft"]["groups"][0]["prompt_positions"] == [4]
    reset = tasks_tab.pack_load()
    assert reset["tasks_review_state"]["base"] is None
    assert reset["tasks_review_upload"]["value"] is None


def test_upload_scope_rejects_browser_server_path_before_reader(tmp_path, monkeypatch):
    import agent_trajviz.insight.task_definitions as core
    monkeypatch.setattr(gr.utils, "get_upload_folder", lambda: str(tmp_path / "uploads"))
    monkeypatch.setattr(core, "read_task_definitions_file", lambda *_: pytest.fail("reader must not run"))
    with pytest.raises(ValueError, match="invalid_upload"):
        task_review._read_upload(tmp_path / "server-secret.json", gr.Request(session_hash="controlled"))


def test_applied_download_contains_review_and_localized_labels_preserve_data(editor, tmp_path, monkeypatch):
    run = run_with_units()
    state, req = initial(run)
    result = applied(editor, run, staged(editor, run, state, req)["state"], req)
    monkeypatch.setattr(tasks_tab, "clear_staged_download", lambda **_: None)
    monkeypatch.setattr(tasks_tab, "stage_gradio_download", lambda write, **_: {"value": write(str(tmp_path)), "interactive": True})
    downloaded = tasks_tab.prepare_tasks_download(run, req, definitions=result["state"]["applied"])
    report = json.loads(Path(downloaded["value"]).read_text())["data"]
    assert report["reviewed"] == editor[2][-1]["data"]["reviewed"]
    assert translate("Reviewed task groups", "zh-CN") != "Reviewed task groups"
    assert "data-tv-i18n" in render_reviewed_groups(run, report)
    validate_catalog()


def _session_review(app, client, name, values=None):
    callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == name)
    values = values or {}
    inputs = [None if isinstance(component, gr.State) else values.get(component.elem_id, component.value)
              for component in callback.inputs]
    response = asyncio.run(app.process_api(callback, inputs, state=app.state_holder[client.session_hash],
        request=gr.Request(session_hash=client.session_hash), session_hash=client.session_hash))
    return {getattr(component, "elem_id", None) or f"slot-{index}": value
            for index, (component, value) in enumerate(zip(callback.outputs, response["data"], strict=True))}


def test_served_review_group_apply_download_reset_and_two_client_isolation(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    native, expected = build_mixed_codex_session(tmp_path / "reviewed", marker="REVIEW")
    # The full native family includes the delayed child. A browser's single
    # file upload receives the complete normalized195step snapshot with raw
    # provenance, rather than only the193step parent file.
    family = tv.load(native)
    assert len(family.steps) == 195
    path = native.parent / "whole-session.json"
    path.write_text(json.dumps(family.to_dict(include_raw=True)))
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    _load(app, a, path)
    _load(app, b, path)
    original = _download(app, a)[2]["data"]
    assert len(original["tasks"]) == 5
    assert original["usage"]["tokens"] == 35_153
    assert original["usage"]["cached_input"] == 16_612
    positions = [task["prompt_ref"]["step_position"] for task in original["tasks"]]
    _session_review(app, a, "review_stage", {
        "tasks-review-members": positions[:2], "tasks-review-title": "Reviewed repair + validation 中文",
    })
    assert "reviewed" not in _download(app, a)[2]["data"]
    preview = _session_review(app, a, "review_preview")
    assert "Review preview" in preview["tasks-review-preview"]
    applied = _session_review(app, a, "review_apply")
    assert "Reviewed repair + validation 中文" in applied["session-tasks-report"]
    report = _download(app, a)[2]["data"]
    assert report["reviewed"]["reviewed_units"] == 2
    assert report["reviewed"]["groups"][0]["usage"]["tokens"] == sum(expected["tokens"][:2])
    assert report["reviewed"]["groups"][0]["usage"]["cached_input"] == sum(expected["cached_input"][:2])
    assert report["tasks"] == original["tasks"] and report["usage"] == original["usage"]
    assert "reviewed" not in _download(app, b)[2]["data"]
    applied_definitions = json.loads(applied["tasks-review-definition-payload"])
    assert applied_definitions["groups"][0]["prompt_positions"] == positions[:2]
    _session_review(app, a, "review_reset")
    assert _download(app, a)[2]["data"] == original
    # Upload the exact bytes offered by the browser Blob download, then
    # verify that applying this imported definition reproduces the report.
    definition_file = tmp_path / "task-definitions.json"
    definition_file.write_text(applied["tasks-review-definition-payload"])
    with definition_file.open("rb") as handle:
        response = httpx.post(a.upload_url, files=[("files", (definition_file.name, handle))], timeout=30)
    response.raise_for_status()
    uploaded = {"path": response.json()[0], "orig_name": definition_file.name, "meta": {"_type": "gradio.FileData"}}
    _session_review(app, a, "review_upload", {"tasks-review-upload": uploaded})
    _session_review(app, a, "review_preview")
    _session_review(app, a, "review_apply")
    assert _download(app, a)[2]["data"] == report
    assert not expected["marker"].exists()


def test_definitions_download_is_a_local_blob_without_a_server_file_route(editor):
    source = task_review._DOWNLOAD_DEFINITIONS
    assert "new Blob([payload]" in source and "task-definitions.json" in source
    assert "URL.createObjectURL" in source and "URL.revokeObjectURL" in source
    assert "fetch(" not in source and "/gradio_api/file" not in source
    assert editor[1].review.payload.visible is False
    state = task_review.load_slots(editor[1].review)["tasks_review_state"]
    assert isinstance(state, gr.State) and state.skip_api
    assert isinstance(editor[1].review.members, gr.Dropdown)


def test_served_uploaded_review_is_validated_before_staging_and_clears_on_load(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    path, _ = build_mixed_codex_session(tmp_path / "uploaded", marker="UPLOAD")
    client = Client(app.local_url, verbose=False)
    _load(app, client, path)
    callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "review_upload")
    run = app.state_holder[client.session_hash][callback.inputs[0]._id]
    units = run.view("session_tasks").data["tasks"]
    document = {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": run.task_definitions_snapshot_sha256, "step_count": len(run.steps)},
        "groups": [{"id": "local-upload", "title": "Uploaded literal 中文", "prompt_positions": [units[0]["prompt_ref"]["step_position"]]}]}
    selected = tmp_path / "definitions.json"
    selected.write_text(json.dumps(document))
    with selected.open("rb") as handle:
        response = httpx.post(client.upload_url, files=[("files", (selected.name, handle))], timeout=30)
    response.raise_for_status()
    uploaded = {"path": response.json()[0], "orig_name": selected.name, "meta": {"_type": "gradio.FileData"}}
    staged_report = _session_review(app, client, "review_upload", {"tasks-review-upload": uploaded})
    assert "Draft changes are not applied" in staged_report["tasks-review-status"]
    _session_review(app, client, "review_preview")
    _session_review(app, client, "review_apply")
    assert _download(app, client)[2]["data"]["reviewed"]["groups"][0]["title"] == "Uploaded literal 中文"
    loaded = _load(app, client, path)
    assert "Reviewed task groups" not in loaded["session-tasks-report"]
    assert "reviewed" not in _download(app, client)[2]["data"]
