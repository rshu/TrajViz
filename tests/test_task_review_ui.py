"""Reviewed grouping is staged, source-bound and separate from originals."""
from __future__ import annotations

import copy
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import gradio as gr
import pytest
import httpx
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.i18n import catalog, translate, validate_catalog
from agent_trajviz.i18n.catalog_task_review import ZH_CN as TASK_REVIEW_ZH_CN
from agent_trajviz.insight import task_definitions
from agent_trajviz.insight.presenters.task_review import render_reviewed_groups
from agent_trajviz.insight.ui import task_review, tasks_tab
from agent_trajviz.insight.ui.shared import record_latest_run
from test_label_review_ui import _fetch_download, _http_event, _upload
from test_tasks_workflow_http import (
    _download, _load, tasks_dashboard as tasks_dashboard,
)
from test_task_definitions import _count_builds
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
    if name in {"review_apply", "review_reset"} and not values:
        values = ("Local reviewer", "Verify intent grouping")
    result = editor[0][name](run, state, *values, request)
    names = [*task_review.controls(editor[1].review), "task_result", "task_export"]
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


def test_review_clicks_reuse_the_draft_pin_and_validate_the_review(editor, monkeypatch):
    run = run_with_units()
    state, req = initial(run)  # loading renders the Tasks view once
    calls = _count_builds(monkeypatch)
    stage = staged(editor, run, state, req)
    assert calls["build_task_evidence"] == 0
    assert calls["task_definitions_snapshot_sha256"] == 1  # starting draft
    result = applied(editor, run, stage["state"], req)
    before = calls.copy()
    assert before["task_definitions_snapshot_sha256"] == 4  # preview, apply and export
    split = call(editor, "review_split", run, result["state"], req)
    monkeypatch.setattr(task_review, "_read_upload", lambda *_: copy.deepcopy(result["state"]["applied"]))
    upload = call(editor, "review_upload", run, split["state"], req, "controlled.json")
    assert calls == before  # splitting and uploading reuse the starting draft pin
    reapplied = applied(editor, run, upload["state"], req)
    reset = call(editor, "review_reset", run, reapplied["state"], req)
    # Every click above succeeded, so none skipped its work by failing early.
    assert "not applied" in stage["status"] and "not applied" in upload["status"]
    assert split["state"]["draft"]["groups"] == [] and upload["state"]["draft"]["groups"]
    assert "Reviewed task groups" in result["task_result"] and "Reviewed task groups" in reapplied["task_result"]
    assert "Automatic request units restored" in reset["status"] and len(editor[2]) == 3
    assert editor[2][1]["data"] == editor[2][0]["data"] and "reviewed" not in editor[2][2]["data"]


def test_restaging_a_group_keeps_its_position(editor):
    run = run_with_units(4)
    state, req = initial(run)
    first = staged(editor, run, state, req, members=(0,), title="First")["state"]
    new = call(editor, "review_group", run, first, req, "")["state"]
    both = staged(editor, run, new, req, members=(2,), title="Second")["state"]
    first_id, second_id = (group["id"] for group in both["draft"]["groups"])
    digest = call(editor, "review_preview", run, both, req)["state"]["validated"]
    chosen = call(editor, "review_group", run, both, req, first_id)["state"]
    unchanged = staged(editor, run, chosen, req, members=(0,), title="First")["state"]
    assert unchanged["draft"]["groups"] == both["draft"]["groups"]
    assert call(editor, "review_preview", run, unchanged, req)["state"]["validated"] == digest
    edited = staged(editor, run, unchanged, req, members=(0, 4), title="First renamed")
    assert edited["state"]["draft"]["groups"] == [
        {"id": first_id, "title": "First renamed", "prompt_positions": [0, 4]},
        {"id": second_id, "title": "Second", "prompt_positions": [2]},
    ]
    assert edited["group"]["choices"] == [("New group", ""), ("First renamed", first_id), ("Second", second_id)]
    applied(editor, run, edited["state"], req)
    assert [group["id"] for group in editor[2][-1]["data"]["reviewed"]["groups"]] == [first_id, second_id]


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


_UNREADABLE = "The task definitions file could not be read. Choose a UTF-8 JSON file of at most 512 KiB."
_NOT_DEFINITIONS = "This file is not a valid task definitions document."
_UNSUPPORTED = "This task definitions file uses an unsupported type or schema version."
_OVERLAPPING = "A request unit can belong to only one group."
_TOO_LARGE = "This trajectory is too large to pin reviewed task definitions."
_UNPINNABLE = "This trajectory contains values that cannot be pinned for reviewed task definitions."
_LONG_QUERY = "Search text can be at most 256 characters."
_EDITOR_FAILURE = "The review could not be updated. Check the group title and request membership."


_UPLOAD_FAILURES = {
    "missing": _UNREADABLE, "oversized": _UNREADABLE, "not_json": _UNREADABLE, "duplicate_key": _UNREADABLE,
    "outside_uploads": _UNREADABLE, "not_an_object": _NOT_DEFINITIONS, "missing_groups": _NOT_DEFINITIONS,
    "duplicate_group": _NOT_DEFINITIONS, "not_a_request": _NOT_DEFINITIONS, "overlapping": _NOT_DEFINITIONS,
    "newer_schema": _UNSUPPORTED,
}


@pytest.mark.parametrize("case", list(_UPLOAD_FAILURES))
def test_upload_failures_name_the_file_problem(editor, tmp_path, monkeypatch, case):
    expected = _UPLOAD_FAILURES[case]
    run = run_with_units()
    state, req = initial(run)
    uploads = tmp_path / "uploads"
    uploads.mkdir()
    monkeypatch.setattr(gr.utils, "get_upload_folder", lambda: str(uploads))
    group = {"id": "kept", "title": "Kept", "prompt_positions": [0]}
    document = {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": run.task_definitions_snapshot_sha256, "step_count": len(run.steps)},
        "groups": [group]}
    contents = {
        "oversized": b" " * (task_definitions.MAX_BYTES + 1), "not_json": b"{not json",
        "duplicate_key": b'{"groups": [], "groups": []}', "outside_uploads": json.dumps(document).encode(),
        "not_an_object": json.dumps([group]).encode(),
        "missing_groups": json.dumps({key: document[key] for key in ("type", "schema_version", "source")}).encode(),
        "duplicate_group": json.dumps({**document, "groups": [group, {**group, "prompt_positions": [2]}]}).encode(),
        "not_a_request": json.dumps({**document, "groups": [{**group, "prompt_positions": [1]}]}).encode(),
        "overlapping": json.dumps({**document, "groups": [group, {**group, "id": "other"}]}).encode(),
        "newer_schema": json.dumps({**document, "schema_version": 2}).encode(),
    }
    path = (tmp_path if case == "outside_uploads" else uploads) / f"{case}.json"
    if case in contents:
        path.write_bytes(contents[case])
    result = call(editor, "review_upload", run, state, req, str(path))
    assert expected in result["status"] and _EDITOR_FAILURE not in result["status"]
    assert path.name not in result["status"] and str(tmp_path) not in result["status"]
    assert result["state"] == gr.skip() and result["upload"] is None
    assert f"at most {task_definitions.MAX_BYTES // 1024} KiB" in _UNREADABLE


def test_editor_failures_name_their_cause(editor):
    run = run_with_units()
    state, req = initial(run)
    draft = staged(editor, run, state, req, members=(0, 2))["state"]
    new = call(editor, "review_group", run, draft, req, "")["state"]
    overlap = staged(editor, run, new, req, members=(2, 4), title="Overlapping")
    assert _OVERLAPPING in overlap["status"]
    query = call(editor, "review_query", run, new, req, "x" * 257)
    assert _LONG_QUERY in query["status"]
    # The group title and membership are still what a rejected edit can fix.
    untitled = staged(editor, run, new, req, members=(4,), title=" ")
    empty = staged(editor, run, new, req, members=(), title="Empty group")
    assert _EDITOR_FAILURE in untitled["status"] and _EDITOR_FAILURE in empty["status"]
    assert all(result["state"] == gr.skip() for result in (overlap, query, untitled, empty))


@pytest.mark.parametrize("cause", ["snapshot_limit", "invalid_snapshot"])
def test_unpinnable_trajectory_names_the_pin_failure(editor, monkeypatch, cause):
    if cause == "snapshot_limit":
        run, expected = run_with_units(), _TOO_LARGE
        monkeypatch.setattr(task_definitions, "MAX_STEPS", len(run.steps) - 1)
    else:
        # A plugin format can keep a step value that is not JSON.
        run = tv.Trajectory.from_steps([{**step, "custom": object()} for step in run_with_units().steps])
        expected = _UNPINNABLE
    state, req = initial(run)
    for name, values in (("review_stage", ([0], "Pinned")), ("review_preview", ())):
        result = call(editor, name, run, state, req, *values)
        assert expected in result["status"] and result["state"] == gr.skip()


def test_review_failure_messages_are_translated():
    translations = catalog()
    for message in (_UNREADABLE, _NOT_DEFINITIONS, _UNSUPPORTED, _OVERLAPPING, _TOO_LARGE, _UNPINNABLE, _LONG_QUERY):
        # An earlier catalog with the same key would win over this one.
        assert translations[message] == TASK_REVIEW_ZH_CN[message] != message
        assert translate(message, "zh-CN") == TASK_REVIEW_ZH_CN[message]
    validate_catalog()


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
    translated_state, dropdown, _ = editor[0]["review_locale"](run, stage["state"], "zh-CN", None, req)
    assert dropdown["choices"][0] == ("新建分组", "")
    assert dropdown["choices"][1][0] == "Keep English 原文"
    result = applied(editor, run, translated_state, req)
    reset = call(editor, "review_reset", run, result["state"], req)
    assert reset["group"]["choices"][0] == ("新建分组", "")


def test_locale_change_without_a_loaded_run_only_relabels_the_empty_editor(editor):
    # A saved language is restored before any session loads, while the review
    # state is still the component default; a failed load leaves a cleared one.
    req = gr.Request(session_hash="review-before-load")
    for state in ({}, task_review.pack_load()["tasks_review_state"]):
        kept, dropdown, revision = editor[0]["review_locale"](None, state, "zh-CN", None, req)
        assert kept == revision == gr.skip()
        assert dropdown["choices"] == [("新建分组", "")] and dropdown["value"] == ""
    loaded = run_with_units()  # the registry holds runs weakly
    record_latest_run(req.session_hash, loaded)
    assert editor[0]["review_locale"](None, {}, "zh-CN", None, req) == (gr.skip(), gr.skip(), gr.skip())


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
    values = {"tasks-review-history-reviewer": "Local reviewer", "tasks-review-history-reason": "Verify intent grouping",
              **(values or {})}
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


def test_served_group_history_attributes_staged_batch_and_restores_by_exact_revision(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    native, _ = build_mixed_codex_session(tmp_path / "group-history", marker="GROUP_HISTORY")
    trajectory = tv.load(native)
    assert len(trajectory.steps) == 195
    source = tmp_path / "session.json"
    source.write_text(json.dumps(trajectory.to_dict(include_raw=True)), encoding="utf-8")
    upload_url = app.local_url.rstrip("/") + "/gradio_api/upload"
    a, b = [SimpleNamespace(session_hash=uuid4().hex, upload_url=upload_url) for _ in range(2)]
    prefix = "tasks-review-history"

    def event(name, values=None, *, client=a):
        return _http_event(app, client, name, values)

    for client in (a, b):
        event("_do_load", {"Trajectory (.json / .jsonl / .zstd / .zip)": _upload(client, source),
                           "Format": "", "Captured session": None}, client=client)
    original = _download(app, a)[2]["data"]
    assert len(original["tasks"]) == 5
    assert original["usage"]["tokens"] == 35_153
    positions = [task["prompt_ref"]["step_position"] for task in original["tasks"]]
    event("review_stage", {"tasks-review-members": positions[:2], "tasks-review-title": "Review first requests"})
    event("review_group", {"tasks-review-group": ""})
    event("review_stage", {"tasks-review-members": positions[2:4], "tasks-review-title": "Review later requests"})
    event("review_preview")
    rejected = event("review_apply")
    assert "Enter a reviewer name and reason" in rejected["tasks-review-status"]
    assert _download(app, a)[2]["data"] == original

    authors = {f"{prefix}-reviewer": "核查者 <literal>", f"{prefix}-reason": "Visible intent <mark> 原文"}
    accepted = event("review_apply", authors)
    assert "1 saved task revisions" in accepted[f"{prefix}-history"]
    assert "&lt;literal&gt;" in accepted[f"{prefix}-history"]
    assert "&lt;mark&gt;" in accepted[f"{prefix}-history"]
    reviewed = _download(app, a)[2]["data"]
    assert reviewed["usage"] == original["usage"]
    assert _download(app, b)[2]["data"] == original

    first_file = tmp_path / "first-history.json"
    first_file.write_bytes(_fetch_download(app, event("review_prepare_history")[f"{prefix}-download"]))
    first = tv.read_task_review_history(trajectory, first_file.read_bytes())
    assert len(first.document["revisions"]) == 1
    assert [row["prompt_positions"] for row in tv.replay_task_review_revision(trajectory, first)["groups"]] == [
        positions[:2], positions[2:4]]
    preview = event("review_inspect_revision", {f"{prefix}-revision": 1})
    assert f"#tv-position-{positions[2]}" in preview[f"{prefix}-revision-preview"]
    event("review_inspect_revision", {f"{prefix}-revision": 0})
    mismatched = event("review_restore_revision", {**authors, f"{prefix}-revision": 1})
    assert "Inspect the revision before restoring" in mismatched["tasks-review-status"]
    event("review_restore_revision", {**authors, f"{prefix}-revision": 0})
    assert _download(app, a)[2]["data"] == original

    later_file = tmp_path / "later-history.json"
    later_file.write_bytes(_fetch_download(app, event("review_prepare_history")[f"{prefix}-download"]))
    later = tv.read_task_review_history(trajectory, later_file.read_bytes())
    assert len(later.document["revisions"]) == 2
    for file, projection in ((first_file, reviewed), (later_file, original)):
        selected = _upload(b, file)
        staged = event("review_preview_history_file", {f"{prefix}-upload": selected}, client=b)
        assert staged[f"{prefix}-apply-file"]["interactive"]
        delayed = event("review_history_file_changed", {f"{prefix}-upload": selected}, client=b)
        assert delayed[f"{prefix}-apply-file"] == gr.skip()
        assert delayed[f"{prefix}-preview-file"]["interactive"]
        other = _upload(b, first_file if file == later_file else later_file)
        wrong = event("review_apply_history", {f"{prefix}-upload": other}, client=b)
        assert "Preview a matching task history" in wrong["tasks-review-status"]
        imported = event("review_apply_history", {f"{prefix}-upload": selected}, client=b)
        assert imported["tasks-review-download"]["interactive"]
        if projection is original:
            assert json.loads(imported["tasks-review-definition-payload"])["groups"] == []
        assert _download(app, b)[2]["data"] == projection
    refused = event("review_preview_history_file", {f"{prefix}-upload": _upload(b, first_file)}, client=b)
    assert not refused[f"{prefix}-apply-file"]["interactive"]
    assert _download(app, b)[2]["data"] == original
