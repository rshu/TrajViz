"""Local notes retain exact anchors, prior revisions and browser isolation."""
from __future__ import annotations

import copy
import json
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
from gradio_client import Client
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.ui import review_notes_panel as panel
from agent_trajviz.insight.ui.shared import record_latest_run
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _call, _download, _load, tasks_dashboard as tasks_dashboard
from test_library_ui import _workflow_state


def source(count=145):
    run = tv.Trajectory.from_steps([{"role": "user" if position in (0, 1001) else "assistant",
        "session_id": "controlled-review", "text_preview": f"Recorded source {position}",
        **({"tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}} if position not in (0, 1001) else {})}
        for position in range(count)])
    for step in run.steps:
        step["index"] = 7
    return run


@pytest.fixture
def editor():
    with gr.Blocks(analytics_enabled=False) as app:
        state_run, nav, locale = gr.State(None), gr.State(None), gr.State("en")
        refs = panel.layout()
        panel.bind(refs, SimpleNamespace(state_run=state_run), nav, language=locale)
    functions = {fn.fn.__name__: fn.fn for fn in app.fns.values() if fn.fn}
    yield functions, refs, app
    app.close()


def start(run, name="review-unit"):
    navigation = {"epoch": name, "selected_position": len(run.steps) - 1}
    record_latest_run(name, run)
    return panel.pack_load(run, navigation)["review_notes_state"], navigation, gr.Request(session_hash=name)


def call(editor, name, run, state, nav, request, *args):
    return dict(zip(panel.NotesRefs.__dataclass_fields__, editor[0][name](run, state, nav, *args, request), strict=True))


def save(editor, run, state, nav, request, body="Original local opinion", alias="local-reviewer"):
    preview = call(editor, "review_note_preview", run, state, nav, request, alias, body)
    return call(editor, "review_note_save", run, preview["state"], nav, request, alias, body)


def test_preview_apply_revision_and_withdraw_preserve_history_and_source(editor):
    run = source()
    before = copy.deepcopy(run.to_dict(include_raw=True))
    state, nav, req = start(run)
    preview = call(editor, "review_note_preview", run, state, nav, req, "本地 <reviewer>", 'Literal <img src="https://example.invalid/a"> 中文')
    assert preview["payload"] == gr.skip() and preview["save"]["interactive"] is True
    assert "#tv-position-144" in preview["preview_html"] and "data-review-notes-epoch" in preview["preview_html"]
    assert "&lt;img" in preview["preview_html"] and '<img src="' not in preview["preview_html"]
    applied = call(editor, "review_note_save", run, preview["state"], nav, req, "本地 <reviewer>", 'Literal <img src="https://example.invalid/a"> 中文')
    first = json.loads(applied["payload"])
    assert first["notes"][0]["anchor"]["step_position"] == 144
    revised = save(editor, run, applied["state"], nav, req, "Revised opinion", "another-local-alias")
    withdrawn = call(editor, "review_note_withdraw", run, revised["state"], nav, req, "local-reviewer")
    document = json.loads(withdrawn["payload"])
    revisions = document["notes"][0]["revisions"]
    assert len(revisions) == 3 and revisions[-1]["state"] == "withdrawn"
    assert "body" not in revisions[-1] and "tags" not in revisions[-1]
    assert revisions[0]["body"].startswith("Literal <img") and revisions[1]["body"] == "Revised opinion"
    assert "Retained note history" in withdrawn["report"] and "body-free tombstone" in withdrawn["report"]
    assert run.to_dict(include_raw=True) == before


def test_changed_body_cannot_apply_an_old_preview(editor):
    run = source()
    state, nav, req = start(run)
    preview = call(editor, "review_note_preview", run, state, nav, req, "local", "First draft")
    rejected = call(editor, "review_note_save", run, preview["state"], nav, req, "local", "Different draft")
    assert rejected["state"] == gr.skip() and rejected["payload"] == gr.skip()
    assert "could not be updated" in rejected["status"]
    applied = call(editor, "review_note_save", run, preview["state"], nav, req, "local", "First draft")
    assert json.loads(applied["payload"])["notes"][0]["revisions"][0]["body"] == "First draft"


def test_reviewer_alias_whitespace_is_trimmed_and_a_blank_alias_is_named(editor):
    run = source()
    state, nav, req = start(run)
    preview = call(editor, "review_note_preview", run, state, nav, req, "alice ", "Trimmed alias opinion")
    assert "Preview only" in preview["status"] and preview["save"] == gr.update(interactive=True)
    saved = call(editor, "review_note_save", run, preview["state"], nav, req, "alice ", "Trimmed alias opinion")
    assert json.loads(saved["payload"])["notes"][0]["revisions"][0]["reviewer"] == "alice"
    for alias in ("   ", "\N{IDEOGRAPHIC SPACE}", "a" * 129, "tab\talias"):
        for name, args in (("review_note_preview", (alias, "Opinion")), ("review_note_withdraw", (alias,))):
            refused = call(editor, name, run, saved["state"], nav, req, *args)
            assert refused["state"] == gr.skip() and refused["payload"] == gr.skip()
            assert "Enter a local reviewer alias" in refused["status"] and "could not be updated" not in refused["status"]
    withdrawn = call(editor, "review_note_withdraw", run, saved["state"], nav, req, " bob ")
    revisions = json.loads(withdrawn["payload"])["notes"][0]["revisions"]
    assert [revision["reviewer"] for revision in revisions] == ["alice", "bob"] and revisions[-1]["state"] == "withdrawn"
    assert "别名" in translate("Enter a local reviewer alias of up to 128 printable characters.", "zh-CN")


def test_mutating_actions_ignore_repeat_clicks_while_pending(editor):
    modes: dict[str, set[str]] = {}
    for function in editor[2].fns.values():
        modes.setdefault(function.name, set()).add(function.trigger_mode)
    for name in ("review_note_preview", "review_note_save", "review_note_withdraw", "review_notes_upload", "review_notes_apply_import"):
        assert modes[name] == {"once"}, name
    for name in ("review_note_select", "review_note_lookup", "review_notes_find", "review_notes_previous", "review_notes_next",
                 "review_notes_history_previous", "review_notes_history_next", "review_note_dirty"):
        assert modes[name] == {"always_last"}, name


def test_a_queued_second_save_or_withdraw_keeps_the_success_status(editor):
    run = source()
    state, nav, req = start(run)
    saved = save(editor, run, state, nav, req, "Saved once", "local")
    assert "Saved a local note revision." in saved["status"]
    repeated = call(editor, "review_note_save", run, saved["state"], nav, req, "local", "Saved once")
    assert all(value == gr.skip() for value in repeated.values())
    withdrawn = call(editor, "review_note_withdraw", run, saved["state"], nav, req, "local")
    assert "Note withdrawn." in withdrawn["status"]
    repeated = call(editor, "review_note_withdraw", run, withdrawn["state"], nav, req, "local")
    assert all(value == gr.skip() for value in repeated.values())
    assert len(json.loads(withdrawn["payload"])["notes"][0]["revisions"]) == 2
    # A Save whose preview an edit discarded is not a repeat: it still asks for a new preview.
    for before in (saved["state"], panel.pack_load(run, nav)["review_notes_state"]):
        draft = call(editor, "review_note_preview", run, before, nav, req, "local", "Unsaved text")
        edited = call(editor, "review_note_dirty", run, draft["state"], nav, req)
        stale = call(editor, "review_note_save", run, edited["state"], nav, req, "local", "Unsaved text")
        assert stale["state"] == gr.skip() and stale["payload"] == gr.skip() and "could not be updated" in stale["status"]


def test_save_refuses_a_new_note_after_the_workflow_selection_changed(editor):
    run = source(20)
    state, nav, req = start(run)
    at_10, at_12 = {**nav, "selected_position": 10}, {**nav, "selected_position": 12}
    preview = call(editor, "review_note_preview", run, state, at_10, req, "local", "Opinion about position 10")
    assert "#tv-position-10" in preview["preview_html"]
    moved = call(editor, "review_note_save", run, preview["state"], at_12, req, "local", "Opinion about position 10")
    assert moved["state"] == gr.skip() and moved["payload"] == gr.skip()
    assert "The selected Workflow step changed after the preview." in moved["status"]
    assert "预览" in translate("The selected Workflow step changed after the preview. Preview the note again.", "zh-CN")
    saved = call(editor, "review_note_save", run, preview["state"], at_10, req, "local", "Opinion about position 10")
    assert json.loads(saved["payload"])["notes"][0]["anchor"]["step_position"] == 10
    # A revision keeps its note's immutable anchor, whichever step is selected now.
    revision = call(editor, "review_note_preview", run, saved["state"], at_12, req, "local", "Revised opinion")
    revised = call(editor, "review_note_save", run, revision["state"], at_12, req, "local", "Revised opinion")
    note = json.loads(revised["payload"])["notes"][0]
    assert note["anchor"]["step_position"] == 10 and note["revisions"][-1]["body"] == "Revised opinion"


def test_rejected_upload_preserves_populated_draft_applied_payload_and_editor(editor, tmp_path):
    run = source()
    state, nav, _req = start(run)
    req = gr.Request()
    applied = save(editor, run, state, nav, req)
    preview = call(editor, "review_note_preview", run, applied["state"], nav, req, "alias", "Unapplied populated draft")
    invalid = tmp_path / "invalid.json"
    invalid.write_text('{"type":"not-review-notes"}')
    rejected = call(editor, "review_notes_upload", run, preview["state"], nav, req, str(invalid))
    assert rejected["upload"] is None
    assert all(rejected[key] == gr.skip() for key in ("state", "body", "reviewer", "payload", "preview_html"))
    saved = call(editor, "review_note_save", run, preview["state"], nav, req, "alias", "Unapplied populated draft")
    assert json.loads(saved["payload"])["notes"][0]["revisions"][-1]["body"] == "Unapplied populated draft"


def test_import_names_a_source_binding_mismatch(editor, tmp_path):
    from agent_trajviz.insight.review_notes import create_review_notes

    notebook = create_review_notes(source(), review_id="different-recording")
    selected = tmp_path / "review.json"
    selected.write_text(json.dumps(notebook.to_dict()), encoding="utf-8")
    run = source()
    run.steps[0]["text_preview"] = "Different recorded user prompt"
    state, navigation, _request = start(run)
    rejected = call(editor, "review_notes_upload", run, state, navigation, gr.Request(), str(selected))
    assert "The current recording or its step anchors differ." in rejected["status"]
    assert rejected["state"] == gr.skip()
    assert rejected["apply_import"] == gr.skip()


def test_import_is_explicit_and_same_notebook_forks_do_not_replace_notes(editor, tmp_path):
    run = source()
    state, nav, _req = start(run)
    req = gr.Request()
    original = save(editor, run, state, nav, req)
    left = save(editor, run, original["state"], nav, req, "Left branch")
    right = save(editor, run, original["state"], nav, req, "Right branch")
    file = tmp_path / "fork.json"
    file.write_text(left["payload"])
    rejected = call(editor, "review_notes_upload", run, right["state"], nav, req, str(file))
    assert rejected["state"] == gr.skip() and rejected["payload"] == gr.skip()
    blank, _, _ = start(run)
    imported = call(editor, "review_notes_upload", run, blank, nav, req, str(file))
    assert imported["payload"] == gr.skip() and imported["apply_import"]["interactive"] is True
    applied = call(editor, "review_notes_apply_import", run, imported["state"], nav, req)
    assert json.loads(applied["payload"]) == json.loads(left["payload"])


def test_history_lookup_filter_and_locale_leave_literal_data_unchanged(editor):
    run = source()
    state, nav, req = start(run)
    applied = save(editor, run, state, nav, req, "Literal 中文 opinion", "reviewer-中文")
    identity = json.loads(applied["payload"])["notes"][0]["id"]
    looked_up = call(editor, "review_note_lookup", run, applied["state"], nav, req, identity)
    assert looked_up["body"]["value"] == "Literal 中文 opinion"
    locale_state, dropdown = editor[0]["review_notes_locale"](run, looked_up["state"], "zh-CN", req)
    assert dropdown["choices"][0][0] == "新笔记" and locale_state["document"] == applied["state"]["document"]
    filtered = call(editor, "review_notes_find", run, locale_state, nav, req, 5, False)
    assert "0 matching notes" in filtered["report"] and "Retained note history" in filtered["report"]
    validate_catalog()
    assert translate("Withdrawal keeps prior note revisions.", "zh-CN") == "撤回会保留笔记的历史修订。"


def test_pending_results_are_suppressed_after_source_replacement(editor):
    run, replacement = source(), source()
    state, nav, req = start(run)
    from agent_trajviz.insight.ui import review_notes_panel
    original = review_notes_panel.revise_review_note
    def replacing(*args, **kwargs):
        result = original(*args, **kwargs)
        record_latest_run(req.session_hash, replacement)
        return result
    with patch.object(review_notes_panel, "revise_review_note", replacing):
        stale = call(editor, "review_note_preview", run, state, nav, req, "alias", "Late old result")
    assert all(value == gr.skip() for value in stale.values())


def test_download_uses_only_local_applied_blob_without_file_route(editor):
    assert "new Blob([payload]" in panel.DOWNLOAD_JS
    assert "trajectory-review-notes.json" in panel.DOWNLOAD_JS
    assert "fetch(" not in panel.DOWNLOAD_JS and "/gradio_api/file" not in panel.DOWNLOAD_JS
    assert editor[1].payload.visible is False and isinstance(editor[1].state, gr.State)


def test_current_notes_and_retained_history_have_independent_bounded_pages(editor):
    from agent_trajviz.insight.review_notes import create_review_notes, revise_review_note
    run = source(6)
    state, nav, req = start(run)
    notebook = create_review_notes(run, review_id="controlled-pages")
    for number in range(21):
        notebook = revise_review_note(run, notebook, note_id=f"note-{number:02d}", reviewer="local",
            timestamp="2026-12-01T00:00:00Z", body=f"Opinion {number}", step_position=5)
    for number in range(21):
        notebook = revise_review_note(run, notebook, note_id="note-00", reviewer="local",
            timestamp="2026-12-01T00:00:00Z", body=f"Retained opinion {number}", step_position=5)
    state["document"] = notebook.to_dict()
    first = call(editor, "review_notes_find", run, state, nav, req, None, False)
    assert "20 of 21 matching notes" in first["report"] and first["following"]["interactive"] is True
    second = call(editor, "review_notes_next", run, first["state"], nav, req)
    assert "1 of 21 matching notes" in second["report"]
    assert all(value == gr.skip() for value in call(editor, "review_notes_next", run, second["state"], nav, req).values())
    found = call(editor, "review_note_lookup", run, second["state"], nav, req, "note-00")
    assert "20 of 22 retained revisions" in found["report"] and found["history_following"]["interactive"] is True
    history = call(editor, "review_notes_history_next", run, found["state"], nav, req)
    assert "2 of 22 retained revisions" in history["report"]
    assert history["state"]["offset"] == 20 and history["state"]["history_offset"] == 20
    assert all(value == gr.skip() for value in call(editor, "review_notes_history_next", run, history["state"], nav, req).values())


def test_loading_saved_notes_enables_the_note_picker_with_their_ids():
    from agent_trajviz.insight.review_notes import create_review_notes, revise_review_note
    run = source(6)
    notebook = revise_review_note(run, create_review_notes(run, review_id="loaded-notes"), note_id="n1",
        reviewer="local", timestamp="2026-12-01T00:00:00Z", body="Loaded opinion", step_position=5)
    # The layout creates the picker disabled, and an update without
    # ``interactive`` keeps it that way in a session that had no run.
    picker = panel.pack_load(run, {"epoch": "loaded", "selected_position": 5}, notes=notebook)["review_notes_note"]
    assert picker.get("interactive") is True
    assert [value for _label, value in picker["choices"]] == ["", "n1"] and picker["value"] == ""


def test_served_long_exact_note_roundtrip_and_second_browser_isolation(tasks_dashboard, tmp_path):
    run, app = source(2105), tasks_dashboard
    path = tmp_path / "long-review-source.json"
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    loaded = _load(app, a, path)
    _load(app, b, path)
    before = _download(app, a)[2]["data"]
    assert before["usage"]["tokens"] == 21030
    navigation = _workflow_state(loaded)
    _call(app, a, "navigate", {"wf-navigation-request": json.dumps({"epoch": navigation["epoch"], "kind": "position", "value": 2104, "request_id": 1})})
    values = {"review-notes-reviewer": "local-A", "review-notes-body": "Late note 中文 <script>inert</script>"}
    preview = _session_review(app, a, "review_note_preview", values)
    assert "#tv-position-2104" in preview["review-notes-preview-result"]
    saved = _session_review(app, a, "review_note_save", values)
    document = json.loads(saved["review-notes-payload"])
    assert document["notes"][0]["anchor"]["step_position"] == 2104
    assert "&lt;script&gt;inert" in saved["review-notes-report"]
    assert _download(app, a)[2]["data"] == before and _download(app, b)[2]["data"] == before
    filename = tmp_path / "notes.json"
    filename.write_text(saved["review-notes-payload"])
    with filename.open("rb") as handle:
        response = httpx.post(b.upload_url, files=[("files", (filename.name, handle))], timeout=30)
    response.raise_for_status()
    upload = {"path": response.json()[0], "orig_name": filename.name, "meta": {"_type": "gradio.FileData"}}
    staged = _session_review(app, b, "review_notes_upload", {"review-notes-upload": upload})
    assert staged["review-notes-apply-import"]["interactive"] is True
    imported = _session_review(app, b, "review_notes_apply_import")
    assert json.loads(imported["review-notes-payload"]) == document
    withdrawn = _session_review(app, a, "review_note_withdraw", {"review-notes-reviewer": "local-A"})
    assert json.loads(withdrawn["review-notes-payload"])["notes"][0]["revisions"][-1]["state"] == "withdrawn"
    b_state = _session_review(app, b, "review_note_lookup", {"review-notes-lookup-id": document["notes"][0]["id"]})
    assert "body-free tombstone" not in b_state["review-notes-report"]
    cleared = _load(app, a, None)
    assert cleared["review-notes-payload"] == "" and cleared["review-notes-report"] == ""
