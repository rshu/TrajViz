"""Per-browser, source-bound local reviewer notebooks for Workflow."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import gradio as gr

from ...i18n import text, translate
from ..presenters import review_notes as present
from ..review_notes import (ReviewNotesError, _text, build_review_notes, create_review_notes, read_review_notes_file, revise_review_note,
                            validate_review_notes, validate_review_notes_import)
from .shared import is_latest_run

_PAGE = 20
_FAILED = "The notes could not be updated. Review the source, alias, note and revision history."
# Refusals the reviewer can correct in a named field; anything else stays generic.
_SOURCE_CHANGED = "The current recording or its step anchors differ. Load the recording used to save this notebook."
_REFUSALS = {"invalid_alias": "Enter a local reviewer alias of up to 128 printable characters.",
             "target_changed": "The selected Workflow step changed after the preview. Preview the note again.",
             "review_snapshot_mismatch": _SOURCE_CHANGED, "review_step_mismatch": _SOURCE_CHANGED}
DOWNLOAD_JS = """(payload) => {
 if (typeof payload !== 'string' || !payload) return;
 const url = URL.createObjectURL(new Blob([payload], {type:'application/json;charset=utf-8'}));
 const a = document.createElement('a'); a.href=url; a.download='trajectory-review-notes.json';
 document.body.appendChild(a); a.click(); a.remove(); setTimeout(()=>URL.revokeObjectURL(url),1000);
}"""


@dataclass
class NotesRefs:
    target: Any
    reviewer: Any
    note: Any
    body: Any
    preview: Any
    save: Any
    withdraw: Any
    lookup_id: Any
    lookup: Any
    filter_position: Any
    find: Any
    include_withdrawn: Any
    previous: Any
    following: Any
    history_previous: Any
    history_following: Any
    upload: Any
    apply_import: Any
    preview_html: Any
    report: Any
    status: Any
    state: Any
    download: Any
    payload: Any


def layout() -> NotesRefs:
    with gr.Accordion("Review notes", open=False, elem_id="review-notes-panel"):
        gr.HTML("<style>" + present.CSS + "</style><p>" + text("Reviewer aliases are local assertions.")
                + " " + text("Withdrawal keeps prior note revisions.") + "</p>")
        target = gr.HTML("", elem_id="review-notes-target")
        with gr.Row(elem_classes=["review-notes-controls"]):
            reviewer = gr.Textbox(label="Local reviewer alias", interactive=False, max_lines=1, elem_id="review-notes-reviewer")
            note = gr.Dropdown(label="Note to revise", choices=[("New note", "")], value="", interactive=False, elem_id="review-notes-note")
        body = gr.Textbox(label="Literal review note", lines=3, max_lines=8, interactive=False, elem_id="review-notes-body")
        with gr.Row(elem_classes=["review-notes-controls"]):
            preview = gr.Button("Preview note", interactive=False, elem_id="review-notes-preview")
            save = gr.Button("Save note revision", interactive=False, elem_id="review-notes-save")
            withdraw = gr.Button("Withdraw selected note", interactive=False, elem_id="review-notes-withdraw")
        preview_html = gr.HTML("", elem_id="review-notes-preview-result")
        with gr.Row(elem_classes=["review-notes-controls"]):
            filter_position = gr.Number(label="Find notes at position", value=None, precision=0, minimum=0, interactive=False, elem_id="review-notes-filter")
            find = gr.Button("Find review notes", interactive=False, elem_id="review-notes-find")
            include_withdrawn = gr.Checkbox(label="Include withdrawn notes", interactive=False, elem_id="review-notes-include-withdrawn")
        with gr.Row(elem_classes=["review-notes-controls"]):
            lookup_id = gr.Textbox(label="Exact note ID", interactive=False, elem_id="review-notes-lookup-id")
            lookup = gr.Button("Look up note history", interactive=False, elem_id="review-notes-lookup")
        report = gr.HTML("", elem_id="review-notes-report")
        with gr.Row(elem_classes=["review-notes-controls"]):
            previous = gr.Button("Previous notes", interactive=False, elem_id="review-notes-previous")
            following = gr.Button("Next notes", interactive=False, elem_id="review-notes-next")
            history_previous = gr.Button("Previous note revisions", interactive=False, elem_id="review-notes-history-previous")
            history_following = gr.Button("Next note revisions", interactive=False, elem_id="review-notes-history-next")
        with gr.Row(elem_classes=["review-notes-controls"]):
            upload = gr.UploadButton("Import review notes JSON", type="filepath", file_types=[".json"], interactive=False, elem_id="review-notes-upload")
            apply_import = gr.Button("Apply imported notes", interactive=False, elem_id="review-notes-apply-import")
            download = gr.Button("Download applied review notes JSON", interactive=False, elem_id="review-notes-download")
        payload = gr.Textbox(value="", visible=False, interactive=False, elem_id="review-notes-payload")
        status = gr.HTML("", elem_id="review-notes-status")
        state = gr.State({})
    return NotesRefs(target, reviewer, note, body, preview, save, withdraw, lookup_id, lookup, filter_position, find,
        include_withdrawn, previous, following, history_previous, history_following, upload, apply_import, preview_html,
        report, status, state, download, payload)


def load_slots(refs: NotesRefs) -> dict:
    return {"review_notes_" + key: getattr(refs, key) for key in NotesRefs.__dataclass_fields__}


def _selected(state):
    return next((note for note in (state.get("document") or {}).get("notes", []) if note["id"] == state["selected"]), None)


def _refresh(run, state):
    report = build_review_notes(run, state["document"], offset=state["offset"], limit=_PAGE,
        selected_position=state["filter"], include_withdrawn=state["include_withdrawn"],
        history_note_id=state["selected"] or None, history_offset=state["history_offset"])
    ids = [row["id"] for row in report["rows"]]
    if state["selected"] and state["selected"] not in ids:
        ids.append(state["selected"])
    state = {**state, "visible": ids, "offset": report["window"]["offset"], "history_offset": report["history"]["window"]["offset"],
        "next_offset": report["window"]["offset"] + report["window"]["returned"] if report["window"]["has_more"] else None,
        "history_next_offset": report["history"]["window"]["offset"] + report["history"]["window"]["returned"] if report["history"]["window"]["has_more"] else None}
    choice = [(translate("New note", state["locale"]), ""), *((identity, identity) for identity in ids)]
    note = _selected(state)
    payload = json.dumps(state["document"], ensure_ascii=False, separators=(",", ":")) if state["document"] is not None else ""
    return {"state": state, "report": present.render_review_notes(report, epoch=state["epoch"]),
        "note": gr.update(choices=choice, value=state["selected"]), "payload": payload,
        "download": gr.update(interactive=bool(payload)), "withdraw": gr.update(interactive=bool(note) and note["revisions"][-1]["state"] == "current"),
        "previous": gr.update(interactive=state["offset"] > 0), "following": gr.update(interactive=report["window"]["has_more"]),
        "history_previous": gr.update(interactive=state["history_offset"] > 0), "history_following": gr.update(interactive=report["history"]["window"]["has_more"])}


def pack_load(run=None, navigation=None, *, notes=None, locale="en") -> dict:
    enabled = run is not None
    state = {"base": id(run) if run is not None else None, "epoch": (navigation or {}).get("epoch", ""), "review_id": None,
             "document": None, "draft": None, "imported": None, "selected": "", "offset": 0,
             "history_offset": 0, "next_offset": None, "history_next_offset": None,
             "filter": None, "include_withdrawn": False, "visible": [], "locale": locale}
    values = {key: gr.update(interactive=enabled) for key in ("reviewer", "note", "body", "preview", "lookup_id", "lookup", "filter_position", "find", "include_withdrawn", "upload")}
    values.update({key: gr.update(interactive=False) for key in ("save", "withdraw", "previous", "following", "history_previous", "history_following", "apply_import", "download")})
    values.update(reviewer=gr.update(value="", interactive=enabled), body=gr.update(value="", interactive=enabled),
        note=gr.update(choices=[(translate("New note", locale), "")], value="", interactive=enabled), lookup_id=gr.update(value="", interactive=enabled),
        filter_position=gr.update(value=None, interactive=enabled), include_withdrawn=gr.update(value=False, interactive=enabled),
        upload=gr.update(value=None, interactive=enabled), target=present.selected_html((navigation or {}).get("selected_position"), epoch=state["epoch"]) if enabled else "",
        preview_html="", report="", status="", state=state, payload="")
    if run is not None and notes is not None:
        notebook = validate_review_notes(run, notes)
        state.update(document=notebook.to_dict(), review_id=notebook.document["review_id"])
        values.update(_refresh(run, state))
        # _refresh's picker update has no ``interactive`` key, so the picker
        # would otherwise keep a fresh session's disabled layout state.
        values["note"] = {**values["note"], "interactive": enabled}
    return {"review_notes_" + key: value for key, value in values.items()}


def bind(refs: NotesRefs, shared, navigation, *, language=None, load_events=()):
    fields = tuple(NotesRefs.__dataclass_fields__)
    outputs = [getattr(refs, key) for key in fields]
    def pack(values):
        return tuple(values.get(key, gr.skip()) for key in fields)
    def current(run, state):
        return (validate_review_notes(run, state["document"]) if state["document"] is not None
                else create_review_notes(run, review_id=uuid4().hex))

    def handle(run, state, nav, request, *, action, alias="", body="", value=None, position=None, withdrawn=False):
        session = getattr(request, "session_hash", None)
        if (run is None or not isinstance(state, dict) or state.get("base") != id(run) or not isinstance(nav, dict)
                or nav.get("epoch") != state.get("epoch") or not is_latest_run(session, run)):
            return pack({})
        state = dict(state)
        # Stored aliases are stripped; surrounding whitespace is not part of the assertion.
        alias = alias.strip() if isinstance(alias, str) else alias
        try:
            if action in {"preview", "withdraw"} and not _text(alias, 128):
                raise ValueError("invalid_alias")
            if action == "preview":
                notebook, note = current(run, state), _selected(state)
                target = note["anchor"].get("step_position") if note else nav.get("selected_position")
                if note is None and (type(target) is not int or not 0 <= target < len(run.steps)):
                    raise ValueError("invalid_target")
                identity = note["id"] if note else uuid4().hex
                candidate = revise_review_note(run, notebook, note_id=identity, reviewer=alias,
                    timestamp=datetime.now(UTC).isoformat(), body=body, tags=note["revisions"][-1].get("tags", []) if note else [],
                    step_position=target, expected_document_sha256=notebook.sha256, expected_note_revision=len(note["revisions"]) if note else 0)
                # A new note pins the step selected now; a revision keeps its note's immutable anchor.
                state["draft"] = {"document": candidate.to_dict(), "base_sha": validate_review_notes(run, state["document"]).sha256 if state["document"] else None,
                                  "note_id": identity, "alias": alias, "body": body, "target": None if note else target}
                state["imported"] = None
                values = {"state": state, "preview_html": present.preview_html(candidate.to_dict(), epoch=state["epoch"], note_id=identity),
                          "save": gr.update(interactive=True), "apply_import": gr.update(interactive=False), "status": present.status("Preview only. Save the note revision to apply it.")}
            elif action == "save":
                draft, note = state.get("draft"), _selected(state)
                head = note["revisions"][-1] if note else None
                if not draft and head and head.get("body") == body and head["reviewer"] == alias:
                    return pack({})  # This exact revision is already applied, so a repeated Save changes nothing.
                actual = validate_review_notes(run, state["document"]).sha256 if state["document"] else None
                if not draft or draft["base_sha"] != actual or draft["alias"] != alias or draft["body"] != body:
                    raise ValueError("preview_required")
                if draft["target"] is not None and nav.get("selected_position") != draft["target"]:
                    raise ValueError("target_changed")
                candidate = validate_review_notes(run, draft["document"])
                state.update(document=candidate.to_dict(), review_id=candidate.document["review_id"],
                             selected=draft["note_id"], draft=None, history_offset=0)
                values = _refresh(run, state)
                values.update(save=gr.update(interactive=False), preview_html="", status=present.status("Saved a local note revision."))
            elif action == "withdraw":
                notebook, note = current(run, state), _selected(state)
                if note is None:
                    raise ValueError("note_missing")
                if note["revisions"][-1]["state"] == "withdrawn":
                    return pack({})  # Already withdrawn, so a repeated Withdraw changes nothing.
                updated = revise_review_note(run, notebook, note_id=note["id"], reviewer=alias,
                    timestamp=datetime.now(UTC).isoformat(), withdraw=True,
                    expected_document_sha256=notebook.sha256, expected_note_revision=len(note["revisions"]))
                state.update(document=updated.to_dict(), draft=None, imported=None, history_offset=0)
                values = _refresh(run, state)
                values.update(body=gr.update(value=""), save=gr.update(interactive=False), apply_import=gr.update(interactive=False), preview_html="", status=present.status("Note withdrawn. Prior revisions remain in history."))
            elif action in {"select", "lookup"}:
                if action == "select" and value and value not in state["visible"]:
                    raise ValueError("note_missing")
                note = next((note for note in (state.get("document") or {}).get("notes", []) if note["id"] == value), None)
                if value and note is None:
                    raise ValueError("note_missing")
                state.update(selected=value or "", draft=None, imported=None, history_offset=0)
                values = _refresh(run, state)
                values.update(body=gr.update(value=note["revisions"][-1].get("body", "") if note else ""), save=gr.update(interactive=False), apply_import=gr.update(interactive=False), preview_html="", status="")
            elif action in {"find", "previous", "next", "history_previous", "history_next"}:
                if action == "find":
                    if position is not None and (type(position) not in {int, float} or int(position) != position or not 0 <= position < len(run.steps)):
                        raise ValueError("invalid_target")
                    state.update(filter=int(position) if position is not None else None, include_withdrawn=bool(withdrawn), offset=0)
                elif action in {"previous", "next"}:
                    if action == "next" and state["next_offset"] is None:
                        return pack({})
                    state["offset"] = max(0, state["offset"] - _PAGE) if action == "previous" else state["next_offset"]
                else:
                    if action == "history_next" and state["history_next_offset"] is None:
                        return pack({})
                    state["history_offset"] = max(0, state["history_offset"] - _PAGE) if action == "history_previous" else state["history_next_offset"]
                values = _refresh(run, state)
            elif action == "upload":
                if not isinstance(value, (str, Path)):
                    raise ValueError("invalid_upload")
                path = Path(value)
                if session is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
                    raise ValueError("invalid_upload")
                candidate = validate_review_notes_import(run, state["document"], read_review_notes_file(path))
                state["imported"] = {"document": candidate.to_dict(), "base_sha": validate_review_notes(run, state["document"]).sha256 if state["document"] else None}
                state["draft"] = None
                values = {"state": state, "upload": None, "preview_html": present.preview_html(candidate.to_dict(), epoch=state["epoch"]),
                          "apply_import": gr.update(interactive=True), "save": gr.update(interactive=False), "status": present.status("Imported notes are previewed. Apply them explicitly to replace this browser's notebook.")}
            elif action == "apply_import":
                imported = state.get("imported")
                actual = validate_review_notes(run, state["document"]).sha256 if state["document"] else None
                if not imported or imported["base_sha"] != actual:
                    raise ValueError("preview_required")
                candidate = validate_review_notes_import(run, state["document"], imported["document"], expected_document_sha256=actual)
                state.update(document=candidate.to_dict(), review_id=candidate.document["review_id"], imported=None, draft=None, selected="", offset=0, history_offset=0)
                values = _refresh(run, state)
                values.update(body=gr.update(value=""), preview_html="", save=gr.update(interactive=False), apply_import=gr.update(interactive=False), status=present.status("Applied the imported local notebook."))
            elif action == "dirty":
                state.update(draft=None, imported=None)
                values = {"state": state, "save": gr.update(interactive=False), "apply_import": gr.update(interactive=False), "preview_html": ""}
            else:
                return pack({})
        except Exception as exc:
            code = exc.code if isinstance(exc, ReviewNotesError) else str(exc) if type(exc) is ValueError else ""
            values = {"status": present.status(_REFUSALS.get(code, _FAILED))}
            if action == "upload":
                values["upload"] = None
        if "state" in values:
            editing = _selected(values["state"])
            values["target"] = present.selected_html(nav.get("selected_position"), epoch=state["epoch"],
                note_anchor=editing["anchor"] if editing else None)
        return pack(values) if is_latest_run(session, run) else pack({})

    inputs = [shared.state_run, refs.state, navigation]
    common = {"outputs": outputs, "concurrency_id": "review-notes", "trigger_mode": "always_last", "api_name": False}
    # Drop a repeat of a pending action so it cannot run on the state just changed by that action.
    once = {**common, "trigger_mode": "once"}
    def review_note_preview(run, state, nav, alias, body, request: gr.Request):
        return handle(run, state, nav, request, action="preview", alias=alias, body=body)
    def review_note_save(run, state, nav, alias, body, request: gr.Request):
        return handle(run, state, nav, request, action="save", alias=alias, body=body)
    def review_note_withdraw(run, state, nav, alias, request: gr.Request):
        return handle(run, state, nav, request, action="withdraw", alias=alias)
    def review_note_select(run, state, nav, value, request: gr.Request):
        return handle(run, state, nav, request, action="select", value=value)
    def review_note_lookup(run, state, nav, value, request: gr.Request):
        return handle(run, state, nav, request, action="lookup", value=value)
    def review_notes_find(run, state, nav, position, withdrawn, request: gr.Request):
        return handle(run, state, nav, request, action="find", position=position, withdrawn=withdrawn)
    def review_notes_upload(run, state, nav, value, request: gr.Request):
        return handle(run, state, nav, request, action="upload", value=value)
    def review_notes_apply_import(run, state, nav, request: gr.Request):
        return handle(run, state, nav, request, action="apply_import")
    def review_note_dirty(run, state, nav, request: gr.Request):
        return handle(run, state, nav, request, action="dirty")
    refs.preview.click(review_note_preview, inputs=[*inputs, refs.reviewer, refs.body], **once)
    refs.save.click(review_note_save, inputs=[*inputs, refs.reviewer, refs.body], **once)
    refs.withdraw.click(review_note_withdraw, inputs=[*inputs, refs.reviewer], **once)
    refs.note.input(review_note_select, inputs=[*inputs, refs.note], **common)
    refs.lookup.click(review_note_lookup, inputs=[*inputs, refs.lookup_id], **common)
    refs.find.click(review_notes_find, inputs=[*inputs, refs.filter_position, refs.include_withdrawn], **common)
    refs.upload.upload(review_notes_upload, inputs=[*inputs, refs.upload], **once)
    refs.apply_import.click(review_notes_apply_import, inputs=inputs, **once)
    for component in (refs.reviewer, refs.body):
        component.input(review_note_dirty, inputs=inputs, **common)
    def page_callback(action):
        def move(run, state, nav, request: gr.Request):
            return handle(run, state, nav, request, action=action)
        move.__name__ = "review_notes_" + action
        return move
    for button, action in ((refs.previous, "previous"), (refs.following, "next"), (refs.history_previous, "history_previous"), (refs.history_following, "history_next")):
        button.click(page_callback(action), inputs=inputs, **common)
    refs.download.click(fn=None, inputs=[refs.payload], outputs=None, js=DOWNLOAD_JS, api_name=False)
    def review_notes_position(run, state, nav, request: gr.Request):
        if run is None or not isinstance(state, dict) or state.get("base") != id(run) or not is_latest_run(getattr(request, "session_hash", None), run):
            return gr.skip()
        editing = _selected(state)
        return present.selected_html(nav.get("selected_position"), epoch=state["epoch"], note_anchor=editing["anchor"] if editing else None) if isinstance(nav, dict) and nav.get("epoch") == state["epoch"] else gr.skip()
    navigation.change(review_notes_position, inputs=inputs, outputs=refs.target, api_name=False, concurrency_id="review-notes")
    if language is not None:
        def review_notes_locale(run, state, locale, request: gr.Request):
            if run is None or not isinstance(state, dict) or state.get("base") != id(run) or not is_latest_run(getattr(request, "session_hash", None), run):
                return gr.skip(), gr.skip()
            state = {**state, "locale": locale}
            ids = state["visible"]
            return state, gr.update(choices=[(translate("New note", locale), ""), *((identity, identity) for identity in ids)], value=state["selected"])
        language.change(review_notes_locale, inputs=[shared.state_run, refs.state, language], outputs=[refs.state, refs.note], api_name=False, concurrency_id="review-notes")
        for event in load_events:
            event.success(review_notes_locale, inputs=[shared.state_run, refs.state, language], outputs=[refs.state, refs.note], api_name=False, concurrency_id="review-notes")
