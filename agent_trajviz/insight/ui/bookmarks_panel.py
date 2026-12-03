"""Source-bound bookmarks, explicit file preview, and offline download."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text, translate
from ..workflow_bookmarks import (
    WorkflowBookmarksError, create_workflow_bookmarks, read_workflow_bookmarks,
    remove_workflow_bookmark, save_workflow_bookmark, validate_workflow_bookmarks,
)
from .local_artifact_upload import LocalArtifactUpload
from .shared import is_latest_run
from .upload import _TEMP_BOOKMARKS_PREFIX, _export_off, clear_staged_download, stage_gradio_download

# Capture the exact detail the user saw before the queued add callback starts.
_CAPTURE = """
(run, navigation, state, title, language, input) => {
    const element = document.querySelector('#wf-detail-store [data-wf-navigation]');
    let expected = '';
    try {
        const meta = JSON.parse(element?.dataset.wfNavigation || '{}');
        expected = JSON.stringify({epoch:meta.epoch, position:meta.selected_position, revision:meta.render_revision});
    } catch (_) {}
    return [run, navigation, state, title, language, expected];
}
"""


@dataclass
class BookmarkRefs:
    new_title: Any
    title: Any
    add: Any
    chosen: Any
    source: Any
    rename: Any
    remove: Any
    upload: Any
    inspect: Any
    apply: Any
    import_status: Any
    status: Any
    prepare: Any
    download: Any
    state: Any


def layout() -> BookmarkRefs:
    with gr.Accordion("Bookmarks", open=False, elem_id="workflow-bookmarks"):
        gr.Markdown("Save steps in this session. Download the bookmark file to reuse it with the same recording.")
        with gr.Row():
            new_title = gr.Textbox(label="New bookmark title", max_lines=1, elem_id="workflow-bookmark-new-title")
            add = gr.Button("Bookmark current step", interactive=False, elem_id="workflow-bookmark-add")
        with gr.Row():
            chosen = gr.Dropdown(label="Saved bookmarks", choices=[], interactive=False, elem_id="workflow-bookmark-chosen")
            title = gr.Textbox(label="Bookmark title", max_lines=1, elem_id="workflow-bookmark-title")
            rename = gr.Button("Rename bookmark", size="sm", interactive=False, elem_id="workflow-bookmark-rename")
            remove = gr.Button("Remove bookmark", size="sm", interactive=False, elem_id="workflow-bookmark-remove")
        source = gr.HTML("", elem_id="workflow-bookmark-source")
        status = gr.HTML("", elem_id="workflow-bookmark-status")
        with gr.Row():
            prepare = gr.Button("Prepare bookmark download", size="sm", interactive=False, elem_id="workflow-bookmark-prepare")
            download = gr.DownloadButton("Download bookmarks", size="sm", interactive=False, elem_id="workflow-bookmark-download")
        with gr.Accordion("Open bookmark file", open=False):
            upload = LocalArtifactUpload(label="Bookmark JSON", interactive=False, type="filepath",
                                         file_types=[".json"], elem_id="workflow-bookmark-upload")
            with gr.Row():
                inspect = gr.Button("Preview bookmark file", size="sm", interactive=False, elem_id="workflow-bookmark-inspect")
                apply = gr.Button("Apply bookmark file", size="sm", interactive=False, elem_id="workflow-bookmark-apply")
            import_status = gr.HTML("", elem_id="workflow-bookmark-import-status")
        state = gr.State({})
    return BookmarkRefs(new_title, title, add, chosen, source, rename, remove, upload, inspect, apply, import_status,
                        status, prepare, download, state)


def load_slots(refs: BookmarkRefs) -> dict:
    return {"workflow_bookmarks_" + key: getattr(refs, key) for key in BookmarkRefs.__dataclass_fields__}


def pack_load(run) -> dict:
    is_open = run is not None
    values = {key: gr.update(interactive=False) for key in ("rename", "remove", "apply", "prepare")}
    values.update(add=gr.update(interactive=is_open), inspect=gr.update(interactive=is_open),
                  chosen=gr.update(choices=[], value=None, interactive=False), title="", new_title="",
                  upload=gr.update(value=None, interactive=is_open), status="", source="", import_status="",
                  download=_export_off(), state={})
    return {"workflow_bookmarks_" + key: value for key, value in values.items()}


def _status(message: str, **values: int) -> str:
    return '<p role="status">' + text(message, **values) + '</p>'


def _anchor(row, epoch: str) -> str:
    if row is None:
        return ""
    position = row["step_position"]
    return (f'<a href="#tv-position-{position}" data-workflow-bookmark-epoch="{escape(epoch, quote=True)}">'
            + text("Open bookmarked position {position}", position=position) + "</a>")


def _selected_bytes(value) -> bytes:
    from ..pricing_terms import _load_local_bytes

    if not isinstance(value, (str, Path)):
        raise ValueError("upload_unavailable")
    path = Path(value)
    resolved = path.resolve()
    cache = Path(gr.utils.get_upload_folder()).resolve()
    if path.is_symlink() or resolved.suffix.casefold() != ".json" or not resolved.is_relative_to(cache):
        raise ValueError("upload_unavailable")
    return _load_local_bytes(resolved, max_bytes=1_048_576)


def _rows(document):
    return document.to_dict()["bookmarks"] if document is not None else []


def bind(refs: BookmarkRefs, shared, navigation, language, load_events):
    event = {"api_name": False, "concurrency_id": "workflow-navigation", "concurrency_limit": 1}
    keys = ("new_title", "title", "chosen", "source", "rename", "remove", "apply", "status", "import_status",
            "prepare", "download", "state")
    outputs = [getattr(refs, key) for key in keys]
    inputs = [shared.state_run, navigation, refs.state]
    expected = gr.Textbox("", visible=False, elem_id="workflow-bookmark-expectation")

    def pack(**updates):
        return tuple(updates.get(key, gr.skip()) for key in keys)

    def latest(run, nav, request):
        return (run is not None and isinstance(nav, dict)
                and is_latest_run(getattr(request, "session_hash", None), run))

    def current_state(run, nav, state):
        if isinstance(state, dict) and state.get("owner") == id(run) and state.get("epoch") == nav["epoch"]:
            return state
        return {"owner": id(run), "epoch": nav["epoch"]}

    def edited(run, nav, state, document, request, *, selected=None, message, clear_new=False):
        if not latest(run, nav, request):
            return pack()
        rows = _rows(document)
        selected = next((row for row in rows if row["id"] == selected), rows[0] if rows else None)
        clear_staged_download(prefix=_TEMP_BOOKMARKS_PREFIX, request=request)
        return pack(new_title="" if clear_new else gr.skip(),
                    title=selected["title"] if selected else "", source=_anchor(selected, nav["epoch"]),
                    chosen=gr.update(choices=[(r["title"], r["id"]) for r in rows],
                                     value=selected["id"] if selected else None, interactive=bool(rows)),
                    rename=gr.update(interactive=bool(rows)), remove=gr.update(interactive=bool(rows)),
                    status=_status(message), import_status="", apply=gr.update(interactive=False),
                    prepare=gr.update(interactive=bool(rows)), download=_export_off(),
                    state={**state, "document": document, "preview": None})

    def add_workflow_bookmark(run, nav, state, title, locale, shown, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        position = nav.get("selected_position")
        try:
            displayed = json.loads(shown) if isinstance(shown, str) and len(shown) < 512 else None
        except ValueError:
            displayed = None
        if (position is None or not isinstance(displayed, dict) or type(displayed.get("position")) is not int
                or type(displayed.get("revision")) is not int or displayed != {"epoch": nav["epoch"], "position": position,
                                             "revision": nav.get("render_revision")}):
            return pack(status=_status("The selected step changed. Bookmark the current step again."))
        state = current_state(run, nav, state)
        try:
            document = state.get("document") or create_workflow_bookmarks(run)
            old_ids = {row["id"] for row in _rows(document)}
            title = title or translate("Workflow position {position}", locale, position=position)
            document = save_workflow_bookmark(run, document, step_position=position, title=title)
            new_id = next(row["id"] for row in _rows(document) if row["id"] not in old_ids)
            return edited(run, nav, state, document, request, selected=new_id, message="Bookmark saved.", clear_new=True)
        except WorkflowBookmarksError:
            return pack(status=_status("The bookmark could not be saved."))

    def choose_workflow_bookmark(run, nav, state, bookmark_id, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        selected = next((row for row in _rows(state.get("document")) if row["id"] == bookmark_id), None)
        return pack(title=selected["title"] if selected else "", source=_anchor(selected, nav["epoch"]),
                    rename=gr.update(interactive=selected is not None), remove=gr.update(interactive=selected is not None))

    def change_bookmark(run, nav, state, bookmark_id, title, request, *, remove=False):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        document = state.get("document")
        row = next((row for row in _rows(document) if row["id"] == bookmark_id), None)
        if row is None:
            return pack(status=_status("Choose a saved bookmark."))
        try:
            if remove:
                document = remove_workflow_bookmark(run, document, bookmark_id=bookmark_id)
                message = "Bookmark removed."
            else:
                document = save_workflow_bookmark(run, document, step_position=row["step_position"],
                                                  title=title, bookmark_id=bookmark_id)
                message = "Bookmark renamed."
            return edited(run, nav, state, document, request, selected=bookmark_id, message=message)
        except WorkflowBookmarksError:
            return pack(status=_status("The bookmark could not be changed."))

    def rename_workflow_bookmark(run, nav, state, bookmark_id, title, request: gr.Request):
        return change_bookmark(run, nav, state, bookmark_id, title, request)

    def delete_workflow_bookmark(run, nav, state, bookmark_id, request: gr.Request):
        return change_bookmark(run, nav, state, bookmark_id, "", request, remove=True)

    def invalidate_bookmark_preview(run, nav, state, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        return pack(state={**state, "preview": None}, import_status="", apply=gr.update(interactive=False))

    def inspect_workflow_bookmarks(run, nav, state, value, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        try:
            document = read_workflow_bookmarks(run, _selected_bytes(value))
        except (OSError, ValueError) as exc:
            if not latest(run, nav, request):
                return pack()
            message = ("This bookmark file belongs to another recording."
                       if getattr(exc, "code", "") == "workflow_bookmarks_snapshot_mismatch"
                       else "The bookmark file could not be verified.")
            return pack(state={**state, "preview": None}, import_status=_status(message),
                        apply=gr.update(interactive=False))
        if not latest(run, nav, request):
            return pack()
        return pack(state={**state, "preview": document},
                    import_status=_status("Verified {count} bookmarks. Apply the file to replace the current list.",
                                          count=len(_rows(document))), apply=gr.update(interactive=True))

    def apply_workflow_bookmarks(run, nav, state, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        try:
            document = validate_workflow_bookmarks(run, state.get("preview"))
            return edited(run, nav, state, document, request, message="Bookmark file applied.")
        except WorkflowBookmarksError:
            return pack(state={**state, "preview": None}, apply=gr.update(interactive=False),
                        import_status=_status("Preview a matching bookmark file first."))

    def prepare_workflow_bookmarks(run, nav, state, request: gr.Request):
        if not latest(run, nav, request):
            return pack()
        state = current_state(run, nav, state)
        try:
            document = validate_workflow_bookmarks(run, state.get("document"))
            if not _rows(document):
                return pack()
            body = document.to_json_bytes()

            def write_bookmarks(directory):
                path = Path(directory) / "trajectory-bookmarks.json"
                path.write_bytes(body)
                return str(path)

            result = stage_gradio_download(write_bookmarks, prefix=_TEMP_BOOKMARKS_PREFIX, request=request)
            if not latest(run, nav, request):
                clear_staged_download(prefix=_TEMP_BOOKMARKS_PREFIX, request=request)
                return pack()
            if result.get("interactive"):
                return pack(download=result, status=_status("Bookmark download ready."))
        except WorkflowBookmarksError:
            pass
        return pack(download=_export_off(), status=_status("The bookmark download could not be prepared."))

    def clear_bookmark_download_after_load(run, request: gr.Request):
        if is_latest_run(getattr(request, "session_hash", None), run):
            clear_staged_download(prefix=_TEMP_BOOKMARKS_PREFIX, request=request)

    refs.add.click(add_workflow_bookmark, inputs=[*inputs, refs.new_title, language, expected], outputs=outputs,
                   js=_CAPTURE, **event)
    refs.chosen.input(choose_workflow_bookmark, inputs=[*inputs, refs.chosen], outputs=outputs, **event)
    refs.rename.click(rename_workflow_bookmark, inputs=[*inputs, refs.chosen, refs.title], outputs=outputs, **event)
    refs.remove.click(delete_workflow_bookmark, inputs=[*inputs, refs.chosen], outputs=outputs, **event)
    refs.upload.change(invalidate_bookmark_preview, inputs=inputs, outputs=outputs, **event)
    refs.inspect.click(inspect_workflow_bookmarks, inputs=[*inputs, refs.upload], outputs=outputs, **event)
    refs.apply.click(apply_workflow_bookmarks, inputs=inputs, outputs=outputs, **event)
    refs.prepare.click(prepare_workflow_bookmarks, inputs=inputs, outputs=outputs, **event)
    for loaded in load_events:
        loaded.success(clear_bookmark_download_after_load, inputs=shared.state_run, **event)
