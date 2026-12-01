"""Stage selected recorded text, preview masked bytes, and download a local extract."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text, translate
from ...review_extract import MAX_FIELDS, ReviewExtractError, prepare_review_extract, review_extract_fields
from .shared import is_latest_run
from .upload import _TEMP_REVIEW_EXTRACT_PREFIX, _export_off, clear_staged_download, stage_gradio_download

_PAGE = 20


@dataclass
class ExtractRefs:
    browse: Any
    previous: Any
    following: Any
    fields: Any
    stage: Any
    clear: Any
    status: Any
    preview: Any
    result: Any
    download: Any
    state: Any


def layout() -> ExtractRefs:
    with gr.Accordion("Review extract", open=False, elem_id="review-extract-panel"):
        gr.HTML("<p>" + text(
            "Choose recorded message text to share. Preview the exact extract and review it for private content before downloading."
        ) + "</p><style>#review-extract-result pre{max-height:350px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}</style>")
        with gr.Row():
            browse = gr.Button("Browse current step text", size="sm", interactive=False, elem_id="review-extract-browse")
            previous = gr.Button("Previous text fields", size="sm", interactive=False, elem_id="review-extract-previous")
            following = gr.Button("Next text fields", size="sm", interactive=False, elem_id="review-extract-next")
        fields = gr.Dropdown(choices=[], multiselect=True, label="Text fields", interactive=False, elem_id="review-extract-fields")
        with gr.Row():
            stage = gr.Button("Stage fields on this page", size="sm", interactive=False, elem_id="review-extract-stage")
            clear = gr.Button("Clear staged fields", size="sm", interactive=False, elem_id="review-extract-clear")
        status = gr.HTML("", elem_id="review-extract-status")
        with gr.Row():
            preview = gr.Button("Preview review extract", size="sm", interactive=False, elem_id="review-extract-preview")
            download = gr.DownloadButton("Download review extract", size="sm", interactive=False, elem_id="review-extract-download")
        result = gr.HTML("", elem_id="review-extract-result")
        state = gr.State({})
    return ExtractRefs(browse, previous, following, fields, stage, clear, status, preview, result, download, state)


def load_slots(refs: ExtractRefs) -> dict:
    return {"review_extract_" + key: getattr(refs, key) for key in ExtractRefs.__dataclass_fields__}


def pack_load(run) -> dict:
    values = {key: gr.update(interactive=False) for key in ("previous", "following", "stage", "clear", "preview")}
    values.update(browse=gr.update(interactive=run is not None), fields=gr.update(choices=[], value=[], interactive=False),
                  status="", result="", download=_export_off(), state={})
    return {"review_extract_" + key: value for key, value in values.items()}


def _status(message: str, **values: int) -> str:
    return '<p role="status">' + text(message, **values) + '</p>'


def _choices(rows, locale):
    return [
        (translate("Text part {part} · {length} characters", locale, part=row["part_index"] + 1,
                   length=row["text_characters"]), str(row["part_index"]))
        for row in rows
    ]


def _render(plan, body: bytes) -> str:
    metadata = plan.preview()
    return (
        '<section><p>' + text("{fields} fields · {redactions} credential-shaped matches masked",
                              fields=metadata["excerpt_count"], redactions=metadata["redaction_count"])
        + '</p><p>' + text("Review the selected text for private content before sharing.")
        + '</p><pre>' + escape(body.decode("utf-8")) + '</pre></section>'
    )


def bind(refs: ExtractRefs, shared, navigation, language, load_events):
    keys = tuple(key for key in ExtractRefs.__dataclass_fields__ if key != "browse")
    outputs = [getattr(refs, key) for key in keys]
    concurrency = {"api_name": False, "concurrency_id": "review-extract"}

    def pack(**updates):
        return tuple(updates.get(key, gr.skip()) for key in keys)

    def valid(run, nav, request):
        return (run is not None and isinstance(nav, dict)
                and is_latest_run(getattr(request, "session_hash", None), run))

    def belongs(run, nav, state, request):
        return (valid(run, nav, request) and isinstance(state, dict)
                and state.get("run_id") == id(run) and state.get("epoch") == nav.get("epoch"))

    def staged_status(state):
        count = len(state.get("staged", ()))
        position = state.get("position")
        return (_status("{count} fields staged · Browsing Workflow position {position}", count=count, position=position)
                if position is not None else _status("{count} fields staged", count=count))

    def list_fields(run, nav, state, locale, request, *, offset):
        if not valid(run, nav, request) or nav.get("selected_position") is None:
            return pack()
        position = nav["selected_position"]
        staged = state["staged"] if belongs(run, nav, state, request) else ()
        try:
            page = review_extract_fields(run, position, offset=offset, limit=_PAGE)
        except ReviewExtractError:
            return pack(status=_status("This step's text fields could not be listed."))
        if not valid(run, nav, request):
            return pack()
        rows = page["fields"]
        found = {row["part_index"] for row in rows}
        values = [str(part) for step, part in staged if step == position and part in found]
        updated = {"run_id": id(run), "epoch": nav["epoch"], "position": position, "offset": offset,
                   "has_more": page["window"]["has_more"], "rows": rows, "staged": staged, "unapplied": False}
        info = staged_status(updated) if rows else _status("No eligible recorded text on this step.")
        return pack(previous=gr.update(interactive=offset > 0), following=gr.update(interactive=updated["has_more"]),
            fields=gr.update(choices=_choices(rows, locale), value=values, interactive=bool(rows)),
            stage=gr.update(interactive=bool(rows)), clear=gr.update(interactive=bool(staged)), status=info,
            preview=gr.update(interactive=bool(staged)), state=updated)

    def browse_extract_fields(run, nav, state, locale, request: gr.Request):
        return list_fields(run, nav, state, locale, request, offset=0)

    def move_fields(run, nav, state, locale, request, *, later):
        if not belongs(run, nav, state, request) or state["position"] != nav.get("selected_position"):
            return pack(status=_status("Browse the current step before changing its fields."))
        if later and not state["has_more"]:
            return pack()
        offset = state["offset"] + _PAGE if later else max(0, state["offset"] - _PAGE)
        return list_fields(run, nav, state, locale, request, offset=offset)

    def previous_extract_fields(run, nav, state, locale, request: gr.Request):
        return move_fields(run, nav, state, locale, request, later=False)

    def next_extract_fields(run, nav, state, locale, request: gr.Request):
        return move_fields(run, nav, state, locale, request, later=True)

    def stage_extract_fields(run, nav, state, values, request: gr.Request):
        if not belongs(run, nav, state, request) or state["position"] != nav.get("selected_position"):
            return pack(status=_status("Browse the current step before changing its fields."))
        lookup = {str(row["part_index"]): (state["position"], row["part_index"]) for row in state["rows"]}
        if not isinstance(values, list) or any(type(value) is not str or value not in lookup for value in values):
            return pack(status=_status("The text field selection is invalid."))
        kept = set(state["staged"]) - set(lookup.values())
        selected = tuple(sorted(kept | {lookup[value] for value in values}))
        if len(selected) > MAX_FIELDS:
            return pack(status=_status("Stage up to {limit} text fields.", limit=MAX_FIELDS))
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        updated = {**state, "staged": selected, "unapplied": False}
        return pack(clear=gr.update(interactive=bool(selected)), preview=gr.update(interactive=bool(selected)),
                    status=staged_status(updated), result="", download=_export_off(), state=updated)

    def clear_extract_fields(run, nav, state, request: gr.Request):
        if not belongs(run, nav, state, request):
            return pack()
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        updated = {**state, "staged": (), "unapplied": False}
        return pack(fields=gr.update(value=[]), clear=gr.update(interactive=False), preview=gr.update(interactive=False),
                    status=staged_status(updated), result="", download=_export_off(), state=updated)

    def edit_extract_fields(run, nav, state, request: gr.Request):
        if not belongs(run, nav, state, request):
            return pack()
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        return pack(preview=gr.update(interactive=False), status=_status("Stage field changes before previewing."),
                    result="", download=_export_off(), state={**state, "unapplied": True})

    def preview_review_extract(run, nav, state, request: gr.Request):
        if not belongs(run, nav, state, request) or not state.get("staged") or state.get("unapplied"):
            return pack()
        try:
            plan = prepare_review_extract(run, fields=state["staged"])
            body = plan.to_json_bytes()
            if not belongs(run, nav, state, request):
                return pack()

            def write_extract(directory):
                path = Path(directory) / "trajectory-review-extract.json"
                path.write_bytes(body)
                return str(path)

            download = stage_gradio_download(write_extract, prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
            if not belongs(run, nav, state, request):
                clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
                return pack()
            if download.get("interactive"):
                return pack(result=_render(plan, body), status=_status("Review extract ready."), download=download)
        except (ReviewExtractError, OSError):
            pass
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        return pack(result="", download=_export_off(), status=_status("The review extract could not be prepared."))

    def localize_extract_fields(run, nav, state, values, locale, request: gr.Request):
        if not belongs(run, nav, state, request):
            return gr.skip()
        return gr.update(choices=_choices(state["rows"], locale), value=values)

    def cleanup_extract_after_load(run, request: gr.Request):
        if is_latest_run(getattr(request, "session_hash", None), run):
            clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)

    inputs = [shared.state_run, navigation, refs.state]
    for button, handler in ((refs.browse, browse_extract_fields), (refs.previous, previous_extract_fields),
                            (refs.following, next_extract_fields)):
        button.click(handler, inputs=[*inputs, language], outputs=outputs, **concurrency)
    refs.fields.input(edit_extract_fields, inputs=inputs, outputs=outputs, **concurrency)
    refs.stage.click(stage_extract_fields, inputs=[*inputs, refs.fields], outputs=outputs, **concurrency)
    refs.clear.click(clear_extract_fields, inputs=inputs, outputs=outputs, **concurrency)
    refs.preview.click(preview_review_extract, inputs=inputs, outputs=outputs, **concurrency)
    language.change(localize_extract_fields, inputs=[*inputs, refs.fields, language], outputs=refs.fields, **concurrency)
    for event in load_events:
        event.success(cleanup_extract_after_load, inputs=shared.state_run, **concurrency)
