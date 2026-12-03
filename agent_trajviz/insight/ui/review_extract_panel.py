"""Stage selected recorded text, preview masked bytes, and download a local extract."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
import json
from pathlib import Path
import re
from typing import Any
from uuid import uuid4

import gradio as gr

from ...i18n import text, translate
from ...review_extract import (
    MAX_FIELD_CHARACTERS, MAX_FIELDS, MAX_TOTAL_CHARACTERS, ReviewExtractError, _prepare_review_extract_preview,
    _selected_characters, review_extract_fields,
)
from .shared import is_latest_run
from .upload import _TEMP_REVIEW_EXTRACT_PREFIX, _export_off, clear_staged_download, stage_gradio_download

_PAGE = 20
# Unicode Default_Ignorable_Code_Point (every bidi control is one), then DEL, C1
# controls and the line and paragraph separators, which JSON leaves unescaped.
_INVISIBLE = re.compile(
    r"[\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f\u200b-\u200f\u202a-\u202e\u2060-\u206f"
    r"\u3164\ufe00-\ufe0f\ufeff\uffa0\ufff0-\ufff8\U0001bca0-\U0001bca3\U0001d173-\U0001d17a"
    r"\U000e0000-\U000e0fff\u007f-\u009f\u2028\u2029]"
)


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
    view: Any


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
        # Names the field page the browser shows. An empty selection names no
        # step, so Stage and relabel requests send this back to prove their page.
        view = gr.Textbox(value="", visible=False, interactive=False, elem_id="review-extract-view")
    return ExtractRefs(browse, previous, following, fields, stage, clear, status, preview, result, download, state, view)


def load_slots(refs: ExtractRefs) -> dict:
    return {"review_extract_" + key: getattr(refs, key) for key in ExtractRefs.__dataclass_fields__}


def pack_load(run) -> dict:
    values = {key: gr.update(interactive=False) for key in ("previous", "following", "stage", "clear", "preview")}
    values.update(browse=gr.update(interactive=run is not None), fields=gr.update(choices=[], value=[], interactive=False),
                  status="", result="", download=_export_off(), state={}, view="")
    return {"review_extract_" + key: value for key, value in values.items()}


def _status_lines(*lines: str) -> str:
    # One status region; each line is already marked text.
    return '<p role="status">' + "<br>".join(lines) + '</p>'


def _status(message: str, **values: int | str) -> str:
    return _status_lines(text(message, **values))


def _number(value: int) -> str:
    # Grouped before marking, so both languages show the same digits.
    return f"{value:,}"


def _over_field_limit(count: int) -> str:
    # Long text left out of a listing must not read as hidden or missing text.
    return text("Text fields over {limit} characters are not listed ({count} on this step).",
                limit=_number(MAX_FIELD_CHARACTERS), count=_number(count))


def _field_value(position: int, part: int) -> str:
    # The step is part of every option value, so chips still shown for another
    # step can never be staged as the same-numbered parts of the browsed step.
    return f"{position}:{part}"


def _choices(rows, locale):
    return [
        (translate("Text part {part} · {length} characters", locale, part=row["part_index"] + 1,
                   length=row["text_characters"]), _field_value(row["step_position"], row["part_index"]))
        for row in rows
    ]


def _render(metadata: dict[str, Any], body: bytes) -> str:
    # These characters occur only inside JSON strings, so their escapes show the
    # same document; only the preview changes, and the download stays exact.
    shown, hidden = _INVISIBLE.subn(lambda match: json.dumps(match.group())[1:-1], body.decode("utf-8"))
    notice = ('<p>' + text("{count} invisible or direction-control characters are shown as \\u escapes. "
                           "The download keeps them unchanged.", count=hidden) + '</p>') if hidden else ""
    return (
        '<section><p>' + text("{fields} fields · {redactions} credential-shaped matches masked",
                              fields=metadata["excerpt_count"], redactions=metadata["redaction_count"])
        + '</p><p>' + text("Review the selected text for private content before sharing.")
        + '</p>' + notice + '<pre>' + escape(shown) + '</pre></section>'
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
        values = {"count": len(state.get("staged", ())), "characters": _number(state.get("characters", 0)),
                  "limit": _number(MAX_TOTAL_CHARACTERS)}
        position = state.get("position")
        if position is None:
            staged = text("{count} fields staged · {characters} of {limit} characters", **values)
        else:
            staged = text(
                "{count} fields staged · {characters} of {limit} characters · Browsing Workflow position {position}",
                position=position, **values)
        # The note stays while the browser shows the listing it explains.
        notes = (_over_field_limit(state["over_limit"]),) if state.get("over_limit") else ()
        return _status_lines(staged, *notes)

    def staged_values(state):
        found = {row["part_index"] for row in state["rows"]}
        return [_field_value(step, part) for step, part in state["staged"] if step == state["position"] and part in found]

    def list_fields(run, nav, state, locale, request, *, offset):
        if not valid(run, nav, request) or nav.get("selected_position") is None:
            return pack()
        position = nav["selected_position"]
        staged, characters = (state["staged"], state["characters"]) if belongs(run, nav, state, request) else ((), 0)
        try:
            page = review_extract_fields(run, position, offset=offset, limit=_PAGE)
        except ReviewExtractError:
            return pack(status=_status("This step's text fields could not be listed."))
        if not valid(run, nav, request):
            return pack()
        rows = page["fields"]
        # Every listing is a new page view, even of the same page, so a request
        # sent before the browser showed it cannot apply the chips it replaced.
        updated = {"run_id": id(run), "epoch": nav["epoch"], "position": position, "offset": offset,
                   "has_more": page["window"]["has_more"], "rows": rows, "staged": staged, "characters": characters,
                   "over_limit": page["over_limit"], "unapplied": False, "view": uuid4().hex}
        if rows:
            info = staged_status(updated)
        elif page["over_limit"]:
            info = _status_lines(_over_field_limit(page["over_limit"]))
        else:
            info = _status("No eligible recorded text on this step.")
        return pack(previous=gr.update(interactive=offset > 0), following=gr.update(interactive=updated["has_more"]),
            fields=gr.update(choices=_choices(rows, locale), value=staged_values(updated), interactive=bool(rows)),
            stage=gr.update(interactive=bool(rows)), clear=gr.update(interactive=bool(staged)), status=info,
            preview=gr.update(interactive=bool(staged)), state=updated, view=updated["view"])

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

    def stage_extract_fields(run, nav, state, values, view, request: gr.Request):
        if not belongs(run, nav, state, request) or state["position"] != nav.get("selected_position"):
            return pack(status=_status("Browse the current step before changing its fields."))
        if view != state.get("view"):
            # Stage was clicked before the browser showed this page, so the
            # selection it sent belongs to the page that listing replaced.
            return pack(status=_status("The text fields changed before staging. Check the selection and stage again."))
        lookup = {_field_value(state["position"], row["part_index"]): (state["position"], row["part_index"])
                  for row in state["rows"]}
        if not isinstance(values, list) or any(type(value) is not str or value not in lookup for value in values):
            return pack(status=_status("The text field selection is invalid."))
        kept = set(state["staged"]) - set(lookup.values())
        selected = tuple(sorted(kept | {lookup[value] for value in values}))
        if len(selected) > MAX_FIELDS:
            return pack(status=_status("Stage up to {limit} text fields.", limit=MAX_FIELDS))
        try:
            # Proportional to the staged fields, and the same count Preview checks first.
            characters = _selected_characters(run, selected)
        except ReviewExtractError:
            return pack(status=_status("The text field selection is invalid."))
        if characters > MAX_TOTAL_CHARACTERS:
            return pack(status=_status(
                "Stage up to {limit} characters of text. These fields would bring the total to {characters}.",
                limit=_number(MAX_TOTAL_CHARACTERS), characters=_number(characters)))
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        updated = {**state, "staged": selected, "characters": characters, "unapplied": False}
        return pack(clear=gr.update(interactive=bool(selected)), preview=gr.update(interactive=bool(selected)),
                    status=staged_status(updated), result="", download=_export_off(), state=updated)

    def clear_extract_fields(run, nav, state, request: gr.Request):
        if not belongs(run, nav, state, request):
            return pack()
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        updated = {**state, "staged": (), "characters": 0, "unapplied": False}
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
        failure = "The review extract could not be prepared."
        try:
            body, metadata = _prepare_review_extract_preview(run, fields=state["staged"])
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
                return pack(result=_render(metadata, body), status=_status("Review extract ready."), download=download)
        except ReviewExtractError as error:
            if error.code == "review_extract_limit":
                # Staging bounds the recorded characters; masking can still lengthen them.
                failure = "The staged text is larger than a review extract allows. Stage fewer or shorter fields."
        except OSError:
            pass
        clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)
        return pack(result="", download=_export_off(), status=_status(failure))

    def localize_extract_fields(run, nav, state, values, view, locale, request: gr.Request):
        if not belongs(run, nav, state, request):
            return gr.skip()
        choices = _choices(state["rows"], locale)
        if view != state.get("view"):
            # The browser had not shown this page yet; keep the chips its listing restored.
            return gr.update(choices=choices, value=staged_values(state))
        shown = {value for _, value in choices}
        kept = [value for value in values if value in shown] if isinstance(values, list) else []
        return gr.update(choices=choices, value=kept)

    def cleanup_extract_after_load(run, request: gr.Request):
        if is_latest_run(getattr(request, "session_hash", None), run):
            clear_staged_download(prefix=_TEMP_REVIEW_EXTRACT_PREFIX, request=request)

    inputs = [shared.state_run, navigation, refs.state]
    for button, handler in ((refs.browse, browse_extract_fields), (refs.previous, previous_extract_fields),
                            (refs.following, next_extract_fields)):
        button.click(handler, inputs=[*inputs, language], outputs=outputs, **concurrency)
    refs.fields.input(edit_extract_fields, inputs=inputs, outputs=outputs, **concurrency)
    refs.stage.click(stage_extract_fields, inputs=[*inputs, refs.fields, refs.view], outputs=outputs, **concurrency)
    refs.clear.click(clear_extract_fields, inputs=inputs, outputs=outputs, **concurrency)
    refs.preview.click(preview_review_extract, inputs=inputs, outputs=outputs, **concurrency)
    language.change(localize_extract_fields, inputs=[*inputs, refs.fields, refs.view, language], outputs=refs.fields,
                    **concurrency)
    for event in load_events:
        event.success(cleanup_extract_after_load, inputs=shared.state_run, **concurrency)
