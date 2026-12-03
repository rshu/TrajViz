"""Review intent segments without changing the canonical Tasks ledger."""
from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
import re
from typing import Any

import gradio as gr

from ...i18n import text, translate
from ..task_intents import (
    TaskIntentsError, build_task_intent_review, create_task_intents, read_task_intents,
    remove_task_intent_segment, save_task_intent_segment, validate_task_intents,
)
from ..task_review_history import (
    TaskReviewHistoryError, replay_task_review_revision, validate_task_review_history_import,
)
from ..tasks import build_task_usage_ledger
from . import task_history_panel
from .local_artifact_upload import LocalArtifactUpload
from .shared import is_latest_run
from .upload import (
    _TEMP_TASK_INTENT_HISTORY_PREFIX, _TEMP_TASK_INTENTS_PREFIX, _export_off, clear_staged_download, stage_gradio_download,
)

_POSITION = re.compile(r"([0-9]{1,6})(?:\s*-\s*([0-9]{1,6}))?")


@dataclass
class IntentRefs:
    inspect: Any
    unit: Any
    selected: Any
    title: Any
    positions: Any
    save: Any
    remove: Any
    result: Any
    status: Any
    upload: Any
    inspect_file: Any
    apply_file: Any
    import_status: Any
    prepare: Any
    download: Any
    state: Any
    history: task_history_panel.HistoryRefs


def layout() -> IntentRefs:
    with gr.Accordion("Review intent segments", open=False, elem_id="task-intents-panel"):
        gr.Markdown("Label work within an existing task. Choose exact Workflow positions belonging to that request.")
        inspect = gr.Button("Review recorded tasks", size="sm", interactive=False, elem_id="task-intents-inspect")
        with gr.Row():
            selected = gr.Dropdown(label="Intent segment", choices=[], interactive=False, elem_id="task-intents-selected")
            unit = gr.Dropdown(label="Recorded task", choices=[], interactive=False, allow_custom_value=True,
                               info="Enter a request position to select a task beyond the listed choices.",
                               elem_id="task-intents-unit")
        with gr.Row():
            title = gr.Textbox(label="Intent label", elem_id="task-intents-title")
            positions = gr.Textbox(label="Workflow positions", placeholder="1–4, 10", elem_id="task-intents-positions")
        reviewer, reason = task_history_panel.author_fields("task-intents-history")
        with gr.Row():
            save = gr.Button("Save intent segment", size="sm", interactive=False, elem_id="task-intents-save")
            remove = gr.Button("Remove intent segment", size="sm", interactive=False, elem_id="task-intents-remove")
        status = gr.HTML("", elem_id="task-intents-status")
        result = gr.HTML("", elem_id="task-intents-result")
        with gr.Row():
            prepare = gr.Button("Prepare intent review download", size="sm", interactive=False, elem_id="task-intents-prepare")
            download = gr.DownloadButton("Download intent review", size="sm", interactive=False, elem_id="task-intents-download")
        with gr.Accordion("Open intent review file", open=False):
            upload = LocalArtifactUpload(label="Intent review JSON", type="filepath", file_types=[".json"],
                                         interactive=False, elem_id="task-intents-upload")
            with gr.Row():
                inspect_file = gr.Button("Preview intent review file", size="sm", interactive=False, elem_id="task-intents-inspect-file")
                apply_file = gr.Button("Apply intent review file", size="sm", interactive=False, elem_id="task-intents-apply-file")
            import_status = gr.HTML("", elem_id="task-intents-import-status")
        history = task_history_panel.layout("task-intents-history", reviewer, reason)
        state = gr.State({})
    return IntentRefs(inspect, unit, selected, title, positions, save, remove, result, status,
                      upload, inspect_file, apply_file, import_status, prepare, download, state, history)


def _components(refs: IntentRefs) -> dict[str, Any]:
    return {**{key: getattr(refs, key) for key in IntentRefs.__dataclass_fields__ if key != "history"},
            **task_history_panel.components(refs.history)}


def load_slots(refs: IntentRefs) -> dict:
    return {"task_intents_" + key: value for key, value in _components(refs).items()}


def pack_load(enabled=False) -> dict:
    values = {key: gr.update(interactive=False) for key in ("save", "remove", "prepare", "apply_file")}
    values.update(inspect=gr.update(interactive=enabled), upload=gr.update(value=None, interactive=enabled),
                  inspect_file=gr.update(interactive=False), unit=gr.update(choices=[], value=None, interactive=False),
                  selected=gr.update(choices=[], value=None, interactive=False),
                  title="", positions="", result="", status="", import_status="", state={}, download=_export_off())
    values.update(task_history_panel.reset(enabled))
    return {"task_intents_" + key: value for key, value in values.items()}


def _positions(raw: str, step_count: int) -> list[int]:
    if not isinstance(raw, str) or not raw.strip() or len(raw) > 1_048_576:
        raise ValueError("invalid_positions")
    found: set[int] = set()
    for part in raw.replace("–", "-").split(","):
        matched = _POSITION.fullmatch(part.strip())
        if matched is None:
            raise ValueError("invalid_positions")
        start = int(matched[1])
        stop = int(matched[2]) if matched[2] is not None else start
        if not 0 <= start <= stop < step_count:
            raise ValueError("invalid_positions")
        selected = set(range(start, stop + 1))
        if found & selected:
            raise ValueError("duplicate_positions")
        found.update(selected)
    return sorted(found)


def _position_text(positions: list[int]) -> str:
    ranges: list[tuple[int, int]] = []
    for position in positions:
        if ranges and ranges[-1][1] + 1 == position:
            ranges[-1] = (ranges[-1][0], position)
        else:
            ranges.append((position, position))
    return ", ".join(str(start) if start == stop else f"{start}-{stop}" for start, stop in ranges)


def _upload_bytes(value) -> bytes:
    from ..pricing_terms import _load_local_bytes

    if not isinstance(value, (str, Path)):
        raise ValueError("upload_required")
    source = Path(value)
    resolved = source.resolve()
    if (source.is_symlink() or resolved.suffix.casefold() != ".json"
            or not resolved.is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
        raise ValueError("upload_invalid")
    return _load_local_bytes(resolved, max_bytes=1_048_576)


def _status(message: str, **values: int) -> str:
    return '<p role="status">' + text(message, **values) + '</p>'


def _link(position: int, epoch: str) -> str:
    attr = escape(epoch, quote=True)
    return (f'<a href="#tv-position-{position}" data-task-intent-epoch="{attr}">'
            + text("Workflow position {position}", position=position) + "</a>")


def _usage(label: str, usage: dict, *, estimate: int | None = None, links: str = "") -> str:
    return ('<p><strong>' + label + '</strong>' + (" · " + links if links else "") + " · "
            + text("{tokens} known tokens · {cached} cached input · {missing} incomplete usage rows",
                   tokens=usage["tokens"], cached=usage["cached_input"], missing=usage["partial"] + usage["missing"])
            + (" · " + text("{tokens} estimated tokens", tokens=estimate) if estimate is not None else "") + '</p>')


def _present(review: dict, epoch: str) -> str:
    pieces = [_usage(text("Unreviewed task work"), review["unreviewed"]["usage"],
                     estimate=review["unreviewed"]["estimates"]["tokens"]),
              _usage(text("Unassigned session work"), review["unassigned"]["usage"])]
    indexed = {row["id"]: row for row in review["segments"]}
    for unit in review["units"]:
        pieces.extend(('<section><h4>', text("Reviewed task at position {position}", position=unit["prompt_position"]), '</h4>'))
        for identifier in unit["segment_ids"]:
            row = indexed[identifier]
            refs = row["step_positions"]
            jump = _link(refs[0], epoch)
            if refs[-1] != refs[0]:
                jump += " · " + _link(refs[-1], epoch)
            pieces.append(_usage(escape(row["title"]), row["usage"], estimate=row["estimates"]["tokens"], links=jump))
        rest = unit["unreviewed"]
        pieces.append(_usage(text("Unreviewed in this task"), rest["usage"], estimate=rest["estimates"]["tokens"]))
        pieces.append("</section>")
    return "".join(pieces)


def bind(refs: IntentRefs, shared, navigation, language, load_events):
    components = _components(refs)
    keys = tuple(key for key in components if key not in ("inspect", "upload", "history_upload"))
    outputs = [components[key] for key in keys]
    event = {"api_name": False, "concurrency_id": "task-intent-review", "concurrency_limit": 1}

    def pack(**values):
        return tuple(values.get(key, gr.skip()) for key in keys)

    def current(run, nav, request):
        return (run is not None and isinstance(nav, dict)
                and is_latest_run(getattr(request, "session_hash", None), run))

    def initial(run, nav, state):
        if isinstance(state, dict) and state.get("run_id") == id(run) and state.get("epoch") == nav["epoch"]:
            return state
        ledger = build_task_usage_ledger(run)
        return {"run_id": id(run), "epoch": nav["epoch"],
                "units": [t["prompt_ref"]["step_position"] for t in ledger["tasks"]]}

    def unit_choices(state, locale, *, position=None):
        units = state["units"]
        positions = list(enumerate(units[:100], 1))
        if position is not None and position not in units[:100] and position in units:
            positions.append((units.index(position) + 1, position))
        return [(translate("Task {task} · request at position {position}", locale,
                           task=number, position=point), str(point)) for number, point in positions]

    def display(run, nav, state, document, locale, request, *, selected="", message, changed=True):
        if not current(run, nav, request):
            return pack()
        rows = document.to_dict()["segments"]
        row = next((entry for entry in rows if entry["id"] == selected), None)
        choices = unit_choices(state, locale, position=row["prompt_position"] if row else None)
        report = build_task_intent_review(run, document)
        if not current(run, nav, request):
            return pack()
        if changed:
            clear_staged_download(prefix=_TEMP_TASK_INTENTS_PREFIX, request=request)
            clear_staged_download(prefix=_TEMP_TASK_INTENT_HISTORY_PREFIX, request=request)
        history_updates = {}
        if changed:
            history_updates = task_history_panel.show(state.get("history"), locale)
            history_updates["history_reason"] = ""
            state = {**state, "preview": None, "history_preview": None, "history_selection": None}
        elif "document" not in state:
            history_updates["history_history"] = _status("{count} saved task revisions.", count=0)
        return pack(unit=gr.update(choices=choices, value=str(row["prompt_position"]) if row else choices[0][1] if choices else None,
                                   interactive=bool(choices)),
                    selected=gr.update(choices=[(translate("New intent segment", locale), ""),
                                               *((r["title"], r["id"]) for r in rows)], value=selected,
                                       interactive=bool(choices)),
                    title=row["title"] if row else "", positions=_position_text(row["step_positions"]) if row else "",
                    save=gr.update(interactive=bool(choices)), remove=gr.update(interactive=row is not None),
                    result=_present(report, nav["epoch"]), status=_status(message),
                    prepare=gr.update(interactive=bool(rows)), download=_export_off() if changed else gr.skip(),
                    import_status="" if changed else gr.skip(), apply_file=gr.update(interactive=False) if changed else gr.skip(),
                    state={**state, "document": document}, **history_updates)

    def save_revision(run, nav, state, document, locale, request, reviewer, reason, *, message, selected=""):
        if not ((reviewer or "").strip() and (reason or "").strip()):
            return pack(status=_status("Enter a reviewer name and reason for the change."))
        try:
            history = task_history_panel.append(run, state.get("history"), kind="intents", result=document,
                                                reviewer=reviewer, reason=reason)
            return display(run, nav, {**state, "history": history}, document, locale, request,
                           selected=selected, message=message)
        except TaskReviewHistoryError:
            return pack(status=_status("The task revision could not be saved."))

    def start_intent_review(run, nav, state, locale, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            return display(run, nav, state, state.get("document") or create_task_intents(run), locale, request,
                           message="Choose the task and positions for an intent segment.", changed=False)
        except TaskIntentsError:
            return pack(status=_status("Intent review is unavailable for this recording."))

    def choose_intent_segment(run, nav, state, identifier, locale, request: gr.Request):
        if not current(run, nav, request) or not state.get("document"):
            return pack()
        state = initial(run, nav, state)
        if state.get("document") is None:
            return pack()
        row = next((item for item in state["document"].to_dict()["segments"] if item["id"] == identifier), None)
        position = row["prompt_position"] if row else None
        choices = unit_choices(state, locale, position=position)
        return pack(unit=gr.update(choices=choices, value=str(position) if row else choices[0][1] if choices else None),
                    title=row["title"] if row else "", positions=_position_text(row["step_positions"]) if row else "",
                    remove=gr.update(interactive=row is not None), status=_status("Edit the intent label or its exact positions."))

    def save_intent_segment(run, nav, state, identifier, prompt, title, raw, locale, reviewer, reason, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            chosen = _positions(raw, len(run.steps))
            document = save_task_intent_segment(run, state.get("document") or create_task_intents(run),
                prompt_position=int(prompt), step_positions=chosen, title=title, segment_id=identifier or None)
            rows = document.to_dict()["segments"]
            before = {r["id"] for r in state["document"].to_dict()["segments"]} if state.get("document") else set()
            new = identifier or next(r["id"] for r in rows if r["id"] not in before)
            return save_revision(run, nav, state, document, locale, request, reviewer, reason,
                                 selected=new, message="Intent segment saved.")
        except (TaskIntentsError, TypeError, ValueError):
            return pack(status=_status("Use distinct Workflow positions belonging to the selected task."))

    def delete_intent_segment(run, nav, state, identifier, locale, reviewer, reason, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            document = remove_task_intent_segment(run, state.get("document"), segment_id=identifier)
            return save_revision(run, nav, state, document, locale, request, reviewer, reason, message="Intent segment removed.")
        except TaskIntentsError:
            return pack(status=_status("Choose an existing intent segment."))

    def intent_file_changed(run, nav, state, value, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        pending = state.get("preview")
        preview = gr.update(interactive=value is not None)
        if pending is not None and value == pending[0]:
            return pack(inspect_file=preview)
        return pack(state={**state, "preview": None}, import_status="", inspect_file=preview,
                    apply_file=gr.update(interactive=False))

    def inspect_intent_file(run, nav, state, value, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            document = read_task_intents(run, _upload_bytes(value))
        except (OSError, ValueError):
            if not current(run, nav, request):
                return pack()
            return pack(state={**state, "preview": None}, apply_file=gr.update(interactive=False),
                        import_status=_status("The intent review file could not be verified for this recording."))
        if not current(run, nav, request):
            return pack()
        return pack(state={**state, "preview": (value, document)}, apply_file=gr.update(interactive=True),
                    import_status=_status("Verified {count} intent segments. Apply to replace the current review.",
                                          count=len(document.to_dict()["segments"])))

    def apply_intent_file(run, nav, state, value, locale, reviewer, reason, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            pending = state.get("preview")
            if pending is None or value != pending[0]:
                raise TaskIntentsError()
            document = validate_task_intents(run, pending[1])
            return save_revision(run, nav, state, document, locale, request, reviewer, reason, message="Intent review applied.")
        except TaskIntentsError:
            if not current(run, nav, request):
                return pack()
            return pack(state={**state, "preview": None}, import_status=_status("Preview a matching intent review first."),
                        apply_file=gr.update(interactive=False))

    def prepare_intent_download(run, nav, state, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            document = validate_task_intents(run, state.get("document"))
            if not document.to_dict()["segments"]:
                return pack()
            body = document.to_json_bytes()

            def writer(directory):
                file = Path(directory) / "task-intents.json"
                file.write_bytes(body)
                return str(file)

            download = stage_gradio_download(writer, prefix=_TEMP_TASK_INTENTS_PREFIX, request=request)
            if not current(run, nav, request):
                clear_staged_download(prefix=_TEMP_TASK_INTENTS_PREFIX, request=request)
                return pack()
            if download.get("interactive"):
                return pack(download=download, status=_status("Intent review download ready."))
        except TaskIntentsError:
            pass
        return pack(download=_export_off(), status=_status("The intent review download could not be prepared."))

    def invalidate_intent_revision(run, nav, state, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        return pack(state={**state, "history_selection": None},
                    history_revision_preview="", history_restore=gr.update(interactive=False))

    def inspect_intent_revision(run, nav, state, revision, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        history = state.get("history")
        try:
            if history is None or type(revision) is not int:
                raise TaskReviewHistoryError()
            preview = task_history_panel.inspect_revision(run, history, revision)
        except TaskReviewHistoryError:
            if not current(run, nav, request):
                return pack()
            return pack(state={**state, "history_selection": None}, history_restore=gr.update(interactive=False),
                        history_revision_preview=_status("Choose a saved revision to inspect."))
        if not current(run, nav, request):
            return pack()
        return pack(state={**state, "history_selection": (history.sha256, revision)},
                    history_revision_preview=preview,
                    history_restore=gr.update(interactive=revision < len(history.document["revisions"])))

    def restore_intent_revision(run, nav, state, revision, locale, reviewer, reason, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        selection, history = state.get("history_selection"), state.get("history")
        if history is None or selection != (history.sha256, revision) or type(revision) is not int:
            return pack(history_revision_preview=_status("Inspect the revision before restoring it."),
                        history_restore=gr.update(interactive=False), state={**state, "history_selection": None})
        if not ((reviewer or "").strip() and (reason or "").strip()):
            return pack(history_revision_preview=_status("Enter a reviewer name and reason for the change."))
        try:
            restored = task_history_panel.restore(run, history, selection, reviewer=reviewer, reason=reason)
            document = validate_task_intents(run, replay_task_review_revision(run, restored))
            if restored is history and current(run, nav, request):
                return pack(history_revision_preview=_status("The selected revision is already applied."))
            return display(run, nav, {**state, "history": restored}, document, locale, request, message="Task revision restored.")
        except (TaskReviewHistoryError, TaskIntentsError):
            return pack(history_revision_preview=_status("The task revision could not be saved.")) if current(run, nav, request) else pack()

    def intent_history_file_changed(run, nav, state, value, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        pending = state.get("history_preview")
        preview = gr.update(interactive=value is not None)
        if pending is not None and value == pending[0]:
            return pack(history_preview_file=preview)
        return pack(state={**state, "history_preview": None}, history_file_status="",
                    history_preview_file=preview, history_apply_file=gr.update(interactive=False))

    def preview_intent_history_file(run, nav, state, value, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            history = task_history_panel.read_upload(run, value, state.get("history"), "intents")
        except (OSError, ValueError):
            if not current(run, nav, request):
                return pack()
            return pack(state={**state, "history_preview": None}, history_apply_file=gr.update(interactive=False),
                        history_file_status=_status("The task history could not be verified for this recording."))
        if not current(run, nav, request):
            return pack()
        return pack(state={**state, "history_preview": (value, history)}, history_apply_file=gr.update(interactive=True),
                    history_file_status=_status("Verified {count} task revisions. Apply to open this history.",
                                                count=len(history.document["revisions"])))

    def apply_intent_history_file(run, nav, state, value, locale, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        state = initial(run, nav, state)
        try:
            pending = state.get("history_preview")
            if pending is None or value != pending[0]:
                raise TaskReviewHistoryError()
            history = validate_task_review_history_import(run, pending[1],
                                                          previous=state.get("history"), expected_kind="intents")
            document = validate_task_intents(run, replay_task_review_revision(run, history))
            return display(run, nav, {**state, "history": history}, document, locale, request, message="Task history applied.")
        except (TaskReviewHistoryError, TaskIntentsError):
            if not current(run, nav, request):
                return pack()
            return pack(state={**state, "history_preview": None}, history_apply_file=gr.update(interactive=False),
                        history_file_status=_status("Preview a matching task history first."))

    def prepare_intent_history_download(run, nav, state, request: gr.Request):
        if not current(run, nav, request):
            return pack()
        history = initial(run, nav, state).get("history")
        if not task_history_panel.revision_choices(history, "en"):
            return pack()
        download = task_history_panel.prepare_download(history, _TEMP_TASK_INTENT_HISTORY_PREFIX, request)
        if not current(run, nav, request):
            clear_staged_download(prefix=_TEMP_TASK_INTENT_HISTORY_PREFIX, request=request)
            return pack()
        message = ("Task history download ready." if download.get("interactive")
                   else "The task history download could not be prepared.")
        return pack(history_download=download, history_file_status=_status(message))

    def localize_intent_choices(run, nav, state, identifier, prompt, revision, locale, request: gr.Request):
        if not current(run, nav, request):
            return gr.skip(), gr.skip(), gr.skip()
        state = initial(run, nav, state)
        document = state.get("document")
        if document is None:
            return gr.skip(), gr.skip(), gr.skip()
        position = int(prompt) if isinstance(prompt, str) and prompt.isdecimal() and len(prompt) <= 6 else None
        rows = document.to_dict()["segments"]
        choices = [(translate("New intent segment", locale), ""), *((row["title"], row["id"]) for row in rows)]
        units = unit_choices(state, locale, position=position)
        revisions = task_history_panel.revision_choices(state.get("history"), locale)
        return (gr.update(choices=choices, value=identifier if any(value == identifier for _, value in choices) else ""),
                gr.update(choices=units, value=prompt if any(value == prompt for _, value in units) else None),
                gr.update(choices=revisions, value=revision if type(revision) is int
                          and any(value == revision for _, value in revisions) else None))

    def clear_intent_download_after_load(run, request: gr.Request):
        if is_latest_run(getattr(request, "session_hash", None), run):
            clear_staged_download(prefix=_TEMP_TASK_INTENTS_PREFIX, request=request)
            clear_staged_download(prefix=_TEMP_TASK_INTENT_HISTORY_PREFIX, request=request)

    inputs = [shared.state_run, navigation, refs.state]
    history = refs.history
    attribution = [history.reviewer, history.reason]
    refs.inspect.click(start_intent_review, inputs=[*inputs, language], outputs=outputs, **event)
    refs.selected.input(choose_intent_segment, inputs=[*inputs, refs.selected, language], outputs=outputs, **event)
    refs.save.click(save_intent_segment, inputs=[*inputs, refs.selected, refs.unit, refs.title, refs.positions, language, *attribution],
                    outputs=outputs, **event)
    refs.remove.click(delete_intent_segment, inputs=[*inputs, refs.selected, language, *attribution], outputs=outputs, **event)
    refs.upload.change(intent_file_changed, inputs=[*inputs, refs.upload], outputs=outputs, **event)
    refs.inspect_file.click(inspect_intent_file, inputs=[*inputs, refs.upload], outputs=outputs, **event)
    refs.apply_file.click(apply_intent_file, inputs=[*inputs, refs.upload, language, *attribution], outputs=outputs, **event)
    refs.prepare.click(prepare_intent_download, inputs=inputs, outputs=outputs, **event)
    history.revision.input(invalidate_intent_revision, inputs=inputs, outputs=outputs, **event)
    history.inspect.click(inspect_intent_revision, inputs=[*inputs, history.revision], outputs=outputs, **event)
    history.restore.click(restore_intent_revision, inputs=[*inputs, history.revision, language, *attribution], outputs=outputs, **event)
    history.upload.change(intent_history_file_changed, inputs=[*inputs, history.upload], outputs=outputs, **event)
    history.preview_file.click(preview_intent_history_file, inputs=[*inputs, history.upload], outputs=outputs, **event)
    history.apply_file.click(apply_intent_history_file, inputs=[*inputs, history.upload, language], outputs=outputs, **event)
    history.prepare.click(prepare_intent_history_download, inputs=inputs, outputs=outputs, **event)
    language.change(localize_intent_choices, inputs=[*inputs, refs.selected, refs.unit, history.revision, language],
                    outputs=[refs.selected, refs.unit, history.revision], preprocess=False, **event)
    for loaded in load_events:
        loaded.success(clear_intent_download_after_load, inputs=shared.state_run, **event)
