"""Review imported step labels without overwriting the original sidecar."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from html import escape
import json
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text, translate
from ...i18n.label_names import label_key, label_text
from ..label_review import (
    V1_LABEL_PAIRS, LabelReviewError, apply_label_review, create_label_review, label_review_baseline, read_label_review,
    revise_label_review, validate_label_review_import,
)
from ..presenters.label_ui import build_label_ui_payload_from_data
from ..pricing_terms import _load_local_bytes
from .local_artifact_upload import LocalArtifactUpload
from .shared import is_latest_run
from .upload import _TEMP_LABEL_REVIEW_PREFIX, _export_off, clear_staged_download, stage_gradio_download


@dataclass(frozen=True)
class LabelReviewRefs:
    position: Any
    inspect: Any
    label: Any
    reviewer: Any
    rationale: Any
    save: Any
    withdraw: Any
    status: Any
    history: Any
    view: Any
    prepare: Any
    download: Any
    upload: Any
    preview_file: Any
    apply_file: Any
    file_status: Any
    state: Any


def layout() -> LabelReviewRefs:
    with gr.Accordion("Review step labels", open=False, elem_id="label-review-panel"):
        gr.Markdown("Open a Workflow position with an imported assistant label. Save a correction with your reviewer name and reason.")
        with gr.Row():
            position = gr.Number(label="Workflow position", minimum=0, precision=0, interactive=False, elem_id="label-review-position")
            inspect = gr.Button("Inspect original label", size="sm", interactive=False, elem_id="label-review-inspect")
        label = gr.Dropdown(label="Reviewed label", interactive=False, elem_id="label-review-label")
        with gr.Row():
            reviewer = gr.Textbox(label="Reviewer name", interactive=False, elem_id="label-review-reviewer")
            rationale = gr.Textbox(label="Reason for correction", interactive=False, elem_id="label-review-reason")
        with gr.Row():
            save = gr.Button("Save label revision", size="sm", interactive=False, elem_id="label-review-save")
            withdraw = gr.Button("Withdraw label correction", size="sm", interactive=False, elem_id="label-review-withdraw")
        status = gr.HTML("", elem_id="label-review-status")
        history = gr.HTML("", elem_id="label-review-history")
        view = gr.Radio([("Original labels", "original"), ("Reviewed labels", "reviewed")], value="original",
                        label="Charts show", interactive=False, elem_id="label-review-view")
        with gr.Row():
            prepare = gr.Button("Prepare label review download", size="sm", interactive=False, elem_id="label-review-prepare")
            download = gr.DownloadButton("Download label review", size="sm", interactive=False, elem_id="label-review-download")
        with gr.Accordion("Open label review file", open=False):
            upload = LocalArtifactUpload(label="Label review JSON", type="filepath", file_types=[".json"],
                                         interactive=False, elem_id="label-review-upload")
            with gr.Row():
                preview_file = gr.Button("Preview label review file", size="sm", interactive=False, elem_id="label-review-preview-file")
                apply_file = gr.Button("Apply label review file", size="sm", interactive=False, elem_id="label-review-apply-file")
            file_status = gr.HTML("", elem_id="label-review-file-status")
        state = gr.State({})
    return LabelReviewRefs(position, inspect, label, reviewer, rationale, save, withdraw, status, history,
                           view, prepare, download, upload, preview_file, apply_file, file_status, state)


def pack_load(run=None, labels=None) -> dict:
    state = {}
    try:
        if run is not None and labels is not None:
            baseline = label_review_baseline(run, labels)
            rows = {row["step_position"]: row for row in baseline["rows"] if row["editable"]}
            if rows:
                pairs = {(row["phase"], row["action"]) for row in rows.values() if row["phase"] and row["action"]}
                state = {"run_id": id(run), "labels": {k: v for k, v in labels.items() if k != "_labeled_path"},
                         "rows": rows, "pairs": sorted(pairs | V1_LABEL_PAIRS | {("unknown", "unknown")}),
                         "doc": None, "position": None, "pending": None}
    except LabelReviewError:
        pass
    enabled = bool(state)
    return {"position": gr.update(value=next(iter(state.get("rows", {})), None), interactive=enabled),
            "inspect": gr.update(interactive=enabled),
            "label": gr.update(choices=[], value=None, interactive=False),
            **{key: gr.update(value="", interactive=False) for key in ("reviewer", "rationale")},
            **{key: gr.update(interactive=False) for key in ("save", "withdraw", "prepare", "apply_file")},
            "status": "", "history": "", "view": gr.update(value="original", interactive=False), "download": _export_off(),
            "upload": gr.update(value=None, interactive=enabled), "preview_file": gr.update(interactive=False),
            "file_status": "", "state": state}


def _status(message: str, **values: Any) -> str:
    return "<p role='status'>" + text(message, **values) + "</p>"


def _value(phase: str, action: str) -> str:
    return json.dumps([phase, action], ensure_ascii=False, separators=(",", ":"))


def _choices(state: dict, locale: str) -> list[tuple[str, str]]:
    def name(kind, value):
        key = label_key(kind, value)
        return translate(key, locale) if key is not None else value

    return [(name("phase", phase) + " · " + name("action", action), _value(phase, action))
            for phase, action in state["pairs"]]


def _history(row: dict, revisions: list[dict]) -> str:
    position = row["step_position"]
    parts = [f"<p><a href='#tv-position-{position}'>" + text("Open Workflow position {position}", position=position) + "</a></p>",
             "<p>" + text("Original label") + " · " + label_text("phase", row["phase"] or "unknown")
             + " / " + label_text("action", row["action"] or "unknown") + "</p>"]
    if not revisions:
        return "".join(parts)
    parts.append("<ol>")
    for revision in reversed(revisions[-20:]):
        values = (label_text("phase", revision["phase"]) + " / " + label_text("action", revision["action"])
                  if revision["state"] == "current" else text("Withdrawn"))
        parts.append("<li>" + text("Revision {number}", number=revision["revision"]) + " · "
                     + escape(revision["reviewer"]) + " · " + escape(revision["timestamp"]) + " · " + values)
        if revision.get("rationale"):
            parts.append("<p>" + escape(revision["rationale"]) + "</p>")
        parts.append("</li>")
    parts.append("</ol>")
    if len(revisions) > 20:
        parts.append("<p>" + text("The download contains the full label review history.") + "</p>")
    return "".join(parts)


def _file_bytes(value: Any) -> bytes:
    if not isinstance(value, (str, Path)):
        raise ValueError("label_review_upload_required")
    path = Path(value)
    resolved = path.resolve()
    if (path.is_symlink() or resolved.suffix.casefold() != ".json"
            or not resolved.is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
        raise ValueError("label_review_upload_invalid")
    return _load_local_bytes(resolved, max_bytes=1_048_576)


def bind(refs: LabelReviewRefs, shared, chart_outputs, chart_keys, load_events, *, language=None) -> None:
    language = language if language is not None else gr.State("en")
    editable = ("label", "reviewer", "rationale", "save", "withdraw", "status", "history", "view", "prepare",
                "download", "apply_file", "file_status", "state")
    outputs = [getattr(refs, key) for key in editable]
    event = {"concurrency_id": "label-review", "api_name": False}

    def pack(**values):
        return tuple(values.get(key, gr.skip()) for key in editable)

    def bound(run, state, request):
        return (run is not None and isinstance(state, dict) and state.get("run_id") == id(run)
                and is_latest_run(getattr(request, "session_hash", None), run))

    def document(run, state):
        return state["doc"] or create_label_review(run, state["labels"])

    def clear_download(request: gr.Request):
        clear_staged_download(prefix=_TEMP_LABEL_REVIEW_PREFIX, request=request)

    def display(run, state, locale, request, *, message, edited=False):
        position = state["position"]
        row = state["rows"].get(position)
        corrections = state["doc"].to_dict()["corrections"] if state["doc"] is not None else []
        revisions = next((entry["revisions"] for entry in corrections if entry["step_position"] == position), [])
        active = revisions[-1] if revisions and revisions[-1]["state"] == "current" else None
        current = active or row or {}
        history = _history(row, revisions) if row else ""
        if not bound(run, state, request):
            return pack()
        if edited:
            clear_download(request)
        value = _value(current.get("phase") or "unknown", current.get("action") or "unknown") if row else None
        return pack(label=gr.update(choices=_choices(state, locale), value=value, interactive=row is not None),
                    reviewer=gr.update(interactive=row is not None),
                    rationale=gr.update(value=(active or {}).get("rationale", ""), interactive=row is not None),
                    save=gr.update(interactive=row is not None), withdraw=gr.update(interactive=active is not None),
                    status=_status(message), history=history, view=gr.update(interactive=bool(corrections)),
                    prepare=gr.update(interactive=bool(corrections)), download=_export_off() if edited else gr.skip(),
                    apply_file=gr.update(interactive=False) if edited else gr.skip(),
                    file_status="" if edited else gr.skip(), state={**state, "pending": None} if edited else state)

    def inspect_original_label(run, state, position, locale, request: gr.Request):
        if not bound(run, state, request):
            return pack()
        if type(position) not in (int, float) or position not in state["rows"]:
            return display(run, {**state, "position": None}, locale, request,
                           message="Choose a Workflow position with a matching assistant label.")
        return display(run, {**state, "position": int(position)}, locale, request, message="Review the original label and prior revisions.")

    def revise(run, state, position, reviewer, locale, request, *, selected=None, reason=None, withdraw=False):
        if not bound(run, state, request):
            return pack()
        if state["position"] is None or state["position"] != position:
            return pack(status=_status("Inspect the displayed Workflow position before editing."))
        try:
            phase, action = (None, None) if withdraw else json.loads(selected)
            doc = document(run, state)
            timestamp = datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")
            changed = revise_label_review(run, state["labels"], doc, step_position=state["position"], reviewer=(reviewer or "").strip(),
                                          timestamp=timestamp, phase=phase, action=action, rationale=reason,
                                          withdraw=withdraw, expected_document_sha256=doc.sha256)
        except (TypeError, ValueError):
            message = ("Enter a reviewer name to withdraw this correction." if withdraw
                       else "Enter compatible labels, a reviewer name, and a reason.")
            return pack(status=_status(message))
        return display(run, {**state, "doc": changed}, locale, request, edited=True,
                       message="Label correction withdrawn." if withdraw else "Label revision saved.")

    def save_label_revision(run, state, position, selected, reviewer, reason, locale, request: gr.Request):
        return revise(run, state, position, reviewer, locale, request, selected=selected, reason=(reason or "").strip())

    def withdraw_label_revision(run, state, position, reviewer, locale, request: gr.Request):
        return revise(run, state, position, reviewer, locale, request, withdraw=True)

    def show_label_charts(run, state, mode, dark, request: gr.Request):
        unchanged = (gr.skip(),) * len(chart_outputs)
        if not bound(run, state, request) or mode not in {"original", "reviewed"}:
            return unchanged
        try:
            labels = state["labels"] if mode == "original" else apply_label_review(run, state["labels"], document(run, state))
            payload = build_label_ui_payload_from_data(labels, bool(dark), run=run)
            if mode == "reviewed":
                payload["status_html"] = _status("Charts include reviewed label corrections.") + payload["status_html"]
            payload["status_html"] = f'<div class="overview-labels-ready">{payload["status_html"]}</div>'
        except ValueError:
            return unchanged
        return tuple(payload[key] for key in chart_keys) if bound(run, state, request) else unchanged

    def preview_label_review_file(run, state, value, request: gr.Request):
        if not bound(run, state, request):
            return pack()
        try:
            candidate = read_label_review(run, state["labels"], _file_bytes(value))
            candidate = validate_label_review_import(run, state["labels"], candidate, previous=state["doc"])
            count = len(candidate.to_dict()["corrections"])
            result = pack(state={**state, "pending": (value, candidate)}, apply_file=gr.update(interactive=True),
                          file_status=_status("Verified label review for {count} Workflow positions.", count=count))
        except (OSError, ValueError):
            result = pack(state={**state, "pending": None}, apply_file=gr.update(interactive=False),
                          file_status=_status("The label review could not be verified against the imported labels."))
        return result if bound(run, state, request) else pack()

    def apply_label_review_file(run, state, value, locale, request: gr.Request):
        if not bound(run, state, request):
            return pack()
        try:
            pending = state.get("pending")
            if pending is None or value != pending[0]:
                raise LabelReviewError()
            doc = validate_label_review_import(run, state["labels"], pending[1], previous=state["doc"])
        except LabelReviewError:
            return pack(state={**state, "pending": None}, apply_file=gr.update(interactive=False),
                        file_status=_status("Preview a matching label review first."))
        return display(run, {**state, "doc": doc}, locale, request, message="Label review applied.", edited=True)

    def label_review_file_changed(run, state, value, request: gr.Request):
        if not bound(run, state, request):
            return (*pack(), gr.skip())
        pending = state.get("pending")
        preview = gr.update(interactive=value is not None)
        if pending is not None and value == pending[0]:
            return (*pack(), preview)
        return (*pack(state={**state, "pending": None}, file_status="", apply_file=gr.update(interactive=False)),
                preview)

    def prepare_label_review_download(run, state, request: gr.Request):
        if not bound(run, state, request) or state["doc"] is None:
            return pack()
        body = state["doc"].to_json_bytes()

        def write(directory):
            file = Path(directory) / "label-review.json"
            file.write_bytes(body)
            return str(file)

        result = stage_gradio_download(write, prefix=_TEMP_LABEL_REVIEW_PREFIX, request=request)
        if not bound(run, state, request):
            clear_download(request)
            return pack()
        message = "Label review download ready." if result.get("interactive") else "The label review download could not be prepared."
        return pack(download=result, status=_status(message))

    def localize_label_choices(run, state, value, locale, request: gr.Request):
        if not bound(run, state, request) or state["position"] is None:
            return gr.skip()
        choices = _choices(state, locale)
        available = {identifier for _label, identifier in choices}
        return gr.update(choices=choices, value=value if isinstance(value, str) and value in available else None)

    inputs = [shared.state_run, refs.state]
    refs.inspect.click(inspect_original_label, [*inputs, refs.position, language], outputs, **event)
    saved = refs.save.click(save_label_revision, [*inputs, refs.position, refs.label, refs.reviewer, refs.rationale, language], outputs, **event)
    withdrawn = refs.withdraw.click(withdraw_label_revision, [*inputs, refs.position, refs.reviewer, language], outputs, **event)
    refs.view.input(show_label_charts, [*inputs, refs.view, shared.state_dark], chart_outputs, **event)
    refs.preview_file.click(preview_label_review_file, [*inputs, refs.upload], outputs, **event)
    applied = refs.apply_file.click(apply_label_review_file, [*inputs, refs.upload, language], outputs, **event)
    for changed in (saved, withdrawn, applied):
        changed.then(show_label_charts, [*inputs, refs.view, shared.state_dark], chart_outputs, **event)
    refs.upload.change(label_review_file_changed, [*inputs, refs.upload], [*outputs, refs.preview_file], **event)
    refs.prepare.click(prepare_label_review_download, inputs, outputs, **event)
    language.change(localize_label_choices, [*inputs, refs.label, language], refs.label, preprocess=False, **event)
    for loaded in load_events:
        loaded.success(clear_download, **event)
