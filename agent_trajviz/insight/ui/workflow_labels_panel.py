"""Optional labels comparison inside Workflow observations."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import gradio as gr

from ...i18n import text
from ..presenters.workflow_diagnostics import render_workflow_label_comparison
from ..workflow_label_reconciliation import WorkflowLabelsError, read_workflow_labels_file
from .local_artifact_upload import LocalArtifactUpload, is_client_upload
from .shared import is_latest_run

_PAGE = 20


@dataclass
class WorkflowLabelsRefs:
    upload: LocalArtifactUpload
    result: gr.HTML
    status: gr.HTML
    previous: gr.Button
    following: gr.Button
    clear: gr.Button
    state: gr.State


def layout() -> WorkflowLabelsRefs:
    with gr.Accordion("Compare imported labels", open=False, elem_id="workflow-label-comparison"):
        gr.HTML("<p>" + text("Inspect the recording, then upload its label file to compare it with recorded tool activity.") + "</p>")
        upload = LocalArtifactUpload(label="Open labels JSON", file_types=[".json"], type="filepath", height=92,
                                     interactive=False, elem_id="workflow-label-comparison-upload")
        result = gr.HTML("", elem_id="workflow-label-comparison-result")
        status = gr.HTML("", elem_id="workflow-label-comparison-status")
        with gr.Row():
            previous = gr.Button("Previous label rows", interactive=False, elem_id="workflow-label-comparison-previous")
            following = gr.Button("Next label rows", interactive=False, elem_id="workflow-label-comparison-next")
            clear = gr.Button("Clear label comparison", interactive=False, elem_id="workflow-label-comparison-clear")
        state = gr.State(None)
    return WorkflowLabelsRefs(upload, result, status, previous, following, clear, state)


def load_slots(refs: WorkflowLabelsRefs) -> dict:
    return {"workflow_labels_" + key: getattr(refs, key) for key in WorkflowLabelsRefs.__dataclass_fields__}


def _reset(*, enabled=False):
    return {
        "upload": gr.update(value=None, interactive=enabled), "result": "", "status": "", "state": None,
        "previous": gr.update(interactive=False), "following": gr.update(interactive=False),
        "clear": gr.update(interactive=False),
    }


def pack_load() -> dict:
    return {"workflow_labels_" + key: value for key, value in _reset().items()}


def _pack(**values):
    return tuple(values.get(key, gr.skip()) for key in WorkflowLabelsRefs.__dataclass_fields__)


def bind(refs: WorkflowLabelsRefs, shared, navigation, epoch) -> None:
    inputs = [shared.state_run, refs.state, navigation, epoch]
    common = {"outputs": list(load_slots(refs).values()), "api_name": False,
              "concurrency_id": "workflow-label-comparison", "show_progress": "minimal"}

    def handle(run, state, nav, view_epoch, request, *, action, value=None):
        session = getattr(request, "session_hash", None)
        epoch = nav.get("epoch") if isinstance(nav, dict) else None
        if run is None or not epoch or epoch != view_epoch or not is_latest_run(session, run):
            return _pack()
        current = isinstance(state, dict) and state.get("run") is run and state.get("epoch") == epoch
        if action != "upload" and not current:
            return _pack()
        if action == "clear":
            return _pack(**_reset(enabled=True))
        try:
            if action == "upload":
                if not isinstance(value, str):
                    raise WorkflowLabelsError("Invalid upload.")
                path = Path(value)
                if not (path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve())
                        and is_client_upload(value)):
                    raise WorkflowLabelsError("Invalid upload location.")
                document = read_workflow_labels_file(path)
                offset = 0
            else:
                document = state["document"]
                offset = state["next_offset"] if action == "next" else max(0, state["offset"] - _PAGE)
                if offset is None:
                    return _pack()
            report = run.view("workflow_diagnostics", labels=document, label_offset=offset, label_limit=_PAGE).data[
                "label_comparison"
            ]
        except (ValueError, OSError):
            if not is_latest_run(session, run):
                return _pack()
            message = text("The label comparison could not be loaded. Choose a valid labels JSON file.")
            return _pack(upload=gr.update(value=None), status=f"<p role='status'>{message}</p>")
        if not is_latest_run(session, run):
            return _pack()
        window = report["window"]
        return _pack(
            result=render_workflow_label_comparison(report, epoch=epoch), status="",
            upload=gr.update(value=None, interactive=True), previous=gr.update(interactive=offset > 0),
            following=gr.update(interactive=window["has_more"]), clear=gr.update(interactive=True),
            state={"run": run, "epoch": epoch, "document": document, "offset": offset, "next_offset": window["next_offset"]},
        )

    def open_workflow_labels(run, state, nav, view_epoch, value, request: gr.Request):
        return handle(run, state, nav, view_epoch, request, action="upload", value=value)

    def previous_workflow_labels(run, state, nav, view_epoch, request: gr.Request):
        return handle(run, state, nav, view_epoch, request, action="previous")

    def next_workflow_labels(run, state, nav, view_epoch, request: gr.Request):
        return handle(run, state, nav, view_epoch, request, action="next")

    def clear_workflow_labels(run, state, nav, view_epoch, request: gr.Request):
        return handle(run, state, nav, view_epoch, request, action="clear")

    refs.upload.upload(open_workflow_labels, inputs=[*inputs, refs.upload], **common)
    for button, callback in ((refs.previous, previous_workflow_labels), (refs.following, next_workflow_labels),
                             (refs.clear, clear_workflow_labels)):
        button.click(callback, inputs=inputs, **common)
