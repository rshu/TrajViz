"""On-demand, read-only workflow observations for Overview Diagnostics."""
from __future__ import annotations

from dataclasses import dataclass
import logging

import gradio as gr

from ...i18n import text
from ..presenters.workflow_diagnostics import render_workflow_diagnostics
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)
_PAGE = 20


@dataclass
class WorkflowDiagnosticsRefs:
    inspect: gr.Button
    result: gr.HTML
    previous: gr.Button
    following: gr.Button
    state: gr.State


def layout() -> WorkflowDiagnosticsRefs:
    with gr.Accordion("Workflow observations", open=False, elem_id="workflow-observations-panel"):
        inspect = gr.Button("Inspect workflow observations", interactive=False, size="sm",
                            elem_id="workflow-observations-inspect")
        result = gr.HTML("", elem_id="workflow-observations-result")
        with gr.Row():
            previous = gr.Button("Previous observations", interactive=False, size="sm",
                                 elem_id="workflow-observations-previous")
            following = gr.Button("Next observations", interactive=False, size="sm",
                                  elem_id="workflow-observations-next")
        state = gr.State(None)
    return WorkflowDiagnosticsRefs(inspect, result, previous, following, state)


def load_slots(refs: WorkflowDiagnosticsRefs) -> dict:
    return {"workflow_diagnostics_" + key: getattr(refs, key) for key in WorkflowDiagnosticsRefs.__dataclass_fields__}


def pack_load(enabled: bool = False) -> dict:
    return {
        "workflow_diagnostics_inspect": gr.update(interactive=enabled),
        "workflow_diagnostics_result": "",
        "workflow_diagnostics_previous": gr.update(interactive=False),
        "workflow_diagnostics_following": gr.update(interactive=False),
        "workflow_diagnostics_state": None,
    }


def bind(refs: WorkflowDiagnosticsRefs, shared: SharedState) -> None:
    def show(run, state, request, direction):
        session_hash = getattr(request, "session_hash", None)
        unchanged = (gr.skip(),) * 4
        if run is None or not is_latest_run(session_hash, run):
            return unchanged
        offset = 0
        if direction:
            if not isinstance(state, dict) or state.get("run") is not run:
                return unchanged
            offset = max(0, state["offset"] - _PAGE) if direction < 0 else state["next_offset"]
            if offset is None:
                return unchanged
        try:
            report = run.view("workflow_diagnostics", offset=offset, limit=_PAGE).data
            window = report["window"]
            result = render_workflow_diagnostics(report)
        except Exception:  # noqa: BLE001 -- keep malformed evidence from leaving stale observations
            logger.exception("Workflow observations failed")
            error = "<p role='status'>" + text("Workflow observations are unavailable for this session.") + "</p>"
            return ((error, None, gr.update(interactive=False), gr.update(interactive=False))
                    if is_latest_run(session_hash, run) else unchanged)
        if not is_latest_run(session_hash, run):
            return unchanged
        return (result, {"run": run, "offset": window["offset"], "next_offset": window["next_offset"]},
                gr.update(interactive=window["offset"] > 0),
                gr.update(interactive=window["next_offset"] is not None))

    def inspect_workflow_diagnostics(run, state, request: gr.Request):
        return show(run, state, request, 0)

    def previous_workflow_diagnostics(run, state, request: gr.Request):
        return show(run, state, request, -1)

    def next_workflow_diagnostics(run, state, request: gr.Request):
        return show(run, state, request, 1)

    for button, callback in ((refs.inspect, inspect_workflow_diagnostics), (refs.previous, previous_workflow_diagnostics),
                             (refs.following, next_workflow_diagnostics)):
        button.click(callback, [shared.state_run, refs.state], [refs.result, refs.state, refs.previous, refs.following],
                     api_name=False, concurrency_id="workflow-observations", trigger_mode="always_last",
                     show_progress="minimal")
