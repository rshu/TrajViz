"""Optional on-demand Workflow execution/delegation inspection panel."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import gradio as gr

from ..presenters.execution import build_execution_outputs, execution_status
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)


@dataclass
class ExecutionRefs:
    accordion: gr.Accordion
    inspect: gr.Button
    previous_window: gr.Button
    next_window: gr.Button
    focus_selected: gr.Checkbox
    result: gr.HTML
    navigation_state: gr.State


def _empty_state() -> dict[str, Any]:
    return {"epoch": "", "offset": 0, "previous_offset": None, "next_offset": None,
            "focus_position": None, "loaded": False}


def layout() -> ExecutionRefs:
    """Build inside Workflow; no execution index is computed during layout."""
    with gr.Accordion("Execution and delegation", open=False, elem_id="execution-evidence-panel") as accordion:
        with gr.Row(elem_id="execution-controls"):
            inspect = gr.Button("Inspect execution", variant="secondary", size="sm", scale=0, min_width=125)
            previous = gr.Button("Previous execution window", size="sm", scale=0, min_width=180, interactive=False)
            following = gr.Button("Next execution window", size="sm", scale=0, min_width=180, interactive=False)
            focus = gr.Checkbox(label="Focus selected Workflow step", value=False, scale=1, min_width=0)
        result = gr.HTML(execution_status(), elem_id="execution-evidence-result")
        state = gr.State(_empty_state())
    return ExecutionRefs(accordion, inspect, previous, following, focus, result, state)


def load_slots(refs: ExecutionRefs) -> dict[str, Any]:
    """Namespaced slots join Workflow's atomic load/clear result."""
    return {"execution_html": refs.result, "execution_navigation_state": refs.navigation_state,
            "execution_previous_window": refs.previous_window, "execution_next_window": refs.next_window,
            "execution_focus_selected": refs.focus_selected}


def pack_load(session=None, *, dark: bool = False, banner: str = "") -> dict[str, Any]:
    """Invalidate every prior graph on load/clear, without eagerly analyzing it."""
    del session, dark, banner
    return {"execution_html": execution_status(), "execution_navigation_state": _empty_state(),
            "execution_previous_window": gr.update(interactive=False),
            "execution_next_window": gr.update(interactive=False), "execution_focus_selected": False}


def bind(refs: ExecutionRefs, shared: SharedState, workflow_navigation_state: gr.State, load_events) -> None:
    """Analyze on explicit open/inspect; central slots own synchronous clearing.

    Source anchors carry the current Workflow epoch. The shared dashboard
    delegate validates that epoch; this panel installs no second click handler.
    """
    del load_events
    inputs = [shared.state_run, workflow_navigation_state, refs.navigation_state, refs.focus_selected]
    outputs = [refs.result, refs.navigation_state, refs.previous_window, refs.next_window]

    def show(run, workflow_state, state, follow, *, action="inspect", request=None):
        session_hash = getattr(request, "session_hash", None)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        if run is None or not getattr(run, "steps", None):
            return execution_status("No trajectory loaded."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        navigation = workflow_state if isinstance(workflow_state, dict) else {}
        epoch = navigation.get("epoch")
        if not isinstance(epoch, str) or not epoch or len(epoch) > 128:
            return execution_status("Workflow navigation is not ready."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        state = state if isinstance(state, dict) else _empty_state()
        if action in {"previous", "next", "selection"} and (state.get("epoch") != epoch or state.get("loaded") is not True):
            return tuple(gr.skip() for _ in outputs)
        if action == "selection" and (follow is not True or state.get("focus_position") == navigation.get("selected_position")):
            return tuple(gr.skip() for _ in outputs)
        focus_position = navigation.get("selected_position") if follow is True else None
        if follow is True and (type(focus_position) is not int or not 0 <= focus_position < len(run.steps)):
            return execution_status("Select a Workflow step to focus this view."), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        offset = 0
        if action in {"previous", "next"}:
            offset = state.get("previous_offset" if action == "previous" else "next_offset")
            if type(offset) is not int or offset < 0:
                return tuple(gr.skip() for _ in outputs)
        try:
            packed = build_execution_outputs(run, focus_position=focus_position, offset=offset, limit=100, epoch=epoch)
        except Exception:  # noqa: BLE001 -- a failed analysis must clear old evidence
            if not is_latest_run(session_hash, run):
                return tuple(gr.skip() for _ in outputs)
            logger.exception("Execution evidence rendering failed")
            return execution_status("Execution evidence is unavailable for this session."), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        state = packed["navigation_state"]
        return packed["execution_html"], state, gr.update(interactive=state.get("previous_offset") is not None), gr.update(interactive=state.get("next_offset") is not None)

    def inspect(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, request=request)

    def previous(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="previous", request=request)

    def following(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="next", request=request)

    def selected(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="selection", request=request)

    common = {"inputs": inputs, "outputs": outputs, "concurrency_id": "execution-evidence",
              "trigger_mode": "always_last", "show_progress": "hidden"}
    refs.inspect.click(fn=inspect, api_name="execution_evidence_inspect", **common)
    refs.accordion.expand(fn=inspect, api_name=False, **common)
    refs.previous_window.click(fn=previous, api_name="execution_evidence_previous", **common)
    refs.next_window.click(fn=following, api_name="execution_evidence_next", **common)
    refs.focus_selected.change(fn=inspect, api_name="execution_evidence_focus", **common)
    workflow_navigation_state.change(fn=selected, api_name=False, **common)
