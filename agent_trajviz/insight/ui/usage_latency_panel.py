"""On-demand, source-linked usage and latency inside Overview Summary."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any

import gradio as gr

from ..presenters.usage_latency import build_usage_latency_outputs, usage_latency_status
from . import charges_panel
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)


@dataclass
class UsageLatencyRefs:
    accordion: gr.Accordion
    inspect: gr.Button
    group_by: gr.Dropdown
    previous_window: gr.Button
    next_window: gr.Button
    result: gr.HTML
    navigation_state: gr.State
    charges: charges_panel.ChargesRefs


def _empty_state() -> dict[str, Any]:
    return {"epoch": "", "group_by": "task", "offset": 0, "previous_offset": None,
            "next_offset": None, "loaded": False}


def layout() -> UsageLatencyRefs:
    """Create controls without computing a ledger or reading any source."""
    with gr.Accordion("Usage and latency", open=False, elem_id="usage-latency-panel") as accordion:
        with gr.Row(elem_id="usage-latency-controls"):
            inspect = gr.Button("Inspect usage and latency", variant="secondary", size="sm", scale=0, min_width=200)
            group_by = gr.Dropdown(choices=[("Task", "task"), ("Context", "context"), ("Operation", "operation")],
                                   value="task", label="Group by", scale=1, min_width=160)
            previous = gr.Button("Previous usage window", size="sm", scale=0, min_width=175, interactive=False)
            following = gr.Button("Next usage window", size="sm", scale=0, min_width=175, interactive=False)
        charges = charges_panel.layout()
        result = gr.HTML(usage_latency_status(), elem_id="usage-latency-result")
        state = gr.State(_empty_state())
    return UsageLatencyRefs(accordion, inspect, group_by, previous, following, result, state, charges)


def load_slots(refs: UsageLatencyRefs) -> dict[str, Any]:
    """Join the dashboard's atomic load/clear output contract."""
    return {"usage_latency_html": refs.result, "usage_latency_navigation_state": refs.navigation_state,
            "usage_latency_group_by": refs.group_by, "usage_latency_previous_window": refs.previous_window,
            "usage_latency_next_window": refs.next_window}


def pack_load(session=None, *, dark: bool = False, banner: str = "") -> dict[str, Any]:
    """Discard prior evidence and paging without eagerly building the index."""
    del session, dark, banner
    return {"usage_latency_html": usage_latency_status(), "usage_latency_navigation_state": _empty_state(),
            "usage_latency_group_by": "task", "usage_latency_previous_window": gr.update(interactive=False),
            "usage_latency_next_window": gr.update(interactive=False)}


def bind(refs: UsageLatencyRefs, shared: SharedState, workflow_navigation_state: gr.State, load_events) -> None:
    """Bind explicit inspection and guarded grouping/paging.

    Exact source links carry the current Workflow epoch. The dashboard's
    shared click delegate validates it; this panel installs no JavaScript.
    Central atomic load slots invalidate old evidence immediately.
    """
    del load_events
    inputs = [shared.state_run, workflow_navigation_state, refs.navigation_state, refs.group_by]
    outputs = [refs.result, refs.navigation_state, refs.previous_window, refs.next_window]

    def show(run, workflow_state, state, group_by, *, action="inspect", request=None):
        session_hash = getattr(request, "session_hash", None)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        if run is None or not getattr(run, "steps", None):
            return usage_latency_status("No trajectory loaded."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        navigation = workflow_state if isinstance(workflow_state, dict) else {}
        epoch = navigation.get("epoch")
        if not isinstance(epoch, str) or not epoch or len(epoch) > 128:
            return usage_latency_status("Workflow navigation is not ready."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        state = state if isinstance(state, dict) else _empty_state()
        if action in {"previous", "next", "group"} and (state.get("epoch") != epoch or state.get("loaded") is not True):
            return tuple(gr.skip() for _ in outputs)
        if not isinstance(group_by, str) or group_by not in {"task", "context", "operation"}:
            return usage_latency_status("Choose a supported usage grouping."), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        offset = 0
        if action in {"previous", "next"}:
            if state.get("group_by") != group_by:
                return tuple(gr.skip() for _ in outputs)
            offset = state.get("previous_offset" if action == "previous" else "next_offset")
            if type(offset) is not int or offset < 0:
                return tuple(gr.skip() for _ in outputs)
        try:
            packed = build_usage_latency_outputs(run, group_by=group_by, offset=offset, limit=100, epoch=epoch)
        except Exception:  # noqa: BLE001 -- clear stale evidence after failed analysis
            if not is_latest_run(session_hash, run):
                return tuple(gr.skip() for _ in outputs)
            logger.exception("Usage and latency rendering failed")
            return usage_latency_status("Usage and latency are unavailable for this session."), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        state = packed["navigation_state"]
        return packed["usage_latency_html"], state, gr.update(interactive=state.get("previous_offset") is not None), gr.update(interactive=state.get("next_offset") is not None)

    def inspect(run, workflow_state, state, group_by, request: gr.Request):
        return show(run, workflow_state, state, group_by, request=request)

    def previous(run, workflow_state, state, group_by, request: gr.Request):
        return show(run, workflow_state, state, group_by, action="previous", request=request)

    def following(run, workflow_state, state, group_by, request: gr.Request):
        return show(run, workflow_state, state, group_by, action="next", request=request)

    def grouped(run, workflow_state, state, group_by, request: gr.Request):
        return show(run, workflow_state, state, group_by, action="group", request=request)

    common = {"inputs": inputs, "outputs": outputs, "concurrency_id": "usage-latency",
              "trigger_mode": "always_last", "show_progress": "hidden"}
    refs.inspect.click(fn=inspect, api_name="usage_latency_inspect", **common)
    refs.accordion.expand(fn=inspect, api_name=False, **common)
    refs.previous_window.click(fn=previous, api_name="usage_latency_previous", **common)
    refs.next_window.click(fn=following, api_name="usage_latency_next", **common)
    refs.group_by.change(fn=grouped, api_name="usage_latency_group", **common)
