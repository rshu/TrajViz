"""Reference-free AWE inspection of the trajectory already loaded in this session."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import gradio as gr

from ...i18n import text
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)

_EMPTY = (
    "<div class='attr-banner' role='status'><div class='attr-banner-head'>" + text('Inspect a loaded trajectory') + "</div><div class='attr-banner-sub'>" + text('Load a session above to review its recorded actions, tool failures, recovery attempts, files and tests.') + '</div></div>'
)


@dataclass
class InspectionRefs:
    result_html: gr.HTML
    status: gr.HTML
    run_btn: gr.Button
    result: gr.State
    optional_controls: gr.Column


def layout() -> InspectionRefs:
    """Build the default AWE view; its only input is the shared loaded session."""
    with gr.Row(equal_height=False, elem_classes=["awe-inspect-bar"]):
        run_btn = gr.Button("Inspect trajectory", variant="primary", size="sm", scale=0,
                            min_width=140, elem_id="awe-inspect-trajectory")
        status = gr.HTML(
            "<div class='attr-banner-sub'>" + text('No trajectory loaded.') + "</div>",
            elem_id="awe-inspect-status",
        )
    result_html = gr.HTML(_EMPTY, elem_id="awe-inspection-result")
    with gr.Column(min_width=0, elem_classes=["tv-secondary-tools"]) as optional_controls:
        pass
    result = gr.State(None)
    return InspectionRefs(result_html, status, run_btn, result, optional_controls)


def bind(refs: InspectionRefs, shared: SharedState, load_events) -> None:
    """Inspect after each load and clear old evidence when loading fails."""
    def on_inspect_trajectory(run, request: gr.Request | None = None):
        session_hash = getattr(request, "session_hash", None)
        if not is_latest_run(session_hash, run):
            return gr.skip(), gr.skip(), gr.skip()
        if run is None or not getattr(run, "steps", None):
            return _EMPTY, ("<div class='attr-banner-sub'>" + text('No trajectory loaded.') + '</div>'), None
        try:
            from ...awe import inspect_trajectory
            from ...awe.inspection_render import inspection_html

            result = inspect_trajectory(run)
            # Exact normalized positions can open any row through Workflow's
            # bounded navigation window, including evidence after its prefix.
            rendered = inspection_html(result, workflow_links=True, default_source_name=not bool(getattr(run, "source", None)))
        except Exception:  # noqa: BLE001 -- clear stale evidence even on malformed plugin data
            if not is_latest_run(session_hash, run):
                return gr.skip(), gr.skip(), gr.skip()
            logger.exception("Trajectory inspection failed")
            return (
                ("<div class='attr-banner' role='status'>" + text('Inspection could not be completed. Reload the session and try again; details are in the server log.') + '</div>'),
                ("<div class='attr-banner-sub'>" + text('Inspection unavailable.') + '</div>'), None,
            )
        if not is_latest_run(session_hash, run):
            return gr.skip(), gr.skip(), gr.skip()
        status = (
            "<div class='attr-banner-sub' role='status'>"
            + text("Inspection complete — {count} recorded steps.", count=f"{len(run.steps):,}") + "</div>"
        )
        return rendered, status, result

    outputs = [refs.result_html, refs.status, refs.result]
    refs.run_btn.click(fn=on_inspect_trajectory, inputs=shared.state_run, outputs=outputs,
                       concurrency_id="awe-inspection", trigger_mode="always_last")
    for event in load_events:
        event.then(fn=on_inspect_trajectory, inputs=shared.state_run, outputs=outputs,
                   concurrency_id="awe-inspection", trigger_mode="always_last")
