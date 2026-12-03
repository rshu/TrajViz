"""Optional on-demand Workflow execution/delegation inspection panel."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
from typing import Any

import gradio as gr

from ..._fileio import write_json_atomic
from ..presenters.execution import build_execution_outputs, execution_status
from ..presenters.wait_accounting import build_wait_accounting_outputs, wait_accounting_status
from ..wait_binding import read_wait_capture_file
from .shared import SharedState, is_latest_run
from .upload import _TEMP_WAIT_EXPORT_PREFIX, _export_off, clear_staged_download, stage_gradio_download

logger = logging.getLogger(__name__)

# Attach failures the panel explains; every other code is "could not be attached".
# A step count that contradicts a matching pin is a flaw in the capture, not
# another recording, so it stays generic.
_CAPTURE_FAILURES = {
    "capture_snapshot_mismatch": ("This timing capture does not match these steps; it may belong to another recording, "
                                  "or the steps may have been edited or read differently by this TrajViz version."),
    "unsupported_wait_capture_profile": "This timing capture uses an unsupported profile.",
}


@dataclass
class EvidenceRefs:
    accordion: gr.Accordion
    inspect: gr.Button
    previous_window: gr.Button
    next_window: gr.Button
    focus_selected: gr.Checkbox
    result: gr.HTML
    navigation_state: gr.State


@dataclass
class WaitRefs(EvidenceRefs):
    attach: gr.UploadButton
    detach: gr.Button
    export: gr.DownloadButton
    attachment_status: gr.HTML


@dataclass
class ExecutionRefs(EvidenceRefs):
    waits: WaitRefs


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
        with gr.Accordion("Wait observations", open=False, elem_id="wait-accounting-panel") as waits_accordion:
            with gr.Row(elem_id="wait-accounting-controls"):
                waits_inspect = gr.Button("Inspect waits", variant="secondary", size="sm", scale=0, min_width=125)
                waits_previous = gr.Button("Previous wait page", size="sm", scale=0, min_width=150, interactive=False)
                waits_following = gr.Button("Next wait page", size="sm", scale=0, min_width=150, interactive=False)
                waits_focus = gr.Checkbox(label="Focus waits on selected step", value=False, scale=1, min_width=0)
            with gr.Row(elem_id="wait-capture-controls"):
                attach = gr.UploadButton("Attach timing capture", type="filepath", file_types=[".json"], size="sm", min_width=160)
                detach = gr.Button("Clear timing capture", size="sm", interactive=False, min_width=160)
                export = gr.DownloadButton("Export trajectory with timing capture", size="sm", interactive=False, min_width=200)
            attachment_status = gr.HTML("", elem_id="wait-capture-status")
            waits_html = gr.HTML(wait_accounting_status(), elem_id="wait-accounting-result")
            waits_state = gr.State(_empty_state())
        waits = WaitRefs(waits_accordion, waits_inspect, waits_previous, waits_following, waits_focus, waits_html, waits_state,
                         attach, detach, export, attachment_status)
        result = gr.HTML(execution_status(), elem_id="execution-evidence-result")
        state = gr.State(_empty_state())
    return ExecutionRefs(accordion, inspect, previous, following, focus, result, state, waits)


def load_slots(refs: ExecutionRefs) -> dict[str, Any]:
    """Namespaced slots join Workflow's atomic load/clear result."""
    return {"execution_html": refs.result, "execution_navigation_state": refs.navigation_state,
            "execution_previous_window": refs.previous_window, "execution_next_window": refs.next_window,
            "execution_focus_selected": refs.focus_selected,
            "execution_wait_html": refs.waits.result, "execution_wait_navigation_state": refs.waits.navigation_state,
            "execution_wait_previous_window": refs.waits.previous_window, "execution_wait_next_window": refs.waits.next_window,
            "execution_wait_focus_selected": refs.waits.focus_selected,
            "execution_wait_attach": refs.waits.attach, "execution_wait_detach": refs.waits.detach,
            "execution_wait_export": refs.waits.export, "execution_wait_attachment_status": refs.waits.attachment_status}


def pack_load(session=None, *, dark: bool = False, banner: str = "") -> dict[str, Any]:
    """Invalidate every prior graph on load/clear, without eagerly analyzing it."""
    del dark, banner
    run = getattr(session, "run", None)
    has_capture = run is not None and run._wait_capture is not None
    return {"execution_html": execution_status(), "execution_navigation_state": _empty_state(),
            "execution_previous_window": gr.update(interactive=False),
            "execution_next_window": gr.update(interactive=False), "execution_focus_selected": False,
            "execution_wait_html": wait_accounting_status(), "execution_wait_navigation_state": _empty_state(),
            "execution_wait_previous_window": gr.update(interactive=False),
            "execution_wait_next_window": gr.update(interactive=False), "execution_wait_focus_selected": False,
            "execution_wait_attach": None, "execution_wait_detach": gr.update(interactive=has_capture),
            "execution_wait_export": _export_off(),
            "execution_wait_attachment_status": wait_accounting_status("Timing capture saved with the recording.") if has_capture else ""}


def bind(refs: ExecutionRefs, shared: SharedState, workflow_navigation_state: gr.State, load_events) -> None:
    """Analyze on explicit open/inspect; central slots own synchronous clearing.

    Source anchors carry the current Workflow epoch. The shared dashboard
    delegate validates that epoch; this panel installs no second click handler.
    """
    _bind_inspector(refs, shared, workflow_navigation_state)
    _bind_inspector(refs.waits, shared, workflow_navigation_state)
    for event in load_events:
        event.success(fn=_discard_previous_wait_download, inputs=[shared.state_run, refs.waits.navigation_state],
                      outputs=None, api_name=False, concurrency_id="wait-accounting", show_progress="hidden")


def _discard_previous_wait_download(run, state, request: gr.Request) -> None:
    if is_latest_run(getattr(request, "session_hash", None), run) and not (
        isinstance(state, dict) and state.get("attachment") is not None
    ):
        clear_staged_download(prefix=_TEMP_WAIT_EXPORT_PREFIX, request=request)


def _bind_inspector(refs: EvidenceRefs, shared: SharedState, workflow_navigation_state: gr.State) -> None:
    waits = isinstance(refs, WaitRefs)
    inputs = [shared.state_run, workflow_navigation_state, refs.navigation_state, refs.focus_selected]
    outputs = [refs.result, refs.navigation_state, refs.previous_window, refs.next_window]
    status = wait_accounting_status if waits else execution_status
    result_key = "wait_accounting_html" if waits else "execution_html"
    api_name = "wait_accounting" if waits else "execution_evidence"

    def show(run, workflow_state, state, follow, *, action="inspect", request=None):
        session_hash = getattr(request, "session_hash", None)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        if run is None or not getattr(run, "steps", None):
            return status("No trajectory loaded."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        navigation = workflow_state if isinstance(workflow_state, dict) else {}
        epoch = navigation.get("epoch")
        if not isinstance(epoch, str) or not epoch or len(epoch) > 128:
            return status("Workflow navigation is not ready."), _empty_state(), gr.update(interactive=False), gr.update(interactive=False)
        state = state if isinstance(state, dict) else _empty_state()
        if action in {"previous", "next", "selection"} and (state.get("epoch") != epoch or state.get("loaded") is not True):
            return tuple(gr.skip() for _ in outputs)
        if action == "selection" and (follow is not True or state.get("focus_position") == navigation.get("selected_position")):
            return tuple(gr.skip() for _ in outputs)
        focus_position = navigation.get("selected_position") if follow is True else None
        if follow is True and (type(focus_position) is not int or not 0 <= focus_position < len(run.steps)):
            message = "Choose a Workflow step to focus wait observations." if waits else "Select a Workflow step to focus this view."
            return status(message), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        offset = 0
        if action in {"previous", "next"}:
            offset = state.get("previous_offset" if action == "previous" else "next_offset")
            if type(offset) is not int or offset < 0:
                return tuple(gr.skip() for _ in outputs)
        attachment = state.get("attachment") if waits and state.get("epoch") == epoch else None
        shown = attachment if attachment is not None else run
        try:
            build = build_wait_accounting_outputs if waits else build_execution_outputs
            packed = build(shown, focus_position=focus_position, offset=offset, limit=100, epoch=epoch)
        except Exception:  # noqa: BLE001 -- a failed analysis must clear old evidence
            if not is_latest_run(session_hash, run):
                return tuple(gr.skip() for _ in outputs)
            logger.exception("%s rendering failed", api_name)
            message = "Wait observations are unavailable for this session." if waits else "Execution evidence is unavailable for this session."
            return status(message), {**_empty_state(), "epoch": epoch}, gr.update(interactive=False), gr.update(interactive=False)
        if not is_latest_run(session_hash, run):
            return tuple(gr.skip() for _ in outputs)
        state = packed["navigation_state"]
        if attachment is not None:
            state["attachment"] = attachment
        return packed[result_key], state, gr.update(interactive=state.get("previous_offset") is not None), gr.update(interactive=state.get("next_offset") is not None)

    def inspect(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, request=request)

    def previous(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="previous", request=request)

    def following(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="next", request=request)

    def selected(run, workflow_state, state, follow, request: gr.Request):
        return show(run, workflow_state, state, follow, action="selection", request=request)

    common = {"inputs": inputs, "outputs": outputs, "concurrency_id": api_name.replace("_", "-"),
              "trigger_mode": "always_last", "show_progress": "hidden"}
    refs.inspect.click(fn=inspect, api_name=api_name + "_inspect", **common)
    refs.accordion.expand(fn=inspect, api_name=False, **common)
    refs.previous_window.click(fn=previous, api_name=api_name + "_previous", **common)
    refs.next_window.click(fn=following, api_name=api_name + "_next", **common)
    # Only a user toggle inspects; each load resets the box programmatically.
    # Checkbox fires select for a click, Space and Enter. Input misses Enter.
    refs.focus_selected.select(fn=inspect, api_name=api_name + "_focus", **common)
    workflow_navigation_state.change(fn=selected, api_name=False, **common)
    if isinstance(refs, WaitRefs):
        attach_outputs = [*outputs, refs.attach, refs.detach, refs.export, refs.attachment_status]

        def update_capture(run, workflow_state, follow, request, *, uploaded=None, clear=False):
            session_hash = getattr(request, "session_hash", None)
            skipped = tuple(gr.skip() for _ in attach_outputs)
            if not is_latest_run(session_hash, run):
                return skipped
            epoch = workflow_state.get("epoch") if isinstance(workflow_state, dict) else None
            if run is None or not run.steps or not isinstance(epoch, str) or not epoch:
                return (*skipped[:-4], None, gr.update(interactive=False), _export_off(), status("No trajectory loaded."))
            try:
                value = None
                if not clear:
                    path = Path(uploaded)
                    if session_hash is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
                        raise ValueError("Expected an uploaded file.")
                    value = read_wait_capture_file(path)
                attachment = run.with_wait_capture(value)
                rendered = show(run, workflow_state, {**_empty_state(), "epoch": epoch, "attachment": attachment},
                                follow, request=request)
            except (OSError, TypeError, ValueError) as exc:
                message = _CAPTURE_FAILURES.get(getattr(exc, "code", ""), "Timing capture could not be attached.")
                return (*skipped[:-4], None, *skipped[-3:-1], status(message))
            if not is_latest_run(session_hash, run):
                return skipped
            if isinstance(rendered[1], dict) and rendered[1].get("epoch") == epoch:
                rendered[1]["attachment"] = attachment
            if clear:
                clear_staged_download(prefix=_TEMP_WAIT_EXPORT_PREFIX, request=request)
                download = _export_off()
            else:
                def write(directory):
                    target = Path(directory) / "trajectory-with-timing.json"
                    # The complete form, like the Raw tab download: reopening must keep every analysis.
                    write_json_atomic(target, attachment.to_dict(include_raw=True))
                    return str(target)

                download = stage_gradio_download(write, prefix=_TEMP_WAIT_EXPORT_PREFIX, request=request)
                if not is_latest_run(session_hash, run):
                    clear_staged_download(prefix=_TEMP_WAIT_EXPORT_PREFIX, request=request)
                    return skipped
            message = "Timing capture cleared." if clear else "Timing capture attached."
            if clear and run._wait_capture is not None:
                # Clear is panel-local: the loaded run, and the Raw Data download staged from it, keep their capture.
                message = ("Timing capture cleared from this panel. "
                           "The loaded file and the Raw Data download still include the saved timing capture.")
            return (*rendered, None, gr.update(interactive=not clear), download, status(message))

        def attach(run, workflow_state, _state, follow, uploaded, request: gr.Request):
            return update_capture(run, workflow_state, follow, request, uploaded=uploaded)

        def detach(run, workflow_state, _state, follow, request: gr.Request):
            return update_capture(run, workflow_state, follow, request, clear=True)

        attachment_options = {**common, "outputs": attach_outputs}
        refs.attach.upload(fn=attach, api_name="wait_capture_attach", **{**attachment_options, "inputs": [*inputs, refs.attach]})
        refs.detach.click(fn=detach, api_name="wait_capture_detach", **attachment_options)
