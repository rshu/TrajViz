"""Raw Data tab."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import gradio as gr
from ..._fileio import write_json_atomic

from ..presenters.raw import raw_json_text
from ..presenters.import_report import build_import_report_html, import_report_status
from ..presenters.evidence import evidence_status, quality_summary_html, step_evidence_html
from ..session import LoadedSession
from .shared import is_latest_run
from .upload import _TEMP_TRAJECTORY_EXPORT_PREFIX, _export_off, clear_staged_download, stage_gradio_download

logger = logging.getLogger(__name__)
_download_locks: WeakValueDictionary[str | None, Lock] = WeakValueDictionary()
_download_guard = Lock()


@dataclass
class RawRefs:
    raw_json: gr.Code
    import_details_html: gr.HTML
    import_report_json: gr.Code
    evidence_summary: gr.HTML
    evidence_position: gr.Number
    evidence_button: gr.Button
    evidence_details: gr.HTML
    evidence_json: gr.Code
    trajectory_export: gr.DownloadButton


def layout() -> RawRefs:
    with gr.TabItem("Raw Data"):
        with gr.Accordion("Import details", open=False, elem_id="import-details"):
            import_details = gr.HTML(import_report_status(), elem_id="import-report-details")
            with gr.Accordion("Full import report JSON", open=False):
                import_json = gr.Code(label="Full import report JSON", language="json", value="", max_lines=20,
                                      elem_id="import-report-json")
        with gr.Accordion("Field evidence", open=False, elem_id="field-evidence"):
            evidence_summary = gr.HTML(evidence_status(), elem_id="field-evidence-summary")
            with gr.Row(elem_id="field-evidence-controls"):
                evidence_position = gr.Number(label="Step position (starts at 0)", value=0, minimum=0, precision=0,
                                              interactive=True, elem_id="field-evidence-position")
                evidence_button = gr.Button("Inspect field evidence", elem_id="field-evidence-inspect")
            evidence_details = gr.HTML(evidence_status(), elem_id="field-evidence-details")
            with gr.Accordion("Selected step evidence JSON", open=False):
                evidence_json = gr.Code(label="Selected step evidence JSON", language="json", value="", max_lines=20,
                                        elem_id="field-evidence-json")
        trajectory_export = gr.DownloadButton(
            label="Download complete trajectory JSON", interactive=False, size="sm", scale=0,
            elem_id="raw-trajectory-export",
        )
        gr.Markdown("Exports every normalized step and preserved source data. Keep the source file for its original bytes.")
        raw_json = gr.Code(
            label="Trajectory JSON preview",
            language="json",
            value="",
            max_lines=50,
        )
    return RawRefs(raw_json, import_details, import_json, evidence_summary, evidence_position,
                   evidence_button, evidence_details, evidence_json, trajectory_export)


def load_slots(refs: RawRefs) -> dict:
    """Named Gradio components filled by the load packer."""
    return {"raw_json": refs.raw_json, "import_details_html": refs.import_details_html,
            "import_report_json": refs.import_report_json, "field_evidence_summary": refs.evidence_summary,
            "field_evidence_position": refs.evidence_position, "field_evidence_details": refs.evidence_details,
            "field_evidence_json": refs.evidence_json, "raw_trajectory_export": refs.trajectory_export}


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    """Named Raw Data values for a load (empty when *session* is None)."""
    del dark, banner
    result = {"raw_json": "", "import_details_html": import_report_status(), "import_report_json": "",
              "raw_trajectory_export": _export_off()}
    result.update(field_evidence_summary=evidence_status(), field_evidence_position=gr.update(value=0, maximum=0),
                  field_evidence_details=evidence_status(), field_evidence_json="")
    if session is None:
        return result
    result["raw_json"] = raw_json_text(session.raw)
    if session.run is None:
        return result
    try:
        result["field_evidence_summary"] = quality_summary_html(session.run.view("data_quality").data)
        result["field_evidence_position"] = gr.update(value=0, maximum=max(0, len(session.run.steps) - 1))
        details = session.run.view("field_evidence").data
        result["field_evidence_details"] = step_evidence_html(details)
        result["field_evidence_json"] = json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception:  # noqa: BLE001 -- clear the previous session's evidence on any invalid custom data
        logger.exception("Field evidence could not be rendered")
        result["field_evidence_details"] = evidence_status("Field evidence is unavailable.", "无法查看字段依据。")
    try:
        report = session.run.import_report
        result["import_details_html"] = build_import_report_html(report)
        result["import_report_json"] = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception:  # noqa: BLE001 -- an import-report plugin must not retain an older session's evidence
        logger.exception("Import details could not be rendered")
        result["import_details_html"] = import_report_status(unavailable=True)
    return result


def inspect_evidence(run, step_position, request: gr.Request | None = None):
    from .shared import is_latest_run

    session_hash = getattr(request, "session_hash", None)
    if not is_latest_run(session_hash, run):
        return gr.skip(), gr.skip()
    if run is None:
        return evidence_status(), ""
    try:
        # Gradio Number may pass an integral float; reject fractions and bools.
        if isinstance(step_position, bool) or not isinstance(step_position, (int, float)) or int(step_position) != step_position:
            raise ValueError("invalid step position")
        details = run.view("field_evidence", step_position=int(step_position)).data
        if not is_latest_run(session_hash, run):
            return gr.skip(), gr.skip()
        return step_evidence_html(details), json.dumps(details, indent=2, ensure_ascii=False, allow_nan=False)
    except (TypeError, ValueError, OverflowError):
        return evidence_status("Choose a valid step position in the loaded session.", "请选择已加载会话中的有效步骤位置。"), ""


def prepare_trajectory_download(run, request: gr.Request | None = None):
    """Stage the complete current portable snapshot without reopening any source."""
    session_hash = getattr(request, "session_hash", None)
    with _download_guard:
        lock = _download_locks.get(session_hash)
        if lock is None:
            lock = Lock()
            _download_locks[session_hash] = lock
    with lock:
        if not is_latest_run(session_hash, run):
            return gr.skip()
        clear_staged_download(prefix=_TEMP_TRAJECTORY_EXPORT_PREFIX, request=request)
        if run is None or not getattr(run, "steps", None):
            return _export_off()

        def write(directory):
            target = Path(directory) / "trajectory.json"
            write_json_atomic(target, run.to_dict(include_raw=True))
            return str(target)

        result = stage_gradio_download(write, prefix=_TEMP_TRAJECTORY_EXPORT_PREFIX, request=request)
        if not is_latest_run(session_hash, run):
            clear_staged_download(prefix=_TEMP_TRAJECTORY_EXPORT_PREFIX, request=request)
            return gr.skip()
        return result


def bind(refs: RawRefs, shared, load_events=()):
    refs.evidence_button.click(fn=inspect_evidence, inputs=[shared.state_run, refs.evidence_position],
                               outputs=[refs.evidence_details, refs.evidence_json], api_name="inspect_field_evidence")
    for index, event in enumerate(load_events):
        event.success(fn=prepare_trajectory_download, inputs=[shared.state_run], outputs=[refs.trajectory_export],
                      api_name="prepare_trajectory_download" if index == 0 else False, show_progress="hidden")
