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
from ...api import Trajectory
from ...i18n import text
from ...masked_replay import MaskedReplayError, prepare_masked_replay

from ..presenters.raw import raw_json_text
from ..presenters.import_report import build_import_report_html, import_member_page_count, import_report_status
from ..presenters.evidence import evidence_status, quality_summary_html, step_evidence_html
from ..session import LoadedSession
from .shared import is_latest_run
from .upload import (
    _TEMP_IMPORT_REPORT_PREFIX, _TEMP_MASKED_REPLAY_PREFIX, _TEMP_TRAJECTORY_EXPORT_PREFIX,
    _export_off, clear_staged_download, stage_gradio_download,
)

logger = logging.getLogger(__name__)
_download_locks: WeakValueDictionary[str | None, Lock] = WeakValueDictionary()
_download_sources: WeakValueDictionary[tuple[str | None, str], Trajectory] = WeakValueDictionary()
_DOWNLOAD_PREFIXES = (_TEMP_TRAJECTORY_EXPORT_PREFIX, _TEMP_IMPORT_REPORT_PREFIX, _TEMP_MASKED_REPLAY_PREFIX)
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
    trajectory_prepare: gr.Button
    report_prepare: gr.Button
    report_export: gr.DownloadButton
    report_page: gr.Number
    report_previous: gr.Button
    report_next: gr.Button
    report_go: gr.Button
    report_window: gr.State
    masked_prepare: gr.Button
    masked_export: gr.DownloadButton
    masked_status: gr.HTML


def layout() -> RawRefs:
    with gr.TabItem("Raw Data"):
        with gr.Row(equal_height=False, elem_classes=["tv-tab-action-bar", "raw-export-bar"]):
            trajectory_prepare = gr.Button("Prepare complete trajectory JSON", interactive=False, size="sm", scale=0,
                                           min_width=210, elem_id="raw-trajectory-prepare")
            trajectory_export = gr.DownloadButton(
                label="Download complete trajectory JSON", interactive=False, size="sm", scale=0,
                min_width=220, elem_id="raw-trajectory-export",
            )
        gr.Markdown("Exports every normalized step and preserved source data. Keep the source file for its original bytes.",
                    elem_classes=["raw-export-hint"])
        raw_json = gr.Code(
            label="Trajectory JSON preview",
            language="json",
            value="",
            max_lines=50,
        )
        with gr.Column(elem_classes=["tv-secondary-tools"]):
            gr.HTML(
                "<div class='tv-sub-section-heading'>Provenance, evidence &amp; replay exports</div>",
                elem_id="raw-tools-heading",
            )
            with gr.Accordion("Import details", open=False, elem_id="import-details"):
                import_details = gr.HTML(import_report_status(), elem_id="import-report-details")
                with gr.Row():
                    report_previous = gr.Button("Previous source members", size="sm", interactive=False, elem_id="import-report-prev")
                    report_page = gr.Number(label="Source-member page", value=1, minimum=1, maximum=1, precision=0,
                                            interactive=False, elem_id="import-report-page")
                    report_go = gr.Button("Go to source-member page", size="sm", interactive=False, elem_id="import-report-go")
                    report_next = gr.Button("Next source members", size="sm", interactive=False, elem_id="import-report-next")
                report_window = gr.State({})
                with gr.Accordion("Import report JSON", open=False):
                    import_json = gr.Code(label="Import report JSON preview", language="json", value="", max_lines=20,
                                          elem_id="import-report-json")
                    with gr.Row():
                        report_prepare = gr.Button("Prepare full import report JSON", size="sm", interactive=False,
                                                   elem_id="raw-import-report-prepare")
                        report_export = gr.DownloadButton("Download full import report JSON", size="sm", interactive=False,
                                                          elem_id="raw-import-report-export")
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
            with gr.Accordion("Masked replay", open=False, elem_id="masked-replay-panel"):
                gr.Markdown("Keep steps, visible content, and available token counts in a portable replay. "
                            "Timestamps are rebased and masking is heuristic. Review the result before sharing.")
                with gr.Row():
                    masked_prepare = gr.Button("Prepare masked replay", interactive=False, size="sm",
                                               elem_id="masked-replay-prepare")
                    masked_export = gr.DownloadButton("Download masked replay", interactive=False, size="sm",
                                                      elem_id="masked-replay-export")
                masked_status = gr.HTML("", elem_id="masked-replay-status")
    return RawRefs(raw_json, import_details, import_json, evidence_summary, evidence_position,
                   evidence_button, evidence_details, evidence_json, trajectory_export, trajectory_prepare,
                   report_prepare, report_export, report_page, report_previous, report_next, report_go, report_window,
                   masked_prepare, masked_export, masked_status)


def load_slots(refs: RawRefs) -> dict:
    """Named Gradio components filled by the load packer."""
    return {"raw_json": refs.raw_json, "import_details_html": refs.import_details_html,
            "import_report_json": refs.import_report_json, "field_evidence_summary": refs.evidence_summary,
            "field_evidence_position": refs.evidence_position, "field_evidence_details": refs.evidence_details,
            "field_evidence_json": refs.evidence_json, "raw_trajectory_export": refs.trajectory_export,
            "raw_trajectory_prepare": refs.trajectory_prepare, "import_report_prepare": refs.report_prepare,
            "import_report_export": refs.report_export, "import_report_page": refs.report_page,
            "import_report_previous": refs.report_previous, "import_report_next": refs.report_next,
            "import_report_go": refs.report_go, "import_report_window": refs.report_window,
            "raw_masked_prepare": refs.masked_prepare, "raw_masked_export": refs.masked_export,
            "raw_masked_status": refs.masked_status}


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    """Named Raw Data values for a load (empty when *session* is None)."""
    del dark, banner
    result = {"raw_json": "", "import_details_html": import_report_status(), "import_report_json": "",
              "raw_trajectory_export": _export_off(), "raw_trajectory_prepare": gr.update(interactive=False),
              "import_report_prepare": gr.update(interactive=False), "import_report_export": _export_off(),
              "import_report_page": gr.update(value=1, maximum=1, interactive=False),
              "import_report_previous": gr.update(interactive=False), "import_report_next": gr.update(interactive=False),
              "import_report_go": gr.update(interactive=False), "import_report_window": {},
              "raw_masked_prepare": gr.update(interactive=False), "raw_masked_export": _export_off(),
              "raw_masked_status": ""}
    result.update(field_evidence_summary=evidence_status(), field_evidence_position=gr.update(value=0, maximum=0),
                  field_evidence_details=evidence_status(), field_evidence_json="")
    if session is None:
        return result
    result["raw_json"] = raw_json_text(session.raw)
    if session.run is None:
        return result
    result["raw_trajectory_prepare"] = gr.update(interactive=bool(session.run.steps))
    result["raw_masked_prepare"] = gr.update(
        interactive=isinstance(session.run, Trajectory) and bool(session.run.steps),
    )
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
        result.update(_member_page(report, page=1))
        result["import_report_json"] = raw_json_text(report, import_report=True)
        result["import_report_prepare"] = gr.update(interactive=True)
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


_MEMBER_OUTPUTS = (
    "import_details_html", "import_report_page", "import_report_previous",
    "import_report_next", "import_report_go", "import_report_window",
)


def _member_page(report, *, page):
    count = import_member_page_count(report)
    return {
        "import_details_html": build_import_report_html(report, page=page),
        "import_report_page": gr.update(value=page, maximum=count, interactive=count > 1),
        "import_report_previous": gr.update(interactive=page > 1),
        "import_report_next": gr.update(interactive=page < count),
        "import_report_go": gr.update(interactive=count > 1),
        "import_report_window": {"page": page},
    }


def _download_lock(session_hash):
    with _download_guard:
        lock = _download_locks.get(session_hash)
        if lock is None:
            lock = Lock()
            _download_locks[session_hash] = lock
        return lock


def _stage_raw_json(run, request, *, prefix, filename, document, enabled=True):
    session_hash = getattr(request, "session_hash", None)
    key = (session_hash, prefix)
    with _download_lock(session_hash):
        if not is_latest_run(session_hash, run):
            return gr.skip()
        with _download_guard:
            _download_sources.pop(key, None)
        clear_staged_download(prefix=prefix, request=request)
        if run is None or not enabled:
            return _export_off()

        def write(directory):
            target = Path(directory) / filename
            write_json_atomic(target, document())
            return str(target)

        result = stage_gradio_download(write, prefix=prefix, request=request)
        if not is_latest_run(session_hash, run):
            clear_staged_download(prefix=prefix, request=request)
            return gr.skip()
        if result.get("interactive"):
            with _download_guard:
                _download_sources[key] = run
        return result


def prepare_trajectory_download(run, request: gr.Request | None = None):
    """Stage the complete current portable snapshot without reopening any source."""
    return _stage_raw_json(run, request, prefix=_TEMP_TRAJECTORY_EXPORT_PREFIX, filename="trajectory.json",
                          document=lambda: run.to_dict(include_raw=True), enabled=bool(run is not None and run.steps))


def prepare_import_report_download(run, request: gr.Request | None = None):
    """Stage the complete saved import report when the user requests it."""
    return _stage_raw_json(run, request, prefix=_TEMP_IMPORT_REPORT_PREFIX, filename="import-report.json",
                          document=lambda: run.import_report)


def _masked_status(message: str) -> str:
    return "<p role='status'>" + text(message) + "</p>"


def prepare_masked_replay_download(run, request: gr.Request | None = None):
    """Serve an explicitly prepared masked derivative of the current run."""
    session_hash = getattr(request, "session_hash", None)
    prefix = _TEMP_MASKED_REPLAY_PREFIX
    key = (session_hash, prefix)
    with _download_lock(session_hash):
        if not is_latest_run(session_hash, run):
            return gr.skip(), gr.skip()
        with _download_guard:
            _download_sources.pop(key, None)
        clear_staged_download(prefix=prefix, request=request)
        if not isinstance(run, Trajectory) or not run.steps:
            return _export_off(), ""
        try:
            plan = prepare_masked_replay(run)
        except MaskedReplayError as exc:
            if not is_latest_run(session_hash, run):
                return gr.skip(), gr.skip()
            reason = ("The recording exceeds the masked replay size limit." if exc.code == "masked_replay_limit"
                      else "The masked replay could not be prepared.")
            return _export_off(), _masked_status(reason)
        if not is_latest_run(session_hash, run):
            return gr.skip(), gr.skip()

        def write(directory):
            target = Path(directory) / "trajectory-masked-replay.json"
            target.write_bytes(plan.to_json_bytes())
            return str(target)

        result = stage_gradio_download(write, prefix=prefix, request=request)
        if not is_latest_run(session_hash, run):
            clear_staged_download(prefix=prefix, request=request)
            return gr.skip(), gr.skip()
        if result.get("interactive"):
            with _download_guard:
                _download_sources[key] = run
            return result, _masked_status("Masked replay is ready. Review it before sharing.")
        return _export_off(), _masked_status("The masked replay could not be prepared.")


def clear_raw_downloads_after_load(run, request: gr.Request):
    session_hash = getattr(request, "session_hash", None)
    with _download_lock(session_hash):
        if not is_latest_run(session_hash, run):
            return
        for prefix in _DOWNLOAD_PREFIXES:
            key = (session_hash, prefix)
            with _download_guard:
                staged = _download_sources.get(key)
                if staged is not None and staged is run:
                    continue
                _download_sources.pop(key, None)
            clear_staged_download(prefix=prefix, request=request)


def bind(refs: RawRefs, shared, load_events=()):
    refs.evidence_button.click(fn=inspect_evidence, inputs=[shared.state_run, refs.evidence_position],
                               outputs=[refs.evidence_details, refs.evidence_json], api_name="inspect_field_evidence")
    refs.trajectory_prepare.click(prepare_trajectory_download, inputs=shared.state_run, outputs=refs.trajectory_export,
                                  api_name="prepare_trajectory_download")
    refs.report_prepare.click(prepare_import_report_download, inputs=shared.state_run, outputs=refs.report_export,
                              api_name="prepare_import_report_download")
    refs.masked_prepare.click(prepare_masked_replay_download, inputs=shared.state_run,
                              outputs=[refs.masked_export, refs.masked_status], api_name="prepare_masked_replay_download")
    for event in load_events:
        event.success(clear_raw_downloads_after_load, inputs=shared.state_run, api_name=False, show_progress="hidden")

    outputs = [load_slots(refs)[name] for name in _MEMBER_OUTPUTS]
    inputs = [shared.state_run, refs.report_window]
    common = {"outputs": outputs, "api_name": False, "show_progress": "hidden", "concurrency_id": "import-member-page"}

    def member_page(run, window, request, *, page=None, delta=0):
        session_hash = getattr(request, "session_hash", None)
        skipped = (gr.skip(),) * len(outputs)
        if (run is None or not is_latest_run(session_hash, run) or not isinstance(window, dict)
                or type(window.get("page")) is not int or window.get("run_id", id(run)) != id(run)):
            return skipped
        current = window["page"]
        try:
            report = run.import_report
            count = import_member_page_count(report)
            target = page if page is not None else current + delta
            if type(target) not in (int, float) or not 1 <= target <= count or int(target) != target:
                return (gr.skip(), gr.update(value=current), *skipped[2:])
            values = _member_page(report, page=int(target))
            # The initial render is reproducible across equivalent loads. Bind
            # subsequent page state to this live browser's loaded run.
            values["import_report_window"]["run_id"] = id(run)
            return tuple(values[name] for name in _MEMBER_OUTPUTS) if is_latest_run(session_hash, run) else skipped
        except (TypeError, ValueError, OverflowError):
            return skipped

    def previous_import_members(run, window, request: gr.Request):
        return member_page(run, window, request, delta=-1)

    def next_import_members(run, window, request: gr.Request):
        return member_page(run, window, request, delta=1)

    def go_to_import_member_page(run, window, page, request: gr.Request):
        return member_page(run, window, request, page=page)

    # Continue from the new rows when the paging button becomes disabled.
    # Focus can remain on the disabled control until the next browser paint.
    restore_page_focus = """
    () => {
        requestAnimationFrame(() => requestAnimationFrame(() => {
            const region = document.querySelector("#import-report-details .import-table-wrap");
            const active = document.activeElement;
            const disabledPageButton = active?.matches("#import-report-next:disabled, #import-report-prev:disabled");
            if ((active === document.body || disabledPageButton) && region?.getClientRects().length) {
                region.focus({preventScroll: true});
            }
        }));
        return [];
    }
    """
    for button, callback in ((refs.report_previous, previous_import_members), (refs.report_next, next_import_members)):
        button.click(callback, inputs=inputs, **common).then(fn=None, js=restore_page_focus, api_name=False)
    refs.report_go.click(go_to_import_member_page, inputs=[*inputs, refs.report_page], **common)
    refs.report_page.submit(go_to_import_member_page, inputs=[*inputs, refs.report_page], **common)
