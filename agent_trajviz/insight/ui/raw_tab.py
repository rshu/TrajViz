"""Raw Data tab."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

import gradio as gr

from ..presenters.raw import raw_json_text
from ..presenters.import_report import build_import_report_html, import_report_status
from ..session import LoadedSession

logger = logging.getLogger(__name__)


@dataclass
class RawRefs:
    raw_json: gr.Code
    import_details_html: gr.HTML
    import_report_json: gr.Code


def layout() -> RawRefs:
    with gr.TabItem("Raw Data"):
        with gr.Accordion("Import details", open=False, elem_id="import-details"):
            import_details = gr.HTML(import_report_status(), elem_id="import-report-details")
            with gr.Accordion("Full import report JSON", open=False):
                import_json = gr.Code(label="Full import report JSON", language="json", value="", max_lines=20,
                                      elem_id="import-report-json")
        raw_json = gr.Code(
            label="Full trajectory JSON",
            language="json",
            value="",
            max_lines=50,
        )
    return RawRefs(raw_json=raw_json, import_details_html=import_details, import_report_json=import_json)


def load_slots(refs: RawRefs) -> dict:
    """Named Gradio components filled by the load packer."""
    return {"raw_json": refs.raw_json, "import_details_html": refs.import_details_html,
            "import_report_json": refs.import_report_json}


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    """Named Raw Data values for a load (empty when *session* is None)."""
    del dark, banner
    result = {"raw_json": "", "import_details_html": import_report_status(), "import_report_json": ""}
    if session is None:
        return result
    result["raw_json"] = raw_json_text(session.raw)
    if session.run is None:
        return result
    try:
        report = session.run.import_report
        result["import_details_html"] = build_import_report_html(report)
        result["import_report_json"] = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    except Exception:  # noqa: BLE001 -- an import-report plugin must not retain an older session's evidence
        logger.exception("Import details could not be rendered")
        result["import_details_html"] = import_report_status(unavailable=True)
    return result
