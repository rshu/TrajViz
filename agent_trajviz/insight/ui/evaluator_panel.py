"""Inspect a user-supplied evaluator report in the current browser session."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text
from ..evaluator_report import MAX_EVALUATOR_REPORT_BYTES
from ..evaluator_results import link_swebench_report
from ..pricing_terms import _load_local_bytes
from .local_artifact_upload import LocalArtifactUpload
from .shared import SharedState, is_latest_run


@dataclass(frozen=True)
class EvaluatorRefs:
    upload: LocalArtifactUpload
    inspect: gr.Button
    result: gr.HTML


def layout() -> EvaluatorRefs:
    with gr.Accordion("Evaluator report", open=False, elem_id="evaluator-report-panel"):
        gr.Markdown("Open a saved SWE-bench report to inspect its verdict and look for an exact recorded result.")
        upload = LocalArtifactUpload(label="SWE-bench report JSON", type="filepath", file_types=[".json"],
                                     interactive=False, elem_id="evaluator-report-file")
        inspect = gr.Button("Inspect evaluator report", size="sm", interactive=False, elem_id="evaluator-report-inspect")
        result = gr.HTML("", elem_id="evaluator-report-result")
    return EvaluatorRefs(upload, inspect, result)


def load_slots(refs: EvaluatorRefs) -> dict:
    return {"evaluator_report_" + key: getattr(refs, key) for key in EvaluatorRefs.__dataclass_fields__}


def pack_load(enabled: bool) -> dict:
    return {"evaluator_report_upload": gr.update(value=None, interactive=enabled),
            "evaluator_report_inspect": gr.update(interactive=enabled), "evaluator_report_result": ""}


def _upload_bytes(value: Any) -> bytes:
    if not isinstance(value, (str, Path)):
        raise ValueError("report_upload_required")
    path = Path(value)
    resolved = path.resolve()
    if (path.is_symlink() or resolved.suffix.casefold() != ".json"
            or not resolved.is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
        raise ValueError("report_upload_invalid")
    return _load_local_bytes(resolved, max_bytes=MAX_EVALUATOR_REPORT_BYTES)


def _link(position: int) -> str:
    return f"<a href='#tv-position-{position}'>" + text("Open Workflow position {position}", position=position) + "</a>"


def _literal(value: str) -> str:
    return "<code>" + escape(value) + "</code>"


def _test_preview(partition: dict[str, Any]) -> str:
    parts = []
    for key, label in (("failure", "Failed tests"), ("success", "Passed tests")):
        count = partition[key + "_count"]
        if not count:
            continue
        values = partition[key][:8]
        parts.append("<h5>" + text(label) + "</h5><ul>"
                     + "".join("<li>" + _literal(value) + "</li>" for value in values) + "</ul>")
        if count > len(values):
            parts.append("<p>" + text("Showing {shown} of {total} tests.", shown=len(values), total=count) + "</p>")
    return "".join(parts)


_STATUSES = {
    "resolved": "Evaluator reported resolved",
    "unresolved": "Evaluator reported unresolved",
    "infrastructure_failure": "Evaluator reported an infrastructure failure",
    "missing_prediction": "Evaluator report has no prediction",
    "patch_not_applied": "Evaluator report did not establish patch application",
}
_BINDING_REASONS = {
    "verification_coverage_truncated": "The recording has more verification attempts than this inspection can cover.",
    "ambiguous_recorded_receipt": "The same report was referenced by more than one recorded result.",
    "recorded_instance_mismatch": "The recorded benchmark instance differs from the report.",
    "request_ownership_unavailable": "The recording could not assign the call and result to one request.",
    "exact_result_reference_unavailable": "Exact recorded verification positions are unavailable.",
    "source_snapshot_unavailable": "The loaded recording could not be identified exactly.",
}


def _render(data: dict[str, Any]) -> str:
    report, binding = data["report"], data["binding"]
    status = report["status"]
    label = (_STATUSES["resolved" if report["reported_resolved"] else "unresolved"]
             if status == "summary_only" else _STATUSES[status])
    pieces = ["<h4>" + text(label) + "</h4>", "<p>" + text("Benchmark instance") + " · "
              + _literal(report["instance_id"]) + "</p>"]
    if status == "summary_only":
        pieces.append("<p>" + text("This report contains a summary verdict without per-test results.") + "</p>")
    if report["tests"]["status"] == "reported":
        pieces.append("<ul>")
        for partition in report["tests"]["partitions"]:
            group = text("Previously failing tests" if partition["kind"] == "FAIL_TO_PASS" else "Previously passing tests")
            counts = text("{passed} passed · {failed} failed", passed=partition["success_count"], failed=partition["failure_count"])
            summary = group + " · " + counts
            preview = _test_preview(partition)
            pieces.append("<li>" + ("<details><summary>" + summary + "</summary>" + preview + "</details>"
                                    if preview else summary) + "</li>")
        pieces.append("</ul>")
    pieces.append("<p>" + text("Report origin is unverified.") + "</p>")
    if binding["status"] != "linked":
        reason = _BINDING_REASONS.get(binding["reason"], "No exact evaluator report receipt was found in this recording.")
        pieces.append("<p role='status'>" + text(reason) + "</p>")
        return "".join(pieces)

    state, attempt, task = binding["evaluated_state"], binding["verification"], binding["task"]
    pieces.append("<h4>" + text("Linked to a recorded evaluator result") + "</h4>")
    pieces.append("<p>" + text("Recorded task request") + " · " + _link(task["prompt_position"]) + "</p>")
    pieces.append("<p>" + text("Verification call") + " · " + _link(attempt["call_position"]) + " · "
                  + text("Recorded result") + " · " + _link(attempt["result_position"]) + "</p>")
    for label, key in (("Recorded repository", "repository_id"), ("Benchmark base revision", "base_revision"),
                       ("Evaluated patch SHA-256", "patch_sha256")):
        pieces.append("<p>" + text(label) + " · " + _literal(state[key]) + "</p>")
    if attempt["process"]["exit_code"] is not None:
        pieces.append("<p>" + text("Recorded process exit code {code}", code=attempt["process"]["exit_code"]) + "</p>")
    return "".join(pieces)


def bind(refs: EvaluatorRefs, shared: SharedState) -> None:
    def inspect_evaluator_report(run, value, request: gr.Request):
        session = getattr(request, "session_hash", None)
        if run is None or not is_latest_run(session, run):
            return gr.skip()
        try:
            result = _render(link_swebench_report(run, _upload_bytes(value)))
        except (OSError, ValueError):
            result = "<p role='status'>" + text("Choose a supported local SWE-bench report JSON file.") + "</p>"
        return result if is_latest_run(session, run) else gr.skip()

    refs.inspect.click(inspect_evaluator_report, [shared.state_run, refs.upload], refs.result, api_name=False,
                       concurrency_id="evaluator-report", trigger_mode="always_last", show_progress="minimal")
    refs.upload.change(lambda: "", outputs=refs.result, api_name=False,
                       concurrency_id="evaluator-report", show_progress="hidden")
