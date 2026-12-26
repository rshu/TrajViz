"""Comparison tab: N-run scorecard and pairwise Converge report."""

from __future__ import annotations

import os
from dataclasses import dataclass

import gradio as gr
import plotly.graph_objects as go

from ...api import FORMATS, load
from ...errors import LoadError
from ...i18n import text as ui_text

from ..charts import build_run_group_agent_timeline
from ..comparison import run_comparison
from ..run_group import (
    LoadedRun,
    build_run_group_behavior_html,
    build_run_group_scorecard,
    build_run_group_scorecard_html,
    load_run,
    loaded_run,
    normalize_run_paths,
)
from .local_artifact_upload import LocalArtifactUpload
from .shared import SharedState, format_choices, safe_callback
from .upload import UploadRefs

_CMP_STATUS_PLACEHOLDER = (
    "<div class='tv-info-strip'>"
    f"{ui_text('Run group uses the Overview trajectory as the baseline when one is loaded.')}"
    " · "
    f"{ui_text('Pairwise comparison uses the Overview trajectory as the compared trajectory and the upload as the reference.')}"
    "</div>"
)
_RG_SCORECARD_PLACEHOLDER = (
    "<div style='padding:12px 14px;color:var(--ov-muted);text-align:center;font-size:13px;'>"
    f"{ui_text('Add at least one run alongside the Overview baseline, or upload at least two runs. Then click Build scorecard.')}</div>"
)


def _empty_cmp_fig(height: int) -> go.Figure:
    """Blank placeholder figure — a Plot output keeps its last figure otherwise."""
    fig = go.Figure()
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _reset_comparison():
    """Clear every panel derived from the Overview trajectory, on load.

    Comparison is outside the load packer (`load.LOAD_UNITS`), so nothing else
    clears it: without this, a scorecard captioned with the previous run's
    filename and a "Comparison complete." status sit beside the new run's
    Overview metrics. Same precedent as `attribution_tab._clear_attribution`.

    The uploaded comparison/reference runs are deliberately kept — they are the
    other side of the comparison and stay valid when only the baseline changes.
    """
    return (
        _CMP_STATUS_PLACEHOLDER,
        _RG_SCORECARD_PLACEHOLDER,
        gr.update(value=_empty_cmp_fig(200), visible=False),
        "",
        "",
        gr.update(value=None, visible=False),
        gr.update(value=None, visible=False),
    )


@dataclass
class ComparisonRefs:
    cmp_status_html: gr.HTML
    rg_format_selector: gr.Dropdown
    rg_file_upload: gr.File
    rg_run_btn: gr.Button
    rg_scorecard_html: gr.HTML
    rg_agent_timeline_chart: gr.Plot
    rg_behavior_html: gr.HTML
    cmp_format_selector: gr.Dropdown
    cmp_file_upload: gr.File
    cmp_anchor_upload: gr.File
    cmp_ref_labels_upload: gr.File
    cmp_run_btn: gr.Button
    cmp_report_html: gr.HTML
    cmp_phase_count_chart: gr.Plot
    cmp_phase_duration_chart: gr.Plot
    cmp_session_selector: gr.Dropdown


def layout() -> ComparisonRefs:
    with gr.TabItem("Comparison"):
        cmp_status_html = gr.HTML(_CMP_STATUS_PLACEHOLDER)
        with gr.Accordion("Run group (N trajectories)", open=True, elem_classes=["per-message-acc"]):
            gr.Markdown(
                "_Upload runs of the same task. If a trajectory is loaded in **Overview**, it is the **baseline**. "
                "Otherwise, the first successfully loaded upload is the baseline._",
            )
            with gr.Row(equal_height=False):
                rg_format_selector = gr.Dropdown(
                    label="Format hint",
                    choices=format_choices(),
                    value="",
                    interactive=True,
                    scale=1,
                    min_width=155,
                )
                rg_file_upload = LocalArtifactUpload(
                    label="Comparison runs (.json / .jsonl / .zstd / .zip) — select one or more",
                    file_types=[".json", ".jsonl", ".zstd", ".zip"],
                    file_count="multiple",
                    height=134,
                    scale=3,
                )
            with gr.Row(equal_height=False):
                rg_run_btn = gr.Button(
                    "Build scorecard",
                    variant="primary",
                    size="sm",
                    scale=0,
                    min_width=140,
                )
            rg_scorecard_html = gr.HTML(_RG_SCORECARD_PLACEHOLDER)
            rg_agent_timeline_chart = gr.Plot(
                show_label=False,
                label="Agent timeline (by run)",
                visible=False,
            )
            rg_behavior_html = gr.HTML("")
        with gr.Accordion("Pairwise comparison", open=False, elem_classes=["per-message-acc"]):
            with gr.Row(equal_height=False):
                cmp_format_selector = gr.Dropdown(
                    label="Format",
                    choices=format_choices(),
                    value="",
                    interactive=True,
                    scale=1,
                    min_width=155,
                )
                cmp_file_upload = LocalArtifactUpload(
                    label="Reference Trajectory (.json / .jsonl / .zstd / .zip)",
                    file_types=[".json", ".jsonl", ".zstd", ".zip"],
                    height=134,
                    scale=2,
                )
                cmp_anchor_upload = LocalArtifactUpload(
                    label="Anchor Patch (optional, .patch/.diff)",
                    file_types=[".patch", ".diff"],
                    height=134,
                    scale=1,
                )
            cmp_session_selector = gr.Dropdown(label="Reference captured session", choices=[], value=None,
                                               visible=False, interactive=True)
            with gr.Row(equal_height=True):
                cmp_ref_labels_upload = LocalArtifactUpload(
                    label="Reference Labels (optional, *_labeled.json)",
                    file_types=[".json"],
                    scale=4,
                )
            with gr.Row(equal_height=False):
                gr.Markdown(
                    "_Upload the **reference** trajectory. The **compared** trajectory comes from Overview. "
                    "To compare phases, load labels for the Overview trajectory and upload the reference labels._",
                )
                cmp_run_btn = gr.Button(
                    "Run Comparison",
                    variant="primary",
                    size="sm",
                    scale=1,
                    min_width=140,
                )
            cmp_report_html = gr.HTML("")
            with gr.Row(equal_height=True):
                cmp_phase_count_chart = gr.Plot(
                    show_label=False, label="Step Count by Phase — Reference vs Compared", visible=False,
                )
                cmp_phase_duration_chart = gr.Plot(
                    show_label=False, label="Duration by Phase — Reference vs Compared", visible=False,
                )
    return ComparisonRefs(
        cmp_status_html=cmp_status_html,
        rg_format_selector=rg_format_selector,
        rg_file_upload=rg_file_upload,
        rg_run_btn=rg_run_btn,
        rg_scorecard_html=rg_scorecard_html,
        rg_agent_timeline_chart=rg_agent_timeline_chart,
        rg_behavior_html=rg_behavior_html,
        cmp_format_selector=cmp_format_selector,
        cmp_file_upload=cmp_file_upload,
        cmp_anchor_upload=cmp_anchor_upload,
        cmp_ref_labels_upload=cmp_ref_labels_upload,
        cmp_run_btn=cmp_run_btn,
        cmp_report_html=cmp_report_html,
        cmp_phase_count_chart=cmp_phase_count_chart,
        cmp_phase_duration_chart=cmp_phase_duration_chart,
        cmp_session_selector=cmp_session_selector,
    )


def bind(refs: ComparisonRefs, shared: SharedState, upload: UploadRefs, *, load_events: tuple) -> None:
    @safe_callback("Run group scorecard")
    def on_run_group_scorecard(files, format_hint, dark, overview_run):
        """Build an N-run scorecard; Overview trajectory is the baseline."""
        empty_fig = _empty_cmp_fig(200)
        paths = normalize_run_paths(files)
        hint = format_hint or None
        result = build_run_group_scorecard(
            [load_run(path, hint) for path in paths],
            baseline_raw=loaded_run(overview_run) if overview_run is not None and overview_run.steps else None,
        )
        scorecard = build_run_group_scorecard_html(
            result,
            include_behavior=False,
        )
        timeline_runs = result.get("timeline_runs") or []
        if result.get("ok") and timeline_runs:
            fig = build_run_group_agent_timeline(
                timeline_runs,
                dark=bool(dark),
            )
            chart_update = gr.update(value=fig, visible=True)
        else:
            chart_update = gr.update(value=empty_fig, visible=False)
        behavior = build_run_group_behavior_html(result) if result.get("ok") else ""
        return scorecard, chart_update, behavior

    refs.rg_run_btn.click(
        fn=on_run_group_scorecard,
        inputs=[refs.rg_file_upload, refs.rg_format_selector, shared.state_dark, shared.state_run],
        outputs=[refs.rg_scorecard_html, refs.rg_agent_timeline_chart, refs.rg_behavior_html],
    )

    def inspect_reference_sessions(file, hint):
        from .load import _inspect_sessions
        if hint not in {None, "", "otlp"}:
            return gr.update(choices=[], value=None, visible=False)
        return _inspect_sessions(file)

    for trigger in (refs.cmp_file_upload.change, refs.cmp_format_selector.change):
        trigger(fn=inspect_reference_sessions, inputs=[refs.cmp_file_upload, refs.cmp_format_selector],
                outputs=refs.cmp_session_selector)

    def on_run_comparison(ref_file, anchor_file, ref_format, ref_labels_file, cmp_labels_file, overview_run, dark,
                          ref_session=None):
        phase_count_chart = gr.update(value=None, visible=False)
        phase_duration_chart = gr.update(value=None, visible=False)

        if overview_run is None or not overview_run.steps:
            return (
                "<div style='color:var(--ov-warn);padding:1em;text-align:center;'>"
                f"{ui_text('Load a trajectory in the Overview tab first — it will be the compared trajectory.')}</div>",
                phase_count_chart,
                phase_duration_chart,
                "<div style='padding:2em;color:var(--ov-muted);text-align:center;'>"
                f"{ui_text('Load a trajectory in the Overview tab first.')}</div>",
            )

        if ref_file is None:
            return (
                "<div style='color:var(--ov-warn);padding:1em;text-align:center;'>"
                f"{ui_text('Upload a reference trajectory first.')}</div>",
                phase_count_chart,
                phase_duration_chart,
                "<div style='padding:2em;color:var(--ov-muted);text-align:center;'>"
                f"{ui_text('Upload a reference trajectory.')}</div>",
            )

        ref_path = ref_file if isinstance(ref_file, str) else ref_file.name
        anchor_path = None
        if anchor_file is not None:
            anchor_path = anchor_file if isinstance(anchor_file, str) else anchor_file.name

        hint = (ref_format or None) if ref_session or ref_format in FORMATS else None
        reference_run = None
        try:
            reference_run = load(ref_path, format=hint, session_id=ref_session or None)
            reference = loaded_run(reference_run)
        except LoadError as exc:
            reference = LoadedRun(ref_path, {"_error": str(exc)})
        compared = loaded_run(overview_run)

        result = run_comparison(
            ref_raw=reference.raw,
            cmp_raw=compared.raw,
            anchor_path=anchor_path,
            token_rate=50.0,
            fuzzy=False,
            dark=bool(dark),
            ref_steps=reference.steps,
            cmp_steps=compared.steps,
            ref_path=reference.path,
            cmp_path=compared.path,
            ref_format=reference.format,
            cmp_format=compared.format,
            ref_tokens_estimated=reference.tokens_estimated,
            cmp_tokens_estimated=compared.tokens_estimated,
        )

        ref_labels_path = (
            ref_labels_file
            if isinstance(ref_labels_file, str)
            else (ref_labels_file.name if ref_labels_file else None)
        )
        cmp_labels_path = (
            cmp_labels_file
            if isinstance(cmp_labels_file, str)
            else (cmp_labels_file.name if cmp_labels_file else None)
        )
        label_notice = ""
        if reference_run is not None and ref_labels_path and cmp_labels_path:
            try:
                from ..charts import (
                    build_phase_count_comparison_chart,
                    build_phase_duration_comparison_chart,
                )
                from ..labels import aggregate_labels, load_labeled_json

                from ..presenters.label_ui import validate_labels_for_run

                ref_labels = load_labeled_json(ref_labels_path)
                cmp_labels = load_labeled_json(cmp_labels_path)
                validate_labels_for_run(ref_labels, reference_run)
                validate_labels_for_run(cmp_labels, overview_run)
                # Uploaded sidecars: use the runs already loaded here, never a
                # ``trajectory_file`` path a sidecar names on this server.
                ref_agg = aggregate_labels(ref_labels, trajectory=reference_run)
                cmp_agg = aggregate_labels(cmp_labels, trajectory=overview_run)
                ref_label_name = os.path.basename(ref_path) if ref_path else "reference"
                cmp_label_name = os.path.basename(compared.path) or "compared"
                phase_count_fig = build_phase_count_comparison_chart(
                    ref_agg["phase_counts"],
                    cmp_agg["phase_counts"],
                    ref_label=ref_label_name,
                    cmp_label=cmp_label_name,
                    dark=bool(dark),
                )
                phase_duration_fig = build_phase_duration_comparison_chart(
                    ref_agg["phase_durations"],
                    cmp_agg["phase_durations"],
                    ref_label=ref_label_name,
                    cmp_label=cmp_label_name,
                    dark=bool(dark),
                )
                phase_count_chart = gr.update(value=phase_count_fig, visible=bool(phase_count_fig.data))
                phase_duration_chart = gr.update(value=phase_duration_fig, visible=bool(phase_duration_fig.data))
            except Exception as exc:
                import logging

                logging.getLogger(__name__).debug("Phase comparison chart build failed: %s", exc)
                label_notice = ("<div style='color:var(--ov-warn);padding:0.5em;'>"
                                f"{ui_text('Label comparison unavailable: the sidecars could not be aligned with these trajectories.')}</div>")

        if result.get("ok", True):
            status = f"<div style='color:var(--ov-success);padding:0.5em;font-size:13px;'>{ui_text('Comparison complete.')}</div>"
        elif result.get("unavailable") == "transcript_alignment":
            status = (
                "<div style='color:var(--ov-warn);padding:0.5em;font-size:13px;'>"
                f"{ui_text('Transcript alignment unavailable; observed metrics remain available in Overview and Run group.')}</div>"
            )
        else:
            status = (
                "<div style='color:var(--ov-warn);padding:0.5em;font-size:13px;'>"
                f"{ui_text('Comparison failed — see the report panel for details.')}</div>"
            )

        return (result["report_html"], phase_count_chart, phase_duration_chart, status + label_notice)

    refs.cmp_run_btn.click(
        fn=on_run_comparison,
        inputs=[
            refs.cmp_file_upload,
            refs.cmp_anchor_upload,
            refs.cmp_format_selector,
            refs.cmp_ref_labels_upload,
            upload.label_file_upload,
            shared.state_run,
            shared.state_dark,
            refs.cmp_session_selector,
        ],
        outputs=[refs.cmp_report_html, refs.cmp_phase_count_chart, refs.cmp_phase_duration_chart, refs.cmp_status_html],
    )

    for event in load_events:
        event.success(fn=_reset_comparison, outputs=[refs.cmp_status_html, refs.rg_scorecard_html,
            refs.rg_agent_timeline_chart, refs.rg_behavior_html, refs.cmp_report_html,
            refs.cmp_phase_count_chart, refs.cmp_phase_duration_chart], api_name=False)
