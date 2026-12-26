"""Overview tab: performance through labels, plus pressure-agent and label callbacks."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass

import gradio as gr
import plotly.graph_objects as go

from ...i18n import paired_text, text
from ..charts import build_context_pressure_chart, build_execution_gantt_chart
from ..charts.gantt import GANTT_AXIS_SKIP_IDLE, GANTT_AXIS_WALLCLOCK
from ..context_usage import (
    DEFAULT_CONTEXT_WINDOW_LIMIT,
    PRESSURE_ALL_AGENTS,
    SNAPSHOT_CURRENT,
    context_pressure_series,
    parse_usage_snapshot,
    usage_snapshot_choices,
)
from ..formatting import format_context_pressure_html
from ..issue_export import write_issues_agent_export
from ..labels import load_labeled_json
from ..presenters.label_ui import build_label_ui_payload_from_data
from ..presenters.issues import (
    build_overview_issues_html,
    overview_issue_from_payload,
    overview_issues_payload,
    prepare_overview_issues,
)
from ..presenters.overview import (
    build_chart_outputs,
    build_diagnostics_outputs,
    build_overview_outputs,
    build_token_summary_html,
    empty_plotly_fig,
    render_section_guide,
)
from ..token_explain import build_token_step_panel_html
from ..issue_judge import JUDGE_ISSUE_CAP, iter_judge_overview_issues
from ..llm_config import request_reply_language, resolve_session_settings
from ..session import LoadedSession, session_from_run
from . import charges_panel, label_review_panel, recommendation_panel, usage_latency_panel, workflow_diagnostics_panel
from .shared import SharedState, is_latest_run, safe_callback
from .upload import (
    UploadRefs,
    _TEMP_ISSUES_EXPORT_PREFIX,
    _export_off,
    stage_gradio_download,
)

logger = logging.getLogger(__name__)


@dataclass
class OverviewRefs:
    empty_state_html: gr.HTML
    loaded_body: gr.Column
    session_detail_html: gr.HTML
    overview_kpi_html: gr.HTML
    overview_section: gr.Radio
    performance_section: gr.Column
    usage_latency: usage_latency_panel.UsageLatencyRefs
    context_section: gr.Column
    tools_section: gr.Column
    agents_section: gr.Column
    diagnostics_section: gr.Column
    workflow_observations: workflow_diagnostics_panel.WorkflowDiagnosticsRefs
    recommendations: recommendation_panel.RecommendationRefs
    deep_dive_section: gr.Column
    labels_section: gr.Column
    issues_html: gr.HTML
    suggest_fixes_btn: gr.Button
    export_issues_btn: gr.DownloadButton
    metrics_md: gr.Markdown
    token_chart: gr.Plot
    token_summary_html: gr.HTML
    token_step_html: gr.HTML
    duration_chart: gr.Plot
    gantt_chart: gr.Plot
    gantt_axis_mode: gr.Radio
    behavior_md: gr.Markdown
    tool_chart: gr.Plot
    tool_duration_chart: gr.Plot
    skill_chart: gr.Plot
    tool_outcome_chart: gr.Plot
    agent_summary_html: gr.HTML
    agent_token_chart: gr.Plot
    agent_swimlane_chart: gr.Plot
    diag_summary_html: gr.HTML
    diag_file_chart: gr.Plot
    diag_pressure_html: gr.HTML
    diag_pressure_agent: gr.Dropdown
    diag_window_limit: gr.Number
    diag_usage_snapshot: gr.Dropdown
    diag_pressure_chart: gr.Plot
    diag_rootcause_html: gr.HTML
    plan_timeline_chart: gr.Plot
    hotspots_md: gr.Markdown
    per_message_md: gr.Markdown
    label_status_html: gr.HTML
    label_charts_row1: gr.Row
    label_phase_count_chart: gr.Plot
    label_action_count_chart: gr.Plot
    label_charts_row2: gr.Row
    label_phase_dur_chart: gr.Plot
    label_action_dur_chart: gr.Plot
    label_timeline_row: gr.Row
    label_timeline_chart: gr.Plot
    label_review: label_review_panel.LabelReviewRefs


# Nav label -> the `OverviewRefs` field holding that section's Column, in nav
# order. One structure, because `show_overview_section` zips the names against
# the Columns purely by position: as two parallel lists, reordering a Column or
# inserting a section silently showed the wrong panel.
OVERVIEW_SECTIONS: tuple[tuple[str, str], ...] = (
    ("Summary", "performance_section"),
    ("Tools", "tools_section"),
    ("Agents", "agents_section"),
    ("Context Utilization", "context_section"),
    ("Diagnostics", "diagnostics_section"),
    ("Deep Dive", "deep_dive_section"),
    ("Labels", "labels_section"),
)

OVERVIEW_SECTION_NAMES = [name for name, _ in OVERVIEW_SECTIONS]


def _panel_id(field: str) -> str:
    return "overview-" + field.replace("_", "-")


# Gradio 6.14 can mount the selected Column but leave its wrapper hidden.
# Keep Gradio's on-demand mount, and follow the native radio for display.
CSS = (
    ".overview-content-layout:has(.overview-section-radio input:checked) "
    ".overview-section-content > .overview-section-pane { display: none !important; }\n"
) + "\n".join(
    f'.overview-content-layout:has(.overview-section-radio input[value={json.dumps(name)}]:checked) '
    f'#{_panel_id(field)} {{ display: flex !important; }}'
    for name, field in OVERVIEW_SECTIONS
) + """
#overview-labels-section:has(.overview-labels-ready) .overview-label-chart-row {
    display: flex !important;
}
#overview-labels-section:not(:has(.overview-labels-ready)) .overview-label-chart-row {
    display: none !important;
}
"""

_LABEL_UPLOAD_HINT = (
    "<div style='padding:1em;color:var(--ov-muted);text-align:center;'>"
    + text("Upload a {filename} file to view label distributions and timeline.", filename="*_labeled.json")
    + "</div>"
)


_OVERVIEW_EMPTY_HTML = (
    "<div class='tv-empty-hero'>"
    "<div class='tv-empty-kicker'>"
    + paired_text("Ready to inspect", "准备开始分析")
    + "</div>"
    "<h2 class='tv-empty-title'>"
    + paired_text("Drop an agent trajectory above to explore the run", "在上方拖入智能体轨迹文件即可开始分析")
    + "</h2>"
    "<p class='tv-empty-sub'>"
    + paired_text(
        "TrajViz analyzes coding-agent runs locally: ranked issues, token and cache efficiency, "
        "tool reliability, subagent delegation, step-by-step Workflow, and Prompt Evolution.",
        "TrajViz 在本地分析编程智能体运行轨迹：问题排序、Token 与缓存效率、工具可靠性、子智能体委派、逐步工作流和提示词演化。",
    )
    + "</p>"
    "<div class='tv-empty-grid'>"
    "<div class='tv-empty-feature'>"
    "<div class='tv-empty-feature-title'>" + paired_text("Health & Issues", "健康度与问题定位") + "</div>"
    "<div class='tv-empty-feature-desc'>" + paired_text("One-glance KPIs, failure patterns, bottlenecks, and clickable step links.", "一览核心指标、失败模式、耗时瓶颈与可跳转的步骤链接。") + "</div>"
    "</div>"
    "<div class='tv-empty-feature'>"
    "<div class='tv-empty-feature-title'>" + paired_text("Step-by-Step Workflow", "逐步工作流回溯") + "</div>"
    "<div class='tv-empty-feature-desc'>" + paired_text("Filter by role, tools, errors, reasoning, or agent with a live detail inspector.", "按角色、工具、错误、推理或智能体筛选，并同步查看步骤详情。") + "</div>"
    "</div>"
    "<div class='tv-empty-feature'>"
    "<div class='tv-empty-feature-title'>" + paired_text("Deep Diagnostics", "深度诊断与对比") + "</div>"
    "<div class='tv-empty-feature-desc'>" + paired_text("Context pressure, task breakdown, AWE inspection, prompt diffs, and run comparisons.", "上下文压力、任务拆分、AWE 检查、提示词演化与多轮运行对比。") + "</div>"
    "</div>"
    "</div>"
    "<div class='tv-empty-formats'>"
    "<span class='tv-empty-formats-label'>" + paired_text("Supported formats:", "支持格式：") + "</span>"
    "<span class='tv-format-pill'>Claude Code</span>"
    "<span class='tv-format-pill'>Codex</span>"
    "<span class='tv-format-pill'>OpenCode</span>"
    "<span class='tv-format-pill'>DeepSeek Harness</span>"
    "<span class='tv-format-pill'>OTLP / ATIF</span>"
    "<span class='tv-format-pill'>.json · .jsonl · .zstd · .zip</span>"
    "</div>"
    "</div>"
)


def _resolve_overview_sections(refs: OverviewRefs) -> tuple[gr.Column, ...]:
    """The Columns named by `OVERVIEW_SECTIONS`, in nav order.

    A missing field or two names resolving to the same Column would show the
    wrong panel (or fail as an opaque Gradio output-count error), so fail here
    with the mapping that is wrong.
    """
    missing = [attr for _, attr in OVERVIEW_SECTIONS if not hasattr(refs, attr)]
    if missing:
        raise ValueError(f"OVERVIEW_SECTIONS names fields OverviewRefs does not have: {missing}")
    sections = tuple(getattr(refs, attr) for _, attr in OVERVIEW_SECTIONS)
    if len({id(section) for section in sections}) != len(OVERVIEW_SECTIONS):
        raise ValueError("OVERVIEW_SECTIONS maps two nav names onto the same Column")
    return sections


def _section_column(field: str, *, visible: bool = False) -> gr.Column:
    return gr.Column(visible=visible, elem_id=_panel_id(field), elem_classes=["overview-section-pane"])


def layout(overview_kpi_html: gr.HTML) -> OverviewRefs:
    with gr.TabItem("Overview"):
        empty_state_html = gr.HTML(_OVERVIEW_EMPTY_HTML, visible=True, elem_id="overview-empty-state")
        with gr.Column(visible=False, elem_id="overview-loaded-body") as loaded_body:
            # Debug hero: Issues first; KPI strip lives above the main Tabs.
            issues_html = gr.HTML("")
            # Judging sends trajectory excerpts (prompts, commands, file paths,
            # tool output) to the configured LLM endpoint on this explicit action.
            with gr.Row(elem_classes=["overview-actions-row"]):
                suggest_fixes_btn = gr.Button(
                    "Suggest fixes with LLM (sends trajectory excerpts to the configured provider)",
                    size="sm",
                    variant="secondary",
                    scale=0,
                )
                export_issues_btn = gr.DownloadButton(
                    label="Export issues into JSON",
                    variant="secondary",
                    size="sm",
                    interactive=False,
                    scale=0,
                    min_width=160,
                )
            session_detail_html = gr.HTML("")

            overview_section_names = OVERVIEW_SECTION_NAMES
            with gr.Row(elem_classes=["overview-content-layout"]):
                with gr.Column(scale=0, min_width=160, elem_classes=["overview-section-nav"]):
                    gr.HTML("<div class='overview-nav-title'>Contents</div>")
                    overview_section = gr.Radio(
                        label="Overview sections",
                        choices=overview_section_names,
                        value="Summary",
                        show_label=False,
                        container=False,
                        elem_classes=["overview-section-radio"],
                    )

                with gr.Column(scale=1, min_width=0, elem_classes=["overview-section-content"]):
                    with _section_column("performance_section", visible=True) as performance_section:
                        gr.HTML(render_section_guide("performance_section"))
                        usage_latency = usage_latency_panel.layout()
                        token_summary_html = gr.HTML(
                            "",
                            elem_classes=["token-summary-wrap"],
                        )
                        with gr.Row(equal_height=True):
                            token_chart = gr.Plot(
                                show_label=False,
                                label="Token Usage",
                                elem_id="token-chart",
                            )
                            duration_chart = gr.Plot(
                                show_label=False,
                                label="Step Duration",
                                elem_id="duration-chart",
                            )
                        token_step_html = gr.HTML(
                            build_token_step_panel_html([]),
                            elem_classes=["token-step-explain"],
                        )
                        with gr.Row(equal_height=True):
                            gantt_chart = gr.Plot(
                                show_label=False,
                                label="Execution Timeline",
                                elem_id="gantt-chart",
                            )
                        gantt_axis_mode = gr.Radio(
                            label="Timeline axis",
                            choices=[
                                ("Compress idle gaps (default)", GANTT_AXIS_SKIP_IDLE),
                                ("True wall-clock", GANTT_AXIS_WALLCLOCK),
                            ],
                            value=GANTT_AXIS_SKIP_IDLE,
                            interactive=True,
                        )

                    with _section_column("context_section") as context_section:
                        gr.HTML(render_section_guide("context_section"))
                        with gr.Row():
                            diag_pressure_agent = gr.Dropdown(
                                label="Agent",
                                choices=[("All agents", PRESSURE_ALL_AGENTS)],
                                value=PRESSURE_ALL_AGENTS,
                                visible=False,
                                interactive=True,
                                scale=2,
                            )
                            diag_usage_snapshot = gr.Dropdown(
                                label="Window snapshot",
                                choices=[("Current window", SNAPSHOT_CURRENT)],
                                value=SNAPSHOT_CURRENT,
                                visible=False,
                                interactive=True,
                                scale=2,
                            )
                            diag_window_limit = gr.Number(
                                label="Window limit (tokens)",
                                info=f"Optional override. Empty uses detected capacity or a disclosed {DEFAULT_CONTEXT_WINDOW_LIMIT:,}-token assumption.",
                                value=None,
                                precision=0,
                                minimum=1,
                                step=1000,
                                interactive=True,
                                scale=1,
                            )
                        diag_pressure_html = gr.HTML("")
                        diag_pressure_chart = gr.Plot(
                            show_label=False,
                            label="Context Window Pressure",
                        )

                    with _section_column("tools_section") as tools_section:
                        gr.HTML(render_section_guide("tools_section"))
                        behavior_md = gr.Markdown("", elem_classes=["tv-owned-markdown"])
                        with gr.Row(equal_height=True):
                            tool_chart = gr.Plot(show_label=False, label="Tool Call Frequency")
                            tool_duration_chart = gr.Plot(
                                show_label=False,
                                label="Tool Call Duration",
                                elem_id="tool-duration-chart",
                            )
                        with gr.Row(equal_height=True):
                            tool_outcome_chart = gr.Plot(
                                show_label=False,
                                label="Tool Outcome Timeline",
                                elem_id="tool-outcome-chart",
                            )
                        with gr.Row(equal_height=True):
                            skill_chart = gr.Plot(show_label=False, label="Skill Calls by Agent")
                            gr.Column(scale=1)

                    with _section_column("agents_section") as agents_section:
                        gr.HTML(render_section_guide("agents_section"))
                        agent_summary_html = gr.HTML("")
                        with gr.Row(equal_height=True):
                            agent_swimlane_chart = gr.Plot(
                                show_label=False,
                                label="Agent Swimlane",
                                elem_id="agent-swimlane-chart",
                            )
                        with gr.Row(equal_height=True):
                            agent_token_chart = gr.Plot(show_label=False, label="Token Breakdown by Agent")
                            gr.Column(scale=1)

                    with _section_column("diagnostics_section") as diagnostics_section:
                        gr.HTML(render_section_guide("diagnostics_section"))
                        workflow_observations = workflow_diagnostics_panel.layout()
                        recommendations = recommendation_panel.layout()
                        diag_summary_html = gr.HTML("")
                        diag_file_chart = gr.Plot(
                            show_label=False,
                            label="File Interaction Timeline",
                            elem_id="diag-file-chart",
                            elem_classes=["resizable-chart"],
                        )
                        diag_rootcause_html = gr.HTML("")
                        plan_timeline_chart = gr.Plot(show_label=False, label="Plan Progress Timeline", visible=False)

                    with _section_column("deep_dive_section") as deep_dive_section:
                        gr.HTML(render_section_guide("deep_dive_section"))
                        metrics_md = gr.Markdown("", elem_classes=["tv-owned-markdown"])
                        hotspots_md = gr.Markdown("", elem_classes=["diagnostics-data-table", "tv-hotspot-prose"])
                        per_message_md = gr.Markdown("", elem_classes=["diagnostics-data-table"])

                    with _section_column("labels_section") as labels_section:
                        gr.HTML(render_section_guide("labels_section"))
                        label_status_html = gr.HTML(_LABEL_UPLOAD_HINT)
                        label_review = label_review_panel.layout()
                        with gr.Row(
                            equal_height=True,
                            visible=False,
                            elem_classes=["overview-label-chart-row"],
                        ) as label_charts_row1:
                            label_phase_count_chart = gr.Plot(show_label=False, label="Phase Count Distribution")
                            label_action_count_chart = gr.Plot(show_label=False, label="Action Count Distribution")
                        with gr.Row(
                            equal_height=True,
                            visible=False,
                            elem_classes=["overview-label-chart-row"],
                        ) as label_charts_row2:
                            label_phase_dur_chart = gr.Plot(show_label=False, label="Phase Duration Distribution")
                            label_action_dur_chart = gr.Plot(show_label=False, label="Action Duration Distribution")
                        with gr.Row(
                            equal_height=True,
                            visible=False,
                            elem_classes=["overview-label-chart-row"],
                        ) as label_timeline_row:
                            label_timeline_chart = gr.Plot(show_label=False, label="Step Timeline")

    return OverviewRefs(
        empty_state_html=empty_state_html,
        loaded_body=loaded_body,
        session_detail_html=session_detail_html,
        overview_kpi_html=overview_kpi_html,
        overview_section=overview_section,
        performance_section=performance_section,
        usage_latency=usage_latency,
        context_section=context_section,
        tools_section=tools_section,
        agents_section=agents_section,
        diagnostics_section=diagnostics_section,
        workflow_observations=workflow_observations,
        recommendations=recommendations,
        deep_dive_section=deep_dive_section,
        labels_section=labels_section,
        issues_html=issues_html,
        suggest_fixes_btn=suggest_fixes_btn,
        export_issues_btn=export_issues_btn,
        metrics_md=metrics_md,
        token_chart=token_chart,
        token_summary_html=token_summary_html,
        token_step_html=token_step_html,
        duration_chart=duration_chart,
        gantt_chart=gantt_chart,
        gantt_axis_mode=gantt_axis_mode,
        behavior_md=behavior_md,
        tool_chart=tool_chart,
        tool_duration_chart=tool_duration_chart,
        skill_chart=skill_chart,
        tool_outcome_chart=tool_outcome_chart,
        agent_summary_html=agent_summary_html,
        agent_token_chart=agent_token_chart,
        agent_swimlane_chart=agent_swimlane_chart,
        diag_summary_html=diag_summary_html,
        diag_file_chart=diag_file_chart,
        diag_pressure_html=diag_pressure_html,
        diag_pressure_agent=diag_pressure_agent,
        diag_window_limit=diag_window_limit,
        diag_usage_snapshot=diag_usage_snapshot,
        diag_pressure_chart=diag_pressure_chart,
        diag_rootcause_html=diag_rootcause_html,
        plan_timeline_chart=plan_timeline_chart,
        hotspots_md=hotspots_md,
        per_message_md=per_message_md,
        label_status_html=label_status_html,
        label_charts_row1=label_charts_row1,
        label_phase_count_chart=label_phase_count_chart,
        label_action_count_chart=label_action_count_chart,
        label_charts_row2=label_charts_row2,
        label_phase_dur_chart=label_phase_dur_chart,
        label_action_dur_chart=label_action_dur_chart,
        label_timeline_row=label_timeline_row,
        label_timeline_chart=label_timeline_chart,
        label_review=label_review,
    )


def load_slots(refs: OverviewRefs) -> dict:
    """Named Gradio components filled by the load packer."""
    return {
        **usage_latency_panel.load_slots(refs.usage_latency),
        **charges_panel.load_slots(refs.usage_latency.charges),
        **workflow_diagnostics_panel.load_slots(refs.workflow_observations),
        **recommendation_panel.load_slots(refs.recommendations),
        "overview_empty_state": refs.empty_state_html,
        "overview_loaded_body": refs.loaded_body,
        "overview_kpi_html": refs.overview_kpi_html,
        "session_detail_html": refs.session_detail_html,
        "issues_html": refs.issues_html,
        "export_issues_btn": refs.export_issues_btn,
        "metrics_md": refs.metrics_md,
        "token_chart": refs.token_chart,
        "token_summary_html": refs.token_summary_html,
        "token_step_html": refs.token_step_html,
        "duration_chart": refs.duration_chart,
        "gantt_chart": refs.gantt_chart,
        "gantt_axis_mode": refs.gantt_axis_mode,
        "behavior_md": refs.behavior_md,
        "tool_chart": refs.tool_chart,
        "tool_duration_chart": refs.tool_duration_chart,
        "skill_chart": refs.skill_chart,
        "tool_outcome_chart": refs.tool_outcome_chart,
        "agent_summary_html": refs.agent_summary_html,
        "agent_token_chart": refs.agent_token_chart,
        "agent_swimlane_chart": refs.agent_swimlane_chart,
        "diag_summary_html": refs.diag_summary_html,
        "diag_pressure_html": refs.diag_pressure_html,
        "diag_pressure_agent": refs.diag_pressure_agent,
        "diag_window_limit": refs.diag_window_limit,
        "diag_usage_snapshot": refs.diag_usage_snapshot,
        "diag_pressure_chart": refs.diag_pressure_chart,
        "diag_file_chart": refs.diag_file_chart,
        "diag_rootcause_html": refs.diag_rootcause_html,
        "plan_timeline_chart": refs.plan_timeline_chart,
        "hotspots_md": refs.hotspots_md,
        "per_message_md": refs.per_message_md,
        "label_status_html": refs.label_status_html,
        "label_charts_row1": refs.label_charts_row1,
        "label_phase_count_chart": refs.label_phase_count_chart,
        "label_action_count_chart": refs.label_action_count_chart,
        "label_charts_row2": refs.label_charts_row2,
        "label_phase_dur_chart": refs.label_phase_dur_chart,
        "label_action_dur_chart": refs.label_action_dur_chart,
        "label_timeline_row": refs.label_timeline_row,
        "label_timeline_chart": refs.label_timeline_chart,
        **{f"label_review_{name}": getattr(refs.label_review, name)
           for name in label_review_panel.LabelReviewRefs.__dataclass_fields__},
    }


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    """Named Overview values for a load (empty when *session* is None)."""
    del banner
    fig = empty_plotly_fig()
    export_off = _export_off()
    evidence_enabled = bool(session and session.run and session.run.steps)
    view_resets = {**usage_latency_panel.pack_load(session), **charges_panel.pack_load(),
                   **workflow_diagnostics_panel.pack_load(enabled=evidence_enabled),
                   **recommendation_panel.pack_load(enabled=evidence_enabled),
                   "label_status_html": _LABEL_UPLOAD_HINT,
                   "label_charts_row1": gr.update(visible=False),
                   "label_phase_count_chart": fig, "label_action_count_chart": fig,
                   "label_charts_row2": gr.update(visible=False),
                   "label_phase_dur_chart": fig, "label_action_dur_chart": fig,
                   "label_timeline_row": gr.update(visible=False), "label_timeline_chart": fig,
                   **{f"label_review_{name}": value for name, value in label_review_panel.pack_load().items()}}
    if session is None:
        return {
            **view_resets,
            "overview_empty_state": gr.update(value=_OVERVIEW_EMPTY_HTML, visible=True),
            "overview_loaded_body": gr.update(visible=False),
            "overview_kpi_html": gr.update(value="", visible=False),
            "session_detail_html": "",
            "issues_html": "",
            "export_issues_btn": export_off,
            "state_overview_issues": [],
            "metrics_md": "",
            "token_chart": fig,
            "token_summary_html": "",
            "token_step_html": build_token_step_panel_html([]),
            "duration_chart": fig,
            "gantt_chart": fig,
            "gantt_axis_mode": GANTT_AXIS_SKIP_IDLE,
            "behavior_md": "",
            "tool_chart": fig,
            "tool_duration_chart": fig,
            "skill_chart": fig,
            "tool_outcome_chart": fig,
            "agent_summary_html": "",
            "agent_token_chart": fig,
            "agent_swimlane_chart": fig,
            "diag_summary_html": "",
            "diag_pressure_html": "",
            "diag_pressure_agent": gr.update(
                choices=[("All agents", PRESSURE_ALL_AGENTS)],
                value=PRESSURE_ALL_AGENTS,
                visible=False,
            ),
            "diag_window_limit": None,
            "diag_usage_snapshot": gr.update(
                choices=[("Current window", SNAPSHOT_CURRENT)],
                value=SNAPSHOT_CURRENT,
                visible=False,
            ),
            "diag_pressure_chart": fig,
            "diag_file_chart": fig,
            "diag_rootcause_html": "",
            "plan_timeline_chart": gr.update(value=None, visible=False),
            "hotspots_md": "",
            "per_message_md": "",
        }

    ov = build_overview_outputs(session)
    ch = build_chart_outputs(session, dark=dark)
    dg = build_diagnostics_outputs(session, dark=dark)
    return {
        **view_resets,
        "overview_empty_state": gr.update(value="", visible=False),
        "overview_loaded_body": gr.update(visible=True),
        "overview_kpi_html": gr.update(value=ov["kpi_html"], visible=True),
        "session_detail_html": ov["session_detail"],
        "issues_html": ov["issues_html"],
        # Disarmed here; load.success / post-judge prepare re-enables the button.
        "export_issues_btn": export_off,
        "state_overview_issues": ov["issues_payload"],
        "metrics_md": ov["metrics_text"],
        "token_chart": ch["tok_fig"],
        "token_summary_html": build_token_summary_html(session),
        "token_step_html": build_token_step_panel_html(session.steps),
        "duration_chart": ch["dur_fig"],
        "gantt_chart": ch["gantt_fig"],
        "gantt_axis_mode": GANTT_AXIS_SKIP_IDLE,
        "behavior_md": ov["behavior_text"],
        "tool_chart": ch["tl_fig"],
        "tool_duration_chart": ch["tool_dur_fig"],
        "skill_chart": ch["skill_fig"],
        "tool_outcome_chart": ch["tool_outcome_fig"],
        "agent_summary_html": ch["agent_cards_html"],
        "agent_token_chart": ch["agent_tok_fig"],
        "agent_swimlane_chart": ch["swimlane_fig"],
        "diag_summary_html": dg["diag_summary_html"],
        "diag_pressure_html": dg["diag_pressure_html"],
        "diag_pressure_agent": gr.update(
            choices=dg["diag_pressure_dropdown"]["choices"],
            value=dg["diag_pressure_dropdown"]["value"],
            visible=dg["diag_pressure_dropdown"]["visible"],
        ),
        # A detected value belongs in the context readout, not the override
        # input: Gradio's programmatic .change would turn it into a user value
        # and erase its reported/model-inferred basis on the next redraw.
        "diag_window_limit": None,
        "diag_usage_snapshot": _snapshot_dropdown_update(session.steps),
        "diag_pressure_chart": dg["diag_pressure_chart"],
        "diag_file_chart": dg["diag_file_chart"],
        "diag_rootcause_html": dg["diag_rootcause_html"],
        "plan_timeline_chart": gr.update(
            value=ch["plan_timeline_fig"], visible=bool(session.plan_metrics.get("items")),
        ),
        "hotspots_md": ov["hotspots_text"],
        "per_message_md": ov["per_message_text"],
    }


def _snapshot_dropdown_update(
    steps: list[dict],
    *,
    agent_key: str | None = None,
    value: str = SNAPSHOT_CURRENT,
) -> dict:
    choices = usage_snapshot_choices(steps, agent_key=agent_key)
    values = {choice_value for _label, choice_value in choices}
    selected = value if value in values else SNAPSHOT_CURRENT
    return gr.update(
        choices=choices,
        value=selected,
        visible=len(choices) > 1,
    )


def prepare_issues_agent_download(run, issues_rows, request: gr.Request | None = None):
    """Stage agent-ready issues JSON for the Overview DownloadButton."""
    if run is None or not getattr(run, "steps", None):
        return _export_off()
    try:
        session = session_from_run(run)
        issues = None
        if isinstance(issues_rows, list) and issues_rows:
            issues = [
                overview_issue_from_payload(row, max_steps=None)
                for row in issues_rows
                if isinstance(row, dict)
            ]
        return stage_gradio_download(
            lambda directory: write_issues_agent_export(
                session, directory, issues=issues,
            ),
            prefix=_TEMP_ISSUES_EXPORT_PREFIX,
            request=request,
        )
    except Exception:
        logger.exception("writing issues agent export failed")
        return _export_off()


def on_suggest_fixes(run, settings=None, ui_language=None, reply_language=None, request: gr.Request | None = None):
    """Run the LLM summary and Issues judge on request and stream progress into the panel.

    The stream paints the Issues panel across many yields while the run it
    started with may already have been replaced (upload row cleared, another
    trajectory loaded). Every resume checks ``shared.is_latest_run`` and stops
    itself instead of overwriting the new trace's panel with the old one's
    content.
    """
    from ..presenters.issues import render_overview_issues_html
    from ..issue_judge import judge_run_summary, _judge_error_text

    session_key = getattr(request, "session_hash", None)

    def _superseded() -> bool:
        return not is_latest_run(session_key, run)

    if run is None or not run.steps:
        yield render_overview_issues_html([]), []
        return

    if _superseded():
        return

    active = resolve_session_settings(settings)
    cfg = active.config
    session = session_from_run(run, "")
    ranked = prepare_overview_issues(session)
    payload = overview_issues_payload(ranked)

    if not cfg.ready:
        missing = ", ".join(cfg.missing)
        banner = (
            f"Open Settings or configure {missing} in .env to suggest fixes",
            f"打开设置或在 .env 中配置 {missing}，即可生成修复建议。",
        )
        if _superseded():
            return
        yield build_overview_issues_html(session, issues=ranked, banner=banner), payload
        return

    # The task/outcome spinner is the sole status during the run summary.
    ai_summary = None
    summary_error = ""
    if _superseded():
        return
    yield build_overview_issues_html(
        session, issues=ranked, ai_pending=True,
    ), payload
    if _superseded():
        return
    try:
        ai_summary = judge_run_summary(
            session, config=cfg,
            language=request_reply_language(active.language, ui_language, reply_language),
        )
    except Exception as exc:  # noqa: BLE001 — rows stay hidden; banner explains
        summary_error = _judge_error_text(exc, cfg)

    summary_banner = (
        f"Run summary failed: {summary_error[:160]}",
        f"运行摘要失败：{summary_error[:160]}",
    ) if summary_error else ""

    if not ranked:
        if _superseded():
            return
        yield build_overview_issues_html(
            session, issues=ranked, ai_summary=ai_summary, banner=summary_banner,
        ), payload
        return

    judged = ranked
    errors: list[str] = []
    for progress in iter_judge_overview_issues(
        session, ranked, config=cfg, limit=JUDGE_ISSUE_CAP,
        language=request_reply_language(active.language, ui_language, reply_language),
    ):
        judged = progress.issues
        errors = progress.errors
        if not progress.finished:
            short = progress.current_title
            if len(short) > 48:
                short = short[:45] + "…"
            progress_line = (
                f"Suggesting fixes {progress.current}/{progress.total} — {short}",
                f"正在生成修复建议 {progress.current}/{progress.total} — {short}",
            )
            if _superseded():
                return
            yield build_overview_issues_html(
                session, issues=judged, progress=progress_line,
                ai_summary=ai_summary,
            ), overview_issues_payload(judged)
            # The iterator starts the next provider request when resumed.
            if _superseded():
                return
            continue

        ok = sum(1 for i in judged if i.judgment is not None)
        if errors and ok == 0:
            banner = (
                f"Judge failed ({len(errors)}). First: {errors[0][:160]}",
                f"修复建议生成失败（{len(errors)} 项）。首项：{errors[0][:160]}",
            )
            if _superseded():
                return
            yield build_overview_issues_html(
                session, issues=ranked, banner=banner, ai_summary=ai_summary,
            ), payload
            return

        banner = ""
        if summary_banner:
            banner = summary_banner
        elif errors:
            banner = (
                f"{len(errors)} issue(s) could not be judged ({ok}/{min(len(ranked), JUDGE_ISSUE_CAP)} ok).",
                f"{len(errors)} 项问题未生成建议（成功 {ok}/{min(len(ranked), JUDGE_ISSUE_CAP)} 项）。",
            )
        elif len(ranked) > JUDGE_ISSUE_CAP:
            banner = (
                f"Judged {ok}/{JUDGE_ISSUE_CAP} (capped).",
                f"已生成 {ok}/{JUDGE_ISSUE_CAP} 项建议（达到上限）。",
            )
        if _superseded():
            return
        yield build_overview_issues_html(
            session, issues=judged, banner=banner, ai_summary=ai_summary,
        ), overview_issues_payload(judged)


def bind(
    refs: OverviewRefs,
    shared: SharedState,
    upload: UploadRefs,
    load_events: tuple = (),  # kept for the uniform tab-bind signature
    *,
    language: gr.Radio | None = None,
    reply_language: gr.Dropdown | None = None,
    navigation: gr.State | None = None,
) -> tuple:
    workflow_diagnostics_panel.bind(refs.workflow_observations, shared, navigation=navigation, language=language)
    recommendation_panel.bind(refs.recommendations, shared, language=language, navigation=navigation)
    overview_section_names = OVERVIEW_SECTION_NAMES
    overview_sections = _resolve_overview_sections(refs)

    def show_overview_section(selected):
        return tuple(gr.update(visible=name == selected) for name in overview_section_names)

    refs.overview_section.change(
        fn=show_overview_section,
        inputs=[refs.overview_section],
        outputs=list(overview_sections),
        queue=False,
        show_progress="hidden",
    )

    @safe_callback("Execution Timeline")
    def on_gantt_axis_change(axis_mode, steps, dark):
        """Rebuild the Gantt when the user toggles idle-gap compression."""
        fig = build_execution_gantt_chart(
            steps or [],
            dark=dark,
            axis_mode=axis_mode or GANTT_AXIS_SKIP_IDLE,
        )
        return fig or empty_plotly_fig()

    refs.gantt_axis_mode.change(
        fn=on_gantt_axis_change,
        inputs=[refs.gantt_axis_mode, shared.state_steps, shared.state_dark],
        outputs=[refs.gantt_chart],
    )

    judge_settings_inputs = [shared.state_settings] if shared.state_settings is not None else []
    if (language is not None or reply_language is not None) and not judge_settings_inputs:
        judge_settings_inputs = [gr.State(None)]
    judge_language_inputs = [language] if language is not None else []
    if reply_language is not None:
        if language is None:
            judge_language_inputs = [gr.State(None)]
        judge_language_inputs.append(reply_language)
    judge_event = dict(
        fn=on_suggest_fixes,
        inputs=[shared.state_run, *judge_settings_inputs, *judge_language_inputs],
        outputs=[refs.issues_html, shared.state_overview_issues],
        show_progress="minimal",
        concurrency_id="issues_judge",
    )
    export_event = dict(
        fn=prepare_issues_agent_download,
        inputs=[shared.state_run, shared.state_overview_issues],
        outputs=[refs.export_issues_btn],
        show_progress="minimal",
        show_progress_on=refs.export_issues_btn,
    )
    # Arm the download as soon as load succeeds (heuristic issues already in
    # State). An explicit judge request refreshes the file with its judgments.
    for _ev in load_events:
        _ev.success(**export_event)
    judge_dependency = refs.suggest_fixes_btn.click(**judge_event)
    judge_dependency.success(**export_event)

    @safe_callback("Context utilization")
    def _rebuild_utilization(agent_key, window_limit, snapshot_key, steps, raw, dark):
        if not steps:
            return empty_plotly_fig(), ""
        key = agent_key or PRESSURE_ALL_AGENTS
        raw_dict = raw if isinstance(raw, dict) else None
        snapshot_step = (
            None if key == PRESSURE_ALL_AGENTS else parse_usage_snapshot(snapshot_key)
        )
        series = context_pressure_series(
            steps,
            agent_key=key,
            raw=raw_dict,
            window_limit=window_limit,
        )
        fig = build_context_pressure_chart(
            steps,
            dark=bool(dark),
            series=series,
            highlight_step=snapshot_step,
        )
        html_strip = format_context_pressure_html(
            series,
            steps=steps,
            raw=raw_dict,
            agent_key=key,
            snapshot_step=snapshot_step,
        )
        return fig, html_strip

    @safe_callback("Context utilization")
    def on_agent_change(agent_key, window_limit, steps, raw, dark):
        fig, html_strip = _rebuild_utilization(
            agent_key, window_limit, SNAPSHOT_CURRENT, steps, raw, dark,
        )
        return fig, html_strip, _snapshot_dropdown_update(steps or [], agent_key=agent_key)

    util_state = [shared.state_steps, shared.state_raw, shared.state_dark]
    util_outputs = [refs.diag_pressure_chart, refs.diag_pressure_html]
    refs.diag_pressure_agent.change(
        fn=on_agent_change,
        inputs=[refs.diag_pressure_agent, refs.diag_window_limit, *util_state],
        outputs=[*util_outputs, refs.diag_usage_snapshot],
    )
    refs.diag_window_limit.change(
        fn=_rebuild_utilization,
        inputs=[
            refs.diag_pressure_agent,
            refs.diag_window_limit,
            refs.diag_usage_snapshot,
            *util_state,
        ],
        outputs=util_outputs,
    )
    refs.diag_usage_snapshot.change(
        fn=_rebuild_utilization,
        inputs=[
            refs.diag_pressure_agent,
            refs.diag_window_limit,
            refs.diag_usage_snapshot,
            *util_state,
        ],
        outputs=util_outputs,
    )

    _empty_label_fig = go.Figure()
    _empty_label_fig.update_layout(
        template="plotly_white", height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)"
    )
    review_outputs = [getattr(refs.label_review, key) for key in label_review_panel.LabelReviewRefs.__dataclass_fields__]

    def review_outputs_for(run=None, labels=None):
        values = label_review_panel.pack_load(run, labels)
        return tuple(values[key] for key in label_review_panel.LabelReviewRefs.__dataclass_fields__)

    def do_load_labels(upload_obj, dark=False, run=None, request: gr.Request | None = None):
        """Load a validated sidecar and update its status and charts."""
        session_hash = getattr(request, "session_hash", None)
        skipped = (gr.skip(),) * (len(label_outputs) + len(review_outputs))
        if not is_latest_run(session_hash, run):
            return skipped
        file_path = (upload_obj if isinstance(upload_obj, str) else upload_obj.name) if upload_obj is not None else None
        empty = _empty_label_fig

        def no_charts(badge, message):
            return (badge, message, gr.update(visible=False), empty, empty, gr.update(visible=False), empty, empty,
                    gr.update(visible=False), empty, *review_outputs_for())

        if not file_path or not os.path.isfile(file_path):
            return no_charts("", _LABEL_UPLOAD_HINT)
        try:
            labels = load_labeled_json(file_path)
            payload = build_label_ui_payload_from_data(labels, dark=bool(dark), run=run)
        except Exception as exc:
            if not is_latest_run(session_hash, run):
                return skipped
            error = ("<div role='alert' style='padding:0.5em;color:#dc2626;'>"
                     + text("Labels could not be loaded: {detail}", detail=str(exc)) + "</div>")
            return no_charts(error, error)

        status = f'<div class="overview-labels-ready">{payload["status_html"]}</div>'
        review = review_outputs_for(run, labels)
        if not is_latest_run(session_hash, run):
            return skipped
        return (payload["badge_html"], status, gr.update(visible=True),
                payload["phase_count_fig"], payload["action_count_fig"], gr.update(visible=True),
                payload["phase_duration_fig"], payload["action_duration_fig"], gr.update(visible=True),
                payload["timeline_fig"], *review)

    label_outputs = [
        upload.label_badge_html,
        refs.label_status_html,
        refs.label_charts_row1,
        refs.label_phase_count_chart,
        refs.label_action_count_chart,
        refs.label_charts_row2,
        refs.label_phase_dur_chart,
        refs.label_action_dur_chart,
        refs.label_timeline_row,
        refs.label_timeline_chart,
    ]
    label_inputs = [upload.label_file_upload, shared.state_dark, shared.state_run]
    label_clicked = upload.label_load_btn.click(
        fn=do_load_labels,
        inputs=label_inputs,
        outputs=[*label_outputs, *review_outputs], concurrency_id="label-review",
    )
    label_uploaded = gr.on(
        [upload.label_file_upload.upload, upload.label_file_upload.clear],
        fn=do_load_labels,
        inputs=label_inputs,
        outputs=[*label_outputs, *review_outputs], concurrency_id="label-review",
    )
    label_review_panel.bind(refs.label_review, shared,
        [upload.label_badge_html, refs.label_status_html, refs.label_phase_count_chart, refs.label_action_count_chart,
         refs.label_phase_dur_chart, refs.label_action_dur_chart, refs.label_timeline_chart],
        ("badge_html", "status_html", "phase_count_fig", "action_count_fig", "phase_duration_fig",
         "action_duration_fig", "timeline_fig"), (*load_events, label_clicked, label_uploaded), language=language)
    return (judge_dependency,)
