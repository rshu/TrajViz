"""Overview tab HTML and Plotly: summary banner, KPIs, charts, and diagnostics."""

from __future__ import annotations

import html
import os
from collections import Counter
from typing import TYPE_CHECKING

import plotly.graph_objects as go

from ...i18n import attrs as ui_attrs, paired_text, text as ui_text
from ..formats.common import as_text
from ..context_usage import PRESSURE_ALL_AGENTS, _explicit_compaction_events, step_occupancy_tokens
from ..formatting import (
    format_banner_html,
    format_behavioral_md,
    format_context_pressure_html,
    format_performance_md,
    _build_hotspots_md,
    _build_per_message_md,
)
from ..help import HELP_TEXT, SECTION_GUIDES, SECTION_GUIDES_EN
from ..loaders import tokens_are_estimates
from ...plugins import format_label
from ..metrics import extract_agent_info, format_duration_seconds
from ..native_evidence import atif_metadata
from ..palette import AGENT_COLORS
from ..parser import step_token_segments, usable_token_count
from ..rendering import (
    build_root_cause_html,
    render_agent_summary_cards,
)
from ..charts import build_execution_gantt_chart
from .issues import (
    ISSUE_KIND_COLORS,
    OverviewIssue,
    _fmt_k,
    build_overview_issues_html,
    overview_issues_payload,
    prepare_overview_issues,
)

from ..session import LoadedSession
from ..telemetry_quality import field_observed, is_atif_step, measurement_step

if TYPE_CHECKING:
    from ...api import Trajectory


def _verdict_detail_html(detail: str) -> str:
    prefix = "Insufficient captured evidence: "
    if not detail.startswith(prefix):
        return html.escape(detail)
    from .evidence import _FIELDS

    fields = detail[len(prefix):].split(", ")
    labels = [(_FIELDS[field][1] if field in _FIELDS else
               "可测量的模型耗时" if field == "measurable model duration" else field) for field in fields]
    return paired_text(detail, "已捕获证据不足：" + "、".join(labels))


def _tool_verdict_text(status: str, detail: str, metrics: dict) -> tuple[str, dict]:
    formats = {
        "good": "{rate}% success across {count} calls",
        "warn": "{rate}% success — {failures} failures out of {count} calls",
        "bad": "{rate}% success — high failure rate across {count} calls",
    }
    args = {
        "rate": str(metrics.get("tool_success_rate")),
        "count": str(metrics.get("tool_call_count", 0)),
        "failures": str(metrics.get("tool_fail", 0)),
    }
    template = formats.get(status)
    if template and template.format(**args) == detail:
        return template, args
    return detail, {}


def _rate_text(rate: float | None) -> str:
    """A percentage for a KPI card, or "n/a" when there is nothing to rate."""
    return f"{rate}%" if isinstance(rate, (int, float)) else "n/a"


def trajectory_format_label(fmt: str | None) -> str:
    """Return a human-readable trajectory format label (registered formats included)."""
    return format_label(fmt) if fmt else "Unknown"


def render_section_guide(section: str) -> str:
    """Header for an Overview Contents section: summary line plus a hover/focus
    panel describing each chart and a debugging example."""
    guide, guide_zh = SECTION_GUIDES_EN[section], SECTION_GUIDES[section]
    charts = "".join(
        "<li class='section-guide-chart'>"
        f"<span class='section-guide-chart-name'>{paired_text(name, name_zh)}</span>"
        f"{paired_text(': ' + desc, '：' + desc_zh)}</li>"
        for (name, desc), (name_zh, desc_zh) in zip(guide.charts, guide_zh.charts, strict=True)
    )
    return (
        "<div class='section-guide'>"
        f"<span class='section-guide-summary'>{paired_text(guide.summary, guide_zh.summary)}</span>"
        "<div class='section-guide-tip' tabindex='0'>"
        f"<span class='section-guide-trigger'>{paired_text('ⓘ Charts and debugging example', 'ⓘ 图表说明与调试示例')}</span>"
        "<div class='section-guide-pop' role='tooltip'>"
        "<div class='section-guide-panel'>"
        f"<div class='section-guide-heading'>{paired_text('Charts', '本页图表')}</div>"
        f"<ul class='section-guide-charts'>{charts}</ul>"
        f"<div class='section-guide-heading'>{paired_text('Debugging example', '调试示例')}</div>"
        f"<p class='section-guide-example'>{paired_text(guide.example, guide_zh.example)}</p>"
        "</div></div></div></div>"
    )


def _build_sparkline_svg(
    values: list[float],
    width: int = 116,
    height: int = 28,
    *,
    color: str = "#2563eb",
    grad_id: str = "spark",
) -> str:
    """Generate an OpenUI-style inline SVG sparkline with area wash and terminal dot."""
    if not values or len(values) < 2:
        return ""
    max_v = max(values)
    min_v = min(values)
    range_v = max_v - min_v
    pad_x = 3.0
    pad_y = 3.5
    inner_w = max(1.0, width - pad_x * 2)
    inner_h = max(1.0, height - pad_y * 2)
    points: list[str] = []
    last_x = pad_x
    last_y = height / 2
    for i, v in enumerate(values):
        x = round(pad_x + i / (len(values) - 1) * inner_w, 1)
        if range_v == 0:
            y = round(height / 2, 1)
        else:
            y = round(pad_y + (1.0 - (v - min_v) / range_v) * inner_h, 1)
        points.append(f"{x},{y}")
        last_x, last_y = x, y
    polyline = " ".join(points)
    safe_id = "ov-spark-" + "".join(ch for ch in grad_id.lower() if ch.isalnum())
    area_points = f"{pad_x},{height} {polyline} {last_x},{height}"
    return (
        f"<div class='ov-kpi-sparkline'>"
        f"<svg width='{width}' height='{height}' viewBox='0 0 {width} {height}' aria-hidden='true'>"
        f"<defs><linearGradient id='{safe_id}' x1='0' x2='0' y1='0' y2='1'>"
        f"<stop offset='0%' stop-color='{color}' stop-opacity='0.18'/>"
        f"<stop offset='100%' stop-color='{color}' stop-opacity='0'/>"
        f"</linearGradient></defs>"
        f"<polygon points='{area_points}' fill='url(#{safe_id})'/>"
        f"<polyline points='{polyline}' fill='none' stroke='{color}' stroke-width='1.85' "
        f"stroke-linecap='round' stroke-linejoin='round'/>"
        f"<circle cx='{last_x}' cy='{last_y}' r='2.6' fill='{color}' "
        f"stroke='var(--ov-card, #ffffff)' stroke-width='1.5'/>"
        f"</svg></div>"
    )


def _build_session_detail_html(
    timing: dict,
    metadata: dict,
    *,
    model_id: str = "",
    agent_id: str = "",
) -> str:
    """Build Session Details panel as a chip grid of session environment fields."""
    # Converters copy these from the export as found; a non-dict block or a
    # non-string value must degrade to "N/A", not break the Overview.
    md = metadata if isinstance(metadata, dict) else {}
    timing = timing if isinstance(timing, dict) else {}
    started = timing.get("started_at", "N/A")
    finished = timing.get("finished_at", "N/A")
    if isinstance(started, str) and len(started) > 19:
        started = started[:19].replace("T", " ")
    if isinstance(finished, str) and len(finished) > 19:
        finished = finished[:19].replace("T", " ")

    fields = [
        ("Model", as_text(model_id) or as_text(md.get("model")) or "N/A"),
        ("Agent", as_text(agent_id) or as_text(md.get("agent")) or "N/A"),
        ("Start", str(started)),
        ("End", str(finished)),
        ("Session", (as_text(md.get("session_id")) or "N/A")[:16]),
        ("Branch", as_text(md.get("branch")) or "N/A"),
        ("Directory", as_text(md.get("directory_name")) or "N/A"),
        ("Platform", (as_text(md.get("platform")) or "N/A")[:24]),
    ]
    if as_text(md.get("server_version")):
        fields.insert(2, ("Version", as_text(md["server_version"])))

    chips = "".join(
        f"<div style='display:inline-flex;flex-direction:column;"
        f"background:var(--ov-card);border:1px solid var(--ov-border);"
        f"border-radius:8px;padding:6px 10px;min-width:100px;'>"
        f"<span style='font-size:10px;color:var(--ov-muted);text-transform:uppercase;'>"
        f"{ui_text(label)}</span>"
        f"<span style='font-size:13px;font-weight:500;'>"
        f"{html.escape(str(val))}</span></div>"
        for label, val in fields
    )
    return (
        "<details class='session-detail' style='margin:0 0 10px;'>"
        "<summary style='cursor:pointer;font-size:12px;color:var(--ov-muted);"
        f"user-select:none;'>{ui_text('Session details')}</summary>"
        f"<div style='display:flex;flex-wrap:wrap;gap:6px;margin-top:8px;'>{chips}</div>"
        "</details>"
    )


_ISSUE_KIND_LABELS = (
    ("error", "error"),
    ("risk", "risk"),
    ("antipattern", "pattern"),
    ("bottleneck", "bottleneck"),
)


def _kpi_split_bar_html(items: list[tuple[str, int, str]]) -> str:
    """Compact OpenUI-style horizontal segmented proportion bar for KPI breakdowns."""
    positive = [(name, count, color) for name, count, color in items if count > 0]
    if len(positive) < 2:
        return ""
    segments = "".join(
        f"<span style='flex-grow:{count};background:{color};'></span>"
        for _, count, color in positive
    )
    return f"<div class='ov-kpi-split-bar' aria-hidden='true'>{segments}</div>"


def _kpi_progress_meter_html(rate: float | None, status: str) -> str:
    """Compact OpenUI-style progress meter bar for percentage KPIs."""
    if not isinstance(rate, (int, float)) or isinstance(rate, bool):
        return ""
    pct = max(0.0, min(100.0, float(rate)))
    fill_color = {
        "good": "var(--ov-success, #059669)",
        "warn": "var(--ov-warn, #d97706)",
        "bad": "var(--ov-bad, #dc2626)",
    }.get(status, "var(--ov-accent, #1d4ed8)")
    return (
        "<div class='ov-kpi-meter-track' aria-hidden='true'>"
        f"<div class='ov-kpi-meter-fill' style='width:{pct:.1f}%;background:{fill_color};'></div>"
        "</div>"
    )


def _kpi_breakdown_html(
    items: list[tuple[str, int, str]],
    *,
    title: str,
    localize_names: bool = False,
) -> str:
    """Color-coded swatch list with a proportional split bar for Steps and Issues."""
    if not items:
        return ""
    rows: list[str] = []
    for name, count, color in items:
        safe = html.escape(name)
        rows.append(
            "<div class='ov-kpi-breakdown-row'>"
            f"<span class='ov-kpi-breakdown-swatch' style='background:{color};'></span>"
            f"<span class='ov-kpi-breakdown-name' style='color:{color};' "
            f"title='{safe}'>{ui_text(name) if localize_names else safe}</span>"
            f"<span class='ov-kpi-breakdown-count'>{count}</span>"
            "</div>"
        )
    split_bar = _kpi_split_bar_html(items)
    return (
        f"<div class='ov-kpi-breakdown' title='{html.escape(title)}'>"
        + split_bar
        + "".join(rows)
        + "</div>"
    )


def _issues_kpi_parts(issues: list[OverviewIssue]) -> tuple[str, str, str, str, str]:
    """Return (value, sub, status, detail, breakdown_html) for the Issues KPI card."""
    issue_count = len(issues)
    value = f"{issue_count:,}"
    if issue_count <= 0:
        return (
            value,
            "none detected",
            "good",
            "No major workflow issues detected",
            "",
        )
    kinds = Counter(issue.kind for issue in issues)
    items = [
        (
            label if kinds[key] == 1 else f"{label}s",
            kinds[key],
            ISSUE_KIND_COLORS[key],
        )
        for key, label in _ISSUE_KIND_LABELS
        if kinds[key]
    ]
    if issue_count >= 3:
        status, detail = "bad", f"{issue_count} issues — review Overview Issues"
    else:
        status, detail = "warn", f"{issue_count} issue{'s' if issue_count != 1 else ''} — review Overview Issues"
    return value, "", status, detail, _kpi_breakdown_html(items, title="Issues by kind", localize_names=True)


def _agent_steps_breakdown(agent_summaries: list[dict] | None) -> str:
    """Color-coded agent step list for the Steps KPI card."""
    summaries = agent_summaries or []
    if not summaries:
        return ""
    items = [
        (
            str(agent.get("label") or agent.get("agent_id") or "agent").strip() or "agent",
            int(agent.get("step_count") or 0),
            AGENT_COLORS[idx % len(AGENT_COLORS)],
        )
        for idx, agent in enumerate(summaries)
    ]
    return _kpi_breakdown_html(items, title="Assistant steps by agent")


def build_overview_kpi_html(
    metrics: dict,
    wall_fmt: str,
    verdicts: list[dict] | None = None,
    message_rows: list[dict] | None = None,
    *,
    issues: list[OverviewIssue] | None = None,
    agent_summaries: list[dict] | None = None,
    tokens_estimated: bool = False,
) -> str:
    """Build at-a-glance KPI card strip (global strip above the main Tabs).

    When *verdicts* is provided, matching KPI cards get a colored left border
    and a tooltip with the verdict detail string. *issues* drives the Issues
    card after Tokens. Steps shows an agent/subagent breakdown instead of the
    Errors health verdict (that signal lives on Tool Success / Issues).
    """
    _verdict_map: dict[str, tuple[str, str]] = {}
    if verdicts:
        _metric_to_kpi = {
            "Tool Success": "Tool Success",
            "Throughput": "Tokens",
            "Token Efficiency": "Tokens",
        }
        for v in verdicts:
            kpi_label = _metric_to_kpi.get(v["metric"], "")
            if kpi_label:
                _verdict_map[kpi_label] = (v["status"], v["detail"])

    issue_value, issue_sub, issue_status, issue_detail, issue_breakdown = _issues_kpi_parts(
        issues or [],
    )
    if metrics.get("data_quality", {}).get("source") == "otlp" or metrics.get("tool_unknown_outcomes"):
        if not issues:
            issue_value, issue_sub, issue_status = "N/A", "Limited captured evidence", "unavailable"
            issue_detail = "Unavailable checks cannot establish that the run is free of issues."
        else:
            issue_sub = "observed in this capture"
    # Border/tooltip only — kind breakdown is rendered like the Steps agent list.
    _verdict_map["Issues"] = (issue_status, issue_detail)

    _status_colors = {
        "good": "#059669",
        "warn": "#d97706",
        "bad": "#dc2626",
    }

    sparkline_data: dict[str, list[float]] = {}
    if message_rows:
        sparkline_data["Tokens"] = [r["tokens_total"] for r in message_rows if r.get("tokens_total") is not None]
        sparkline_data["Wall-Clock"] = [r["duration"] for r in message_rows if r.get("duration") is not None]

    _label_to_help_key = {
        "Steps": "steps",
        "Wall-Clock": "wall_clock",
        "Tokens": "tokens",
        "Issues": "issues",
        "Tool Success": "tool_success",
    }

    output_rate = metrics.get("output_tokens_per_sec")
    if isinstance(output_rate, (int, float)) and not isinstance(output_rate, bool):
        throughput_sub = ui_text("{rate} gen tok/s", rate=f"{output_rate:,}")
        if (metrics.get("output_throughput_tool_wait_seconds") or 0) > 0:
            throughput_sub += " " + ui_text("excl. tools")
    else:
        throughput_sub = ui_text("Generation throughput: N/A")
    timed_steps = metrics.get("output_throughput_timed_steps")
    throughput_steps = metrics.get("output_throughput_total_steps")
    if (
        isinstance(timed_steps, int)
        and isinstance(throughput_steps, int)
        and throughput_steps > 0
    ):
        throughput_sub += " · " + ui_text("{timed}/{total} timed", timed=timed_steps, total=throughput_steps)

    p95 = metrics.get("p95_duration")
    p95_sub = (
        f"P95 {format_duration_seconds(p95)}"
        if isinstance(p95, (int, float)) and not isinstance(p95, bool)
        else ui_text("P95 N/A")
    )
    user_steps = metrics.get("user_steps", 0)
    step_subtitle = ui_text("{assistant} assistant, {user} user", assistant=metrics.get('assistant_steps', 0), user=user_steps)
    roles = metrics.get("messages_breakdown") or {}
    current = sum(roles.values())
    copied = (max(0, metrics.get("total_steps", 0) - current)
              if metrics.get("data_quality", {}).get("profile") == "atif" else 0)
    if copied:
        system = roles.get("system", 0)
        step_subtitle = paired_text(
            f"{current} current · {copied} copied context excluded", f"当前 {current} 步 · 已排除 {copied} 步历史上下文",
        ) + "<br>" + paired_text(
            f"{metrics.get('assistant_steps', 0)} assistant, {user_steps} user, {system} system",
            f"助手 {metrics.get('assistant_steps', 0)} 步、用户 {user_steps} 步、系统 {system} 步",
        )
    elif metrics.get("data_quality", {}).get("profile") == "atif" and roles.get("system", 0):
        system = roles["system"]
        step_subtitle = paired_text(
            f"{metrics.get('assistant_steps', 0)} assistant, {user_steps} user, {system} system",
            f"助手 {metrics.get('assistant_steps', 0)} 步、用户 {user_steps} 步、系统 {system} 步",
        )
    agent_breakdown = _agent_steps_breakdown(agent_summaries)
    cards = [
        (
            "Steps",
            f"{metrics.get('total_steps', 0):,}",
            step_subtitle,
        ),
        ("Wall-Clock", wall_fmt, p95_sub),
        (
            "Tokens",
            ("\u2248" if tokens_estimated else "")
            + ("N/A" if metrics.get('tokens', {}).get('total') is None
               else f"{metrics.get('tokens', {}).get('total', 0):,}"),
            (ui_text("estimated") + " · " if tokens_estimated else "") + throughput_sub,
        ),
        ("Issues", issue_value, ui_text(issue_sub) if issue_sub else ""),
        ("Tool Success", _rate_text(metrics.get("tool_success_rate")), ui_text("{count} calls", count=f"{metrics.get('tool_call_count', 0):,}")),
    ]
    card_html = []
    for label, value, sub in cards:
        verdict_info = _verdict_map.get(label)
        title_attr = ""
        data_attr = ""
        jump_attr = ""
        extra_class = ""
        tool_detail = ""
        status_shape = ""
        status_code = ""
        if verdict_info:
            status_code, detail = verdict_info
            title_attr = f" title='{html.escape(detail)}'"
            if label == "Tool Success":
                template, args = _tool_verdict_text(status_code, detail, metrics)
                if args or detail in {"No tool calls", "Tool outcomes were not recorded for every call"}:
                    title_attr = " " + ui_attrs(template, attribute="title", **args)
                    tool_detail = ui_text(template, **args)
            data_attr = f" data-status='{html.escape(status_code)}'"
            if status_code in _status_colors:
                status_shape = (
                    f"<span class='ov-kpi-status-shape' data-status='{html.escape(status_code)}' "
                    f"aria-hidden='true'></span>"
                )
        if label == "Issues":
            extra_class = " ov-kpi-card--issues"
            jump_attr = (
                " role='link' tabindex='0'"
                " onclick=\"if(window.tvClickMainTab){window.tvClickMainTab('Overview');}"
                "var el=document.getElementById('overview-issues');"
                "if(el){el.scrollIntoView({behavior:'smooth',block:'start'});"
                "if(!el.open){el.open=true;}}\""
            )
        help_key = _label_to_help_key.get(label, "")
        help_attr = ""
        if help_key and help_key in HELP_TEXT:
            help_attr = " " + ui_attrs(HELP_TEXT[help_key], attribute="data-help")
        sparkline = ""
        if label in sparkline_data:
            spark_color = "#6155e8" if label == "Tokens" else "#2563eb"
            sparkline = _build_sparkline_svg(
                sparkline_data[label], color=spark_color, grad_id=label,
            )
        sub_block = (
            f"<div class='ov-kpi-sub'>{sub}</div>" if sub else ""
        )
        extra_line = ""
        if label == "Steps" and agent_breakdown:
            extra_line = agent_breakdown
        elif label == "Issues" and issue_breakdown:
            extra_line = issue_breakdown
        elif label == "Tokens":
            # The rate and timing coverage stay visible. Keep the denominator
            # caveats accessible without making every KPI as tall as this one.
            detail = verdict_info[1] if verdict_info else ""
            methodology = (
                "Output tokens and generation time come from the same timed assistant steps. "
                "Timed tool and subagent waits are excluded from generation time; waits without "
                "timing remain in the denominator. Untimed output is excluded from both tokens "
                "and time, so missing timing cannot inflate the reported rate."
            )
            detail_block = f"<p>{_verdict_detail_html(detail)}</p>" if detail else ""
            extra_line = (
                "<details class='ov-kpi-methodology' style='font-size:11px;margin-top:4px;'>"
                f"<summary style='cursor:pointer;color:var(--ov-muted);'>{ui_text('Throughput details')}</summary>"
                f"{detail_block}<p>{ui_text(methodology)}</p></details>"
            )
        elif label == "Tool Success":
            meter = _kpi_progress_meter_html(metrics.get("tool_success_rate"), status_code)
            detail_html = ""
            if verdict_info:
                _, detail = verdict_info
                detail_html = (
                    f"<div class='ov-kpi-verdict-note' data-status='{html.escape(status_code)}'>"
                    f"{tool_detail or _verdict_detail_html(detail)}</div>"
                )
            extra_line = meter + detail_html
        elif verdict_info and label != "Issues":
            status, detail = verdict_info
            vcolor = _status_colors.get(status, "#6b7280")
            extra_line = (
                f"<div style='font-size:11px;color:{vcolor};margin-top:2px;'>"
                f"{tool_detail or _verdict_detail_html(detail)}</div>"
            )
        value_html = ui_text("Unavailable") if label == "Wall-Clock" and value == "n/a" else html.escape(str(value))
        card_html.append(
            f"<div class='ov-kpi-card{extra_class}'{title_attr}{data_attr}{jump_attr}>"
            f"<div class='ov-kpi-head'>"
            f"<div class='ov-kpi-label'{help_attr}>{ui_text(str(label))}</div>"
            f"{status_shape}"
            f"</div>"
            f"<div class='ov-kpi-value'>{value_html}</div>"
            f"{sub_block}"
            f"{extra_line}"
            f"{sparkline}"
            "</div>"
        )
    return "<div class='ov-kpi-grid'>" + "".join(card_html) + "</div>"


def empty_plotly_fig() -> go.Figure:
    fig = go.Figure()
    fig.update_layout(template="plotly_white", height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


def build_summary_outputs(session: LoadedSession) -> dict:
    """Legacy helper: stats one-liner (kept for tests; not shown in the live UI)."""
    return {
        "banner": format_banner_html(
            os.path.basename(session.path),
            session.metrics,
            session.wall_clock,
        ),
    }


def build_token_summary_html(session: LoadedSession) -> str:
    """One-line takeaway above the Token Usage chart: cache hit rate, tokens
    dropped by compaction, the biggest step, and the peak context — the
    numbers that used to need a bar click to see.

    Every value is generated (counts, percentages); no export text enters, so
    the line needs no escaping.
    """
    steps = session.steps
    if not steps:
        return ""
    cache_read = fresh = peak = 0
    max_total = 0
    max_idx = None
    prompt_covered = True
    total_covered = True
    for i, s in enumerate(steps):
        if s.get("role") != "assistant" or s.get("is_compaction_checkpoint"):
            continue
        if is_atif_step(s) and not measurement_step(s):
            continue
        tokens = s.get("tokens") or {}
        required = ("input", "cache_read") if is_atif_step(s) else ("input", "cache_read", "cache_write")
        if all(field_observed(s, f"tokens.{field}") and usable_token_count(tokens.get(field, 0)) is not None
               for field in required):
            if is_atif_step(s):
                cache_read += tokens["cache_read"]
                fresh += tokens["input"] - tokens["cache_read"]
                if atif_metadata(s).get("llm_call_count") == 1:
                    peak = max(peak, tokens["input"])
            else:
                segments = step_token_segments(tokens)
                if segments["reading"] == "total_only":
                    prompt_covered = False
                else:
                    cache_read += segments["cache_read"]
                    fresh += segments["fresh"] + segments["cache_write"]
                    peak = max(peak, step_occupancy_tokens(s))
        else:
            prompt_covered = False
        total = usable_token_count(tokens.get("total", 0)) if field_observed(s, "tokens.total") else None
        if total is None:
            total_covered = False
        elif total > max_total:
            max_total = total
            max_idx = i

    parts = []
    if reported := session.metrics.get("reported_usage"):
        counts = reported["tokens"]
        fields = (
            ("total", "total", "总计"), ("uncached_input", "uncached input", "未缓存输入"),
            ("output", "output", "输出"), ("cache_read", "cache read", "缓存读取"),
            ("cache_write", "cache write", "缓存写入"),
        )
        parts.append(paired_text("Reported Cursor turn usage", "Cursor 报告的本轮用量"))
        parts.extend(
            paired_text(f"{counts[key]:,} {label}", f"{translated} {counts[key]:,}")
            for key, label, translated in fields if key in counts
        )
    if not reported and prompt_covered and cache_read + fresh > 0:
        pct = round(cache_read / (cache_read + fresh) * 100, 1) if any(is_atif_step(step) for step in steps) else round(cache_read / (cache_read + fresh) * 100)
        parts.append(paired_text(
            f"{pct}% cache hit ({_fmt_k(cache_read)} cached / {_fmt_k(fresh)} fresh)",
            f"缓存命中 {pct}%（命中 {_fmt_k(cache_read)} / 新算 {_fmt_k(fresh)}）",
        ))
    compactions = _explicit_compaction_events(steps)
    if compactions:
        dropped = sum(int(e.get("dropped") or 0) for e in compactions)
        if dropped > 0:
            parts.append(paired_text(
                f"{_fmt_k(dropped)} tokens dropped ({len(compactions)} compactions)",
                f"压缩丢弃 {_fmt_k(dropped)} token（{len(compactions)} 次）",
            ))
        else:
            parts.append(paired_text(f"{len(compactions)} compactions", f"压缩 {len(compactions)} 次"))
    if total_covered and max_idx is not None and max_total > 0 and not reported:
        parts.append(paired_text(
            f"Largest step: {_fmt_k(max_total)} tokens (step {max_idx})",
            f"最大单步 {_fmt_k(max_total)}（第 {max_idx} 步）",
        ))
    if not reported and prompt_covered and peak > 0:
        if any(is_atif_step(step) for step in steps):
            parts.append(paired_text(
                f"Largest recorded single-call prompt: {_fmt_k(peak)} tokens", f"已记录的单次调用输入峰值 {_fmt_k(peak)}",
            ))
        else:
            parts.append(paired_text(f"Peak context: {_fmt_k(peak)} tokens", f"上下文峰值 {_fmt_k(peak)}"))
    if not parts:
        return ""
    return (
        "<div class='token-summary-line'>"
        + "".join(f"<span>{part}</span>" for part in parts)
        + "</div>"
    )


def build_overview_outputs(session: LoadedSession, *, ai_pending: bool = False, workflow_links: bool = True) -> dict:
    """Compute overview-related outputs: banner, KPI, metadata, and metrics markdown."""
    steps = session.steps
    raw = session.raw
    metrics = session.metrics
    message_rows = session.message_rows
    verdicts = session.verdicts
    wfmt = session.wall_clock

    summary = build_summary_outputs(session)
    ranked_issues = prepare_overview_issues(session)
    kpi_html = build_overview_kpi_html(
        metrics,
        wfmt,
        verdicts=verdicts,
        message_rows=message_rows,
        issues=ranked_issues,
        agent_summaries=session.agent_summaries,
        tokens_estimated=tokens_are_estimates(session.raw),
    )
    issues_html = build_overview_issues_html(
        session, issues=ranked_issues, ai_pending=ai_pending, workflow_links=workflow_links,
    )
    issues_payload = overview_issues_payload(ranked_issues)
    metrics_text = format_performance_md(metrics, wfmt)

    behavior_text = format_behavioral_md(metrics, diag_metrics=session.diagnostic_metrics)
    hotspots_text = _build_hotspots_md(message_rows, steps=steps)
    per_message_text = _build_per_message_md(message_rows)

    def _d(k):
        return raw.get(k, {}) if isinstance(raw.get(k), dict) else {}

    _md, _timing = _d("metadata"), _d("timing")
    _model_id, _, _agent_id = extract_agent_info(steps)
    session_detail = _build_session_detail_html(
        _timing,
        _md,
        model_id=_model_id,
        agent_id=_agent_id,
    )

    return {
        **summary,
        "kpi_html": kpi_html,
        "issues_html": issues_html,
        "issues_payload": issues_payload,
        "session_detail": session_detail,
        "metrics_text": metrics_text,
        "behavior_text": behavior_text,
        "hotspots_text": hotspots_text,
        "per_message_text": per_message_text,
    }


def shown_run(session: LoadedSession) -> Trajectory:
    """The public trajectory a session draws (one is built for a session made field by field)."""
    if session.shown is not None:
        return session.shown
    from ...api import Trajectory

    return Trajectory(format=session.format, steps=session.steps, source=session.path or None,  # type: ignore[arg-type]
                      raw=session.raw)


def view_figure(session: LoadedSession, view_id: str, *, dark: bool = False, **options) -> go.Figure:
    """A chart of the session drawn from its public view, as any application would draw it."""
    from ...figures import figure

    return figure(shown_run(session).view(view_id, **options), dark=dark)


# Overview chart slot -> the view it draws.
CHART_VIEWS = {
    "tok_fig": "token_usage",
    "dur_fig": "step_durations",
    "tl_fig": "tool_usage",
    "tool_dur_fig": "tool_durations",
    "skill_fig": "skill_calls",
    "tool_outcome_fig": "tool_outcomes",
    "agent_tok_fig": "agent_tokens",
    "swimlane_fig": "agent_swimlane",
    "plan_timeline_fig": "plan",
}


def build_chart_outputs(session: LoadedSession, dark: bool = False, *, workflow_links: bool = True) -> dict:
    """Build Overview chart figures, each from the session's public view."""
    charts = {slot: view_figure(session, view_id, dark=dark) for slot, view_id in CHART_VIEWS.items()}
    return {
        **charts,
        "gantt_fig": build_execution_gantt_chart(session.steps, dark=dark) or empty_plotly_fig(),
        "agent_cards_html": render_agent_summary_cards(session.agent_summaries, workflow_links=workflow_links),
    }


def build_diagnostics_outputs(session: LoadedSession, dark: bool = False, *, workflow_links: bool = True) -> dict:
    """Build diagnostics outputs from precomputed session domain data."""
    empty_fig = empty_plotly_fig()
    interactions = session.file_interactions
    target_files = session.target_files
    file_chart = view_figure(session, "file_interactions", dark=dark) if interactions else empty_fig

    rootcause_html = build_root_cause_html(session.clusters, workflow_links=workflow_links) if session.show_root_cause else ""

    pressure_fig = view_figure(session, "context_pressure", dark=dark)
    pressure_html = format_context_pressure_html(
        session.pressure_series,
        steps=session.steps,
        raw=session.raw,
        agent_key=PRESSURE_ALL_AGENTS,
    )
    pressure_choices = session.pressure_choices
    pressure_dropdown = {
        "choices": pressure_choices or [("All agents", PRESSURE_ALL_AGENTS)],
        "value": PRESSURE_ALL_AGENTS,
        "visible": len(pressure_choices) > 2,
    }

    parts = []
    chain_metrics = session.chain_metrics
    if chain_metrics["total_chains"]:
        parts.append(ui_text("{count} failure chain(s)", count=chain_metrics['total_chains']))
    if session.clusters:
        parts.append(ui_text("{count} root cause(s)", count=len(session.clusters)))
    if session.performance_bottlenecks:
        parts.append(ui_text("{count} bottleneck(s)", count=len(session.performance_bottlenecks)))
    if interactions:
        unique_files = len({i["path"] for i in interactions})
        parts.append(ui_text("{files} file(s) touched · {edited} edited", files=unique_files, edited=len(target_files)))
    compaction_count = len(session.pressure_series.get("events") or [])
    if compaction_count:
        parts.append(ui_text("{count} compaction event(s)", count=compaction_count))
    summary = " &middot; ".join(parts) if parts else ui_text(
        "Some diagnostic checks are unavailable for this telemetry capture."
        if session.raw.get("_otel") else "No diagnostic issues detected."
    )
    summary_html = f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:8px;'>{summary}</div>"

    return {
        "diag_summary_html": summary_html,
        "diag_pressure_html": pressure_html,
        "diag_pressure_dropdown": pressure_dropdown,
        "diag_pressure_chart": pressure_fig,
        "diag_file_chart": file_chart,
        "diag_rootcause_html": rootcause_html,
    }


def load_warnings_html(session: LoadedSession) -> str:
    """HTML warning strip: truncation, plus anything the loader had to skip."""
    style = "color:#d97706;font-size:13px;margin:0 0 4px;"
    lines: list[str] = []
    if session.truncated:
        visible = len(session.steps)
        extra = session.steps_total - visible
        lines.append(
            f"<p style='{style}'>&#9888; "
            + ui_text("Showing first {limit} of {total} steps ({truncated} truncated).",
                      limit=f"{visible:,}", total=f"{session.steps_total:,}", truncated=f"{extra:,}")
            + "</p>"
        )
        lines.append(f"<p style='{style}'>" + paired_text(
            "Session totals, task usage, and Workflow navigation cover the complete recording. "
            "This limit applies to Overview charts, issues, and diagnostics, to Patterns, and to AI Trajectory Analysis.",
            "会话总量、任务用量和工作流导航涵盖完整记录。此限制适用于概览图表、问题和诊断，以及模式和 AI 轨迹分析。",
        ) + "</p>")
    raw = session.raw if isinstance(session.raw, dict) else {}
    if raw.get("_otel"):
        quality = session.metrics.get("data_quality", {})
        missing = [key for key, value in quality.get("fields", {}).items()
                   if value.get("status") != "observed"]
        lines.append(
            f"<p style='{style}'>OpenTelemetry capture: totals describe captured operations; "
            "capture completeness is unknown. Native transcript detail may be unavailable.</p>"
        )
        if missing:
            lines.append(f"<p style='{style}'>Partial or unavailable evidence: {html.escape(', '.join(missing))}.</p>")
    if tokens_are_estimates(raw) and (session.metrics.get("tokens") or {}).get("total"):
        estimate_note = (
            paired_text(
                "Step token counts are estimated from the captured text. Cursor’s reported turn usage is in Summary.",
                "各步骤的 token 数根据已捕获的文本估算。Cursor 报告的本轮用量显示在摘要中。",
            ) if session.metrics.get("reported_usage") else ui_text(
                "Token counts are estimates from the logged text (about 4 characters per token): "
                "this export does not record the tokens the model was billed for."
            )
        )
        lines.append(
            f"<p style='{style}'>&#9888; {estimate_note}</p>"
        )
    for warning in raw.get("_load_warnings") or []:
        if isinstance(warning, str) and warning:
            lines.append(f"<p style='{style}'>&#9888; {html.escape(warning)}</p>")
    return "".join(lines)
