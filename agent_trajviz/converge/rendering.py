"""HTML rendering for Converge comparison reports."""

from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ..i18n import paired_text, text as ui_text, translate
from .labels import FILE_CLASS_LABELS, PATTERN_LABELS, label_html
from .milestones import MILESTONE_LABELS
from .styles import CONVERGE_CSS

_COVERAGE_COUNTERS = ("known", "partial", "missing", "copied_source_rows")


def _esc(value: object) -> str:
    """HTML-escape any value converted to string."""
    return html.escape(str(value))


def headline_token_coverage(report: Mapping[str, Any]) -> dict[str, dict[str, int]] | None:
    """Return a report's bounded headline usage counters per side, or ``None``.

    Only explicit machine counters establish coverage; prose never does. Reports
    saved without them, or with malformed counters, return ``None`` so every
    consumer keeps the legacy total presentation.
    """
    coverage = report.get("headline_usage_coverage")
    if not isinstance(coverage, dict) or set(coverage) != {"reference", "compared"}:
        return None
    for counters in coverage.values():
        if not isinstance(counters, dict) or set(counters) != set(_COVERAGE_COUNTERS):
            return None
        if any(type(counters[key]) is not int or not 0 <= counters[key] <= 2**53 - 1 for key in _COVERAGE_COUNTERS):
            return None
    return {side: {key: coverage[side][key] for key in _COVERAGE_COUNTERS} for side in ("reference", "compared")}


def headline_token_bound(counters: Mapping[str, int]) -> str:
    """Whether a known token subtotal is ``complete``, a ``lower_bound``, or ``unrecorded``."""
    if not counters["known"] and not counters["partial"]:
        return "unrecorded"
    return "lower_bound" if counters["partial"] or counters["missing"] else "complete"


def _delta_badge_html(
    ref_val: object,
    cmp_val: object,
    *,
    good_when: str = "down",
) -> str:
    """Render an OpenUI-style signed percentage delta badge when comparable."""
    if (
        isinstance(ref_val, bool)
        or isinstance(cmp_val, bool)
        or not isinstance(ref_val, (int, float))
        or not isinstance(cmp_val, (int, float))
        or ref_val <= 0
    ):
        return ""
    pct = (float(cmp_val) - float(ref_val)) / float(ref_val) * 100.0
    if abs(pct) < 0.05:
        return "<span class='cvg-delta cvg-delta-neutral'>0%</span>"
    sign = "+" if pct > 0 else ""
    text = f"{sign}{pct:.1f}%"
    is_good = (pct < 0) if good_when == "down" else (pct > 0)
    tone = "good" if is_good else "bad"
    return f"<span class='cvg-delta cvg-delta-{tone}'>{text}</span>"


def _anchor_rate(value: float | None, counts: str = "") -> str:
    return ui_text("N/A") if value is None else f"{value * 100:.1f}%{counts}"


def build_anchor_analysis_html(anchor_analysis: dict) -> str:
    """Render anchor analysis data as an HTML section.

    The anchor_analysis dict is from anchor.compute_anchor_analysis() with keys:
    total_anchor_files, file_classes, reference{write_precision, write_recall,
    write_recall_by_class, off_patch_write_ratio, files_written, anchor_files_written,
    time_to_first_anchor_read, time_to_first_anchor_write}, compared{...}.
    """
    parts: list[str] = []
    parts.append('<div class="cvg-anchor-section">')
    parts.append(f"<h2>{ui_text('Anchor Analysis')}</h2>")

    total_anchor = anchor_analysis.get("total_anchor_files", 0)

    # File class summary
    file_classes = {k: v for k, v in anchor_analysis.get("file_classes", {}).items() if v != 0}
    if file_classes:
        sorted_classes = sorted(file_classes.items(), key=lambda x: x[1], reverse=True)
        total = sum(v for _, v in sorted_classes)

        def summary(language: str) -> str:
            names = []
            for name, count in sorted_classes:
                label = translate(FILE_CLASS_LABELS[name], language) if name in FILE_CLASS_LABELS else name
                names.append(f"{count} {label}" if language == "zh-CN" else f"{label} ({count})")
            return translate("File classes: {summary} ({total} total)", language,
                             summary=(", " if language == "en" else "，").join(names), total=total)

        parts.append('<p class="cvg-anchor-metric">' + paired_text(summary("en"), summary("zh-CN")) + '</p>')

    # Side-by-side metrics table
    ref_data = anchor_analysis.get("reference", {})
    cmp_data = anchor_analysis.get("compared", {})

    parts.append('<div class="cvg-table-wrap"><table class="cvg-anchor-table">')
    parts.append(f"<thead><tr><th>{ui_text('Metric')}</th><th>{ui_text('Reference')}</th>"
                 f"<th>{ui_text('Compared')}</th></tr></thead>")
    parts.append("<tbody>")

    # Write precision
    ref_wp = ref_data.get("write_precision")
    cmp_wp = cmp_data.get("write_precision")
    ref_aw = ref_data.get("anchor_files_written", 0)
    ref_tw = ref_data.get("files_written", 0)
    cmp_aw = cmp_data.get("anchor_files_written", 0)
    cmp_tw = cmp_data.get("files_written", 0)
    parts.append(f"<tr><td>{ui_text('Write Precision')}</td>"
                 f"<td>{_anchor_rate(ref_wp, f' ({ref_aw}/{ref_tw})')}</td>"
                 f"<td>{_anchor_rate(cmp_wp, f' ({cmp_aw}/{cmp_tw})')}</td></tr>")

    # Write recall
    ref_wr = ref_data.get("write_recall")
    cmp_wr = cmp_data.get("write_recall")
    parts.append(f"<tr><td>{ui_text('Write Recall')}</td>"
                 f"<td>{_anchor_rate(ref_wr, f' ({ref_aw}/{total_anchor})')}</td>"
                 f"<td>{_anchor_rate(cmp_wr, f' ({cmp_aw}/{total_anchor})')}</td></tr>")

    # Off-patch ratio
    ref_opr = ref_data.get("off_patch_write_ratio")
    cmp_opr = cmp_data.get("off_patch_write_ratio")
    parts.append(f"<tr><td>{ui_text('Off-Patch Ratio')}</td>"
                 f"<td>{_anchor_rate(ref_opr)}</td>"
                 f"<td>{_anchor_rate(cmp_opr)}</td></tr>")

    # First anchor read
    ref_fr = ref_data.get("time_to_first_anchor_read")
    cmp_fr = cmp_data.get("time_to_first_anchor_read")
    ref_fr_str = ui_text("Step {index}", index=ref_fr) if ref_fr is not None else ui_text("N/A")
    cmp_fr_str = ui_text("Step {index}", index=cmp_fr) if cmp_fr is not None else ui_text("N/A")
    parts.append(f"<tr><td>{ui_text('First Anchor Read')}</td>"
                 f"<td>{ref_fr_str}</td>"
                 f"<td>{cmp_fr_str}</td></tr>")

    # First anchor write
    ref_fw = ref_data.get("time_to_first_anchor_write")
    cmp_fw = cmp_data.get("time_to_first_anchor_write")
    ref_fw_str = ui_text("Step {index}", index=ref_fw) if ref_fw is not None else ui_text("N/A")
    cmp_fw_str = ui_text("Step {index}", index=cmp_fw) if cmp_fw is not None else ui_text("N/A")
    parts.append(f"<tr><td>{ui_text('First Anchor Write')}</td>"
                 f"<td>{ref_fw_str}</td>"
                 f"<td>{cmp_fw_str}</td></tr>")

    parts.append("</tbody></table></div>")

    # Per-class recall breakdown (from write_recall_by_class in each agent's data)
    ref_by_class = ref_data.get("write_recall_by_class", {})
    cmp_by_class = cmp_data.get("write_recall_by_class", {})
    all_classes = sorted(set(ref_by_class.keys()) | set(cmp_by_class.keys()) | set(file_classes.keys()))
    if all_classes:
        parts.append(f"<h3>{ui_text('Per-Class Anchor Write Recall')}</h3>")
        parts.append('<div class="cvg-table-wrap"><table class="cvg-anchor-table">')
        parts.append(f"<thead><tr><th>{ui_text('File Class')}</th><th>{ui_text('Anchor Files')}</th>"
                     f"<th>{ui_text('Reference Recall')}</th><th>{ui_text('Compared Recall')}</th></tr></thead>")
        parts.append("<tbody>")
        for cls_name in all_classes:
            anchor_count = file_classes.get(cls_name, 0)
            ref_recall = ref_by_class.get(cls_name)
            cmp_recall = cmp_by_class.get(cls_name)
            parts.append(f"<tr><td>{label_html(cls_name, FILE_CLASS_LABELS)}</td>"
                         f"<td>{anchor_count}</td>"
                         f"<td>{_anchor_rate(ref_recall)}</td>"
                         f"<td>{_anchor_rate(cmp_recall)}</td></tr>")
        parts.append("</tbody></table></div>")

    parts.append("</div>")
    return "\n".join(parts)


def build_comparison_report_html(report: dict) -> str:
    """Render the full comparison report as styled HTML.

    The report dict is the output of alignment.build_comparison_report().
    """
    outcome = report.get("outcome", {})
    patterns = report.get("patterns", [])
    anchor_analysis = report.get("anchor_analysis")
    ref_agent = _esc(report.get("reference_agent", "reference"))
    cmp_agent = _esc(report.get("compared_agent", "compared"))
    task_id = _esc(report.get("task_id", ""))
    token_coverage = headline_token_coverage(report)

    parts: list[str] = []

    # Wrapper open
    parts.append(f"<style>{CONVERGE_CSS}</style>")
    parts.append('<div class="cvg-report">')

    # Title
    title = ui_text("Converge Comparison Report")
    if task_id:
        title += f" &mdash; {task_id}"
    parts.append(f"<h2>{title}</h2>")

    def _tokens(side, key):
        value = outcome.get(key, 0)
        bound = headline_token_bound(token_coverage[side]) if token_coverage else "complete"
        if bound == "unrecorded":
            return ui_text("N/A")
        if bound == "lower_bound":
            return f"≥ {value:,}"
        return f"{value:,}"

    token_title = "Known token subtotal" if token_coverage else "Total Tokens"

    # ── At-a-glance comparison KPI strip ─────────────────────
    if outcome:
        ref_steps = outcome.get("reference_steps", 0)
        cmp_steps = outcome.get("compared_steps", 0)
        ref_tools = outcome.get("reference_tool_calls", 0)
        cmp_tools = outcome.get("compared_tool_calls", 0)
        extra_tokens = sum(
            int(cost.get("tokens", 0) or 0)
            for p in patterns
            if isinstance(p, dict) and isinstance(cost := p.get("estimated_extra_cost"), dict)
        )
        steps_delta = _delta_badge_html(ref_steps, cmp_steps, good_when="down")
        tools_delta = _delta_badge_html(ref_tools, cmp_tools, good_when="down")
        ref_tok_bound = headline_token_bound(token_coverage["reference"]) if token_coverage else "complete"
        cmp_tok_bound = headline_token_bound(token_coverage["compared"]) if token_coverage else "complete"
        tokens_delta = (
            _delta_badge_html(
                outcome.get("reference_tokens"),
                outcome.get("compared_tokens"),
                good_when="down",
            )
            if ref_tok_bound == "complete" and cmp_tok_bound == "complete"
            else ""
        )
        parts.append(
            "<div class='cvg-kpi-grid'>"
            f"<div class='cvg-kpi-card'><div class='cvg-kpi-head'>"
            f"<div class='cvg-kpi-label'>{ui_text('Steps')}</div>{steps_delta}</div>"
            f"<div class='cvg-kpi-val'>{_esc(ref_steps)} &rarr; {_esc(cmp_steps)}</div>"
            f"<div class='cvg-kpi-sub'>{ui_text('Reference')} &rarr; {ui_text('Compared')}</div></div>"
            f"<div class='cvg-kpi-card'><div class='cvg-kpi-head'>"
            f"<div class='cvg-kpi-label'>{ui_text(token_title)}</div>{tokens_delta}</div>"
            f"<div class='cvg-kpi-val'>{_tokens('reference', 'reference_tokens')} &rarr; {_tokens('compared', 'compared_tokens')}</div>"
            f"<div class='cvg-kpi-sub'>{ui_text('Reference')} &rarr; {ui_text('Compared')}</div></div>"
            f"<div class='cvg-kpi-card'><div class='cvg-kpi-head'>"
            f"<div class='cvg-kpi-label'>{ui_text('Total Tool Calls')}</div>{tools_delta}</div>"
            f"<div class='cvg-kpi-val'>{_esc(ref_tools)} &rarr; {_esc(cmp_tools)}</div>"
            f"<div class='cvg-kpi-sub'>{ui_text('Reference')} &rarr; {ui_text('Compared')}</div></div>"
            f"<div class='cvg-kpi-card'><div class='cvg-kpi-head'>"
            f"<div class='cvg-kpi-label'>{ui_text('Divergence Patterns')}</div></div>"
            f"<div class='cvg-kpi-val'>{len(patterns)}</div>"
            f"<div class='cvg-kpi-sub'>{ui_text('Extra Tokens')}: {extra_tokens:,}</div></div>"
            "</div>"
        )

    # ── Outcome table ────────────────────────────────────────
    parts.append(f"<h2>{ui_text('Outcome')}</h2>")
    parts.append('<div class="cvg-table-wrap"><table class="cvg-outcome-table">')

    def _fmt_duration(secs):
        if secs is None:
            return "—"
        try:
            secs = float(secs)
        except (TypeError, ValueError):
            return "—"
        if secs < 60:
            return f"{secs:.1f}s"
        m, s = divmod(secs, 60)
        if m < 60:
            return f"{int(m)}m {s:.0f}s"
        h, m = divmod(m, 60)
        return f"{int(h)}h {int(m)}m"

    ref_filename = outcome.get("reference_filename") or ref_agent
    cmp_filename = outcome.get("compared_filename") or cmp_agent
    parts.append(f"<thead><tr><th>{ui_text('Metric')}</th>"
                 f"<th>{_esc(ref_filename)} · {ui_text('Reference')}</th>"
                 f"<th>{_esc(cmp_filename)} · {ui_text('Compared')}</th></tr></thead>")
    parts.append("<tbody>")
    parts.append(f"<tr><td>{ui_text('Format')}</td>"
                 f"<td>{_esc(outcome.get('reference_format', '—'))}</td>"
                 f"<td>{_esc(outcome.get('compared_format', '—'))}</td></tr>")
    parts.append(f"<tr><td>{ui_text('Steps')}</td>"
                 f"<td>{_esc(outcome.get('reference_steps', 0))}</td>"
                 f"<td>{_esc(outcome.get('compared_steps', 0))}</td></tr>")
    parts.append(f"<tr><td>{ui_text(token_title)}</td>"
                 f"<td>{_tokens('reference', 'reference_tokens')}</td>"
                 f"<td>{_tokens('compared', 'compared_tokens')}</td></tr>")
    parts.append(f"<tr><td>{ui_text('Total Tool Calls')}</td>"
                 f"<td>{_esc(outcome.get('reference_tool_calls', 0))}</td>"
                 f"<td>{_esc(outcome.get('compared_tool_calls', 0))}</td></tr>")
    parts.append(f"<tr><td>{ui_text('Duration')}</td>"
                 f"<td>{_esc(_fmt_duration(outcome.get('reference_duration_s')))}</td>"
                 f"<td>{_esc(_fmt_duration(outcome.get('compared_duration_s')))}</td></tr>")
    parts.append("</tbody></table></div>")
    if token_coverage:
        parts.append('<div class="cvg-token-coverage" role="note">')
        parts.append(f"<p>{ui_text('Headline step counts include all loaded source rows. Copied context is excluded from headline token and tool-call counts.')}</p>")
        parts.append(f"<p>{ui_text('Token counts are known recorded usage subtotals. Estimates are excluded; partial or missing usage means a subtotal can be incomplete.')}</p>")
        for side in ("reference", "compared"):
            counters = token_coverage[side]
            key = ("Reference token coverage: {known} known, {partial} partial, {missing} missing; {copied} copied source rows excluded."
                   if side == "reference" else
                   "Compared token coverage: {known} known, {partial} partial, {missing} missing; {copied} copied source rows excluded.")
            parts.append(f"<p>{ui_text(key, known=counters['known'], partial=counters['partial'], missing=counters['missing'], copied=counters['copied_source_rows'])}</p>")
        parts.append("</div>")

    # ── Milestones table — per-trajectory step index ─────────
    ref_ms = report.get("ref_milestones", {}) or {}
    cmp_ms = report.get("cmp_milestones", {}) or {}
    if ref_ms or cmp_ms:
        # Preserve the milestone order from the reference side; append any
        # keys that only appear in the compared side.
        ordered_keys = list(ref_ms.keys())
        for k in cmp_ms:
            if k not in ordered_keys:
                ordered_keys.append(k)

        def _fmt_step(v):
            return f"#{int(v)}" if isinstance(v, (int, float)) else ui_text("N/A")

        parts.append(f"<h2>{ui_text('Milestones')}</h2>")
        parts.append('<div class="cvg-table-wrap"><table class="cvg-milestone-table">')
        parts.append(f"<thead><tr><th>{ui_text('Milestone')}</th>"
                     f"<th>{_esc(ref_filename)}</th>"
                     f"<th>{_esc(cmp_filename)}</th></tr></thead>")
        parts.append("<tbody>")
        for name in ordered_keys:
            label = MILESTONE_LABELS.get(name, name.replace("_", " ").title())
            shown_label = ui_text(label) if name in MILESTONE_LABELS else _esc(label)
            parts.append(f"<tr><td>{shown_label}</td>"
                         f"<td>{_fmt_step(ref_ms.get(name))}</td>"
                         f"<td>{_fmt_step(cmp_ms.get(name))}</td></tr>")
        parts.append("</tbody></table></div>")

    # ── Top divergence patterns ──────────────────────────────
    if patterns:
        parts.append(f"<h2>{ui_text('Divergence Patterns')}</h2>")
        # Sort by token cost descending and lead with the data table.
        sorted_patterns = sorted(
            patterns,
            key=lambda p: p.get("estimated_extra_cost", {}).get("tokens", 0),
            reverse=True,
        )
        parts.append('<div class="cvg-table-wrap"><table class="cvg-outcome-table cvg-patterns-table">')
        parts.append(f"<thead><tr><th>{ui_text('Pattern')}</th><th>{ui_text('Steps')}</th>"
                     f"<th>{ui_text('Extra Tokens')}</th><th>{ui_text('Evidence')}</th></tr></thead>")
        parts.append("<tbody>")
        for p in sorted_patterns:
            ptype = label_html(p.get("type", "unknown"), PATTERN_LABELS)
            steps = len(p.get("steps", []))
            tokens = p.get("estimated_extra_cost", {}).get("tokens", 0)
            evidence = "; ".join(p.get("evidence", [])[:3])
            ev_html = f"<code class='cvg-evidence-code'>{_esc(evidence)}</code>" if evidence else "—"
            parts.append(
                f"<tr><td>{ptype}</td><td>{steps}</td>"
                f"<td>{tokens:,}</td><td>{ev_html}</td></tr>"
            )
        parts.append("</tbody></table></div>")
        _PATTERN_GLOSSARY = [
            ("dead_end_branch",
             "Agent started a line of work and later abandoned it without any surviving effect."),
            ("reverted_and_rewritten",
             "Write that was overwritten or undone by a later write to the same file — instability."),
            ("iterative_refinement",
             "Repeated writes to the same file that gradually improved the result — possibly intentional."),
            ("broad_exploration",
             "Reads or searches that ranged far outside the files that actually needed changing."),
            ("error_recovery_overhead",
             "Extra steps the agent spent handling or working around tool errors."),
            ("redundant_search",
             "Back-to-back searches that duplicated or barely refined an earlier query."),
            ("ordering_inefficiency",
             "Correct actions performed in an order that cost extra steps (e.g., edit before reading)."),
            ("premature_validation",
             "Ran tests/build/lint before the necessary edits were in place."),
        ]
        parts.append(
            "<details class='cvg-glossary'>"
            f"<summary>{ui_text('Pattern definitions')}</summary>"
            "<p class='cvg-glossary-intro'>"
            + ui_text('Each row is a cluster of unmatched compared-agent actions attributed to one pattern. '
                      'Pattern meanings:')
            + "</p><ul class='cvg-glossary-list'>"
        )
        for name, desc in _PATTERN_GLOSSARY:
            parts.append(
                f"<li><b>{label_html(name, PATTERN_LABELS)}</b> &mdash; {ui_text(desc)}</li>"
            )
        parts.append("</ul></details>")

    # ── Anchor analysis (external anchor mode only) ──────────
    # Brings the HTML report to parity with the CLI's anchor section.
    if anchor_analysis:
        parts.append(build_anchor_analysis_html(anchor_analysis))

    # Wrapper close
    parts.append("</div>")

    return "\n".join(parts)
