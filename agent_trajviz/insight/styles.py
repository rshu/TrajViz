"""Centralized CSS constants for the Insight UI."""

from pygments.formatters import HtmlFormatter as _HtmlFormatter
from agent_trajviz.converge.styles import CONVERGE_CSS as _CONVERGE_CSS

_pygments_css = _HtmlFormatter(style="github-dark").get_style_defs(".wf-code-hl")

# Theme tokens live here, once, and are emitted three times: in `:root` (light,
# the dashboard default), inside `@media (prefers-color-scheme: dark)` (the
# dashboard following the OS), and under `html.tv-theme-light` /
# `html.tv-theme-dark` for a surface that DECLARES its theme. The exported
# report is the second kind — it sets the class on <html> and must not inherit
# the reader's OS preference, or a dark export renders dark charts on light
# chrome. `html.tv-theme-*` has specificity (0,1,1) against `:root`'s (0,1,0),
# so it wins both inside and outside the media query with no `!important`, and
# the live dashboard never sets either class.
_LIGHT_TOKENS = """
    --ov-bg: #f6f8fc;
    --ov-card: #ffffff;
    --ov-border: #dce3ef;
    --ov-text: #0f172a;
    --ov-muted: #5b6473;
    --ov-accent: #1d4ed8;
    --ov-ai-accent: #4f46e5;
    --ov-success: #059669;
    --ov-success-text: #047857;
    --ov-warn: #b45309;
    --ov-risk: #ea580c;
    --ov-bad: #dc2626;
    /* Component-level light tokens */
    --ov-card-bg: linear-gradient(180deg, #ffffff 0%, #fbfdff 100%);
    --ov-card-shadow: rgba(15, 23, 42, 0.04);
    --ov-banner-bg: linear-gradient(135deg, #eaf2ff 0%, #effbf4 55%, #fffaf0 100%);
    --ov-banner-border: #c7d7f6;
    --ov-code-bg: #eef3ff;
    --ov-code-border: #dbe5ff;
    --ov-body-text: #1f2937;
    --ov-insight-bg: #f0f4ff;
    --ov-insight-border: #dbe5ff;
    --ov-insight-text: #374151;
    --ov-link-hover-bg: #eef3ff;
    --ov-anomaly-bg: #fef3c7;
    --ov-anomaly-border: #f59e0b;
    --ov-anomaly-text: #92400e;
    --ov-anomaly-hover: #fde68a;
    --ov-chart-ctrl-bg: #f3f6ff;
    --ov-table-header-bg: #f1f5f9;
    --ov-nav-bg: #f8fafc;
    --ov-acc-bg: #ffffff;
    /* Workflow card palette — calm whisper-tinted surfaces with crisp semantic badges */
    --wf-bg-user: #f5f9ff;
    --wf-border-user: #1e40af;
    --wf-bg-assistant: #fffdf7;
    --wf-border-assistant: #92400e;
    --wf-bg-error: #fff6f6;
    --wf-border-error: #dc2626;
    --wf-bg-system-error: #fff9f2;
    --wf-border-system-error: #d97706;
    --wf-bg-final: #f3fdf8;
    --wf-border-final: #059669;
    --wf-bg-tool: #fffcf5;
    --wf-border-tool: #d97706;
    --wf-bg-reasoning: #faf7ff;
    --wf-border-reasoning: #7c3aed;
    --wf-bg-default: #f8fafc;
    --wf-border-default: #6b7280;
    /* Foregrounds follow the badge fill, independently of its border hue. */
    --wf-badge-accent-ink: #ffffff;
    --wf-badge-warm-ink: #0f172a;
    --wf-label-error: #b91c1c;
    --wf-label-warm: #92400e;
    --wf-label-final: #065f46;
    --wf-label-default: #4b5563;
    --wf-card-border: #e5e7eb;
    --wf-meta-color: #6b7280;
    --wf-preview-color: #374151;
    --wf-connector-from: #d1d5db;
    --wf-connector-to: #e5e7eb;
    --wf-scroll-thumb: #cbd5e1;
    /* Metric-chip surface (formatting._metric_chip) */
    --ov-chip-bg: #f8fafc;
    --ov-chip-border: #e2e8f0;
    --ov-chip-label: #64748b;
    --ov-chip-value: #1e293b;
    --ov-chip-hint: #94a3b8;
    --ov-chip-good-bg: #f0fdf4;
    --ov-chip-good-border: #bbf7d0;
    --ov-chip-warn-bg: #fffbeb;
    --ov-chip-warn-border: #fde68a;
    --ov-chip-bad-bg: #fef2f2;
    --ov-chip-bad-border: #fecaca;
"""

_DARK_TOKENS = """
        /* Core tokens */
        --ov-bg: #1a1b2e;
        --ov-card: #1e1f33;
        --ov-border: #2d2f45;
        --ov-text: #e2e8f0;
        --ov-muted: #94a3b8;
        --ov-accent: #60a5fa;
        --ov-ai-accent: #818cf8;
        --ov-success: #34d399;
        --ov-success-text: #6ee7b7;
        --ov-warn: #fbbf24;
        --ov-risk: #fb923c;
        --ov-bad: #f87171;
        /* Component-level dark tokens */
        --ov-card-bg: linear-gradient(180deg, #1e1f33 0%, #1a1b2e 100%);
        --ov-card-shadow: rgba(0, 0, 0, 0.3);
        --ov-banner-bg: linear-gradient(135deg, #1e2a4a 0%, #1a2e2a 55%, #2a2418 100%);
        --ov-banner-border: #2d3a5c;
        --ov-code-bg: #161726;
        --ov-code-border: #2d2f45;
        --ov-body-text: #cbd5e1;
        --ov-insight-bg: #1a2040;
        --ov-insight-border: #2d3a5c;
        --ov-insight-text: #94a3b8;
        --ov-link-hover-bg: #1e2a4a;
        --ov-anomaly-bg: rgba(245,158,11,0.12);
        --ov-anomaly-border: rgba(245,158,11,0.3);
        --ov-anomaly-text: #fbbf24;
        --ov-anomaly-hover: rgba(245,158,11,0.2);
        --ov-chart-ctrl-bg: #1a2040;
        --ov-table-header-bg: #1e2040;
        --ov-nav-bg: #161726;
        --ov-acc-bg: #1e1f33;
        /* Workflow card palette (dark) */
        --wf-bg-user: rgba(30,64,175,0.15);
        --wf-border-user: #60a5fa;
        --wf-bg-assistant: rgba(245,158,11,0.1);
        --wf-border-assistant: #fbbf24;
        --wf-bg-error: rgba(220,38,38,0.12);
        --wf-border-error: #f87171;
        --wf-bg-system-error: rgba(217,119,6,0.12);
        --wf-border-system-error: #fbbf24;
        --wf-bg-final: rgba(5,150,105,0.12);
        --wf-border-final: #34d399;
        --wf-bg-tool: rgba(217,119,6,0.1);
        --wf-border-tool: #fbbf24;
        --wf-bg-reasoning: rgba(124,58,237,0.12);
        --wf-border-reasoning: #a78bfa;
        --wf-bg-default: rgba(107,114,128,0.1);
        --wf-border-default: #6b7280;
        --wf-badge-accent-ink: #0f172a;
        --wf-badge-warm-ink: #0f172a;
        --wf-label-error: #f87171;
        --wf-label-warm: #fbbf24;
        --wf-label-final: #34d399;
        --wf-label-default: #cbd5e1;
        --wf-card-border: #2d2f45;
        --wf-meta-color: #94a3b8;
        --wf-preview-color: #cbd5e1;
        --wf-connector-from: #374151;
        --wf-connector-to: #2d2f45;
        --wf-scroll-thumb: #4b5563;
        /* Metric-chip surface (dark) */
        --ov-chip-bg: #1e1f33;
        --ov-chip-border: #2d2f45;
        --ov-chip-label: #94a3b8;
        --ov-chip-value: #e2e8f0;
        --ov-chip-hint: #7c8899;
        --ov-chip-good-bg: rgba(5,150,105,0.12);
        --ov-chip-good-border: rgba(52,211,153,0.35);
        --ov-chip-warn-bg: rgba(245,158,11,0.12);
        --ov-chip-warn-border: rgba(251,191,36,0.35);
        --ov-chip-bad-bg: rgba(220,38,38,0.12);
        --ov-chip-bad-border: rgba(248,113,113,0.35);
"""

# Dark component rules (not tokens), with a `%(s)s` slot for the scope prefix.
_DARK_COMPONENTS = """
    %(s)s.diag-rc-primary {
        background: rgba(220,38,38,0.1); border-color: rgba(220,38,38,0.3);
        color: #fca5a5;
    }
    %(s)s.diag-rc-primary:hover { background: rgba(220,38,38,0.15); }
    /* Workflow headers choose their foreground from the active fill tokens. */
    %(s)s.dp-diff-pre { background: #0d1117; }
    %(s)s.filter-chip { background: var(--ov-card); color: var(--ov-muted); }
    %(s)s.filter-chip:hover { background: var(--ov-link-hover-bg); }
    %(s)s.filter-chip.chip-active { background: var(--ov-accent); color: #0f172a; }
"""


APP_CSS = """
/* CJK and non-Latin font fallback */
.gradio-container, .gradio-container * {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI',
        'Noto Sans SC', 'Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei',
        'Hiragino Sans GB', 'Noto Sans JP', 'Noto Sans KR', sans-serif;
}
:root {
    color-scheme: light;
    --body-background-fill: #f6f8fc;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f8fafc;
    --border-color-primary: #dce3ef;
""" + _LIGHT_TOKENS + """
}
/* Header stays clear of the right-edge analysis control. */
.tv-header {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 12px;
    padding-right: 190px;
    margin-bottom: 4px;
}
.tv-brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--ov-text);
}
.tv-brand::before {
    content: "";
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
    flex-shrink: 0;
}
.tv-subtitle {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--ov-muted);
    letter-spacing: -0.005em;
}
/* Gradio repeats elem_classes on the block and its inner prose wrapper. */
.app-title > .html-container,
.summary-banner > .html-container,
.overview-kpi-strip > .html-container { padding: 0; }
.app-title.prose,
.overview-kpi-strip.prose { margin: 0; }
.summary-banner.prose {
    padding: 0 !important;
    margin: 0 !important;
    border: 0;
    border-radius: 0;
    background: transparent;
    box-shadow: none;
}
/* Settings uses the sidebar's width, independently of the page viewport. */
#app-settings {
    gap: 16px;
    min-width: 0;
}
#app-settings .settings-intro,
#app-settings .settings-status,
#app-settings .settings-check {
    padding: 0 !important;
}
#app-settings .settings-intro p,
#app-settings .settings-status p { margin: 0; line-height: 1.5; }
#app-settings .settings-intro,
#app-settings .settings-status { color: var(--body-text-color, #334155); opacity: 0.75; }
#app-settings .settings-field-row {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(min(100%, 200px), 1fr));
    align-items: start;
    gap: 16px;
}
#app-settings .settings-field-row > .column { min-width: 0 !important; }
#app-settings .form {
    background: transparent;
    border: 0;
    box-shadow: none;
    min-width: 0 !important;
    overflow: visible !important;
}
#app-settings .settings-check { background: transparent; border: 0; box-shadow: none; }
#app-settings .settings-field {
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    min-width: 0 !important;
    overflow: visible !important;
}
#app-settings .settings-field > .container {
    display: flex;
    flex-direction: column;
    gap: 6px;
}
#app-settings .settings-field [data-testid="block-info"] {
    order: 0;
    min-height: 20px;
    line-height: 20px;
    margin: 0;
    font-weight: 550;
}
#app-settings .settings-field .input-container,
#app-settings .settings-field input[type="number"],
#app-settings .settings-field > .container > .wrap { order: 1; }
#app-settings .settings-field .info-text,
#app-settings .settings-check .info-text {
    order: 2;
    margin: 0;
    font-size: 12px;
    line-height: 1.45;
    color: var(--body-text-color, #334155);
    opacity: 0.75;
}
#app-settings .settings-field textarea,
#app-settings .settings-field input[type="password"],
#app-settings .settings-field input[type="number"] {
    box-sizing: border-box;
    height: 42px !important;
    min-height: 42px !important;
    padding: 10px 12px !important;
}
#app-settings .settings-field > .container > .wrap {
    box-sizing: border-box;
    min-height: 42px;
    display: flex;
    align-items: center;
}
#app-settings .settings-field .wrap-inner { width: 100%; }
#app-settings .settings-options { padding: 12px !important; }
#app-settings .settings-options > [data-testid="accordion-content"] > .column { gap: 16px; }
#app-settings .settings-actions { gap: 16px; flex-wrap: wrap; }
#app-settings .settings-test-row { align-items: center; }
#app-settings button.settings-test-action { min-height: 42px; border-radius: 8px; width: 100%; }
#app-settings .settings-test-status,
#app-settings .settings-test-status > .html-container { padding: 0 !important; }
.settings-connection-result {
    padding: 10px 12px;
    border: 1px solid var(--border-color-primary, #dce3ef);
    border-radius: 8px;
    color: var(--body-text-color, #334155);
    font-size: 12px;
    line-height: 1.5;
    overflow-wrap: anywhere;
}
.settings-connection-result.is-success { color: #166534; background: #f0fdf4; border-color: #bbf7d0; }
.settings-connection-result.is-error { color: #991b1b; background: #fef2f2; border-color: #fecaca; }
.settings-connection-result.is-testing { color: #1e40af; background: #eff6ff; border-color: #bfdbfe; }
#app-settings button.settings-action {
    font-size: 13px !important;
    padding: 10px 14px !important;
    min-height: 42px;
    border-radius: 8px;
    flex: 1 1 180px !important;
    min-width: 0 !important;
}
/* Type scale */
h2, .section-header { font-size: 18px; font-weight: 700; }
h3, .card-header { font-size: 14px; font-weight: 600; }
body, p, td, li { font-size: 13px; font-weight: 400; }
.muted, .ov-kpi-sub, .wf-meta { font-size: 12px; }

.summary-banner {
    background: var(--ov-banner-bg);
    border: 1px solid var(--ov-banner-border);
    border-radius: 8px;
    box-shadow: 0 1px 4px rgba(24, 47, 89, 0.06);
    padding: 10px 16px;
    margin-bottom: 12px;
    font-size: 13px;
    line-height: 1.5;
}
.summary-banner p { margin: 1px 0 !important; }
.overview-card {
    background: var(--ov-card-bg);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    box-shadow: 0 2px 8px var(--ov-card-shadow);
    padding: 14px 16px;
    min-height: 120px;
    margin-bottom: 20px;
}
.overview-card h3,
.overview-card h4 {
    color: var(--ov-text);
    margin-top: 0.1em;
}
.overview-card p,
.overview-card li,
.overview-card td {
    color: var(--ov-body-text);
}
.overview-card code {
    background: var(--ov-code-bg);
    border: 1px solid var(--ov-code-border);
    border-radius: 5px;
    padding: 1px 5px;
}
.overview-kpi-strip {
    margin: 4px 0 20px 0;
}
/* OpenUI-inspired unified KPI strip: one calm surface with inset dotted dividers. */
.ov-kpi-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 16px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.05), 0 1px 2px -2px rgba(15, 23, 42, 0.03);
    overflow: hidden;
}
.ov-kpi-card {
    position: relative;
    display: flex;
    flex-direction: column;
    min-width: 0;
    background: transparent;
    border: 0;
    border-radius: 0;
    padding: 16px 18px 14px;
    box-shadow: none;
    transition: background-color 0.15s ease;
}
.ov-kpi-card + .ov-kpi-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 16px;
    bottom: 16px;
    border-left: 1px dotted color-mix(in srgb, var(--ov-text) 16%, transparent);
    pointer-events: none;
}
.ov-kpi-card--issues {
    cursor: pointer;
}
.ov-kpi-card--issues:focus-visible {
    outline: 2px solid var(--ov-accent, #1d4ed8);
    outline-offset: -2px;
}
.ov-kpi-card--issues:hover {
    background: color-mix(in srgb, var(--ov-text) 2.5%, transparent);
}
.ov-kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 6px;
}
.ov-kpi-label {
    color: var(--ov-muted);
    font-size: 12.5px;
    font-weight: 550;
    letter-spacing: -0.005em;
    line-height: 1.25;
}
.ov-kpi-label[data-help] {
    display: inline-block;
    width: fit-content;
    border-bottom: 1px dotted transparent;
    padding-bottom: 1px;
    transition: border-color 0.15s ease, color 0.15s ease;
}
.ov-kpi-label[data-help]:hover {
    color: var(--ov-text);
    border-bottom-color: color-mix(in srgb, var(--ov-muted) 65%, transparent);
}
/* OpenUI geometric status indicators (colorblind-safe: circle good, triangle warn, diamond bad). */
.ov-kpi-status-shape {
    flex: none;
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: var(--ov-muted);
}
.ov-kpi-status-shape[data-status="good"] {
    background: var(--ov-success);
}
.ov-kpi-status-shape[data-status="warn"] {
    width: 9px;
    height: 8px;
    border-radius: 0;
    clip-path: polygon(50% 0, 100% 100%, 0 100%);
    background: var(--ov-warn);
}
.ov-kpi-status-shape[data-status="bad"] {
    border-radius: 0;
    clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%);
    background: var(--ov-bad);
}
.ov-kpi-value {
    color: var(--ov-text);
    font-size: 26px;
    font-weight: 650;
    letter-spacing: -0.025em;
    line-height: 1.12;
    font-variant-numeric: tabular-nums;
}
.ov-kpi-sub {
    color: var(--ov-muted);
    font-size: 12px;
    margin-top: 4px;
    font-variant-numeric: tabular-nums;
}
.ov-kpi-split-bar {
    display: flex;
    gap: 2px;
    height: 6px;
    margin-bottom: 5px;
    border-radius: 999px;
    overflow: hidden;
}
.ov-kpi-split-bar > span {
    flex-basis: 0;
    min-width: 3px;
    border-radius: 2px;
}
.ov-kpi-meter-track {
    height: 6px;
    margin-top: 8px;
    border-radius: 999px;
    background: color-mix(in srgb, var(--ov-text) 8%, transparent);
    overflow: hidden;
}
.ov-kpi-meter-fill {
    height: 100%;
    border-radius: 999px;
    transition: width 0.2s ease;
}
.ov-kpi-verdict-note {
    font-size: 11.5px;
    line-height: 1.35;
    margin-top: 6px;
    color: var(--ov-muted);
}
.ov-kpi-verdict-note[data-status="bad"] {
    color: var(--ov-bad);
}
.ov-kpi-verdict-note[data-status="warn"] {
    color: var(--ov-warn);
}
.ov-kpi-breakdown {
    margin-top: 7px;
    display: flex;
    flex-direction: column;
    gap: 3px;
    max-height: 7.2em;
    overflow-y: auto;
}
.ov-kpi-breakdown-row {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 11.5px;
    line-height: 1.28;
    min-width: 0;
}
.ov-kpi-breakdown-swatch {
    width: 7px;
    height: 7px;
    border-radius: 2px;
    flex-shrink: 0;
}
.ov-kpi-breakdown-name {
    flex: 1;
    min-width: 0;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    font-weight: 550;
}
.ov-kpi-breakdown-count {
    flex-shrink: 0;
    font-variant-numeric: tabular-nums;
    color: var(--ov-text);
    font-weight: 600;
}

.insight-step-link {
    color: var(--ov-accent);
    text-decoration: underline;
    text-decoration-style: dotted;
    cursor: pointer;
    font-weight: 600;
}
.insight-step-link:hover {
    text-decoration-style: solid;
    background: var(--ov-link-hover-bg);
    border-radius: 3px;
    padding: 0 2px;
}
/* Workflow count */
.wf-count {
    font-size: 12px;
    color: var(--ov-muted);
    padding: 4px 0 8px 0;
    font-weight: 600;
}
.per-message-acc {
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    background: var(--ov-acc-bg);
    margin-bottom: 20px;
    transition: background 0.15s, box-shadow 0.15s;
}
.per-message-acc:hover {
    box-shadow: 0 2px 10px rgba(15, 23, 42, 0.06);
}
.detail-panel {
    position: sticky; top: 12px;
    max-height: 78vh; overflow-y: auto;
    scrollbar-width: thin;
}
#wf-detail-content {
    text-align: left;
}

/* KPI card verdict indicators live inside .ov-kpi-status-shape and subtle meters */
.ov-kpi-card[data-status="good"],
.ov-kpi-card[data-status="warn"],
.ov-kpi-card[data-status="bad"] {
    border-left: 0;
}
/* ===== Detail-panel (dp-*) — OpenUI inspector card & KeyValues table ===== */
.dp-header {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding: 11px 14px;
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    margin-bottom: 12px;
    font-size: 13.5px;
    font-weight: 650;
    letter-spacing: -0.01em;
    color: var(--ov-text);
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.04);
}
.dp-header-title {
    color: inherit;
    font-weight: 650;
}
.dp-header .dp-badge {
    display: inline-block;
    font-size: 10.5px;
    font-weight: 650;
    padding: 2px 8px;
    border-radius: 6px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    background: transparent;
}
.gradio-container .dp-meta-table,
.dp-meta-table {
    width: 100%;
    border-collapse: separate !important;
    border-spacing: 0 !important;
    font-size: 12.5px;
    font-variant-numeric: tabular-nums;
    margin-bottom: 14px;
    background: var(--ov-card);
    border: 1px solid var(--ov-border) !important;
    border-radius: 12px;
    overflow: hidden;
}
.gradio-container .dp-meta-table tr,
.dp-meta-table tr {
    border: 0 !important;
    background: transparent !important;
}
.gradio-container .dp-meta-table tr:hover td,
.dp-meta-table tr:hover td {
    background: color-mix(in srgb, var(--ov-text) 2.5%, transparent);
}
.gradio-container .dp-meta-table td,
.dp-meta-table td {
    padding: 7px 12px;
    border: 0 !important;
    border-bottom: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent) !important;
    color: var(--ov-body-text);
}
.gradio-container .dp-meta-table tr:last-child td,
.dp-meta-table tr:last-child td {
    border-bottom: 0 !important;
}
.dp-meta-table td:first-child {
    font-weight: 550;
    font-size: 12px;
    color: var(--ov-muted);
    white-space: nowrap;
    width: 108px;
}
.dp-meta-table code {
    background: color-mix(in srgb, var(--ov-text) 4.5%, var(--ov-card));
    border: 1px solid var(--ov-border);
    border-radius: 5px;
    padding: 1px 6px;
    font-size: 11px;
}
.dp-section {
    border-left: 3px solid var(--ov-border);
    background: var(--ov-card);
    border-radius: 0 8px 8px 0;
    padding: 10px 14px;
    margin-bottom: 8px;
}
.dp-section-title {
    font-size: 13px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.5px;
    margin: 0 0 6px 0;
    color: var(--ov-muted);
}
.dp-section-text { border-left-color: var(--wf-border-assistant); }
.dp-section-reasoning { border-left-color: var(--wf-border-reasoning); }
.dp-section-tool { border-left-color: var(--wf-border-tool); }
.dp-section-tool-error { border-left-color: var(--wf-border-error); }
.dp-section-patch { border-left-color: var(--wf-border-final); }
.dp-section-snapshot { border-left-color: var(--wf-border-default); }
.dp-details {
    background: var(--ov-code-bg);
    border: 1px solid var(--ov-code-border);
    border-radius: 8px;
    margin: 6px 0;
    font-size: 12px;
}
.dp-details summary {
    padding: 6px 12px;
    cursor: pointer;
    font-weight: 600;
    font-size: 12px;
    color: var(--ov-accent);
    user-select: none;
}
.dp-details[open] summary {
    border-bottom: 1px solid var(--ov-code-border);
}
.dp-details-body {
    padding: 8px 12px;
    overflow-x: auto;
    max-height: 400px;
    overflow-y: auto;
}
.dp-details-body pre {
    margin: 0;
    font-size: 11px;
    line-height: 1.5;
    white-space: pre-wrap;
    word-break: break-word;
    color: var(--ov-body-text);
}
.dp-tool-header {
    font-size: 13px;
    font-weight: 600;
    margin: 0 0 4px 0;
    color: var(--ov-text);
}
.dp-tool-meta {
    font-size: 11px;
    color: var(--ov-muted);
    margin-bottom: 6px;
}
.dp-content {
    font-size: 13px;
    line-height: 1.6;
    color: var(--ov-body-text);
    white-space: pre-wrap;
    word-break: break-word;
}
/* Diff rendering */
.dp-diff-toggle { margin-top: 8px; }
.dp-diff-toggle > summary {
    cursor: pointer; font-weight: 600; font-size: 12px;
    color: var(--ov-accent); padding: 4px 0; user-select: none;
}
.dp-diff-content { margin-top: 4px; }
.dp-diff-file { margin-bottom: 6px; }
.dp-diff-file > summary {
    cursor: pointer; font-size: 12px; font-weight: 600;
    color: var(--ov-body-text); padding: 4px 8px;
    background: var(--ov-code-bg); border-radius: 4px;
}
.dp-diff-pre {
    margin: 4px 0 0; padding: 8px 12px; font-size: 11px;
    line-height: 1.5; background: #0d1117; border-radius: 6px;
    overflow-x: auto; color: #c9d1d9;
}
.dp-diff-pre code { font-family: 'Fira Code','Consolas',monospace; white-space: pre; display: block; }
.diff-add { background: rgba(46,160,67,0.15); color: #3fb950; display: block; }
.diff-del { background: rgba(248,81,73,0.15); color: #f85149; display: block; }
.diff-hunk { color: #79c0ff; font-style: italic; display: block; }
.diff-ctx { color: #8b949e; display: block; }

/* ===== Filter chips — OpenUI quiet FilterBar aesthetic ===== */
.filter-panel {
    display: flex; flex-direction: column; gap: 7px;
    position: sticky; top: 0; z-index: 10;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    padding: 10px 12px;
}
.wf-toolbar .filter-panel {
    position: static;
    background: transparent;
    border: 0;
    border-radius: 0;
    padding: 0 6px;
}
.filter-group {
    display: flex; align-items: center; gap: 10px;
    min-height: 30px;
}
.filter-group + .filter-group {
    padding-top: 7px;
    border-top: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
}
.filter-group-label {
    flex: 0 0 108px;
    color: var(--ov-text);
    font-size: 12px;
    font-weight: 600;
    line-height: 1.25;
}
.filter-group-label span {
    display: block;
    margin-top: 1px;
    color: var(--ov-muted);
    font-size: 10px;
    font-weight: 400;
}
.filter-options {
    display: flex; align-items: center; gap: 6px; flex-wrap: wrap;
}
.filter-chip {
    display: inline-flex; align-items: center;
    height: 28px;
    padding: 0 11px; border-radius: 999px;
    font-size: 12px; font-weight: 550; cursor: pointer;
    font-family: inherit; line-height: 1.2;
    border: 1px solid color-mix(in srgb, var(--ov-text) 12%, transparent);
    background: var(--ov-card); color: var(--ov-muted);
    transition: background 0.15s ease, border-color 0.15s ease, color 0.15s ease;
    user-select: none;
}
.filter-chip:hover {
    border-color: color-mix(in srgb, var(--ov-text) 24%, transparent);
    background: color-mix(in srgb, var(--ov-text) 3.5%, var(--ov-card));
    color: var(--ov-text);
}
.filter-chip:focus-visible {
    outline: 2px solid var(--ov-accent);
    outline-offset: 1px;
}
.filter-chip.chip-active {
    background: #0f172a; color: #ffffff;
    border-color: #0f172a;
}
.filter-chip-all.chip-active {
    background: #475569;
    border-color: #475569;
    color: #ffffff;
}
@keyframes filterRequiredPulse {
    0%, 100% { background: transparent; }
    50% { background: rgba(239, 68, 68, 0.10); }
}
.filter-group-attention {
    border-radius: 6px;
    animation: filterRequiredPulse 0.9s ease;
}

/* ===== Agent summary cards — OpenUI hairline cards ===== */
.agent-cards-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px;
    padding: 8px 0;
}
.agent-card {
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 16px;
    padding: 16px 18px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
}
.agent-card-header {
    display: flex;
    align-items: center;
    gap: 8px;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
}
.agent-card-dot {
    width: 9px;
    height: 9px;
    border-radius: 3px;
    flex: none;
}
.agent-card-label {
    font-weight: 650;
    font-size: 14px;
    letter-spacing: -0.01em;
    color: var(--ov-text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}
.agent-card-steps {
    font-size: 12px;
    color: var(--ov-muted);
    margin-left: auto;
    white-space: nowrap;
    font-variant-numeric: tabular-nums;
}
.agent-card-spawn {
    font-size: 11.5px;
    margin-bottom: 10px;
}
.agent-card-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px 14px;
}
.agent-kpi-val {
    display: block;
    font-size: 16px;
    font-weight: 650;
    letter-spacing: -0.015em;
    font-variant-numeric: tabular-nums;
    color: var(--ov-text);
    line-height: 1.25;
}
.agent-kpi-label {
    display: block;
    font-size: 11px;
    color: var(--ov-muted);
    margin-top: 2px;
}

/* ===== TOC sidebar ===== */
.wf-toc-sidebar {
    width: 172px; max-width: 100%; max-height: 70vh; overflow-y: auto;
    position: sticky; top: 12px;
    background: var(--ov-card); border: 1px solid var(--ov-border);
    border-radius: 14px; padding: 10px 8px;
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.04);
    scrollbar-width: thin; scrollbar-color: var(--wf-scroll-thumb) transparent;
}
.wf-toc-sidebar.toc-hidden { display: none; }
.toc-title {
    font-size: 11px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.7px; color: var(--ov-muted); padding: 4px 6px 8px;
}
.toc-entry {
    display: flex; align-items: center; gap: 4px;
    padding: 4px 6px; border-radius: 6px; cursor: pointer;
    font-size: 11px; transition: background 0.1s;
}
.toc-entry:hover { background: var(--ov-link-hover-bg); }
.toc-num { font-weight: 700; color: var(--ov-text); flex-shrink: 0; min-width: 4ch; }
#wf-toc-container .toc-entry { padding-inline: 3px; }
#wf-toc-container .toc-entry .wf-badge {
    min-width: 0; font-size: 9px !important; padding-inline: 4px !important;
    margin-right: 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
#wf-toc-container .toc-entry[aria-current="step"] {
    background: var(--ov-link-hover-bg); box-shadow: inset 3px 0 var(--ov-accent);
}
.wf-navigation-controls { align-items: center !important; }
.wf-navigation-controls > button { font-size: 13px; min-height: 40px; }
#wf-window .wf-select-step {
    font: inherit; font-size: 11px; font-weight: 700; border: 1px solid transparent;
    cursor: pointer; min-width: 32px; min-height: 24px;
}
/* Read by assistive technology, never shown: names a step control's exact position. */
.wf-sr-only {
    position: absolute; width: 1px; height: 1px; padding: 0; margin: -1px;
    overflow: hidden; clip: rect(0, 0, 0, 0); clip-path: inset(50%);
    white-space: nowrap; border: 0; text-transform: none;
}
#wf-window .wf-select-step:focus-visible,
#wf-toc-container .toc-entry:focus-visible,
#wf-selected-step-heading:focus-visible {
    outline: 2px solid var(--ov-accent); outline-offset: 2px;
}
#wf-selected-step-heading {
    margin: 0 0 8px; font-size: 14px;
}

/* ===== Upload workbench card styling ===== */
.upload-row {
    background: var(--ov-card) !important;
    border: 1px solid var(--ov-border) !important;
    border-radius: 14px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 4px 14px rgba(15, 23, 42, 0.03) !important;
    padding: 14px 16px !important;
    margin-bottom: 14px !important;
    gap: 10px !important;
    box-sizing: border-box !important;
    max-width: 100% !important;
}
.upload-row > .row,
.upload-row .row {
    align-items: flex-start !important;
    gap: 12px !important;
    min-width: 0 !important;
}
.upload-row .column,
.upload-row .form {
    min-width: 0 !important;
}
.upload-row .file-upload, .upload-row .upload-button {
    min-height: auto !important;
}
/* Format dropdown: align to top, clean borderless container inside the workbench card */
.upload-row > .row > .form:first-child {
    align-self: flex-start !important;
    margin-top: 0 !important;
}
/* Keep Gradio's floating top-left file label pill clear of the upload icon and copy */
.upload-row button[aria-dropeffect="copy"] {
    padding: 26px 12px 14px !important;
    border: 1.5px dashed #cbd5e1 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}
.upload-row button[aria-dropeffect="copy"]:hover {
    border-color: var(--ov-accent) !important;
    background: #f0f5ff !important;
}
.upload-row button[aria-label*="upload"] .wrap,
.upload-row button[aria-dropeffect="copy"] .wrap {
    font-size: 12.5px !important;
    gap: 2px !important;
}
.upload-row button[aria-label*="upload"] .icon-wrap,
.upload-row button[aria-dropeffect="copy"] .icon-wrap {
    transform: scale(0.8);
    margin-bottom: 0 !important;
}
/* Compact load buttons — clean left-aligned action rhythm */
.upload-row button.primary, .upload-row button.secondary {
    flex-grow: 0 !important;
    max-width: 190px !important;
    align-self: flex-start !important;
    margin-top: 4px !important;
}

/* File-interaction timeline: grow with Plotly's layout.height so every
   file row is visible in Diagnostics. Do not force Plotly graph divs to
   height:auto — that overrides the pixel height and squashes the scatter.
   Gradio's Plotly wrapper also sets autosize + Plots.resize(); a small
   JS expander in insight.build_ui restores the intended height. */
.resizable-chart {
    min-height: 0 !important;
    max-height: none !important;
    height: auto !important;
    overflow: visible !important;
    resize: none;
    border-bottom: none;
    cursor: default;
}
.resizable-chart > .wrap,
.resizable-chart .wrap,
.resizable-chart .plot-container {
    height: auto !important;
    max-height: none !important;
    overflow: visible !important;
}

/* ===== Responsive breakpoints ===== */
@media (max-width: 768px) {
    /* Workflow two-column stacks to single column */
    .detail-panel {
        position: relative !important;
        top: auto !important;
        max-height: none !important;
    }
    /* KPI strip: 2 columns on tablet with subtle row dividers */
    .ov-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
        gap: 0 !important;
    }
    .ov-kpi-card:nth-child(odd)::before {
        display: none;
    }
    .ov-kpi-card:nth-child(n+3) {
        border-top: 1px dotted color-mix(in srgb, var(--ov-text) 16%, transparent);
    }
    .ov-kpi-card:last-child:nth-child(odd) {
        grid-column: 1 / -1;
    }
}
@media (max-width: 480px) {
    .filter-group {
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
    }
    .filter-group-label {
        flex-basis: auto;
    }
    .filter-summary {
        align-items: flex-start;
        gap: 8px;
    }
    /* KPI cards: smaller text */
    .ov-kpi-value { font-size: 20px !important; }
    .ov-kpi-label { font-size: 11.5px !important; }
    .ov-kpi-sub { font-size: 11px !important; }
    .ov-kpi-card { padding: 12px 12px 10px !important; }
    /* Two-column unified KPI strip on small screens */
    .ov-kpi-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr)) !important;
    }
    /* Detail panel not sticky */
    .detail-panel {
        position: relative !important;
        top: auto !important;
        max-height: none !important;
    }
    /* Summary banner compact */
    .summary-banner {
        padding: 10px 14px !important;
        border-radius: 10px !important;
    }
    /* Workflow cards compact */
    .wf-container { max-width: 100% !important; }
}

/* ===== Tooltip styles (pure CSS via data-help attribute) ===== */
[data-help] {
    position: relative;
    cursor: help;
    border-bottom: 1px dotted var(--ov-muted);
}
[data-help]::after {
    content: attr(data-help);
    position: absolute;
    bottom: calc(100% + 6px);
    left: 50%;
    transform: translateX(-50%);
    background: #1e293b;
    color: #f1f5f9;
    font-size: 11px;
    font-weight: 400;
    line-height: 1.4;
    padding: 6px 10px;
    border-radius: 6px;
    white-space: normal;
    width: max-content;
    max-width: 260px;
    z-index: 100;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.15s;
    box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    text-transform: none;
    letter-spacing: normal;
}
[data-help]::before {
    content: '';
    position: absolute;
    bottom: calc(100% + 2px);
    left: 50%;
    transform: translateX(-50%);
    border: 4px solid transparent;
    border-top-color: #1e293b;
    z-index: 100;
    pointer-events: none;
    opacity: 0;
    transition: opacity 0.15s;
}
[data-help]:hover::after,
[data-help]:hover::before {
    opacity: 1;
}

/* ===== Section subtitle ===== */
.section-subtitle {
    font-size: 13px;
    color: var(--ov-muted);
    font-weight: 400;
    margin: -8px 0 12px 0;
    font-style: italic;
}

/* Shown under Token Usage by Step until a bar is clicked. */
.tv-token-hint {
    margin: 4px 0 10px;
    padding: 8px 12px;
    border: 1px solid var(--ov-insight-border);
    border-radius: 8px;
    background: var(--ov-insight-bg);
    color: var(--ov-text);
    font-size: 13px;
    line-height: 1.45;
}

/* ===== Overview Contents section guide (summary + hover panel) ===== */
.section-guide {
    position: relative;
    display: flex;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 4px 12px;
    margin: -8px 0 12px 0;
    font-size: 13px;
    color: var(--ov-muted);
}
.section-guide-tip {
    outline: none;
}
.section-guide-trigger {
    font-size: 12px;
    font-weight: 600;
    color: var(--ov-accent, #1d4ed8);
    border-bottom: 1px dotted currentColor;
    cursor: help;
    white-space: nowrap;
}
.section-guide-tip:focus-visible .section-guide-trigger {
    outline: 2px solid var(--ov-accent, #1d4ed8);
    outline-offset: 2px;
}
/* Anchored to .section-guide (not the trigger) so it never runs off the right
   edge; padding-top bridges the gap so the pointer can move into the panel. */
.section-guide-pop {
    display: none;
    position: absolute;
    top: 100%;
    left: 0;
    z-index: 1000;
    width: min(640px, 100%);
    padding-top: 6px;
}
.section-guide-tip:hover .section-guide-pop,
.section-guide-tip:focus-within .section-guide-pop {
    display: block;
}
.section-guide-panel {
    padding: 12px 14px;
    background: var(--ov-card);
    color: var(--ov-text);
    border: 1px solid var(--ov-border);
    border-radius: 8px;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.18);
    font-size: 13px;
    line-height: 1.65;
}
.section-guide-heading {
    font-size: 12px;
    font-weight: 700;
    color: var(--ov-muted);
    margin: 0 0 4px;
}
.section-guide-charts {
    margin: 0 0 10px;
    padding-left: 18px;
}
.section-guide-chart {
    margin: 0 0 4px;
}
.section-guide-chart-name {
    font-weight: 600;
}
.section-guide-example {
    margin: 0;
}

/* ===== Detail panel tabs ===== */
.dp-tabs {
    position: sticky;
    top: 0;
    z-index: 6;
    display: flex;
    gap: 0;
    background: var(--ov-card);
    border-bottom: 2px solid var(--ov-border);
    margin-bottom: 12px;
}
.dp-tab {
    padding: 6px 16px;
    font-size: 12px;
    font-weight: 600;
    cursor: pointer;
    color: var(--ov-muted);
    border-bottom: 2px solid transparent;
    margin-bottom: -2px;
    transition: color 0.15s, border-color 0.15s;
    user-select: none;
}
.dp-tab:hover {
    color: var(--ov-text);
}
.dp-tab.dp-tab-active {
    color: var(--ov-accent);
    border-bottom-color: var(--ov-accent);
}
.dp-tab-content {
    display: none;
}
.dp-tab-content.dp-tab-visible {
    display: block;
}
.dp-metrics-unavailable {
    display: flex;
    align-items: flex-start;
    gap: 12px;
    margin: 12px 0;
    padding: 16px;
    color: var(--ov-insight-text);
    background: var(--ov-insight-bg);
    border: 1px solid var(--ov-insight-border);
    border-radius: 10px;
}
.dp-metrics-unavailable-icon {
    display: inline-flex;
    flex: 0 0 24px;
    align-items: center;
    justify-content: center;
    width: 24px;
    height: 24px;
    color: white;
    background: #64748b;
    border-radius: 50%;
    font-size: 13px;
    font-weight: 700;
    font-family: Georgia, serif;
}
.dp-metrics-unavailable-title {
    margin-bottom: 4px;
    color: var(--ov-text);
    font-size: 13px;
    font-weight: 700;
}
.dp-metrics-unavailable-description {
    font-size: 12px;
    line-height: 1.5;
}
.dp-metrics-unavailable-fields {
    margin-top: 6px;
    color: var(--ov-muted);
    font-size: 11px;
    line-height: 1.5;
}

/* ===== Breadcrumb ===== */
.dp-breadcrumb {
    font-size: 11px;
    color: var(--ov-muted);
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 4px;
}
.dp-breadcrumb span {
    cursor: pointer;
    color: var(--ov-accent);
}
.dp-breadcrumb span:hover {
    text-decoration: underline;
}

/* ===== Filter summary bar ===== */
#wf-filter-hidden,
#wf-navigation-request,
.form:has(> #wf-filter-hidden) {
    display: none !important;
}
.toc-entry[type="button"] {
    display: flex;
    width: 100%;
    border: 0;
    background: transparent;
    color: inherit;
    text-align: left;
    cursor: pointer;
}
/* Workflow load record: always mounted for its script, never shown. */
#wf-load-record {
    display: none !important;
}
/* Overview → AI sidebar bridge (Gradio must mount these; hide visually). */
#tv-issue-ask,
#tv-issue-ask-btn {
    display: none !important;
}

.filter-summary {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 4px 12px;
    font-size: 12px;
    color: var(--ov-muted);
    background: var(--ov-insight-bg);
    border: 1px solid var(--ov-insight-border);
    border-radius: 8px;
    margin: 4px 0 8px 0;
}
.filter-summary .reset-filters {
    cursor: pointer;
    color: var(--ov-accent);
    font-weight: 600;
    font-size: 11px;
    font-family: inherit;
    border: 0;
    padding: 2px 0;
    background: transparent;
}
.filter-summary .reset-filters:hover {
    text-decoration: underline;
}

/* ===== KPI sparkline ===== */
.ov-kpi-sparkline {
    margin-top: auto;
    padding-top: 8px;
    height: 36px;
}
.ov-kpi-sparkline svg {
    display: block;
    max-width: 100%;
    height: 28px;
}

.diag-rc-panel {
    display: flex; flex-direction: column; gap: 6px; margin: 8px 0;
}
.diag-rc-item {
    padding: 8px 12px; border-radius: 8px; font-size: 12px;
    line-height: 1.4; transition: background 0.15s;
}
.diag-rc-primary {
    background: #fef2f2; border: 1px solid #fca5a5; color: #991b1b;
}
.diag-rc-primary:hover { background: #fee2e2; }
.diag-rc-secondary {
    background: var(--ov-insight-bg); border: 1px solid var(--ov-insight-border);
    color: var(--ov-insight-text);
}
.diag-rc-secondary:hover { background: var(--ov-link-hover-bg); }
.diag-rc-rank { font-weight: 700; margin-right: 4px; }
.diag-rc-text { }

/* Context-window usage breakdown (Diagnostics) */
.ctx-usage {
    margin: 4px 0 12px;
    padding: 12px 14px;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 10px;
}
.ctx-usage-head {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
    margin-bottom: 8px;
}
.ctx-usage-pct {
    font-size: 18px;
    font-weight: 700;
    color: var(--ov-text);
}
.ctx-usage-counts {
    font-size: 12px;
    color: var(--ov-muted);
}
.ctx-usage-bar {
    display: flex;
    height: 10px;
    border-radius: 999px;
    overflow: hidden;
    background: var(--ov-table-header-bg);
    margin: 4px 0 12px;
}
.ctx-usage-seg { height: 100%; min-width: 0; flex-shrink: 0; }
.ctx-usage-free { background: transparent; }
.ctx-usage-legend {
    display: grid;
    gap: 5px 12px;
    font-size: 12px;
    color: var(--ov-body-text);
    align-items: center;
}
.ctx-usage-legend-window {
    grid-template-columns: minmax(8em, 1fr) auto auto auto;
}
.ctx-usage-legend-loaded {
    grid-template-columns: minmax(8em, 1fr) auto auto;
}
.ctx-usage-head-cell {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: var(--ov-muted);
}
.ctx-usage-name {
    display: flex;
    align-items: center;
    min-width: 0;
}
.ctx-usage-swatch {
    width: 8px;
    height: 8px;
    border-radius: 2px;
    display: inline-block;
    margin-right: 8px;
    flex-shrink: 0;
}
.ctx-usage-tokens,
.ctx-usage-pct-cell {
    font-variant-numeric: tabular-nums;
    text-align: right;
    color: var(--ov-muted);
}

/* Dark mode overrides */
@media (prefers-color-scheme: dark) {
    :root {
""" + _DARK_TOKENS + """
    }
""" + _DARK_COMPONENTS % {"s": ""} + """
}
/* The report declares its theme on <html> instead of asking the OS. */
html.tv-theme-light {
""" + _LIGHT_TOKENS + """
}
html.tv-theme-dark {
""" + _DARK_TOKENS + """
}
""" + _DARK_COMPONENTS % {"s": "html.tv-theme-dark "} + """

/* ===== Trajectory Quality Score ===== */
.score-dim-grid {
    display: grid; grid-template-columns: repeat(2, 1fr); gap: 8px;
}
.score-dim-card {
    background: var(--ov-card); border: 1px solid var(--ov-border);
    border-radius: 8px; padding: 10px 14px; transition: box-shadow 0.15s;
}
.score-dim-card:hover { box-shadow: 0 2px 8px var(--ov-card-shadow); }
.score-dim-header {
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 4px;
}
.score-dim-name { font-size: 12px; font-weight: 600; color: var(--ov-text); }
.score-dim-badge {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 7px;
    border-radius: 4px; color: white; text-transform: uppercase; letter-spacing: 0.5px;
}
.score-dim-score { font-size: 24px; font-weight: 800; line-height: 1.2; }
.score-dim-metric { font-size: 11px; color: var(--ov-muted); margin-top: 2px; }

.judge-panel {
    margin: 8px 0; border: 1px solid var(--ov-border); border-radius: 8px;
    overflow: hidden;
}
.judge-panel summary {
    padding: 8px 12px; cursor: pointer; font-size: 13px; font-weight: 600;
    color: var(--ov-text); display: flex; align-items: center; gap: 8px;
}

/* Overview Issues fold — OpenUI hairline section card */
.overview-issues-panel {
    margin: 6px 0 12px;
    border: 1px solid var(--ov-border);
    border-radius: 16px;
    background: var(--ov-card);
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
    overflow: hidden;
}
.overview-issues-summary {
    list-style: none;
    cursor: pointer;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    padding: 11px 16px;
    font-size: 14px;
    font-weight: 600;
    letter-spacing: -0.005em;
    color: var(--ov-text);
    background: color-mix(in srgb, var(--ov-text) 2.5%, transparent);
    user-select: none;
}
.overview-issues-summary::-webkit-details-marker,
.overview-issue-group-head::-webkit-details-marker { display: none; }
.overview-issues-summary::before,
.overview-issue-group-head::before {
    content: "▸";
    display: inline-block;
    width: 0.9em;
    flex-shrink: 0;
    color: var(--ov-muted);
    transition: transform 0.12s ease;
}
.overview-issues-panel[open] > .overview-issues-summary::before,
.overview-issue-group[open] > .overview-issue-group-head::before {
    transform: rotate(90deg);
}
.overview-issues-summary-meta {
    font-size: 12px;
    font-weight: 500;
    color: var(--ov-muted);
    margin-left: auto;
}
.overview-issues-body {
    padding: 8px 16px 14px;
    border-top: 1px solid var(--ov-border);
}
.overview-issue-card {
    position: relative;
    overflow: hidden;
    padding: 12px 14px 12px 16px;
    background: var(--ov-card);
    border: 1px solid var(--ov-border) !important;
    border-radius: 12px;
    margin-bottom: 8px;
    transition: border-color 0.15s ease, background-color 0.15s ease, box-shadow 0.15s ease;
}
.overview-issue-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 0;
    bottom: 0;
    width: 3px;
    background: var(--ov-edge, var(--ov-border));
}
.overview-issue-card:hover {
    background: color-mix(in srgb, var(--ov-text) 1.2%, var(--ov-card));
}
.overview-issue-head {
    display: flex;
    align-items: baseline;
    gap: 8px;
    flex-wrap: wrap;
}
.overview-issue-index {
    align-self: center;
    min-width: 2em;
    font-size: 12px;
    font-weight: 600;
    color: var(--ov-muted);
    font-variant-numeric: tabular-nums;
}
.overview-issue-kind {
    align-self: center;
    padding: 2px 8px;
    border-radius: 6px;
    border: 1px solid color-mix(in srgb, currentColor 22%, transparent);
    background: color-mix(in srgb, currentColor 10%, var(--ov-card));
    font-size: 11px;
    font-weight: 600;
    white-space: nowrap;
}
.overview-issue-title {
    font-size: 14px;
    font-weight: 600;
    color: var(--ov-text);
    line-height: 1.35;
}
.overview-issue-detail {
    font-size: 12px;
    color: var(--ov-muted);
}
.overview-issue-why,
.overview-issue-action {
    margin-top: 5px;
    font-size: 12.5px;
    line-height: 1.5;
    color: var(--ov-text);
}
.overview-issue-action {
    color: var(--ov-muted);
}
.overview-issue-label {
    display: inline-block;
    margin-right: 6px;
    padding: 0 5px;
    border-radius: 4px;
    background: var(--ov-table-header-bg);
    font-size: 10px;
    font-weight: 700;
    color: var(--ov-muted);
    vertical-align: 1px;
    white-space: nowrap;
}
.overview-issue-label-ai {
    background: var(--ov-card);
    color: var(--ov-accent);
}
.overview-issue-fix {
    margin-top: 4px;
    color: var(--ov-text);
    line-height: 1.45;
}
.overview-issue-where {
    margin-top: 4px;
    font-size: 11.5px;
    color: var(--ov-muted);
}
.overview-issue-where-label {
    display: inline-block;
    margin-right: 6px;
    vertical-align: 1px;
    font-size: 10px;
    font-weight: 700;
    color: var(--ov-muted);
    white-space: nowrap;
}
.overview-issue-where-value {
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    color: var(--ov-text);
}
.overview-issue-also {
    margin-top: 4px;
    font-size: 11px;
    line-height: 1.35;
    color: var(--ov-muted);
}
.overview-issue-tech {
    margin-top: 6px;
}
.overview-issue-tech summary {
    cursor: pointer;
    font-size: 11px;
    color: var(--ov-muted);
    user-select: none;
}
.overview-issue-tech .overview-issue-detail {
    display: block;
    margin-top: 4px;
    line-height: 1.45;
}
.ov-verdict {
    padding: 12px 16px;
    background: color-mix(in srgb, var(--ov-edge, transparent) 5%, var(--ov-card));
    border: 1px solid color-mix(in srgb, var(--ov-edge, var(--ov-border)) 28%, var(--ov-border)) !important;
    border-radius: 14px;
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.04);
    margin: 0 0 10px;
}
.ov-verdict-head {
    font-size: 14px;
    font-weight: 650;
    line-height: 1.4;
    letter-spacing: -0.01em;
}
.ov-verdict-text {
    margin-top: 4px;
    font-size: 13px;
    line-height: 1.55;
    color: var(--ov-text);
}
.ov-run-summary {
    padding: 10px 16px;
    background: color-mix(in srgb, var(--ov-text) 2.5%, var(--ov-card));
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    margin: 0 0 10px;
}
.ov-run-row {
    display: flex;
    gap: 10px;
    font-size: 13px;
    line-height: 1.55;
}
.ov-run-row + .ov-run-row {
    margin-top: 6px;
}
.ov-run-label {
    flex: 0 0 40px;
    font-weight: 700;
    font-size: 12px;
    color: var(--ov-muted);
    padding-top: 1px;
}
.ov-run-value {
    flex: 1;
    min-width: 0;
    color: var(--ov-text);
    word-break: break-word;
}
.ov-run-muted {
    color: var(--ov-muted);
}
.ov-run-note {
    color: var(--ov-bad);
    font-weight: 650;
    white-space: nowrap;
}
.token-summary-wrap {
    min-height: 0;
}
.token-summary-line {
    display: flex;
    flex-wrap: wrap;
    gap: 6px 8px;
    font-size: 12px;
    line-height: 1.4;
    color: var(--ov-text);
    padding: 2px 0 10px;
    font-variant-numeric: tabular-nums;
}
.token-summary-line > span {
    display: inline-flex;
    align-items: center;
    padding: 4px 10px;
    border-radius: 999px;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    max-width: 100%;
    overflow-wrap: anywhere;
}
.overview-issue-analyze {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    margin-top: 8px;
    padding: 5px 12px;
    border: 1px solid color-mix(in srgb, var(--ov-ai-accent) 30%, var(--ov-border));
    border-radius: 999px;
    background: color-mix(in srgb, var(--ov-ai-accent) 7%, var(--ov-card));
    color: var(--ov-ai-accent);
    font-size: 12px;
    font-weight: 600;
    line-height: 1.3;
    cursor: pointer;
    transition: background-color 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
.overview-issue-analyze:hover {
    background: var(--ov-ai-accent);
    border-color: var(--ov-ai-accent);
    color: #fff;
}
.overview-issue-group {
    padding: 8px 10px 4px;
    background: var(--ov-card);
    border-left: 3px solid var(--ov-border);
    border-radius: 4px;
    margin-bottom: 8px;
}
.overview-issue-group-head {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-bottom: 4px;
    list-style: none;
    cursor: pointer;
    user-select: none;
}
.overview-issue-group-meta {
    font-size: 11px;
    color: var(--ov-muted);
    font-weight: 600;
}
.overview-issue-group-body {
    margin-top: 6px;
    padding-left: 6px;
    border-left: 1px dashed var(--ov-border);
}
.overview-issue-child {
    margin-bottom: 6px;
}
.overview-issue-child .overview-issue-card {
    margin-bottom: 0;
    background: var(--ov-bg);
}
.overview-issue-more {
    margin: 2px 0 8px;
}
.overview-issue-more-summary {
    list-style: none;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    color: var(--ov-accent);
    padding: 4px 0;
    user-select: none;
}
.overview-issue-more-summary::-webkit-details-marker { display: none; }
.overview-issue-more-body {
    margin-top: 2px;
}
.overview-issues-hint {
    margin: 8px 0;
    font-size: 12px;
    color: var(--ov-muted);
}
.overview-issues-progress {
    display: flex;
    align-items: center;
    gap: 8px;
    margin: 10px 0 8px;
    padding: 8px 10px;
    border-radius: 4px;
    border: 1px solid var(--ov-banner-border, #c7d7f6);
    background: var(--ov-insight-bg, #f0f4ff);
    color: var(--ov-accent, #1d4ed8);
    font-size: 13px;
    font-weight: 600;
    line-height: 1.35;
}
.overview-issues-progress-label {
    flex-shrink: 0;
}
.judge-badge {
    display: inline-block; font-size: 10px; font-weight: 700; padding: 2px 7px;
    border-radius: 4px; color: white; text-transform: uppercase;
}
.judge-reasoning {
    padding: 8px 12px; font-size: 12px; color: var(--ov-muted); line-height: 1.5;
    border-top: 1px solid var(--ov-border);
}

/* ATTRIBUTION attribution tab */
.attr-banner {
    padding: 12px 14px; margin-bottom: 12px; border-radius: 8px;
    background: var(--ov-card); border: 1px solid var(--ov-border);
}
.attr-banner-head { font-size: 15px; font-weight: 600; color: var(--ov-text); }
.attr-banner-sub { font-size: 12px; color: var(--ov-muted); margin-top: 4px; }
.attr-link { display: flex; gap: 8px; padding: 4px 0; align-items: flex-start; }
.attr-link-icon { color: var(--ov-muted); font-weight: 700; min-width: 14px; }
.attr-link-body { flex: 1; color: var(--ov-text); }
.attr-link-src {
    display: block; font-size: 11px; color: var(--ov-muted);
    font-family: ui-monospace, monospace; margin-top: 2px;
}
.attr-quote {
    font-size: 11px; color: var(--ov-muted); border-left: 2px solid var(--ov-border);
    padding: 2px 8px; margin: 4px 0 4px 6px; font-style: italic;
}
.attr-audit {
    font-size: 11px; color: var(--ov-muted); margin-top: 6px;
    padding-top: 6px; border-top: 1px dashed var(--ov-border);
}

/* Attribution content must fit its panel, including long source identifiers. */
.attribution-tab .score-dim-grid {
    grid-template-columns: repeat(2, minmax(0, 1fr));
}
.attribution-tab .score-dim-card,
.attribution-tab .score-dim-header,
.attribution-tab .score-dim-name,
.attribution-tab .judge-panel,
.attribution-tab .judge-reasoning,
.attribution-tab .attr-link-body { min-width: 0; }
.attribution-tab .score-dim-header { flex-wrap: wrap; gap: 4px 8px; }
.attribution-tab .score-dim-badge { flex-shrink: 0; max-width: 100%; }
.attribution-tab .judge-panel summary { flex-wrap: wrap; overflow-wrap: anywhere; }
.attribution-tab .score-dim-name,
.attribution-tab .score-dim-metric,
.attribution-tab .attr-link-body,
.attribution-tab .attr-link-src,
.attribution-tab .attr-quote,
.attribution-tab .attr-audit,
.attribution-tab .attr-banner-head,
.attribution-tab .attr-banner-sub { overflow-wrap: anywhere; }
.attribution-tab .attr-overrides { min-width: 0; max-width: 100%; }
.attribution-tab .attr-overrides .label-wrap {
    min-width: 0;
    max-width: 100%;
    height: auto;
    white-space: normal;
    align-items: center;
    gap: 8px;
}
.attribution-tab .attr-overrides .label-wrap > span {
    min-width: 0;
    white-space: normal;
    overflow-wrap: anywhere;
    text-align: left;
}
.attribution-tab .attr-overrides .label-wrap > span:first-child { flex: 1; }
.attribution-tab .attr-overrides .label-wrap > .icon {
    display: flex;
    flex: 0 0 1em;
    align-self: center;
    align-items: center;
    justify-content: center;
    width: 1em;
    height: 1em;
    line-height: 1;
}
.attribution-tab .attr-overrides .label-wrap > .icon svg {
    display: block;
    width: 1em;
    height: 1em;
}
@media (max-width: 600px) {
    .attribution-tab .score-dim-grid { grid-template-columns: minmax(0, 1fr); }
}

/* ===== Overview section navigation ===== */
.overview-content-layout {
    align-items: start;
    gap: 18px;
}
.overview-actions-row {
    align-items: center !important;
    justify-content: flex-start !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    margin-bottom: 12px !important;
}
.overview-actions-row > button,
.overview-actions-row > a {
    flex: 0 0 auto !important;
    width: auto !important;
    max-width: 100% !important;
    white-space: normal !important;
}
.overview-section-nav {
    position: sticky;
    top: 12px;
    flex: 0 0 178px !important;
    min-width: 178px !important;
    padding: 12px 10px;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 16px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
}
.overview-nav-title {
    padding: 2px 10px 8px;
    color: var(--ov-muted);
    font-size: 11px;
    font-weight: 650;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    border-bottom: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
    margin-bottom: 6px;
}
.overview-section-radio {
    min-width: 0 !important;
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    overflow: visible !important;
}
.overview-section-radio > .wrap {
    flex-direction: column;
    align-items: stretch;
    gap: 2px;
}
.overview-section-radio label {
    width: 100%;
    min-height: 34px;
    margin: 0 !important;
    padding: 7px 11px !important;
    justify-content: flex-start !important;
    color: var(--ov-muted) !important;
    border: 0 !important;
    box-shadow: none !important;
    background: transparent !important;
    border-radius: 10px !important;
    font-size: 13px !important;
    font-weight: 500;
    cursor: pointer;
    transition: background-color 0.15s ease, color 0.15s ease;
}
.overview-section-radio label:hover {
    background: color-mix(in srgb, var(--ov-text) 3.5%, transparent) !important;
    color: var(--ov-text) !important;
}
.overview-section-radio label.selected {
    background: color-mix(in srgb, var(--ov-accent) 9%, var(--ov-card)) !important;
    color: var(--ov-accent) !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}
.overview-section-radio input {
    position: absolute;
    opacity: 0;
    pointer-events: none;
}
.overview-section-radio input:focus-visible + span {
    outline: 2px solid var(--ov-accent);
    outline-offset: 3px;
    border-radius: 6px;
}
.overview-section-content {
    min-width: 0;
}
@media (max-width: 768px) {
    .overview-content-layout {
        display: block !important;
    }
    .overview-section-nav {
        position: static;
        width: 100%;
        margin-bottom: 12px;
    }
    .overview-section-radio > .wrap {
        flex-direction: row;
        flex-wrap: nowrap;
        overflow-x: auto;
    }
    .overview-section-radio label {
        width: auto;
        flex: 0 0 auto;
    }
}

/* ===== Responsive KPI grid ===== */
@media (max-width: 600px) {
    .ov-kpi-grid {
        grid-template-columns: 1fr !important;
    }
    .filter-summary {
        align-items: flex-start;
        gap: 8px;
    }
}

/* ===== Run-group file coverage matrix ===== */
.rg-file-scroll {
    overflow-x: auto;
    max-width: 100%;
    margin: 0.25rem 0 0.75rem;
}
.rg-matrix-toggle {
    position: absolute;
    width: 1px;
    height: 1px;
    padding: 0;
    margin: -1px;
    overflow: hidden;
    clip: rect(0, 0, 0, 0);
    white-space: nowrap;
    border: 0;
}
.rg-matrix-toggle:not(:checked) ~ .rg-file-scroll tr.rg-matrix-tail {
    display: none;
}
.rg-matrix-toggle-label {
    display: inline-block;
    margin: -0.35rem 0 0.85rem;
    font-size: 12px;
    color: var(--ov-accent);
    cursor: pointer;
    user-select: none;
}
.rg-matrix-toggle-label:hover {
    text-decoration: underline;
}
.rg-matrix-toggle ~ .rg-matrix-toggle-label .rg-matrix-hide {
    display: none;
}
.rg-matrix-toggle:checked ~ .rg-matrix-toggle-label .rg-matrix-show {
    display: none;
}
.rg-matrix-toggle:checked ~ .rg-matrix-toggle-label .rg-matrix-hide {
    display: inline;
}
.rg-file-table .rg-file-path code {
    font-size: 12px;
    word-break: break-all;
}
.rg-file-summary {
    font-size: 13px;
    color: var(--ov-text);
    margin: 0 0 8px;
}
.rg-dir-caret {
    display: inline-block;
    width: 0.65em;
    color: var(--ov-muted);
    font-size: 11px;
    flex-shrink: 0;
}
.rg-dir-caret::before {
    content: "▸";
}
.rg-tree-dir[open] > summary .rg-dir-caret::before {
    content: "▾";
}
.rg-dir-count {
    font-size: 11px;
    color: var(--ov-muted);
    white-space: nowrap;
}
.rg-mix-bar {
    display: inline-flex;
    width: 72px;
    height: 8px;
    border-radius: 999px;
    overflow: hidden;
    background: var(--ov-border);
    flex-shrink: 0;
}
.rg-mix-seg {
    display: block;
    height: 100%;
}
.rg-mix-shared { background: #059669; }
.rg-mix-partial { background: #6366f1; }
.rg-mix-run { background: var(--rg-run, #64748b); }
.rg-run-0 { --rg-run: #2563eb; --rg-run-bg: #dbeafe; --rg-run-fg: #1e40af; }
.rg-run-1 { --rg-run: #7c3aed; --rg-run-bg: #ede9fe; --rg-run-fg: #5b21b6; }
.rg-run-2 { --rg-run: #db2777; --rg-run-bg: #fce7f3; --rg-run-fg: #9d174d; }
.rg-run-3 { --rg-run: #0e7490; --rg-run-bg: #cffafe; --rg-run-fg: #155e75; }
.rg-run-4 { --rg-run: #c2410c; --rg-run-bg: #ffedd5; --rg-run-fg: #9a3412; }
.rg-run-5 { --rg-run: #4338ca; --rg-run-bg: #e0e7ff; --rg-run-fg: #3730a3; }
.rg-run-swatch {
    display: inline-block;
    width: 0.65em;
    height: 0.65em;
    border-radius: 999px;
    background: var(--rg-run, #64748b);
    vertical-align: -1px;
    flex-shrink: 0;
}
.rg-legend-run,
.rg-tree-runhead {
    color: var(--rg-run-fg, var(--ov-text));
    font-weight: 600;
    white-space: nowrap;
}
.rg-legend-run {
    display: inline-flex;
    align-items: center;
    gap: 4px;
}
.rg-file-root {
    font-size: 12px;
    color: var(--ov-muted);
    margin: 0 0 6px;
}
.rg-file-root code {
    font-size: 12px;
    color: var(--ov-text);
}
.rg-both-list {
    margin: 0 0 10px;
    font-size: 12px;
}
.rg-both-list summary {
    cursor: pointer;
    color: var(--ov-text);
    font-weight: 500;
}
.rg-both-paths {
    margin: 6px 0 0;
    padding-left: 1.2em;
    max-height: 12em;
    overflow: auto;
}
.rg-both-paths code {
    font-size: 12px;
}
.rg-both-more {
    color: var(--ov-muted);
    list-style: none;
    margin-left: -0.4em;
}
.rg-both-read {
    display: inline-block;
    margin-left: 6px;
    padding: 0 6px;
    border-radius: 999px;
    font-size: 10px;
    font-weight: 700;
    background: #d1fae5;
    color: #047857;
    vertical-align: middle;
}
.rg-tree {
    margin: 0.25rem 0 0.75rem;
    overflow-x: auto;
}
.rg-tree-head,
.rg-tree-summary,
.rg-tree-file {
    display: grid;
    grid-template-columns: minmax(12rem, 1fr) repeat(var(--rg-run-cols, 2), 5.6rem) 14rem;
    gap: 6px 8px;
    align-items: center;
}
.rg-tree-head {
    font-size: 11px;
    color: var(--ov-muted);
    padding: 0 0 6px;
    border-bottom: 1px solid var(--ov-border);
    margin-bottom: 4px;
}
.rg-tree-cell {
    text-align: center;
    white-space: nowrap;
}
.rg-tree-runhead {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    gap: 4px;
}
.rg-tree-name {
    display: flex;
    align-items: center;
    gap: 8px;
    min-width: 0;
}
.rg-tree-name code {
    font-size: 12px;
    word-break: break-all;
}
.rg-tree-mix {
    font-size: 12px;
    color: var(--ov-muted);
    min-width: 0;
    white-space: normal;
    overflow-wrap: anywhere;
}
.rg-tree-dir {
    margin: 2px 0 2px 0.15em;
}
.rg-tree-dir > .rg-tree-dir,
.rg-tree-dir > .rg-tree-file {
    margin-left: 1em;
}
.rg-tree-summary {
    cursor: pointer;
    list-style: none;
}
.rg-tree-summary::-webkit-details-marker {
    display: none;
}
.rg-tree-file {
    padding: 2px 0 2px 6px;
    border-radius: 4px;
}
.rg-tree-both {
    background: rgba(5, 150, 105, 0.12);
    box-shadow: inset 3px 0 0 #059669;
}
.rg-tree-unique {
    background: var(--rg-run-bg, #f1f5f9);
    box-shadow: inset 3px 0 0 var(--rg-run, #64748b);
}
.rg-badge {
    display: inline-block;
    min-width: 1.35em;
    padding: 1px 5px;
    margin: 0 1px;
    border-radius: 4px;
    font-size: 11px;
    font-weight: 700;
    line-height: 1.4;
    text-align: center;
}
.rg-badge-r {
    background: #dbeafe;
    color: #1d4ed8;
}
.rg-badge-shared {
    background: #d1fae5;
    color: #047857;
}
.rg-badge-run {
    background: var(--rg-run-bg, #e2e8f0);
    color: var(--rg-run-fg, #334155);
}
.rg-badge-w {
    background: #ffedd5;
    color: #c2410c;
}
.rg-file-empty {
    color: var(--ov-muted);
    font-size: 12px;
}
.rg-kind {
    display: inline-block;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    margin-right: 6px;
}
.rg-kind-shared {
    background: #d1fae5;
    color: #047857;
}
.rg-kind-partial {
    background: #e0e7ff;
    color: #4338ca;
}
.rg-kind-unique {
    background: #fef3c7;
    color: #b45309;
}
.rg-kind-run {
    background: var(--rg-run-bg, #f1f5f9);
    color: var(--rg-run-fg, #334155);
}
.rg-cov {
    font-size: 11px;
    color: var(--ov-muted);
}
.rg-row-unique td {
    background: rgba(245, 158, 11, 0.06);
}
.rg-row-consensus td {
    background: rgba(5, 150, 105, 0.04);
}
.rg-action-hit {
    color: var(--ov-success);
    font-weight: 700;
    font-size: 12px;
}
.rg-atype {
    display: inline-block;
    min-width: 3.2em;
    padding: 1px 5px;
    margin-right: 4px;
    border-radius: 4px;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 0.02em;
    text-align: center;
    vertical-align: middle;
}
.rg-atype-read { background: #dbeafe; color: #1d4ed8; }
.rg-atype-write { background: #ffedd5; color: #c2410c; }
.rg-atype-search { background: #ede9fe; color: #6d28d9; }
.rg-atype-cmd { background: #e2e8f0; color: #334155; }
.rg-atype-spawn { background: #fce7f3; color: #be185d; }
.rg-atype-other { background: #f1f5f9; color: #475569; }
@media (prefers-color-scheme: dark) {
    .rg-badge-r { background: rgba(59,130,246,0.25); color: #93c5fd; }
    .rg-badge-w { background: rgba(234,88,12,0.25); color: #fdba74; }
    .rg-badge-shared { background: rgba(5,150,105,0.25); color: #6ee7b7; }
    .rg-kind-shared { background: rgba(5,150,105,0.25); color: #6ee7b7; }
    .rg-kind-partial { background: rgba(99,102,241,0.25); color: #a5b4fc; }
    .rg-kind-unique { background: rgba(245,158,11,0.25); color: #fcd34d; }
    .rg-mix-shared { background: #34d399; }
    .rg-mix-partial { background: #818cf8; }
    .rg-both-read { background: rgba(5,150,105,0.25); color: #6ee7b7; }
    .rg-tree-both { background: rgba(5,150,105,0.18); box-shadow: inset 3px 0 0 #34d399; }
    .rg-run-0 { --rg-run: #60a5fa; --rg-run-bg: rgba(37,99,235,0.28); --rg-run-fg: #bfdbfe; }
    .rg-run-1 { --rg-run: #c4b5fd; --rg-run-bg: rgba(124,58,237,0.28); --rg-run-fg: #ddd6fe; }
    .rg-run-2 { --rg-run: #f9a8d4; --rg-run-bg: rgba(219,39,119,0.28); --rg-run-fg: #fbcfe8; }
    .rg-run-3 { --rg-run: #67e8f9; --rg-run-bg: rgba(14,116,144,0.28); --rg-run-fg: #a5f3fc; }
    .rg-run-4 { --rg-run: #fdba74; --rg-run-bg: rgba(194,65,12,0.28); --rg-run-fg: #fed7aa; }
    .rg-run-5 { --rg-run: #a5b4fc; --rg-run-bg: rgba(67,56,202,0.28); --rg-run-fg: #c7d2fe; }
    .rg-atype-read { background: rgba(59,130,246,0.25); color: #93c5fd; }
    .rg-atype-write { background: rgba(234,88,12,0.25); color: #fdba74; }
    .rg-atype-search { background: rgba(139,92,246,0.25); color: #c4b5fd; }
    .rg-atype-cmd { background: rgba(148,163,184,0.25); color: #cbd5e1; }
    .rg-atype-spawn { background: rgba(236,72,153,0.25); color: #f9a8d4; }
}

/* ===== Converge comparison styles (merged) ===== */
""" + _CONVERGE_CSS + """

/* AI Trajectory Analysis sidebar */
#analysis-sidebar {
    --analysis-panel-width: min(560px, calc(100vw - 40px));
    width: var(--analysis-panel-width) !important;
    right: calc(-1 * var(--analysis-panel-width)) !important;
}
/* The closed drawer is mounted offscreen, where its controls must not take focus. */
#analysis-sidebar:not(.open) > .sidebar-content { display: none; }
/* Keep Gradio's duplicate measuring buttons sized but out of the keyboard order. */
:is(#main-tabs, #analysis-sidebar) .tab-container.visually-hidden[aria-hidden="true"] {
    visibility: hidden;
}
#analysis-sidebar.awe-sidebar-hidden { display: none !important; }
#analysis-sidebar .analysis-panel-title {
    font-size: 15px;
    font-weight: 700;
    color: var(--ov-text);
    letter-spacing: -0.01em;
    text-align: center;
    margin: 0 0 10px;
}
#analysis-sidebar .html-container:has(.analysis-panel-title) .prose {
    text-align: center;
}
#analysis-sidebar .analysis-status {
    font-size: 12px;
    color: var(--ov-muted);
    line-height: 1.5;
    padding: 10px 13px;
    border-radius: 12px;
    border: 1px solid var(--ov-border);
    background: color-mix(in srgb, var(--ov-text) 2%, var(--ov-card));
    margin-bottom: 10px;
    text-align: left;
}
#analysis-sidebar .analysis-status:has(.analysis-status-warn) {
    background: color-mix(in srgb, var(--ov-warn) 5.5%, var(--ov-card));
    border-color: color-mix(in srgb, var(--ov-warn) 26%, var(--ov-border));
}
#analysis-sidebar .analysis-status:has(.analysis-status-ok) {
    background: color-mix(in srgb, var(--ov-success) 5.5%, var(--ov-card));
    border-color: color-mix(in srgb, var(--ov-success) 26%, var(--ov-border));
}
#analysis-sidebar .analysis-status-ok { color: var(--ov-success); font-weight: 600; }
#analysis-sidebar .analysis-status-warn { color: var(--ov-warn); font-weight: 600; }
#analysis-sidebar .analysis-status code {
    background: var(--ov-code-bg);
    border: 1px solid var(--ov-code-border);
    border-radius: 4px;
    padding: 0 4px;
    font-size: 11px;
}
#analysis-sidebar .analysis-chatbot {
    height: min(540px, calc(100vh - 300px)) !important;
    min-height: 360px !important;
    border: 1px solid var(--ov-border) !important;
    border-radius: 14px !important;
    background: var(--ov-nav-bg) !important;
    box-shadow: inset 0 1px 2px rgba(15, 23, 42, 0.03) !important;
}
#analysis-sidebar .analysis-chatbot .placeholder-content,
#analysis-sidebar .analysis-chatbot .empty {
    padding: 20px 18px !important;
    font-size: 13px !important;
    line-height: 1.6 !important;
    color: var(--ov-muted) !important;
}
#analysis-sidebar .analysis-chatbot .bubble-wrap {
    padding: 12px 12px 24px !important;
}
#analysis-sidebar .analysis-chatbot .message.user {
    background: color-mix(in srgb, var(--ov-text) 6%, var(--ov-card)) !important;
    border: 1px solid var(--ov-border) !important;
    border-radius: 14px !important;
    padding: 9px 13px !important;
    font-weight: 500 !important;
    color: var(--ov-text) !important;
}
#analysis-sidebar .analysis-chatbot .message.bot {
    background: transparent !important;
    border: 0 !important;
    padding: 4px 0 !important;
}
#analysis-sidebar .analysis-chatbot .scroll-down-button-container,
#analysis-sidebar .analysis-chatbot .scroll-down {
    left: auto !important;
    right: 12px !important;
    bottom: 10px !important;
    transform: none !important;
}
#analysis-sidebar .analysis-chatbot .scroll-down-button-container button,
#analysis-sidebar .analysis-chatbot button[aria-label="Scroll down"],
#analysis-sidebar .analysis-chatbot button[aria-label="Scroll to bottom"] {
    width: 30px !important;
    height: 30px !important;
    padding: 0 !important;
    background: color-mix(in srgb, var(--ov-card) 92%, transparent) !important;
    border: 1px solid var(--ov-border) !important;
    box-shadow: 0 3px 10px rgba(15, 23, 42, 0.1) !important;
    backdrop-filter: blur(6px);
}
/* OpenUI AgentInterface action bar, starters, pill composer & Generative UI cards */
#analysis-sidebar .analysis-action-bar {
    align-items: center !important;
    gap: 8px !important;
    margin-bottom: 8px !important;
}
#analysis-sidebar .analysis-action-bar > button {
    border-radius: 10px !important;
    min-height: 34px !important;
    height: 34px !important;
}
#analysis-sidebar .analysis-starters,
#analysis-sidebar .analysis-starters > .html-container {
    padding: 0 !important;
}
#analysis-chat-tab:has(.analysis-chatbot .message) #analysis-starters {
    display: none !important;
}
.analysis-starters-wrap {
    margin: 4px 0 6px;
}
.analysis-starters-label {
    font-size: 11px;
    font-weight: 600;
    color: var(--ov-muted);
    margin-bottom: 6px;
}
.analysis-starters-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 6px;
}
.analysis-starter-chip {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    padding: 8px 10px;
    border-radius: 12px;
    border: 1px solid var(--ov-border);
    background: var(--ov-card);
    color: var(--ov-text);
    font-size: 12px;
    font-weight: 500;
    line-height: 1.35;
    text-decoration: none !important;
    transition: background-color 0.15s ease, border-color 0.15s ease;
}
.analysis-starter-chip:hover {
    background: color-mix(in srgb, var(--ov-text) 3.5%, var(--ov-card));
    border-color: color-mix(in srgb, var(--ov-text) 20%, transparent);
    color: var(--ov-text);
}
.analysis-starter-arrow {
    flex: none;
    color: var(--ov-muted);
    font-size: 11px;
}
#analysis-sidebar .analysis-composer-row {
    margin-top: 6px !important;
}
#analysis-sidebar #analysis-input,
#analysis-sidebar #analysis-input > label,
#analysis-sidebar #analysis-input .container {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
#analysis-sidebar #analysis-input .input-container {
    border-radius: 24px !important;
    background: var(--ov-card) !important;
    border: 1px solid color-mix(in srgb, var(--ov-text) 14%, transparent) !important;
    box-shadow: 0 3px 12px -4px rgba(15, 23, 42, 0.08) !important;
    padding: 4px 6px 4px 14px !important;
}
#analysis-sidebar #analysis-input .input-container:focus-within {
    border-color: var(--ov-accent) !important;
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--ov-accent) 14%, transparent),
                0 3px 12px -4px rgba(15, 23, 42, 0.08) !important;
}
#analysis-sidebar #analysis-input textarea {
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    font-size: 13.5px !important;
}
#analysis-sidebar #analysis-input button.submit-button {
    border-radius: 999px !important;
    background: #0f172a !important;
    color: #ffffff !important;
    border: 0 !important;
    width: 32px !important;
    height: 32px !important;
    min-width: 32px !important;
    align-self: center !important;
    transition: opacity 0.15s ease !important;
}
#analysis-sidebar #analysis-input button.submit-button:hover {
    opacity: 0.85 !important;
}
/* OpenUI Generative UI component primitives inside AI analysis messages */
.tv-openui-root {
    font-size: 13px;
    line-height: 1.5;
    color: var(--ov-text);
    padding-bottom: 10px;
}
.tv-oui-stack {
    display: flex;
    flex-direction: column;
    gap: 10px;
}
.tv-oui-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: stretch;
}
.tv-oui-card {
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    padding: 11px 13px;
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.04);
}
.tv-oui-card-head {
    margin-bottom: 8px;
}
.tv-oui-card-title {
    font-size: 13px;
    font-weight: 650;
    letter-spacing: -0.005em;
    color: var(--ov-text);
}
.tv-oui-card-sub {
    font-size: 11.5px;
    color: var(--ov-muted);
    margin-top: 2px;
}
.tv-oui-card-body {
    display: flex;
    flex-direction: column;
    gap: 8px;
}
.tv-oui-kpis {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(112px, 1fr));
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    overflow: hidden;
}
.tv-oui-kpi {
    position: relative;
    padding: 10px 12px;
    min-width: 0;
}
.tv-oui-kpi + .tv-oui-kpi::before {
    content: "";
    position: absolute;
    left: 0;
    top: 10px;
    bottom: 10px;
    border-left: 1px dotted color-mix(in srgb, var(--ov-text) 16%, transparent);
}
.tv-oui-kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 3px;
}
.tv-oui-kpi-label {
    font-size: 11px;
    font-weight: 550;
    color: var(--ov-muted);
}
.tv-oui-kpi-val {
    font-size: 18px;
    font-weight: 650;
    letter-spacing: -0.02em;
    font-variant-numeric: tabular-nums;
    color: var(--ov-text);
    line-height: 1.2;
}
.tv-oui-kpi-delta {
    display: inline-block;
    margin-top: 4px;
    padding: 1px 6px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
}
.tv-oui-status-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    flex: none;
}
.tv-oui-status-dot.tv-oui-tone-good { background: var(--ov-success); }
.tv-oui-status-dot.tv-oui-tone-warn {
    border-radius: 0;
    clip-path: polygon(50% 0, 100% 100%, 0 100%);
    background: var(--ov-warn);
}
.tv-oui-status-dot.tv-oui-tone-bad {
    border-radius: 0;
    clip-path: polygon(50% 0, 100% 50%, 50% 100%, 0 50%);
    background: var(--ov-bad);
}
.tv-oui-callout {
    padding: 10px 13px;
    border-radius: 12px;
    border: 1px solid color-mix(in srgb, var(--ov-accent) 24%, var(--ov-border));
    background: color-mix(in srgb, var(--ov-accent) 4.5%, var(--ov-card));
}
.tv-oui-callout.tv-oui-tone-good {
    border-color: color-mix(in srgb, var(--ov-success) 26%, var(--ov-border));
    background: color-mix(in srgb, var(--ov-success) 5%, var(--ov-card));
}
.tv-oui-callout.tv-oui-tone-good .tv-oui-callout-title { color: var(--ov-success-text); }
.tv-oui-callout.tv-oui-tone-warn {
    border-color: color-mix(in srgb, var(--ov-warn) 26%, var(--ov-border));
    background: color-mix(in srgb, var(--ov-warn) 5.5%, var(--ov-card));
}
.tv-oui-callout.tv-oui-tone-warn .tv-oui-callout-title { color: var(--ov-warn); }
.tv-oui-callout.tv-oui-tone-bad {
    border-color: color-mix(in srgb, var(--ov-bad) 26%, var(--ov-border));
    background: color-mix(in srgb, var(--ov-bad) 4.5%, var(--ov-card));
}
.tv-oui-callout.tv-oui-tone-bad .tv-oui-callout-title { color: var(--ov-bad); }
.tv-oui-callout.tv-oui-tone-info {
    border-color: color-mix(in srgb, var(--ov-accent) 24%, var(--ov-border));
    background: color-mix(in srgb, var(--ov-accent) 4.5%, var(--ov-card));
}
.tv-oui-callout.tv-oui-tone-info .tv-oui-callout-title { color: var(--ov-accent); }
.tv-oui-callout-title {
    font-size: 12.5px;
    font-weight: 650;
    color: var(--ov-text);
    margin-bottom: 3px;
}
.tv-oui-callout-body {
    font-size: 12.5px;
    color: var(--ov-text);
    line-height: 1.48;
}
.tv-oui-bottleneck {
    padding: 9px 11px;
    border-radius: 10px;
    border: 1px solid var(--ov-border);
    background: color-mix(in srgb, var(--ov-text) 1.5%, var(--ov-card));
}
.tv-oui-bn-head {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    margin-bottom: 5px;
}
.tv-oui-step-btn {
    display: inline-flex;
    align-items: center;
    gap: 3px;
    padding: 2px 8px;
    border-radius: 6px;
    background: color-mix(in srgb, var(--ov-accent) 11%, var(--ov-card));
    border: 1px solid color-mix(in srgb, var(--ov-accent) 28%, transparent);
    color: var(--ov-accent) !important;
    font-size: 11.5px;
    font-weight: 650;
    text-decoration: none !important;
    font-variant-numeric: tabular-nums;
}
.tv-oui-step-btn:hover {
    background: var(--ov-accent);
    color: #ffffff !important;
}
.tv-oui-bn-dur {
    margin-left: auto;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ov-muted);
    font-variant-numeric: tabular-nums;
}
.tv-oui-bn-summary {
    font-size: 12.5px;
    font-weight: 550;
    color: var(--ov-text);
}
.tv-oui-bn-analysis {
    margin-top: 3px;
    font-size: 12px;
    color: var(--ov-muted);
    line-height: 1.45;
}
.tv-oui-tag {
    display: inline-flex;
    align-items: center;
    padding: 1px 7px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 600;
    border: 1px solid transparent;
}
.tv-oui-tag.tv-oui-tone-neutral,
.tv-oui-kpi-delta.tv-oui-tone-neutral {
    background: color-mix(in srgb, var(--ov-text) 6%, transparent);
    color: var(--ov-muted);
}
.tv-oui-tag.tv-oui-tone-info,
.tv-oui-kpi-delta.tv-oui-tone-info {
    background: color-mix(in srgb, var(--ov-accent) 11%, transparent);
    color: var(--ov-accent);
}
.tv-oui-tag.tv-oui-tone-good,
.tv-oui-kpi-delta.tv-oui-tone-good {
    background: color-mix(in srgb, var(--ov-success) 13%, transparent);
    color: var(--ov-success-text);
}
.tv-oui-tag.tv-oui-tone-warn,
.tv-oui-kpi-delta.tv-oui-tone-warn {
    background: color-mix(in srgb, var(--ov-warn) 14%, transparent);
    color: var(--ov-warn);
}
.tv-oui-tag.tv-oui-tone-bad,
.tv-oui-kpi-delta.tv-oui-tone-bad {
    background: color-mix(in srgb, var(--ov-bad) 12%, transparent);
    color: var(--ov-bad);
}
.tv-oui-tags {
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
}
.tv-oui-table-wrap {
    overflow-x: auto;
    border: 1px solid var(--ov-border);
    border-radius: 10px;
    background: var(--ov-card);
}
.tv-oui-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
}
.tv-oui-table th {
    text-align: left;
    padding: 7px 9px;
    font-size: 11px;
    font-weight: 600;
    color: var(--ov-muted);
    background: color-mix(in srgb, var(--ov-text) 3%, var(--ov-card));
    border-bottom: 1px solid var(--ov-border);
    white-space: nowrap;
}
.tv-oui-table td {
    padding: 7px 9px;
    border-bottom: 1px solid color-mix(in srgb, var(--ov-text) 6%, transparent);
    color: var(--ov-text);
}
.tv-oui-table tbody tr:last-child td {
    border-bottom: 0;
}
.tv-oui-rec {
    padding: 8px 10px;
    border-radius: 9px;
    border: 1px solid var(--ov-border);
    background: color-mix(in srgb, var(--ov-text) 1.5%, var(--ov-card));
}
.tv-oui-rec-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}
.tv-oui-rec-title {
    font-size: 12.5px;
    font-weight: 600;
    color: var(--ov-text);
}
.tv-oui-rec-detail {
    margin-top: 3px;
    font-size: 12px;
    color: var(--ov-muted);
    line-height: 1.45;
}
.tv-oui-followups {
    display: flex;
    flex-direction: column;
    gap: 4px;
    padding-top: 6px;
    border-top: 1px solid var(--ov-border);
}
.tv-oui-followup {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    padding: 6px 10px;
    border-radius: 8px;
    color: var(--ov-text) !important;
    font-size: 12px;
    font-weight: 500;
    text-decoration: none !important;
    background: transparent;
    transition: background-color 0.15s ease;
}
.tv-oui-followup:hover {
    background: color-mix(in srgb, var(--ov-text) 5%, transparent);
}
.tv-oui-followup-arrow {
    color: var(--ov-muted);
    flex: none;
}
.tv-oui-text {
    margin: 0;
    font-size: 12.5px;
    line-height: 1.5;
    color: var(--ov-text);
}
/* Closed right-edge tab: Gradio rotates this button 180deg, so undo that
   before adding a readable label next to the chevron. Distinct indigo fill
   sets AI analysis apart from semantic error/warning badges. */
#analysis-sidebar.right:not(.open) .toggle-button {
    transform: none;
    width: auto;
    height: auto;
    min-height: 40px;
    padding: 9px 15px 9px 12px;
    gap: 8px;
    border-radius: 10px 0 0 10px;
    border: 1px solid #3730a3;
    border-right: none;
    box-shadow: -3px 4px 14px color-mix(in srgb, var(--ov-ai-accent) 26%, transparent);
    background: linear-gradient(135deg, #4f46e5 0%, #3730a3 100%);
    color: #fff;
    transition: padding-right 0.15s ease, box-shadow 0.15s ease, filter 0.15s ease;
}
#analysis-sidebar.right:not(.open) .toggle-button:hover {
    padding-right: 19px;
    filter: brightness(1.04);
    box-shadow: -4px 6px 18px color-mix(in srgb, var(--ov-ai-accent) 36%, transparent);
}
#analysis-sidebar.right:not(.open) .toggle-button .chevron {
    transform: rotate(180deg) scale(1.15);
    padding: 0;
    color: #fff;
}
#analysis-sidebar.right:not(.open) .toggle-button::after {
    content: "AI Trajectory Analysis";
    font-size: 13.5px;
    font-weight: 700;
    letter-spacing: -0.01em;
    color: #fff;
    white-space: nowrap;
    line-height: 1.25;
}
@media (max-width: 600px) {
    .tv-header { min-height: 28px; padding-right: 120px; }
    .tv-subtitle { display: none; }
    #analysis-sidebar.right:not(.open) .toggle-button {
        min-height: 34px;
        padding: 7px 10px 7px 8px;
        gap: 5px;
    }
    #analysis-sidebar.right:not(.open) .toggle-button::after {
        content: "AI analysis";
        font-size: 12px;
    }
}
/* Gradio's desktop gutters narrow to 32px at each container breakpoint. */
#analysis-sidebar.right[data-tv-compact]:not(.open) button.toggle-button {
    width: 30px; min-width: 0; padding: 10px 0; justify-content: center;
}
#analysis-sidebar.right[data-tv-compact]:not(.open) button.toggle-button .chevron {
    display: none;
}
#analysis-sidebar.right[data-tv-compact]:not(.open) button.toggle-button::after {
    content: "AI";
}
/* Consistent control surfaces and compact dashboard rhythm. */
.gradio-container {
    background: var(--ov-bg) !important;
    --body-background-fill: #f6f8fc;
    --background-fill-primary: #ffffff;
    --background-fill-secondary: #f8fafc;
    --border-color-primary: #dce3ef;
    --color-accent: #1d4ed8;
    --color-accent-soft: #eef2ff;
    --checkbox-background-color-selected: #1d4ed8;
    --checkbox-border-color-selected: #1d4ed8;
    --checkbox-border-color-focus: #1d4ed8;
    --input-border-color-focus: #1d4ed8;
    --button-primary-background-fill: #1d4ed8;
    --button-primary-background-fill-hover: #1e40af;
    --button-primary-border-color: #1d4ed8;
    --button-primary-text-color: #ffffff;
    --button-secondary-background-fill: #ffffff;
    --button-secondary-background-fill-hover: #f1f5f9;
    --button-secondary-border-color: #dce3ef;
    --button-secondary-text-color: #334155;
    --block-radius: 12px;
    --input-radius: 8px;
    --button-small-radius: 8px;
    --button-large-radius: 8px;
}
.gradio-container .info-text,
.gradio-container button[aria-dropeffect="copy"] .wrap .or { color: var(--ov-muted); }
.gradio-container button.primary,
.gradio-container button.secondary {
    min-height: 36px;
    font-weight: 600;
    transition: background-color 0.15s ease, border-color 0.15s ease, box-shadow 0.15s ease;
}
.gradio-container button.primary {
    box-shadow: 0 1px 2px rgba(29, 78, 216, 0.25);
}
.gradio-container button.secondary {
    border: 1px solid var(--ov-border);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.gradio-container button.secondary:hover:not(:disabled) {
    border-color: #cbd5e1;
}
.label-status-badge:not(:has(.label-coverage, [role="alert"])) { display: none !important; }
#main-tabs > .tab-wrapper {
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    padding: 4px 8px 0;
    margin-bottom: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
#main-tabs > .tab-wrapper > .tab-container {
    border-bottom: 0;
    gap: 4px;
}
.gradio-container button[role="tab"] {
    padding: 9px 14px;
    font-size: 13.5px;
    font-weight: 550;
    color: var(--ov-muted);
    border-radius: 8px 8px 0 0;
    transition: color 0.15s ease, background-color 0.15s ease;
}
.gradio-container button[role="tab"]:hover {
    color: var(--ov-text);
    background: var(--ov-nav-bg);
}
.gradio-container button[role="tab"][aria-selected="true"] {
    color: var(--ov-accent);
    border-bottom: 2.5px solid var(--ov-accent);
    background: transparent;
    font-weight: 700;
}
.gradio-container button:focus-visible,
.gradio-container summary:focus-visible {
    outline: 2px solid var(--ov-accent);
    outline-offset: 3px;
}
.upload-row .prose p { font-size: 12px; line-height: 1.45; color: var(--ov-muted); margin: 4px 0 2px; }
/* Elevated plot containers for crisp figure-ground contrast */
.gradio-container [data-testid="plot"] {
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.overview-kpi-strip { margin-bottom: 16px; }
.ov-kpi-grid { gap: 0; }
.ov-kpi-card { min-width: 0; }
.ov-kpi-value { font-variant-numeric: tabular-nums; letter-spacing: -0.025em; }
.ov-kpi-methodology { margin-top: 6px; font-size: 11px; line-height: 1.45; }
.ov-kpi-methodology summary { color: var(--ov-accent); cursor: pointer; font-weight: 600; }
.ov-kpi-methodology[open] { padding-top: 5px; border-top: 1px solid var(--ov-border); }
.overview-issues-panel {
    border-radius: 16px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
}
.overview-issues-body { max-height: 36rem; overflow-y: auto; scrollbar-gutter: stable; padding: 8px 16px 14px; }
.gradio-container .overview-issue-card,
.overview-issue-card {
    position: relative;
    overflow: hidden;
    padding: 12px 14px 12px 16px;
    border: 1px solid var(--ov-border) !important;
    border-radius: 12px;
    margin-bottom: 8px;
    transition: box-shadow 0.15s ease, border-color 0.15s ease, background-color 0.15s ease;
}
.gradio-container .overview-issue-card:hover,
.overview-issue-card:hover {
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
}
.overview-issue-head { min-width: 0; gap: 4px 8px; }
.overview-issue-title { flex-basis: 100%; overflow-wrap: anywhere; }
.overview-issue-detail { flex-basis: 100%; overflow-wrap: anywhere; line-height: 1.5; }
.overview-section-nav { border-radius: 16px; }

/* ===== Loaded Session Bar & Collapsible Source Accordion ===== */
.tv-session-bar {
    align-items: center !important;
    justify-content: space-between !important;
    flex-wrap: wrap !important;
    gap: 10px 14px !important;
    padding: 2px 2px 6px !important;
    border-bottom: 1px solid var(--ov-border);
    margin-bottom: 2px !important;
}
.tv-session-meta {
    flex: 1 1 260px !important;
    min-width: 0 !important;
    padding: 0 !important;
}
.tv-session-meta > .html-container,
.tv-session-meta.prose {
    padding: 0 !important;
    margin: 0 !important;
}
.tv-session-bar-inner {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 8px;
    min-width: 0;
}
.tv-session-dot {
    width: 8px;
    height: 8px;
    border-radius: 999px;
    background: #059669;
    box-shadow: 0 0 0 3px rgba(5, 150, 105, 0.16);
    flex-shrink: 0;
}
.tv-session-name {
    font-size: 13.5px;
    font-weight: 700;
    color: var(--ov-text);
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
    max-width: 460px;
}
.tv-session-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 8px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ov-muted);
    background: var(--ov-nav-bg);
    border: 1px solid var(--ov-border);
    white-space: nowrap;
}
.tv-session-pill--fmt {
    color: var(--ov-accent);
    background: var(--ov-insight-bg);
    border-color: var(--ov-insight-border);
}
#tv-export-html-btn {
    flex: 0 0 auto !important;
    margin-top: 0 !important;
}
#tv-source-accordion {
    border: 0 !important;
    box-shadow: none !important;
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
}
#tv-source-accordion > .label-wrap {
    padding: 4px 2px !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    color: var(--ov-muted) !important;
}
#tv-source-accordion > .label-wrap:hover {
    color: var(--ov-text) !important;
}

/* ===== Overview Onboarding Empty State ===== */
#overview-empty-state:not(:has(.tv-empty-hero)) {
    display: none !important;
}
.tv-empty-hero {
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 14px;
    padding: 28px 32px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04), 0 6px 20px rgba(15, 23, 42, 0.03);
    margin: 4px 0 16px;
}
.tv-empty-kicker {
    display: inline-block;
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ov-accent);
    background: var(--ov-insight-bg);
    border: 1px solid var(--ov-insight-border);
    border-radius: 999px;
    padding: 3px 10px;
    margin-bottom: 10px;
}
.tv-empty-title {
    margin: 0 0 8px !important;
    font-size: 20px !important;
    font-weight: 750 !important;
    letter-spacing: -0.02em;
    color: var(--ov-text) !important;
}
.tv-empty-sub {
    margin: 0 0 20px !important;
    font-size: 13.5px !important;
    line-height: 1.6;
    color: var(--ov-muted);
    max-width: 72ch;
}
.tv-empty-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-bottom: 20px;
}
.tv-empty-feature {
    background: var(--ov-nav-bg);
    border: 1px solid var(--ov-border);
    border-radius: 10px;
    padding: 14px 16px;
}
.tv-empty-feature-title {
    font-size: 13px;
    font-weight: 700;
    color: var(--ov-text);
    margin-bottom: 4px;
}
.tv-empty-feature-desc {
    font-size: 12px;
    line-height: 1.5;
    color: var(--ov-muted);
}
.tv-empty-formats {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px;
    padding-top: 14px;
    border-top: 1px solid var(--ov-border);
}
.tv-empty-formats-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--ov-muted);
    margin-right: 4px;
}
.tv-format-pill {
    display: inline-flex;
    align-items: center;
    padding: 2px 9px;
    border-radius: 999px;
    font-size: 11.5px;
    font-weight: 600;
    color: var(--ov-text);
    background: var(--ov-nav-bg);
    border: 1px solid var(--ov-border);
}

/* ===== Unified Accent, Secondary Tools & Tab Action Bars ===== */
.gradio-container input[type="radio"],
.gradio-container input[type="checkbox"] {
    accent-color: var(--ov-accent, #1d4ed8);
}
.tv-tab-action-bar {
    align-items: center !important;
    justify-content: flex-start !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    margin-bottom: 6px !important;
}
.tv-tab-action-bar > button,
.tv-tab-action-bar > a {
    flex: 0 0 auto !important;
    width: auto !important;
    white-space: nowrap !important;
}
.raw-export-hint p {
    margin: 0 0 6px !important;
    font-size: 12px !important;
    color: var(--ov-muted) !important;
}
.tv-info-strip {
    padding: 10px 14px;
    border-radius: 10px;
    background: var(--ov-insight-bg);
    border: 1px solid var(--ov-insight-border);
    color: var(--ov-insight-text);
    font-size: 12.5px;
    line-height: 1.5;
    margin-bottom: 8px;
}
.tv-secondary-tools,
.wf-secondary-tools {
    margin-top: 14px !important;
    padding-top: 12px !important;
    border-top: 1px solid var(--ov-border);
    gap: 8px !important;
}
.tv-sub-section-heading {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--ov-muted);
    padding: 0 2px 4px;
}

/* ===== AWE Segmented Source Control & Action Bar ===== */
.awe-workspace-header {
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 8px 14px !important;
    margin-bottom: 8px !important;
}
.awe-workspace-header > .form {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
    flex: 0 0 auto !important;
    width: auto !important;
    min-width: 0 !important;
    overflow: visible !important;
}
.awe-workspace-subtitle {
    flex: 1 1 240px !important;
    min-width: 0 !important;
}
.awe-workspace-subtitle p {
    margin: 0 !important;
    font-size: 12.5px !important;
    color: var(--ov-muted) !important;
}
#awe-workspace-source,
.awe-source-segmented {
    display: inline-block !important;
    flex: 0 0 auto !important;
    width: auto !important;
    max-width: 100% !important;
    min-width: max-content !important;
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    overflow: visible !important;
}
#awe-workspace-source .wrap,
.awe-source-segmented .wrap {
    display: inline-flex !important;
    flex-wrap: nowrap !important;
    align-items: center;
    gap: 2px !important;
    padding: 3px;
    border-radius: 10px;
    background: #e8eef7;
    border: 1px solid #d5dfee;
}
#awe-workspace-source label,
.awe-source-segmented label {
    position: relative;
    margin: 0 !important;
    padding: 5px 13px !important;
    border: 0 !important;
    border-radius: 7px !important;
    background: transparent !important;
    box-shadow: none !important;
    color: #475569 !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    white-space: nowrap;
    cursor: pointer;
    transition: background-color 0.15s ease, color 0.15s ease, box-shadow 0.15s ease;
}
#awe-workspace-source label:hover,
.awe-source-segmented label:hover {
    color: #0f172a !important;
}
#awe-workspace-source input[type="radio"],
.awe-source-segmented input[type="radio"] {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
}
#awe-workspace-source label:has(input:checked),
.awe-source-segmented label:has(input:checked) {
    color: var(--ov-accent) !important;
    background: #ffffff !important;
    font-weight: 700 !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.1) !important;
}
.awe-inspect-bar {
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 8px 14px !important;
    margin-bottom: 6px !important;
}
.awe-inspect-bar > button {
    flex: 0 0 auto !important;
}
#awe-inspect-status,
#awe-inspect-status > .html-container {
    padding: 0 !important;
}
#awe-inspect-status .attr-banner-sub {
    margin-top: 0 !important;
}

/* ===== Workflow Toolbar & Single-Row Navigation Alignment (OpenUI FilterBar) ===== */
.wf-toolbar {
    align-items: flex-start !important;
    gap: 12px !important;
    padding: 12px 14px !important;
    margin-bottom: 8px !important;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 16px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
}
.wf-toolbar > button.wf-toc-btn {
    flex: 0 0 auto !important;
    align-self: flex-start !important;
    min-height: 32px !important;
    height: 32px !important;
    padding: 0 12px !important;
    border-radius: 10px !important;
    font-size: 12.5px !important;
}
.wf-toolbar .form {
    background: transparent !important;
    border: 0 !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.wf-toolbar .wf-view-mode {
    flex: 0 0 auto !important;
    align-self: flex-start !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
    min-width: 0 !important;
}
.wf-toolbar .wf-view-mode .info,
.wf-toolbar .wf-view-mode .info-text,
.wf-toolbar .wf-view-mode span.info,
.wf-toolbar .wf-view-mode [data-testid="block-info"] + span,
.wf-toolbar .wf-view-mode p.info {
    display: none !important;
}
.wf-toolbar .wf-view-mode fieldset {
    background: transparent !important;
    border: 0 !important;
    padding: 0 !important;
}
.wf-toolbar .wf-toolbar-search label {
    background: transparent !important;
    border: 0 !important;
    padding: 0 !important;
}
.wf-toolbar .wf-view-mode > fieldset > legend,
.wf-toolbar .wf-view-mode .label {
    font-size: 11px !important;
    font-weight: 600 !important;
    color: var(--ov-muted) !important;
    margin-bottom: 4px !important;
}
.wf-toolbar .wf-view-mode .wrap {
    display: inline-flex !important;
    flex-wrap: nowrap !important;
    gap: 2px !important;
    padding: 3px !important;
    border-radius: 10px !important;
    background: color-mix(in srgb, var(--ov-text) 4.5%, var(--ov-card)) !important;
    border: 1px solid var(--ov-border) !important;
}
.wf-toolbar .wf-view-mode label {
    margin: 0 !important;
    padding: 4px 10px !important;
    border: 0 !important;
    border-radius: 7px !important;
    background: transparent !important;
    box-shadow: none !important;
    font-size: 12px !important;
    font-weight: 550 !important;
    color: var(--ov-muted) !important;
    white-space: nowrap !important;
    cursor: pointer !important;
}
.wf-toolbar .wf-view-mode label input[type="radio"] {
    position: absolute;
    width: 1px;
    height: 1px;
    opacity: 0;
}
.wf-toolbar .wf-view-mode label:has(input:checked) {
    background: var(--ov-card) !important;
    color: var(--ov-text) !important;
    font-weight: 650 !important;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.08) !important;
}
.wf-toolbar #wf-filter-chips {
    flex: 2 1 360px !important;
    min-width: 0 !important;
    padding: 0 !important;
    border-left: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
    border-right: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
}
.wf-toolbar .wf-toolbar-search {
    flex: 1 1 200px !important;
    align-self: flex-start !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
    padding: 0 !important;
}
.wf-toolbar .wf-toolbar-search label > span,
.wf-toolbar .wf-toolbar-search [data-testid="block-info"] {
    font-size: 11px !important;
    font-weight: 600 !important;
    color: var(--ov-muted) !important;
    margin-bottom: 4px !important;
}
.wf-toolbar .wf-toolbar-search textarea,
.wf-toolbar .wf-toolbar-search input {
    border-radius: 10px !important;
    border: 1px solid color-mix(in srgb, var(--ov-text) 12%, transparent) !important;
    background: var(--ov-nav-bg) !important;
    font-size: 13px !important;
}
.wf-toolbar .wf-toolbar-search textarea:focus,
.wf-toolbar .wf-toolbar-search input:focus {
    background: var(--ov-card) !important;
    border-color: var(--ov-accent) !important;
}
.wf-navigation-controls {
    align-items: center !important;
    flex-wrap: wrap !important;
    gap: 6px 8px !important;
    padding: 8px 12px !important;
    background: var(--ov-card);
    border: 1px solid var(--ov-border);
    border-radius: 12px;
    box-shadow: 0 2px 6px -2px rgba(15, 23, 42, 0.03);
    margin-bottom: 8px !important;
}
.wf-navigation-controls > button {
    flex: 0 0 auto !important;
    min-height: 34px !important;
    height: 34px !important;
    font-size: 12.5px !important;
    padding: 0 12px !important;
}
.wf-navigation-controls .wf-position-input {
    flex: 0 0 84px !important;
    min-width: 76px !important;
    max-width: 96px !important;
    padding: 0 !important;
    margin: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}
.wf-navigation-controls .wf-position-input input[type="number"] {
    height: 34px !important;
    min-height: 34px !important;
    padding: 4px 10px !important;
    font-size: 13px !important;
    font-variant-numeric: tabular-nums;
    text-align: center;
    background: var(--ov-nav-bg) !important;
    border: 1px solid var(--ov-border) !important;
    border-radius: 8px !important;
    box-sizing: border-box !important;
}
.wf-navigation-controls .wf-position-input input[type="number"]:focus {
    border-color: var(--ov-accent) !important;
    background: var(--ov-card) !important;
}
@media (max-width: 768px) {
    .tv-empty-hero { padding: 18px 16px; }
    .tv-empty-grid { grid-template-columns: 1fr; }
}
.gradio-container table { font-variant-numeric: tabular-nums; }
.gradio-container table:not(.file-preview) { border: 0; table-layout: auto; }
.gradio-container table:not(.file-preview) th,
.gradio-container table:not(.file-preview) td { border: 0; border-bottom: 1px solid var(--ov-border); }
.gradio-container table:not(.file-preview) th {
    line-height: 1.4; white-space: nowrap; word-break: normal; overflow-wrap: normal;
    background: var(--ov-table-header-bg);
}
.gradio-container table:not(.file-preview) tbody tr:nth-child(even) { background: var(--ov-nav-bg); }
.diagnostics-data-table .prose { overflow-x: auto; max-width: 100%; }
.diagnostics-data-table table { min-width: 100%; }
.diagnostics-data-table table th,
.diagnostics-data-table table td { white-space: nowrap; word-break: normal; overflow-wrap: normal; }
@media (max-width: 1100px) and (min-width: 769px) {
    .ov-kpi-grid { grid-template-columns: repeat(3, minmax(0, 1fr)); }
    .ov-kpi-card:nth-child(4)::before { display: none; }
    .ov-kpi-card:nth-child(n+4) {
        border-top: 1px dotted color-mix(in srgb, var(--ov-text) 16%, transparent);
    }
}
@media (max-width: 768px) {
    .upload-row {
        padding: 12px !important;
    }
    .upload-row > .row,
    .upload-row .tabitem > .row {
        flex-direction: column !important;
        align-items: stretch !important;
    }
    .upload-row > .row > *,
    .upload-row .tabitem > .row > * {
        width: 100% !important;
        min-width: 0 !important;
        max-width: 100% !important;
        flex: 1 1 auto !important;
    }
    .upload-row button.primary,
    .upload-row button.secondary {
        max-width: none !important;
    }
    .overview-actions-row {
        flex-direction: column !important;
        align-items: stretch !important;
    }
    .overview-actions-row > button,
    .overview-actions-row > a {
        width: 100% !important;
    }
}
@media (max-width: 600px) {
    .ov-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)) !important; }
    .ov-kpi-card:nth-child(odd)::before { display: none; }
    .ov-kpi-card:nth-child(n+3) {
        border-top: 1px dotted color-mix(in srgb, var(--ov-text) 16%, transparent);
    }
    .ov-kpi-card:last-child:nth-child(odd) { grid-column: 1 / -1; }
    .ov-kpi-value { overflow-wrap: anywhere; }
    .overview-issues-body { max-height: 24rem; }
    .gradio-container button[role="tab"] { min-height: 40px; padding: 8px 10px; font-size: 13px; }
}

@media (max-width: 768px) {
    .wf-toolbar #wf-filter-chips {
        border-left: 0;
        border-right: 0;
        border-top: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
        border-bottom: 1px solid color-mix(in srgb, var(--ov-text) 7%, transparent);
        padding: 8px 0 !important;
    }
    .analysis-starters-grid {
        grid-template-columns: 1fr;
    }
}

/* Keep Workflow chips usable when the desktop toolbar no longer fits. */
@media (max-width: 768px) {
    .wf-toolbar { flex-direction: column !important; align-items: stretch !important; }
    .wf-toolbar #wf-filter-chips,
    .wf-toolbar .wf-toolbar-search {
        width: 100% !important; min-width: 0 !important; max-width: 100% !important;
        flex: 0 0 auto !important;
    }
    .wf-toolbar #wf-filter-bar {
        width: 100%; min-width: 0; max-width: 100%; box-sizing: border-box;
    }
    .wf-toolbar > button { align-self: flex-start; }
    #wf-window-layout { flex-direction: column !important; }
    #wf-window-layout > .column { width: 100%; min-width: 0 !important; }
    #wf-window-layout > .detail-panel { order: -1; }
    #wf-toc-container .wf-toc-sidebar:not(.toc-hidden) {
        width: 100%; max-height: 9rem; display: grid;
        grid-template-columns: repeat(auto-fit, minmax(128px, 1fr));
    }
    #wf-toc-container .toc-title { grid-column: 1 / -1; }
}
"""

WORKFLOW_CSS = """
<style>
.wf-scroll {
    max-height: 75vh; overflow-y: auto; padding: 8px 4px 8px 0;
    scrollbar-width: thin; scrollbar-color: var(--wf-scroll-thumb) transparent;
}
.wf-scroll::-webkit-scrollbar { width: 6px; }
.wf-scroll::-webkit-scrollbar-thumb { background: var(--wf-scroll-thumb); border-radius: 3px; }
.wf-container { font-family: system-ui, -apple-system, 'Noto Sans SC', 'Noto Sans CJK SC', 'PingFang SC', 'Microsoft YaHei', 'Hiragino Sans GB', sans-serif; max-width: 680px; margin: 0 auto; }
.wf-card {
    border: 1px solid var(--wf-card-border); border-radius: 12px; padding: 12px 16px;
    cursor: pointer; transition: box-shadow 0.15s ease, transform 0.1s ease, border-color 0.15s ease;
    box-shadow: 0 1px 3px -1px rgba(15, 23, 42, 0.05);
    position: relative;
}
.wf-card:hover { box-shadow: 0 4px 14px -4px rgba(15, 23, 42, 0.12); transform: translateY(-1px); }
.wf-card.wf-active {
    border-left: 3.5px solid var(--ov-accent);
    box-shadow: 0 0 0 2px color-mix(in srgb, var(--ov-accent) 16%, transparent), 0 4px 12px -4px rgba(29,78,216,0.16);
}
/* Temporary pulse when jumping here from Overview charts / diagnostics. */
.wf-card.wf-flash {
    animation: wf-flash-pulse 2s ease-out 1;
    z-index: 2;
    border-color: var(--ov-accent) !important;
    border-width: 3px;
    border-left-width: 6px;
    background-color: color-mix(in srgb, var(--ov-accent) 22%, transparent);
    box-shadow: 0 0 0 4px color-mix(in srgb, var(--ov-accent) 45%, transparent),
                0 8px 28px rgba(29, 78, 216, 0.4);
}
@media (prefers-reduced-motion: reduce) {
    .wf-card, .wf-card.wf-flash { animation: none; transition: none; }
    .wf-card:hover { transform: none; }
}
@keyframes wf-flash-pulse {
    0% {
        transform: scale(1.02);
        background-color: color-mix(in srgb, var(--ov-accent) 38%, transparent);
        box-shadow: 0 0 0 8px color-mix(in srgb, var(--ov-accent) 50%, transparent),
                    0 10px 32px rgba(29, 78, 216, 0.5);
    }
    18% {
        transform: scale(1);
        background-color: color-mix(in srgb, var(--ov-accent) 28%, transparent);
        box-shadow: 0 0 0 5px color-mix(in srgb, var(--ov-accent) 42%, transparent),
                    0 8px 28px rgba(29, 78, 216, 0.42);
    }
    55% {
        background-color: color-mix(in srgb, var(--ov-accent) 22%, transparent);
        box-shadow: 0 0 0 4px color-mix(in srgb, var(--ov-accent) 35%, transparent),
                    0 6px 22px rgba(29, 78, 216, 0.35);
    }
    100% {
        transform: scale(1);
        background-color: color-mix(in srgb, var(--ov-accent) 0%, transparent);
        box-shadow: 0 0 0 0 color-mix(in srgb, var(--ov-accent) 0%, transparent),
                    0 2px 10px rgba(29, 78, 216, 0.15);
    }
}
.wf-connector {
    width: 2px; height: 20px; background: linear-gradient(to bottom, var(--wf-connector-from), var(--wf-connector-to));
    margin: 0 auto;
}
.wf-badge {
    display: inline-block; font-size: 10.5px; font-weight: 650; padding: 2px 8px;
    border-radius: 6px; margin-right: 4px; text-transform: uppercase; letter-spacing: 0.04em;
}
.wf-header { display: flex; align-items: center; flex-wrap: wrap; gap: 4px; }
.wf-meta {
    font-size: 12px; color: var(--wf-meta-color); margin-top: 6px;
    display: flex; gap: 10px; flex-wrap: wrap;
    font-variant-numeric: tabular-nums;
}
.wf-meta span { white-space: nowrap; }
.wf-preview {
    font-size: 12px; color: var(--wf-preview-color); margin-top: 6px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
    max-height: 1.4em; line-height: 1.4;
}

/* Expanded view: full step content below the card header. */
.wf-expand-body { margin-top: 8px; }
.wf-expand-body .tv-text { font-size: 13px; }

.wf-code-block {
    background: #0d1117; border: 1px solid #30363d; border-radius: 6px;
    margin: 6px 0; overflow-x: auto; position: relative;
}
.wf-code-lang {
    position: absolute; top: 4px; right: 8px;
    font-size: 10px; color: #8b949e; text-transform: uppercase;
    letter-spacing: 0.5px; user-select: none;
}
.wf-code-block pre {
    margin: 0; padding: 10px 14px; overflow-x: auto;
}
.wf-code-block code {
    font-family: 'Fira Code', 'Cascadia Code', 'JetBrains Mono', 'Consolas', monospace;
    font-size: 12px; line-height: 1.5; color: #c9d1d9;
    white-space: pre; display: block;
}
/* Pygments syntax highlighting (github-dark) */
""" + _pygments_css + """
.wf-icons { font-size: 11px; color: var(--wf-meta-color); }
</style>
<!-- Click handling via Gradio js_on_load + trigger() -->
"""
