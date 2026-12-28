"""Centralized CSS constants for the Converge UI."""

CONVERGE_CSS = """
/* ── Converge theme tokens (light) ──────────────────────────── */
:root {
    --cvg-bg: #f6f8fc;
    --cvg-card: #ffffff;
    --cvg-border: #dce3ef;
    --cvg-text: #0f172a;
    --cvg-muted: #5b6473;
    --cvg-accent: #1d4ed8;
    --cvg-success: #059669;
    --cvg-warn: #b45309;
    --cvg-bad: #dc2626;
    --cvg-warning-bg: #fffbeb;
    --cvg-warning-border: #f59e0b;
    --cvg-warning-text: #92400e;
    --cvg-badge-bg: #eef3ff;
    --cvg-badge-text: #1d4ed8;
    --cvg-table-header-bg: #f1f5f9;
    --cvg-table-alt-bg: #f8fafc;
}

/* ── Converge theme tokens (dark) ───────────────────────────── */
@media (prefers-color-scheme: dark) {
    :root {
        --cvg-bg: #0f172a;
        --cvg-card: #1e293b;
        --cvg-border: #334155;
        --cvg-text: #e2e8f0;
        --cvg-muted: #94a3b8;
        --cvg-accent: #60a5fa;
        --cvg-success: #34d399;
        --cvg-warn: #fbbf24;
        --cvg-bad: #f87171;
        --cvg-warning-bg: #422006;
        --cvg-warning-border: #b45309;
        --cvg-warning-text: #fde68a;
        --cvg-badge-bg: #1e3a5f;
        --cvg-badge-text: #93c5fd;
        --cvg-table-header-bg: #1e293b;
        --cvg-table-alt-bg: #0f172a;
    }
}

/* Shared control rhythm with the trajectory dashboard. */
.gradio-container {
    background: var(--cvg-bg) !important;
    --body-background-fill: var(--cvg-bg);
    --background-fill-primary: var(--cvg-card);
    --background-fill-secondary: #f8fafc;
    --border-color-primary: var(--cvg-border);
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
    --button-small-radius: 8px;
    --button-large-radius: 8px;
    --block-radius: 12px;
    --input-radius: 8px;
}
#tv-converge-header .tv-header {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 6px 12px;
}
#tv-converge-header .tv-brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: -0.03em;
    color: var(--cvg-text);
}
#tv-converge-header .tv-brand::before {
    content: "";
    display: inline-block;
    width: 10px;
    height: 10px;
    border-radius: 3px;
    background: linear-gradient(135deg, #2563eb 0%, #1d4ed8 100%);
    box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.14);
    flex-shrink: 0;
}
#tv-converge-header .tv-subtitle {
    font-size: 12.5px;
    font-weight: 500;
    color: var(--cvg-muted);
}
#converge-tabs > .tab-wrapper {
    background: var(--cvg-card);
    border: 1px solid var(--cvg-border);
    border-radius: 12px;
    padding: 4px 8px 0;
    margin-bottom: 14px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
#converge-tabs > .tab-wrapper > .tab-container {
    border-bottom: 0;
    gap: 4px;
}
#converge-tabs button[role="tab"] {
    padding: 9px 14px;
    font-size: 13.5px;
    font-weight: 550;
    color: var(--cvg-muted);
    border-radius: 8px 8px 0 0;
    transition: color 0.15s ease, background-color 0.15s ease;
}
#converge-tabs button[role="tab"]:hover {
    color: var(--cvg-text);
    background: var(--cvg-bg);
}
#converge-tabs button[role="tab"][aria-selected="true"] {
    color: var(--cvg-accent);
    border-bottom: 2.5px solid var(--cvg-accent);
    font-weight: 700;
}
.cvg-input-card {
    background: var(--cvg-card) !important;
    border: 1px solid var(--cvg-border) !important;
    border-radius: 16px !important;
    padding: 18px 20px !important;
    margin-bottom: 16px !important;
    gap: 12px !important;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02) !important;
}
.cvg-input-card button[aria-dropeffect="copy"] {
    padding: 24px 12px 10px !important;
    border: 1.5px dashed #cbd5e1 !important;
    border-radius: 10px !important;
    background: #f8fafc !important;
    transition: border-color 0.15s ease, background-color 0.15s ease !important;
}
.cvg-input-card button[aria-dropeffect="copy"] .wrap {
    font-size: 12.5px !important;
    gap: 2px !important;
}
.cvg-input-card button[aria-dropeffect="copy"] .icon-wrap {
    transform: scale(0.8);
    margin-bottom: 0 !important;
}
.cvg-input-card button[aria-dropeffect="copy"]:hover {
    border-color: var(--cvg-accent) !important;
    background: #f0f5ff !important;
}
.cvg-input-card .cvg-options-row {
    align-items: stretch !important;
    gap: 14px !important;
}
.cvg-input-card .cvg-ba-options {
    align-items: center !important;
    gap: 14px 20px !important;
}
.cvg-input-card .cvg-settings-col {
    justify-content: center;
    gap: 10px !important;
}
.cvg-manifest-guide {
    margin-top: 4px !important;
    border: 1px solid var(--cvg-border) !important;
    border-radius: 10px !important;
    background: var(--cvg-table-alt-bg) !important;
}
.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
    accent-color: #1d4ed8;
}
.cvg-input-card .cvg-action-row {
    justify-content: flex-start !important;
    padding-top: 2px;
}
.cvg-input-card .cvg-action-row > button {
    flex: 0 0 auto !important;
    min-height: 38px;
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(29, 78, 216, 0.25);
}
#converge-tabs [data-testid="plot"] {
    background: var(--cvg-card);
    border-radius: 12px;
    border: 1px solid var(--cvg-border);
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.cvg-report table th { white-space: nowrap; word-break: normal; overflow-wrap: normal; }
.cvg-report table td { word-break: normal; overflow-wrap: normal; }
/* Embedded reports follow the host theme; standalone reports retain the
   Converge light/dark palette. Explicit cells override Gradio typography. */
.cvg-report table th,
.cvg-report table td,
.gradio-container .cvg-report table th,
.gradio-container .cvg-report table td {
    color: var(--body-text-color, var(--cvg-text));
    border-left: 0 !important;
    border-right: 0 !important;
    border-top: 0 !important;
}
.cvg-report table th,
.gradio-container .cvg-report table th {
    background: var(--background-fill-secondary, var(--cvg-table-header-bg));
}
.cvg-table-wrap {
    width: 100%;
    max-width: 100%;
    overflow-x: auto;
    -webkit-overflow-scrolling: touch;
    border: 1px solid var(--cvg-border);
    border-radius: 12px;
    margin: 0.65rem 0 1.1rem;
    background: var(--block-background-fill, var(--cvg-card));
}
.cvg-table-wrap > table,
.gradio-container .cvg-table-wrap table {
    margin: 0 !important;
    border: 0 !important;
    font-variant-numeric: tabular-nums;
}
.gradio-container .cvg-table-wrap table thead,
.gradio-container .cvg-table-wrap table tbody,
.gradio-container .cvg-table-wrap table tr {
    border: 0 !important;
    border-top: 0 !important;
    border-bottom: 0 !important;
}
.cvg-table-wrap tbody tr:hover td {
    background: color-mix(in srgb, var(--cvg-accent) 4%, transparent);
}
.cvg-table-wrap tbody tr:last-child td {
    border-bottom: 0 !important;
}
.cvg-patterns-table tbody td:first-child {
    font-weight: 600;
    white-space: nowrap;
}
.cvg-evidence-code {
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px;
    padding: 2px 6px;
    border-radius: 5px;
    background: color-mix(in srgb, var(--cvg-text) 4%, transparent);
    border: 1px solid color-mix(in srgb, var(--cvg-text) 8%, transparent);
}
/* OpenUI-inspired unified comparison KPI strip with dotted vertical dividers */
.cvg-kpi-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 0;
    margin: 0.75rem 0 1.25rem;
    background: var(--block-background-fill, var(--cvg-card));
    border: 1px solid var(--cvg-border);
    border-radius: 14px;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
    overflow: hidden;
}
.cvg-kpi-card {
    position: relative;
    background: transparent;
    border: 0;
    border-radius: 0;
    padding: 14px 16px;
    min-width: 0;
}
.cvg-kpi-card + .cvg-kpi-card::before {
    content: "";
    position: absolute;
    left: 0;
    top: 14px;
    bottom: 14px;
    border-left: 1px dotted color-mix(in srgb, var(--cvg-text) 16%, transparent);
    pointer-events: none;
}
.cvg-kpi-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    margin-bottom: 6px;
}
.cvg-kpi-label {
    font-size: 12px;
    font-weight: 550;
    letter-spacing: -0.005em;
    color: var(--cvg-muted);
    margin: 0;
}
.cvg-delta {
    display: inline-flex;
    align-items: center;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 11px;
    font-weight: 600;
    line-height: 1.4;
    font-variant-numeric: tabular-nums;
    white-space: nowrap;
}
.cvg-delta-good {
    background: color-mix(in srgb, var(--cvg-success) 13%, transparent);
    color: var(--cvg-success);
}
.cvg-delta-bad {
    background: color-mix(in srgb, var(--cvg-bad) 13%, transparent);
    color: var(--cvg-bad);
}
.cvg-delta-neutral {
    background: color-mix(in srgb, var(--cvg-muted) 12%, transparent);
    color: var(--cvg-muted);
}
.cvg-kpi-val {
    font-size: 19px;
    font-weight: 650;
    color: var(--body-text-color, var(--cvg-text));
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
    line-height: 1.2;
    overflow-wrap: anywhere;
}
.cvg-kpi-sub {
    font-size: 11.5px;
    color: var(--cvg-muted);
    margin-top: 5px;
    font-variant-numeric: tabular-nums;
}
.cvg-token-coverage {
    margin: 0.5rem 0 1.1rem;
    padding: 11px 15px;
    border-radius: 12px;
    background: var(--background-fill-secondary, var(--cvg-table-alt-bg));
    border: 1px solid var(--cvg-border);
    font-size: 12px;
    color: var(--cvg-muted);
    line-height: 1.55;
}
.cvg-token-coverage p {
    margin: 2px 0;
}
.cvg-glossary {
    margin: 0.35rem 0 1rem;
    padding: 9px 14px;
    border: 1px solid var(--cvg-border);
    border-radius: 12px;
    background: var(--background-fill-secondary, var(--cvg-table-alt-bg));
    font-size: 12px;
    color: var(--cvg-muted);
}
.cvg-glossary summary {
    cursor: pointer;
    font-weight: 600;
    color: var(--body-text-color, var(--cvg-text));
    user-select: none;
}
.cvg-glossary-intro {
    margin: 8px 0 6px;
}
.cvg-glossary-list {
    margin: 0 0 2px 18px;
    padding: 0;
    line-height: 1.55;
}
.cvg-glossary-list li {
    margin: 3px 0;
}

/* ── Report panel ───────────────────────────────────────────── */
.cvg-report {
    min-width: 0;
    max-width: 100%;
    overflow-x: auto;
    font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI',
        'Noto Sans SC', 'Noto Sans CJK SC', sans-serif;
    background: var(--block-background-fill, var(--cvg-card));
    border: 1px solid var(--block-border-color, var(--cvg-border));
    border-radius: 16px;
    padding: 1.5rem;
    box-shadow: 0 3px 8px -3px rgba(15, 23, 42, 0.04), 0 1px 2px -2px rgba(15, 23, 42, 0.02);
    color: var(--body-text-color, var(--cvg-text));
    line-height: 1.6;
}

.cvg-report h2 {
    font-size: 1.1rem;
    font-weight: 650;
    letter-spacing: -0.01em;
    margin: 1.35rem 0 0.75rem;
    color: var(--body-text-color, var(--cvg-text));
    border-bottom: 1px solid var(--cvg-border);
    padding-bottom: 0.45rem;
}

.cvg-report h3 {
    font-size: 0.98rem;
    font-weight: 600;
    margin: 1rem 0 0.5rem;
    color: var(--body-text-color, var(--cvg-text));
}

/* ── Outcome table ──────────────────────────────────────────── */
.cvg-outcome-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.75rem 0;
    font-size: 0.875rem;
}

.cvg-outcome-table th {
    background: var(--cvg-table-header-bg);
    font-weight: 600;
    font-size: 0.78rem;
    text-align: left;
    padding: 0.65rem 0.9rem;
    border-bottom: 1px solid var(--cvg-border);
}

.cvg-outcome-table td {
    padding: 0.62rem 0.9rem;
    border-bottom: 1px solid var(--cvg-border);
}

.cvg-outcome-table tr:nth-child(even) td {
    background: var(--background-fill-secondary, var(--cvg-table-alt-bg));
}

/* ── Milestone table ────────────────────────────────────────── */
.cvg-milestone-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.75rem 0;
    font-size: 0.875rem;
}

.cvg-milestone-table th {
    background: var(--cvg-table-header-bg);
    font-weight: 600;
    font-size: 0.78rem;
    text-align: left;
    padding: 0.65rem 0.9rem;
    border-bottom: 1px solid var(--cvg-border);
}

.cvg-milestone-table td {
    padding: 0.62rem 0.9rem;
    border-bottom: 1px solid var(--cvg-border);
}

.cvg-milestone-table tr:nth-child(even) td {
    background: var(--background-fill-secondary, var(--cvg-table-alt-bg));
}

/* ── Warning callout ────────────────────────────────────────── */
.cvg-warning {
    background: var(--cvg-warning-bg);
    border: 1px solid var(--cvg-warning-border);
    border-left: 2.5px solid var(--cvg-warning-border);
    border-radius: 12px;
    padding: 0.75rem 1rem;
    margin: 0.5rem 0;
    color: var(--cvg-warning-text);
    font-size: 0.875rem;
    line-height: 1.5;
}

/* ── Badge ──────────────────────────────────────────────────── */
.cvg-badge {
    display: inline-block;
    background: var(--cvg-badge-bg);
    color: var(--cvg-badge-text);
    font-size: 0.75rem;
    font-weight: 600;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}

/* ── Anchor analysis section ────────────────────────────────── */
.cvg-anchor-section {
    margin: 1rem 0;
}

.cvg-anchor-table {
    width: 100%;
    border-collapse: collapse;
    margin: 0.75rem 0;
    font-size: 0.875rem;
}

.cvg-anchor-table th {
    background: var(--cvg-table-header-bg);
    font-weight: 600;
    text-align: left;
    padding: 0.5rem 0.75rem;
    border-bottom: 2px solid var(--cvg-border);
}

.cvg-anchor-table td {
    padding: 0.5rem 0.75rem;
    border-bottom: 1px solid var(--cvg-border);
}

.cvg-anchor-table tr:nth-child(even) td {
    background: var(--background-fill-secondary, var(--cvg-table-alt-bg));
}

.cvg-anchor-metric {
    font-size: 0.9rem;
    color: var(--cvg-muted);
    margin: 0.5rem 0;
}

/* ── Note callout ───────────────────────────────────────────── */
.cvg-note {
    background: var(--cvg-bg);
    border: 1px solid var(--cvg-border);
    border-radius: 6px;
    padding: 0.5rem 0.75rem;
    margin: 0.35rem 0;
    color: var(--cvg-muted);
    font-size: 0.8rem;
    line-height: 1.4;
}
@media (max-width: 900px) {
    .cvg-kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .cvg-kpi-card:nth-child(odd)::before { display: none; }
    .cvg-kpi-card:nth-child(n+3) {
        border-top: 1px dotted color-mix(in srgb, var(--cvg-text) 16%, transparent);
    }
}
@media (max-width: 600px) {
    .cvg-report { padding: 0.85rem; }
    .cvg-kpi-grid { grid-template-columns: 1fr; }
    .cvg-kpi-card::before { display: none; }
    .cvg-kpi-card + .cvg-kpi-card {
        border-top: 1px dotted color-mix(in srgb, var(--cvg-text) 16%, transparent);
    }
    .cvg-outcome-table th, .cvg-outcome-table td,
    .cvg-milestone-table th, .cvg-milestone-table td,
    .cvg-anchor-table th, .cvg-anchor-table td { padding: 0.45rem 0.6rem; }
}

"""
