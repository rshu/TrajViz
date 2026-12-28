"""Markdown and HTML display string generation."""

import html
import re

from ..i18n import text as ui_text
from .analysis import hotspots
from .metrics import wall_clock_fmt  # noqa: F401  (re-exported: the display layer's callers import it here)


_VERDICT_STYLES = {
    "good": ("var(--ov-success, #16a34a)",
             "var(--ov-chip-good-bg, #f0fdf4)", "var(--ov-chip-good-border, #bbf7d0)"),
    "warn": ("var(--ov-warn, #d97706)",
             "var(--ov-chip-warn-bg, #fffbeb)", "var(--ov-chip-warn-border, #fde68a)"),
    "bad":  ("var(--ov-bad, #dc2626)",
             "var(--ov-chip-bad-bg, #fef2f2)", "var(--ov-chip-bad-border, #fecaca)"),
}

_WHITESPACE_RUN = re.compile(r"\s+")



def _success_text(rate: float | None) -> str:
    """"X% success", or "no success rate" when there were no tool calls."""
    return f"{rate}% success" if isinstance(rate, (int, float)) else "no success rate"

def _display_text(value: object) -> str:
    """Flatten an untrusted scalar to a single line of display text.

    Every scalar rendered here comes out of the opened trajectory (role, agent
    id, finish reason, tool and model names), and both sinks are line-oriented:
    a newline ends the markdown block it sits in, and the report's HTML pass
    then hands the *next* line to the browser as live markup. Collapsing
    whitespace runs keeps the payload inside its own cell, where the caller's
    ``html.escape`` renders it inert.
    """
    return _WHITESPACE_RUN.sub(" ", str(value)).strip()


def _md_cell_text(value: object) -> str:
    r"""Flatten an untrusted scalar for use inside a markdown table cell.

    As :func:`_display_text`, plus the cell delimiter: a bare ``|`` would open
    a new column and shift every later value one cell to the left. ``\|`` is
    the markdown escape, and ``report._md_table_to_html`` splits on unescaped
    pipes only, so both sinks render it as one literal pipe.
    """
    return _display_text(value).replace("|", "\\|")


_BACKTICK_RUN = re.compile(r"`+")


def _md_code(value: object) -> str:
    r"""An untrusted scalar as one literal inline code span in a table cell.

    A code span ends at the next backtick run as long as the one that opened
    it, so a backtick inside the value would end a one-backtick span early and
    hand the rest of the value to the renderer as live markup. A fence longer
    than any run inside holds the value literally; the padding spaces, which
    CommonMark strips, keep a backtick at either end off the fence.
    """
    text = _md_cell_text(value)
    runs = _BACKTICK_RUN.findall(text)
    if not runs:
        return f"`{text}`"
    fence = "`" * (max(len(run) for run in runs) + 1)
    return f"{fence} {text} {fence}"


# Only a column-zero fence has unambiguous scope without a Markdown block
# parser. An indented fence can belong to a list and end implicitly when the
# list ends, so conservatively escape its content as ordinary prose.
_FENCE_OPEN = re.compile(r"^(`{3,}|~{3,})(.*)$")


def _inert_prose(text: str) -> str:
    return text.replace("<", "&lt;").replace("![", "!\\[")


def _inert_chat_line(line: str) -> str:
    """Preserve unambiguous inline code, escaping the surrounding prose.

    An escaped opening backtick is prose, whereas backslashes inside a code
    span are literal. Match whole delimiter runs, as CommonMark does. Unmatched
    delimiters are escaped so they cannot pair across lines and change which
    later text the renderer considers code. Indexing the next same-length run
    keeps unmatched delimiters linear to process.
    """
    runs = list(_BACKTICK_RUN.finditer(line))
    next_same: list[int | None] = [None] * len(runs)
    last_by_length: dict[int, int] = {}
    for i in range(len(runs) - 1, -1, -1):
        length = len(runs[i].group())
        next_same[i] = last_by_length.get(length)
        last_by_length[length] = i
    parts, last, i = [], 0, 0
    while i < len(runs):
        opened = runs[i]
        start = opened.start()
        while start and line[start - 1] == "\\":
            start -= 1
        closed_at = next_same[i]
        escaped = (opened.start() - start) % 2
        if escaped or closed_at is None:
            parts.append(_inert_prose(line[last:opened.start()]))
            # An odd backslash run already escapes the first tick, but every
            # remaining tick must also be literal rather than a new opener.
            parts.append(("`" if escaped else "\\`") + "\\`" * (len(opened.group()) - 1))
            last = opened.end()
            i += 1
            continue
        closed = runs[closed_at]
        parts += [_inert_prose(line[last:opened.start()]), line[opened.start():closed.end()]]
        last, i = closed.end(), closed_at + 1
    return "".join(parts) + _inert_prose(line[last:])


def safe_chat_markdown(text: str) -> str:
    """Chat message text that still renders as Markdown but cannot load or run anything.

    Chat messages quote tool errors from the opened trajectory, and a model
    reply can follow instructions injected there. Gradio renders chat Markdown
    with raw HTML through a sanitizer that keeps images, styles and SVG links,
    so outside code (where markup is already literal) every ``<`` is escaped
    and image syntax is shown as text instead of being fetched.
    """
    # Markdown normalizes CR and CRLF before parsing blocks. A closing fence
    # hidden behind a CR must end our protected code region too.
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    fence: str | None = None
    for i, line in enumerate(lines):
        if fence is not None:
            if line.strip().startswith(fence) and set(line.strip()) == {fence[0]}:
                fence = None
            continue
        opened = _FENCE_OPEN.match(line)
        # Backtick fence info strings cannot contain another backtick. Such a
        # line is ordinary Markdown; treating it as a fence would leave later
        # HTML and images live even though the renderer rejects the opener.
        if opened and not (opened.group(1)[0] == "`" and "`" in opened.group(2)):
            fence = opened.group(1)
            continue
        lines[i] = _inert_chat_line(line)
    return "\n".join(lines)


def _metric_chip(label: str, value: str, *, wide: bool = False,
                 verdict: str | None = None, hint: str = "", localize_label: bool = True) -> str:
    """Render a single metric as a compact card chip (HTML).

    *verdict* adds a colored left border (good/warn/bad).
    *hint* adds a subtitle line below the value.
    """
    # label/value can be untrusted (tool, model, agent names); flatten to one
    # line (a newline would break the chip out of its markdown block) and
    # escape for HTML.
    # Names read from the trajectory opt out explicitly; a tool named "Input"
    # is data, whereas the Input metric caption is application-owned text.
    label = ui_text(_display_text(label)) if localize_label else html.escape(_display_text(label))
    value = html.escape(_display_text(value))
    hint = ui_text(_display_text(hint)) if hint else ""
    min_w = "140px" if wide else "118px"
    accent_bar = ""
    bg = "var(--ov-chip-bg, #f8fafc)"
    border_color = "var(--ov-chip-border, #e2e8f0)"
    if verdict and verdict in _VERDICT_STYLES:
        color, bg, border_color = _VERDICT_STYLES[verdict]
        accent_bar = f"box-shadow:inset 3px 0 0 {color};"
    hint_html = (f"<span style='font-size:10.5px;color:var(--ov-chip-hint, #94a3b8);margin-top:2px;'>{hint}</span>"
                 if hint else "")
    return (
        f"<div style='display:inline-flex;flex-direction:column;justify-content:space-between;"
        f"background:{bg};border:1px solid {border_color};border-radius:10px;padding:9px 11px;"
        f"min-width:{min_w};font-variant-numeric:tabular-nums;{accent_bar}'>"
        f"<span style='font-size:10.5px;font-weight:550;color:var(--ov-chip-label, #64748b);"
        f"letter-spacing:0.02em;text-transform:uppercase;margin-bottom:3px;'>{label}</span>"
        f"<span style='font-size:15px;color:var(--ov-chip-value, #1e293b);font-weight:650;'>{value}</span>"
        f"{hint_html}"
        f"</div>"
    )


def _metric_grid(chips: list[str], title: str = "") -> str:
    """Wrap chips in a responsive OpenUI Bento grid with optional title."""
    header = f"### {title}\n\n" if title else ""
    return (
        header
        + "<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(140px,1fr));gap:8px;'>"
        + "".join(chips)
        + "</div>\n"
    )


_FINISH_LABELS = {
    "tool-calls": "Tool Call",
    "stop": "Completed",
    "end_turn": "End Turn",
}


def _friendly_finish(raw: str | None) -> str:
    """Map internal finish-reason enums to user-friendly labels."""
    if not raw:
        return ""
    return _FINISH_LABELS.get(raw, raw.replace("-", " ").replace("_", " ").title())






def _step_link_md(idx) -> str:
    """A step number as a link that jumps to the Workflow card for that step.

    An anchor with a fragment href: the dashboard's delegated click handler
    (insight.py) turns ``#tv-step-N`` into a Workflow jump. A raw ``onclick``
    would be stripped by the client-side markdown sanitizer (DOMPurify
    removes event-handler attributes), which is why the HTML panels can use
    onclick spans but markdown tables cannot.
    """
    return f"<a href='#tv-step-{idx}' class='insight-step-link'>{idx}</a>"


def _number(value: int | float | None, spec: str = ",") -> str:
    """Format an observed number without turning unavailable evidence into zero."""
    return "N/A" if value is None else format(value, spec)


def _build_hotspots_md(rows: list[dict], *, steps: list[dict] | None = None) -> str:
    """Build markdown tables for top latency/token/cache-miss hotspots."""
    picked = hotspots(rows, steps=steps)
    top_d, top_t = picked["slowest"], picked["heaviest"]

    def fmt_table(items: list[dict], value_field: str, value_header: str,
                  value_fmt: str, extra_cols: list[tuple[str, str, str]] | None = None) -> str:
        if not items:
            return "*No data*"
        extra = extra_cols or [("tokens_total", "Tokens", ","), ("tool_calls", "Tool Calls", "")]
        hdr = " | ".join(h for _, h, _ in extra)
        lines = [
            f"| Step | Role | {value_header} | {hdr} |",
            "|---:|---|" + "---:|" * (1 + len(extra)),
        ]
        for r in items:
            v = r[value_field]
            v_str = format(v, value_fmt) if isinstance(v, (int, float)) else str(v)
            extras = " | ".join(
                format(r[f], ef) if isinstance(r[f], (int, float)) and ef else str(r[f])
                for f, _, ef in extra
            )
            lines.append(
                f"| {_step_link_md(r['index'])} | {_md_code(r['role'])} | {v_str} | {extras} |"
            )
        return "\n".join(lines)

    sections = [
        "### Message Hotspots\n\n"
        "**Top latency steps**\n\n"
        + fmt_table(top_d, "duration", "Duration (s)", ".2f")
        + "\n\n**Top token-load steps**\n\n"
        + fmt_table(top_t, "tokens_total", "Tokens", ",",
                    extra_cols=[("tool_calls", "Tool Calls", ""),
                                ("duration", "Duration (s)", ".2f")])
    ]

    # Lowest cache ratio (assistant steps with tokens, excluding 0-token steps).
    # Skip the table entirely if no step reports any cache read — otherwise the
    # table is just five rows of 0.0% (uninformative) for trajectories whose
    # provider doesn't emit cache metrics (e.g., some Codex sessions).
    # `cache_ratio` is None for a self-inconsistent record; such a row has no
    # place in a table ranked by cache share.
    low_cache = picked["lowest_cache_read"]
    if low_cache:
        lines = [
            "| Step | Role | Cache Read % | Fresh Input | Tokens |",
            "|---:|---|---:|---:|---:|",
        ]
        for r in low_cache:
            lines.append(
                f"| {_step_link_md(r['index'])} | {_md_code(r['role'])} | "
                f"{r['cache_ratio'] * 100:.1f}% | "
                f"{_number(r['non_cache_tokens'])} | {_number(r['tokens_total'])} |"
            )
        sections.append(
            "\n\n**Lowest cache read steps** (optimization targets)\n\n"
            + "\n".join(lines)
        )

    # Steps that enlarged the next prompt the most: what actually pushed the
    # context window forward. Skipped when no step has a successor call.
    growth = picked["top_growth"]
    if growth:
        lines = [
            "| Step | Context Growth | Own Completion | New Content | Tool Calls |",
            "|---:|---:|---:|---:|---:|",
        ]
        for r in growth:
            lines.append(
                f"| {_step_link_md(r['index'])} | +{r['growth']:,} | {r['own_completion']:,} | "
                f"{r['new_content']:,} | {r['tool_calls']} |"
            )
        sections.append(
            "\n\n**Top context-growth steps** (how much each step enlarged the next prompt)\n\n"
            + "\n".join(lines)
            + "\n\n*Own Completion = the step's output + reasoning; "
            "New Content = tool results and user messages that landed in the next prompt.*"
        )

    return "".join(sections)


def _build_per_message_md(rows: list[dict], limit: int = 80) -> str:
    """Build a compact per-message diagnostics table."""
    if not rows:
        return "*No messages parsed.*"

    has_agent = any(r.get("agent") for r in rows)

    lines = ["### Per-Message Diagnostics", ""]
    if has_agent:
        lines.append(
            "| Step | Role | Agent | Finish | Duration (s) | Tokens | Processed tok/s | Cache Read % | Fresh Input | Tool Calls |"
        )
        lines.append("|---:|---|---|---|---:|---:|---:|---:|---:|---:|")
    else:
        lines.append(
            "| Step | Role | Finish | Duration (s) | Tokens | Processed tok/s | Cache Read % | Fresh Input | Tool Calls |"
        )
        lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")

    for r in rows[:limit]:
        dur = "N/A" if r["duration"] is None else f"{r['duration']:.2f}"
        tokps = "N/A" if r["tokens_per_sec"] is None else f"{r['tokens_per_sec']:.1f}"
        cache_pct = "N/A" if r["cache_ratio"] is None else f"{r['cache_ratio'] * 100:.1f}%"
        # role/agent/finish are trajectory strings: flatten before they become
        # table cells (see `_md_cell_text`).
        role = _md_code(r['role'])
        finish = _md_code(_display_text(_friendly_finish(r['finish'])) or '-')
        if has_agent:
            agent = _md_code(_display_text(r.get("agent", "")) or "Main agent")
            lines.append(
                f"| {r['index']} | {role} | {agent} | {finish} | {dur} | "
                f"{_number(r['tokens_total'])} | {tokps} | {cache_pct} | "
                f"{_number(r['non_cache_tokens'])} | {r['tool_calls']} |"
            )
        else:
            lines.append(
                f"| {r['index']} | {role} | {finish} | {dur} | "
                f"{_number(r['tokens_total'])} | {tokps} | {cache_pct} | "
                f"{_number(r['non_cache_tokens'])} | {r['tool_calls']} |"
            )
    if len(rows) > limit:
        lines.append(f"\n*Showing first {limit} / {len(rows)} messages.*")
    return "\n".join(lines)


def format_performance_md(metrics: dict, wall_fmt: str) -> str:
    """Format performance & token metrics as a markdown table."""
    tok = metrics["tokens"]
    def _seconds(value: int | float | None) -> str:
        return "N/A" if value is None else f"{value}s"

    timing_chips = [
        _metric_chip("Steps", str(metrics["total_steps"])),
        _metric_chip("Wall-clock", wall_fmt),
        _metric_chip("Avg duration", _seconds(metrics['avg_duration'])),
        _metric_chip("Med / P95", f"{_seconds(metrics['median_duration'])} / {_seconds(metrics['p95_duration'])}", wide=True),
        _metric_chip("Max duration", _seconds(metrics['max_duration'])),
    ]
    # Token breakdown: show N/A when format doesn't provide subcategories
    has_breakdown = any((tok.get(key) or 0) > 0 for key in ('input', 'output', 'cache_read'))
    def _tok_val(v: int | None) -> str:
        return _number(v) if has_breakdown or metrics.get("data_quality", {}).get("source") == "otlp" else "N/A"
    reasoning_val = (
        _number(tok['reasoning'])
        if has_breakdown and metrics.get("reasoning_tokens_reported")
        else "N/A"
    )

    # Steps whose input was not a usable count are excluded from the sum, so
    # the chip must say the total is partial. When EVERY step was excluded,
    # "Input 0" would be an affirmative false count on a real session.
    input_dropped = metrics.get("input_tokens_unusable_steps") or 0
    if input_dropped and (tok["input"] or 0) <= 0:
        input_val = "N/A"
        input_hint = f"{input_dropped} step(s) reported a negative input count"
    elif input_dropped:
        input_val = _tok_val(tok["input"])
        input_hint = f"partial — excludes {input_dropped} step(s) with a negative input count"
    else:
        input_val = _tok_val(tok["input"])
        input_hint = ""

    token_chips = [
        _metric_chip("Total tokens", _number(tok['total'])),
        _metric_chip("Input", input_val, wide=bool(input_hint), hint=input_hint),
        _metric_chip("Output", _tok_val(tok['output'])),
        _metric_chip("Reasoning", reasoning_val),
        _metric_chip("Cache read", _tok_val(tok['cache_read'])),
        _metric_chip("Cache write", _tok_val(tok['cache_write'])),
        _metric_chip("Fresh input",
                     f"{_number(metrics['non_cache_tokens'])} ({metrics['non_cache_ratio']}%)"
                     if has_breakdown and metrics.get('non_cache_ratio') is not None else "N/A"),
    ]
    eff_chips = [
        # Assistant-step denominator on purpose: this chip is read against
        # "Med tok/step" / "P95 tok/step" in the Behavioral grid, and those use
        # assistant rows only. `avg_tokens_per_step` (all steps, user turns
        # included) is still emitted for continuity but is not comparable here.
        _metric_chip("Avg tok/asst step", _number(metrics['avg_tokens_per_assistant_step'])),
        _metric_chip("Total processed tok/sec", _number(metrics['tokens_per_second'])),
        _metric_chip("Median processed tok/sec", _number(metrics['median_tokens_per_second'])),
        _metric_chip("Out/In ratio",
                     str(metrics["output_input_ratio"])
                     if has_breakdown and metrics.get("output_input_ratio") is not None
                     else "N/A"),
        _metric_chip("Tok/tool call", _number(metrics['tokens_per_tool'])),
    ]

    tool_chips = [
        _metric_chip(k, str(v), localize_label=False)
        for k, v in sorted(metrics["tool_breakdown"].items(), key=lambda x: -x[1])
    ]
    # Build agent chips with main agent included and sub-agents labeled
    agent_bd = metrics.get("agent_breakdown", {})
    agent_labels = metrics.get("agent_labels") or {}
    sub_agent_steps = sum(agent_bd.values())
    main_agent_steps = metrics.get("assistant_steps", 0) - sub_agent_steps
    agent_chips = []
    if agent_bd:
        agent_chips.append(_metric_chip("main agent", f"{main_agent_steps} steps", wide=True))
        for k, v in sorted(agent_bd.items(), key=lambda x: -x[1]):
            label = agent_labels.get(k) or f"sub-agent {k[:12]}"
            agent_chips.append(_metric_chip(label, f"{v} steps", wide=True, localize_label=False))
    model_chips = [
        _metric_chip(k, str(v), localize_label=False)
        for k, v in sorted(metrics.get("model_breakdown", {}).items(), key=lambda x: -x[1])
    ]

    sections = [
        _metric_grid(timing_chips, "Timing"),
        _metric_grid(token_chips, "Tokens"),
        _metric_grid(eff_chips, "Efficiency"),
    ]
    if tool_chips:
        sections.append(
            f"\n**Tool calls** ({metrics['tool_call_count']} total, {_success_text(metrics.get('tool_success_rate'))})\n\n"
            + _metric_grid(tool_chips)
        )
    if agent_chips:
        n_sub = len(agent_bd)
        sections.append(
            f"\n**Agent breakdown** (1 main + {n_sub} sub-agent{'s' if n_sub > 1 else ''})\n\n"
            + _metric_grid(agent_chips)
        )
    if model_chips:
        sections.append("\n**Model breakdown**\n\n" + _metric_grid(model_chips))

    return "\n".join(sections)


def _cache_verdict(avg_cache: float | None) -> str | None:
    # Refuse to colour a value that is not a share — the badge must not call
    # an impossible number "good".
    if not isinstance(avg_cache, (int, float)) or isinstance(avg_cache, bool):
        return None
    if avg_cache >= 60:
        return "good"
    if avg_cache >= 30:
        return "warn"
    return "bad" if avg_cache > 0 else None


def _tool_wait_verdict(wait_share: float) -> str | None:
    if wait_share <= 30:
        return "good"
    if wait_share <= 60:
        return "warn"
    return "bad"


def format_behavioral_md(metrics: dict, diag_metrics: dict | None = None) -> str:
    """Format behavioral diagnostics as card grid with verdict badges."""
    avg_cache = metrics.get("avg_cache_ratio")
    cache_unusable = metrics.get("cache_ratio_unusable_steps") or 0
    usable_cache = isinstance(avg_cache, (int, float)) and not isinstance(avg_cache, bool)
    tool_wait = metrics.get("tool_wait_share") or 0
    # `avg_cache` is None when the records are self-inconsistent, so it cannot
    # be compared with `> 0` here without a TypeError on exactly those files.
    has_cache_data = (metrics.get("cache_read_tokens") or 0) > 0 or (usable_cache and avg_cache > 0)
    has_tool_timing = bool(metrics.get("tool_time_total"))
    delegated = metrics.get("delegation_time_total")

    chips = [
        _metric_chip("Asst steps", str(metrics["assistant_steps"])),
        _metric_chip("Multi-tool", str(metrics["multi_tool_steps"])),
        _metric_chip("No-tool", str(metrics["no_tool_assistant_steps"])),
        _metric_chip("Med tok/step", _number(metrics['median_step_tokens'])),
        _metric_chip("P95 tok/step", _number(metrics['p95_step_tokens'])),
    ]
    # Cache metrics — N/A when format doesn't provide cache breakdown
    if has_cache_data and usable_cache:
        chips.append(_metric_chip("Avg cache %", f"{avg_cache}%",
                     verdict=_cache_verdict(avg_cache),
                     hint="≥60% good" if avg_cache < 60 else ""))
        chips.append(_metric_chip("Cache-dom", str(metrics["cache_dominant_steps"])))
    elif has_cache_data:
        chips.append(_metric_chip(
            "Avg cache %", "n/a", wide=True,
            hint=f"{cache_unusable} step(s) report more cache read than the step total"))
    else:
        chips.append(_metric_chip("Avg cache %", "N/A", hint="not available for this format"))

    # Tool timing — N/A when format doesn't provide per-tool timestamps
    if has_tool_timing:
        chips.append(_metric_chip("Tool time", f"{metrics['tool_time_total']}s"))
        chips.append(_metric_chip("Tool-wait %", f"{tool_wait}%",
                     verdict=_tool_wait_verdict(tool_wait),
                     hint="≤30% good" if tool_wait > 30 else ""))
        chips.append(_metric_chip("Tool dur avg", f"{metrics['avg_tool_duration']}s"))
        chips.append(_metric_chip("Tool dur P95", f"{metrics['p95_tool_duration']}s"))
        chips.append(_metric_chip("Tool dur max", f"{metrics['max_tool_duration']}s"))
    elif delegated:
        # Timing exists but only on the delegation call (the Claude Code
        # shape): say so instead of claiming the format records nothing.
        chips.append(_metric_chip("Tool timing", "n/a",
                     hint="no per-tool timing in this export"))
    else:
        chips.append(_metric_chip("Tool timing", "N/A", hint="not available for this format"))

    # Delegation is reported whenever it was timed, INCLUDING for formats that
    # also time their ordinary tool calls (OpenCode times both, and its
    # delegation wall-clock dwarfs its tool time). Tying this to the branch
    # above hid it on exactly those traces.
    if delegated:
        chips.append(_metric_chip("Delegated", f"{delegated}s", wide=True,
                     hint=f"wall-clock in {metrics.get('delegated_call_count', 0)} sub-agent call(s)"))

    # Diagnostic metrics
    dm = diag_metrics or {}

    # Sub-agents
    if (dm.get("subagent_session_count") or 0) > 0:
        chips.append(_metric_chip("Sub-agents",
                                  f"{dm['subagent_session_count']} ({dm.get('subagent_total_steps', 0)} steps)"))

    # Tool errors
    if (dm.get("classified_error_count") or 0) > 0:
        chips.append(_metric_chip("Tool errors", str(dm['classified_error_count']),
                                  verdict="bad"))

    return _metric_grid(chips, "Behavioral Diagnostics")


def format_banner_html(filename: str, metrics: dict, wall_fmt: str) -> str:
    """Build the one-line HTML summary banner for the loaded trajectory."""
    import html as _html
    rate = metrics.get('tool_success_rate')
    success = ui_text("{rate}% success", rate=rate) if isinstance(rate, (int, float)) else ui_text("no success rate")
    parts = [
        f"<strong>{_html.escape(filename)}</strong> &nbsp;&mdash;&nbsp; ",
        ui_text("{count} steps", count=metrics['total_steps']) + " &middot; ",
        ui_text("{count} tool calls", count=metrics['tool_call_count']) + f" ({success}) &middot; ",
    ]
    # Only show token metrics if the format provides them
    total_tokens = metrics.get("tokens", {}).get("total", 0)
    if total_tokens is not None and total_tokens > 0:
        parts.append(ui_text("{count} tokens", count=f"{total_tokens:,}") + " &middot; ")
        output_rate = metrics.get("output_tokens_per_sec")
        if isinstance(output_rate, (int, float)) and not isinstance(output_rate, bool):
            parts.append(ui_text("{rate} gen tok/s", rate=output_rate) + " &middot; ")
        else:
            parts.append(ui_text("{rate} total processed tok/s", rate=metrics['tokens_per_second']) + " &middot; ")
    parts.append(ui_text("{duration} wall-clock", duration=wall_fmt))
    if (metrics.get("reasoning_parts") or 0) > 0:
        parts.append(" &middot; " + ui_text("{count} reasoning", count=metrics['reasoning_parts']))
    return "".join(parts)


def format_context_pressure_html(
    series: dict,
    *,
    steps: list[dict] | None = None,
    raw: dict | None = None,
    agent_key: str | None = None,
    snapshot_step: int | None = None,
) -> str:
    """Stats strip and context-usage breakdown for the Diagnostics chart."""
    from .context_usage import context_usage_breakdown, format_context_usage_html
    from .context_usage import context_pressure_stats

    stats = context_pressure_stats(series)
    peak = stats.get("peak_occupancy") or 0
    chips = [_metric_chip("Peak occupancy", f"{peak:,}")]
    peak_pct = stats.get("peak_pct")
    window_source = stats.get("window_source")
    if isinstance(peak_pct, (int, float)):
        if peak_pct >= 90:
            verdict = "bad"
        elif peak_pct >= 70:
            verdict = "warn"
        else:
            verdict = "good"
        # A percentage of the 128k fallback is a guess about the window, not a
        # measurement of it; say so where the number is read.
        hint = "of an assumed window" if window_source == "default" else ""
        chips.append(_metric_chip("Peak pressure", f"{peak_pct:g}%", verdict=verdict, hint=hint))
    elif window_source == "unknown":
        chips.append(_metric_chip("Peak pressure", "n/a", verdict="warn", hint="window unknown"))
    chips.append(_metric_chip("Compactions", str(stats.get("compaction_count") or 0)))
    drop = stats.get("largest_drop") or 0
    chips.append(_metric_chip("Largest drop", f"-{drop:,}" if drop else "0"))
    usage_html = ""
    if steps:
        usage_html = format_context_usage_html(
            context_usage_breakdown(
                steps,
                raw=raw,
                agent_key=agent_key,
                window_limit=series.get("window_limit"),
                snapshot_step=snapshot_step,
            )
        )
    note = stats.get("window_note") or ""
    limit = stats.get("window_limit")
    if not note and isinstance(limit, (int, float)) and limit > 0:
        basis = {
            "override": f"Capacity manually overridden to {limit:,.0f} tokens (user supplied).",
            "declared": f"Capacity reported by the trajectory: {limit:,.0f} tokens.",
            "model": (f"Capacity estimated from the model name ({limit:,.0f} tokens); "
                      "the export does not report a context capacity."),
            "default": (f"Capacity assumed: {limit:,.0f} tokens; "
                        "the export does not report a capacity and its model has no catalog entry."),
        }
        note = basis.get(window_source, "")
    note_html = (
        f"<div class='context-window-basis' style='font-size:12px;color:var(--ov-muted);margin:-2px 0 8px;'>{html.escape(note)}</div>"
        if note else ""
    )
    return (
        usage_html
        + "<div style='margin:4px 0 8px;'>"
        + _metric_grid(chips)
        + "</div>"
        + note_html
    )


