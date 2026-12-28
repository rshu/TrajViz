"""HTML/code rendering, card styles, and workflow HTML generation."""

import html
import json
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, UTC

from pygments import highlight as _pygments_highlight
from pygments.formatters import HtmlFormatter as _HtmlFormatter
from pygments.lexers import get_lexer_by_name as _get_lexer, TextLexer as _TextLexer

from ..i18n import attrs as ui_attrs, text as ui_text
from .timeline_agents import bind_timeline_agents
from .issues import _indices_for_step_range
from .chart_data import step_category
from .formats.common import as_text
from .formats.opencode_v2 import native_subagent_resume_requested
from .context_usage import PRESSURE_MAIN_AGENT, pressure_agent_key
from .metrics import is_spawn_tool_call, tool_call_duration_ms
from .palette import AGENT_COLORS, AGENT_CSS_COLORS
from .parser import _optional_token_count, cache_read_share, spawned_child_session_id
from .styles import WORKFLOW_CSS
from .telemetry_quality import field_observed
from .native_evidence import atif_metadata, atif_named_child_references, is_copied_context
from .tool_failure import step_tool_error_count, tool_call_failed
from .tool_output import tool_output_text
from .workflow_role import workflow_role
from ..awe.summary import attribution_summary_html, primary_fault


def _copied_context_badge(step: dict) -> str:
    if not is_copied_context(step):
        return ""
    title = ui_attrs("Recorded inherited context; excluded from this run's work and usage totals.")
    return (f"<span class='wf-badge' style='background:#e0e7ff;color:#3730a3;border:1px solid #a5b4fc;' {title}>"
            + ui_text("Copied context") + "</span>")


_ROLE_COLORS = {
    "user": ("var(--wf-bg-user)", "var(--wf-border-user)", "User"),
    "assistant": ("var(--wf-bg-assistant)", "var(--wf-border-assistant)", "Assistant"),
    "task": ("var(--wf-bg-reasoning)", "var(--wf-border-reasoning)", "Task"),
    "system": ("var(--wf-bg-default)", "var(--wf-border-default)", "System"),
    "compaction": ("var(--wf-bg-default)", "var(--wf-border-default)", "Compaction"),
}


def _filled_badge_ink(border: str) -> str:
    if border == "var(--wf-border-default)":
        return "#ffffff"
    if border in {"var(--wf-border-tool)", "var(--wf-border-system-error)", "var(--wf-border-final)"}:
        return "var(--wf-badge-warm-ink)"
    return "var(--wf-badge-accent-ink)"


def _filled_badge_style(border: str) -> str:
    return f"background:{border};color:{_filled_badge_ink(border)};"


def _card_label_ink(border: str) -> str:
    return {
        "var(--wf-border-error)": "var(--wf-label-error)",
        "var(--wf-border-system-error)": "var(--wf-label-warm)",
        "var(--wf-border-tool)": "var(--wf-label-warm)",
        "var(--wf-border-final)": "var(--wf-label-final)",
        "var(--wf-border-default)": "var(--wf-label-default)",
    }.get(border, border)


_ROLE_BADGE_STYLES = {
    role: _filled_badge_style(f"var(--wf-border-{palette})")
    for role, palette in (("user", "user"), ("assistant", "assistant"), ("task", "reasoning"),
                          ("system", "default"), ("compaction", "default"), ("tool", "reasoning"))
}


def _card_label_html(label: str) -> str:
    owned = {value[2] for value in _ROLE_COLORS.values()} | {
        "Tool Error", "System Error", "Final", "Tool Calls", "Reasoning",
    }
    return ui_text(label) if label in owned else html.escape(label)


def workflow_role_label(step: dict) -> str:
    """Human-readable Workflow role badge for *step*."""
    role = workflow_role(step)
    colors = _ROLE_COLORS.get(role)
    if colors:
        return colors[2]
    return role.title() if role else ""


def _card_style(step: dict) -> tuple[str, str, str, str | None]:
    """Return (bg_color, border_color, label, error_kind) for a step card.

    Colors are CSS variable references so they adapt to the active theme.
    ``error_kind`` is ``\"system\"``, ``\"tool\"``, or ``None``.
    """
    # The category is the library's (chart_data.step_category), so the cards
    # and the exported workflow view classify every step the same way.
    category = step_category(step)
    if category == "tool_error":
        return "var(--wf-bg-error)", "var(--wf-border-error)", "Tool Error", "tool"
    if category == "system_error":
        return (
            "var(--wf-bg-system-error)",
            "var(--wf-border-system-error)",
            "System Error",
            "system",
        )
    if category == "final":
        return "var(--wf-bg-final)", "var(--wf-border-final)", "Final", None
    if category == "tool_calls":
        return "var(--wf-bg-tool)", "var(--wf-border-tool)", "Tool Calls", None
    if category == "reasoning":
        return "var(--wf-bg-reasoning)", "var(--wf-border-reasoning)", "Reasoning", None
    bg, border, label = _ROLE_COLORS.get(
        category, ("var(--wf-bg-default)", "var(--wf-border-default)", category.title()),
    )
    return bg, border, label, None


_CODE_FENCE_RE = re.compile(
    r"```(\w*)\n(.*?)```",
    re.DOTALL,
)

# Matches runs of 3+ backticks that were NOT consumed by _CODE_FENCE_RE.
# These are unbalanced/orphaned fences (e.g. from truncated model output)
# that would otherwise open a code block in markdown-it and swallow content.
_ORPHAN_FENCE_RE = re.compile(r"`{3,}")


_pygments_formatter = _HtmlFormatter(nowrap=True, style="github-dark")


def _highlight_code(code: str, lang: str) -> str:
    """Syntax-highlight a code string using Pygments."""
    try:
        lexer = _get_lexer(lang, stripall=True)
    except Exception:
        lexer = _TextLexer(stripall=True)
    return _pygments_highlight(code, lexer, _pygments_formatter)


def _neutralize_orphan_fences(text: str) -> str:
    """Replace runs of 3+ backticks with single backtick-escaped equivalents.

    Turns e.g. ````` into `` `​`​` `` (backticks separated by zero-width
    spaces) so they render visibly but never open a code fence in markdown-it.
    Only call this on segments already known to be *outside* balanced fences.
    """
    return _ORPHAN_FENCE_RE.sub(
        lambda m: "\u200b".join("`" for _ in range(len(m.group()))),
        text,
    )


def _md_to_html_preview(text: str) -> str:
    """Convert text with markdown fenced code blocks to HTML.

    Code fences (```lang ... ```) become syntax-highlighted <pre><code> blocks.
    Everything else is html-escaped.  Orphan backtick fences are neutralized.
    """
    parts: list[str] = []
    last_end = 0
    for m in _CODE_FENCE_RE.finditer(text):
        before = text[last_end:m.start()]
        if before:
            parts.append(_neutralize_orphan_fences(html.escape(before)))
        lang = m.group(1) or "text"
        code = m.group(2).rstrip("\n")
        highlighted = _highlight_code(code, lang)
        lang_escaped = html.escape(lang)
        parts.append(
            f'<div class="wf-code-block">'
            f'<span class="wf-code-lang">{lang_escaped}</span>'
            f'<pre class="wf-code-hl"><code>{highlighted}</code></pre>'
            f'</div>'
        )
        last_end = m.end()
    tail = text[last_end:]
    if tail:
        parts.append(_neutralize_orphan_fences(html.escape(tail)))
    return "".join(parts) if parts else html.escape(text)


_ROLE_FILTER_CHIPS = ["Assistant", "User"]
_FEATURE_FILTER_CHIPS = ["Tool Calls", "Errors", "Reasoning"]
_ALL_FEATURE_FILTER = "All"
AGENT_FILTER_PREFIX = "agent:"
AGENT_ALL_FILTER = "agent:All"
MAIN_AGENT_FILTER = f"{AGENT_FILTER_PREFIX}{PRESSURE_MAIN_AGENT}"


def agent_filter_token(agent_id: str) -> str:
    """CSV / chip token for a timeline agent id (empty id → main)."""
    return f"{AGENT_FILTER_PREFIX}{pressure_agent_key(agent_id)}"


def agent_id_from_filter_token(token: str) -> str | None:
    """Parse an ``agent:<id>`` filter token to a timeline id.

    Returns None for non-agent tokens and for ``agent:All``.
    """
    if not token.startswith(AGENT_FILTER_PREFIX):
        return None
    rest = token[len(AGENT_FILTER_PREFIX):]
    if rest == "All":
        return None
    if rest == PRESSURE_MAIN_AGENT:
        return ""
    return rest


def workflow_agent_chip_options(steps: list[dict]) -> list[tuple[str, str, int]]:
    """``(token, label, color_index)`` for multi-agent Workflow chips, else []."""
    color_map, labels, _agent_id_of = bind_timeline_agents(steps)
    if len(color_map) <= 1:
        return []
    return [
        (agent_filter_token(aid), labels[aid], idx)
        for aid, idx in color_map.items()
    ]


def _render_one_agent_card(a: dict, agent_hex: str, *, workflow_links: bool = True) -> str:
    """Build one agent KPI card. Shared by single- and multi-agent paths."""
    label = html.escape(a["label"])
    full_id = html.escape(a.get("agent_id", ""))

    # Spawning link (only meaningful for sub-agents)
    spawn_html = ""
    if a.get("spawned_by_step") is not None:
        sidx = _step_index(a["spawned_by_step"])
        spawn_attrs = (
            f"class='insight-step-link' onclick=\"{_diag_jump_onclick(sidx)}\""
            if workflow_links else "class='insight-step-index'"
        )
        spawn_html = (
            f"<div class='agent-card-spawn'><span {spawn_attrs}>"
            f"{ui_text('Spawned at step #{step}', step=sidx)}</span></div>"
        )

    _cache_display = (
        "N/A" if (a["cache_read_tokens"] == 0 and (a["total_tokens"] or 0) > 0)
        or a["cache_efficiency_pct"] is None
        else f"{a['cache_efficiency_pct']:.1f}%"
    )
    # Output tokens over generation time -- the Overview's "gen tok/s", measured
    # on this agent's steps only. Not every step is timed, so the tooltip says
    # how many the rate covers.
    step_count = a["step_count"]
    steps_text = f"{step_count} assistant step{'' if step_count == 1 else 's'}"
    gen_rate = a.get("output_tokens_per_sec")
    gen_rate_text = "n/a" if gen_rate is None else f"{gen_rate:,.1f}"
    gen_rate_title = (
        "Output tokens ÷ generation time (step time minus tool and sub-agent "
        f"waits), over {a.get('output_throughput_timed_steps', 0)} of {steps_text} with timing"
    )
    total_tokens = "N/A" if a["total_tokens"] is None else f"{a['total_tokens']:,}"
    duration = "N/A" if a["total_duration_s"] is None else f"{a['total_duration_s']:.1f}s"
    errors = "N/A" if a["error_count"] is None else str(a["error_count"])
    return (
        f"<div class='agent-card' title='{full_id}'>"
        f"<div class='agent-card-header'>"
        f"<span class='agent-card-dot' style='background:{agent_hex};' aria-hidden='true'></span>"
        f"<span class='agent-card-label'>{label}</span>"
        f"<span class='agent-card-steps'>{ui_text('{count} assistant step' if step_count == 1 else '{count} assistant steps', count=step_count)}</span>"
        f"</div>"
        f"{spawn_html}"
        f"<div class='agent-card-grid'>"
        f"<div><span class='agent-kpi-val'>{total_tokens}</span><span class='agent-kpi-label'>{ui_text('Tokens')}</span></div>"
        f"<div><span class='agent-kpi-val'>{duration}</span><span class='agent-kpi-label'>{ui_text('Duration')}</span></div>"
        f"<div><span class='agent-kpi-val'>{a['tool_call_count']}</span><span class='agent-kpi-label'>{ui_text('Tool Calls')}</span></div>"
        f"<div><span class='agent-kpi-val'>{errors}</span><span class='agent-kpi-label'>{ui_text('Errors')}</span></div>"
        f"<div><span class='agent-kpi-val'>{_cache_display}</span><span class='agent-kpi-label'>{ui_text('Cache %')}</span></div>"
        f"<div title='{gen_rate_title}'><span class='agent-kpi-val'>{gen_rate_text}</span><span class='agent-kpi-label'>{ui_text('Gen tok/s')}</span></div>"
        f"</div>"
        f"</div>"
    )


def render_agent_summary_cards(agent_summaries: list[dict], *, workflow_links: bool = True) -> str:
    """Render per-agent summary cards as styled HTML.

    For single-agent sessions, render a single card so the user still sees the
    agent's stats in this section (rather than an empty placeholder). The card
    template is identical to the multi-agent case.
    """
    if not agent_summaries:
        return (
            "<div style='padding:2em;color:var(--ov-muted);text-align:center;font-size:14px;'>"
            f"{ui_text('No agent activity recorded.')}</div>"
        )

    cards = [
        _render_one_agent_card(a, AGENT_COLORS[aidx % len(AGENT_COLORS)], workflow_links=workflow_links)
        for aidx, a in enumerate(agent_summaries)
    ]
    return "<div class='agent-cards-grid'>" + "".join(cards) + "</div>"


def render_filter_chips(
    active: list[str] | None = None,
    *,
    agent_options: list[tuple[str, str, int]] | None = None,
) -> str:
    """Render the Workflow filter chip panel.

    Roles are a required multi-select (OR within the group). Step features are
    also ORed, while ``All`` means that no feature predicate is applied. When
    *agent_options* is non-empty (multi-agent trajectories), a third Agent
    group mirrors feature semantics with ``agent:All`` / ``agent:…`` tokens.
    The delegated browser handler enforces these states; the backend ANDs the
    groups together.
    """
    agent_options = agent_options or []
    if active is None:
        active = [*_ROLE_FILTER_CHIPS, _ALL_FEATURE_FILTER]
        if agent_options:
            active = [*active, AGENT_ALL_FILTER]
    active_set = set(active)

    def _chip(
        *,
        data_filter: str,
        label: str,
        group: str,
        extra_class: str = "",
        style: str = "",
    ) -> str:
        classes = ["filter-chip"]
        if extra_class:
            classes.append(extra_class)
        is_active = data_filter in active_set
        if is_active:
            classes.append("chip-active")
        escaped_filter = html.escape(data_filter, quote=True)
        escaped_label = ui_text(label) if group != "agent" or data_filter == AGENT_ALL_FILTER else html.escape(label)
        style_attr = f" style='{html.escape(style, quote=True)}'" if style else ""
        pressed = "true" if is_active else "false"
        return (
            f"<button type='button' class='{' '.join(classes)}'"
            f" data-filter='{escaped_filter}' data-filter-group='{group}'"
            f" aria-pressed='{pressed}'{style_attr}>"
            f"{escaped_label}</button>"
        )

    def _group(key: str, title: str, hint: str, chips_html: str) -> str:
        label_id = f"wf-filter-group-label-{key}"
        hint_id = f"wf-filter-group-hint-{key}"
        label = ui_text(title).replace("<span ", f"<span id='{label_id}' ", 1)
        return (
            f"<div class='filter-group' data-filter-group-container='{key}' role='group'"
            f" aria-labelledby='{label_id}' aria-describedby='{hint_id}'>"
            f"<div class='filter-group-label'>{label}"
            f"<span id='{hint_id}'>{ui_text(hint)}</span></div>"
            f"<div class='filter-options'>{chips_html}</div>"
            "</div>"
        )

    role_chips = "".join(
        _chip(data_filter=name, label=name, group="role")
        for name in _ROLE_FILTER_CHIPS
    )
    feature_chips = _chip(
        data_filter=_ALL_FEATURE_FILTER,
        label=_ALL_FEATURE_FILTER,
        group="feature",
        extra_class="filter-chip-all",
    ) + "".join(
        _chip(data_filter=name, label=name, group="feature")
        for name in _FEATURE_FILTER_CHIPS
    )

    groups = [
        _group("role", "Role", "select at least one", role_chips),
        _group("feature", "Step feature", "match any selected", feature_chips),
    ]

    summary = "Role: Assistant or User &middot; Step feature: All"
    reset_title = "Restore all roles and remove the step feature restriction"
    if agent_options:
        agent_chips = _chip(
            data_filter=AGENT_ALL_FILTER,
            label="All",
            group="agent",
            extra_class="filter-chip-all",
        )
        for token, label, color_idx in agent_options:
            hex_color = AGENT_COLORS[color_idx % len(AGENT_COLORS)]
            agent_chips += _chip(
                data_filter=token,
                label=label,
                group="agent",
                style=f"border-left:3px solid {hex_color};",
            )
        groups.append(_group("agent", "Agent", "match any selected", agent_chips))
        summary += " &middot; Agent: All"
        reset_title = (
            "Restore all roles and remove step feature / agent restrictions"
        )

    return (
        "<div class='filter-panel' id='wf-filter-bar'>"
        + "".join(groups)
        + "</div>"
        "<div class='filter-summary' id='wf-filter-summary'>"
        f"<span id='wf-filter-query'>{summary}</span>"
        "<button type='button' class='reset-filters' data-wf-action='reset-filters'"
        f" title='{html.escape(reset_title, quote=True)}'>"
        f"{ui_text('Reset filters')}</button>"
        "</div>"
    )


def _workflow_position_suffix(position: int) -> str:
    """Visually hidden end of a step control's name: its exact Workflow position.

    The name starts with the visible ``#N`` label (WCAG 2.5.3) and the position
    tells late or repeated labels apart.
    """
    return "<span class='wf-sr-only'>, " + ui_text("Workflow position {position}", position=position) + "</span>"


def render_toc_sidebar(
    steps: list[dict], collapsed: bool = False, *, positions: list[int] | None = None,
    selected_position: int | None = None,
) -> str:
    """Generate an HTML ``<nav>`` listing step numbers and role badges for a TOC sidebar.

    ``collapsed`` re-applies the user's ``toc-hidden`` state so re-renders
    (filter or search changes) don't pop a hidden sidebar back open.
    """
    if not steps:
        return ""
    tab_position = (selected_position if positions is not None and selected_position in positions
                    else positions[0] if positions else None)
    items: list[str] = []
    for ordinal, step in enumerate(steps):
        idx = _step_index(step.get("index", 0))
        position = positions[ordinal] if positions is not None else None
        role = workflow_role(step)
        role_style = _ROLE_BADGE_STYLES.get(role, _filled_badge_style("var(--wf-border-default)"))
        onclick = (
            f"(function(){{"
            f"var c=document.getElementById('wf-card-{idx}');"
            f"if(!c)return;"
            f"if(typeof window.tvFocusWorkflowCard==='function'){{window.tvFocusWorkflowCard(c);}}"
            f"else{{c.scrollIntoView({{behavior:'smooth',block:'center'}});c.click();}}"
            f"}})()"
        )
        toc_indent = "padding-left:16px;" if step.get("is_sub_agent") else ""
        coordinate = f" data-step-position='{position}'" if position is not None else ""
        tag = "button type='button'" if position is not None else "div"
        close_tag = "button" if position is not None else "div"
        if position is None:
            interaction = f' onclick="{onclick}"'
        else:
            interaction = (
                f' tabindex="{0 if position == tab_position else -1}"'
                + (" aria-current='step'" if position == selected_position else "")
            )
        items.append(
            f"<{tag} class='toc-entry'{interaction} data-step-idx='{idx}'{coordinate} style='{toc_indent}'>"
            f"<span class='toc-num'>#{idx}</span>"
            f"<span class='wf-badge' data-wf-role='{html.escape(role, quote=True)}' style='{role_style};font-size:11px;padding:2px 6px;'>"
            f"{ui_text(workflow_role_label(step)) if role in _ROLE_COLORS else html.escape(workflow_role_label(step))}</span>"
            + (_workflow_position_suffix(position) if position is not None else "")
            + f"</{close_tag}>"
        )
    nav_class = "wf-toc-sidebar toc-hidden" if collapsed else "wf-toc-sidebar"
    return (
        f"<nav class='{nav_class}' id='wf-toc-sidebar' {ui_attrs('Steps', attribute='aria-label')}>"
        f"<div class='toc-title'>{ui_text('Steps')}</div>"
        + "".join(items)
        + "</nav>"
    )


_SpawnKey = str | tuple[str, str]


def _spawn_child_key(step: dict) -> _SpawnKey:
    """Keep documents and native agents distinct within a shared session."""
    metadata = step.get("_atif")
    pointer = metadata.get("document_pointer") if isinstance(metadata, dict) else None
    if isinstance(pointer, str):
        return "atif:" + (pointer or "root")
    session = str(step.get("session_id") or "")
    agent = step.get("agent")
    if session and step.get("is_sub_agent") and step.get("parent_session_id") == session and agent:
        return session, str(agent)
    return session


def _atif_spawn_positions(steps: list[dict]) -> dict[_SpawnKey, int]:
    atif_owners: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    atif_launches: dict[_SpawnKey, set[tuple[str, str, str]]] = defaultdict(set)
    named_owners: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    child_scopes: dict[_SpawnKey, set[tuple[str, str]]] = defaultdict(set)
    for position, step in enumerate(steps):
        metadata = atif_metadata(step)
        pointer = metadata.get("document_pointer")
        if not isinstance(pointer, str):
            continue
        identity = step.get("id")
        if not is_copied_context(step):
            for tool_index, call in enumerate(step.get("tool_calls") or []):
                call_id = call.get("tool_id")
                if isinstance(identity, str) and isinstance(call_id, str) and call_id:
                    atif_owners[pointer, identity, call_id].add((position, tool_index))
                for target in atif_named_child_references(step, call):
                    named_owners[pointer, target].add((position, tool_index))
        if step.get("is_sub_agent"):
            child = _spawn_child_key(step)
            parent = metadata.get("parent_document_pointer")
            trajectory = metadata.get("trajectory_id")
            if isinstance(parent, str) and isinstance(trajectory, str) and trajectory:
                child_scopes[child].add((parent, trajectory))
            parent = metadata.get("launch_parent_document_pointer", parent)
            parent_id = metadata.get("launch_parent_step_id") or step.get("parent_id")
            call_id = step.get("_spawn_call_id")
            if isinstance(parent, str) and isinstance(parent_id, str) and parent_id and isinstance(call_id, str) and call_id:
                atif_launches[child].add((parent, parent_id, call_id))

    mapping: dict[_SpawnKey, int] = {}
    for child in child_scopes.keys() | atif_launches.keys():
        scopes = child_scopes.get(child, set())
        if len(scopes) > 1:
            continue
        candidates = {owner for scope in scopes for owner in named_owners[scope]}
        candidates.update(owner for launch in atif_launches.get(child, set()) for owner in atif_owners[launch])
        if len(candidates) == 1:
            mapping[child] = next(iter(candidates))[0]
    return mapping


def _spawn_step_sources(steps: list[dict]) -> tuple[dict[_SpawnKey, int], set[_SpawnKey]]:
    """Return exact workflow positions and mark nearby steps offered for inspection."""
    roots = {str(step["session_id"]) for step in steps if step.get("session_id")
             and not (step.get("is_sub_agent") or step.get("parent_agent_id"))}
    root_sid = next(iter(roots)) if len(roots) == 1 else ""
    mapping = _atif_spawn_positions(steps)
    spawn_steps: dict[tuple[str, str], set[int]] = defaultdict(set)
    explicit: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    explicit_agents: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    native_calls: dict[tuple[str, str, str], set[tuple[int, int]]] = defaultdict(set)
    for position, s in enumerate(steps):
        if isinstance(s.get("_atif"), dict) or is_copied_context(s):
            continue
        s_sid = str(s.get("session_id") or "")
        s_agent = str(s.get("agent") or "") if s.get("is_sub_agent") else ""
        for tool_index, tc in enumerate(s.get("tool_calls") or []):
            meta = tc.get("metadata") if isinstance(tc.get("metadata"), dict) else {}
            if native_subagent_resume_requested(meta):
                continue
            launch = (position, tool_index)
            call_id = tc.get("tool_id")
            if isinstance(call_id, str) and call_id:
                native_calls[s_sid, s_agent, call_id].add(launch)
            if not is_spawn_tool_call(tc):
                continue
            child = spawned_child_session_id(
                meta, caller_session_id=s_sid, root_session_id=root_sid
            )
            child_agent = meta.get("agentId")
            if child:
                explicit[s_sid, s_agent, child].add(launch)
            elif isinstance(child_agent, str) and child_agent:
                explicit_agents[s_sid, s_agent, child_agent].add(launch)
            else:
                spawn_steps[s_sid, s_agent].add(position)

    inferred: set[_SpawnKey] = set()
    candidates: dict[_SpawnKey, set[tuple[int, int]]] = defaultdict(set)
    agent_targets: dict[tuple[str, str, str], set[_SpawnKey]] = defaultdict(set)
    starts: dict[_SpawnKey, int] = {}
    parents: dict[_SpawnKey, set[tuple[str, str]]] = defaultdict(set)
    recorded_owner: set[_SpawnKey] = set()
    prior_steps = {scope: sorted(positions) for scope, positions in spawn_steps.items()}
    for position, step in enumerate(steps):
        if isinstance(step.get("_atif"), dict) or not step.get("is_sub_agent") or is_copied_context(step):
            continue
        child_key = _spawn_child_key(step)
        if not child_key:
            continue
        parent_scope = (str(step.get("parent_session_id") or root_sid), str(step.get("parent_agent_id") or ""))
        starts.setdefault(child_key, position)
        if parent_scope[0]:
            parents[child_key].add(parent_scope)
        sid = str(step.get("session_id") or "")
        candidates[child_key].update(explicit.get((*parent_scope, sid), ()))
        agent = step.get("agent")
        if isinstance(agent, str) and agent:
            agent_targets[*parent_scope, agent].add(child_key)
        call_id = step.get("_spawn_call_id")
        if isinstance(call_id, str) and call_id:
            recorded_owner.add(child_key)
            candidates[child_key].update(native_calls.get((*parent_scope, call_id), ()))
    for agent_scope, targets in agent_targets.items():
        if len(targets) == 1:
            candidates[next(iter(targets))].update(explicit_agents.get(agent_scope, ()))
    for child_key, start in starts.items():
        if len(parents[child_key]) != 1:
            continue
        launch_candidates = candidates[child_key]
        if len(launch_candidates) == 1:
            mapping[child_key] = next(iter(launch_candidates))[0]
        elif not launch_candidates and child_key not in recorded_owner:
            positions = prior_steps.get(next(iter(parents[child_key])), ())
            prior = bisect_left(positions, start)
            if prior:
                mapping[child_key] = positions[prior - 1]
                inferred.add(child_key)
    return mapping, inferred


def _spawn_step_map(steps: list[dict]) -> dict[_SpawnKey, int]:
    """Return launch display indices for consumers using the legacy index chart."""
    mapping, _ = _spawn_step_sources(steps)
    indices = Counter(step.get("index") for step in steps if type(step.get("index")) is int)
    return {child: index for child, position in mapping.items()
            if type(index := steps[position].get("index")) is int and index >= 0 and indices[index] == 1}


def _model_error_text(step: dict) -> str:
    """Explicit model-operation failures, without fabricating a tool result."""
    metadata = step.get("_otel")
    if not isinstance(metadata, dict) or metadata.get("kind") != "model_request" or metadata.get("success") is not False:
        return ""
    details = [str(metadata[key]) for key in ("error_class", "error") if metadata.get(key)]
    status = metadata.get("status_code")
    if status is not None:
        details.append(f"Status {status}")
    return ": ".join(details) or "The captured model request failed."


@dataclass(frozen=True)
class WorkflowRenderContext:
    """Reusable lookup data for one loaded Workflow recording."""
    steps: list[dict]
    colors: dict[str, int]
    labels: dict[str, str]
    agent_id_of: Callable[[dict], str]
    spawn_steps: dict[_SpawnKey, int]
    inferred_spawns: set[_SpawnKey]
    index_positions: dict[int, int | None]


def build_workflow_render_context(steps: list[dict]) -> WorkflowRenderContext:
    colors, labels, agent_id_of = bind_timeline_agents(steps)
    positions: dict[int, int | None] = {}
    for position, row in enumerate(steps):
        index = row.get("index")
        if type(index) is int:
            positions[index] = None if index in positions else position
    spawn_steps, inferred_spawns = _spawn_step_sources(steps)
    return WorkflowRenderContext(steps, colors, labels, agent_id_of, spawn_steps, inferred_spawns, positions)


def render_workflow_html(
    steps: list[dict], *, expanded: bool = False,
    context_steps: list[dict] | None = None, positions: list[int] | None = None,
    context: WorkflowRenderContext | None = None,
) -> str:
    """Render vertical card flow as self-contained HTML with scroll container.

    ``expanded`` appends each step's full conversation content (message text
    inline, reasoning / tool I/O as collapsed ``<details>``) below the card
    header instead of the one-line preview — the former Transcript tab view
    embedded in the card flow. Cards keep their ids/classes, so selection,
    j/k navigation, deep links, and the detail store all work unchanged.

    The HTML never marks the selection: the client sets ``aria-pressed`` and
    the roving tab stop after each reply. Gradio skips an identical ``gr.HTML``
    string but patches any other one in place, dropping ``open`` from the
    ``<details>`` a reader expanded, so selecting a step must leave the string
    unchanged.
    """
    if not steps:
        return f"<div style='padding:2em;color:var(--ov-muted);text-align:center;'>{ui_text('No steps to display.')}</div>"

    css = WORKFLOW_CSS
    if expanded:
        # Local import: presenters/__init__ eagerly imports workflow, which
        # imports this module — a module-level import would be circular.
        from .presenters.transcript import TRANSCRIPT_CSS, build_step_parts_html

        css += TRANSCRIPT_CSS
    source = context_steps if context_steps is not None else steps
    if context is None or context.steps is not source:
        context = build_workflow_render_context(source)
    color_map, labels, agent_id_of = context.colors, context.labels, context.agent_id_of
    has_agents = len(color_map) > 1
    spawn_step_of = context.spawn_steps
    inferred_spawns = context.inferred_spawns
    tab_position = positions[0] if positions else None
    shown_spawn: set[_SpawnKey] = set()

    cards_html = []
    for i, step in enumerate(steps):
        identity_step = source[positions[i]] if positions is not None else step
        bg, border, label, err_kind = _card_style(step)
        dur = f"{step['duration']}s" if step["duration"] is not None else "\u2014"
        tok = f"{step['tokens']['total']:,}" if field_observed(step, "tokens.total") else "n/a"
        preview = _md_to_html_preview(step["text_preview"]) if step["text_preview"] else "\u2014"
        model_error = _model_error_text(step)
        error_html = (
            f"<div class='wf-model-error' style='color:var(--wf-label-warm);'>"
            f"{ui_text('Model request failed:')} {html.escape(model_error[:320])}</div>"
            if model_error else ""
        )

        part_icons = []
        for p in step["parts"]:
            t = p.get("type", "")
            if t == "reasoning":
                part_icons.append("thought")
            elif t == "tool_call":
                part_icons.append("tool")
            elif t == "text":
                part_icons.append("text")
        icon_str = " \u00b7 ".join(ui_text(icon) for icon in sorted(set(part_icons))) if part_icons else ""

        tc_info = f'<span>{ui_text("{count} tool(s)", count=step["tool_call_count"])}</span>' if step["tool_call_count"] else ''
        if err_kind == "tool":
            err_info = (
                f'<span style="color:var(--wf-label-error)">'
                f'{ui_text("{count} tool err", count=step_tool_error_count(step))}</span>'
            )
        elif err_kind == "system":
            err_info = (
                f'<span style="color:var(--wf-label-warm)">{ui_text("system err")}</span>'
            )
        else:
            err_info = ''

        # Agent badge with per-agent color (same identity as swimlane / tool chart)
        agent_badge = ''
        agent_left_border = ""
        if has_agents:
            aid = agent_id_of(identity_step)
            aidx = color_map.get(aid, 0)
            agent_bg, agent_border = AGENT_CSS_COLORS[aidx % len(AGENT_CSS_COLORS)]
            agent_hex = AGENT_COLORS[aidx % len(AGENT_COLORS)]
            agent_left_border = f"border-left:4px solid {agent_hex};"
            agent_label = labels.get(aid) or (aid or "main")
            agent_badge = (
                f'<span class="wf-badge" style="background:{agent_bg};color:{agent_border};'
                f'border:1px solid {agent_border};font-size:9px;">{html.escape(agent_label)}</span>'
            )

        role = workflow_role(step)
        role_style = _ROLE_BADGE_STYLES.get(role, _filled_badge_style("var(--wf-border-default)"))
        role_label = workflow_role_label(step)

        orig_idx = _step_index(step.get("index", i))
        position = positions[i] if positions is not None else None
        card_id = f"wf-card-{orig_idx}"
        if position is not None and (type(step.get("index")) is not int or context.index_positions.get(orig_idx) is None):
            card_id = f"wf-card-position-{position}"
        coordinate = f' data-step-position="{position}"' if position is not None else ""
        if position is None:
            interactive = ' tabindex="0" role="button"'
            selection_badge = f'<span class="wf-badge" style="{_filled_badge_style(border)}">#{orig_idx}</span>'
        else:
            interactive = ""
            tab_index = "0" if position == tab_position else "-1"
            selection_badge = (
                f'<button type="button" class="wf-select-step wf-badge" data-step-position="{position}"'
                f' aria-controls="wf-detail-panel" aria-pressed="false" tabindex="{tab_index}"'
                f' style="{_filled_badge_style(border)}">#{orig_idx}{_workflow_position_suffix(position)}</button>'
            )

        sub_agent_badge = ""
        sub_indent = ""
        spawn_badge = ""
        if step.get("is_sub_agent"):
            sub_agent_badge = f'<span class="wf-badge" style="{_filled_badge_style("var(--wf-border-reasoning)")}font-size:10px;">{ui_text("sub-agent")}</span>'
            sub_indent = "margin-left:24px;"
            child = _spawn_child_key(identity_step)
            atif_child = isinstance(identity_step.get("_atif"), dict)
            if child and child in spawn_step_of and (atif_child or child not in shown_spawn):
                launch_position = spawn_step_of[child]
                spawn_idx = context.steps[launch_position].get("index")
                inferred = child in inferred_spawns
                if positions is not None or (type(spawn_idx) is int and context.index_positions.get(spawn_idx) == launch_position):
                    spawn_badge = _step_link_chip(
                        spawn_idx if type(spawn_idx) is int and spawn_idx >= 0 else launch_position,
                        label="Possible launch near #{n}" if inferred else "spawned by #{n}",
                        title=("Open the nearby step. The launch was not established."
                               if inferred else "Jump to the step that spawned this sub-agent"),
                        position=launch_position if positions is not None else None,
                    )
                    shown_spawn.add(child)

        if expanded:
            shortened_note = (
                f"<p class='wf-count'>{ui_text('Displayed content is shortened. The saved trajectory is unchanged.')}</p>"
                if step.get("_wf_display_shortened") else ""
            )
            body = f"<div class='wf-expand-body'>{shortened_note}{build_step_parts_html(step)}</div>"
        else:
            body = f"<div class='wf-preview'>{preview}</div>"
        card = f"""
        <div class="wf-card" id="{card_id}" data-step-idx="{orig_idx}"{coordinate}{interactive}
             style="background:{bg};border-color:{border};{agent_left_border}{sub_indent}">
            <div class="wf-header">
                {selection_badge}
                <span class="wf-badge" data-wf-role="{html.escape(role, quote=True)}" style="{role_style}">{ui_text(role_label) if role in _ROLE_COLORS else html.escape(role_label)}</span>
                {"" if label == role_label else f'<span class="wf-badge" style="background:transparent;color:{_card_label_ink(border)};border:1px solid {border};">{_card_label_html(label)}</span>'}
                {sub_agent_badge}
                {spawn_badge}
                {agent_badge}
                {_copied_context_badge(step)}
                <span class="wf-icons">{icon_str}</span>
            </div>
            <div class="wf-meta">
                <span>{dur}</span>
                <span>{tok} tok</span>
                {tc_info}{err_info}
            </div>
            {body}
            {error_html}
        </div>
        """
        cards_html.append(card)
        if i < len(steps) - 1:
            cards_html.append('<div class="wf-connector"></div>')

    return (
        css
        + '<div class="wf-scroll"><div class="wf-container">'
        + "\n".join(cards_html)
        + '</div></div>'
    )


def _fmt_timestamp(ms):
    """Convert epoch-milliseconds to readable ``YYYY-MM-DD HH:MM:SS`` (UTC)."""
    if not isinstance(ms, (int, float)):
        return None
    return datetime.fromtimestamp(ms / 1000, tz=UTC).strftime("%Y-%m-%d %H:%M:%S")


def _format_step_header(step: dict) -> str:
    """Build the styled HTML header banner and metadata table for a step detail panel."""
    bg, border, label, _err_kind = _card_style(step)
    role = workflow_role(step)
    role_style = _ROLE_BADGE_STYLES.get(role, _filled_badge_style("var(--wf-border-default)"))

    rows: list[tuple[str, str]] = [("Role", workflow_role_label(step))]
    _optional = [
        ("agent", "Agent"), ("mode", "Mode"), ("model_id", "Model"),
        ("provider_id", "Provider"),
    ]
    for key, field in _optional:
        if step.get(key):
            rows.append((field, step[key]))
    if step.get("duration") is not None:
        rows.append(("Duration", f"{step['duration']}s"))

    created_str = _fmt_timestamp(step.get("time_created_ms"))
    if created_str:
        rows.append(("Created", created_str))
    completed_str = _fmt_timestamp(step.get("time_completed_ms"))
    if completed_str:
        rows.append(("Completed", completed_str))

    if step.get("finish"):
        rows.append(("Finish", step["finish"]))
    if step["tool_call_count"] > 0:
        rows.append(("Tool calls", str(step["tool_call_count"])))
    errors = step_tool_error_count(step)
    if errors > 0:
        rows.append(("Errors", str(errors)))

    if step.get("is_sub_agent"):
        rows.append(("Sub-agent", "Yes"))
    if step.get("session_depth") is not None:
        rows.append(("Session depth", str(step["session_depth"])))
    if step.get("session_title"):
        rows.append(("Session title", step["session_title"]))
    if step.get("parent_session_id"):
        rows.append(("Parent session", step["parent_session_id"]))

    _id_fields = [
        ("id", "ID"), ("parent_id", "Parent ID"), ("session_id", "Session"),
        ("cwd", "CWD"), ("message_id", "Message ID"),
    ]
    for key, field in _id_fields:
        if step.get(key):
            rows.append((field, step[key]))
    if step.get("root") and step.get("root") != step.get("cwd"):
        rows.append(("Root", step["root"]))

    # Calm OpenUI tinted inspector header with crisp semantic accent + WCAG-verified badges
    banner = (
        f"<div class='dp-header' style='background:{bg};color:var(--ov-text);border-left:3px solid {border};'>"
        f"<span class='dp-badge' style='{_filled_badge_style(border)}'>#{step['index']}</span>"
        f"<span class='dp-badge' style='{role_style}'>{_card_label_html(workflow_role_label(step))}</span>"
        f"<span class='dp-header-title'>{ui_text('Step {step}', step=step['index'])} &mdash; {_card_label_html(label)}</span>"
        f"{_copied_context_badge(step)}"
        f"</div>"
    )

    # Metadata table
    tr_parts = []
    for field, value in rows:
        str_value = str(value)
        escaped_val = html.escape(str_value)
        if field == "Role" and role in _ROLE_COLORS:
            escaped_val = ui_text(str_value)
        elif field == "Sub-agent":
            escaped_val = ui_text("Yes")
        # Wrap code-like values
        if isinstance(value, str) and any(c in value for c in ("/", ".", "-")) and len(value) > 8:
            escaped_val = f"<code>{escaped_val}</code>"
        tr_parts.append(f"<tr><td>{ui_text(field)}</td><td>{escaped_val}</td></tr>")

    table = f"<table class='dp-meta-table'>{''.join(tr_parts)}</table>"
    return banner + table


def _format_tool_call_detail(p: dict) -> str:
    """Render a single tool_call part as a styled HTML block."""
    inp = p.get("input", {})
    out = tool_output_text(p.get("output", ""))
    inp_str = json.dumps(inp, indent=2, ensure_ascii=False) if isinstance(inp, dict) else str(inp)
    if not isinstance(out, str):
        if isinstance(out, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in out):
            # unwrap content-block lists to readable text
            out = "\n".join(str(b.get("text", "")) for b in out)
        else:
            try:
                out = json.dumps(out, indent=2, ensure_ascii=False)
            except (TypeError, ValueError):
                out = str(out)
    if len(out) > 200000:
        out = out[:200000] + "\n... (truncated at 200,000 chars)"

    tc_dur = ""
    dur_ms = tool_call_duration_ms(p)
    if dur_ms is not None:
        tc_dur = f" &mdash; {round(dur_ms / 1000, 2)}s"

    meta_parts: list[str] = []
    tool_id = p.get("tool_id", "")
    if tool_id:
        meta_parts.append(f"<code>{html.escape(tool_id)}</code>")
    tc_meta = p.get("metadata") or {}
    handled = {"output", "input", "preview"}
    if isinstance(tc_meta, dict):
        if tc_meta.get("sessionId"):
            sid = str(tc_meta["sessionId"])
            display = f"{sid[:16]}\u2026" if len(sid) > 16 else sid
            meta_parts.append(f"Session: <code>{html.escape(display)}</code>")
            handled.add("sessionId")
        meta_model = tc_meta.get("model")
        if isinstance(meta_model, dict):
            if meta_model.get("modelID"):
                meta_parts.append(f"Model: <code>{html.escape(str(meta_model['modelID']))}</code>")
            if meta_model.get("providerID"):
                meta_parts.append(f"Provider: <code>{html.escape(str(meta_model['providerID']))}</code>")
            handled.add("model")
        elif meta_model:
            meta_parts.append(f"Model: <code>{html.escape(str(meta_model))}</code>")
            handled.add("model")
        if tc_meta.get("truncated"):
            meta_parts.append("truncated")
        handled.add("truncated")
        for mk, mv in tc_meta.items():
            if mk in handled or mv is None or mv == "" or mv == {} or mv == []:
                continue
            if isinstance(mv, (list, dict)):
                continue
            if isinstance(mv, str) and len(mv) > 60:
                mv = mv[:57] + "..."
            meta_parts.append(f"{html.escape(mk)}: <code>{html.escape(str(mv))}</code>")
    if isinstance(inp, dict) and inp.get("subagent_type"):
        meta_parts.append(f"Subagent: <code>{html.escape(str(inp['subagent_type']))}</code>")

    meta_line = f"<div class='dp-tool-meta'>{' &middot; '.join(meta_parts)}</div>" if meta_parts else ""

    has_error = tool_call_failed(p)
    section_cls = "dp-section dp-section-tool-error" if has_error else "dp-section dp-section-tool"

    tool_name = html.escape(p.get("tool_name", "?"))
    recorded_status = p.get("status", "?")
    status = (ui_text("Error") if has_error and recorded_status in ("completed", "success")
              else html.escape(recorded_status))
    # Build a meaningful title: prefer explicit title, fall back to tool_name + key arg
    raw_title = p.get("title") or ""
    if not raw_title and isinstance(inp, dict):
        # Use first meaningful arg as title hint
        for k in ("command", "file_path", "pattern", "description", "prompt"):
            v = inp.get(k, "")
            if v:
                raw_title = str(v)[:80]
                break
    title = html.escape(raw_title) if raw_title else tool_name

    # Input/Output details
    inp_detail = (
        f"<details class='dp-details'><summary>{ui_text('Input')}</summary>"
        f"<div class='dp-details-body'><pre>{html.escape(inp_str)}</pre></div>"
        f"</details>"
    )
    out_detail = ""
    if out:
        out_str = str(out)
        out_detail = (
            f"<details class='dp-details'><summary>{ui_text('Output')} ({len(out_str):,} chars)</summary>"
            f"<div class='dp-details-body'><pre>{html.escape(out_str)}</pre></div>"
            f"</details>"
        )

    error_detail = ""
    tc_error = p.get("error")
    exit_code = tc_meta.get("exit") if isinstance(tc_meta, dict) else None
    error_html = ""
    if tc_error:
        err_str = tc_error if isinstance(tc_error, str) else json.dumps(tc_error, indent=2, ensure_ascii=False)
        error_html = html.escape(err_str)
    elif has_error and type(exit_code) is int and exit_code != 0:
        error_html = ui_text("Exit code {code}", code=exit_code)
    if error_html:
        error_detail = (
            f"<details class='dp-details' open><summary>{ui_text('Error')}</summary>"
            f"<div class='dp-details-body'><pre>{error_html}</pre></div>"
            f"</details>"
        )

    return (
        f"<div class='{section_cls}'>"
        f"<div class='dp-section-title'>{ui_text('Tool')}</div>"
        f"<div class='dp-tool-header'><code>{tool_name}</code> &mdash; "
        f"<code>{status}</code>{tc_dur}</div>"
        f"<div style='font-weight:600;margin-bottom:4px;color:var(--ov-text);'>{title}</div>"
        f"{meta_line}"
        f"{inp_detail}{out_detail}{error_detail}"
        f"</div>"
    )


def _format_text_section(
    p: dict,
    section_type: str,
    *,
    reasoning_tokens: int | None = None,
    reasoning_part_no: int = 1,
    reasoning_part_count: int = 1,
) -> str:
    """Render a text or reasoning part as a styled HTML section card.

    Reasoning collapses into a ``<details>`` block labelled with the step's
    real ``tokens.reasoning`` metric — a long chain-of-thought would
    otherwise dominate the panel (and the Expanded view shows the same
    collapsed block inline).
    """
    cls = "dp-section-text" if section_type == "text" else "dp-section-reasoning"
    label = "Text" if section_type == "text" else "Reasoning"
    if section_type == "text" and p.get("synthetic"):
        label = "Synthetic context"
    text = p.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return ""
    # Use the code-fence-aware HTML renderer for content with code blocks
    rendered = _md_to_html_preview(text)
    if section_type == "reasoning":
        from .presenters.transcript import reasoning_block_label

        summary = reasoning_block_label(
            text, reasoning_tokens, reasoning_part_no, reasoning_part_count
        )
        return (
            "<details class='dp-details'>"
            f"<summary>{summary}</summary>"
            f"<div class='dp-details-body'>{rendered}</div>"
            "</details>"
        )
    return (
        f"<div class='dp-section {cls}'>"
        f"<div class='dp-section-title'>{ui_text(label)}</div>"
        f"<div class='dp-content'>{rendered}</div>"
        f"</div>"
    )


def _render_diff_lines(diff_text: str) -> str:
    """Parse unified-diff text and emit HTML with line-level coloring.

    Added lines get class ``diff-add``, removed lines ``diff-del``,
    and context/header lines get ``diff-ctx``.
    """
    lines: list[str] = []
    for raw_line in diff_text.splitlines():
        escaped = html.escape(raw_line)
        if raw_line.startswith("+"):
            lines.append(f"<span class='diff-add'>{escaped}</span>")
        elif raw_line.startswith("-"):
            lines.append(f"<span class='diff-del'>{escaped}</span>")
        elif raw_line.startswith("@@"):
            lines.append(f"<span class='diff-hunk'>{escaped}</span>")
        else:
            lines.append(f"<span class='diff-ctx'>{escaped}</span>")
    return "\n".join(lines)


def _split_diff_by_file(diff_text: str) -> list[tuple[str, str]]:
    """Split a multi-file unified diff into (filepath, diff_chunk) pairs."""
    file_re = re.compile(r"^diff --git a/.+ b/(.+)$", re.MULTILINE)
    matches = list(file_re.finditer(diff_text))
    if not matches:
        return [("patch", diff_text)]
    result: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        end = matches[i + 1].start() if i + 1 < len(matches) else len(diff_text)
        result.append((m.group(1), diff_text[m.start():end]))
    return result


def _format_patch_section(p: dict) -> str:
    """Render a patch part as a styled HTML section card."""
    patch_hash = as_text(p.get("hash"))
    raw_files = p.get("files")
    patch_files = [as_text(f) for f in raw_files if as_text(f)] if isinstance(raw_files, list) else []
    patch_id = as_text(p.get("id"))
    diff_content = as_text(p.get("diff_content"))
    meta_parts = []
    if patch_hash:
        meta_parts.append(f"<code>{html.escape(patch_hash[:12])}</code>")
    if patch_id:
        meta_parts.append(f"<code>{html.escape(patch_id)}</code>")
    meta_line = f"<div class='dp-tool-meta'>{' &middot; '.join(meta_parts)}</div>" if meta_parts else ""
    files_html = ""
    if patch_files:
        items = "".join(f"<li><code>{html.escape(f)}</code></li>" for f in patch_files)
        files_html = f"<div style='margin-top:4px;font-size:12px;'><strong>{ui_text('Files:')}</strong><ul style='margin:2px 0 0 16px;'>{items}</ul></div>"

    diff_html = ""
    if diff_content:
        file_chunks = _split_diff_by_file(diff_content)
        diff_sections: list[str] = []
        for filepath, chunk in file_chunks:
            rendered = _render_diff_lines(chunk)
            diff_sections.append(
                f"<details class='dp-diff-file'>"
                f"<summary><code>{html.escape(filepath)}</code></summary>"
                f"<pre class='dp-diff-pre'><code>{rendered}</code></pre>"
                f"</details>"
            )
        diff_html = (
            f"<details class='dp-diff-toggle'>"
            f"<summary>{ui_text('Show diff')}</summary>"
            f"<div class='dp-diff-content'>{''.join(diff_sections)}</div>"
            f"</details>"
        )

    return (
        f"<div class='dp-section dp-section-patch'>"
        f"<div class='dp-section-title'>{ui_text('Patch')}</div>"
        f"{meta_line}{files_html}{diff_html}"
        f"</div>"
    )


_METRIC_TOKEN_FIELDS = (
    ("total", "Total Tokens"),
    ("input", "Input Tokens"),
    ("output", "Output Tokens"),
    ("cache_read", "Cache Read"),
    ("cache_write", "Cache Write"),
)


def _unavailable_metric_fields(step: dict) -> list[str]:
    """Return required Metrics fields that cannot be shown reliably.

    Only the token counts are required. Duration is structurally absent on
    some steps with genuine token data (e.g. the final step of a Claude Code
    trajectory, whose duration is computed from the next step's timestamp),
    so it and the derived Throughput / Cache Ratio rows degrade to ``n/a``
    per row instead of making the whole table unavailable.
    """
    missing = list(step.get("_metrics_unavailable_fields") or [])
    tokens = step.get("tokens")
    if not isinstance(tokens, dict):
        tokens = {}

    for key, label in _METRIC_TOKEN_FIELDS:
        if _optional_token_count(tokens, key) is None and label not in missing:
            missing.append(label)
    return missing


def _format_metrics_unavailable(missing: list[str]) -> str:
    description = "The trajectory does not provide complete per-step metrics."
    missing_text = ", ".join(ui_text(field) for field in missing)
    return (
        "<div class='dp-metrics-unavailable' role='status'>"
        "<div class='dp-metrics-unavailable-icon' aria-hidden='true'>i</div>"
        "<div>"
        f"<div class='dp-metrics-unavailable-title'>{ui_text('Metrics unavailable')}</div>"
        f"<div class='dp-metrics-unavailable-description'>{ui_text(description)}</div>"
        f"<div class='dp-metrics-unavailable-fields'>{ui_text('Missing or unavailable:')} "
        f"{missing_text}</div>"
        "</div></div>"
    )


def _format_metrics_tab(step: dict) -> str:
    """Render the Metrics table, or one explicit unavailable state.

    A real ``0`` in any token count renders as ``0``; the table is replaced
    by the unavailable notice only when a required token count is genuinely
    missing. Reasoning tokens are optional (formats that never report them
    show ``n/a`` on that row). Duration and the derived rows show ``n/a``
    individually when they cannot be computed, so complete token data is
    never hidden by a missing timing.
    """
    missing = _unavailable_metric_fields(step)
    if missing:
        return _format_metrics_unavailable(missing)

    tokens = step["tokens"]
    duration = step.get("duration")
    duration_available = (
        isinstance(duration, (int, float))
        and not isinstance(duration, bool)
        and duration >= 0 and field_observed(step, "duration")
    )
    duration_text = f"{duration}s" if duration_available else "n/a"
    if duration_available and duration > 0 and field_observed(step, "tokens.total"):
        throughput_text = f"{tokens['total'] / duration:,.0f} tok/s"
    else:
        throughput_text = "n/a"
    _cache_share = (cache_read_share(tokens["cache_read"], tokens["total"])
                    if field_observed(step, "tokens.cache_read") and field_observed(step, "tokens.total") else None)
    cache_ratio_text = "n/a" if _cache_share is None else f"{_cache_share * 100:.1f}%"
    reasoning = _optional_token_count(tokens, "reasoning")
    reasoning_text = (f"{reasoning:,}" if reasoning is not None and field_observed(step, "tokens.reasoning") else "n/a")

    def token_text(key: str) -> str:
        return f"{tokens[key]:,}" if field_observed(step, f"tokens.{key}") else "n/a"

    rows = [
        ("Total Tokens", token_text("total")),
        ("Input Tokens", token_text("input")),
        ("Output Tokens", token_text("output")),
        ("Reasoning Tokens", reasoning_text),
        ("Cache Read", token_text("cache_read")),
        ("Cache Write", token_text("cache_write")),
        ("Duration", duration_text),
        ("Throughput", throughput_text),
        ("Cache Ratio", cache_ratio_text),
    ]

    tr_parts = "".join(
        f"<tr><td>{ui_text(k)}</td><td>{html.escape(v)}</td></tr>"
        for k, v in rows
    )
    return f"<table class='dp-meta-table'>{tr_parts}</table>"


def _format_raw_tab(step: dict) -> str:
    """Render the Raw tab content for a step detail panel."""
    # Build a clean dict with key fields
    raw_data = {
        "index": step.get("index"),
        "role": step["role"],
        "tokens": step["tokens"],
        "duration": step.get("duration"),
        "finish": step.get("finish"),
        "tool_call_count": step["tool_call_count"],
        "error_count": step["error_count"],
        "has_reasoning": step["has_reasoning"],
    }
    for k in ("agent", "model_id", "mode", "provider_id"):
        if step.get(k):
            raw_data[k] = step[k]
    if isinstance(step.get("_otel"), dict):
        raw_data["_otel"] = step["_otel"]
    raw_str = json.dumps(raw_data, indent=2, ensure_ascii=False, default=str)
    return (
        f"<div class='dp-details-body'>"
        f"<pre>{html.escape(raw_str)}</pre>"
        f"</div>"
    )


def format_step_detail(step: dict) -> str:
    """Format detail panel for a selected step as a tabbed HTML string.

    Three tabs: Content (default), Metrics, Raw.
    """
    idx = step.get("index", 0)

    # Breadcrumb
    breadcrumb = (
        f"<div class='dp-breadcrumb'>"
        f"<span onclick=\"{_JS_GOTO_WORKFLOW}\">{ui_text('Workflow')}</span>"
        f" › {ui_text('Step {step}', step=idx)}"
        f"</div>"
    )

    header = _format_step_header(step)

    # Content tab
    reasoning_total = (step.get("tokens") or {}).get("reasoning") or None
    reasoning_count = sum(
        1
        for p in step["parts"]
        if isinstance(p, dict) and p.get("type") == "reasoning" and p.get("text")
    )
    reasoning_no = 0
    content_parts = []
    if model_error := _model_error_text(step):
        content_parts.append(
            "<div class='dp-section' style='border-color:var(--wf-border-system-error);'>"
            f"<div class='dp-section-title'>{ui_text('Model request failed')}</div>"
            f"<pre>{html.escape(model_error)}</pre></div>"
        )
    readable_reasoning = any(
        part.get("type") == "reasoning" and isinstance(part.get("text"), str) and part["text"].strip()
        for part in step["parts"]
    )
    if step.get("has_reasoning") and not readable_reasoning:
        content_parts.append(
            "<div class='dp-section dp-section-reasoning'>"
            f"<div class='dp-section-title'>{ui_text('Reasoning text unavailable')}</div>"
            f"<div class='dp-content'><em>{ui_text('No readable reasoning text was included in this export.')}</em></div></div>"
        )
    for p in step["parts"]:
        ptype = p.get("type", "unknown")
        if ptype == "text":
            content_parts.append(_format_text_section(p, "text"))
        elif ptype == "reasoning":
            if p.get("text"):
                reasoning_no += 1
            content_parts.append(
                _format_text_section(
                    p,
                    "reasoning",
                    reasoning_tokens=reasoning_total,
                    reasoning_part_no=reasoning_no,
                    reasoning_part_count=reasoning_count or 1,
                )
            )
        elif ptype == "tool_call":
            content_parts.append(_format_tool_call_detail(p))
        elif ptype in ("step_start", "step_finish"):
            pass
        elif ptype == "snapshot":
            content_parts.append(
                "<div class='dp-section dp-section-snapshot'>"
                f"<div class='dp-section-title'>{ui_text('Snapshot')}</div>"
                f"<em>{ui_text('data omitted')}</em></div>"
            )
        elif ptype == "patch":
            content_parts.append(_format_patch_section(p))
        elif ptype == "observation":
            content = p.get("content")
            literal = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, default=str)
            preview = html.escape(literal[:20_000])
            truncated = ("<p class='dp-tool-meta'>" + ui_text("Preview truncated. Download the original file for full content.")
                         + "</p>") if len(literal) > 20_000 else ""
            content_parts.append(
                "<div class='dp-section'><div class='dp-section-title'>" + ui_text("Recorded observation")
                + f"</div><pre>{preview}</pre>{truncated}</div>"
            )
        elif ptype == "compaction":
            comp_summary = str(p.get("summary") or "")
            comp_reason = str(p.get("reason") or "")
            comp_body = html.escape(comp_summary) if comp_summary else "<em>(no summary recorded)</em>"
            reason_line = (
                f"<div class='dp-tool-meta'>Reason: {html.escape(comp_reason)}</div>"
                if comp_reason else ""
            )
            content_parts.append(
                f"<div class='dp-section'>"
                f"<div class='dp-section-title'>Compaction</div>"
                f"{reason_line}"
                f"<details class='dp-details'><summary>Summary ({len(comp_summary):,} chars)</summary>"
                f"<div class='dp-details-body'><pre>{comp_body}</pre></div>"
                f"</details>"
                f"</div>"
            )
        else:
            content_parts.append(
                f"<div class='dp-section'>"
                f"<div class='dp-section-title'>{html.escape(ptype)}</div>"
                f"</div>"
            )

    content_html = "\n".join(part for part in content_parts if part) or f"<em>{ui_text('No content')}</em>"
    metrics_html = _format_metrics_tab(step)
    raw_html = _format_raw_tab(step)

    return (
        f"<div class='dp-panel'>"
        f"{breadcrumb}"
        f"{header}"
        f"<div class='dp-tabs'>"
        f"<div class='dp-tab dp-tab-active' data-tab='content'>{ui_text('Content')}</div>"
        f"<div class='dp-tab' data-tab='metrics'>{ui_text('Metrics')}</div>"
        f"<div class='dp-tab' data-tab='raw'>{ui_text('Raw')}</div>"
        f"</div>"
        f"<div class='dp-tab-content dp-tab-visible' data-tab-content='content'>{content_html}</div>"
        f"<div class='dp-tab-content' data-tab-content='metrics'>{metrics_html}</div>"
        f"<div class='dp-tab-content' data-tab-content='raw'>{raw_html}</div>"
        f"</div>"
    )


# ---------------------------------------------------------------------------
# Diagnostic renderers
# ---------------------------------------------------------------------------

def _step_index(value: object) -> int:
    """Coerce a step index for interpolation into emitted JS and element ids.

    Every producer sets ``index`` from ``enumerate`` (``parser``), and the
    derived indices (``spawned_by_step``, a cluster's ``first_step``) are copied
    from it — so this is an invariant, not validation. It is enforced at the
    sink anyway because the value lands inside a JavaScript string literal,
    where one non-numeric character would close the literal and run whatever
    follows it. A value that is not a number degrades to step 0 rather than
    raising inside a renderer.
    """
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _diag_jump_onclick(idx: int) -> str:
    """JS onclick to switch to Workflow tab and scroll to a step card.

    Prefers ``window.tvGotoWorkflowStep`` (bound on app load for duration-chart
    clicks) so overview badges and Plotly jumps share one path.
    """
    idx = _step_index(idx)
    return (
        f"(function(){{"
        f"if(typeof window.tvGotoWorkflowStep==='function'){{"
        f"window.tvGotoWorkflowStep({idx});return;}}"
        f"{_JS_GOTO_WORKFLOW}"
        f"setTimeout(function(){{"
        f"var c=document.getElementById('wf-card-{idx}');"
        f"if(c){{"
        f"if(typeof window.tvFocusWorkflowCard==='function'){{window.tvFocusWorkflowCard(c);}}"
        f"else{{c.scrollIntoView({{behavior:'smooth',block:'center'}});c.click();}}"
        f"}}"
        f"}},200);"
        f"}})()"
    )




def build_root_cause_html(clusters: list[dict], *, workflow_links: bool = True) -> str:
    """Render root-cause candidate summary panel."""
    if not clusters:
        return ""

    from .diagnostics import format_root_cause_summary
    summaries = format_root_cause_summary(clusters)

    items = []
    for i, (cluster, summary) in enumerate(zip(clusters, summaries, strict=False)):
        badge_class = "diag-rc-primary" if i == 0 else "diag-rc-secondary"
        first_step = cluster["first_step"]
        jump_attr = (
            f" onclick=\"{_diag_jump_onclick(first_step)}\" style='cursor:pointer;'"
            if workflow_links else ""
        )
        items.append(
            f"<div class='diag-rc-item {badge_class}'{jump_attr}>"
            f"<span class='diag-rc-rank'>#{i + 1}</span> "
            f"<span class='diag-rc-text'>{html.escape(summary)}</span>"
            f"</div>"
        )
    return "<div class='diag-rc-panel'>" + "".join(items) + "</div>"


# ---------------------------------------------------------------------------
# Score visualization renderers
# ---------------------------------------------------------------------------

# Label-based Workflow-tab jump: robust to tab insertions/reordering
# (positional tabs[i] indexing broke when the Attribution tab shifted the order).
_JS_GOTO_WORKFLOW = (
    "if(typeof window.tvClickMainTab==='function'){window.tvClickMainTab('Workflow');}"
    "else{var tabs=document.querySelectorAll('button[role=tab]');"
    "for(var ti=0;ti<tabs.length;ti++){if(tabs[ti].textContent.trim()==='Workflow'){tabs[ti].click();break;}}}"
)








# ---------------------------------------------------------------------------
# attribution backend failure attribution (Attribution tab)
# ---------------------------------------------------------------------------

_STRENGTH_STYLE = {
    "deductive":      ("#059669", "Deductive"),       # set arithmetic, no model
    "associational":  ("#d97706", "Associational"),   # objective trajectory fact
    "model_inferred": ("#6366f1", "Model-inferred"),  # LLM judge
}
_ATTR_CAP_LABEL = {
    "requirement_understanding": "Requirement Understanding",
    "task_planning": "Task Planning",
    "code_localization": "Code Localization",
    "code_editing": "Code Editing",
    "code_verification": "Code Verification",
    "self_repair_loop": "Self-Repair Loop",
    "tool_use": "Tool Use",
}
_LINK_ICON = {"observation": "•", "inference": "↳", "conclusion": "⇒"}


def _attr_notice(reason: str, warn: bool = True) -> str:
    color = "var(--ov-warn)" if warn else "var(--ov-muted)"
    return (f"<div style='padding:1.5em;color:{color};text-align:center;font-size:14px;"
            f"line-height:1.5;'>{html.escape(reason)}</div>")


def _attr_scorecard_html(scorecard: list[dict], primary: dict | None) -> str:
    """Seven capability cards; blamed capabilities colored by evidence tier."""
    cards = []
    prim_cap = (primary or {}).get("capability")
    for s in scorecard:
        cap = s["capability"]
        label = _ATTR_CAP_LABEL.get(cap, cap)
        if s.get("blamed"):
            color, tier_label = _STRENGTH_STYLE.get(s.get("tier"), ("#6b7280", "—"))
            badge = tier_label
            score = f"{s.get('weight', 0.0):.2f}"
            metric = (s.get("top_error") or "").replace("_", " ") or "blamed"
        elif s.get("assessed"):
            color, badge, score, metric = "#059669", "assessed", "—", "no fault found"
        else:
            # NOT assessed (e.g. judge capabilities with no cached verdict) — this
            # is NOT the same as "clean"; do not imply the capability was checked.
            color, badge, score, metric = "#9ca3af", "not assessed", "—", "insufficient evidence or no opportunity"
        star = " ★" if cap == prim_cap else ""
        cards.append(
            f"<div class='score-dim-card'>"
            f"<div class='score-dim-header'>"
            f"<span class='score-dim-name'>{html.escape(label)}{star}</span>"
            f"<span class='score-dim-badge' style='background:{color};'>{html.escape(badge)}</span>"
            f"</div>"
            f"<div class='score-dim-score' style='color:{color};'>{score}</div>"
            f"<div class='score-dim-metric'>{html.escape(metric)}</div>"
            f"</div>"
        )
    return "<div class='score-dim-grid'>" + "".join(cards) + "</div>"



def _attr_chain_context_html(chain: dict) -> str:
    """Keep evidence qualifications and proposed checks visible on demand."""
    details = []
    basis = chain.get("strength_basis")
    if isinstance(basis, str) and basis.strip():
        details.append(
            "<details class='attr-evidence-detail'>"
            "<summary style='display:list-item;padding:4px 0;font-size:12px;'>Evidence basis</summary>"
            f"<div class='attr-banner-sub'>{html.escape(basis)}</div></details>"
        )
    counterfactual = chain.get("counterfactual")
    if isinstance(counterfactual, dict):
        check = counterfactual.get("what_would_confirm")
        if isinstance(check, str) and check.strip():
            status = counterfactual.get("status")
            if isinstance(status, str) and status.strip():
                status = status.strip().replace("_", " ")
                status_label = status[0].upper() + status[1:]
            else:
                status_label = "Status not provided"
            details.append(
                "<details class='attr-evidence-detail'>"
                "<summary style='display:list-item;padding:4px 0;font-size:12px;'>"
                f"Proposed counterfactual check &mdash; {html.escape(status_label)}</summary>"
                f"<div class='attr-banner-sub'>{html.escape(check)}</div></details>"
            )
    return "".join(details)


def _attr_record_details(title: str, value, *, opened: bool = False) -> str:
    if value is None:
        return ""
    body = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2, default=str)
    return (f"<details class='attr-evidence-detail'{' open' if opened else ''}>"
            f"<summary style='display:list-item;padding:4px 0;font-size:12px;'>{html.escape(title)}</summary>"
            "<pre style='white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px;max-height:550px;overflow:auto;'>"
            f"{html.escape(body)}</pre></details>")


def _attr_case_context_html(data: dict) -> str:
    record = data.get("dossier") if isinstance(data.get("dossier"), dict) else data
    return "".join(_attr_record_details(title, record.get(key))
                   for key, title in (("task", "Task and reference context"),
                                      ("attribution_trace", "Exact attribution policy trace"),
                                      ("fault_side", "Model, scaffold and grader context"),
                                      ("execution_context", "Execution context"),
                                      ("event_ledger", "Action/result ledger and recovery episodes"),
                                      ("thinking_process", "Recorded reasoning and action excerpts"),
                                      ("symptom_analysis", "Unscored symptom observations")))


def _attr_fault_html(fault: dict, *, refuted: bool = False) -> str:
    """One collapsible fault panel: claim + strength badge + evidence chain."""
    cap, et = fault.get("capability", ""), fault.get("error_type", "")
    chain = fault.get("evidence_chain") or {}
    strength = chain.get("strength", "")
    weight = float(fault.get("blame_weight") or 0.0)
    if weight == 0:
        # arbiter-refuted candidate: neutral badge, never a tier color that
        # could read as an attributed fault
        color, tier_label = "#9ca3af", "refuted" if refuted else "zero blame"
    else:
        color, tier_label = _STRENGTH_STYLE.get(strength, ("#6b7280", strength or "—"))
    primary_tag = " ★ primary" if fault.get("is_primary") and weight > 0 else ""
    label = f"{_ATTR_CAP_LABEL.get(cap, cap)} → {et}"

    links_html = []
    for link in chain.get("links", []):
        icon = _LINK_ICON.get(link.get("kind", ""), "•")
        src = link.get("source", "")
        stmt = html.escape(link.get("statement", ""))
        quotes = ""
        for q in link.get("quotes", []) or []:
            quotes += (f"<div class='attr-quote'>AWE step {html.escape(str(q.get('step')))}: "
                       f"{html.escape(str(q.get('text', '')))}</div>")
        links_html.append(
            f"<div class='attr-link'><span class='attr-link-icon'>{icon}</span>"
            f"<span class='attr-link-body'>{stmt}"
            f"<span class='attr-link-src'>{html.escape(src)}</span>{quotes}</span></div>")

    audit = (fault.get("audit") or {}).get("verdict", "")
    audit_html = (f"<div class='attr-audit'>audit: {html.escape(audit)}</div>"
                  if audit else "")
    extra_html = ""
    if fault.get("confidence") is not None:
        extra_html += f"<div class='attr-audit'>confidence: {html.escape(str(fault['confidence']))}</div>"
    for key, title in (("detector_evidence", "Detector evidence"), ("code_evidence", "Agent and reference code"),
                       ("audit", "Independent audit and mismatches"), ("countermeasures", "Matched remedy specifications"),
                       ("countermeasure_decisions", "Remedy selection decisions"),
                       ("recommendation", "Recommendation"), ("recommendation_support", "Recommendation support")):
        if key in fault:
            extra_html += _attr_record_details(title, fault[key])
    return (
        f"<details class='judge-panel'{' open' if fault.get('is_primary') and weight > 0 else ''}>"
        f"<summary>"
        f"<span class='judge-badge' style='background:{color};'>{html.escape(tier_label)}</span>"
        f" {html.escape(label)} "
        f"<span style='color:var(--ov-muted);font-size:12px;'>"
        f"(blame {weight:.2f}{primary_tag})</span>"
        f"</summary>"
        f"<div class='judge-reasoning'>{''.join(links_html)}{_attr_chain_context_html(chain)}{audit_html}{extra_html}</div>"
        f"</details>"
    )


def _attr_arbiter_html(arb: dict | None) -> str:
    """Render the arbiter's verdict prominently (a refutation is a first-class
    result, not something to bury under a zero-weight fault card)."""
    if not arb or arb.get("support") is None:
        return ""
    applied = arb.get("applied", "")
    refuted = applied in ("demoted_to_conjunctive", "refuted_reassigned",
                          "refuted_unattributed", "unattributed_after_refute")
    color = "#dc2626" if refuted else ("#059669" if applied == "corroborated"
                                       else "#9ca3af")
    verb = {"demoted_to_conjunctive": "refuted (demoted to conjunctive)",
            "refuted_reassigned": "refuted (blame reassigned to a deductive fault)",
            "refuted_unattributed": "refuted (no attributed cause remains)",
            "unattributed_after_refute": "refuted (no attributed cause remains)",
            "corroborated": "corroborated", "noted": "noted"}.get(applied, applied)
    tgt = arb.get("target") or {}
    rationale = arb.get("rationale") or ""
    return (
        f"<div class='attr-banner'>"
        f"<div class='attr-banner-head'>"
        f"<span class='judge-badge' style='background:{color};'>Arbiter</span> "
        f"{html.escape(verb)} — <code>{html.escape(str(tgt.get('error_type', '?')))}</code>"
        f" ({html.escape(str(arb.get('confidence', '?')))})</div>"
        + (f"<div class='attr-banner-sub'>{html.escape(rationale)}</div>" if rationale else "")
        + "</div>")


def build_attribution_html(data: dict) -> str:
    """Render the failure attribution result: primary banner + arbiter verdict +
    capability scorecard + per-fault evidence chains (attributed and refuted
    candidates separated). ``data`` is a plain dict (an AttributionResult
    serialized) so rendering stays decoupled from ``awe``."""
    if not data.get("available"):
        return ("<section class='attr-banner' role='status'>"
                "<div class='attr-banner-head'>Diagnosis unavailable</div>"
                f"<p>{html.escape(data.get('reason') or 'Attribution unavailable.')}</p>"
                "<div class='attr-banner-sub'>Check Task and reference data above, then choose "
                "<b>Diagnose failure</b>. Trajectory-only diagnostics remain available in Overview.</div></section>")

    status = data.get("blame_status") or "?"
    primary = data.get("primary") if primary_fault(data) else None
    if primary:
        head = (f"Primary cause: <b>{html.escape(_ATTR_CAP_LABEL.get(primary['capability'], primary['capability']))}</b> "
                f"→ <code>{html.escape(primary['error_type'])}</code>")
    else:
        head = f"No single dominant cause (<code>{html.escape(status)}</code>)"
    n_assessed = sum(1 for s in data.get("scorecard", []) if s.get("assessed"))
    tier_note = (f"{n_assessed}-capability assessment"
                 + (" (incl. judge verdict for this case)" if data.get("used_judge")
                    else " (deductive/associational slice)"))
    banner = (
        f"<div class='attr-banner'>"
        f"<div class='attr-banner-head'>{head}</div>"
        f"<div class='attr-banner-sub'>blame status: <b>{html.escape(status)}</b>"
        f" &middot; {html.escape(tier_note)}</div>"
        "<div class='attr-banner-sub attr-step-note'>Evidence step references use AWE numbering, "
        "which may differ from Workflow step numbers.</div></div>")
    notes_html = "".join(
        f"<div class='attr-banner-sub'>&#9888; {html.escape(n)}</div>"
        for n in data.get("notes") or [])

    faults = data.get("faults", [])
    attributed = [f for f in faults if float(f.get("blame_weight") or 0) > 0]
    zero_blame = [f for f in faults if float(f.get("blame_weight") or 0) == 0]
    out = (attribution_summary_html(data)
           + banner + notes_html
           + _attr_arbiter_html(data.get("arbiter"))
           + _attr_scorecard_html(data.get("scorecard", []), primary)
           + _attr_case_context_html(data))
    out += ("<div style='margin-top:12px;font-weight:600;font-size:13px;'>"
            "Diagnosed faults (evidence chains)</div>")
    out += "".join(_attr_fault_html(f) for f in attributed) or _attr_notice(
        "No positive-blame faults are recorded. Review the policy trace and available evidence.", warn=False)
    if zero_blame:
        out += ("<div style='margin-top:12px;font-weight:600;font-size:13px;"
                "color:var(--ov-muted);'>Zero-blame candidates (kept for audit)</div>")
        arbiter = data.get("arbiter") or {}
        target = arbiter.get("target") or {}
        out += "".join(_attr_fault_html(f, refuted=(arbiter.get("support") == "refute"
                            and target.get("error_type") == f.get("error_type")
                            and (not target.get("capability") or target.get("capability") == f.get("capability"))))
                       for f in zero_blame)
    return out



# ---------------------------------------------------------------------------
# Sub-Agent Delegation Summary
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Anti-Pattern Summary
# ---------------------------------------------------------------------------

_STEP_CHIP_STYLE = (
    "display:inline-block;padding:1px 6px;margin:0 4px 2px 0;"
    "border-radius:8px;background:var(--ov-table-header-bg);"
    "font-size:11px;font-variant-numeric:tabular-nums;cursor:pointer;"
)


def _step_link_chip(
    idx: int,
    *,
    label: str = "#{n}",
    title: str = "",
    workflow_links: bool = True,
    position: int | None = None,
) -> str:
    """Clickable chip (``#N`` by default) that jumps to Workflow step *idx*.

    *label* is a trusted ``str.format`` template with ``{n}`` for the step.
    *title* is an optional tooltip; it is escaped.
    """
    n = _step_index(idx)
    title_attr = f" {ui_attrs(title)}" if title else ""
    label_html = f"#{n}" if label == "#{n}" else ui_text(label, n=n)
    if not workflow_links:
        style = _STEP_CHIP_STYLE.replace("cursor:pointer;", "")
        return (
            f"<span class='insight-step-index' style='{style}'{title_attr}>"
            f"{label_html}</span>"
        )
    if position is not None:
        return (
            f"<a class='insight-step-link' href='#tv-position-{position}' style='{_STEP_CHIP_STYLE}'{title_attr}>"
            f"{label_html}</a>"
        )
    return (
        f"<span class='insight-step-link' style='{_STEP_CHIP_STYLE}'{title_attr} "
        f"onclick=\"{_diag_jump_onclick(n)}\">{label_html}</span>"
    )


def _step_link_chips(
    indices: list[int],
    *,
    limit: int = 8,
    label: str = "#{n}",
    more: str = "+{extra} more",
    workflow_links: bool = True,
) -> str:
    """Deduped step chips; shows *more* (``+N more``) when truncated."""
    seen = list(dict.fromkeys(_step_index(raw) for raw in indices if raw is not None))
    if not seen:
        return ""
    shown = seen[:limit]
    chips = "".join(
        _step_link_chip(n, label=label, workflow_links=workflow_links) for n in shown
    )
    extra = len(seen) - len(shown)
    if extra > 0:
        chips += (
            f"<span style='font-size:11px;color:var(--ov-muted);'>"
            f"{ui_text(more, extra=extra)}</span>"
        )
    return f"<div style='margin-top:4px;'>{chips}</div>"


def _antipattern_card(
    border_color: str,
    title: str,
    detail: str,
    why: str,
    *,
    steps_html: str = "",
) -> str:
    """Render a single anti-pattern card with a 'why this matters' line.

    *steps_html* is trusted markup built via :func:`_step_link_chips` (integers
    only). Title/detail/why are escaped — they may embed trajectory text.
    """
    title = html.escape(str(title))
    detail = html.escape(str(detail))
    why = html.escape(str(why))
    return (
        f"<div style='padding:8px 12px;background:var(--ov-card);"
        f"border-left:3px solid {border_color};border-radius:4px;margin-bottom:6px;'>"
        f"<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;'>"
        f"<span style='font-size:12px;font-weight:600;'>{title}</span>"
        f"<span style='font-size:12px;color:var(--ov-muted);'>{detail}</span>"
        f"</div>"
        f"{steps_html}"
        f"<div style='font-size:11px;color:var(--ov-muted);font-style:italic;margin-top:3px;'>"
        f"{ui_text('Why it matters:')} {why}</div>"
        f"</div>"
    )


def build_antipattern_summary_html(
    fruitless_streaks: list[dict],
    tool_selection: list[dict],
    plan_metrics: dict,
    error_count: int = 0,
    error_steps: list[int] | None = None,
    *,
    workflow_links: bool = True,
) -> str:
    """Render an anti-pattern summary panel with Workflow jump chips."""
    cards = []

    # Platform/tool errors
    if error_count > 0:
        cards.append(_antipattern_card(
            "var(--ov-bad)",
            f"Tool errors ({error_count}×)",
            "detected from tool output (platform, permission, missing file)",
            "Failed tool calls cost tokens and turns to recover from, and often indicate "
            "environment problems (wrong path, missing dependency, sandbox limits) rather than agent mistakes — "
            "fix the environment and the agent may stop wandering.",
            steps_html=_step_link_chips(error_steps or [], workflow_links=workflow_links),
        ))

    # Fruitless streaks
    if fruitless_streaks:
        total_wasted = sum(s["length"] for s in fruitless_streaks)
        shown = fruitless_streaks[:3]
        streak_desc = ", ".join(
            f"steps {s['start_step']}-{s['end_step']} ({s['length']})" for s in shown
        )
        remaining = len(fruitless_streaks) - len(shown)
        if remaining > 0:
            remaining_len = sum(s["length"] for s in fruitless_streaks[len(shown):])
            streak_desc += f", +{remaining} more ({remaining_len})"
        streak_indices: list[int] = []
        for s in fruitless_streaks:
            streak_indices.extend(
                _indices_for_step_range(s.get("start_step"), s.get("end_step"))
            )
        cards.append(_antipattern_card(
            "var(--ov-warn)",
            f"Fruitless search streaks ({len(fruitless_streaks)}×)",
            f"{total_wasted} wasted steps — {streak_desc}",
            "Three or more consecutive searches that returned no matches. Each one still "
            "consumes tokens and latency; sustained streaks suggest the agent is looking "
            "in the wrong place rather than refining its query.",
            steps_html=_step_link_chips(streak_indices, workflow_links=workflow_links),
        ))

    # Tool selection
    if tool_selection:
        bash_steps = [f.get("step") for f in tool_selection if f.get("step") is not None]
        cards.append(_antipattern_card(
            "var(--ov-accent)",
            f"Bash-for-reading ({len(tool_selection)}×)",
            "steps used sed/cat/head instead of Read tool",
            "Reading files via shell pipes bypasses the Read tool's structure — "
            "no line numbers, no cross-turn cache, no output cap — which inflates "
            "context size and makes the trajectory harder to analyze.",
            steps_html=_step_link_chips(bash_steps, workflow_links=workflow_links),
        ))

    # Stalled plan items
    stalled = plan_metrics.get("stalled", [])
    if stalled:
        items_desc = ", ".join(f"'{s['content'][:30]}'" for s in stalled[:2])
        stall_steps: list[int] = []
        for s in stalled:
            stall_steps.extend(
                _indices_for_step_range(s.get("start_step"), s.get("end_step"))
            )
        cards.append(_antipattern_card(
            "var(--ov-warn)",
            f"Stalled plan items ({len(stalled)}×)",
            items_desc,
            "Items marked in_progress in TodoWrite but never marked completed, "
            "or completed more than 20 steps after they started. Often means the "
            "agent context-switched away and forgot to close the loop.",
            steps_html=_step_link_chips(stall_steps, workflow_links=workflow_links),
        ))

    if not cards:
        return f"<div style='padding:12px;color:var(--ov-muted);text-align:center;font-size:13px;'>{ui_text('No anti-patterns detected')}</div>"

    return (
        "<div class='antipattern-summary'>"
        f"<div style='font-size:13px;font-weight:600;margin:4px 0 8px;'>{ui_text('Anti-pattern summary')}</div>"
        + "".join(cards)
        + "</div>"
    )
