"""Workflow tab HTML: filter chips, cards, TOC, and detail store."""

from __future__ import annotations

from ...i18n import text as ui_text
import base64
import json
import logging
import math
from dataclasses import dataclass

from ..timeline_agents import timeline_agent_id_of
from ..rendering import (
    AGENT_ALL_FILTER,
    AGENT_FILTER_PREFIX,
    WorkflowRenderContext,
    agent_id_from_filter_token,
    build_workflow_render_context,
    format_step_detail,
    render_filter_chips,
    render_toc_sidebar,
    render_workflow_html,
    workflow_agent_chip_options,
)
from ..chart_data import WORKFLOW_FEATURE_FILTERS, WORKFLOW_ROLE_FILTERS, workflow_step_filters
from ..tool_failure import step_error_kind, tool_call_error_kind, tool_call_failed

logger = logging.getLogger(__name__)

DETAIL_PLACEHOLDER = (
    "<div id='wf-detail-content'>"
    "<div data-wf-detail-placeholder='1' style='padding:2em 1em;text-align:center;color:var(--ov-muted);'>"
    "<p style='font-size:15px;margin-bottom:0.5em;'>Select a step to inspect</p>"
    "<p style='font-size:12px;'>Click any card on the left, or press <kbd>j</kbd>/<kbd>k</kbd> to navigate</p>"
    "</div></div>"
)
ROLE_FILTERS = list(WORKFLOW_ROLE_FILTERS)
FEATURE_FILTERS = list(WORKFLOW_FEATURE_FILTERS)
ALL_FEATURE_FILTER = "All"
FILTER_CHIPS_DEFAULT = [*ROLE_FILTERS, ALL_FEATURE_FILTER]


def _prerender_step_details(steps: list[dict]) -> str:
    """Pre-render all step details as HTML and return a base64-encoded JSON blob."""
    details = {}
    for step in steps:
        idx = str(step.get("index", ""))
        try:
            details[idx] = format_step_detail(step)
        except Exception:  # noqa: BLE001 — one step must not blank the dashboard
            # Every step's detail is pre-rendered at load, so an exception here
            # used to fail the entire load. The step model is type-normalised in
            # parse_steps; this is the backstop for whatever that misses.
            logger.exception("could not render step %s", idx)
            details[idx] = (
                "<div class='dp-tool-meta'>This step could not be rendered "
                "(details are in the server log).</div>"
            )
    b64 = base64.b64encode(json.dumps(details).encode()).decode()
    return f'<div data-b64="{b64}" style="display:none"></div>'


def _workflow_step_labels(step: dict) -> set[str]:
    """Return every Workflow filter label that applies to *step* (the library's rule)."""
    return workflow_step_filters(step)


def filter_workflow_steps(
    steps: list[dict],
    active_filters: list[str],
    keyword: str = "",
) -> list[int]:
    """Return positions matching required roles, optional features/agents, and search.

    Roles are ORed with each other, selected features are ORed with each other,
    selected agents are ORed with each other, and the groups are ANDed.
    ``All`` / ``agent:All`` (or an omitted selection for that group) means that
    group imposes no predicate. Agent identity matches Workflow card coloring
    via :func:`timeline_agent_id_of`.
    """
    if not steps:
        return []

    keyword = (keyword or "").strip().lower()
    active = {str(value).strip() for value in active_filters if str(value).strip()}
    role_filters = active & set(ROLE_FILTERS)
    if not role_filters:
        return []
    feature_filters = active & set(FEATURE_FILTERS)
    restrict_features = ALL_FEATURE_FILTER not in active and bool(feature_filters)

    agent_tokens = {t for t in active if t.startswith(AGENT_FILTER_PREFIX)}
    restrict_agents = AGENT_ALL_FILTER not in agent_tokens and bool(agent_tokens)
    if restrict_agents:
        selected_agent_ids = {
            aid
            for token in agent_tokens
            if (aid := agent_id_from_filter_token(token)) is not None
        }
        if not selected_agent_ids:
            return []
        agent_id_of = timeline_agent_id_of(steps)
    else:
        selected_agent_ids = set()
        agent_id_of = None

    filtered: list[int] = []
    for position, step in enumerate(steps):
        labels = _workflow_step_labels(step)
        if not (labels & role_filters):
            continue
        if restrict_features and not (labels & feature_filters):
            continue
        if restrict_agents and agent_id_of(step) not in selected_agent_ids:
            continue

        if keyword:
            text = str(step.get("text_preview") or "").lower()
            tool_names = " ".join(
                str(tool_call.get("tool_name", ""))
                for tool_call in step.get("tool_calls", [])
                if isinstance(tool_call, dict)
            ).lower()
            tool_args = " ".join(
                str(tool_call.get("input", ""))
                for tool_call in step.get("tool_calls", [])
                if isinstance(tool_call, dict)
            ).lower()
            if keyword not in text and keyword not in tool_names and keyword not in tool_args:
                continue
        filtered.append(position)
    return filtered


def build_filtered_workflow_outputs(
    steps: list[dict],
    filter_csv: str,
    keyword: str,
    current_toc: str = "",
    expanded: bool = False,
) -> tuple[str, str, str]:
    """Build filtered Workflow cards, count, and matching TOC HTML.

    ``current_toc`` carries the previous TOC HTML so a user-collapsed
    sidebar (``toc-hidden``) stays collapsed across re-renders.
    ``expanded`` draws the full step content under each card.
    """
    if not steps:
        return (
            "<div style='padding:3em;color:var(--ov-muted);text-align:center;"
            f"font-size:15px;'>{ui_text('Load a trajectory to see the step flow.')}</div>",
            "",
            "",
        )

    active_filters = [value.strip() for value in (filter_csv or "").split(",") if value.strip()]
    indices = filter_workflow_steps(steps, active_filters, keyword)
    filtered_steps = [steps[position] for position in indices]

    if not (set(active_filters) & set(ROLE_FILTERS)):
        workflow_html = (
            "<div style='padding:2em;color:var(--ov-muted);text-align:center;'>"
            f"{ui_text('Select at least one role to see steps.')}</div>"
        )
    else:
        workflow_html = render_workflow_html(filtered_steps, expanded=expanded)

    count_html = f"<div class='wf-count'>{ui_text('Showing {shown} of {total} steps', shown=len(filtered_steps), total=len(steps))}</div>"
    collapsed = "toc-hidden" in (current_toc or "")
    return workflow_html, count_html, render_toc_sidebar(filtered_steps, collapsed=collapsed)


def build_workflow_outputs(steps: list[dict]) -> dict:
    """Build workflow HTML, TOC, filter chips, and detail store."""
    wf_html = render_workflow_html(steps)
    wf_count = f"<div class='wf-count'>{ui_text('Showing {shown} of {total} steps', shown=len(steps), total=len(steps))}</div>"
    toc_html_val = render_toc_sidebar(steps)
    detail_store_val = _prerender_step_details(steps)

    agent_options = workflow_agent_chip_options(steps)
    active = list(FILTER_CHIPS_DEFAULT)
    if agent_options:
        active.append(AGENT_ALL_FILTER)
    wf_chips = render_filter_chips(active, agent_options=agent_options)
    wf_filter_val = ",".join(active)

    return {
        "wf_chips": wf_chips,
        "wf_filter_val": wf_filter_val,
        "wf_count": wf_count,
        "toc_html_val": toc_html_val,
        "wf_html": wf_html,
        "detail_store_val": detail_store_val,
    }


_DISPLAY_ELEMENTS = 800  # collection items and dict entries per allowance
_DISPLAY_DEPTH = 12
_DISPLAY_STRING = 16_000  # longest single string copied
_DISPLAY_SHORT = 200  # identifiers, statuses, part types and labels are never elided
_DISPLAY_PREVIEW = 2_000  # the card shows one line of the preview
_DISPLAY_CALL_HEADERS = 256  # tool calls whose classifying fields are copied


class _DisplayAllowance:
    """Characters and collection elements a display copy may still spend."""

    def __init__(self, budget: int) -> None:
        self.remaining = budget
        self.elements = _DISPLAY_ELEMENTS
        self.shortened = False

    def take(self) -> bool:
        """Spend one element, or note that the copy stops here."""
        if self.elements <= 0:
            self.shortened = True
            return False
        self.elements -= 1
        return True

    def copy(self, value, depth: int):
        if isinstance(value, str):
            if len(value) <= _DISPLAY_SHORT:
                return value
            # Longer text gets what is left of the budget, but never less than a short value.
            take = min(len(value), _DISPLAY_STRING, max(self.remaining, _DISPLAY_SHORT))
            self.remaining -= take
            if take < len(value):
                self.shortened = True
                return value[:take] + "…"
            return value
        if isinstance(value, (dict, list, tuple)):
            if depth >= _DISPLAY_DEPTH or self.elements <= 0:
                self.shortened = True
                return {} if isinstance(value, dict) else []
            if isinstance(value, dict):
                out = {}
                for key, item in value.items():
                    if not self.take():
                        break
                    out[str(key)[:200]] = self.copy(item, depth + 1)
                return out
            items = []
            for item in value:
                if not self.take():
                    break
                items.append(self.copy(item, depth + 1))
            return items
        return value


def _display_size(value) -> int:
    """Collection elements under *value*, counted to just past one allowance."""
    count, pending = 0, [(value, 0)]
    while pending and count <= _DISPLAY_ELEMENTS:
        node, depth = pending.pop()
        if depth >= _DISPLAY_DEPTH or not isinstance(node, (dict, list, tuple)):
            continue
        for item in (node.values() if isinstance(node, dict) else node):
            count += 1
            if count > _DISPLAY_ELEMENTS:
                break
            pending.append((item, depth + 1))
    return count


def _display_scalar(value):
    """A short stand-in that classifies like *value* (failure statuses, truthiness)."""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= _DISPLAY_SHORT else value[:_DISPLAY_SHORT] + "…"
    return "…" if value else value


def _tool_call_header(call: dict) -> dict:
    """What classifies a tool call: its name, status, error fields and exit code."""
    header = {"type": "tool_call"}
    for key in ("tool_name", "tool_id", "status", "error", "error_type"):
        if key in call:
            header[key] = _display_scalar(call[key])
    metadata = call.get("metadata")
    if isinstance(metadata, dict) and "exit" in metadata:
        header["metadata"] = {"exit": _display_scalar(metadata["exit"])}
    return header


def bounded_display_step(step: dict, *, budget: int = 32_000) -> tuple[dict, bool]:
    """Copy a bounded display projection; the loaded source remains untouched.

    Text, collection size and nesting are bounded before Markdown/JSON renderers
    run. The message parts and the step's other recorded values have separate
    allowances, smaller values are copied first, and strings of up to 200
    characters are never elided, so neither long message bodies nor large
    recorded values can blank what a card shows and classifies by (preview,
    finish, sub-agent flag, model error, tool-call status). ``text_preview`` is
    clipped on its own and ``tool_calls`` keeps what classifies each call. Full
    data is still available through the saved trajectory export.
    """
    facts, bodies = _DisplayAllowance(budget), _DisplayAllowance(budget)
    result: dict = {}
    recorded = [(key, value) for key, value in step.items() if key not in {"parts", "tool_calls", "text_preview"}]
    for key, value in sorted(recorded, key=lambda item: _display_size(item[1])):
        if not facts.take():
            break
        result[str(key)[:200]] = facts.copy(value, 1)
    if "parts" in step and bodies.take():
        result["parts"] = bodies.copy(step["parts"], 1)
    preview = step.get("text_preview")
    result["text_preview"] = (
        (preview if len(preview) <= _DISPLAY_PREVIEW else preview[:_DISPLAY_PREVIEW] + "…")
        if isinstance(preview, str) else ""
    )
    calls = step.get("tool_calls")
    calls = [call for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []
    result["tool_calls"] = [_tool_call_header(call) for call in calls[:_DISPLAY_CALL_HEADERS]]
    shortened = facts.shortened or bodies.shortened

    # Required scalar fields must survive body exhaustion, but restoring a
    # producer-owned container here would undo every bound above.
    def number(value):
        try:
            return value if type(value) in {int, float} and math.isfinite(value) else None
        except OverflowError:
            return None

    for key in ("index", "duration", "tool_call_count", "error_count"):
        result[key] = number(step.get(key))
    result["has_reasoning"] = step.get("has_reasoning") if type(step.get("has_reasoning")) is bool else None
    role = step.get("role")
    result["role"] = role[:200] + ("…" if len(role) > 200 else "") if isinstance(role, str) else ""
    if isinstance(role, str) and len(role) > 200:
        shortened = True
    tokens = step.get("tokens") if isinstance(step.get("tokens"), dict) else {}
    token_keys = ("total", "input", "output", "reasoning", "cache_read", "cache_write", "context_window")
    result["tokens"] = {key: number(tokens[key]) for key in token_keys if key in tokens}
    if set(tokens) - set(token_keys):
        shortened = True
    # Evidence/adapter markers affect numeric availability. Retain their small
    # guards even if a large body exhausted the collection budget first.
    from ..native_evidence import get_field_evidence

    quality_fields = (*("tokens." + key for key in token_keys), "duration", "context")
    if isinstance(step.get("_atif"), dict):
        metadata = result.get("_atif")
        metadata = metadata if isinstance(metadata, dict) else {}
        metadata["llm_call_count"] = number(step["_atif"].get("llm_call_count"))
        metadata["is_copied_context"] = step["_atif"].get("is_copied_context") is True
        result["_atif"] = metadata
        result["field_evidence"] = {
            field: {"status": get_field_evidence(step, field)["status"],
                    "basis": "bounded_display_projection", "source_refs": []}
            for field in quality_fields
        }
    if isinstance(step.get("_otel"), dict):
        metadata = result.get("_otel")
        metadata = metadata if isinstance(metadata, dict) else {}
        fields = step["_otel"].get("fields")
        fields = fields if isinstance(fields, dict) else {}
        metadata["fields"] = {key: fields.get(key) if isinstance(fields.get(key), str) and len(fields[key]) <= 32 else "unknown"
                              for key in quality_fields}
        result["_otel"] = metadata
    if len(calls) > _DISPLAY_CALL_HEADERS:
        # A failure past the header cap can still decide the step's error kind.
        kind = step_error_kind({**result, "tool_calls": calls})
        if kind is not None and step_error_kind(result) != kind:
            decisive = next((call for call in calls if tool_call_failed(call) and tool_call_error_kind(call) == kind), None)
            if decisive is not None:
                result["tool_calls"].append(_tool_call_header(decisive))
    result.setdefault("parts", [])
    return result, shortened


def workflow_selection_detail(steps: list[dict], position: int | None, *, hidden: bool = False) -> str:
    """Render just the selected original row, with an explicit display bound."""
    if position is None or not 0 <= position < len(steps):
        return DETAIL_PLACEHOLDER
    heading = (
        "<h3 id='wf-selected-step-heading' class='wf-detail-heading' tabindex='-1'>"
        + ui_text("Workflow position {position}", position=position) + "</h3>"
    )
    if hidden:
        return (
            "<div id='wf-detail-content'>" + heading + "<div data-wf-hidden-msg='1' class='wf-count'>"
            f"<p>{ui_text('Selected step is hidden by the current filters')}</p>"
            f"<p>{ui_text('Adjust the filters to show it again.')}</p></div></div>"
        )
    projected, shortened = bounded_display_step(steps[position])
    try:
        detail = format_step_detail(projected)
    except Exception:  # noqa: BLE001 — a selected bad row must not blank navigation
        logger.exception("could not render Workflow position %s", position)
        detail = ui_text("The requested step is unavailable or ambiguous.")
    note = (
        f"<p class='wf-count'>{ui_text('Displayed content is shortened. The saved trajectory is unchanged.')}</p>"
        if shortened else ""
    )
    return f"<div id='wf-detail-content' data-selected-position='{position}'>{heading}{note}{detail}</div>"


def render_navigation_response(meta: dict) -> str:
    from html import escape

    return ("<div data-wf-navigation='" + escape(json.dumps(meta, separators=(",", ":")), quote=True)
            + "' hidden></div>")


@dataclass(frozen=True, eq=False)
class WorkflowPageQuery:
    """The current filter and lookups, identity-hashed for Gradio session state."""
    context: WorkflowRenderContext
    key: tuple[str, str]
    positions: tuple[int, ...]

    def resolve(self, kind: str, value: object) -> int | None:
        if type(value) is not int:
            return None
        if kind == "position":
            return value if 0 <= value < len(self.context.steps) else None
        return self.context.index_positions.get(value) if kind == "index" else None


def prepare_workflow_page(steps: list[dict], filter_csv: str, keyword: str,
                          previous: WorkflowPageQuery | None = None) -> WorkflowPageQuery:
    key = (filter_csv or "", keyword or "")
    if isinstance(previous, WorkflowPageQuery) and previous.context.steps is steps:
        if previous.key == key:
            return previous
        context = previous.context
    else:
        context = build_workflow_render_context(steps)
    active = [value.strip() for value in key[0].split(",") if value.strip()]
    return WorkflowPageQuery(context, key, tuple(filter_workflow_steps(steps, active, key[1])))


def build_workflow_page(
    steps: list[dict], *, epoch: str, filter_csv: str, keyword: str = "",
    selected_position: int | None = None, offset: int = 0, limit: int = 100,
    center_selection: bool = False, keep_window: bool = False, expanded: bool = False, current_toc: str = "",
    request_id: int = 0, action: str = "load", error: bool = False, render_revision: int = 0,
    query: WorkflowPageQuery | None = None,
) -> dict:
    """Build one bounded Workflow window from full-run coordinates.

    The JSON response contains only navigation coordinates; recorded strings
    are escaped by the existing card/detail renderers, never executable state.
    """
    from ..workflow_navigation import _window_for_positions

    query = prepare_workflow_page(steps, filter_csv, keyword, query)
    matching = query.positions
    window = _window_for_positions(
        steps, matching, selected_position=selected_position,
        offset=offset, limit=limit, center_selection=center_selection, keep_window=keep_window,
    )
    positions = window["positions"]
    visible = []
    for position in positions:
        projected, shortened = bounded_display_step(steps[position], budget=2_000)
        projected["_wf_display_shortened"] = shortened
        visible.append(projected)
    selected = window["selected_position"]
    # Selection-free, so selecting inside an unchanged window keeps opened sections.
    cards = render_workflow_html(visible, expanded=expanded, context_steps=steps, positions=positions,
                                 context=query.context)
    collapsed = "toc-hidden" in (current_toc or "")
    toc = render_toc_sidebar(visible, collapsed=collapsed, positions=positions, selected_position=selected)
    index = steps[selected].get("index") if selected is not None else None
    legacy = type(index) is int and index == selected and query.context.index_positions.get(index) == selected
    meta = {key: value for key, value in window.items() if key not in {"rows", "positions"}}
    meta.update({
        "schema_version": 1, "epoch": epoch, "request_id": request_id, "action": action, "total_steps": len(steps), "render_revision": render_revision,
        "selected_position": selected, "location_kind": "index" if legacy else "position",
        "location_value": index if legacy else selected, "error": error,
        "first_position": positions[0] if positions else None,
        "last_position": positions[-1] if positions else None,
        "previous_position": None, "next_position": None,
    })
    ordinal = window["selected_ordinal"]
    if ordinal is not None:
        meta["previous_position"] = matching[ordinal - 1] if ordinal > 0 else None
        meta["next_position"] = matching[ordinal + 1] if ordinal + 1 < len(matching) else None
    count = ui_text(
        "Showing matches {start}–{end} of {matches} · {total} recorded steps",
        start=window["offset"] + 1 if positions else 0, end=window["stop"],
        matches=window["total"], total=len(steps),
    )
    selection = ""
    if selected is not None:
        message = ("Selected Workflow position {position} is hidden by the current filters."
                   if window["selected_hidden"] else "Selected Workflow position {position}.")
        selection = (" <span id='wf-selected-step-announcement'>"
                     + ui_text(message, position=selected) + "</span>")
    live = "off" if action == "playback_tick" else "polite"
    count_html = f"<div class='wf-count' role='status' aria-live='{live}'>{count}{selection}</div>"
    if error:
        count_html += f"<div class='wf-count' role='alert'>{ui_text('The requested step is unavailable or ambiguous.')}</div>"
    return {
        "workflow_html": cards, "toc_html": toc, "wf_count_html": count_html,
        "detail_html": workflow_selection_detail(steps, selected, hidden=window["selected_hidden"]),
        "navigation_state": meta, "navigation_response": render_navigation_response(meta),
    }
