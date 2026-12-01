"""Render the selected boundary's recorded context and cache observations."""

from __future__ import annotations

from typing import Any

from ...i18n import text

_FIELDS = {"system": "Instructions", "tools": "Tool definitions", "messages": "Messages"}
_CHANGES = {
    "recorded_prompt_size_change": ("Recorded prompt grew by {count} tokens.", "Recorded prompt shrank by {count} tokens."),
    "recorded_cache_read_change": ("Recorded cache read rose by {count} tokens.", "Recorded cache read fell by {count} tokens."),
}


def _link(position: int) -> str:
    return f"<a href='#tv-position-{position}'>" + text("Open Workflow position {position}", position=position) + "</a>"


def _metric(value: int | float | None, *, share: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:.1%}" if share else f"{value:,}"


def _metrics(selected: dict[str, Any], previous: dict[str, Any] | None) -> str:
    columns = [selected, previous] if previous is not None else [selected]
    headings = ("Selected boundary", "Earlier boundary")[:len(columns)]
    header = "<th scope='col'>" + text("Measure") + "</th>" + "".join(
        "<th scope='col'>" + text(label) + " · " + _link(row["step_position"]) + "</th>"
        for label, row in zip(headings, columns, strict=True)
    )
    body = []
    for label, key in (("Recorded prompt tokens", "prompt_tokens"), ("Cache-read tokens", "cache_read"),
                       ("Prompt input outside cache read", "fresh_input"), ("Cache-read share of prompt", "cache_read_share")):
        cells = "".join(f"<td>{_metric(row[key], share=key == 'cache_read_share')}</td>" for row in columns)
        body.append("<tr><th scope='row'>" + text(label) + "</th>" + cells + "</tr>")
    return ("<div class='pc-parameter-scroll' tabindex='0'><table><caption>" + text("Recorded context counters")
            + "</caption><thead><tr>" + header + "</tr></thead><tbody>" + "".join(body) + "</tbody></table></div>")


def _finding(row: dict[str, Any]) -> str:
    kind, count = row["kind"], row["amount"]
    if kind in _CHANGES:
        label = text(_CHANGES[kind][int(count < 0)], count=abs(count))
    elif kind == "exact_content_repeated":
        label = text(_FIELDS[row["field"]]) + " · " + text("Additional identical copies ({count})", count=count)
    else:
        label = text(_FIELDS[row["field"]]) + " · " + text(
            "Original components absent in the later request ({count})", count=count)
    return "<li>" + label + " " + " · ".join(_link(position) for position in row["positions"]) + "</li>"


def render_context_diagnostics(data: dict[str, Any]) -> str:
    """Present only qualified counters and content findings for this selection."""
    parts = ["<details class='pc-note'><summary>" + text("Context and cache diagnostics") + "</summary>"]
    metrics = data["metrics"]
    if metrics["selected"] is not None:
        parts.append(_metrics(metrics["selected"], metrics["previous"] if metrics["comparable"] else None))
    if metrics["selected"] is None or metrics["selected"]["cache_read"] is None:
        parts.append("<p>" + text("A comparable cache split is unavailable at this boundary.") + "</p>")
    if data["findings"]:
        parts.append("<ul>" + "".join(_finding(row) for row in data["findings"]) + "</ul>")
    if data["content"]["status"] == "unavailable":
        parts.append("<p>" + text("Attach saved client requests to inspect exact content retention and removal.") + "</p>")
    return "".join(parts) + "</details>"
