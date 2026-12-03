"""Render recorded context presence for the selected client request."""

from __future__ import annotations

import html
from typing import Any

from ...i18n import text

_FIELDS = {"system": "Instructions", "tools": "Tool definitions", "messages": "Messages"}
_CHECKPOINTS = {
    "no_predecessor": "No saved predecessor is available for this request.",
    "none_observed": "No compaction checkpoint was recorded between these requests.",
    "ambiguous_owner": "The recording does not identify which request lineage owns these checkpoints.",
    "recorded": "Recorded compaction checkpoints between these requests",
    "unmapped": "This recording format can contain compaction records that are not mapped to checkpoints, "
                "so whether a compaction occurred between these requests is unknown.",
}
_PREVIEW = 40
# Preview messages first so many tool definitions cannot crowd out the
# content that compaction changes. The view data keeps its own order.
_PREVIEW_ORDER = {"messages": 0, "system": 1, "tools": 2}


def _step_link(position: int) -> str:
    return f"<a href='#tv-position-{position}'>" + text("Open Workflow position {position}", position=position) + "</a>"


def _table(caption: str, headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    header = "".join(f"<th scope='col'>{text(label)}</th>" for label in headings)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return ("<div class='pc-parameter-scroll' tabindex='0'><table><caption>" + text(caption)
            + f"</caption><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>")


def render_context_lifetime(data: dict, detail: dict[str, Any]) -> str:
    if not data.get("available"):
        return ""
    parts = ["<details class='pc-note'><summary>" + text("Context diagnostics") + "</summary>"]
    checkpoints = data["checkpoints"]
    parts.append(f"<p>{text(_CHECKPOINTS[data['checkpoint_status']])}</p>")
    if checkpoints:
        parts.append("<ul>" + "".join(f"<li>{_step_link(row['step_position'])}</li>" for row in checkpoints) + "</ul>")
        if data["total_checkpoints"] > len(checkpoints):
            parts.append(f"<p>{text('Showing {shown} of {total} recorded checkpoints.', shown=len(checkpoints), total=data['total_checkpoints'])}</p>")
    previous = data["previous_request"]
    if previous is not None:
        identifier = html.escape(previous["request_id"])
        parts.append(f"<p>{text('Saved predecessor')} <code>{identifier}</code> · {_step_link(previous['step_position'])}</p>")
        fields = ("before", "after", "retained", "removed", "added")
        rows = [(text(_FIELDS[row["field"]]), *(str(row[key]) if row[key] is not None else "—" for key in fields))
                for row in data["comparison"]]
        parts.append(_table("Exact recorded component changes",
                            ("Field", "Before", "After", "Retained", "Removed", "Added"), rows))
        parts.append("<p>" + text("Changes count exact recorded content. A replacement or summary can preserve meaning.") + "</p>")
    parts.append(f"<p>{text('Observed across {count} saved requests on this lineage.', count=data['history_boundaries'])}</p>")
    if data["earlier_history_omitted"]:
        parts.append(f"<p>{text('Earlier saved requests are outside this inspection window.')}</p>")
    rows = []
    by_location = {(row["location"]["field"], row["location"]["index"]): row["label"] for row in detail["components"]}
    preview = sorted(data["components"], key=lambda component: _PREVIEW_ORDER[component["field"]])[:_PREVIEW]
    for component in preview:
        location = component["field"], component["field_index"]
        label = html.escape(str(by_location.get(location, ""))[:120])
        rows.append((text(_FIELDS[location[0]]) + " · " + label,
                     str(component["copies"]), _step_link(component["first_observed"]["step_position"]),
                     str(component["present_boundaries"]), str(component["absent_boundaries"]),
                     str(component["unknown_boundaries"]), str(component["consecutive_observed_boundaries"])))
    if rows:
        parts.append(_table("Recorded content lifetime",
                            ("Component", "Copies", "First observed", "Present", "Absent", "Unknown", "Consecutive"), rows))
    if data["total_components"] > len(rows):
        parts.append(f"<p>{text('Showing {shown} of {total} component groups. The context_lifetime view has more rows.', shown=len(rows), total=data['total_components'])}</p>")
    return "".join(parts) + "</details>"
