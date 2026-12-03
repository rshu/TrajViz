"""Bounded reviewed grouping alongside the original request-unit evidence."""
from __future__ import annotations

from collections.abc import Mapping
import html

from ...i18n import text

CSS = """
.task-review-groups{margin:12px 0;padding:12px;border:1px solid #cbd5e1;border-radius:8px;min-width:0}
.task-review-groups article{padding:9px 0;border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere}
.task-review-groups h3{font-size:14px;margin:0 0 6px}.task-review-groups p{margin:5px 0}
.task-review-members{padding-left:20px;margin:6px 0}.task-review-members li{overflow-wrap:anywhere}
.task-review-note{font-size:12px;color:#475569;overflow-wrap:anywhere}
"""


def render_reviewed_groups(run, report: Mapping, *, preview: bool = False) -> str:
    reviewed = report.get("reviewed")
    if not isinstance(reviewed, Mapping):
        return ""
    from .tasks import _breakdown, _usage

    groups = reviewed.get("groups") or []
    tasks = {task.get("stable_id"): task for task in report.get("tasks", [])}
    parts = ["<style>" + CSS + "</style><section class='task-review-groups'><h3>"
             + text("Review preview" if preview else "Reviewed task groups") + "</h3><p>"
             + text("Grouped {reviewed} request units; {automatic} remain automatic.",
                    reviewed=reviewed.get("reviewed_units", 0), automatic=reviewed.get("automatic_units", 0))
             + "</p><p class='task-review-note'>" + text(
                 "Groups organize whole recorded requests. Original work, outcomes and session totals are unchanged.") + "</p>"]
    for group in groups[:100]:
        if not isinstance(group, Mapping):
            continue
        parts.append("<article><h3>" + html.escape(str(group.get("title", ""))[:512])
                     + "</h3><p class='task-review-note'>" + text("User-reviewed grouping")
                     + "</p><p>" + _usage(group.get("usage") or {}) + "</p>"
                     + _breakdown(group.get("usage_breakdown")) + "<ul class='task-review-members'>")
        members = group.get("member_ids") or []
        for member in members[:8]:
            task = tasks.get(member) or {}
            ref = task.get("prompt_ref") or {}
            position = ref.get("step_position")
            label = html.escape(str(task.get("prompt", ""))[:180])
            if type(position) is int and 0 <= position < len(run.steps):
                parts.append(f"<li><a href='#tv-position-{position}'>" + text("Position {position}", position=position)
                             + "</a> · " + label + "</li>")
        parts.append("</ul>")
        if len(members) > 8:
            parts.append("<p class='task-review-note'>" + text("Showing {shown} of {total} member requests.",
                          shown=8, total=len(members)) + "</p>")
        parts.append("</article>")
    if len(groups) > 100:
        parts.append("<p class='task-review-note'>" + text("Showing {shown} of {total} groups. JSON retains all groups.",
                      shown=100, total=len(groups)) + "</p>")
    parts.append("<p class='task-review-note'>" + text("Other analysis views continue to use automatic request units.") + "</p></section>")
    return "".join(parts)
