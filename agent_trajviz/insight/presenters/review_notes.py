"""Literal local reviewer opinions, separate from recorded runtime evidence."""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import text

CSS = """.tv-review-notes{min-width:0;max-width:100%;color:#1f2937;overflow-wrap:anywhere}
.tv-review-notes p{margin:6px 0}.tv-review-notes pre{white-space:pre-wrap;overflow-wrap:anywhere;color:inherit}
.tv-review-notes article{border-bottom:1px solid #dbe3ed;padding:8px 0}
.tv-review-notes code{color:inherit;overflow-wrap:anywhere;white-space:pre-wrap}
.tv-review-notes .review-note-muted{color:#475569;font-size:13px}
#review-notes-panel{min-width:0}#review-notes-panel button{white-space:normal;min-height:38px}
.review-notes-controls{align-items:flex-end;gap:8px;min-width:0}
@media(max-width:520px){.review-notes-controls>*{min-width:0!important;flex-basis:100%!important}}
"""


def status(message: str) -> str:
    return "<section class='tv-review-notes' role='status'><p>" + text(message) + "</p></section>"


def anchor_html(anchor: Mapping[str, Any], *, epoch: str) -> str:
    if anchor.get("kind") != "step":
        return text("Whole recording")
    position = anchor["step_position"]
    return (f"<a href='#tv-position-{position}' data-review-notes-epoch='{html.escape(epoch, quote=True)}'>"
            + text("Workflow position {position}", position=position) + "</a>")


def selected_html(position: int | None, *, epoch: str, note_anchor: Mapping[str, Any] | None = None) -> str:
    if position is None:
        return status("Choose a Workflow step before previewing a new note.")
    result = "<p>" + text("Selected Workflow step:") + " " + anchor_html({"kind": "step", "step_position": position}, epoch=epoch) + "</p>"
    if note_anchor is not None:
        result += "<p>" + text("Editing note target:") + " " + anchor_html(note_anchor, epoch=epoch) + "</p>"
    return result


def _revision(row: Mapping[str, Any], *, full: bool) -> str:
    parts = ["<p>", text("Revision {revision}", revision=row["revision"]), " · <code>", html.escape(row["reviewer"]),
             "</code> · <code>", html.escape(row["timestamp"]), "</code></p>"]
    if row["state"] == "withdrawn":
        parts.extend(("<p>", text("Withdrawn · body-free tombstone"), "</p>"))
    else:
        body = row["body"] if full else row["body"][:240]
        parts.extend(("<pre>", html.escape(body), "…" if not full and len(row["body"]) > 240 else "", "</pre>"))
        if row.get("tags"):
            parts.extend(("<p><code>", html.escape(" · ".join(row["tags"])), "</code></p>"))
    return "".join(parts)


def render_review_notes(report: Mapping[str, Any], *, epoch: str) -> str:
    scope, history = report["scope"], report["history"]
    parts = ["<section class='tv-review-notes'><p>", text("{current} current notes · {withdrawn} withdrawn · {revisions} revisions",
        current=scope["current_notes"], withdrawn=scope["withdrawn_notes"], revisions=scope["total_revisions"]), "</p>"]
    for row in report["rows"]:
        parts.extend(("<article><p><code>", html.escape(row["id"]), "</code> · ", anchor_html(row["anchor"], epoch=epoch),
                      "</p>", _revision(row, full=False), "</article>"))
    if not report["rows"]:
        parts.extend(("<p>", text("No notes in this selection."), "</p>"))
    window = report["window"]
    parts.extend(("<p class='review-note-muted'>", text("Showing {shown} of {total} matching notes.", shown=window["returned"], total=window["total"]), "</p>"))
    if history["note_id"] is not None:
        parts.extend(("<h4>", text("Retained note history"), " · <code>", html.escape(history["note_id"]), "</code></h4>"))
        for row in history["rows"]:
            parts.extend(("<article>", _revision(row, full=True), "</article>"))
        parts.extend(("<p>", text("Showing {shown} of {total} retained revisions.", shown=history["window"]["returned"], total=history["window"]["total"]), "</p>"))
    parts.append("</section>")
    return "".join(parts)


def preview_html(document: Mapping[str, Any], *, epoch: str, note_id: str | None = None) -> str:
    parts = ["<section class='tv-review-notes'><h4>", text("Review note preview"), "</h4>"]
    if note_id is None:
        parts.extend(("<p>", text("Imported notebook: {count} notes.", count=len(document["notes"])), "</p><p>",
                      text("Apply imported notes replaces this browser's current notebook."), "</p>"))
        rows = document["notes"][:5]
    else:
        rows = [note for note in document["notes"] if note["id"] == note_id]
    for row in rows:
        parts.extend(("<p><code>", html.escape(row["id"]), "</code> · ", anchor_html(row["anchor"], epoch=epoch), "</p>",
                      _revision(row["revisions"][-1], full=note_id is not None)))
    parts.append("</section>")
    return "".join(parts)
