"""Source-linked workflow observations for the Diagnostics panel."""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import text

_PHASE_NAMES = {"explore": "Explore", "modify": "Modify", "verify": "Verify", "plan": "Plan",
                "mixed": "Mixed operations", "unknown": "Unknown phase"}
_FINDINGS = {
    "repeated_empty_search": "Repeated searches with empty results",
    "repeated_failed_invocation": "Repeated failed invocations",
}
_ALTERNATIVES = {
    "intentional_retry": "Intentional retry",
    "transient_environment": "Transient environment",
    "changed_external_state": "External state changed",
    "new_task_boundary": "New request boundary",
    "post_compaction_refresh": "Refresh after compaction",
    "incomplete_capture": "Incomplete recording",
    "purpose_not_recorded": "Purpose unavailable in the recording",
}
_CSS = """
.tv-workflow-observations{min-width:0}
.tv-workflow-observations .tv-observation-scroll{overflow-x:auto;min-width:0}
.tv-workflow-observations table{width:100%;border-collapse:collapse;text-align:left}
.tv-workflow-observations caption{font-weight:650;text-align:left;padding:6px 0}
.tv-workflow-observations th,.tv-workflow-observations td{
    padding:7px 9px;vertical-align:top;border-bottom:1px solid #dbe2ee;overflow-wrap:anywhere
}
.tv-workflow-observations article{padding:10px 0;border-bottom:1px solid #dbe2ee;overflow-wrap:anywhere}
.tv-workflow-observations code{white-space:pre-wrap;overflow-wrap:anywhere}
.tv-workflow-observations a{white-space:nowrap}
.tv-workflow-observations .tv-observation-note{color:#475569;font-size:13px}
"""


def _links(references: list[dict[str, Any]]) -> str:
    positions = dict.fromkeys(ref["step_position"] for ref in references
                              if type(ref.get("step_position")) is int and ref["step_position"] >= 0)
    return " · ".join(f"<a href='#tv-position-{position}'>" + text("Position {position}", position=position) + "</a>"
                      for position in positions) or "—"


def _render_phases(phases: Mapping[str, Any]) -> str:
    segments = phases["segments"][:12]
    if not segments:
        return ""
    rows = ["<div class='tv-observation-scroll' tabindex='0'><table><caption>",
            text("Structural phases"), "</caption><thead><tr>"]
    rows.extend("<th scope='col'>" + text(heading) + "</th>"
                for heading in ("Phase", "Recorded steps", "Workflow evidence"))
    rows.append("</tr></thead><tbody>")
    for segment in segments:
        phase = text(_PHASE_NAMES[segment["name"]])
        sources = _links(segment["source_refs"])
        rows.append(f"<tr><td>{phase}</td><td>{segment['step_count']}</td><td>{sources}</td></tr>")
    rows.append("</tbody></table></div>")
    if phases["total_segments"] > len(segments):
        rows.extend(("<p class='tv-observation-note'>", text("Showing {shown} of {total} phase segments.",
                     shown=len(segments), total=phases["total_segments"]), "</p>"))
    return "".join(rows)


def _render_finding(row: Mapping[str, Any]) -> str:
    title = text(_FINDINGS[row["kind"]])
    count = text("{count} recorded invocations", count=row["operation_count"])
    preview = row.get("preview")
    literal = "<p><code>" + html.escape(preview[:320]) + "</code></p>" if preview else ""
    # Link every listed operation position; the source reference preview can
    # fill up with one operation's separate input and result records.
    sources = _links([{"step_position": position} for position in row["step_positions"]])
    hidden = row["step_positions_truncated"]
    more = text("{count} more recorded positions", count=hidden) if hidden else ""
    reasons = " · ".join(text(_ALTERNATIVES[code]) for code in row["alternatives"] if code in _ALTERNATIVES)
    alternatives = ("<details><summary>" + text("Possible explanations") + "</summary><p>" + reasons
                    + "</p></details>") if reasons else ""
    return (f"<article><h3>{title}</h3><p>{count} · {text('Cause unavailable in the recording.')}</p>"
            f"{literal}<p>{sources} {more}</p>{alternatives}</article>")


def render_workflow_diagnostics(report: Mapping[str, Any]) -> str:
    scope, coverage, window = report["scope"], report["coverage"], report["window"]
    overview = text("{classified} of {indexed} indexed steps have a structural phase.",
                    classified=coverage["classified_steps"], indexed=scope["indexed_steps"])
    parts = ["<style>", _CSS, "</style><section class='tv-workflow-observations'><p>", overview, "</p>",
             _render_phases(report["phases"])]
    if report["rows"]:
        parts.extend(_render_finding(row) for row in report["rows"])
    else:
        message = ("No supported repeat patterns in the indexed recording." if window["total"] == 0
                   else "No observations at this offset.")
        parts.extend(("<p role='status'>", text(message), "</p>"))
    if not scope["index_complete"] or scope["findings_truncated"]:
        parts.extend(("<p class='tv-observation-note'>", text("This view reached its indexed evidence limit."), "</p>"))
    parts.append("</section>")
    return "".join(parts)
