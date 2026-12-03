"""Source-linked workflow observations for the Diagnostics panel."""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import text, translate
from ...i18n.label_names import label_text

_PHASE_NAMES = {"explore": "Explore", "modify": "Modify", "verify": "Verify", "plan": "Plan",
                "mixed": "Mixed operations", "unknown": "Unknown phase"}
_FINDINGS = {
    "repeated_empty_search": "Repeated searches with empty results",
    "repeated_failed_invocation": "Repeated failed invocations",
    "repeated_matching_read": "Repeated file reads with matching results",
}
REVIEW_LABELS = {"confirmed": "Confirm observation", "dismissed": "Dismiss observation", "needs_context": "Needs context"}
_REVIEW_STATUS = {"confirmed": "Reviewer confirmed", "dismissed": "Reviewer dismissed", "needs_context": "Reviewer needs context"}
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
.tv-workflow-observations .tv-observation-review{white-space:pre-wrap;overflow-wrap:anywhere}
.tv-workflow-observations .tv-observation-note{color:#475569;font-size:13px}
"""


_CSS_TAG = "<style>" + _CSS + "</style>"


def finding_choice(row: Mapping[str, Any], locale: str) -> tuple[str, str]:
    title = translate(_FINDINGS[row["kind"]], locale)
    position = translate("Position {position}", locale, position=row["first_position"])
    return f"{title} · {position}", row["id"]


def _epoch_attr(epoch: str | None) -> str:
    return f" data-workflow-observations-epoch='{html.escape(epoch, quote=True)}'" if epoch else ""


def _links(references: list[dict[str, Any]], epoch: str | None = None) -> str:
    positions = dict.fromkeys(ref["step_position"] for ref in references
                              if type(ref.get("step_position")) is int and ref["step_position"] >= 0)
    return " · ".join(f"<a href='#tv-position-{position}'{_epoch_attr(epoch)}>" + text("Position {position}", position=position) + "</a>"
                      for position in positions) or "—"


def _render_phases(phases: Mapping[str, Any], epoch: str | None) -> str:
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
        sources = _links(segment["source_refs"], epoch)
        rows.append(f"<tr><td>{phase}</td><td>{segment['step_count']}</td><td>{sources}</td></tr>")
    rows.append("</tbody></table></div>")
    if phases["total_segments"] > len(segments):
        rows.extend(("<p class='tv-observation-note'>", text("Showing {shown} of {total} phase segments.",
                     shown=len(segments), total=phases["total_segments"]), "</p>"))
    return "".join(rows)


_LABEL_ALIGNMENT = {"missing": "No imported label", "ambiguous": "Ambiguous index",
                    "conflicting": "Conflicting identity"}
_LABEL_STRUCTURE = {
    "copied_context": "Copied context",
    "deterministic_step": "Deterministic step",
    "non_assistant_step": "Structural phases apply to assistant steps",
    "no_recorded_tools": "No recorded tools for this step",
    "unknown_tool_structure": "Recorded tools do not establish this phase",
    "tool_index_incomplete": "Tool evidence limit reached",
}


def _label_caption(kind: str, value: str | None, taxonomy: str) -> str:
    if value is None:
        return text("Unknown label")
    return label_text(kind, value) if taxonomy == "v1" else html.escape(value)


def render_workflow_label_comparison(report: Mapping[str, Any], *, epoch: str) -> str:
    rows = []
    for row in report["rows"]:
        structural = row["structural"]
        step = _links(structural["source_refs"], epoch)
        declared = row["declared"]
        if declared is None:
            phase = text(_LABEL_ALIGNMENT[row["alignment"]])
            action = "—"
        else:
            phase = _label_caption("phase", declared["phase"], report["taxonomy_version"])
            action = _label_caption("action", declared["action"], report["taxonomy_version"])
            if row["alignment"] == "position_only":
                phase += "<br><small>" + text("Position match only") + "</small>"
        observed = (text(_PHASE_NAMES[structural["phase"]]) if structural["phase"] is not None
                    else text(_LABEL_STRUCTURE[structural["reason"]]))
        rows.append(f"<tr><th scope='row'>{step}</th><td>{phase}</td><td>{action}</td>"
                    f"<td>{observed}</td><td>{structural['operation_count']}</td></tr>")
    headings = ("Workflow evidence", "Declared phase", "Declared action", "Structural phase", "Recorded operations")
    columns = "".join("<th scope='col'>" + text(label) + "</th>" for label in headings)
    stats = report["alignment_counts"]
    overview = text("{aligned} of {total} labels match recorded session or message IDs.", aligned=stats["aligned"],
                    total=report["label_records"])
    if stats["position_only"]:
        overview += " " + text("{count} labels match by position only.", count=stats["position_only"])
    withheld = sum(stats[key] for key in ("ambiguous", "conflicting", "unmatched", "invalid"))
    context = text("Declared labels describe the imported taxonomy. Structural phases summarize recorded tool activity.")
    window = report["window"]
    if window["returned"]:
        paging = text("Showing positions {first}–{last} of {total} indexed steps.",
                      first=window["offset"], last=window["offset"] + window["returned"] - 1, total=window["total"])
    else:
        paging = text("No indexed label comparison rows.")
    omitted = text("{count} label records lack an exact alignment.", count=withheld) if withheld else ""
    return (f"{_CSS_TAG}<section class='tv-workflow-observations'><p>{overview} {omitted}</p><p>{context}</p>"
            f"<div class='tv-observation-scroll' tabindex='0'><table><caption>{text('Label comparison')}</caption>"
            f"<thead><tr>{columns}</tr></thead><tbody>{''.join(rows)}</tbody></table></div><p>{paging}</p></section>")


def _render_finding(row: Mapping[str, Any], epoch: str | None) -> str:
    title = text(_FINDINGS[row["kind"]])
    count = text("{count} recorded invocations", count=row["operation_count"])
    preview = row.get("preview")
    literal = "<p><code>" + html.escape(preview[:320]) + "</code></p>" if preview else ""
    # Link every listed operation position; the source reference preview can
    # fill up with one operation's separate input and result records.
    sources = _links([{"step_position": position} for position in row["step_positions"]], epoch)
    hidden = row["step_positions_truncated"]
    more = text("{count} more recorded positions", count=hidden) if hidden else ""
    reasons = " · ".join(text(_ALTERNATIVES[code]) for code in row["alternatives"] if code in _ALTERNATIVES)
    alternatives = ("<details><summary>" + text("Possible explanations") + "</summary><p>" + reasons
                    + "</p></details>") if reasons else ""
    review = row.get("review")
    opinion = ""
    if review:
        heading = text(_REVIEW_STATUS[review["decision"]])
        reviewer = html.escape(review["reviewer"])
        timestamp = html.escape(review["timestamp"])
        reason = html.escape(review["reason"])
        opinion = (f"<p><strong>{heading}</strong> · {reviewer} · <time datetime='{timestamp}'>{timestamp}</time></p>"
                   f"<p class='tv-observation-review'>{reason}</p>")
    return (f"<article><h3>{title}</h3><p>{count} · {text('Cause unavailable in the recording.')}</p>"
            f"{literal}<p>{sources} {more}</p>{alternatives}{opinion}</article>")


def render_workflow_diagnostics(report: Mapping[str, Any], *, epoch: str | None = None) -> str:
    scope, coverage, window = report["scope"], report["coverage"], report["window"]
    overview = text("{classified} of {indexed} indexed steps have a structural phase.",
                    classified=coverage["classified_steps"], indexed=scope["indexed_steps"])
    parts = ["<style>", _CSS, f"</style><section class='tv-workflow-observations'{_epoch_attr(epoch)}><p>", overview, "</p>",
             _render_phases(report["phases"], epoch)]
    if report["rows"]:
        parts.extend(_render_finding(row, epoch) for row in report["rows"])
    else:
        message = ("No supported repeat patterns in the indexed recording." if window["total"] == 0
                   else "No observations at this offset.")
        parts.extend(("<p role='status'>", text(message), "</p>"))
    if not scope["index_complete"] or scope["findings_truncated"]:
        parts.extend(("<p class='tv-observation-note'>", text("This view reached its indexed evidence limit."), "</p>"))
    parts.append("</section>")
    return "".join(parts)
