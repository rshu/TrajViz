"""Escaped, bounded matched-trial measurements from a configured catalog."""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal, localcontext
import html
import math
from typing import Any

from ...i18n import text

_METRICS = {"tokens": "Captured tokens", "cached_input": "Cached input", "session_duration_ns": "Session duration (s)"}
_WORK = (("repository", "change_attempts", "Recorded change attempts"),
         ("repository", "fragment_pairs", "Recorded fragment pairs"), ("repository", "hunks", "Recorded patch hunks"),
         ("verification", "test_runs", "Recorded verification attempts"),
         ("verification", "matched_results", "Matched verification returns"),
         ("verification", "revision_bound_runs", "Recorded clean-revision test links"))
_SOURCE_STATES = {"ready": "Ready", "changed_since_index": "Source changed", "stale_revision": "Source changed",
    "changed_during_read": "Source changed", "source_changed": "Source changed", "revision_mismatch": "Source changed",
    "source_missing": "Source missing", "source_unreadable": "Source unreadable", "scope_unavailable": "Scope unavailable",
    "parse_failed": "Parse failed", "size_limited": "Size limited", "not_found": "Source unavailable"}
_REASONS = {"missing_metadata": "Missing matching metadata", "other_variant": "Other variant",
    "ambiguous_slot": "Ambiguous trial slot", "missing_peer": "Missing paired variant", "possible_duplicate": "Possible duplicate"}
_DELTA_STATUS = {"source_unavailable": "Source unavailable", "unavailable": "Not recorded",
    "mismatched_timing_basis": "Different timing bases", "incomplete_coverage": "Incomplete coverage"}
_CSS = """<style>
.tv-library-trials{min-width:0;max-width:100%;color:#1f2937;font-size:13px}
.tv-library-trials p,.tv-library-trials h4{margin:7px 0;overflow-wrap:anywhere}
.tv-library-trials article{padding:10px 0;border-bottom:1px solid #dbe3ed;min-width:0}
.tv-library-trials code{white-space:pre-wrap;overflow-wrap:anywhere;color:inherit}
.tv-library-trials .trial-scroll{overflow:auto;max-width:100%}
.tv-library-trials table{width:100%;min-width:420px;border-collapse:collapse;text-align:left}
.tv-library-trials th,.tv-library-trials td{padding:7px 8px;vertical-align:top;border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere}
.tv-library-trials th{background:#f1f5f9}
.tv-library-trials .trial-note{color:#475569}
#library-trials-controls,#library-trials-open-controls{align-items:flex-end;gap:10px}
@media(max-width:520px){#library-trials-controls>*,#library-trials-open-controls>*{min-width:0!important;flex-basis:100%!important}}
</style>"""


def _literal(value: Any, limit: int = 500) -> str:
    value = str(value)
    return html.escape(value[:limit]) + ("…" if len(value) > limit else "")


def _number(value: Any, metric: str = "") -> str:
    if metric == "session_duration_ns" and type(value) in {int, float} and (type(value) is int or math.isfinite(value)):
        with localcontext() as context:
            context.prec = max(40, len(str(value)) + 20)
            seconds = format(Decimal(str(value)).scaleb(-9), "f")
        return _literal(seconds.rstrip("0").rstrip(".") if "." in seconds else seconds)
    if type(value) is int:
        return _literal(f"{value:,}")
    if type(value) is float and math.isfinite(value):
        return _literal(f"{value:,.6f}".rstrip("0").rstrip("."))
    return "—"


def status(message: str) -> str:
    """Render a localized, app-authored status without recorded error text."""
    return _CSS + "<section class='tv-library-trials' role='status'><p>" + text(message) + "</p></section>"


def _source(side: Mapping[str, Any], variant: str) -> str:
    pin = side["pin"]
    state = text(_SOURCE_STATES.get(side["status"], "Source unavailable"))
    return ("<code>" + _literal(variant, 160) + "</code> · " + state + "<br><code>"
            + _literal(pin["locator"]) + "</code><br><code>" + _literal(pin["revision"], 64) + "</code>")


def _measurement(side: Mapping[str, Any], metric: str) -> str:
    recorded = side["recorded"]
    if recorded is None:
        return text("Source unavailable")
    measurement = recorded["measurements"][metric]
    label = "Complete recorded coverage" if measurement["complete"] else "Incomplete coverage"
    if measurement["value"] is None:
        label = "Not recorded"
    return (_number(measurement["value"], metric) + "<br>" + text(label) + "<br>"
            + text("{known} of {eligible} eligible observations", known=measurement["known"], eligible=measurement["eligible"]))


def _delta(value: Mapping[str, Any], metric: str) -> str:
    if value["value"] is not None:
        return _number(value["value"], metric)
    result = text(_DELTA_STATUS.get(value["status"], "Not recorded"))
    if value["known_subtotal_delta"] is not None:
        result += "<br>" + text("Known subtotal change: {value}", value=_plain_number(value["known_subtotal_delta"]))
    return result


def _plain_number(value: Any) -> str:
    return f"{value:,}" if type(value) is int else f"{value:,.6f}".rstrip("0").rstrip(".") if type(value) is float and math.isfinite(value) else "—"


_REQUEST_LABELS = {
    "same_text": "Same recorded text",
    "changed_text": "Different recorded text",
    "text_unavailable": "Text unavailable",
    "baseline_only": "Baseline request only",
    "candidate_only": "Candidate request only",
}


def _request_comparison(comparison: Mapping[str, Any] | None) -> str:
    if comparison is None:
        return ""
    parts = ["<details><summary>", text("Recorded requests"), "</summary><p>",
             text("{baseline} baseline requests · {candidate} candidate requests",
                  baseline=comparison["baseline_count"], candidate=comparison["candidate_count"]),
             "</p><p class='trial-note'>",
             text("Compare recorded user text in request order."), "</p>"]
    if comparison["rows"]:
        parts.extend(("<div class='trial-scroll' tabindex='0'><table><thead><tr>",
                      "<th scope='col'>" + text("Baseline position") + "</th>",
                      "<th scope='col'>" + text("Candidate position") + "</th>",
                      "<th scope='col'>" + text("Recorded text") + "</th>", "</tr></thead><tbody>"))
        for row in comparison["rows"]:
            parts.extend(("<tr><td>", _number(row["baseline_position"]), "</td><td>", _number(row["candidate_position"]),
                          "</td><td>", text(_REQUEST_LABELS[row["status"]]), "</td></tr>"))
        parts.append("</tbody></table></div>")
    if comparison["omitted_rows"]:
        parts.extend(("<p>", text("{count} more request positions", count=comparison["omitted_rows"]), "</p>"))
    parts.append("</details>")
    return "".join(parts)


def render_matched_trials(report: Mapping[str, Any]) -> str:
    """Show exact page populations and keep observed differences descriptive."""
    window, coverage = report["window"], report["coverage"]
    parts = [_CSS, "<section class='tv-library-trials'><p><strong>", text("Matched trials"), "</strong> · <code>",
             _literal(report["cohort_name"], 200), "</code></p><p>",
             text("{pairs} matched pairs · {members} pinned recordings · {excluded} excluded recordings",
                  pairs=coverage["eligible_pairs"], members=coverage["pinned_members"], excluded=len(coverage["excluded_members"])),
             "</p><p class='trial-note'>", text("Matching uses the saved, user-declared metadata."), "</p><p class='trial-note'>",
             text("Differences describe these pinned recordings. Independence, causal effect and official outcomes are not established."), "</p>"]
    parts.extend(("<p>", text("Measured page: {first}–{last} of {total} matched pairs.",
        first=window["offset"] + 1 if window["returned"] else 0, last=window["offset"] + window["returned"], total=window["total_pairs"]), "</p>"))
    if not report["rows"]:
        parts.extend(("<p role='status'>", text("No matched pairs for these variants."), "</p>"))
    else:
        parts.extend(("<div class='trial-scroll' tabindex='0'><table><caption>", text("Candidate minus baseline · this measured page"),
            "</caption><thead><tr>"))
        parts.extend("<th scope='col'>" + text(label) + "</th>" for label in (
            "Measurement", "Included pairs", "Minimum", "Median", "Maximum",
            "Lower / same / higher", "Median range without one pair",
        ))
        parts.append("</tr></thead><tbody>")
        for metric, label in _METRICS.items():
            distribution = report["distributions"][metric]
            directions = distribution.get("direction_counts")
            sensitivity = distribution.get("median_without_one_pair")
            cells = [_number(distribution[key], metric) for key in ("minimum", "median", "maximum")]
            cells.append(" / ".join(_number(directions[key]) for key in ("lower", "same", "higher")) if directions else "—")
            cells.append(" – ".join(_number(sensitivity[key], metric) for key in ("minimum", "maximum")) if sensitivity else "—")
            parts.extend(("<tr><th scope='row'>", text(label), "</th><td>", text("{included} of {eligible}",
                          included=distribution["included"], eligible=distribution["eligible"]), "</td>"))
            parts.extend("<td>" + cell + "</td>" for cell in cells)
            parts.append("</tr>")
        parts.extend(("</tbody></table></div><p class='trial-note'>",
                      text("The range shows the medians obtained by leaving out each complete pair on this page in turn."), "</p>"))
    for number, row in enumerate(report["rows"], window["offset"] + 1):
        parts.extend(("<article><h4>", text("Matched pair {number}", number=number), " · <code>", _literal(row["keys"]["task_id"], 200),
                      "</code></h4><p>", text("Baseline"), ": ", text(_SOURCE_STATES.get(row["baseline"]["status"], "Source unavailable")),
                      " · ", text("Candidate"), ": ", text(_SOURCE_STATES.get(row["candidate"]["status"], "Source unavailable")),
                      "</p><details><summary>", text("Matching metadata and pinned sources"), "</summary><dl>"))
        for key in report["match_fields"]:
            parts.extend(("<dt><code>", _literal(key, 80), "</code></dt><dd><code>", _literal(row["keys"][key]), "</code></dd>"))
        parts.extend(("</dl><p>", text("Baseline"), ": ", _source(row["baseline"], report["baseline"]), "</p><p>",
                      text("Candidate"), ": ", _source(row["candidate"], report["candidate"]), "</p></details>"))
        parts.append("<div class='trial-scroll' tabindex='0'><table><thead><tr>")
        parts.extend("<th scope='col'>" + text(label) + "</th>" for label in ("Measurement", "Baseline", "Candidate", "Change"))
        parts.append("</tr></thead><tbody>")
        for metric, label in _METRICS.items():
            parts.append("<tr><th scope='row'>" + text(label) + "</th><td>" + _measurement(row["baseline"], metric)
                + "</td><td>" + _measurement(row["candidate"], metric) + "</td><td>" + _delta(row["deltas"][metric], metric) + "</td></tr>")
        parts.append("</tbody></table></div>")
        parts.append(_request_comparison(row.get("request_comparison")))
        parts.extend(("<details><summary>", text("Recorded work"),
                      "</summary><div class='trial-scroll' tabindex='0'><table><thead><tr>"))
        parts.extend("<th scope='col'>" + text(label) + "</th>" for label in ("Observation", "Baseline", "Candidate", "Change"))
        parts.append("</tr></thead><tbody>")
        for category, key, label in _WORK:
            parts.extend(("<tr><th scope='row'>", text(label), "</th>"))
            for side in ("baseline", "candidate"):
                recorded = row[side]["recorded"]
                parts.extend(("<td>", _number(recorded[category][key]) if recorded is not None else text("Source unavailable"), "</td>"))
            changes = row.get("recorded_work_changes")
            parts.extend(("<td>", _number(changes[category][key]) if changes is not None else "—", "</td></tr>"))
        parts.append("</tbody></table></div></details></article>")
    excluded = coverage["excluded_members"]
    if excluded:
        parts.extend(("<details><summary>", text("Excluded recordings ({count})", count=len(excluded)), "</summary><ul>"))
        for item in excluded[:100]:
            parts.extend(("<li><code>", _literal(item["pin"]["locator"]), "</code> · ",
                          text(_REASONS.get(item["reason"], "Unavailable matching evidence"))))
            if item["missing_fields"]:
                parts.extend((" · <code>", _literal(", ".join(item["missing_fields"])), "</code>"))
            parts.append("</li>")
        parts.append("</ul>")
        if len(excluded) > 100:
            parts.extend(("<p>", text("{count} more excluded recordings", count=len(excluded) - 100), "</p>"))
        parts.append("</details>")
    parts.append("</section>")
    return "".join(parts)
