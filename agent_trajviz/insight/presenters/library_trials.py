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
    "parse_failed": "Parse failed", "size_limited": "Size limited", "not_found": "Source unavailable",
    "index_rebuilt": "Re-indexed; recording unchanged", "index_outdated": "Library index needs refresh",
    "family_scope_changed": "Session-family setting changed"}
_REINDEXED = frozenset({"index_rebuilt", "index_outdated", "family_scope_changed"})
_REASONS = {"missing_metadata": "Missing matching metadata", "other_variant": "Other variant",
    "ambiguous_slot": "Ambiguous trial slot", "missing_peer": "Missing paired variant",
    "possible_duplicate": "Possible duplicate", "mismatched_family_scope": "Different session-family settings"}
_DELTA_STATUS = {"source_unavailable": "Source unavailable", "unavailable": "Not recorded",
    "mismatched_timing_basis": "Different timing bases", "non_elapsed_timing_basis": "Timing basis is not elapsed time",
    "incomplete_coverage": "Incomplete coverage"}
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
    result = (_number(measurement["value"], metric) + "<br>" + text(label) + "<br>"
              + text("{known} of {eligible} eligible observations", known=measurement["known"], eligible=measurement["eligible"]))
    if measurement["partial"]:
        result += "<br>" + text("{partial} partial observations", partial=measurement["partial"])
    if recorded["missing_child_captures"]:
        result += "<br>" + text("{count} sub-agent transcripts missing", count=recorded["missing_child_captures"])
    return result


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
    pairs = coverage["eligible_pairs"]
    members = coverage["pinned_members"]
    excluded = len(coverage["excluded_members"])
    parts = [_CSS, "<section class='tv-library-trials'><p><strong>", text("Matched trials"), "</strong> · <code>",
             _literal(report["cohort_name"], 200), "</code></p><p>",
             text("{count} matched pair" if pairs == 1 else "{count} matched pairs", count=pairs), " · ",
             text("{count} pinned recording" if members == 1 else "{count} pinned recordings", count=members), " · ",
             text("{count} excluded recording" if excluded == 1 else "{count} excluded recordings", count=excluded),
             "</p><p class='trial-note'>", text("Matching uses the saved, user-declared metadata."), "</p><p class='trial-note'>",
             text("Differences describe these pinned recordings. Independence, causal effect and official outcomes are not established."), "</p>"]
    if any(row[side]["status"] in _REINDEXED for row in report["rows"] for side in ("baseline", "candidate")):
        parts.extend(("<p class='trial-note'>", text("These pins were saved under a different TrajViz version or index settings. "
                                                     "Save a new trial group from the refreshed library to compare the same recordings."), "</p>"))
    page_template = ("Measured page: {first}–{last} of {total} matched pair." if window["total_pairs"] == 1
                     else "Measured page: {first}–{last} of {total} matched pairs.")
    parts.extend(("<p>", text(page_template, first=window["offset"] + 1 if window["returned"] else 0,
                             last=window["offset"] + window["returned"], total=window["total_pairs"]), "</p>"))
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


_EVIDENCE_CSS = """
<style>
.tv-library-trial-evidence .trial-evidence-sides{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,320px),1fr));gap:18px}
.tv-library-trial-evidence .trial-evidence-sides section{min-width:0}
.tv-library-trial-evidence details{margin:8px 0}
.tv-library-trial-evidence summary{cursor:pointer}
.tv-library-trial-evidence pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:4px 0 8px;padding:5px 8px;color:#1f2937;background:#f1f5f9}
.tv-library-trial-evidence .trial-before{background:#fff1f2;border-inline-start:3px solid #be123c}
.tv-library-trial-evidence .trial-after{background:#ecfdf5;border-inline-start:3px solid #047857}
</style>
"""
_EDIT_NAMES = {"edit": "Recorded edit", "write": "Recorded write", "patch": "Recorded patch"}
_EDIT_RESULTS = {"succeeded": "Reported success", "failed": "Reported failure", "unknown": "Result unknown"}
_PEER_NAMES = {
    "same_recorded_replacement": "Same recorded replacement at the other trial position",
    "different_recorded_replacement": "Different recorded replacement at the other trial position",
    "same_recorded_command": "Same exact command at the other trial position",
}
_COUNT_NAMES = {"passed": "Tests passed", "failed": "Tests failed", "skipped": "Tests skipped",
                "errors": "Test errors", "executed": "Tests executed", "total": "Tests total"}


def _evidence_position(ref, label):
    return f'<span>{text(label)} <strong>{ref["step_position"]}</strong></span>' if ref is not None else ""


def _edit_evidence(edit):
    heading = text(_EDIT_NAMES[edit["action"]])
    outcome = text(_EDIT_RESULTS[edit["status"]])
    paths = "".join(f"<li><code>{_literal(path, 512)}</code></li>" for path in edit["paths"])
    blocks = []
    for fragment in edit["fragments"]:
        pieces = []
        for key, label in (("old", "Recorded before fragment"), ("new", "Recorded after fragment")):
            value = fragment[f"{key}_text"]
            if value is None:
                continue
            first = fragment[f"{key}_start"]
            location = f" · {text('Patch line')} {first}" if first is not None else ""
            css = "trial-before" if key == "old" else "trial-after"
            pieces.append(f"<span>{text(label)}{location}</span><pre class='{css}'>{_literal(value, 512)}</pre>")
        if fragment["preview_truncated"] or not fragment["complete"]:
            pieces.append(f"<p>{text('Fragment is partial or preview is shortened.')}</p>")
        blocks.append("".join(pieces))
    previews = (f"<details><summary>{text('Show recorded fragments')}</summary>{''.join(blocks)}</details>"
                if blocks else f"<p>{text('Edit text unavailable.')}</p>")
    if edit["paths_truncated"] or edit["fragments_truncated"]:
        previews += f"<p>{text('Additional evidence was omitted by the preview limit.')}</p>"
    return f"<p><strong>{heading}</strong> · {outcome}</p><ul>{paths}</ul>{previews}"


def _test_evidence(test):
    snippet = _literal(test["command"], 1024) + ("…" if test["command_truncated"] else "")
    code = (f"{text('Recorded exit code')} <strong>{test['exit_code']}</strong>" if test["exit_code"] is not None
            else text("Process exit unavailable."))
    counts = test["summary_counts"]
    summary = (f"<p>{text('Recorded runner summary')} · <code>{_literal(test['summary_runner'])}</code> · "
               + " · ".join(f"{text(label)} {counts[key]}" for key, label in _COUNT_NAMES.items()
                            if type(counts.get(key)) is int) + "</p>"
               if counts is not None else f"<p>{text('Runner summary unavailable.')}</p>")
    typed = test["typed_tests"]
    test_labels = {"passed": "Recorded passed", "failed": "Recorded failed", "skipped": "Recorded skipped",
                   "error": "Recorded error", "not_run": "Recorded not run"}
    tests = ("<ul>" + "".join(f"<li><code>{_literal(row['test_id'], 512)}{'…' if row['id_truncated'] else ''}</code>"
                             f" · {text(test_labels[row['status']])}</li>" for row in typed) + "</ul>") if typed else ""
    if test["additional_typed_tests"]:
        tests += f"<p>{text('Additional evidence was omitted by the preview limit.')}</p>"
    return f"<p><code>{snippet}</code></p><p>{code}</p>{summary}{tests}"


def render_trial_evidence(report):
    """Show each recording's own ordered evidence and only explicit peer associations."""
    kind = report["kind"]
    title = text("Recorded edit evidence" if kind == "edits" else "Recorded test evidence")
    summary = text("Shown in recording order on each side. Edit fragments describe tool inputs. Test summaries report captured results.")
    content = []
    for key, label in (("baseline", "Baseline"), ("candidate", "Candidate")):
        side = report[key]
        rows = []
        for evidence in side["rows"]:
            positions = " · ".join(item for item in (
                _evidence_position(evidence["source_ref"], "Call at Workflow position"),
                _evidence_position(evidence["result_source_ref"], "Result at Workflow position"),
            ) if item)
            peer = evidence["peer"]
            association = (f"<p>{_evidence_position(peer['source_ref'], _PEER_NAMES[peer['relation']])}</p>" if peer else "")
            body = _edit_evidence(evidence["edit"]) if kind == "edits" else _test_evidence(evidence["test"])
            rows.append(f"<article><p>{positions}</p>{body}{association}</article>")
        if not rows:
            rows.append(f"<p>{text('No recorded evidence on this page.')}</p>")
        if side["truncated"]:
            rows.append(f"<p>{text('Additional evidence was omitted by the preview limit.')}</p>")
        content.append(f"<section><h4>{text(label)} · {side['total']}</h4>{''.join(rows)}</section>")
    return (_CSS + _EVIDENCE_CSS + '<section class="tv-library-trials tv-library-trial-evidence">'
            f"<h3>{title}</h3><p>{summary}</p>"
            f"<div class='trial-evidence-sides'>{''.join(content)}</div></section>")


_STRATEGY_ACTIONS = {
    "FILE_READ": "File read", "FILE_WRITE": "File write", "SEARCH": "Search",
    "COMMAND": "Command", "AGENT_SPAWN": "Agent spawn",
}
_STRATEGY_STATUS = {
    "no_comparable_actions": "One or both recordings lack comparable actions.",
    "action_limit": "Action alignment is unavailable above the recorded action limit.",
    "operation_records_only": "Operation-only recordings lack transcript action order.",
}
_STRATEGY_RELATION = {"matched": "Canonical match", "baseline_only": "Baseline row", "candidate_only": "Candidate row"}


def _strategy_action(row):
    if row is None:
        return "—"
    loc = row["source_ref"]
    target = (" · <code>" + _literal(row["target"], 256) + ("…" if row["target_truncated"] else "") + "</code>"
              if row["target"] is not None else " · " + text("Recorded target unavailable"))
    coordinate = text("Workflow position {position} · call index {index}",
                      position=loc["step_position"], index=loc["tool_call_index"])
    return (text(_STRATEGY_ACTIONS[row["kind"]]) + " · <code>" + _literal(row["tool"], 256) + "</code>"
            + target + "<br>" + coordinate)


def render_trial_strategy(report):
    """Present usage, recorded requests, ordered actions, and separate tool receipts."""
    actions = report["actions"]
    parts = [_CSS, "<section class='tv-library-trials'><h3>", text("Pinned trial strategy"), "</h3><p class='trial-note'>",
             text("Compare the recorded strategy for this pair. Causal effect and official outcomes are unavailable."), "</p>",
             "<div class='trial-scroll' tabindex='0'><table><caption>", text("Recorded trial totals"), "</caption><thead><tr>"]
    parts.extend("<th scope='col'>" + text(label) + "</th>" for label in ("Measurement", "Baseline", "Candidate", "Change"))
    parts.append("</tr></thead><tbody>")
    for metric, label in _METRICS.items():
        parts.append("<tr><th scope='row'>" + text(label) + "</th><td>" + _measurement(report["baseline"], metric)
            + "</td><td>" + _measurement(report["candidate"], metric) + "</td><td>" + _delta(report["deltas"][metric], metric) + "</td></tr>")
    parts.extend(("</tbody></table></div>", _request_comparison(report["request_comparison"]),
                  "<h4>", text("Ordered canonical actions"), "</h4><p class='trial-note'>",
                  text("Converge matches canonical actions. Commands may match by executable and spawns by action class."), "</p>"))
    counts = actions["counts"]
    if counts is not None:
        parts.extend(("<p>", text("{matched} matched actions · {baseline} of {baseline_total} baseline actions eligible · "
                                 "{candidate} of {candidate_total} candidate actions eligible",
                                 matched=counts["matched"], baseline=counts["baseline_eligible"],
                                 baseline_total=counts["baseline_observations"], candidate=counts["candidate_eligible"],
                                 candidate_total=counts["candidate_observations"]), "</p>"))
    if actions["status"] in _STRATEGY_STATUS:
        parts.extend(("<p role='status'>", text(_STRATEGY_STATUS[actions["status"]]), "</p>"))
    rows = actions["rows"]
    if rows:
        window = actions["window"]
        parts.extend(("<p>", text("Action rows {first}–{last} of {total}.", first=window["offset"] + 1,
                                  last=window["offset"] + len(rows), total=window["total"]), "</p>",
                      "<div class='trial-scroll' tabindex='0'><table><thead><tr>"))
        parts.extend("<th scope='col'>" + text(label) + "</th>" for label in ("Baseline", "Candidate", "Relation"))
        parts.append("</tr></thead><tbody>")
        for row in rows:
            parts.extend(("<tr><td>", _strategy_action(row["baseline"]), "</td><td>", _strategy_action(row["candidate"]),
                          "</td><td>", text(_STRATEGY_RELATION[row["relation"]]), "</td></tr>"))
        parts.append("</tbody></table></div>")
    parts.extend(("<p class='trial-note'>", text("Edit and test previews show the first recorded receipts. "
                                               "Open the edit or test inspector to browse further."), "</p>"))
    for key, label in (("edits", "Edit evidence preview"), ("tests", "Test evidence preview")):
        parts.extend(("<details><summary>", text(label), "</summary>",
                      render_trial_evidence({"kind": key, **report[key]}), "</details>"))
    return "".join(parts) + "</section>"
