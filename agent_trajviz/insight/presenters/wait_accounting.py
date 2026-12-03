"""Bounded presentation of source-owned wait observations, without inference.

Only the public view supplies results. Durations, source IDs and outcomes never
become permission to fetch a source, execute an action or contact a provider.
"""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import attrs, text

MAX_ROWS = 200
MAX_TARGETS = 4
MAX_REFS = 4
MAX_PATH_EVENTS = 100
MAX_CAPTURE_ROWS = 100

STYLE = """<style>
.wait-accounting{color:#1f2937;font-size:13px;max-width:100%;min-width:0}
.wait-accounting *{box-sizing:border-box}.wait-accounting p{color:#475569;overflow-wrap:anywhere}
.wait-accounting .wa-stats{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.wait-accounting .wa-stat{padding:8px 10px;border:1px solid #dbe3ed;border-radius:7px;background:#f8fafc;min-width:0}
.wait-accounting .wa-capture{border:1px solid #cbd5e1;border-radius:7px;padding:10px;margin:8px 0;background:#fff}
.wait-accounting .wa-caption{font-size:12px;color:#475569}.wait-accounting .wa-exact{font-size:11px;color:#475569}
.wait-accounting .wa-scroll{max-width:100%;overflow:auto;max-height:30rem;border:1px solid #dbe3ed;border-radius:7px;margin:8px 0}
.wait-accounting table{border-collapse:collapse;width:100%;font-size:12px}.wait-accounting caption{font-weight:600;text-align:left;padding:8px;color:#1f2937}
.wait-accounting td,.wait-accounting th{padding:8px 9px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.wait-accounting th{background:#f1f5f9}.wait-accounting code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.wait-accounting a{color:#1d4ed8;text-decoration:underline}.wait-accounting a:focus-visible,.wait-accounting summary:focus-visible{outline:3px solid #1d4ed8;outline-offset:2px}
.wait-accounting details{margin:8px 0}.wait-accounting summary{font-weight:600;cursor:pointer}
.wait-accounting dl{margin:4px 0}.wait-accounting dt{font-weight:600}.wait-accounting dd{margin:0 0 6px;overflow-wrap:anywhere}
#wait-accounting-controls{align-items:flex-end;gap:8px;min-width:0}#wait-accounting-controls>*{max-width:100%;min-width:0}
#wait-accounting-controls button{min-height:38px;line-height:1.25;white-space:normal}
@media(max-width:600px){#wait-accounting-controls{flex-wrap:wrap}.wait-accounting th,.wait-accounting td{padding:6px}.wait-accounting .wa-stat{flex:1 1 42%}}
</style>"""

LABELS = {
    "target_wait": "Target wait", "mailbox_wait": "Mailbox wait", "permission_wait": "Permission wait", "other_wait": "Other wait",
    "unknown": "Unknown", "unavailable": "Unavailable", "observed": "Observed", "derived": "Derived",
    "estimated": "Estimated", "partial": "Partial", "qualified": "Qualified", "recorded": "Recorded",
    "resolved": "Resolved", "unresolved": "Unresolved", "ambiguous": "Ambiguous", "missing": "Missing",
    "captured": "Captured", "external": "External target", "requested": "Requested",
    "terminal_observed": "Terminal status observed", "update_available": "Update available", "timed_out": "Timed out",
    "completed": "Completed", "failed": "Failed", "errored": "Errored", "interrupted": "Interrupted",
    "shutdown": "Shutdown", "not_found": "Not found", "running": "Running", "pending": "Pending",
    "all": "All targets", "any": "Any target", "mailbox": "Mailbox wait",
    "receipt_envelope": "Receipt envelope", "inclusive_envelope": "Inclusive envelope", "execution": "Execution interval",
    "instant": "Timestamp observation", "not_recorded": "Not recorded",
    "unsupported_wait_profile": "Unsupported wait profile", "missing_result": "Wait result is missing",
    "ambiguous_result": "Wait result is ambiguous", "missing_target": "Wait target is missing",
    "ambiguous_target": "Wait target is ambiguous", "no_supported_blocked_time_profile": "No qualified blocked-time profile",
    "mailbox_not_completion": "Mailbox updates do not establish child completion",
    "receipt_not_blocking": "Receipt intervals do not establish execution or blocked time",
    "copied_context_excluded": "Copied wait history excluded", "scope_truncated": "Wait capture is partial",
    "unknown_or_incomparable_clock": "Clock comparability is not established.",
    "no_supported_blocking_dependency_profile": "No supported blocking-dependency profile",
    "missing_positioned_execution_time": "Positioned execution timing is missing",
    "incomplete_relation_capture": "Relation capture is incomplete",
    "no_timestamp_ranges": "No positioned timestamp ranges", "inclusive_envelope_only": "Only inclusive timing envelopes are recorded",
    "estimated_timing": "Timing includes estimates", "partial_timing": "Timing is partial",
    "missing_child_capture": "A child capture is missing", "conflicting_span_identity": "Recorded span identities conflict",
    "missing_dependency_target": "A dependency target is missing", "ambiguous_dependency_target": "A dependency target is ambiguous",
    "dependency_cycle": "Dependency cycle recorded", "outside_window": "Outside this window",
    "not_captured": "Missing target", "not_applicable": "Not applicable",
    "no_supported_blocking_wait_profile": "No qualified blocked-time profile",
    "join_semantics_not_recorded": "Join semantics are not recorded", "request_targets_not_recorded": "Wait targets are not recorded",
    "wait_result_missing": "Wait result is missing", "ambiguous_call_identity": "Wait call identity is ambiguous",
    "conflicting_wait_observations": "Wait observations conflict", "terminal_status_not_recorded": "Terminal status is not recorded",
    "unqualified_wait_profile": "Wait profile is not qualified", "external_target": "External target",
    "timing_not_recorded": "Wait timing is not recorded", "timing_not_source_qualified": "Wait timing is not source-qualified",
    "inclusive_call_envelope_not_blocked_time": "Receipt intervals do not establish execution or blocked time",
    "permission_interval_not_continuation_blocking": "Permission intervals do not establish continuation blocking",
    "duplicate_observation_suppressed": "Duplicate wait observation suppressed", "observations_truncated": "Wait observations were omitted",
    "target_preview_truncated": "Target preview is truncated", "terminal_preview_truncated": "Terminal preview is truncated",
    "source_refs_truncated": "Source references were omitted", "source_index_incomplete": "Wait capture is partial",
    "incomplete_source_capture": "Source capture is incomplete", "conflicting_terminal_statuses": "Terminal statuses conflict",
    "unsupported_wait_fact": "Wait evidence is unsupported", "result_without_wait_outcome": "Return does not record a wait outcome",
    "cumulative_recorded_execution_intervals": "Cumulative recorded execution intervals",
    "cumulative_recorded_permission_intervals": "Cumulative recorded permission intervals",
    "cumulative_recorded_wait_call_envelopes": "Cumulative recorded wait call envelopes",
    "recorded_permission_interval": "Recorded permission interval", "recorded_call_envelope": "Recorded call envelope",
    "cumulative_per_captured_operation": "Cumulative per captured operation",
    "complete": "Complete", "satisfied": "Satisfied", "cancelled": "Cancelled", "specific": "Specific target",
    "clock_not_qualified": "Clock comparability is not established.", "conflicting_alias": "Interval aliases conflict",
    "missing_alias_target": "An interval alias target is missing", "scope_or_snapshot_mismatch": "Timing scope or recording does not match",
    "ambiguous_owner": "Interval ownership is ambiguous", "interval_outside_scope": "An interval lies outside the captured scope",
    "conflicting_operation_owner": "An operation has conflicting owners", "overlapping_exclusive_operation_states": "Exclusive states overlap for one owner",
    "scope_population_incomplete": "Captured population is incomplete", "missing_positioned_intervals": "Positioned leaf intervals are missing",
    "conflicting_event_identity": "Event identities conflict", "missing_event_time": "An event timestamp is missing",
    "event_outside_scope": "An event lies outside the captured scope", "conflicting_edge_identity": "Dependency identities conflict",
    "missing_source_or_sink": "A source or sink event is missing", "scope_boundary_mismatch": "Scope boundary events do not match",
    "missing_dependency_endpoint": "A dependency endpoint is missing", "backward_dependency_time": "A dependency runs backward in recorded time",
    "contradictory_prerequisite_semantics": "Prerequisite semantics conflict", "ambiguous_satisfied_prerequisite": "The satisfied prerequisite is ambiguous",
    "no_source_to_sink_path": "No source-to-sink path is recorded", "unclassified_elapsed_gap": "The path has an unclassified time gap",
    "blocking_continuation_not_recorded": "A blocking continuation is not recorded", "wait_outcome_unknown": "Wait outcome is unknown",
    "incomplete_join_outcome": "A join outcome is incomplete",
    "missing_wait_window": "A positioned wait window is missing", "owner_timing_incomplete": "Owner timing is incomplete",
    "same_owner_execution_overlaps_wait": "The owner executes during the recorded wait", "conflicting_owner_blocking_state": "Owner blocking states conflict",
}


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any, limit: int = MAX_ROWS) -> list[Mapping[str, Any]]:
    return [item for item in value[:limit] if isinstance(item, Mapping)] if isinstance(value, (list, tuple)) else []


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _valid_ns(value: Any) -> bool:
    return type(value) is int and value >= 0 and value.bit_length() <= 128


def _literal(value: Any, maximum: int = 160) -> str:
    if value is None:
        return text("Not recorded")
    if isinstance(value, str):
        raw = value
    elif type(value) is int and value.bit_length() <= 128:
        raw = f"{value:,}"
    elif type(value) is bool:
        return text("Yes" if value else "No")
    else:
        return text("Unknown")
    return "<code>" + html.escape(raw[:maximum], quote=True) + ("…" if len(raw) > maximum else "") + "</code>"


def _label(value: Any) -> str:
    return text(LABELS[value]) if isinstance(value, str) and value in LABELS else _literal(value, 96)


def _duration(value: Any) -> str:
    if not _valid_ns(value):
        return text("Not recorded")
    units = ((1_000_000_000, "s"), (1_000_000, "ms"), (1_000, "µs"))
    for level, (divisor, unit) in enumerate(units):
        if value >= divisor:
            whole, remainder = divmod(value, divisor)
            thousandths = (remainder * 1000 + divisor // 2) // divisor
            if thousandths == 1000:
                whole, thousandths = whole + 1, 0
            if whole == 1000 and level:
                # A carry such as 999.9995 ms rounds to exactly one larger unit.
                whole, unit = 1, units[level - 1][1]
            suffix = ("." + f"{thousandths:03d}".rstrip("0")) if thousandths else ""
            return f"<code>{whole}{suffix} {unit}</code>"
    return f"<code>{value} ns</code>"


def _exact_ns(value: Any) -> str:
    return f"<code>{value} ns</code>" if _valid_ns(value) else text("Not recorded")


def _refs(value: Any, total: int, epoch: str) -> str:
    seen, links = set(), []
    for ref in _rows(value, 16):
        position = ref.get("step_position")
        if type(position) is int and 0 <= position < total and position not in seen:
            seen.add(position)
            links.append(f'<a class="insight-step-link wait-accounting-step-link" href="#tv-position-{position}" '
                         f'data-wait-accounting-epoch="{html.escape(epoch, quote=True)}" '
                         + attrs("Open Workflow position {position}", attribute="aria-label", position=position)
                         + f">#{position}</a>")
        if len(links) == MAX_REFS:
            break
    return " · ".join(links) if links else text("Not linked")


def _table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "<p>" + text("No recorded entries in this window.") + "</p>"
    return ("<div class='wa-scroll' tabindex='0'><table><caption>" + text(title) + "</caption><thead><tr>"
            + "".join("<th scope='col'>" + text(label) + "</th>" for label in headers) + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join("<td>" + cell + "</td>" for cell in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def _reasons(value: Any) -> str:
    values = value[:16] if isinstance(value, (list, tuple)) else []
    return "<ul>" + "".join("<li>" + _label(item) + "</li>" for item in values) + "</ul>" if values else ""


def wait_accounting_status(message: str = "Inspect waits to view recorded requests, outcomes and timing.") -> str:
    """Show an authored localized status without inspecting a recording."""
    return STYLE + "<section class='wait-accounting'><p role='status'>" + text(message) + "</p></section>"


def _quantity(value: Any, total: int, epoch: str) -> str:
    quantity = _map(value)
    duration = _duration(quantity.get("value")) if quantity.get("unit") == "ns" else text("Not recorded")
    population = _map(quantity.get("population"))
    coverage = " · ".join(text(label) + ": " + _literal(population.get(key)) for key, label in
                           (("known", "Known"), ("eligible", "Eligible"), ("missing", "Missing"),
                            ("estimated", "Estimated"), ("invalid", "Invalid")) if key in population)
    details = "".join("<dt>" + text(label) + "</dt><dd>" + _label(quantity.get(key)) + "</dd>"
                      for key, label in (("basis", "Basis"), ("additive_scope", "Additive scope")))
    return ("<details><summary>" + duration + " · " + _label(quantity.get("status", "unavailable")) + "</summary><dl>"
            + "<dt>" + text("Exact nanoseconds") + "</dt><dd>" + _exact_ns(quantity.get("value")) + "</dd>"
            + details + "<dt>" + text("Timing coverage") + "</dt><dd>" + coverage + "</dd>"
            + "<dt>" + text("Clock comparability") + "</dt><dd>" + _label(quantity.get("clock_comparability")) + "</dd>"
            + "<dt>" + text("Source") + "</dt><dd>" + _refs(quantity.get("source_refs"), total, epoch) + "</dd></dl></details>")


def _targets(value: Any, count: Any, total: int, epoch: str, *, terminal: bool = False) -> str:
    entries = _rows(value, MAX_TARGETS)
    if not entries:
        return text("No recorded terminal observation" if terminal else "No recorded target")
    items = []
    for entry in entries:
        details = (_literal(entry.get("native_identity")) + " · " + _label(entry.get("resolution"))
                   + "<br>" + text("Target capture") + ": " + _label(entry.get("child_capture_status")))
        if terminal:
            details = _label(entry.get("status")) + " · " + details
            details += "<br>" + _refs(entry.get("source_refs"), total, epoch)
        capture_refs = entry.get("capture_refs")
        if _rows(capture_refs, 1):
            details += "<br>" + text("Target context") + ": " + _refs(capture_refs, total, epoch)
        items.append("<li>" + details + "</li>")
    body = "<ul>" + "".join(items) + "</ul>"
    known_count = _count(count)
    if known_count is not None and known_count > len(entries):
        body += "<p>" + text("Showing {shown} of {total} targets.", shown=len(entries), total=known_count) + "</p>"
    return body


def _wait_timing(row: Mapping[str, Any], total: int, epoch: str) -> str:
    timing = _map(row.get("timing"))
    body = (_duration(row.get("call_elapsed_ns")) + "<br>" + _label(row.get("timing_kind"))
            + " · " + _label(timing.get("evidence")))
    detail = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(timing.get(key)) + "</dd>"
                     for key, label in (("start_ns", "Start (ns)"), ("end_ns", "End (ns)"), ("clock_domain", "Clock domain")))
    detail += "<dt>" + text("Reported interval duration") + "</dt><dd>" + _exact_ns(timing.get("duration_ns")) + "</dd>"
    detail += "<dt>" + text("Basis") + "</dt><dd>" + _label(row.get("timing_basis")) + "</dd>"
    return (body + "<details><summary>" + text("Timing source") + "</summary><dl>" + detail + "</dl>"
            + _refs(timing.get("source_refs"), total, epoch) + "</details>")


def _wait_details(row: Mapping[str, Any], total: int, epoch: str) -> str:
    detail = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(row.get(key)) + "</dd>"
                     for key, label in (("id", "Wait ID"), ("owner_context_id", "Owning context"), ("attempt_id", "Attempt ID")))
    detail += "<dt>" + text("Join semantics") + "</dt><dd>" + _label(row.get("join_semantics")) + "</dd>"
    detail += "<dt>" + text("Request source") + "</dt><dd>" + _refs(row.get("request_refs"), total, epoch) + "</dd>"
    detail += "<dt>" + text("Return source") + "</dt><dd>" + _refs(row.get("result_refs"), total, epoch) + "</dd>"
    truncated = _map(row.get("truncated"))
    if any(type(value) is int and value > 0 for value in truncated.values()):
        detail += "<p>" + text("Wait capture is partial") + "</p>"
    return ("<details><summary>" + text("Wait evidence") + "</summary><dl>" + detail + "</dl>"
            + _reasons(row.get("reason_codes")) + "</details>")


def _qualification(data: Mapping[str, Any], total: int, epoch: str) -> str:
    parallel, critical = _map(data.get("parallel")), _map(data.get("critical_path"))
    scope = _map(parallel.get("profile_scope"))
    qualified_parallel = (parallel.get("status") == "qualified" and bool(scope)
                          and _valid_ns(parallel.get("concurrent_union_ns")))
    parallel_title = "Qualified parallel execution" if qualified_parallel else "Parallel execution not established"
    parallel_body = "<p>" + text(parallel_title) + "</p>" + _reasons(parallel.get("reason_codes"))
    if qualified_parallel:
        quantities = [[text(label), _duration(parallel.get(key)), _exact_ns(parallel.get(key))] for key, label in
                      (("elapsed_union_ns", "Time covered by execution"), ("cumulative_execution_ns", "Cumulative execution time"),
                       ("concurrent_union_ns", "Concurrent execution time"))]
        quantities.append([text("Peak concurrency"), _literal(parallel.get("peak_concurrency")), text("Not applicable")])
        parallel_body += _table("Qualified timing", ["Quantity", "Value", "Exact nanoseconds"], quantities)
        parallel_body += "<p>" + text("These results describe only the qualified captured scope.") + "</p>"
        parallel_body += _refs(parallel.get("source_refs"), total, epoch)
    qualified_critical = (critical.get("status") == "qualified" and bool(_map(critical.get("qualified_scope")))
                          and _valid_ns(critical.get("duration_ns")))
    critical_body = ("<p>" + text("Qualified captured scope") + ": " + _duration(critical.get("duration_ns"))
                     + " · " + _exact_ns(critical.get("duration_ns")) + "</p>"
                     if qualified_critical else "<p>" + text("Critical path unavailable") + "</p>")
    critical_body += _reasons(critical.get("reason_codes"))
    return "<details><summary>" + text("Qualified timing") + "</summary>" + parallel_body + critical_body + "</details>"


def _capture_totals(accounting: Mapping[str, Any]) -> str:
    complete = _map(accounting.get("totals"))
    totals = complete or _map(accounting.get("known_totals"))
    if not totals:
        return "<p>" + _label(accounting.get("status", "unavailable")) + "</p>" + _reasons(accounting.get("reason_codes"))
    title = "Captured interval accounting" if complete else "Known interval subset"
    rows = [[text(label), _duration(totals.get(key)), _exact_ns(totals.get(key))] for key, label in
            (("execution_union_ns", "Execution union"), ("permission_union_ns", "Permission union"),
             ("execution_only_ns", "Execution-only time"), ("permission_only_ns", "Permission-only time"),
             ("overlap_ns", "Permission and execution overlap"), ("unclassified_ns", "Unclassified scope time"),
             ("execution_cumulative_ns", "Cumulative execution time"), ("permission_cumulative_ns", "Cumulative permission time"),
             ("concurrent_execution_ns", "Concurrent execution time"))]
    rows.append([text("Peak concurrency"), _literal(totals.get("peak_execution_concurrency")), text("Not applicable")])
    return ("<p>" + _label(accounting.get("status")) + "</p>"
            + _table(title, ["Quantity", "Value", "Exact nanoseconds"], rows) + _reasons(accounting.get("reason_codes")))


def _capture_owners(accounting: Mapping[str, Any], total: int, epoch: str) -> str:
    rows = []
    for lane in _rows(accounting.get("lanes"), MAX_CAPTURE_ROWS):
        totals = _map(lane.get("totals")) or _map(lane.get("known_totals"))
        permission = (_duration(totals.get("permission_union_ns")) + "<br>" + _exact_ns(totals.get("permission_union_ns")))
        execution = _duration(totals.get("execution_union_ns")) + "<br>" + _exact_ns(totals.get("execution_union_ns"))
        status = _label(lane.get("status")) + _reasons(lane.get("reason_codes"))
        unclassified = _duration(totals.get("unclassified_ns")) + "<br>" + _exact_ns(totals.get("unclassified_ns"))
        rows.append([_literal(lane.get("owner_id")), permission, execution, unclassified,
                     status, _refs(lane.get("source_refs"), total, epoch)])
    return ("<details><summary>" + text("Owner timing") + "</summary><p>"
            + text("Owners partition the captured window independently.") + "</p>"
            + _table("Owner timing", ["Owner", "Owner-exclusive permission time", "Execution union", "Unclassified scope time", "Evidence", "Workflow position"], rows)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=_count(accounting.get("total_lanes")) or 0)
            + "</p></details>")


def _capture_path(capture: Mapping[str, Any], total: int, epoch: str) -> str:
    path = _map(capture.get("path"))
    quantities = [[text(label), _duration(path.get(key)), _exact_ns(path.get(key))] for key, label in
                  (("longest_chain_ns", "Longest captured prerequisite chain"), ("complete_elapsed_ns", "Complete critical path"),
                   ("source_to_sink_ns", "Captured scope elapsed time"), ("unclassified_gap_ns", "Unclassified path gap"),
                   ("permission_on_representative_chain_ns", "Permission time on this chain"))]
    events = _rows(capture.get("path_events"), MAX_PATH_EVENTS)
    path_rows = [[_literal(order + 1), _literal(event.get("id")), _exact_ns(event.get("at_ns")),
                  _refs(event.get("source_refs"), total, epoch)] for order, event in enumerate(events)]
    critical = _rows(capture.get("critical_events"), MAX_PATH_EVENTS)
    critical_rows = [[_literal(event.get("id")), _exact_ns(event.get("at_ns")), _refs(event.get("source_refs"), total, epoch)]
                     for event in critical]
    event_count = _count(path.get("path_events_total")) or 0
    critical_count = _count(path.get("critical_events_total")) or 0
    note = "<p>" + text("Unique longest chain") + ": " + _literal(path.get("unique_path")) + "</p>"
    if path.get("status") != "complete":
        note += "<p>" + text("Review path coverage and reasons before interpreting the chain.") + "</p>"
    return ("<details><summary>" + text("Prerequisite path") + " · " + _label(path.get("status", "unavailable")) + "</summary>"
            + _table("Prerequisite path", ["Quantity", "Value", "Exact nanoseconds"], quantities) + note + _reasons(path.get("reason_codes"))
            + _table("Representative longest chain", ["Chain order", "Event ID", "Event time", "Workflow position"], path_rows)
            + "<p>" + text("Showing {shown} of {total} path events.", shown=len(path_rows), total=event_count) + "</p>"
            + "<details><summary>" + text("Critical events") + "</summary>"
            + _table("Critical events", ["Event ID", "Event time", "Workflow position"], critical_rows)
            + "<p>" + text("Showing {shown} of {total} path events.", shown=len(critical_rows), total=critical_count)
            + "</p></details></details>")


def _capture_rows(capture: Mapping[str, Any], total: int, epoch: str) -> str:
    rows = []
    for row in _rows(capture.get("rows"), MAX_CAPTURE_ROWS):
        flags = _label(row.get("evidence"))
        for key, label in (("exclusive", "Exclusive leaf"), ("copied", "Copied history"), ("envelope", "Inclusive envelope")):
            if row.get(key) is True:
                flags += "<br>" + text(label)
        identity = _literal(row.get("id")) + "<br>" + text("Operation ID") + ": " + _literal(row.get("operation_id"))
        interval = (_exact_ns(row.get("start_ns")) + " → " + _exact_ns(row.get("end_ns"))
                    + "<br>" + _duration(row.get("duration_ns")) + " · " + _exact_ns(row.get("duration_ns")))
        rows.append([identity, _literal(row.get("owner_id")), _label(row.get("kind")), interval,
                     flags, _refs(row.get("source_refs"), total, epoch)])
    window = _map(capture.get("window"))
    return ("<details><summary>" + text("Recorded leaf intervals") + "</summary>"
            + _table("Recorded leaf intervals", ["Interval ID", "Owner", "Kind", "Recorded interval", "Evidence", "Workflow position"], rows)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=_count(window.get("intervals_total")) or 0)
            + "</p></details>")


def _event_ids(value: Any) -> str:
    values = value[:MAX_TARGETS] if isinstance(value, (list, tuple)) else []
    shown = " · ".join(_literal(item) for item in values) or text("Not recorded")
    if isinstance(value, (list, tuple)) and len(value) > len(values):
        shown += "<br>" + text("Showing {shown} of {total} targets.", shown=len(values), total=len(value))
    return shown


def _capture_joins(capture: Mapping[str, Any], total: int, epoch: str) -> str:
    rows = []
    for join in _rows(capture.get("joins"), MAX_CAPTURE_ROWS):
        identity = _literal(join.get("id")) + "<br>" + _label(join.get("wait_mode"))
        identity += "<br>" + text("Owner") + ": " + _literal(join.get("owner_id"))
        boundaries = _literal(join.get("request_event_id")) + " → " + _literal(join.get("resume_event_id"))
        boundaries += "<br>" + text("Wait start event") + ": " + _literal(join.get("wait_start_event_id"))
        targets = text("Requested targets") + ": " + _event_ids(join.get("targets"))
        targets += "<br>" + text("Observed satisfiers") + ": " + _event_ids(join.get("satisfied_by"))
        elapsed = _duration(join.get("observed_window_ns")) + "<br>" + _exact_ns(join.get("observed_window_ns"))
        blocked = (_duration(join.get("exclusive_blocked_ns")) + "<br>" + _exact_ns(join.get("exclusive_blocked_ns"))
                   + "<br>" + _label(join.get("blocking_status")) + _reasons(join.get("blocking_reason_codes")))
        rows.append([identity, boundaries, targets, _label(join.get("outcome")), elapsed, blocked,
                     _refs(join.get("source_refs"), total, epoch)])
    window = _map(capture.get("window"))
    return ("<details><summary>" + text("Recorded joins") + "</summary>"
            + _table("Recorded joins", ["Join ID", "Request / resume events", "Targets", "Observed return", "Observed wait window", "Owner-exclusive blocked time", "Workflow position"], rows)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=_count(window.get("joins_total")) or 0)
            + "</p></details>")


def _capture_blocked(capture: Mapping[str, Any]) -> str:
    blocked = _map(capture.get("blocked_waits"))
    if not blocked:
        return ""
    quantities = [[text(label), _duration(blocked.get(key)), _exact_ns(blocked.get(key))] for key, label in
                  (("union_ns", "Complete blocked wait union"), ("known_union_ns", "Known blocked wait union"),
                   ("cumulative_ns", "Cumulative blocked waits"), ("known_cumulative_ns", "Known cumulative blocked waits"))]
    coverage = " · ".join(text(label) + ": " + _literal(blocked.get(key)) for key, label in
                           (("waits_total", "Waits"), ("known_waits", "Known"), ("unknown_waits", "Unknown")))
    owners = []
    for owner in _rows(blocked.get("owner_rows"), MAX_CAPTURE_ROWS):
        times = [_duration(owner.get(key)) + "<br>" + _exact_ns(owner.get(key))
                 for key in ("union_ns", "known_union_ns", "cumulative_ns", "known_cumulative_ns")]
        owners.append([_literal(owner.get("owner_id")), *times, _literal(owner.get("known_waits")), _literal(owner.get("unknown_waits"))])
    return ("<details><summary>" + text("Continuation waits") + " · " + _label(blocked.get("status", "unavailable"))
            + "</summary><p>" + coverage + "</p>" + _table("Owner-exclusive blocked time", ["Quantity", "Value", "Exact nanoseconds"], quantities)
            + _reasons(blocked.get("reason_codes"))
            + _table("Blocked waits by owner", ["Owner", "Complete blocked wait union", "Known blocked wait union", "Cumulative blocked waits", "Known cumulative blocked waits", "Known", "Unknown"], owners)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(owners), total=_count(blocked.get("owners_total")) or len(owners)) + "</p>"
            + "</details>")


def _timing_capture(value: Any, total: int, epoch: str) -> str:
    projection = _map(value)
    if not projection:
        return ""
    capture, scope, accounting = _map(projection.get("capture")), _map(projection.get("scope")), _map(projection.get("accounting"))
    clock = _map(scope.get("clock"))
    metadata = [("Capture ID", capture.get("id")), ("Source profile", capture.get("profile")),
                ("Capture SHA-256", capture.get("sha256")), ("Recording SHA-256", capture.get("source_snapshot_sha256")),
                ("Scope ID", scope.get("id")), ("Evidence scope", scope.get("kind")),
                ("Clock domain", clock.get("domain_id")), ("Clock origin", clock.get("origin_id")),
                ("Declared complete scope", capture.get("complete"))]
    detail = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(item, 256) + "</dd>" for label, item in metadata)
    detail += "<dt>" + text("Scope start") + "</dt><dd>" + _exact_ns(scope.get("start_ns")) + "</dd>"
    detail += "<dt>" + text("Scope end") + "</dt><dd>" + _exact_ns(scope.get("end_ns")) + "</dd>"
    omitted = _map(capture.get("omitted"))
    detail += "".join("<dt>" + text(label) + "</dt><dd>" + _literal(omitted.get(key)) + "</dd>"
                      for key, label in (("intervals", "Omitted intervals"), ("events", "Omitted events"), ("dependencies", "Omitted dependencies")))
    detail += "<dt>" + text("Canonical copied intervals") + "</dt><dd>" + _literal(capture.get("canonical_copied_intervals")) + "</dd>"
    if any(type(item) is int and item > 0 for item in omitted.values()):
        detail += "<p>" + text("Source capture is incomplete") + "</p>"
    boundaries = _map(projection.get("boundary_events"))
    boundary_rows = [[text(label), _literal(_map(boundaries.get(key)).get("id")),
                      _exact_ns(_map(boundaries.get(key)).get("at_ns")), _refs(_map(boundaries.get(key)).get("source_refs"), total, epoch)]
                     for key, label in (("source", "Source event"), ("sink", "Sink event"))]
    return ("<section class='wa-capture'><h4>" + text("Attached timing capture") + "</h4><p class='wa-caption'>"
            + text("Timing results follow the attached capture profile and scope.") + "</p>"
            + "<details><summary>" + text("Capture scope") + "</summary><dl>" + detail + "</dl>"
            + _refs(scope.get("source_refs"), total, epoch)
            + _table("Scope boundaries", ["Boundary", "Event ID", "Event time", "Workflow position"], boundary_rows) + "</details>"
            + _capture_totals(accounting) + _capture_owners(accounting, total, epoch) + _capture_blocked(projection)
            + _capture_path(projection, total, epoch)
            + _capture_rows(projection, total, epoch) + _capture_joins(projection, total, epoch) + "</section>")


def render_wait_accounting(data: Mapping[str, Any], *, epoch: str = "") -> str:
    """Render core-owned wait facts without inventing targets, joins or durations."""
    if not isinstance(data, Mapping):
        raise ValueError("Invalid wait accounting data.")
    scope, coverage, window = _map(data.get("scope")), _map(data.get("coverage")), _map(data.get("window"))
    total = _count(scope.get("total_source_steps")) or 0
    epoch = epoch if isinstance(epoch, str) and len(epoch) <= 128 else ""
    stats = "".join("<div class='wa-stat'>" + text(label) + ": " + _literal(coverage.get(key)) + "</div>"
                    for key, label in (("wait_requests", "Recorded wait requests"), ("matched_call_results", "Matched wait returns"),
                                       ("terminal_observations", "Terminal observations"), ("mailbox_updates", "Mailbox updates"),
                                       ("timeouts", "Timeouts")))
    categories = _map(data.get("recorded_categories"))
    category_rows = [[text(label), _quantity(categories.get(key), total, epoch)] for key, label in
                     (("execution", "Captured execution durations"), ("permission_wait", "Captured permission waits"),
                      ("wait_call_envelope", "Wait call receipt intervals"))]
    rows = []
    for row in _rows(data.get("waits")):
        kind = _label(row.get("kind")) + _wait_details(row, total, epoch)
        if row.get("participates_in_runtime") is False:
            kind += "<p>" + text("Copied or structural evidence") + "</p>"
        observed = _label(row.get("outcome")) + "<br>" + _label(row.get("result_status"))
        observed += _targets(row.get("observed_terminals"), row.get("observed_terminal_count"), total, epoch, terminal=True)
        requested = _targets(row.get("requested_targets"), row.get("requested_target_count"), total, epoch)
        if row.get("kind") == "permission_wait":
            requested = text("Not applicable")
            observed = text("Permission interval recorded") + "<br>" + _label(_map(row.get("timing")).get("evidence"))
        blocked = (_duration(row.get("blocked_ns")) + " · " + _label("qualified")
                   if row.get("blocked_status") == "qualified" and _valid_ns(row.get("blocked_ns"))
                   else text("Qualified blocked time unavailable"))
        source = _refs([_map(row.get("source_ref")), *_rows(row.get("request_refs"), 4), *_rows(row.get("result_refs"), 4)], total, epoch)
        rows.append([kind, requested, observed, _wait_timing(row, total, epoch), blocked, source])
    partial_note = "<p>" + text("Wait capture is partial") + "</p>" if scope.get("index_complete") is False else ""
    detail_coverage = " · ".join(text(label) + ": " + _literal(coverage.get(key)) for key, label in
                                 (("missing_targets", "Missing target captures"), ("ambiguous_targets", "Ambiguous wait targets"),
                                  ("missing_timings", "Missing wait timing"), ("dropped_facts", "Dropped wait evidence"),
                                  ("copied_excluded", "Copied steps excluded"), ("unknown_outcomes", "Unknown wait outcomes"),
                                  ("duplicate_observations", "Duplicate observations"), ("preview_omissions", "Preview omissions")))
    findings = "<ul>" + "".join("<li>" + _label(row.get("code")) + " · " + _literal(row.get("count")) + " · "
                               + _refs(row.get("source_refs"), total, epoch) + "</li>" for row in _rows(data.get("findings"), 20)) + "</ul>"
    attached = bool(_map(data.get("timing_capture")))
    capture_html = _timing_capture(data.get("timing_capture"), total, epoch)
    qualified_html = _qualification(data, total, epoch)
    body = ("<p>" + text("A recorded wait request or receipt interval does not establish blocked time.") + "</p>"
            + capture_html + (qualified_html + "<h4>" + text("Native wait observations") + "</h4>" if attached else "")
            + "<div class='wa-stats'>" + stats + "</div><p>"
            + text("Loaded recording completeness unknown" if attached else "Capture completeness unknown") + "</p>" + partial_note
            + _table("Reported wait categories", ["Quantity", "Value and evidence"], category_rows)
            + "<p>" + text("Wait categories can overlap. Each total sums durations within one category.") + "</p>"
            + (qualified_html if not attached else "")
            + "<p role='status'>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=_count(window.get("total")) or 0) + "</p>"
            + _table("Wait observations", ["Wait kind", "Requested targets", "Observed return", "Recorded duration", "Blocked time", "Workflow position"], rows)
            + "<details><summary>" + text("Wait coverage") + "</summary><p>" + detail_coverage + "</p><p>"
            + text("Whole-recording coverage is unchanged by paging or focus.") + "</p></details>" + findings)
    return STYLE + "<section class='wait-accounting'>" + body + "</section>"


def build_wait_accounting_outputs(run: Any, *, focus_position: int | None = None, offset: int = 0,
                                   limit: int = 100, epoch: str = "") -> dict[str, Any]:
    """Read the bounded public wait view and return coordinate-only UI state."""
    empty = {"epoch": epoch, "offset": 0, "previous_offset": None, "next_offset": None,
             "focus_position": None, "loaded": False}
    if run is None or not getattr(run, "steps", None):
        return {"wait_accounting_html": wait_accounting_status("No trajectory loaded."), "navigation_state": empty}
    data = run.view("wait_accounting", focus_position=focus_position, offset=offset, limit=limit).data
    window = _map(data.get("window"))
    current, returned = _count(window.get("offset")) or 0, min(_count(window.get("returned")) or 0, MAX_ROWS)
    next_offset = (_count(window.get("next_offset")) if "next_offset" in window else
                   current + returned if window.get("has_more") is True and returned else None)
    state = {"epoch": epoch, "offset": current, "previous_offset": max(0, current - limit) if current else None,
             "next_offset": next_offset,
             "focus_position": window.get("focus_position"), "loaded": True}
    return {"wait_accounting_html": render_wait_accounting(data, epoch=epoch), "navigation_state": state}
