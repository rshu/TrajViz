"""Bounded presentation of saved usage and latency evidence, with exact refs."""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import html
import math
from typing import Any

from ...i18n import attrs, text

MAX_ROWS = 200

LABELS = {
    "task": "Task", "context": "Context", "operation": "Operation", "unassigned": "Unassigned",
    "observed": "Observed", "derived": "Derived", "estimated": "Estimated", "partial": "Partial",
    "unknown": "Unknown", "unavailable": "Unavailable", "missing": "Missing", "reported": "Reported",
    "reconciled": "Reconciled", "mismatch": "Mismatch", "not_recorded": "Not recorded",
    "execution": "Execution interval", "permission_wait": "Permission wait", "instant": "Timestamp observation",
    "inclusive_envelope": "Inclusive envelope", "receipt_envelope": "Receipt envelope",
    "tokens": "Recorded tokens", "cached_input": "Recorded cached input", "observed_steps": "Known usage rows",
    "partial_steps": "Partial usage rows", "missing_steps": "Missing usage rows",
    "input": "Source input", "output": "Source output", "reasoning": "Source reasoning",
    "cache_read": "Cache read", "cache_write": "Cache write", "fresh_input": "Derived fresh input",
    "unclassified": "Unclassified tokens", "basis": "Basis", "status": "Evidence status",
    "cached_input_observed": "Rows with recorded cached input", "total": "Source total",
    "known_tokens": "Captured token subtotal", "complete_tokens": "Complete token totals",
    "partial_lower_bound": "Partial token lower bound", "estimates": "Estimated tokens",
    "recorded_timestamp_span": "Recorded timestamp span", "model_operation_duration": "Model operation durations",
    "tool_operation_duration": "Tool operation durations", "tool_execution_duration": "Tool execution durations",
    "permission_wait_duration": "Permission wait durations", "delegation_envelope_duration": "Delegation envelopes",
    "generation_residual": "Derived generation residual", "output_rate": "Recorded output rate",
    "not_applicable": "Not applicable", "not_qualified": "Not qualified", "complete": "Complete",
    "session_duration": "Session duration",
    "step": "Step", "tool_call": "Tool call", "span": "Recorded span",
    "missing_operation_timing": "Some operation timing is missing",
    "incomplete_usage": "Some usage is missing or partial",
    "overlapping_timing_categories": "Recorded timing categories overlap",
    "timing_index_truncated": "Timing index is partial",
    "usage_reconciliation_mismatch": "Usage partitions do not reconcile",
}

USAGE_FIELDS = ("known_tokens", "complete_tokens", "partial_lower_bound", "cached_input", "estimates")
LATENCY_FIELDS = ("session_duration", "recorded_timestamp_span", "model_operation_duration", "tool_operation_duration",
                  "tool_execution_duration", "permission_wait_duration", "delegation_envelope_duration",
                  "generation_residual", "output_rate")
TOKEN_FIELDS = ("input", "cached_input", "cache_write", "output", "reasoning", "fresh_input", "unclassified")
LEDGER_LABELS = {"tokens": "Captured token subtotal", "observed": "Complete usage rows", "partial": "Partial usage rows",
                 "missing": "Missing usage rows", "cached_input": "Recorded cached input",
                 "cached_input_observed": "Rows with recorded cached input"}

STYLE = """<style>
.usage-latency{color:#1f2937;font-size:13px;max-width:100%;min-width:0}
.usage-latency *{box-sizing:border-box}.usage-latency p{color:#475569;overflow-wrap:anywhere}
.usage-latency .ul-stats{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.usage-latency .ul-stat{padding:8px 10px;border:1px solid #dbe3ed;border-radius:7px;background:#f8fafc}
.usage-latency .ul-scroll{max-width:100%;overflow:auto;max-height:30rem;border:1px solid #dbe3ed;border-radius:7px;margin:8px 0}
.usage-latency table{border-collapse:collapse;width:100%;font-size:12px}.usage-latency caption{font-weight:600;text-align:left;padding:8px;color:#1f2937}
.usage-latency td,.usage-latency th{padding:8px 9px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.usage-latency th{background:#f1f5f9}.usage-latency a{color:#1d4ed8;text-decoration:underline}
.usage-latency a:focus-visible{outline:3px solid #1d4ed8;outline-offset:2px}.usage-latency code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.usage-latency details{margin:8px 0}.usage-latency summary{font-weight:600;cursor:pointer}.usage-latency dl{margin:4px 0}.usage-latency dt{font-weight:600}.usage-latency dd{margin:0 0 6px}
#usage-latency-controls{align-items:flex-end;gap:8px;min-width:0}#usage-latency-controls>*{max-width:100%;min-width:0}
#usage-latency-controls button{min-height:38px;line-height:1.25;white-space:nowrap}
@media(max-width:600px){#usage-latency-controls{flex-wrap:wrap}.usage-latency th,.usage-latency td{padding:6px}.usage-latency .ul-stat{flex:1 1 42%}}
</style>"""


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any, limit: int = MAX_ROWS) -> list[Mapping[str, Any]]:
    return [row for row in value[:limit] if isinstance(row, Mapping)] if isinstance(value, (list, tuple)) else []


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 and value.bit_length() <= 256 else None


def _literal(value: Any, maximum: int = 160) -> str:
    if value is None:
        return text("Not recorded")
    if type(value) is int:
        raw = f"{value:,}" if value.bit_length() <= 256 else None
    elif type(value) is float:
        raw = f"{value:,.3f}".rstrip("0").rstrip(".") if math.isfinite(value) else None
    elif isinstance(value, str):
        raw = value
    else:
        raw = None
    if raw is None:
        return text("Unknown")
    return "<code>" + html.escape(raw[:maximum], quote=True) + ("…" if len(raw) > maximum else "") + "</code>"


def _label(value: Any) -> str:
    return text(LABELS[value]) if isinstance(value, str) and value in LABELS else _literal(value, 96)


def _duration_ns(value: Any) -> str:
    count = _count(value)
    if count is None:
        return text("Not recorded")
    for divisor, unit in ((1_000_000_000, "s"), (1_000_000, "ms"), (1_000, "µs")):
        if count >= divisor:
            rendered = format(Decimal(count) / Decimal(divisor), ".3f").rstrip("0").rstrip(".")
            return "<code>" + rendered + " " + unit + "</code>"
    return f"<code>{count} ns</code>"


def _source(ref: Any, total: int, epoch: str) -> str:
    position = _map(ref).get("step_position")
    if type(position) is not int or not 0 <= position < total:
        return text("Not linked")
    return (f'<a class="insight-step-link usage-latency-step-link" href="#tv-position-{position}" '
            f'data-usage-latency-epoch="{html.escape(epoch, quote=True)}" '
            + attrs("Open Workflow position {position}", attribute="aria-label", position=position)
            + f">#{position}</a>")


def _refs(value: Any, total: int, epoch: str) -> str:
    positions, links = set(), []
    for ref in _rows(value, 16):
        position = ref.get("step_position")
        if type(position) is int and 0 <= position < total and position not in positions:
            positions.add(position)
            links.append(_source(ref, total, epoch))
        if len(links) == 4:
            break
    return " · ".join(links) if links else text("Not linked")


def _table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "<p>" + text("No recorded entries in this window.") + "</p>"
    return ("<div class='ul-scroll' tabindex='0'><table><caption>" + text(title) + "</caption><thead><tr>"
            + "".join("<th scope='col'>" + text(header) + "</th>" for header in headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + item + "</td>" for item in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def usage_latency_status(message: str = "Select Inspect usage and latency to view the loaded recording.") -> str:
    return STYLE + "<section class='usage-latency'><p role='status'>" + text(message) + "</p></section>"


def _value(quantity: Mapping[str, Any]) -> str:
    value, unit = quantity.get("value"), quantity.get("unit")
    valid = type(value) in {int, float}
    if valid:
        try:
            valid = math.isfinite(value) and value >= 0
        except OverflowError:
            valid = False
    if not valid:
        return text("Not recorded")
    if unit == "ns":
        return _duration_ns(value)
    if unit == "tokens":
        return _literal(value)
    if unit == "tokens/s":
        return _literal(value) + " " + text("tokens/s")
    return text("Unknown")


def _quantity(value: Any, total: int, epoch: str, *, compact: bool = False) -> str:
    quantity = _map(value)
    shown = _value(quantity) + " · " + _label(quantity.get("status", "unknown"))
    if compact:
        return shown
    population = _map(quantity.get("population"))
    coverage = " · ".join(text(label) + ": " + _literal(population.get(key))
                           for key, label in (("known", "Known"), ("eligible", "Eligible"), ("missing", "Missing"),
                                              ("estimated", "Estimated"), ("invalid", "Invalid")))
    detail = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(quantity.get(key)) + "</dd>"
                     for key, label in (("basis", "Basis"), ("additive_scope", "Additive scope")))
    rate = ""
    if quantity.get("unit") == "tokens/s":
        rate = "<dt>" + text("Rate numerator (output tokens)") + "</dt><dd>" + _literal(quantity.get("numerator")) + "</dd><dt>" + text("Rate denominator (seconds)") + "</dt><dd>" + _literal(quantity.get("denominator")) + "</dd>"
    return ("<details><summary>" + shown + "</summary><dl>" + detail + "<dt>" + text("Coverage") + "</dt><dd>" + coverage
            + "</dd><dt>" + text("Clock comparability") + "</dt><dd>" + _label(quantity.get("clock_comparability"))
            + "</dd>" + rate + "<dt>" + text("Source") + "</dt><dd>" + _refs(quantity.get("source_refs"), total, epoch) + "</dd></dl></details>")


def _usage_rows(usage: Mapping[str, Any], total: int, epoch: str) -> list[list[str]]:
    return [[_label(key), _quantity(usage.get(key), total, epoch)] for key in USAGE_FIELDS]


def _timing_quantity(key: str, value: Any, total: int, epoch: str) -> str:
    quantity = _quantity(value, total, epoch)
    if key == "session_duration":
        quantity += "<p>" + text("Basis") + ": " + _literal(_map(value).get("basis")) + "</p>"
    return quantity


def _timing_rows(latency: Mapping[str, Any], total: int, epoch: str) -> list[list[str]]:
    return [[_label(key), _timing_quantity(key, latency.get(key), total, epoch)] for key in LATENCY_FIELDS]


def _row_quantity(value: Any) -> str:
    quantity = _map(value)
    return (_value(quantity) + " · " + _label(quantity.get("status", "unknown"))
            + "<br>" + _literal(quantity.get("basis"), 96))


def _breakdown(usage: Mapping[str, Any]) -> str:
    breakdown = _map(usage.get("breakdown"))
    rows = []
    for key in TOKEN_FIELDS:
        entry = _map(breakdown.get(key))
        if not entry:
            continue
        coverage = " · ".join(text(label) + ": " + _literal(entry.get(name)) for name, label in
                              (("observed", "Observed"), ("derived", "Derived"), ("missing", "Missing")))
        rows.append([_label(key), _literal(entry.get("tokens")), coverage, _literal(entry.get("basis"))])
    fields = _map(usage.get("field_coverage"))
    field_rows = [[_label(key), *[_literal(_map(fields.get(key)).get(state))
                    for state in ("observed", "derived", "estimated", "partial", "unavailable", "unknown", "invalid")]]
                  for key in ("total", "input", "output", "reasoning", "cache_read", "cache_write") if key in fields]
    return ("<details><summary>" + text("Source counters and coverage") + "</summary><p>"
            + text("Cache and reasoning counts can already be included in other token counters.") + "</p>"
            + _table("Source token counters", ["Field", "Tokens", "Coverage", "Basis"], rows)
            + _table("Field evidence coverage", ["Field", "Observed", "Derived", "Estimated", "Partial", "Unavailable", "Unknown", "Invalid"], field_rows) + "</details>")


def _reconciliation(value: Mapping[str, Any]) -> str:
    rows = []
    for axis, label in (("task_fields", "Task"), ("context_fields", "Context")):
        for field in _rows(value.get(axis), 12):
            field_name = field.get("field")
            rows.append([text(label), text(LEDGER_LABELS[field_name]) if isinstance(field_name, str) and field_name in LEDGER_LABELS else _label(field_name), _literal(field.get("session")),
                         _literal(field.get("partitioned")), _literal(field.get("difference")), _label(field.get("status"))])
    return ("<details><summary>" + text("Accounting reconciliation") + " · " + _label(value.get("status"))
            + "</summary><p>" + text("Tasks plus unassigned usage reconcile to the session. Contexts group the same usage independently.")
            + "</p>" + _table("Partition checks", ["Partition", "Field", "Session", "Partition sum", "Difference", "Status"], rows) + "</details>")


def render_usage_latency(data: Mapping[str, Any], *, epoch: str = "") -> str:
    """Render core-owned quantities directly, without recomputing accounting."""
    if not isinstance(data, Mapping):
        raise ValueError("Invalid usage and latency data.")
    scope, window = _map(data.get("scope")), _map(data.get("window"))
    total = _count(scope.get("total_source_steps")) or 0
    epoch = epoch if isinstance(epoch, str) and len(epoch) <= 128 else ""
    usage, latency = _map(data.get("usage")), _map(data.get("latency"))
    stats = "".join("<div class='ul-stat'>" + text(label) + ": " + _literal(scope.get(key)) + "</div>"
                    for key, label in (("total_source_steps", "Recorded steps"), ("usage_rows", "Eligible usage rows"),
                                       ("copied_steps_excluded", "Copied steps excluded"), ("deterministic_steps_excluded", "Deterministic steps excluded")))
    indexed = _count(scope.get("indexed_steps"))
    index_note = ("<p>" + text("Timing index covers {indexed} of {total} recorded steps. Usage covers the complete loaded recording.",
                              indexed=indexed, total=total) + "</p>") if indexed is not None else ""
    if scope.get("complete_index") is False:
        index_note += "<p>" + text("Timing coverage is partial.") + "</p>"
    row_html = []
    for row in _rows(data.get("rows")):
        own_usage, own_latency = _map(row.get("usage")), _map(row.get("latency"))
        caption = _literal(row.get("label") or row.get("id")) + "<br>" + _label(row.get("group")) + " · " + _literal(row.get("id"), 96)
        if row.get("operation_kind") is not None:
            caption += " · " + _label(row.get("operation_kind"))
        if row.get("participates_in_runtime") is False:
            caption += "<br>" + text("Copied or structural evidence")
        recorded_timing = [[_label(key), _quantity(own_latency.get(key), total, epoch, compact=True),
                            _literal(_map(own_latency.get(key)).get("basis"), 96)] for key in LATENCY_FIELDS
                           if _map(own_latency.get(key)).get("value") is not None]
        timing = ("<details><summary>" + text("Timing quantities") + "</summary>" + _table(
            "Recorded timing for this row", ["Quantity", "Value and evidence", "Basis"], recorded_timing) + "</details>") if recorded_timing else text("Not recorded")
        coverage = _map(row.get("coverage"))
        covered = " · ".join(text(label) + ": " + _literal(coverage.get(key)) for key, label in
                              (("source_steps", "Source rows"), ("eligible_usage_rows", "Eligible usage rows")))
        refs = [_map(row.get("source_ref")), *_rows(row.get("source_refs"), 16)]
        source = _refs(refs, total, epoch)
        row_html.append([caption, _row_quantity(own_usage.get("known_tokens")),
                         _row_quantity(own_usage.get("cached_input")), timing, covered, source])
    findings = "<ul>" + "".join("<li>" + _label(row.get("code")) + " · " + _literal(row.get("count")) + " · "
                + _refs(row.get("source_refs"), total, epoch) + "</li>" for row in _rows(data.get("findings"), 20)) + "</ul>"
    body = ("<div class='ul-stats'>" + stats + "</div><p>" + text("Capture completeness unknown") + "</p>" + index_note
            + _table("Recorded usage", ["Quantity", "Value and evidence"], _usage_rows(usage, total, epoch))
            + "<p>" + text("Captured subtotals can be lower bounds when usage is incomplete. Estimates are shown separately.") + "</p>"
            + _reconciliation(_map(data.get("reconciliation"))) + _breakdown(usage)
            + _table("Recorded latency", ["Quantity", "Value and evidence"], _timing_rows(latency, total, epoch))
            + "<p>" + text("Timing categories can measure the same interval more than once.") + " "
            + text("Comparable clocks and parallel work require separate evidence.") + "</p>"
            + "<p>" + text("Output rates divide recorded output tokens by elapsed time for the same operations.") + "</p>"
            + "<p role='status'>" + text("Showing {shown} of {total} rows.", shown=len(row_html),
                    total=_count(window.get("total")) or 0) + " · " + _label(window.get("group_by")) + "</p>"
            + _table("Usage and latency by recorded group", ["Record", "Token subtotal", "Cached input", "Timing", "Coverage", "Workflow position"], row_html)
            + findings)
    return STYLE + "<section class='usage-latency'>" + body + "</section>"


def build_usage_latency_outputs(run: Any, *, group_by: str = "task", offset: int = 0,
                                limit: int = 100, epoch: str = "") -> dict[str, Any]:
    """Project the bounded public ledger view; source and provider I/O are absent."""
    empty = {"epoch": epoch, "group_by": group_by, "offset": 0, "previous_offset": None,
             "next_offset": None, "loaded": False}
    if run is None or not getattr(run, "steps", None):
        return {"usage_latency_html": usage_latency_status("No trajectory loaded."), "navigation_state": empty}
    data = run.view("usage_latency", group_by=group_by, offset=offset, limit=limit).data
    window = _map(data.get("window"))
    current, count = _count(window.get("offset")) or 0, min(_count(window.get("returned")) or 0, MAX_ROWS)
    state = {"epoch": epoch, "group_by": window.get("group_by"), "offset": current,
             "previous_offset": max(0, current-limit) if current else None,
             "next_offset": current+count if window.get("has_more") is True and count else None, "loaded": True}
    return {"usage_latency_html": render_usage_latency(data, epoch=epoch), "navigation_state": state}
