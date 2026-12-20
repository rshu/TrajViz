"""Bounded, inert rendering of recorded charges and explicit local pricing.

The core owns accounting and eligibility. This module formats its values and
never loads terms, reads sources, derives currency, or consults AI settings.
"""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Context, Decimal, DecimalException, ROUND_HALF_UP, localcontext
import html
import re
from typing import Any

from ...i18n import attrs, paired_text, text
from ..pricing_terms import PricingTerms

MAX_ROWS = 200
MAX_COMPONENTS = 6
MAX_AMOUNT_CHARS = 2048
_DECIMAL = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_CURRENCY = re.compile(r"[A-Z]{3}\Z")

STYLE = """<style>
.charges{color:#1f2937;font-size:13px;max-width:100%;min-width:0}
.charges *{box-sizing:border-box}.charges p{color:#475569;overflow-wrap:anywhere}
.charges .ch-stats{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.charges .ch-stat{padding:8px 10px;border:1px solid #dbe3ed;border-radius:7px;background:#f8fafc;min-width:0}
.charges .ch-scroll{max-width:100%;overflow:auto;max-height:30rem;border:1px solid #dbe3ed;border-radius:7px;margin:8px 0}
.charges table{border-collapse:collapse;width:100%;font-size:12px}
.charges caption{font-weight:600;text-align:left;padding:8px;color:#1f2937}
.charges td,.charges th{padding:8px 9px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top;overflow-wrap:anywhere}
.charges th{background:#f1f5f9}.charges code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.charges a{color:#1d4ed8;text-decoration:underline}.charges a:focus-visible,.charges summary:focus-visible{outline:3px solid #1d4ed8;outline-offset:2px}
.charges details{margin:8px 0}.charges summary{font-weight:600;cursor:pointer}
.charges dl{margin:4px 0}.charges dt{font-weight:600}.charges dd{margin:0 0 6px;overflow-wrap:anywhere}
#charges-controls{align-items:stretch;gap:8px;min-width:0}#charges-controls>*{max-width:100%;min-width:0}
#charges-controls button{min-height:38px;line-height:1.25;white-space:normal}
#charges-pricing-controls .charges-form-row{align-items:flex-end;gap:8px;min-width:0}
#charges-pricing-controls .charges-form-row>*{min-width:0;max-width:100%}
@media(max-width:600px){#charges-controls{flex-wrap:wrap}.charges td,.charges th{padding:6px}.charges .ch-stat{flex:1 1 42%}}
</style>"""

LABELS = {
    "observed": "Observed", "derived": "Derived", "estimated": "Estimated", "partial": "Partial",
    "unknown": "Unknown", "unavailable": "Unavailable", "complete": "Complete", "missing": "Missing",
    "invalid": "Invalid", "conflict": "Conflict", "not_comparable": "Not comparable", "comparable": "Comparable",
    "task": "Task", "context": "Context", "operation": "Operation", "unassigned": "Unassigned",
    "input": "Source input", "fresh_input": "Derived fresh input", "cache_read": "Cache read",
    "cache_write": "Cache write", "output": "Source output", "reasoning": "Source reasoning",
    "source_explicit": "Source-explicit currency", "native_profile": "Native format currency",
    "decimal_lexeme": "Exact decimal source", "exact_integer": "Exact integer source", "binary_float_import": "Imported binary float",
    "loaded_row": "Loaded row", "document_summary": "Document summary", "whole_session_all_branches": "All session branches",
    "distinct": "Distinct source ownership", "source_exact": "Source-exact identity", "explicit_user_binding": "Explicit user selection",
    "uniform_input": "Uniform input", "includes_cache": "Input includes cache", "excludes_cache": "Input excludes cache",
    "includes_cache_read": "Input includes cache reads; no cache-write meter",
    "uniform_output": "Uniform output", "includes_reasoning": "Output includes reasoning", "excludes_reasoning": "Output excludes reasoning",
    "pricing_terms_not_supplied": "No pricing terms supplied", "identity_unqualified": "Identity needs explicit selection",
    "no_exact_rule": "No exact pricing rule", "outside_pricing_period": "Outside declared pricing period",
    "undated_row": "Recorded date unavailable", "missing_rate": "Required rate missing", "missing_quantity": "Required quantity missing",
    "ineligible_quantity": "Quantity evidence is not eligible", "invalid_quantity": "Conflicting quantities",
    "scope_truncated": "Capture scope is partial", "currency_unknown": "Recorded currency unknown",
    "overlap_unresolved": "Recorded overlap unresolved", "incompatible_scope": "Recorded scope incompatible",
    "currency_mismatch": "Different currencies", "incomplete_coverage": "Incomplete comparison coverage",
    "available": "Available", "included": "Included", "excluded": "Excluded", "reference_only": "Reference only",
    "priced": "Priced", "unpriced": "Unpriced", "zero_rate": "Zero rate", "reconciled": "Reconciled", "mismatch": "Mismatch",
    "source_inherited": "Inherited identity", "adapter_default": "Adapter default identity",
    "recorded_identity": "Source-exact identity", "unmatched": "No exact pricing rule",
    "not_restricted": "No pricing date restriction", "recorded_in_period": "Recorded date within pricing period",
    "recorded_step_time_in_period": "Recorded step time within pricing period",
    "identity_not_source_qualified": "Identity needs explicit selection", "pricing_rule_not_found": "No exact pricing rule",
    "timestamp_not_qualified": "Recorded date unavailable", "outside_terms_period": "Outside declared pricing period",
    "explicit_historical_scenario": "Explicit historical pricing assumption",
    "incomplete_metering": "Required pricing inputs are incomplete", "invalid_metering_source": "Pricing quantities are invalid",
    "recorded_currency_unknown": "Recorded currency unknown", "recorded_amount_unavailable": "Source amount unavailable",
    "recorded_alias_overlap": "Recorded amounts may overlap", "duplicate_recorded_location": "Repeated recorded charge location",
    "recorded_reference_scope": "Reference-only accounting scope", "copied_context_charge": "Historical copied charge excluded",
    "partial_recorded_charge": "Recorded charge is partial", "recorded_includes_children": "Recorded amount may include child work",
    "unsupported_charge_evidence": "Charge evidence is unsupported", "charge_capture_truncated": "Charge capture is partial",
    "modeled_charge_incomplete": "Modeled charge is incomplete", "recorded_charge_coverage_incomplete": "Recorded charge coverage is incomplete",
    "recorded_currency_mismatch": "Different currencies", "recorded_scope_not_comparable": "Recorded scope incompatible",
    "multiple_recorded_currencies": "Multiple recorded currencies", "no_eligible_usage": "No eligible model usage",
    "charge_snapshot_limit": "Recording exceeds the charge inspection limit",
    "recorded_identity_differs_from_rule": "Recorded provider or model differs from the selected rule",
    "invalid_field_status": "Quantity evidence is invalid", "quantity_not_recorded": "Required quantity missing",
    "invalid_count": "Quantity is invalid", "count_limit_exceeded": "Quantity exceeds pricing limit",
    "unsafe_float_count": "Floating-point quantity is not exact", "estimated_quantity_excluded": "Estimated quantity excluded",
    "quantity_evidence_unknown": "Quantity evidence is unknown", "quantity_evidence_partial": "Quantity evidence is partial",
    "quantity_evidence_unavailable": "Quantity evidence is unavailable", "cache_components_exceed_input": "Cache quantities exceed inclusive input",
    "reasoning_exceeds_output": "Reasoning exceeds inclusive output", "rate_not_supplied": "Required rate missing",
    "arithmetic_not_exact": "Exact pricing arithmetic unavailable", "zero_rate_without_quantity": "Zero price with unknown quantity",
}


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any, limit: int = MAX_ROWS) -> list[Mapping[str, Any]]:
    return [item for item in value[:limit] if isinstance(item, Mapping)] if isinstance(value, (list, tuple)) else []


def _count(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _literal(value: Any, maximum: int = 160) -> str:
    if value is None:
        return text("Not recorded")
    if isinstance(value, str):
        raw = value
    elif type(value) is int and value.bit_length() <= 512:
        raw = str(value)
    elif type(value) is bool:
        return text("Yes" if value else "No")
    else:
        return text("Unknown")
    return "<code>" + html.escape(raw[:maximum], quote=True) + ("…" if len(raw) > maximum else "") + "</code>"


def _label(value: Any) -> str:
    return text(LABELS[value]) if isinstance(value, str) and value in LABELS else _literal(value, 96)


def _currency(value: Any) -> str:
    return _literal(value) if isinstance(value, str) and _CURRENCY.fullmatch(value) else text("Currency not recorded")


def _amount(value: Any, *, display_decimals: int = 6, signed: bool = False) -> str:
    """Round display only; retain exact decimals and never render a tiny value as zero."""
    original = value
    negative = signed and isinstance(value, str) and value.startswith("-")
    unsigned = value[1:] if negative else value
    if not isinstance(unsigned, str) or len(unsigned) > MAX_AMOUNT_CHARS or _DECIMAL.fullmatch(unsigned) is None:
        return text("Not recorded")
    digits = display_decimals if type(display_decimals) is int and 0 <= display_decimals <= 8 else 6
    try:
        with localcontext(Context(prec=4096, rounding=ROUND_HALF_UP)):
            amount = Decimal(unsigned)
            quantum = Decimal(1).scaleb(-digits)
            rounded = format(amount.quantize(quantum, rounding=ROUND_HALF_UP), "f")
            if "." in rounded:
                rounded = rounded.rstrip("0").rstrip(".")
            if 0 < amount < quantum:
                shown = ("> −" if negative else "< ") + format(quantum, "f")
            else:
                shown = ("−" if negative and amount else "") + rounded
    except (DecimalException, ValueError, OverflowError):
        return text("Not recorded")
    rendered = "<code>" + html.escape(shown) + "</code>"
    if shown != original:
        rendered += "<details><summary>" + text("Exact amount") + "</summary>" + _literal(original, MAX_AMOUNT_CHARS + 1) + "</details>"
    return rendered


def _refs(value: Any, total: int, epoch: str) -> str:
    seen, links = set(), []
    for ref in _rows(value, 16):
        position = ref.get("step_position")
        if type(position) is int and 0 <= position < total and position not in seen:
            seen.add(position)
            links.append(f'<a class="insight-step-link charges-step-link" href="#tv-position-{position}" '
                         f'data-charges-epoch="{html.escape(epoch, quote=True)}" '
                         + attrs("Open Workflow position {position}", attribute="aria-label", position=position)
                         + f">#{position}</a>")
        if len(links) == 4:
            break
    return " · ".join(links) if links else text("Not linked")


def _table(title: str, headers: list[str | tuple[str, str]], rows: list[list[str]]) -> str:
    if not rows:
        return "<p>" + text("No recorded entries in this window.") + "</p>"
    rendered_headers = "".join(
        "<th scope='col'>" + (paired_text(*label) if isinstance(label, tuple) else text(label)) + "</th>"
        for label in headers
    )
    return ("<div class='ch-scroll' tabindex='0'><table><caption>" + text(title) + "</caption><thead><tr>"
            + rendered_headers + "</tr></thead><tbody>"
            + "".join("<tr>" + "".join("<td>" + cell + "</td>" for cell in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def _reasons(value: Any) -> str:
    values = value[:16] if isinstance(value, (list, tuple)) else []
    return "<ul>" + "".join("<li>" + _label(item) + "</li>" for item in values) + "</ul>" if values else ""


def charges_status(message: str = "Inspect charges to view recorded amounts and local estimates.") -> str:
    """Return localizable authored status text; no recording is inspected."""
    return STYLE + "<section class='charges'><p role='status'>" + text(message) + "</p></section>"


def render_pricing_terms_preview(terms: PricingTerms | None) -> str:
    """Show explicitly loaded immutable terms without applying them."""
    if not isinstance(terms, PricingTerms):
        return charges_status("No pricing terms loaded.")
    fields = [("Pricing ID", terms.pricing_id), ("Pricing version", terms.pricing_version),
              ("Currency", terms.currency), ("Terms SHA-256", terms.sha256)]
    summary = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(value, 512) + "</dd>" for label, value in fields)
    if terms.effective_period:
        period = (_literal(terms.effective_period.start) if terms.effective_period.start else text("Open start"))
        period += " → " + (_literal(terms.effective_period.end) if terms.effective_period.end else text("Open end (exclusive)"))
    else:
        period = text("No historical validity period declared.")
    rule_rows = []
    for rule in terms.rules[:MAX_ROWS]:
        mode = _label("uniform_input" if rule.metering["input"] == "uniform" else rule.metering["input"])
        mode += "<br>" + _label("uniform_output" if rule.metering["output"] == "uniform" else rule.metering["output"])
        rates = "<br>".join(_label(key) + ": " + _literal(value, 43) for key, value in rule.rates_per_million.items())
        rule_rows.append([_literal(rule.rule_id), _literal(rule.provider_id, 512), _literal(rule.model_id, 512), mode,
                          rates if rates else text("Unknown")])
    return (STYLE + "<section class='charges'><h4>" + text("Local pricing terms") + "</h4><dl>" + summary
            + "<dt>" + text("Effective period") + "</dt><dd>" + period + "</dd></dl>"
            + _table("Rules", ["Pricing rule", "Provider", "Model", "Metering", "Rate per million tokens"], rule_rows)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(rule_rows), total=len(terms.rules)) + "</p><p>"
            + text("Missing rates remain unknown; an explicit zero is a rate.") + "</p></section>")


def _position_summary(value: Any) -> str:
    values = value[:100] if isinstance(value, (list, tuple)) else []
    # Do not synthesize missing IDs, sort recorded selections, or walk an
    # unbounded input. Adjacent valid positions compact only the visible slice.
    positions = [item for item in values if _count(item) is not None]
    ranges: list[tuple[int, int]] = []
    for position in positions:
        if ranges and position == ranges[-1][1] + 1:
            ranges[-1] = ranges[-1][0], position
        else:
            ranges.append((position, position))
    shown = ", ".join(str(start) if start == end else f"{start}–{end}" for start, end in ranges)
    if isinstance(value, (list, tuple)) and len(value) > 100:
        shown += "…"
    return _literal(shown, 512) if shown else text("Not recorded")


def render_pricing_selections(selections: Any) -> str:
    """Show bounded explicit binding rows without changing source identities."""
    entries = _rows(selections)
    if not entries:
        return charges_status("No rule selections. Exact recorded identities may match the loaded terms.")
    rows = [[_literal(row.get("rule_id")), _position_summary(row.get("positions")),
             text("Explicitly allowed" if row.get("allow_outside_period") is True else "Not allowed")] for row in entries]
    return (STYLE + "<section class='charges'>" + _table("Selected rules", ["Pricing rule", "Positions", "Date override"], rows)
            + "<p>" + text("Showing up to {count} selected positions per rule.", count=100) + "</p></section>")


def _coverage(value: Any, fields: tuple[tuple[str, str], ...]) -> str:
    data = _map(value)
    return " · ".join(text(label) + ": " + _literal(data.get(key)) for key, label in fields)


_MISMATCH_COVERAGE = ("identity_mismatch_rows", LABELS["recorded_identity_differs_from_rule"])
_MODELED_COVERAGE = (("eligible_rows", "Eligible model responses"), ("matched_rows", "Matched rows"),
                     ("complete_rows", "Complete rows"), ("partial_rows", "Partial rows"),
                     ("unpriced_rows", "Unpriced"), ("invalid_rows", "Invalid"), _MISMATCH_COVERAGE)
_DISCOVERY_COVERAGE = (("explicit_binding_rows", "Explicit user selection"),
                       ("automatic_match_rows", "Source-exact identity"),
                       ("needs_binding_rows", "Identity needs explicit selection"), _MISMATCH_COVERAGE)
_RECORDED_COVERAGE = (("eligible_rows", "Eligible model responses"), ("rows_with_recorded_amount", "Rows with recorded amounts"),
                      ("rows_missing_recorded_amount", "Rows without recorded amounts"),
                      ("included_observations", "Included"), ("excluded_observations", "Excluded"),
                      ("reference_observations", "Reference only"))


def _recorded_totals(recorded: Mapping[str, Any], total: int, epoch: str, *, compact: bool = False) -> str:
    if compact:
        amounts = [_amount(row.get("amount_decimal")) + " · " + _currency(row.get("currency"))
                   for row in _rows(recorded.get("known_subtotals"), 16)]
        return ("<br>".join(amounts) if amounts else text("No recorded subtotal")) + "<br>" + _label(recorded.get("status", "unavailable"))
    rows = [[_currency(row.get("currency")), _amount(row.get("amount_decimal")), _literal(row.get("observations")),
             _refs(row.get("source_refs"), total, epoch)] for row in _rows(recorded.get("known_subtotals"), 16)]
    totals = _table("Safe recorded subtotals", ["Currency", "Amount", "Observations", "Workflow position"], rows) if rows else (
        "<p>" + text("No recorded subtotal") + "</p>")
    return _label(recorded.get("status", "unavailable")) + totals


def _observations(recorded: Mapping[str, Any], total: int, epoch: str, *, limit: int = MAX_ROWS) -> str:
    rows = []
    for fact in _rows(recorded.get("observations"), limit):
        evidence = " · ".join(_label(fact.get(key)) for key in ("status", "precision", "currency_basis"))
        details = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(fact.get(key), 128) + "</dd>"
                          for key, label in (("id", "Observation ID"), ("basis", "Basis"), ("overlap_group", "Overlap group")))
        details += "<dt>" + text("Includes child work") + "</dt><dd>" + _literal(fact.get("includes_children")) + "</dd>"
        details += "<dt>" + text("Overlap and ownership") + "</dt><dd>" + _label(fact.get("alias_status")) + "</dd>"
        if fact.get("copied_context") is True:
            details += "<p>" + text("Copied historical observations are not current charges.") + "</p>"
        scope = _map(fact.get("scope_identity"))
        details += "".join("<dt>" + text(label) + "</dt><dd>" + _literal(scope.get(key), 128) + "</dd>"
                           for key, label in (("session_id", "Session ID"), ("trajectory_id", "Trajectory ID"),
                                              ("document_pointer", "Document pointer"), ("message_id", "Message ID")))
        detail_html = "<details><summary>" + text("Charge evidence details") + "</summary><dl>" + details + "</dl>"
        detail_html += _reasons(fact.get("reason_codes")) + "</details>"
        rows.append([_amount(fact.get("amount_decimal")) + "<br>" + _currency(fact.get("currency")),
                     _label(fact.get("accounting_scope")) + "<br>" + _label(fact.get("aggregation_status")),
                     evidence + detail_html, _refs(fact.get("source_refs"), total, epoch)])
    note = ""
    count = _count(recorded.get("observation_count"))
    if recorded.get("observations_truncated") is True or count is not None and count > len(rows):
        note = "<p>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=count) + "</p>"
    return _table("Recorded observations", ["Amount", "Accounting scope", "Evidence", "Workflow position"], rows) + note


def _modeled(value: Mapping[str, Any], *, compact: bool = False) -> str:
    currency = _currency(value.get("currency"))
    entries = [("Complete estimate", value.get("complete_amount")), ("Known component subtotal", value.get("known_subtotal"))]
    body = "<dl>" + "".join("<dt>" + text(label) + "</dt><dd>" + _amount(amount) + " · " + currency + "</dd>"
                               for label, amount in entries) + "</dl>" + _label(value.get("status", "unavailable"))
    if value.get("status") == "partial":
        body += "<p>" + text("Partial modeled subtotal") + "</p>"
    if value.get("is_lower_bound") is True:
        body += "<p>" + text("Nonnegative flat-rate lower bound") + "</p>"
    if not compact:
        body += "<p>" + _coverage(value.get("coverage"), _MODELED_COVERAGE) + "</p>"
    return body + _reasons(value.get("reason_codes"))


def _identity(value: Any) -> str:
    identity = _map(value)
    shown = _literal(identity.get("provider_id"), 128) + " / " + _literal(identity.get("model_id"), 128)
    quality = identity.get("origin_quality")
    if quality is not None:
        shown += "<br>" + _label("source_exact" if quality == "source_explicit" else quality)
    return shown


def _calculations(modeled: Mapping[str, Any], total: int, epoch: str, *, limit: int = 4) -> str:
    calculations = []
    for row in _rows(modeled.get("calculations"), limit):
        result = _map(row.get("result"))
        components = []
        for component in _rows(result.get("components"), MAX_COMPONENTS):
            quantity = _literal(component.get("quantity")) + "<br>" + _label(component.get("quantity_status"))
            components.append([_label(component.get("name")), quantity,
                               _literal(component.get("rate_per_million"), 43), _amount(component.get("amount")),
                               _label(component.get("status")) + _reasons(component.get("reason_codes"))])
        details = ("<dt>" + text("Identity basis") + "</dt><dd>" + _label(row.get("binding_basis")) + "</dd>"
                   + "<dt>" + text("Date basis") + "</dt><dd>" + _label(row.get("period_basis")) + "</dd>"
                   + "<dt>" + text("Recorded identity") + "</dt><dd>" + _identity(row.get("recorded_identity")) + "</dd>"
                   + "<dt>" + text("Selected billing identity") + "</dt><dd>" + _identity(row.get("billing_identity")) + "</dd>")
        calculations.append("<details><summary>" + _literal(row.get("rule_id")) + " · "
                            + _refs(row.get("source_refs"), total, epoch) + "</summary><dl>" + details + "</dl>"
                            + _table("Calculation details", [("Component", "计价分项"), ("Quantity", "用量"),
                                                             "Rate per million tokens", "Amount", "Evidence"], components)
                            + _reasons(result.get("reason_codes")) + "</details>")
    count = _count(modeled.get("calculation_count")) or 0
    if modeled.get("calculations_truncated") is True or count > len(calculations):
        calculations.append("<p>" + text("Showing {shown} of {total} rows.", shown=len(calculations), total=count) + "</p>")
    return "".join(calculations)


def _comparison(value: Any) -> str:
    comparison = _map(value)
    body = _label(comparison.get("status", "not_comparable"))
    if comparison.get("status") == "comparable":
        body += "<dl>" + "".join("<dt>" + text(label) + "</dt><dd>" + _amount(comparison.get(key), signed=key == "difference")
                                 + " · " + _currency(comparison.get("currency")) + "</dd>"
                                 for key, label in (("recorded_amount", "Recorded amounts"), ("modeled_amount", "Local modeled charges"),
                                                    ("difference", "Difference"))) + "</dl>"
    return body + _reasons(comparison.get("reason_codes"))


def _receipt(data: Mapping[str, Any]) -> str:
    terms, bindings, scope = _map(data.get("terms")), _map(data.get("bindings")), _map(data.get("scope"))
    if not terms:
        return "<p>" + text("Pricing terms have not been applied.") + "</p>"
    values = [("Pricing ID", terms.get("pricing_id")), ("Pricing version", terms.get("pricing_version")),
              ("Currency", terms.get("currency")), ("Terms SHA-256", terms.get("terms_sha256")),
              ("Usage snapshot SHA-256", scope.get("usage_snapshot_sha256")),
              ("Binding SHA-256", bindings.get("bindings_sha256"))]
    return ("<details><summary>" + text("Pricing receipt") + "</summary><dl>"
            + "".join("<dt>" + text(label) + "</dt><dd>" + _literal(value, 128) + "</dd>" for label, value in values)
            + "</dl></details>")


def _reconciliation(value: Any) -> str:
    reconciliation = _map(value)
    rows = []
    for key, label in (("task", "Task"), ("context", "Context"), ("operation", "Operation")):
        for entry in _rows(reconciliation.get(key), 16):
            rows.append([text(label), _literal(entry.get("field")), _currency(entry.get("currency")),
                         _amount(entry.get("session_amount")), _amount(entry.get("partitioned_amount")),
                         _amount(entry.get("difference"), signed=True), _label(entry.get("status"))])
    return ("<details><summary>" + text("Accounting reconciliation") + " · " + _label(reconciliation.get("status"))
            + "</summary><p>" + text("Task and context partitions describe the same charges and must not be added together.")
            + "</p>" + _table("Partition checks", ["Partition", "Field", "Currency", "Session", "Partition sum", "Difference", "Status"], rows)
            + "</details>")


def render_pricing_bindings_discovery(data: Mapping[str, Any], *, epoch: str = "") -> str:
    """Show core-provided identity candidates; selectors always use exact positions."""
    scope, discovery = _map(data.get("scope")), _map(data.get("binding_discovery"))
    total = _count(scope.get("total_source_steps")) or 0
    epoch = epoch if isinstance(epoch, str) and len(epoch) <= 128 else ""
    rows = []
    for row in _rows(discovery.get("rows")):
        rows.append([_refs([row.get("source_ref")], total, epoch), _identity(row),
                     _literal(row.get("rule_id")) + "<br>" + _label(row.get("match_basis")),
                     _literal(row.get("timestamp")) + _reasons(row.get("reason_codes"))])
    return (STYLE + "<section class='charges'><details><summary>" + text("Eligible model responses") + " · "
            + _literal(discovery.get("eligible_rows")) + "</summary><p>"
            + _coverage(discovery, _DISCOVERY_COVERAGE) + "</p>"
            + _table("Recorded identity", ["Workflow position", "Provider / model", "Pricing rule", "Date and evidence"], rows)
            + "<p>" + text("Showing {shown} of {total} rows.", shown=len(rows), total=_count(discovery.get("eligible_rows")) or 0)
            + "</p></details></section>")


def render_charges(data: Mapping[str, Any], *, epoch: str = "") -> str:
    """Render only core-owned monetary values, coverage, receipts and references."""
    if not isinstance(data, Mapping):
        raise ValueError("Invalid charges data.")
    scope, window = _map(data.get("scope")), _map(data.get("window"))
    total = _count(scope.get("total_source_steps")) or 0
    epoch = epoch if isinstance(epoch, str) and len(epoch) <= 128 else ""
    recorded, modeled = _map(data.get("recorded")), _map(data.get("modeled"))
    stats = "".join("<div class='ch-stat'>" + text(label) + ": " + _literal(scope.get(key)) + "</div>"
                    for key, label in (("total_source_steps", "Recorded steps"), ("eligible_usage_rows", "Eligible model responses"),
                                       ("copied_steps_excluded", "Copied steps excluded")))
    partial_scope = "<p>" + text("Capture scope is partial") + "</p>" if scope.get("index_complete") is False else ""
    group_rows = []
    for row in _rows(data.get("rows")):
        source = _refs([_map(row.get("source_ref")), *_rows(row.get("source_refs"), 16)], total, epoch)
        own_recorded, own_modeled = _map(row.get("recorded")), _map(row.get("modeled"))
        own_amount = _recorded_totals(own_recorded, total, epoch, compact=True)
        own_amount += "<br>" + text("Observations") + ": " + _literal(own_recorded.get("observation_count"))
        own_model = _modeled(own_modeled, compact=True)
        if _rows(own_modeled.get("calculations"), 1):
            own_model += "<details><summary>" + text("Calculation details") + "</summary>"
            own_model += _calculations(own_modeled, total, epoch, limit=1) + "</details>"
        caption = _literal(row.get("label") or row.get("id")) + "<br>" + _label(row.get("group"))
        group_rows.append([caption, own_amount, own_model, _comparison(row.get("comparison")), source])
    findings = "<ul>" + "".join("<li>" + _label(row.get("code")) + " · " + _literal(row.get("count")) + " · "
                               + _refs(row.get("source_refs"), total, epoch) + "</li>" for row in _rows(data.get("findings"), 20)) + "</ul>"
    body = ("<p>" + text("Recorded amounts come from the session. Estimates use the selected rates and recorded token counts.") + "</p>"
            + "<div class='ch-stats'>" + stats + "</div><p>" + text("Capture completeness unknown") + "</p>" + partial_scope
            + "<h4>" + text("Recorded amounts") + "</h4>" + _recorded_totals(recorded, total, epoch)
            + "<p>" + _coverage(recorded.get("coverage"), _RECORDED_COVERAGE) + "</p>" + _reasons(recorded.get("reason_codes"))
            + "<h4>" + text("Local modeled charges") + "</h4>" + _modeled(modeled)
            + _receipt(data) + "<details><summary>" + text("Recorded versus modeled") + "</summary>"
            + "<p>" + text("Amounts are compared only when currency and accounting scope are compatible.") + "</p>"
            + _comparison(data.get("comparison")) + "</details>" + _reconciliation(data.get("reconciliation"))
            + "<p role='status'>" + text("Showing {shown} of {total} rows.", shown=len(group_rows), total=_count(window.get("total")) or 0)
            + " · " + _label(window.get("group_by")) + "</p>"
            + _table("Charges by recorded group", ["Record", "Recorded amounts", "Local modeled charges", "Comparison", "Workflow position"], group_rows)
            + "<details><summary>" + text("Recorded observations") + "</summary>" + _observations(recorded, total, epoch) + "</details>"
            + "<details><summary>" + text("Calculation details") + "</summary>" + _calculations(modeled, total, epoch) + "</details>" + findings)
    return STYLE + "<section class='charges'>" + body + "</section>"
