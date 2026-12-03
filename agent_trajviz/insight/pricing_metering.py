"""Exact, bounded flat-token arithmetic for already matched local terms.

This module neither chooses terms nor establishes a provider/model identity.
Only observed or derived source quantities enter multiplication. An explicit
zero rate can establish a zero amount without establishing a token quantity.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import (
    Context, Decimal, DecimalException, DivisionByZero, FloatOperation,
    Inexact, InvalidOperation, Overflow, Rounded, localcontext,
)
import math
import re
from typing import Any, Literal, TypedDict

MAX_COUNT_DIGITS = 128
MAX_COUNT = 10**MAX_COUNT_DIGITS - 1
MAX_SAFE_FLOAT_INTEGER = 2**53 - 1
MAX_RATE_INTEGRAL_DIGITS = 24
MAX_RATE_FRACTIONAL_DIGITS = 18
DECIMAL_PRECISION = 200
_RATE = re.compile(r"(?:0|[1-9][0-9]{0,23})(?:\.[0-9]{1,18})?\Z")
_INPUT_MODES = frozenset(("uniform", "includes_cache", "excludes_cache", "includes_cache_read"))
_OUTPUT_MODES = frozenset(("uniform", "includes_reasoning", "excludes_reasoning"))
_STATES = frozenset(("observed", "derived", "estimated", "partial", "unavailable", "unknown"))
_USABLE_STATES = frozenset(("observed", "derived"))


class MeteringError(ValueError):
    """A malformed helper contract, without echoing supplied values."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid pricing metering input.")


class MeteringComponent(TypedDict):
    name: str
    quantity: int | None
    quantity_status: str
    rate_per_million: str | None
    amount: str | None
    status: Literal["priced", "zero_rate", "unpriced", "invalid"]
    source_fields: list[str]
    reason_codes: list[str]


class MeteringCoverage(TypedDict):
    components: int
    priced_components: int
    known_quantities: int
    missing_quantities: int
    estimated_quantities: int
    invalid_components: int
    missing_rates: int
    zero_rate_without_quantity: int


class MeteringResult(TypedDict):
    complete_amount: str | None
    known_subtotal: str | None
    status: Literal["complete", "partial", "unavailable"]
    is_lower_bound: bool
    components: list[MeteringComponent]
    reason_codes: list[str]
    coverage: MeteringCoverage


@dataclass(frozen=True)
class _Quantity:
    value: int | None
    status: str
    fields: tuple[str, ...]
    reasons: tuple[str, ...] = ()


def _decimal_text(value: Decimal) -> str:
    if value == 0:
        return "0"
    rendered = format(value, "f")
    return rendered.rstrip("0").rstrip(".") if "." in rendered else rendered


def _source_quantity(field: str, counts: Mapping[str, Any], statuses: Mapping[str, Any]) -> _Quantity:
    raw, status = counts.get(field), statuses.get(field, "unknown")
    reasons = []
    if not isinstance(status, str) or status not in _STATES:
        return _Quantity(None, "invalid", (field,), ("invalid_field_status",))
    number: int | None = None
    if raw is None:
        reasons.append("quantity_not_recorded")
    elif type(raw) is int:
        if raw < 0:
            return _Quantity(None, "invalid", (field,), ("invalid_count",))
        if raw > MAX_COUNT:
            return _Quantity(None, "invalid", (field,), ("count_limit_exceeded",))
        number = raw
    elif type(raw) is float:
        if not math.isfinite(raw) or raw < 0 or not raw.is_integer():
            return _Quantity(None, "invalid", (field,), ("invalid_count",))
        if raw > MAX_SAFE_FLOAT_INTEGER:
            return _Quantity(None, "invalid", (field,), ("unsafe_float_count",))
        number = int(raw)
    else:
        return _Quantity(None, "invalid", (field,), ("invalid_count",))
    if status not in _USABLE_STATES:
        reasons.append("estimated_quantity_excluded" if status == "estimated" else "quantity_evidence_" + status)
        number = None
    elif number is None:
        status = "unavailable"
    return _Quantity(number, status, (field,), tuple(reasons))


def _subtract(parent: _Quantity, *children: _Quantity) -> _Quantity:
    sources = (parent, *children)
    fields = tuple(dict.fromkeys(field for source in sources for field in source.fields))
    reasons = tuple(sorted({reason for source in sources for reason in source.reasons}))
    if any(source.status == "invalid" for source in sources):
        return _Quantity(None, "invalid", fields, reasons)
    if all(source.value is not None for source in sources):
        # The caller invalidates a contradictory inclusive group before any
        # component can reach multiplication.
        values = [source.value for source in sources if source.value is not None]
        result = values[0] - sum(values[1:])
        return _Quantity(result, "derived", fields, reasons)
    state = next((state for state in ("estimated", "partial", "unavailable", "unknown")
                  if any(source.status == state for source in sources)), "unknown")
    return _Quantity(None, state, fields, reasons)


def _invalidate(quantities: list[tuple[str, _Quantity]], reason: str) -> list[tuple[str, _Quantity]]:
    fields = tuple(dict.fromkeys(field for _, quantity in quantities for field in quantity.fields))
    return [(name, _Quantity(None, "invalid", fields, tuple(sorted({*quantity.reasons, reason}))))
            for name, quantity in quantities]


def _layout(metering: Mapping[str, Any], counts: Mapping[str, Any], statuses: Mapping[str, Any]) -> list[tuple[str, _Quantity]]:
    input_mode, output_mode = metering.get("input"), metering.get("output")
    if (len(metering) != 2 or set(metering) != {"input", "output"} or not isinstance(input_mode, str) or input_mode not in _INPUT_MODES
            or not isinstance(output_mode, str) or output_mode not in _OUTPUT_MODES):
        raise MeteringError("invalid_metering")
    inp, out = _source_quantity("input", counts, statuses), _source_quantity("output", counts, statuses)
    if input_mode == "uniform":
        inputs = [("input", inp)]
    else:
        # includes_cache_read declares an input that includes cache reads, from
        # a source without a cache-write meter: writes are neither subtracted
        # nor priced, so any the input contains are priced as fresh input.
        cache = [("cache_read", _source_quantity("cache_read", counts, statuses))]
        if input_mode != "includes_cache_read":
            cache.append(("cache_write", _source_quantity("cache_write", counts, statuses)))
        parts = [quantity for _, quantity in cache]
        inclusive = input_mode != "excludes_cache"
        inputs = [("fresh_input", _subtract(inp, *parts) if inclusive else inp), *cache]
        # Known nonnegative children can already exceed their parent even if
        # another child is absent. Padding and estimates are never compared.
        if inclusive and inp.value is not None and sum(
            part.value for part in parts if part.value is not None
        ) > inp.value:
            inputs = _invalidate(inputs, "cache_components_exceed_input")
    if output_mode == "uniform":
        outputs = [("output", out)]
    else:
        reasoning = _source_quantity("reasoning", counts, statuses)
        plain = _subtract(out, reasoning) if output_mode == "includes_reasoning" else out
        outputs = [("output", plain), ("reasoning", reasoning)]
        if (output_mode == "includes_reasoning" and out.value is not None
                and reasoning.value is not None and reasoning.value > out.value):
            outputs = _invalidate(outputs, "reasoning_exceeds_output")
    return inputs + outputs


def meter_tokens(
    *, metering: Mapping[str, str], rates_per_million: Mapping[str, str],
    counts: Mapping[str, Any], field_statuses: Mapping[str, str],
) -> MeteringResult:
    """Price required source meters under already validated, matched terms.

    Counts use flat canonical names. Uniform modes price their aggregate
    input/output counter. Split modes price fresh_input/cache_read/cache_write
    or output/reasoning; inclusive source meters are subtracted exactly.
    includes_cache_read is for sources without a cache-write meter: it prices
    fresh_input (input minus cache_read) and cache_read only.
    Unused counters (including total) do not establish billing constraints.

    Amounts are exact plain decimal strings per one million tokens. Missing
    rate is distinct from zero. Unknown valid quantities may cost zero under
    an explicit zero rate, while their coverage remains unknown. Invalid or
    contradictory required quantities cannot be priced even at zero rate.
    """
    if not isinstance(metering, Mapping):
        raise MeteringError("invalid_metering")
    if not isinstance(counts, Mapping) or not isinstance(field_statuses, Mapping):
        raise MeteringError("invalid_counts")
    quantities = _layout(metering, counts, field_statuses)
    allowed = {name for name, _ in quantities}
    if (not isinstance(rates_per_million, Mapping) or len(rates_per_million) > len(allowed)
            or any(not isinstance(key, str) or key not in allowed for key in rates_per_million)):
        raise MeteringError("invalid_rates")
    rates: dict[str, Decimal] = {}
    for name, raw in rates_per_million.items():
        if not isinstance(raw, str) or len(raw) > 43 or _RATE.fullmatch(raw) is None:
            raise MeteringError("invalid_rate")
        rates[name] = Decimal(raw)
    components: list[MeteringComponent] = []
    amounts: list[Decimal] = []
    context = Context(prec=DECIMAL_PRECISION, traps=[Inexact, Rounded, Overflow, InvalidOperation, DivisionByZero, FloatOperation])
    with localcontext(context):
        for name, quantity in quantities:
            rate = rates.get(name)
            reasons = set(quantity.reasons)
            amount: Decimal | None = None
            state: Literal["priced", "zero_rate", "unpriced", "invalid"] = "unpriced"
            if quantity.status == "invalid":
                state = "invalid"
            elif rate is None:
                reasons.add("rate_not_supplied")
            elif quantity.value is not None:
                try:
                    amount = Decimal(quantity.value) * rate / Decimal(1_000_000)
                    state = "priced"
                except DecimalException:
                    reasons.add("arithmetic_not_exact")
                    state = "invalid"
            elif rate == 0:
                amount = Decimal(0)
                state = "zero_rate"
                reasons.add("zero_rate_without_quantity")
            if amount is not None:
                amounts.append(amount)
            components.append({"name": name, "quantity": quantity.value, "quantity_status": quantity.status,
                "rate_per_million": _decimal_text(rate) if rate is not None else None,
                "amount": _decimal_text(amount) if amount is not None else None,
                "status": state, "source_fields": list(quantity.fields), "reason_codes": sorted(reasons)})
        subtotal = sum(amounts, Decimal(0)) if amounts else None
    complete = len(amounts) == len(components)
    invalid = sum(component["status"] == "invalid" for component in components)
    status: Literal["complete", "partial", "unavailable"] = "complete" if complete else "partial" if amounts else "unavailable"
    known = sum(component["quantity"] is not None for component in components)
    return {"complete_amount": _decimal_text(subtotal) if complete and subtotal is not None else None,
            "known_subtotal": _decimal_text(subtotal) if subtotal is not None else None,
            "status": status, "is_lower_bound": status == "partial" and not invalid,
            "components": components,
            "reason_codes": sorted({reason for component in components for reason in component["reason_codes"]}),
            "coverage": {"components": len(components), "priced_components": len(amounts), "known_quantities": known,
                         "missing_quantities": len(components) - known,
                         "estimated_quantities": sum(component["quantity_status"] == "estimated" for component in components),
                         "invalid_components": invalid,
                         "missing_rates": sum(component["rate_per_million"] is None for component in components),
                         "zero_rate_without_quantity": sum(component["status"] == "zero_rate" for component in components)}}
