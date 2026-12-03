"""Flat local terms price only the declared meters, with exact Decimal math."""
from __future__ import annotations

import copy
from decimal import Decimal, Inexact, ROUND_DOWN, Rounded, getcontext, localcontext
import json
import socket
import subprocess
from types import MappingProxyType
import urllib.request

import pytest

from agent_trajviz.insight.pricing_metering import MAX_COUNT, MeteringError, meter_tokens


COUNTS = {"input": 1000, "cache_read": 200, "cache_write": 100, "output": 500, "reasoning": 100}
STATES = dict.fromkeys(COUNTS, "observed")


def _call(*, input_mode="uniform", output_mode="uniform", rates=None, counts=None, statuses=None):
    return meter_tokens(metering={"input": input_mode, "output": output_mode},
        rates_per_million={"input": "2", "output": "3"} if rates is None else rates,
        counts=COUNTS if counts is None else counts, field_statuses=STATES if statuses is None else statuses)


def _component(result, name):
    return next(item for item in result["components"] if item["name"] == name)


@pytest.mark.parametrize("input_mode,output_mode,expected", [
    ("uniform", "uniform", "0.0035"), ("uniform", "includes_reasoning", "0.0036"),
    ("uniform", "excludes_reasoning", "0.0039"), ("includes_cache", "uniform", "0.0031"),
    ("includes_cache", "includes_reasoning", "0.0032"), ("includes_cache", "excludes_reasoning", "0.0035"),
    ("excludes_cache", "uniform", "0.0037"), ("excludes_cache", "includes_reasoning", "0.0038"),
    ("excludes_cache", "excludes_reasoning", "0.0041"), ("includes_cache_read", "uniform", "0.0032"),
    ("includes_cache_read", "includes_reasoning", "0.0033"), ("includes_cache_read", "excludes_reasoning", "0.0036"),
])
def test_all_declared_uniform_and_split_layouts_have_exact_nonoverlapping_oracles(input_mode, output_mode, expected):
    rates = {"input": "2"} if input_mode == "uniform" else {"fresh_input": "2", "cache_read": "0.5", "cache_write": "1"}
    if input_mode == "includes_cache_read":
        del rates["cache_write"]
    rates["output"] = "3"
    if output_mode != "uniform":
        rates["reasoning"] = "4"
    result = _call(input_mode=input_mode, output_mode=output_mode, rates=rates)
    assert result["status"] == "complete" and result["complete_amount"] == result["known_subtotal"] == expected
    assert not result["is_lower_bound"] and not result["reason_codes"]
    if input_mode == "includes_cache":
        assert _component(result, "fresh_input")["quantity"] == 700
        assert _component(result, "fresh_input")["quantity_status"] == "derived"
        assert _component(result, "fresh_input")["source_fields"] == ["input", "cache_read", "cache_write"]
    if input_mode == "includes_cache_read":
        # Fresh input excludes cache reads; a recorded cache-write counter is not a meter of this layout.
        assert _component(result, "fresh_input")["quantity"] == 800
        assert _component(result, "fresh_input")["quantity_status"] == "derived"
        assert _component(result, "fresh_input")["source_fields"] == ["input", "cache_read"]
        assert [item["name"] for item in result["components"]][:2] == ["fresh_input", "cache_read"]
        assert "cache_write" not in {item["name"] for item in result["components"]}
    if output_mode == "includes_reasoning":
        assert _component(result, "output")["quantity"] == 400
        assert _component(result, "output")["quantity_status"] == "derived"


def test_source_derived_values_are_usable_and_total_is_not_an_extra_billable_meter():
    result = _call(counts={**COUNTS, "total": -999}, statuses=dict.fromkeys(COUNTS, "derived"))
    assert result["complete_amount"] == "0.0035"
    assert [row["quantity_status"] for row in result["components"]] == ["derived", "derived"]
    assert all("total" not in row["source_fields"] for row in result["components"])


def test_uniform_aggregate_meter_does_not_infer_split_semantics_from_unused_counters():
    result = _call(counts={**COUNTS, "cache_read": "not-used", "reasoning": 10**200})
    assert result["complete_amount"] == "0.0035"


@pytest.mark.parametrize("status", ["unknown", "unavailable", "partial", "estimated"])
def test_explicit_zero_rate_can_establish_zero_amount_without_using_unknown_or_estimated_quantity(status):
    result = _call(rates={"input": "0", "output": "1"},
                   counts={"input": 9000, "output": 10}, statuses={"input": status, "output": "observed"})
    part = _component(result, "input")
    assert part["quantity"] is None and part["amount"] == "0" and part["status"] == "zero_rate"
    assert part["quantity_status"] == status and "zero_rate_without_quantity" in part["reason_codes"]
    assert result["complete_amount"] == "0.00001" and result["coverage"]["missing_quantities"] == 1
    assert result["coverage"]["zero_rate_without_quantity"] == 1
    if status == "estimated":
        assert "estimated_quantity_excluded" in part["reason_codes"]
        assert result["coverage"]["estimated_quantities"] == 1


def test_all_missing_quantities_at_zero_rates_do_not_invent_observed_token_zero():
    result = _call(rates={"input": "0", "output": "0"}, counts={}, statuses={})
    assert result["complete_amount"] == "0" and result["status"] == "complete"
    assert all(row["quantity"] is None for row in result["components"])
    assert result["coverage"]["known_quantities"] == 0 and result["coverage"]["missing_quantities"] == 2


def test_unknown_rate_is_not_zero_even_for_observed_zero_quantity():
    result = _call(rates={"output": "0"}, counts={"input": 0, "output": 0}, statuses=STATES)
    assert _component(result, "input")["quantity"] == 0
    assert _component(result, "input")["amount"] is None
    assert "rate_not_supplied" in _component(result, "input")["reason_codes"]
    assert result["complete_amount"] is None and result["known_subtotal"] == "0" and result["is_lower_bound"]
    absent = _call(rates={}, counts={"input": 0, "output": 0}, statuses=STATES)
    assert absent["status"] == "unavailable" and absent["known_subtotal"] is None


def test_safe_partial_known_components_remain_separate_from_complete_estimate():
    result = _call(counts={"input": None, "output": 500}, statuses={"input": "unavailable", "output": "observed"})
    assert result["complete_amount"] is None and result["known_subtotal"] == "0.0015"
    assert result["status"] == "partial" and result["is_lower_bound"]
    assert _component(result, "input")["quantity"] is None


@pytest.mark.parametrize("bad", [True, False, -1, -0.5, 1.5, float("nan"), float("inf"), float("-inf"), "5", [], {}, 2**53 * 1.0, 10**128])
@pytest.mark.parametrize("status", ["observed", "estimated", "unavailable"])
def test_invalid_required_count_is_not_priced_even_when_its_rate_is_zero(bad, status):
    result = _call(rates={"input": "0", "output": "1"}, counts={"input": bad, "output": 10},
                   statuses={"input": status, "output": "observed"})
    item = _component(result, "input")
    assert item["status"] == "invalid" and item["amount"] is None and item["quantity"] is None
    assert result["complete_amount"] is None and not result["is_lower_bound"]
    assert result["known_subtotal"] == "0.00001" and result["coverage"]["invalid_components"] == 1


@pytest.mark.parametrize("valid", [0, 0.0, 123.0, float(2**53-1), 2**53, MAX_COUNT])
def test_exact_integers_and_safe_integral_floats_are_accepted(valid):
    result = _call(rates={"input": "1", "output": "0"}, counts={"input": valid, "output": 0}, statuses=STATES)
    assert result["status"] == "complete"
    assert _component(result, "input")["quantity"] == int(valid)


@pytest.mark.parametrize("bad", [[], {}, True, 1, "OBSERVED", "invalid", None])
def test_invalid_evidence_state_does_not_crash_or_qualify_zero_rate(bad):
    result = _call(rates={"input": "0", "output": "0"}, counts={"input": 1, "output": 1},
                   statuses={"input": bad, "output": "observed"})
    assert _component(result, "input")["status"] == "invalid"
    assert "invalid_field_status" in result["reason_codes"] and result["complete_amount"] is None


@pytest.mark.parametrize("write", [50, None])
def test_known_inclusive_cache_contradiction_invalidates_the_whole_input_group(write):
    result = _call(input_mode="includes_cache", rates={"fresh_input": "0", "cache_read": "0", "cache_write": "0", "output": "0"},
        counts={"input": 100, "cache_read": 101, "cache_write": write, "output": 0}, statuses=STATES)
    for name in ("fresh_input", "cache_read", "cache_write"):
        item = _component(result, name)
        assert item["status"] == "invalid" and item["amount"] is None
        assert "cache_components_exceed_input" in item["reason_codes"]
    assert result["complete_amount"] is None and not result["is_lower_bound"]


def test_input_including_cache_reads_completes_without_a_recorded_cache_write_count():
    # Codex and ATIF input counts include cache reads, and neither format records a cache-write count.
    counts = {"input": 1000, "cache_read": 200, "cache_write": 0, "output": 500}
    statuses = {**STATES, "cache_write": "unavailable"}
    rates = {"fresh_input": "2", "cache_read": "0.5", "output": "3"}
    result = _call(input_mode="includes_cache_read", rates=rates, counts=counts, statuses=statuses)
    assert result["status"] == "complete" and result["complete_amount"] == "0.0032"
    assert not result["reason_codes"] and result["coverage"]["missing_quantities"] == 0
    # With a cache-write meter, fresh input stays unknown for these counts, even at a zero cache-write rate.
    inclusive = _call(input_mode="includes_cache", rates={**rates, "cache_write": "0"},
                      counts=counts, statuses=statuses)
    assert inclusive["status"] == "partial" and inclusive["complete_amount"] is None
    assert _component(inclusive, "fresh_input")["status"] == "unpriced"


def test_cache_reads_cannot_exceed_an_input_that_includes_them():
    rates = {"fresh_input": "0", "cache_read": "0", "output": "0"}
    result = _call(input_mode="includes_cache_read", rates=rates,
                   counts={"input": 100, "cache_read": 101, "output": 0}, statuses=STATES)
    for name in ("fresh_input", "cache_read"):
        item = _component(result, name)
        assert item["status"] == "invalid" and item["amount"] is None
        assert "cache_components_exceed_input" in item["reason_codes"]
    assert result["complete_amount"] is None and not result["is_lower_bound"]
    residual = _call(input_mode="includes_cache_read", rates=rates,
                     counts={"input": 100, "cache_read": 100, "output": 0}, statuses=STATES)
    assert _component(residual, "fresh_input")["quantity"] == 0 and residual["complete_amount"] == "0"


def test_input_including_cache_reads_has_no_cache_write_rate():
    with pytest.raises(MeteringError) as error:
        _call(input_mode="includes_cache_read",
              rates={"fresh_input": "1", "cache_read": "1", "cache_write": "0", "output": "1"})
    assert error.value.code == "invalid_rates"


def test_reasoning_cannot_exceed_inclusive_output_but_can_exceed_exclusive_output():
    counts = {"input": 10, "output": 5, "reasoning": 6}
    rates = {"input": "1", "output": "0", "reasoning": "0"}
    invalid = _call(output_mode="includes_reasoning", rates=rates, counts=counts)
    assert _component(invalid, "output")["status"] == _component(invalid, "reasoning")["status"] == "invalid"
    assert "reasoning_exceeds_output" in invalid["reason_codes"] and not invalid["is_lower_bound"]
    valid = _call(output_mode="excludes_reasoning", rates=rates, counts=counts)
    assert valid["complete_amount"] == "0.00001"


def test_padding_and_estimates_do_not_create_a_false_cache_contradiction():
    result = _call(input_mode="includes_cache", rates={"fresh_input": "0", "cache_read": "0", "cache_write": "0", "output": "0"},
        counts={"input": 0, "cache_read": 100, "cache_write": 20, "output": 0},
        statuses={"input": "unknown", "cache_read": "estimated", "cache_write": "observed", "output": "observed"})
    assert result["complete_amount"] == "0" and result["coverage"]["invalid_components"] == 0
    assert _component(result, "fresh_input")["quantity"] is None


def test_inclusive_split_preserves_a_known_zero_residual():
    result = _call(input_mode="includes_cache", output_mode="includes_reasoning",
        rates={"fresh_input": "2", "cache_read": "1", "cache_write": "1", "output": "2", "reasoning": "1"},
        counts={"input": 100, "cache_read": 60, "cache_write": 40, "output": 20, "reasoning": 20})
    assert _component(result, "fresh_input")["quantity"] == _component(result, "output")["quantity"] == 0
    assert _component(result, "fresh_input")["amount"] == "0"
    assert result["complete_amount"] == "0.00012"


def test_valid_independent_component_subtotal_survives_invalid_dependency_without_lower_bound_claim():
    result = _call(input_mode="includes_cache", rates={"fresh_input": "2", "cache_read": "1", "cache_write": "1", "output": "0"},
        counts={"input": -1, "cache_read": 30, "cache_write": None, "output": 0}, statuses=STATES)
    assert _component(result, "fresh_input")["status"] == "invalid"
    assert _component(result, "cache_read")["amount"] == "0.00003"
    assert result["known_subtotal"] == "0.00003" and result["complete_amount"] is None
    assert not result["is_lower_bound"]


def test_decimal_math_is_exact_independent_of_callers_context_and_keeps_tiny_positive_amounts():
    with localcontext() as caller:
        caller.prec = 1
        caller.rounding = ROUND_DOWN
        caller.traps[Inexact] = caller.traps[Rounded] = True
        before = repr(getcontext())
        result = _call(rates={"input": "0.1", "output": "0.2"},
            counts={"input": 1_000_000, "output": 1_000_000}, statuses=STATES)
        assert result["complete_amount"] == "0.3"
        tiny = _call(rates={"input": "0.000000000000000001", "output": "0"}, counts={"input": 1, "output": 0}, statuses=STATES)
        assert tiny["complete_amount"] == "0.000000000000000000000001"
        assert repr(getcontext()) == before


def test_maximum_declared_numeric_bounds_are_exact_without_silent_rounding():
    rate = "999999999999999999999999.999999999999999999"
    result = _call(rates={"input": rate, "output": "0"}, counts={"input": MAX_COUNT, "output": 0}, statuses=STATES)
    with localcontext() as oracle:
        oracle.prec = 500
        expected = format(Decimal(MAX_COUNT)*Decimal(rate)/Decimal(1_000_000), "f").rstrip("0").rstrip(".")
    assert result["complete_amount"] == expected and result["status"] == "complete"


def test_monetary_partitions_reconcile_before_any_display_rounding():
    rates = {"input": "0.1", "output": "0.2"}
    parts = [_call(rates=rates, counts={"input": 1, "output": 1}, statuses=STATES) for _ in range(3)]
    whole = _call(rates=rates, counts={"input": 3, "output": 3}, statuses=STATES)
    assert sum((Decimal(item["complete_amount"]) for item in parts), Decimal(0)) == Decimal("0.0000009")
    assert whole["complete_amount"] == "0.0000009"


@pytest.mark.parametrize("rate", [None, True, 0, 0.1, "-0", "-1", "NaN", "Infinity", "1e-6", "01", ".5", " 1", "1 ", "1.", "9"*25, "0."+"1"*19, "PRIVATE-"+"x"*10000])
def test_rate_contract_errors_are_bounded_and_do_not_echo_the_value(rate):
    with pytest.raises(MeteringError) as error:
        _call(rates={"input": rate, "output": "1"})
    assert error.value.code == "invalid_rate" and str(error.value) == "Invalid pricing metering input."


@pytest.mark.parametrize("metering,rates", [
    ({"input": "wrong", "output": "uniform"}, {}), ({"input": [], "output": "uniform"}, {}),
    ({"input": "uniform", "output": "uniform", "extra": "x"}, {}),
    ({"input": "uniform", "output": "uniform"}, {"fresh_input": "1"}),
    ({"input": "includes_cache", "output": "uniform"}, {"input": "1"}),
    ({"input": "uniform", "output": "uniform"}, {"reasoning": "1"}),
])
def test_mismatched_or_unsupported_metering_rates_are_rejected(metering, rates):
    with pytest.raises(MeteringError):
        meter_tokens(metering=metering, rates_per_million=rates, counts=COUNTS, field_statuses=STATES)


def test_inputs_are_immutable_and_results_are_finite_independent_json_data():
    counts, states, rates = copy.deepcopy(COUNTS), dict(STATES), {"input": "1.2300", "output": "0.000"}
    before = copy.deepcopy((counts, states, rates))
    result = _call(counts=MappingProxyType(counts), statuses=MappingProxyType(states), rates=MappingProxyType(rates))
    assert (counts, states, rates) == before
    assert _component(result, "input")["rate_per_million"] == "1.23"
    assert _component(result, "output")["rate_per_million"] == "0"
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    result["components"][0]["source_fields"].append("not-a-source")
    assert _component(_call(rates=rates), "input")["source_fields"] == ["input"]


def test_metering_has_no_file_network_process_or_identity_lookup(monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("metering must remain pure")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    # Provider/model-looking and path-looking unused metadata cannot choose
    # rates or cause a resource lookup. Matching belongs to the caller.
    result = _call(counts={**COUNTS, "provider": "https://example.invalid", "model": "/not/a/pricing/file"})
    assert result["complete_amount"] == "0.0035"
