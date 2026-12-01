"""Money is scoped to frozen source inputs and explicit local assumptions."""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime
from decimal import Decimal, localcontext
import json
import socket
import subprocess
import urllib.request

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight import charges
from agent_trajviz.insight.charges import ChargesError, build_charges, build_charges_index
from agent_trajviz.insight.pricing_bindings import PricingBindingsError
from agent_trajviz.insight.pricing_capture import charge_evidence, recorded_charge
from agent_trajviz.insight.pricing_terms import validate_pricing_terms


def _terms(*, currency="USD", version="test-v1", period=None, extra=False, rates=None):
    rules = [{"rule_id": "r", "provider_id": "p", "model_id": "m",
              "metering": {"input": "uniform", "output": "uniform"},
              "rates_per_million": {"input": "1", "output": "2"} if rates is None else rates}]
    if extra:
        rules.append({**rules[0], "rule_id": "new", "model_id": "new", "rates_per_million": {"input": "3", "output": "4"}})
    return validate_pricing_terms({"schema_version": 1, "pricing_id": "local-test", "pricing_version": version,
        "currency": currency, "rules": rules, **({"effective_period": period} if period else {})})


def _raw(count=1, *, cost=None, pair=True, created=None):
    messages = []
    for position in range(count + 1):
        if position == 0 or position % 70 == 0:
            messages.append({"info": {"id": f"request-{position}", "role": "user", "sessionID": "s"},
                             "parts": [{"type": "text", "text": f"Request {position}"}]})
        else:
            info = {"id": f"answer-{position}", "role": "assistant", "sessionID": "s",
                    "tokens": {"total": 15, "input": 10, "output": 5, "reasoning": 0, "cache": {"read": 0, "write": 0}}}
            if pair:
                info.update(providerID="p", modelID="m")
            if cost is not None:
                info["cost"] = cost
            if created is not None:
                info["time"] = {"created": created, "completed": created + 1000}
            messages.append({"info": info, "parts": [{"type": "text", "text": f"Recorded response {position}"}]})
    return {"info": {"id": "s"}, "messages": messages}


def _load(tmp_path, document=None, *, name="source.json"):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_raw() if document is None else document), encoding="utf-8")
    return tv.load(path, format="opencode")


def _binding(index, terms, positions=None, *, scenario=False, rule="r"):
    return {"schema_version": 1, "usage_snapshot_sha256": index.sha256, "pricing_id": terms.pricing_id,
        "pricing_version": terms.pricing_version, "terms_sha256": terms.sha256,
        "selections": [{"rule_id": rule, "positions": sorted(index.eligible_positions) if positions is None else positions,
                        "allow_outside_period": scenario}]}


def _atif(tmp_path, *, costs=(0.00002,), copied=False, aggregate=None):
    steps = [{"step_id": 1, "source": "user", "message": "Inspect costs"}]
    for position, cost in enumerate(costs, 1):
        steps.append({"step_id": position + 1, "source": "agent", "message": f"Work {position}", "llm_call_count": 1,
            "metrics": {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0,
                        **({"cost_usd": cost} if cost is not None else {})},
            **({"is_copied_context": True} if copied and position == 1 else {})})
    document = {"schema_version": "ATIF-v1.8", "session_id": "a", "trajectory_id": "root",
        "agent": {"name": "Recorded", "version": "1"}, "steps": steps}
    if aggregate is not None:
        document["final_metrics"] = {"total_cost_usd": aggregate}
    path = tmp_path / "atif.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return tv.load(path)


def test_exact_source_identity_matches_local_terms_and_all_axes_reconcile(tmp_path):
    run = _load(tmp_path)
    index = build_charges_index(run)
    result = build_charges(run, terms=_terms(), index=index)
    assert index.usage_snapshot_sha256 == index.sha256 and index.eligible_positions == frozenset({1})
    assert result["modeled"]["complete_amount"] == "0.00002"
    assert result["modeled"]["coverage"]["automatic_match_rows"] == 1
    assert result["modeled"]["calculations"][0]["recorded_identity"]["origin_quality"] == "source_explicit"
    assert result["reconciliation"]["status"] == "reconciled"
    assert all(check["difference"] == "0" for axis in ("task", "context", "operation") for check in result["reconciliation"][axis])


def test_unqualified_or_inferred_labels_need_an_explicit_source_bound_selection(tmp_path):
    document = _raw(pair=False)
    document["info"]["model"] = {"id": "m", "providerID": "p"}
    run = _load(tmp_path, document)
    index, terms = build_charges_index(run), _terms()
    unmatched = build_charges(run, terms=terms, index=index)
    assert unmatched["modeled"]["complete_amount"] is None
    assert "identity_not_source_qualified" in unmatched["modeled"]["reason_codes"]
    selected = build_charges(run, terms=terms, bindings=_binding(index, terms), index=index)
    assert selected["modeled"]["complete_amount"] == "0.00002"
    assert selected["modeled"]["coverage"]["explicit_binding_rows"] == 1
    assert selected["modeled"]["calculations"][0]["recorded_identity"]["origin_quality"] == "unknown"


def test_matching_is_case_sensitive_and_does_not_consult_analysis_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("ANALYZE_PROVIDER", "p")
    monkeypatch.setenv("ANALYZE_MODEL", "m")
    raw = _raw()
    raw["messages"][1]["info"]["providerID"] = "P"
    result = build_charges(_load(tmp_path, raw), terms=_terms())
    assert result["modeled"]["known_subtotal"] is None and "pricing_rule_not_found" in result["modeled"]["reason_codes"]


def test_terms_absence_does_not_become_a_zero_estimate_or_assume_recorded_currency(tmp_path):
    run = _load(tmp_path, _raw(cost=0))
    result = build_charges(run)
    assert result["modeled"]["status"] == "unavailable" and result["modeled"]["known_subtotal"] is None
    fact, = result["recorded"]["observations"]
    assert fact["amount_decimal"] == "0" and fact["currency"] is None
    assert fact["aggregation_status"] == "excluded" and result["recorded"]["known_subtotals"] == []
    assert "recorded_currency_unknown" in fact["reason_codes"]


def test_recorded_usd_and_modeled_amounts_are_separate_and_only_same_scope_can_compare(tmp_path):
    run = _atif(tmp_path, aggregate=99)
    index, terms = build_charges_index(run), _terms()
    result = build_charges(run, terms=terms, bindings=_binding(index, terms), index=index)
    assert result["recorded"]["known_subtotals"][0]["amount_decimal"] == "0.00002"
    assert result["modeled"]["complete_amount"] == "0.00002"
    assert result["comparison"]["status"] == "comparable" and result["comparison"]["difference"] == "0"
    aggregate = next(fact for fact in result["recorded"]["observations"] if fact["kind"] == "source_aggregate")
    assert aggregate["amount_decimal"] == "99" and aggregate["aggregation_status"] == "reference_only"
    assert aggregate["owner_position"] is None
    different = build_charges(run, terms=_terms(currency="HKD"), index=index)
    assert different["comparison"]["status"] == "not_comparable"


@pytest.mark.parametrize("axis", ["task", "context", "operation"])
def test_missing_charge_capture_suppresses_group_comparisons_too(tmp_path, axis):
    run = _atif(tmp_path)
    run.steps[1]["_charge_evidence"]["truncated_facts"] = 1
    index, terms = build_charges_index(run), _terms()
    result = build_charges(run, group_by=axis, terms=terms, bindings=_binding(index, terms), index=index)
    assert result["scope"]["index_complete"] is False and result["comparison"]["status"] == "not_comparable"
    row = next(row for row in result["rows"] if row["eligible_usage_rows"])
    assert row["recorded"]["status"] == "partial"
    assert row["comparison"]["status"] == "not_comparable" and row["comparison"]["difference"] is None
    assert "charge_capture_truncated" in row["recorded"]["reason_codes"]


def test_copied_context_charges_are_inspectable_but_excluded_from_current_amounts(tmp_path):
    run = _atif(tmp_path, costs=(10, 0.00002), copied=True)
    index, terms = build_charges_index(run), _terms()
    result = build_charges(run, terms=terms, bindings=_binding(index, terms), index=index)
    assert index.eligible_positions == frozenset({2})
    assert result["recorded"]["known_subtotals"][0]["amount_decimal"] == "0.00002"
    assert result["modeled"]["complete_amount"] == "0.00002"
    historical = next(fact for fact in result["recorded"]["observations"] if fact["amount_decimal"] == "10")
    assert historical["aggregation_status"] == "excluded" and "copied_context_charge" in historical["reason_codes"]


def test_alias_and_duplicate_native_locations_cannot_be_summed(tmp_path):
    document = _raw(cost="0.1")
    document["messages"][1]["parts"].append({"type": "step-finish", "id": "f", "cost": "0.1"})
    run = _load(tmp_path, document)
    for fact in run.steps[1]["_charge_evidence"]["facts"]:
        fact.update(currency="USD", currency_basis="source_explicit")
    result = build_charges(run)
    assert result["recorded"]["known_subtotals"] == []
    assert all("recorded_alias_overlap" in fact["reason_codes"] for fact in result["recorded"]["observations"])
    other = _load(tmp_path, _raw(count=2, cost="0.1"), name="duplicate.json")
    other.steps[2]["_charge_evidence"] = deepcopy(other.steps[1]["_charge_evidence"])
    for step in other.steps[1:]:
        for fact in step["_charge_evidence"]["facts"]:
            fact.update(currency="USD", currency_basis="source_explicit")
    duplicate = build_charges(other)
    assert duplicate["recorded"]["known_subtotals"] == []
    assert all("duplicate_recorded_location" in fact["reason_codes"] for fact in duplicate["recorded"]["observations"])


def test_known_currencies_stay_separate_and_reconcile_without_conversion(tmp_path):
    run = _load(tmp_path, _raw(count=2, cost="0.1"))
    for step, currency in zip(run.steps[1:], ("USD", "HKD"), strict=True):
        step["_charge_evidence"]["facts"][0].update(currency=currency, currency_basis="source_explicit")
    result = build_charges(run, terms=_terms())
    assert [(item["currency"], item["amount_decimal"]) for item in result["recorded"]["known_subtotals"]] == [("HKD", "0.1"), ("USD", "0.1")]
    assert result["comparison"]["status"] == "not_comparable" and "multiple_recorded_currencies" in result["comparison"]["reason_codes"]
    assert all(check["status"] == "reconciled" for axis in ("task", "context", "operation") for check in result["reconciliation"][axis])


def test_invalid_normalized_padding_cannot_be_priced_by_zero_rates(tmp_path):
    raw = _raw()
    raw["messages"][1]["info"]["tokens"]["input"] = False
    result = build_charges(_load(tmp_path, raw), terms=_terms(rates={"input": "0", "output": "1"}))
    assert result["modeled"]["complete_amount"] is None and result["modeled"]["known_subtotal"] == "0.000005"
    assert result["modeled"]["coverage"]["invalid_rows"] == 1
    assert result["modeled"]["is_lower_bound"] is False


def test_missing_rates_do_not_mislabel_a_matched_identity_as_needing_binding(tmp_path):
    result = build_charges(_load(tmp_path), terms=_terms(rates={}))
    assert result["modeled"]["status"] == "unavailable"
    assert result["modeled"]["coverage"]["automatic_match_rows"] == 1
    assert result["binding_discovery"]["needs_binding_rows"] == 0
    assert "incomplete_metering" in result["modeled"]["reason_codes"]


def test_period_uses_only_source_owned_time_or_an_explicit_historical_scenario(tmp_path):
    period = {"start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z"}
    terms = _terms(period=period)
    run = _load(tmp_path)
    index = build_charges_index(run)
    missing = build_charges(run, terms=terms, index=index)
    assert "timestamp_not_qualified" in missing["modeled"]["reason_codes"]
    denied = build_charges(run, terms=terms, bindings=_binding(index, terms), index=index)
    assert denied["modeled"]["complete_amount"] is None
    scenario = build_charges(run, terms=terms, bindings=_binding(index, terms, scenario=True), index=index)
    assert scenario["modeled"]["complete_amount"] == "0.00002"
    assert scenario["modeled"]["calculations"][0]["period_basis"] == "explicit_historical_scenario"
    stamp = int(datetime(2026, 1, 1, tzinfo=UTC).timestamp()*1000)
    recorded = _load(tmp_path, _raw(created=stamp), name="dated.json")
    included = build_charges(recorded, terms=terms)
    assert included["modeled"]["complete_amount"] == "0.00002"
    end = _load(tmp_path, _raw(created=stamp+86_400_000), name="end.json")
    assert "outside_terms_period" in build_charges(end, terms=terms)["modeled"]["reason_codes"]


def test_fresh_pricing_snapshot_does_not_mix_cached_usage_with_new_source_identities(tmp_path):
    run = _load(tmp_path)
    cached = run._usage_latency_index
    assert cached.atoms[1]["snapshot"]["tokens"]["input"] == 10
    run.steps[1]["tokens"].update(input=20, total=25)
    run.steps[1]["model_id"] = "new"
    run.steps[1]["_pricing_identity"]["model_id"] = "new"
    run.steps[1]["parts"][0]["text"] = "New coherent source generation"
    result = build_charges(run, terms=_terms(extra=True))
    assert result["modeled"]["complete_amount"] == "0.00008"
    assert run._usage_latency_index is cached and cached.atoms[1]["snapshot"]["tokens"]["input"] == 10


def test_frozen_index_does_not_read_later_mutations_or_analysis_preferences(tmp_path, monkeypatch):
    run, terms = _load(tmp_path), _terms()
    index = build_charges_index(run)
    before = build_charges(run, terms=terms, index=index)
    run.steps[1]["tokens"].update(input=9999, total=10004)
    run.steps[1]["_pricing_identity"]["model_id"] = "changed"
    run.steps[1]["parts"][0]["text"] = "changed after capture"
    monkeypatch.setenv("ANALYZE_MODEL", "different")
    assert build_charges(run, terms=terms, index=index) == before


@pytest.mark.parametrize("include_raw", [False, True])
def test_full_and_light_portable_replay_and_source_removal_preserve_snapshot_and_receipts(tmp_path, include_raw):
    run = _load(tmp_path, _raw(cost="0.1"))
    index, terms = build_charges_index(run), _terms()
    bindings = _binding(index, terms)
    expected = build_charges(run, terms=terms, bindings=bindings, index=index)
    portable = tmp_path / "relocated" / "portable.json"
    portable.parent.mkdir()
    portable.write_text(json.dumps(run.to_dict(include_raw=include_raw)), encoding="utf-8")
    (tmp_path / "source.json").unlink()
    restored = tv.load(portable)
    new_index = build_charges_index(restored)
    assert new_index.sha256 == index.sha256
    assert build_charges(restored, terms=terms, bindings=bindings, index=new_index) == expected


def test_digest_is_path_independent_and_detects_full_text_identity_and_charge_changes(tmp_path):
    raw = _raw(cost="0.1")
    first = _load(tmp_path / "a", raw, name="a.json")
    other = _load(tmp_path / "b", raw, name="renamed.json")
    assert build_charges_index(first).sha256 == build_charges_index(other).sha256
    original = build_charges_index(first).sha256
    first.steps[1]["parts"][0]["text"] = "x" * 10000 + "original suffix"
    extended = build_charges_index(first).sha256
    first.steps[1]["parts"][0]["text"] = "x" * 10000 + "changed suffix"
    assert build_charges_index(first).sha256 not in {original, extended}


@pytest.mark.parametrize("which,code", [("snapshot", "stale_usage_snapshot"), ("terms", "stale_terms_revision"), ("position", "ineligible_position")])
def test_stale_or_ineligible_bindings_are_rejected_atomically(tmp_path, which, code):
    run, terms = _load(tmp_path), _terms()
    index = build_charges_index(run)
    receipt = _binding(index, terms)
    if which == "snapshot":
        receipt["usage_snapshot_sha256"] = "a"*64
    elif which == "terms":
        terms = _terms(version="different")
    else:
        receipt["selections"][0]["positions"] = [0]
    with pytest.raises(PricingBindingsError) as error:
        build_charges(run, terms=terms, bindings=receipt, index=index)
    assert error.value.code == code


def test_long_full_totals_and_all_partitions_are_independent_of_page_and_source_links(tmp_path):
    run, terms = _load(tmp_path, _raw(count=2104)), _terms()
    index = build_charges_index(run)
    first = build_charges(run, group_by="operation", terms=terms, limit=100, index=index)
    last = build_charges(run, group_by="operation", terms=terms, offset=2100, limit=100, index=index)
    eligible = len(index.eligible_positions)
    with localcontext() as context:
        context.prec = 50
        expected = format(Decimal(eligible)*Decimal("0.00002"), "f").rstrip("0").rstrip(".")
    assert first["modeled"]["complete_amount"] == expected
    assert last["modeled"] == first["modeled"] and last["reconciliation"] == first["reconciliation"]
    assert len(first["rows"]) == 100 and not last["window"]["has_more"]
    assert any(row["source_ref"]["step_position"] == 2104 for row in last["rows"])
    assert first["binding_discovery"]["truncated"]
    assert json.loads(json.dumps(last, allow_nan=False)) == last


def test_amounts_with_extreme_mixed_scales_sum_exactly(tmp_path):
    run = _atif(tmp_path, costs=(0, 0))
    values = ("9"*510, "0."+"0"*508+"1")
    for position, value in enumerate(values, 1):
        fact = recorded_charge(value, producer="atif", kind="source_step_charge", basis="atif.step.metrics.cost_usd",
            accounting_scope="loaded_row", scope_identity={"trajectory_id": "root", "native_charge_id": str(position)},
            source_refs=[{"raw_index": position, "json_pointer": f"/steps/{position}/metrics/cost_usd"}],
            currency="USD", currency_basis="native_profile", alias_status="distinct")
        run.steps[position]["_charge_evidence"] = charge_evidence(producer="atif", facts=[fact])
    result = build_charges(run)
    with localcontext() as context:
        context.prec = 1500
        expected = format(Decimal(values[0])+Decimal(values[1]), "f")
    assert result["recorded"]["known_subtotals"][0]["amount_decimal"] == expected


def test_snapshot_limit_is_checked_before_expensive_source_indexing(tmp_path, monkeypatch):
    run = _load(tmp_path)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("limit must precede indexing")
    monkeypatch.setattr(charges, "MAX_STEPS", 1)
    monkeypatch.setattr(charges, "build_execution_index", forbidden)
    with pytest.raises(ChargesError) as error:
        build_charges_index(run)
    assert error.value.code == "snapshot_limit"


def test_malformed_or_wrong_format_sidecars_do_not_establish_authority(tmp_path):
    run = _load(tmp_path)
    run.steps[1]["_pricing_identity"] = {"origin_quality": [], "source_refs": "not references"}
    foreign = recorded_charge("1", producer="atif", kind="source_step_charge", basis="atif.step.metrics.cost_usd",
        accounting_scope="loaded_row", scope_identity={}, source_refs=[], currency="USD", currency_basis="native_profile")
    run.steps[1]["_charge_evidence"] = charge_evidence(producer="atif", facts=[foreign])
    result = build_charges(run, terms=_terms())
    assert result["modeled"]["complete_amount"] is None
    assert result["recorded"]["observations"] == [] and result["recorded"]["known_subtotals"] == []
    assert "unsupported_charge_evidence" in result["recorded"]["reason_codes"]


@pytest.mark.parametrize("option,value", [("group_by", []), ("group_by", "bad"), ("offset", True), ("offset", -1), ("limit", 0), ("limit", 201), ("limit", 1.0)])
def test_invalid_options_have_safe_errors(tmp_path, option, value):
    with pytest.raises(ChargesError) as error:
        build_charges(_load(tmp_path), **{option: value})
    assert "Charges cannot be projected" in str(error.value)


def test_projection_is_pure_and_returned_mutation_does_not_change_the_index(tmp_path, monkeypatch):
    run, terms = _load(tmp_path), _terms()
    index = build_charges_index(run)
    def forbidden(*_args, **_kwargs):
        raise AssertionError("pricing projection cannot access external resources")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(socket, "create_connection", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    result = build_charges(run, terms=terms, index=index)
    result["modeled"]["calculations"][0]["billing_identity"]["model_id"] = "mutated response"
    assert build_charges(run, terms=terms, index=index)["modeled"]["calculations"][0]["billing_identity"]["model_id"] == "m"


def test_public_view_and_shipped_schema_cover_unknown_complete_and_signed_comparison(tmp_path):
    native = _load(tmp_path)
    for terms in (None, _terms()):
        for group in ("task", "context", "operation"):
            value = native.view("charges", terms=terms, group_by=group).to_dict()
            jsonschema.validate(value, tv.view_schema("charges"))
    atif = _atif(tmp_path, costs=(1,))
    terms = _terms()
    bindings = _binding(atif._charges_index, terms)
    value = atif.view("charges", terms=terms, bindings=bindings).to_dict()
    assert value["data"]["comparison"]["difference"] == "-0.99998"
    jsonschema.validate(value, tv.view_schema("charges"))


def test_charge_budget_does_not_block_other_view_exports(tmp_path, monkeypatch):
    run = _load(tmp_path)
    monkeypatch.setattr("agent_trajviz.insight.charges.MAX_STEPS", 1)
    values = run.views(only=("summary", "charges"))
    assert set(values) == {"summary", "charges"}
    value = values["charges"].to_dict()
    assert value["availability"]["status"] == "unavailable"
    assert value["data"]["scope"]["usage_snapshot_sha256"] is None
    assert value["data"]["findings"][0]["code"] == "charge_snapshot_limit"
    jsonschema.validate(value, tv.view_schema("charges"))
    with pytest.raises(ChargesError) as exc:
        run.view("charges", terms=_terms())
    assert exc.value.code == "snapshot_limit"
