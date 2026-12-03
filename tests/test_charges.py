"""Money is scoped to frozen source inputs and explicit local assumptions."""
from __future__ import annotations

from copy import deepcopy
from datetime import UTC, datetime, timedelta
from decimal import Decimal, localcontext
import json
from pathlib import Path
import socket
import subprocess
import urllib.request

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight import charges
from agent_trajviz.insight.charges import ChargesError, build_charges, build_charges_index
from agent_trajviz.insight.presenters.charges import render_charges, render_pricing_bindings_discovery
from agent_trajviz.insight.pricing_bindings import PricingBindingsError
from agent_trajviz.insight.pricing_capture import charge_evidence, recorded_charge
from agent_trajviz.insight.pricing_identity import step_time_instant
from agent_trajviz.insight.pricing_terms import validate_pricing_terms
from test_view_schemas import _strict

CLAUDE_CODE_RUN = Path(__file__).resolve().parent / "fixtures" / "native_claude_code" / "django__django-11477.jsonl"
CODEX_RUN = Path(__file__).resolve().parent / "fixtures" / "codex_current" / "root.jsonl"
MISMATCH = "recorded_identity_differs_from_rule"


def _utc(milliseconds):
    return datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=milliseconds)


def _iso(milliseconds):
    return _utc(milliseconds).isoformat().replace("+00:00", "Z")


def _terms(*, currency="USD", version="test-v1", period=None, extra=False, rates=None, identity=("p", "m"),
           metering=None):
    rules = [{"rule_id": "r", "provider_id": identity[0], "model_id": identity[1],
              "metering": metering or {"input": "uniform", "output": "uniform"},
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


def _mismatched(result):
    """Rows selected for a rule recorded as another identity, as both coverage counts report them."""
    coverage, discovery = result["modeled"]["coverage"], result["binding_discovery"]
    return coverage["identity_mismatch_rows"], discovery["identity_mismatch_rows"]


def _binding(index, terms, positions=None, *, scenario=False, rule="r"):
    return {"schema_version": 1, "usage_snapshot_sha256": index.sha256, "pricing_id": terms.pricing_id,
        "pricing_version": terms.pricing_version, "terms_sha256": terms.sha256,
        "selections": [{"rule_id": rule, "positions": sorted(index.eligible_positions) if positions is None else positions,
                        "allow_outside_period": scenario}]}


def _atif(tmp_path, *, costs=(0.00002,), copied=False, aggregate=None, cached=0):
    steps = [{"step_id": 1, "source": "user", "message": "Inspect costs"}]
    for position, cost in enumerate(costs, 1):
        steps.append({"step_id": position + 1, "source": "agent", "message": f"Work {position}", "llm_call_count": 1,
            "metrics": {"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": cached,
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


@pytest.mark.parametrize("field,value", [("modelID", "other"), ("providerID", "q")])
def test_explicit_selection_reports_rows_recorded_as_a_different_model(tmp_path, field, value):
    raw = _raw(count=2)
    raw["messages"][2]["info"][field] = value
    run = _load(tmp_path, raw)
    index, terms = build_charges_index(run), _terms()
    view = run.view("charges", group_by="operation", terms=terms, bindings=_binding(index, terms)).to_dict()
    jsonschema.Draft202012Validator(_strict(tv.view_schema("charges"))).validate(view)
    result = view["data"]
    # The selection stays an explicit override: both rows keep the selected rule's rate ...
    assert result["modeled"]["complete_amount"] == "0.00004"
    assert result["modeled"]["coverage"]["explicit_binding_rows"] == 2
    # ... and the row recorded as another provider or model says so, and is counted.
    discovery = {row["step_position"]: row["reason_codes"] for row in result["binding_discovery"]["rows"]}
    assert discovery == {1: [], 2: [MISMATCH]}
    assert _mismatched(result) == (1, 1)
    assert MISMATCH in result["modeled"]["reason_codes"]
    assert {"code": MISMATCH, "count": 1, "source_refs": []} in result["findings"]
    rows = {row["source_ref"]["step_position"]: row["modeled"] for row in result["rows"] if row["eligible_usage_rows"]}
    assert [rows[1]["reason_codes"], rows[2]["reason_codes"]] == [[], [MISMATCH]]
    assert [rows[1]["coverage"]["identity_mismatch_rows"], rows[2]["coverage"]["identity_mismatch_rows"]] == [0, 1]
    count = "Recorded provider or model differs from the selected rule</span>: <code>1</code>"
    body, candidates = render_charges(result), render_pricing_bindings_discovery(result)
    assert count in body and count in candidates and MISMATCH not in body + candidates
    # Binding only the row recorded as the rule's own identity reports no difference.
    matching = build_charges(run, terms=terms, bindings=_binding(index, terms, [1]), index=index)
    assert _mismatched(matching) == (0, 0) and MISMATCH not in matching["modeled"]["reason_codes"]


def test_rows_recorded_as_another_model_lead_the_bounded_discovery_window():
    # A long contiguous run of unqualified identities, as Claude Code records them, that mixes models.
    models = ["m"] * 250
    models[230:232] = ["other", "other"]
    tokens = {"total": 15, "input": 10, "output": 5}
    steps = [{"role": "user", "text_preview": "Request"}]
    steps += [{"role": "assistant", "provider_id": "p", "model_id": model, "tokens": dict(tokens)} for model in models]
    run = tv.Trajectory.from_steps(steps)
    index, terms = build_charges_index(run), _terms()
    unbound = build_charges(run, terms=terms, index=index)
    assert _mismatched(unbound) == (0, 0) and unbound["modeled"]["reason_codes"] == ["identity_not_source_qualified"]
    # Binding the run to the majority model's rule, except its last row, which still needs a selection.
    bound = sorted(index.eligible_positions)[:-1]
    result = build_charges(run, terms=terms, bindings=_binding(index, terms, bound), index=index)
    discovery = result["binding_discovery"]
    assert discovery["truncated"] and discovery["returned_rows"] == 200 and discovery["eligible_rows"] == 250
    assert _mismatched(result) == (2, 2)
    assert [(row["step_position"], row["reason_codes"]) for row in discovery["rows"][:4]] == [
        (250, ["identity_not_source_qualified"]), (231, [MISMATCH]), (232, [MISMATCH]), (1, [])]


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


@pytest.mark.parametrize("axis", ["task", "context", "operation"])
def test_copied_context_charges_are_inspectable_but_excluded_from_current_amounts(tmp_path, axis):
    run = _atif(tmp_path, costs=(10, 0.00002), copied=True)
    index, terms = build_charges_index(run), _terms()
    result = build_charges(run, group_by=axis, terms=terms, bindings=_binding(index, terms), index=index)
    assert index.eligible_positions == frozenset({2})
    assert result["recorded"]["known_subtotals"][0]["amount_decimal"] == "0.00002"
    assert result["modeled"]["complete_amount"] == "0.00002"
    historical = next(fact for fact in result["recorded"]["observations"] if fact["amount_decimal"] == "10")
    assert historical["aggregation_status"] == "excluded" and "copied_context_charge" in historical["reason_codes"]
    assert result["recorded"]["coverage"]["excluded_observations"] == 1
    # Copied history is outside the current scope, so it cannot block comparing the current rows.
    current = next(row for row in result["rows"] if row["eligible_usage_rows"])
    for scope in (result, current):
        assert scope["recorded"]["status"] == "available"
        assert scope["comparison"]["status"] == "comparable" and scope["comparison"]["difference"] == "0"


def test_current_row_exclusions_still_block_comparison_beside_copied_history(tmp_path):
    run = _atif(tmp_path, costs=(10, 0.00002), copied=True)
    current, = run.steps[2]["_charge_evidence"]["facts"]
    children = recorded_charge("0.00001", producer="atif", kind="source_step_charge", basis="atif.metrics.cost_usd",
        accounting_scope="loaded_row", scope_identity={**current["scope_identity"], "native_charge_id": "children"},
        source_refs=[{"raw_index": 2, "json_pointer": "/steps/2/extra/children_cost_usd"}], currency="USD",
        currency_basis="native_profile", alias_status="distinct", includes_children=True)
    run.steps[2]["_charge_evidence"] = charge_evidence(producer="atif", facts=[current, children])
    index, terms = build_charges_index(run), _terms()
    result = build_charges(run, group_by="operation", terms=terms, bindings=_binding(index, terms), index=index)
    row = next(row for row in result["rows"] if row["eligible_usage_rows"])
    for scope in (result, row):
        assert scope["recorded"]["known_subtotals"][0]["amount_decimal"] == "0.00002"
        assert scope["recorded"]["coverage"]["rows_missing_recorded_amount"] == 0
        assert scope["recorded"]["status"] == "partial"
        assert scope["comparison"]["status"] == "not_comparable"
        assert scope["comparison"]["reason_codes"] == ["recorded_scope_not_comparable"]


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


def _per_model_pricing(run, index, input_mode, rates):
    """Terms with one rule per recorded model, each eligible row selected for its own model's rule."""
    models = {position: run.steps[position]["model_id"] for position in sorted(index.eligible_positions)}
    rules = [{"rule_id": model, "provider_id": "openai", "model_id": model, "rates_per_million": rates,
              "metering": {"input": input_mode, "output": "uniform"}} for model in sorted(set(models.values()))]
    terms = validate_pricing_terms({"schema_version": 1, "pricing_id": "local-test", "pricing_version": "test-v1",
                                    "currency": "USD", "rules": rules})
    selections = [{"rule_id": model, "positions": [position], "allow_outside_period": False}
                  for position, model in models.items()]
    return terms, {**_binding(index, terms), "selections": selections}


def test_codex_input_including_cache_reads_prices_completely_without_a_cache_write_count():
    # Codex input counts include cached reads, and Codex records no cache-write count.
    run = tv.load(CODEX_RUN)
    index = build_charges_index(run)
    rows = [run.steps[position] for position in sorted(index.eligible_positions)]
    assert [(row["tokens"]["input"], row["tokens"]["cache_read"]) for row in rows] == [(10, 4), (7, 0)]
    assert {row["field_evidence"]["tokens.cache_write"]["status"] for row in rows} == {"unavailable"}
    rates = {"fresh_input": "1.25", "cache_read": "0.125", "output": "10"}
    terms, bindings = _per_model_pricing(run, index, "includes_cache_read", rates)
    value = run.view("charges", terms=terms, bindings=bindings).to_dict()
    jsonschema.validate(value, tv.view_schema("charges"))
    modeled = value["data"]["modeled"]
    # 6 + 7 fresh tokens at 1.25, 4 cached tokens at 0.125 and 3 + 2 output tokens at 10 per million.
    assert modeled["status"] == "complete" and modeled["complete_amount"] == "0.00006675"
    assert modeled["coverage"]["complete_rows"] == 2 and modeled["reason_codes"] == []
    # With a cache-write meter, fresh input stays unknown, even at a zero cache-write rate.
    terms, bindings = _per_model_pricing(run, index, "includes_cache", {**rates, "cache_write": "0"})
    partial = build_charges(run, terms=terms, bindings=bindings, index=index)["modeled"]
    assert partial["status"] == "partial" and partial["complete_amount"] is None
    assert partial["reason_codes"] == ["incomplete_metering"]


def test_atif_prompt_tokens_including_cache_reads_compare_with_the_recorded_cost(tmp_path):
    # ATIF prompt_tokens include cached_tokens, and ATIF records no cache-write count.
    run = _atif(tmp_path, costs=(0.000018,), cached=4)
    index = build_charges_index(run)
    rates = {"fresh_input": "1", "cache_read": "0.5", "output": "2"}
    terms = _terms(rates=rates, metering={"input": "includes_cache_read", "output": "uniform"})
    result = build_charges(run, terms=terms, bindings=_binding(index, terms), index=index)
    # 6 fresh tokens at 1, 4 cached tokens at 0.5 and 5 output tokens at 2 per million.
    recorded = result["recorded"]["known_subtotals"][0]["amount_decimal"]
    assert result["modeled"]["complete_amount"] == recorded == "0.000018"
    assert result["comparison"]["status"] == "comparable" and result["comparison"]["difference"] == "0"
    inclusive = _terms(rates={**rates, "cache_write": "0"}, metering={"input": "includes_cache", "output": "uniform"})
    partial = build_charges(run, terms=inclusive, bindings=_binding(index, inclusive), index=index)
    assert partial["modeled"]["complete_amount"] is None and partial["comparison"]["status"] == "not_comparable"
    assert "modeled_charge_incomplete" in partial["comparison"]["reason_codes"]


def test_period_uses_source_owned_time_or_an_explicit_historical_scenario(tmp_path):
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


def test_period_uses_recorded_step_time_with_its_own_basis():
    # Claude Code records no source-owned billing time, but every response records its step time.
    run = tv.load(CLAUDE_CODE_RUN)
    index = build_charges_index(run)
    times = {position: run.steps[position]["time_created_ms"] for position in index.eligible_positions}
    assert len(times) == 23 and all(type(time) is int for time in times.values())
    change = sorted(times.values())[len(times) // 2]
    earlier = {position for position, time in times.items() if time < change}
    # Every row records one model; its own rule leaves only the dating to vary.
    identity, = {(run.steps[position]["provider_id"], run.steps[position]["model_id"]) for position in times}
    # A session spanning a price change: each revision prices only the rows recorded in its period.
    for period, inside in (({"start": _iso(min(times.values()) - 1000), "end": _iso(change)}, earlier),
                           ({"start": _iso(change)}, set(times) - earlier)):
        terms = _terms(period=period, identity=identity)
        for scenario in (False, True):
            value = run.view("charges", group_by="operation", limit=200, terms=terms,
                             bindings=_binding(index, terms, scenario=scenario)).to_dict()
            jsonschema.validate(value, tv.view_schema("charges"))
            result = value["data"]
            discovery = {row["step_position"]: row for row in result["binding_discovery"]["rows"]}
            calculations = {row["source_ref"]["step_position"]: row["modeled"]["calculations"]
                            for row in result["rows"] if row["eligible_usage_rows"]}
            assert set(discovery) == set(calculations) == set(times)
            for position, time in times.items():
                row = discovery[position]
                assert row["timestamp_basis"] == "recorded_step_time"
                assert datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00")) == _utc(time)
                if position in inside:
                    assert row["reason_codes"] == []
                    assert [(calc["period_basis"], calc["recorded_identity"]["timestamp_basis"], calc["result"]["status"])
                            for calc in calculations[position]] == [("recorded_step_time_in_period", "recorded_step_time", "complete")]
                elif scenario:
                    assert row["reason_codes"] == ["explicit_historical_scenario"]
                    assert [calc["period_basis"] for calc in calculations[position]] == ["explicit_historical_scenario"]
                else:
                    assert row["reason_codes"] == ["outside_terms_period"] and calculations[position] == []
            assert result["modeled"]["coverage"]["complete_rows"] == (len(times) if scenario else len(inside))
            assert "timestamp_not_qualified" not in result["modeled"]["reason_codes"]
            body = render_charges(result)
            assert "Recorded step time within pricing period" in body and "recorded_step_time_in_period" not in body
    # Receipts pin the dating: another recorded step time is another usage snapshot.
    run.steps[1]["time_created_ms"] += 1
    assert build_charges_index(run).sha256 != index.sha256
    # A row without a recorded time stays undated and needs an explicit scenario.
    undated = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Request"},
                                        {"role": "assistant", "tokens": {"total": 15, "input": 10, "output": 5}}])
    undated_index, terms = build_charges_index(undated), _terms(period={"start": "2026-01-01T00:00:00Z"})
    denied = build_charges(undated, terms=terms, bindings=_binding(undated_index, terms), index=undated_index)
    row, = denied["binding_discovery"]["rows"]
    assert (row["timestamp"], row["timestamp_basis"], row["reason_codes"]) == (None, "unknown", ["timestamp_not_qualified"])
    allowed = build_charges(undated, terms=terms, bindings=_binding(undated_index, terms, scenario=True), index=undated_index)
    assert [calc["period_basis"] for calc in allowed["modeled"]["calculations"]] == ["explicit_historical_scenario"]


def test_source_owned_time_takes_precedence_over_the_recorded_step_time(tmp_path):
    stamp = int(datetime(2026, 1, 1, 12, tzinfo=UTC).timestamp()*1000)
    terms = _terms(period={"start": "2026-01-01T00:00:00Z", "end": "2026-01-02T00:00:00Z"})
    dated = _load(tmp_path, _raw(created=stamp), name="dated.json")
    dated.steps[1]["time_created_ms"] = stamp + 86_400_000
    result = build_charges(dated, terms=terms)
    assert [(calc["period_basis"], calc["recorded_identity"]["timestamp_basis"]) for calc in result["modeled"]["calculations"]] == [
        ("recorded_in_period", "recorded_utc")]
    # A source-qualified identity without its own time still uses the row's recorded step time.
    undated = _load(tmp_path, name="undated.json")
    assert undated.steps[1]["_pricing_identity"]["timestamp"] is None
    undated.steps[1]["time_created_ms"] = stamp
    result = build_charges(undated, terms=terms)
    assert [(calc["period_basis"], calc["recorded_identity"]["timestamp"]) for calc in result["modeled"]["calculations"]] == [
        ("recorded_step_time_in_period", "2026-01-01T12:00:00Z")]


@pytest.mark.parametrize("value,expected", [
    (1, "1970-01-01T00:00:00.001Z"), (1776213598074, "2026-04-15T00:39:58.074Z"),
    (1776213598000.5, "2026-04-15T00:39:58.0005Z"), (253_402_300_799_999, "9999-12-31T23:59:59.999Z"),
    (None, None), (True, None), (0, None), (-1, None), (0.0, None), (float("nan"), None), (float("inf"), None),
    (253_402_300_800_000, None), (10**400, None), ("1776213598074", None)])
def test_recorded_step_time_is_a_bounded_canonical_utc_instant(value, expected):
    assert step_time_instant(value) == expected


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
