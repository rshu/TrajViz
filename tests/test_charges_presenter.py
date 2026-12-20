"""Charges presentation preserves exact facts and safe localized navigation."""
from __future__ import annotations

import ast
import copy
from decimal import Inexact, Rounded, localcontext
from html.parser import HTMLParser
import inspect
import json
from string import Formatter
from unittest.mock import patch

import pytest

from agent_trajviz.i18n import catalog
from agent_trajviz.i18n.catalog_charges import ZH_CN
from agent_trajviz.insight.presenters.charges import (
    _amount, charges_status, render_charges, render_pricing_bindings_discovery,
    render_pricing_selections, render_pricing_terms_preview,
)
from agent_trajviz.insight.pricing_terms import validate_pricing_terms


def terms():
    return validate_pricing_terms({"schema_version": 1, "pricing_id": "local-example", "pricing_version": "v1",
        "currency": "USD", "rules": [{"rule_id": "rule-1", "provider_id": "Provider", "model_id": "Model",
        "metering": {"input": "uniform", "output": "uniform"}, "rates_per_million": {"input": "0.1", "output": "0"}}]})


def fact():
    return {"id": "charge-1", "amount_decimal": "0", "currency": None, "currency_basis": "unknown",
        "status": "observed", "precision": "binary_float_import", "accounting_scope": "loaded_row",
        "aggregation_status": "excluded", "alias_status": "unknown", "overlap_group": "overlap-1",
        "includes_children": None, "copied_context": False, "basis": "recorded_fixture",
        "scope_identity": {"session_id": "source-session", "trajectory_id": None,
                           "document_pointer": "/steps/2104", "message_id": "source-message"},
        "source_refs": [{"step_position": 2104, "workflow_index": 7}], "reason_codes": ["currency_unknown"]}


def recorded():
    return {"status": "partial", "known_subtotals": [{"currency": "USD", "amount_decimal": "0.3",
        "observations": 1, "source_refs": [{"step_position": 2104}]}], "observations": [fact()],
        "observation_count": 1, "returned_observations": 1, "observations_truncated": False,
        "coverage": {"eligible_rows": 2, "rows_with_recorded_amount": 1, "rows_missing_recorded_amount": 1,
                     "included_observations": 1, "excluded_observations": 1, "reference_observations": 0}, "reason_codes": []}


def modeled():
    identity = {"provider_id": "Provider", "model_id": "Model", "origin_quality": "source_explicit"}
    return {"currency": "USD", "complete_amount": None, "known_subtotal": "0.000000000000000000000001",
        "status": "partial", "is_lower_bound": True,
        "coverage": {"eligible_rows": 2, "matched_rows": 1, "complete_rows": 0, "partial_rows": 1,
                     "unpriced_rows": 1, "invalid_rows": 0, "explicit_binding_rows": 1, "automatic_match_rows": 0},
        "reason_codes": ["missing_rate"], "calculations": [{"step_position": 2104, "rule_id": "rule-1",
            "binding_basis": "explicit_user_binding", "period_basis": "explicit_scenario",
            "recorded_identity": identity, "billing_identity": identity,
            "source_refs": [{"step_position": 2104}], "result": {
                "status": "partial", "reason_codes": ["missing_rate"], "components": [
                    {"name": "input", "quantity": 1, "quantity_status": "observed", "rate_per_million": "0.000000000000000001",
                     "amount": "0.000000000000000000000001", "status": "priced", "reason_codes": []},
                    {"name": "output", "quantity": None, "quantity_status": "unavailable", "rate_per_million": "0",
                     "amount": "0", "status": "zero_rate", "reason_codes": []}]}}],
        "calculation_count": 1, "calculations_truncated": False}


def data():
    return {"schema_version": 1, "scope": {"total_source_steps": 2105, "eligible_usage_rows": 2,
        "copied_steps_excluded": 0, "usage_snapshot_sha256": "a" * 64, "index_complete": True, "capture_complete": None},
        "recorded": recorded(), "modeled": modeled(),
        "terms": {"pricing_id": "local-example", "pricing_version": "v1", "currency": "USD", "terms_sha256": "b" * 64},
        "bindings": {"bindings_sha256": "c" * 64}, "comparison": {"status": "not_comparable", "reason_codes": ["currency_unknown"]},
        "reconciliation": {"status": "reconciled", "task": [{"field": "modeled_subtotal", "currency": "USD",
            "session_amount": "0.1", "partitioned_amount": "0.1", "difference": "0", "status": "reconciled"}]},
        "window": {"group_by": "task", "offset": 0, "limit": 100, "returned": 1, "total": 1, "has_more": False},
        "rows": [{"id": "task-1", "group": "task", "label": "Late recorded request", "source_ref": {"step_position": 2104},
            "source_refs": [{"step_position": 2104}], "recorded": recorded(), "modeled": modeled(),
            "comparison": {"status": "not_comparable", "reason_codes": []}}],
        "binding_discovery": {"eligible_rows": 2, "explicit_binding_rows": 1, "automatic_match_rows": 0, "needs_binding_rows": 1,
            "rows": [{"step_position": 2104, "source_ref": {"step_position": 2104}, "provider_id": "Provider", "model_id": "Model",
                "origin_quality": "source_inherited", "timestamp": None, "rule_id": "rule-1", "match_basis": "explicit_user_binding",
                "reason_codes": ["identity_unqualified"]}]},
        "findings": [{"code": "currency_unknown", "count": 1, "source_refs": [{"step_position": 2104}]}]}


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
    def handle_starttag(self, tag, attrs):
        self.items.append((tag, dict(attrs)))


def test_recorded_and_modeled_are_separate_with_exact_tiny_positive_and_zero():
    value = data()
    before = copy.deepcopy(value)
    body = render_charges(value, epoch="recording")
    assert "Recorded amounts" in body and "Local modeled charges" in body
    assert "Recorded amounts come from the session." in body
    assert "Estimates use the selected rates and recorded token counts." in body
    assert "Currency not recorded" in body and "Not comparable" in body
    assert "&lt; 0.000001" in body and "0.000000000000000000000001" in body
    assert "<code>0</code>" in body and "Nonnegative flat-rate lower bound" in body
    assert "Pricing receipt" in body and "a" * 64 in body and "b" * 64 in body and "c" * 64 in body
    assert "0.4" not in body
    assert value == before


def test_exact_position_epoch_and_accessible_tables_never_use_native_index():
    body = render_charges(data(), epoch="recording") + render_pricing_bindings_discovery(data(), epoch="recording")
    parser = Elements()
    parser.feed(body)
    anchors = [attrs for tag, attrs in parser.items if tag == "a"]
    assert anchors and all(attrs["href"] == "#tv-position-2104" for attrs in anchors)
    assert all(attrs["data-charges-epoch"] == "recording" for attrs in anchors)
    assert all(attrs["aria-label"] == "Open Workflow position 2104" for attrs in anchors)
    assert any(tag == "caption" for tag, _attrs in parser.items)
    assert any(tag == "th" and attrs.get("scope") == "col" for tag, attrs in parser.items)


@pytest.mark.parametrize("position", [None, True, -1, 2105, "2104"])
def test_bad_position_never_becomes_workflow_zero_or_native_index(position):
    value = data()
    def replace(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key == "step_position":
                    item[key] = position
                else:
                    replace(child)
        elif isinstance(item, list):
            for child in item:
                replace(child)
    replace(value)
    body = render_charges(value) + render_pricing_bindings_discovery(value)
    assert "href=" not in body and "Not linked" in body


def test_untrusted_amounts_labels_refs_and_receipts_are_inert():
    attack = '<img src="https://example.invalid/pixel" onerror="steal()">'
    value = data()
    value["rows"][0]["label"] = attack
    value["recorded"]["observations"][0].update(basis=attack, id=attack, overlap_group=attack)
    value["terms"]["pricing_id"] = attack
    value["findings"][0]["code"] = attack
    value["binding_discovery"]["rows"][0]["provider_id"] = attack
    body = render_charges(value, epoch='a" onclick="bad') + render_pricing_bindings_discovery(value)
    parser = Elements()
    parser.feed(body)
    assert "&lt;img" in body
    assert not any(tag in {"img", "script", "iframe", "object"} for tag, _attrs in parser.items)
    assert not any(any(key.lower().startswith("on") for key in attrs) for _tag, attrs in parser.items)
    assert all(attrs["href"].startswith("#tv-position-") for _tag, attrs in parser.items if "href" in attrs)
    assert 'data-charges-epoch="a&quot; onclick=&quot;bad"' in body


@pytest.mark.parametrize("amount", [None, True, 0, 0.1, "NaN", "Infinity", "1e-6", "-1", {}, "1" * 2049])
def test_invalid_money_never_becomes_an_amount_or_false_zero(amount):
    assert "Not recorded" in _amount(amount)


def test_display_rounding_is_isolated_from_decimal_context_and_keeps_exact_signed_difference():
    with localcontext() as context:
        context.prec = 1
        context.traps[Inexact] = context.traps[Rounded] = True
        assert "0.123457" in _amount("0.12345678")
        assert "0.12345678" in _amount("0.12345678")
        assert "−0.1" in _amount("-0.1", signed=True)
        assert "&lt; 0.000001" in _amount("0.0000001")
        assert "&gt; −0.000001" in _amount("-0.0000001", signed=True)
        assert "<code>0</code>" in _amount("0")
        assert context.prec == 1 and context.traps[Inexact]


def test_aggregate_carry_digits_above_native_fact_limit_remain_visible():
    # A sum of valid512-digit native values can have additional carry digits.
    value = "1" + "0" * 512 + "." + "0" * 510 + "1"
    assert value in _amount(value) and "Not recorded" not in _amount(value)


def test_preview_is_a_frozen_declared_terms_preview_and_does_not_apply_pricing():
    body = render_pricing_terms_preview(terms())
    assert "local-example" in body and "v1" in body and terms().sha256 in body
    assert "No historical validity period declared." in body
    assert "Missing rates remain unknown" in body
    assert "Uniform input" in body and "Uniform output" in body
    assert "Complete estimate" not in body
    assert "No pricing terms loaded." in render_pricing_terms_preview(None)


def test_every_declared_metering_mode_has_an_authored_localized_label():
    from agent_trajviz.insight.presenters.charges import LABELS
    from agent_trajviz.insight.pricing_terms import INPUT_MODES, OUTPUT_MODES
    translated = {**catalog(), **ZH_CN}
    for mode in (INPUT_MODES | OUTPUT_MODES) - {"uniform"}:
        assert mode in LABELS and LABELS[mode] in translated, mode
    declared = validate_pricing_terms({"schema_version": 1, "pricing_id": "local-example", "pricing_version": "v1",
        "currency": "USD", "rules": [{"rule_id": "rule-1", "provider_id": "Provider", "model_id": "Model",
        "metering": {"input": "includes_cache_read", "output": "uniform"},
        "rates_per_million": {"fresh_input": "1", "cache_read": "0.1", "output": "2"}}]})
    body = render_pricing_terms_preview(declared)
    assert LABELS["includes_cache_read"] in body and "includes_cache_read" not in body


def test_selection_preview_is_bounded_compact_and_explicit_about_date_override():
    selection = [{"rule_id": "rule-1", "positions": [1, 4, 5, 6, 7, 8], "allow_outside_period": True}]
    before = copy.deepcopy(selection)
    body = render_pricing_selections(selection)
    assert "1, 4–8" in body and "Explicitly allowed" in body and "rule-1" in body
    assert selection == before
    assert "No rule selections." in render_pricing_selections([])
    bounded = render_pricing_selections([{**selection[0], "positions": list(range(10000))}] * 1000)
    assert "0–99…" in bounded and len(bounded) < 200_000


def test_rows_literals_and_discovery_are_bounded_without_mutating_input():
    value = data()
    value["rows"] = [{**value["rows"][0], "label": "x" * 500_000, "modeled": {**modeled(), "calculations": []}}] * 1000
    value["binding_discovery"]["rows"] *= 1000
    value["recorded"]["observations"] *= 1000
    body = render_charges(value)
    discovery = render_pricing_bindings_discovery(value)
    assert "Showing 200" in body and "Showing 200" in discovery
    assert "x" * 1000 not in body
    assert len(body.encode()) < 2_000_000 and len(discovery.encode()) < 1_000_000
    assert len(value["rows"]) == 1000 and len(value["rows"][0]["label"]) == 500_000


def test_rendering_never_reads_sources_network_settings_or_applies_a_rule():
    value, selected = data(), terms()
    with patch("builtins.open", side_effect=AssertionError("no files")), patch("os.open", side_effect=AssertionError("no files")), \
            patch("socket.socket", side_effect=AssertionError("no network")), \
            patch("agent_trajviz.insight.pricing_terms.load_pricing_terms", side_effect=AssertionError("no implicit terms")):
        assert render_charges(value)
        assert render_pricing_bindings_discovery(value)
        assert render_pricing_terms_preview(selected)
        assert render_pricing_selections([])
        assert charges_status("Pricing applied.")


def test_every_authored_caption_and_template_has_chinese_translation():
    from agent_trajviz.insight.presenters import charges
    existing = catalog()
    translated = {**existing, **ZH_CN}
    source = ast.parse(inspect.getsource(charges))
    labels = set(charges.LABELS.values())
    for node in ast.walk(source):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"text", "attrs", "_table"}:
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                labels.add(node.args[0].value)
    for key in labels:
        assert key in translated, key
    def fields(value):
        return {field for _literal, field, _spec, _convert in Formatter().parse(value) if field is not None}
    for english, chinese in ZH_CN.items():
        assert fields(english) == fields(chinese)
    html = render_charges(data()) + render_pricing_bindings_discovery(data()) + render_pricing_terms_preview(terms())
    parser = Elements()
    parser.feed(html)
    for _tag, attributes in parser.items:
        key = attributes.get("data-tv-i18n")
        if key == "":
            assert attributes.get("data-tv-i18n-en") and attributes.get("data-tv-i18n-zh"), attributes
        else:
            assert key is None or key in translated, key
    assert 'data-tv-i18n=' in html and 'style="color:inherit"' in html
    assert json.dumps(data(), allow_nan=False)


def test_real_core_dto_renders_all_three_axes_with_original_positions_and_no_recalculation():
    import agent_trajviz as tv
    from agent_trajviz.insight.charges import build_charges, build_charges_index
    run = tv.Trajectory.from_steps([{"index": 0, "role": "user", "text_preview": "Controlled request"},
        {"index": 7, "role": "assistant", "tokens": {"total": 30, "input": 10, "output": 20},
         "field_evidence": {f"tokens.{field}": {"status": "observed", "basis": "fixture", "source_refs": []}
                            for field in ("total", "input", "output")}}])
    index = build_charges_index(run)
    selected = terms()
    bindings = {"schema_version": 1, "usage_snapshot_sha256": index.sha256, "pricing_id": selected.pricing_id,
        "pricing_version": selected.pricing_version, "terms_sha256": selected.sha256,
        "selections": [{"rule_id": "rule-1", "positions": [1]}]}
    for group in ("task", "context", "operation"):
        value = build_charges(run, terms=selected, bindings=bindings, group_by=group, index=index)
        before = copy.deepcopy(value)
        body = render_charges(value, epoch="exact")
        assert value["modeled"]["complete_amount"] == "0.000001"
        assert "0.000001" in body and "Source-exact identity" not in body
        assert "#tv-position-1" in body and "#tv-position-7" not in body
        assert "Explicit user selection" in body and "Reconciled" in body
        assert render_pricing_bindings_discovery(value, epoch="exact")
        assert value == before


def test_all_core_reason_codes_are_authored_localizable_explanations():
    from agent_trajviz.insight.charges import REASON_CODES
    from agent_trajviz.insight.presenters.charges import LABELS
    translated = {**catalog(), **ZH_CN}
    for code in REASON_CODES:
        assert code in LABELS, code
        assert LABELS[code] in translated, code
