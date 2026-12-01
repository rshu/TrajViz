"""Pricing selections stay on their original snapshot and terms revision."""
from __future__ import annotations

from copy import deepcopy

import pytest

from agent_trajviz.insight.pricing_bindings import PricingBindingsError, resolve_pricing_bindings, validate_pricing_bindings
from agent_trajviz.insight.pricing_terms import validate_pricing_terms


def _terms(rate="0.2"):
    return validate_pricing_terms({
        "schema_version": 1, "pricing_id": "internal", "pricing_version": "2026-12", "currency": "USD",
        "rules": [{"rule_id": rule, "provider_id": "local", "model_id": rule,
                   "metering": {"input": "uniform", "output": "uniform"},
                   "rates_per_million": {"input": rate, "output": "1"}} for rule in ("writer", "reader")],
    })


def _receipt(terms):
    return {"schema_version": 1, "usage_snapshot_sha256": "a" * 64, "pricing_id": terms.pricing_id,
            "pricing_version": terms.pricing_version, "terms_sha256": terms.sha256, "selections": [
                {"rule_id": "writer", "positions": [6, 3], "allow_outside_period": True},
                {"rule_id": "reader", "positions": [2]},
            ]}


def test_pricing_bindings_normalize_and_pin_rule_selections():
    terms = _terms()
    source = _receipt(terms)
    bindings = validate_pricing_bindings(source)
    assert [entry.positions for entry in bindings.selections] == [(2,), (3, 6)]
    assert validate_pricing_bindings(bindings.to_dict()).sha256 == bindings.sha256
    source["selections"][0]["positions"].append(15)
    selections = resolve_pricing_bindings(bindings, terms, "a" * 64, {0, 2, 3, 6, 9})
    assert {position: rule.rule_id for position, (rule, _) in selections.items()} == {2: "reader", 3: "writer", 6: "writer"}
    assert not selections[2][1].allow_outside_period
    assert selections[6][1].allow_outside_period


@pytest.mark.parametrize(("case", "code"), [
    ("snapshot", "stale_usage_snapshot"), ("rate", "stale_terms_revision"),
    ("eligibility", "ineligible_position"), ("rule", "unknown_rule"),
    ("collision", "conflicting_positions"), ("boolean", "invalid_position"),
    ("spread", "invalid_position"), ("version", "unsupported_version"),
])
def test_pricing_bindings_reject_incompatible_selections_atomically(case, code):
    terms = _terms()
    value = deepcopy(_receipt(terms))
    hash_value, eligible = "a" * 64, {2, 3, 6}
    if case == "snapshot":
        hash_value = "b" * 64
    elif case == "rate":
        terms = _terms("0.3")
    elif case == "eligibility":
        eligible.remove(6)
    elif case == "rule":
        value["selections"][0]["rule_id"] = "unknown"
    elif case == "collision":
        value["selections"][0]["positions"].append(2)
    elif case == "boolean":
        value["selections"][0]["positions"].append(True)
    elif case == "spread":
        value["selections"][0]["positions"].append(2**53)
    else:
        value["schema_version"] = True
    with pytest.raises(PricingBindingsError) as exc:
        resolve_pricing_bindings(value, terms, hash_value, eligible)
    assert exc.value.code == code
