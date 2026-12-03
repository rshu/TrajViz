"""Explicit local terms, exact decimal normalization and immutable receipts."""
from __future__ import annotations

import copy
from dataclasses import FrozenInstanceError
from datetime import UTC, datetime
from decimal import Decimal, localcontext
import hashlib
import json
import os
from unittest.mock import patch

from jsonschema import Draft202012Validator, FormatChecker, ValidationError
import pytest

from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight.pricing_terms import (
    MAX_BYTES, MAX_RULES, PricingPeriod, PricingRule, PricingTerms, PricingTermsError,
    canonical_rate, ensure_pricing_revision_compatible, load_pricing_terms,
    pricing_terms_schema, validate_pricing_terms,
)


def rule(**overrides):
    return {"rule_id": "example", "provider_id": "Provider", "model_id": "Model/v1",
            "metering": {"input": "uniform", "output": "uniform"},
            "rates_per_million": {"input": "0.1000", "output": "0"}, **overrides}


def document(**overrides):
    return {"schema_version": 1, "pricing_id": "local-scenario", "pricing_version": "v1", "currency": "USD",
            "rules": [rule()], **overrides}


def assert_invalid(value, code=None):
    with pytest.raises(PricingTermsError) as caught:
        validate_pricing_terms(value)
    assert isinstance(caught.value, (TrajVizError, ValueError))
    if code:
        assert caught.value.code == code
    return caught.value


def test_canonical_hash_normalizes_decimal_defaults_order_and_aware_offsets():
    original = document(effective_period={"start": "2026-01-01T08:00:00+08:00", "end": "2027-01-01T00:00:00Z"},
                        provenance={"source": "https://example.invalid/never-fetched", "notes": "Local terms"})
    before = copy.deepcopy(original)
    terms = validate_pricing_terms(original)
    canonical = terms.to_dict()
    assert canonical["rules"][0]["rates_per_million"] == {"input": "0.1", "output": "0"}
    assert canonical["rules"][0]["display_decimals"] == 6
    assert canonical["effective_period"]["start"] == "2026-01-01T00:00:00Z"
    assert terms.sha256 == hashlib.sha256(terms.to_json().encode("ascii")).hexdigest()
    assert validate_pricing_terms(canonical).sha256 == terms.sha256
    assert validate_pricing_terms(json.loads(terms.to_json(indent=2))).sha256 == terms.sha256
    assert original == before


def test_rules_and_nested_mappings_are_frozen_and_output_is_independent():
    data = document()
    terms = validate_pricing_terms(data)
    data["rules"][0]["rates_per_million"]["input"] = "99"
    assert terms.rules[0].rates_per_million["input"] == "0.1"
    with pytest.raises(FrozenInstanceError):
        terms.currency = "EUR"
    with pytest.raises(TypeError):
        terms.rules[0].metering["input"] = "includes_cache"
    with pytest.raises(TypeError):
        terms.rules[0].rates_per_million["input"] = "9"
    with pytest.raises(TypeError):
        terms.provenance["new"] = "value"
    output = terms.to_dict()
    output["rules"][0]["metering"]["input"] = "changed"
    assert terms.rules[0].metering["input"] == "uniform"
    assert hash(terms) == hash(validate_pricing_terms(terms.to_dict()))
    assert hash(terms.rules[0]) == hash(validate_pricing_terms(terms.to_dict()).rules[0])


def test_missing_rate_is_not_explicit_zero():
    absent = validate_pricing_terms(document(rules=[rule(rates_per_million={})]))
    zero = validate_pricing_terms(document(rules=[rule(rates_per_million={"input": "0.000"})]))
    assert "input" not in absent.rules[0].rates_per_million
    assert zero.rules[0].rates_per_million["input"] == "0"
    assert absent.sha256 != zero.sha256


@pytest.mark.parametrize("value,expected", [("0", "0"), ("0.000", "0"), ("1.00", "1"), ("12.3400", "12.34"),
                                             ("0.000000000000000001", "0.000000000000000001"),
                                             ("123456789012345678901234.123456789012345678", "123456789012345678901234.123456789012345678")])
def test_decimal_strings_are_exact_independent_of_current_decimal_context(value, expected):
    with localcontext() as context:
        context.prec = 3
        assert canonical_rate(value) == expected
        terms = validate_pricing_terms(document(rules=[rule(rates_per_million={"input": value})]))
        assert terms.rules[0].rates_per_million["input"] == expected


@pytest.mark.parametrize("value", [0, 0.0, True, None, Decimal("0.1"), "-0", "-1", "+1", "1e-6", "NaN", "Infinity",
                                   ".1", "1.", "00", "01.2", " 0.1", "0.1 ", "0.1\n", "١", "1" * 25,
                                   "0." + "1" * 19, {}, []])
def test_unsupported_rate_values_fail_without_coercion(value):
    with pytest.raises(PricingTermsError) as caught:
        canonical_rate(value)
    assert caught.value.code == "invalid_rate"


@pytest.mark.parametrize("input_mode,input_keys", [("uniform", {"input"}), ("includes_cache", {"fresh_input", "cache_read", "cache_write"}),
                                                   ("excludes_cache", {"fresh_input", "cache_read", "cache_write"}),
                                                   ("includes_cache_read", {"fresh_input", "cache_read"})])
@pytest.mark.parametrize("output_mode,output_keys", [("uniform", {"output"}), ("includes_reasoning", {"output", "reasoning"}),
                                                     ("excludes_reasoning", {"output", "reasoning"})])
def test_all_metering_profiles_allow_only_their_disjoint_rate_categories(input_mode, input_keys, output_mode, output_keys):
    # The bundled schema and the validator accept the same rate categories for every profile.
    validator = Draft202012Validator(pricing_terms_schema(), format_checker=FormatChecker())
    keys, metering = input_keys | output_keys, {"input": input_mode, "output": output_mode}
    declared = document(rules=[rule(metering=metering, rates_per_million=dict.fromkeys(keys, "1"))])
    validator.validate(declared)
    terms = validate_pricing_terms(declared)
    assert set(terms.rules[0].rates_per_million) == keys
    for key in {"input", "fresh_input", "cache_read", "cache_write", "output", "reasoning"} - keys:
        undeclared = document(rules=[rule(metering=metering, rates_per_million={key: "0"})])
        assert_invalid(undeclared, "invalid_metering")
        with pytest.raises(ValidationError):
            validator.validate(undeclared)


@pytest.mark.parametrize("metering", [{}, {"input": "uniform"}, {"input": [], "output": "uniform"},
                                      {"input": "uniform", "output": {}}, {"input": "guess", "output": "uniform"},
                                      {"input": "uniform", "output": "uniform", "script": "not executed"}])
def test_unknown_or_malformed_metering_cannot_become_formulas(metering):
    assert_invalid(document(rules=[rule(metering=metering)]), "invalid_metering")


def test_exact_matching_has_no_alias_case_or_default_fallback():
    terms = validate_pricing_terms(document())
    assert terms.match("Provider", "Model/v1") is terms.rule("example")
    assert terms.match("provider", "Model/v1") is None
    assert terms.match("Provider", "Model") is None
    assert terms.match("Provider", "Model/v2") is None
    assert terms.rule("Example") is None
    assert terms.rule(None) is None
    assert terms.match({}, []) is None
    for value in ("*", "Model/*", "Model?", "", " Provider", "Provider\n"):
        assert_invalid(document(rules=[rule(provider_id=value)]))


def test_duplicate_ids_and_duplicate_exact_identity_are_both_rejected():
    assert_invalid(document(rules=[rule(), rule(provider_id="Another")]), "duplicate_rule")
    assert_invalid(document(rules=[rule(), rule(rule_id="different", rates_per_million={"input": "8"})]), "duplicate_identity")
    valid = validate_pricing_terms(document(rules=[rule(), rule(rule_id="different", model_id="Other")]))
    reordered = validate_pricing_terms(document(rules=list(reversed([rule(), rule(rule_id="different", model_id="Other")]))))
    assert valid.sha256 == reordered.sha256


def test_revision_conflict_is_explicit_and_has_no_global_registry():
    first = validate_pricing_terms(document())
    different = validate_pricing_terms(document(rules=[rule(rates_per_million={"input": "2"})]))
    ensure_pricing_revision_compatible(first, validate_pricing_terms(first.to_dict()))
    with pytest.raises(PricingTermsError) as caught:
        ensure_pricing_revision_compatible(first, different)
    assert caught.value.code == "revision_conflict"
    ensure_pricing_revision_compatible(first, validate_pricing_terms(document(pricing_version="v2")))
    assert first.rules[0].rates_per_million["input"] == "0.1"


def test_periods_are_aware_normalized_and_end_exclusive_without_current_date():
    period = PricingPeriod("2026-01-01T08:00:00.123400+08:00", "2026-01-02T00:00:00Z")
    assert period.start == "2026-01-01T00:00:00.1234Z"
    assert period.contains("2026-01-01T00:00:00.1234Z")
    assert period.contains(datetime(2026, 1, 1, 12, tzinfo=UTC))
    assert not period.contains("2026-01-02T00:00:00Z")
    assert not period.contains("2025-12-31T23:59:59Z")
    assert PricingPeriod(end="2026-01-02T00:00:00Z").contains("1900-01-01T00:00:00Z")
    with pytest.raises(PricingTermsError):
        period.contains(datetime(2026, 1, 1))


@pytest.mark.parametrize("period", [{}, {"start": None, "end": None}, {"start": "2026-01-01"},
                                    {"start": "2026-01-01T00:00:00"}, {"start": "2026-02-30T00:00:00Z"},
                                    {"start": "2026-01-01T00:00:00.1234567Z"},
                                    {"start": "2026-01-01T00:00:00+01:60"},
                                    {"start": "2026-01-01T00:00:00-00:00"},
                                    {"start": "2026-01-01T00:00:00Z", "end": "2026-01-01T01:00:00+01:00"},
                                    {"start": "2027-01-01T00:00:00Z", "end": "2026-01-01T00:00:00Z"},
                                    {"start": "2026-01-01T00:00:00Z", "zone": "local"}, [], True])
def test_invalid_periods_fail_closed(period):
    assert_invalid(document(effective_period=period), "invalid_period")


@pytest.mark.parametrize("value", [0, 2, True, "1", 1.0, None])
def test_versions_are_exact_integer_one(value):
    assert_invalid(document(schema_version=value), "unsupported_version")


@pytest.mark.parametrize("field,value", [("currency", "usd"), ("currency", "$"), ("currency", "USDD"),
                                          ("pricing_id", ""), ("pricing_version", "\n"), ("extra", "ignored"),
                                          ("provenance", {"label": {"nested": "unsupported"}})])
def test_unknown_fields_currency_and_identifiers_are_not_inferred(field, value):
    assert_invalid(document(**{field: value}))


def test_direct_frozen_constructors_do_not_bypass_validation():
    with pytest.raises(PricingTermsError):
        PricingRule("r", "p", "m", {"input": "uniform", "output": "uniform"}, {"input": 0.1})
    with pytest.raises(PricingTermsError):
        PricingTerms("local", "v1", "USD", ())
    with pytest.raises(PricingTermsError):
        PricingTerms("local", "v1", "usd", (PricingRule("r", "p", "m", {"input": "uniform", "output": "uniform"}, {}),))


def test_pure_mapping_validation_never_reads_paths_or_urls():
    data = document(provenance={"url": "https://example.invalid/prices", "path": "/not/read/prices.json"})
    with patch("builtins.open", side_effect=AssertionError("no reads")), patch("os.open", side_effect=AssertionError("no reads")), \
         patch("socket.socket", side_effect=AssertionError("no network")):
        terms = validate_pricing_terms(data)
        assert load_pricing_terms(data).sha256 == terms.sha256
    assert terms.provenance["path"] == "/not/read/prices.json"


def test_json_local_round_trip_relocated_path_has_same_canonical_digest(tmp_path):
    first = tmp_path / "prices.json"
    second = tmp_path / "another.txt"
    first.write_text(json.dumps(document(), indent=2))
    second.write_bytes(b"\xef\xbb\xbf" + json.dumps(document()).encode())
    assert load_pricing_terms(first).sha256 == load_pricing_terms(str(second)).sha256
    assert load_pricing_terms(first).sha256 == validate_pricing_terms(document()).sha256


@pytest.mark.parametrize("text", [
    '{"schema_version":1,"schema_version":1}',
    '{"schema_version":1,"rules":[{"rates_per_million":{"input":"0","input":"1"}}]}',
    '{"provenance":{"a":"one","\\u0061":"two"}}',
])
def test_duplicate_json_keys_rejected_at_every_depth(tmp_path, text):
    source = tmp_path / "duplicate.json"
    source.write_text(text)
    with pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(source)
    assert caught.value.code == "duplicate_key"


@pytest.mark.parametrize("text", ['{"value":NaN}', '{"value":Infinity}', 'not JSON', '{', '[]'])
def test_invalid_or_nonobject_json_never_becomes_terms(tmp_path, text):
    source = tmp_path / "invalid.json"
    source.write_text(text)
    with pytest.raises(PricingTermsError):
        load_pricing_terms(source)


@pytest.mark.parametrize("source", ["https://example.invalid/prices.json", "file:///tmp/prices.json", "//server/share/prices.json", r"\\server\share\prices.json"])
def test_remote_or_uri_sources_rejected_before_open(source):
    with patch("os.open", side_effect=AssertionError("no opens")), patch("os.lstat", side_effect=AssertionError("no stats")), \
            pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(source)
    assert caught.value.code == "not_local_path"


def test_file_and_mapping_resource_limits_are_enforced_before_expensive_work(tmp_path):
    source = tmp_path / "oversized.json"
    source.write_bytes(b" " * (MAX_BYTES + 1))
    with patch("os.open", side_effect=AssertionError("no oversized read")), pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(source)
    assert caught.value.code == "size_limit"
    for value in (document(provenance={"notes": "x" * (MAX_BYTES + 1)}), document(rules=[rule()] * (MAX_RULES + 1))):
        with pytest.raises(PricingTermsError):
            validate_pricing_terms(value)
    cyclic = document()
    cyclic["provenance"] = cyclic
    assert_invalid(cyclic)
    source.write_text('[' * 100 + '0' + ']' * 100)
    with pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(source)
    assert caught.value.code == "size_limit"


def _split_rule(number, rates, **overrides):
    return rule(rule_id=f"rule-{number}", model_id=f"Model/{number}",
                metering={"input": "excludes_cache", "output": "excludes_reasoning"},
                rates_per_million=dict.fromkeys(rates, "1.25"), **overrides)


def test_node_budget_admits_every_document_within_the_rule_limit():
    schema = pricing_terms_schema()
    rates = ("fresh_input", "cache_read", "cache_write", "output", "reasoning")  # the largest disjoint rate set
    provenance = {f"source-{number}": "Local terms" for number in range(schema["properties"]["provenance"]["maxProperties"])}
    maximal = document(rules=[_split_rule(number, rates, display_decimals=2) for number in range(MAX_RULES)],
                       effective_period={"start": "2026-01-01T00:00:00Z", "end": "2027-01-01T00:00:00Z"},
                       provenance=provenance)
    # Every field the contract accepts is set, so a new optional field must fit the budget too.
    assert set(maximal) == set(schema["properties"])
    assert set(maximal["rules"][0]) == set(schema["properties"]["rules"]["items"]["properties"])
    Draft202012Validator(schema, format_checker=FormatChecker()).validate(maximal)
    terms = validate_pricing_terms(maximal)
    assert len(terms.rules) == MAX_RULES
    assert validate_pricing_terms(terms.to_dict()).sha256 == terms.sha256
    four_rates = [_split_rule(number, rates[:4]) for number in range(MAX_RULES + 1)]
    assert len(validate_pricing_terms(document(rules=four_rates[:769])).rules) == 769
    assert_invalid(document(rules=four_rates), "invalid_terms")


def test_exact_file_byte_boundary_is_allowed(tmp_path):
    source = tmp_path / "boundary.json"
    data = json.dumps(document()).encode()
    source.write_bytes(data + b" " * (MAX_BYTES - len(data)))
    assert load_pricing_terms(source).pricing_id == "local-scenario"


def test_loading_detects_a_source_mutated_during_held_descriptor_read(tmp_path):
    source = tmp_path / "prices.json"
    source.write_text(json.dumps(document()))
    original_read = os.read
    changed = False

    def changing_read(descriptor, count):
        nonlocal changed
        data = original_read(descriptor, count)
        if not changed:
            changed = True
            with source.open("ab") as handle:
                handle.write(b" ")
        return data

    with patch("os.read", side_effect=changing_read), pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(source)
    assert caught.value.code == "source_changed"


def test_directory_symlink_and_fifo_are_not_read(tmp_path):
    with pytest.raises(PricingTermsError):
        load_pricing_terms(tmp_path)
    source = tmp_path / "prices.json"
    source.write_text(json.dumps(document()))
    link = tmp_path / "link.json"
    try:
        link.symlink_to(source)
    except (OSError, NotImplementedError):
        return
    with pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(link)
    assert caught.value.code == "not_local_path"
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "fifo.json"
        os.mkfifo(fifo)
        with pytest.raises(PricingTermsError):
            load_pricing_terms(fifo)


def test_fixed_safe_error_does_not_echo_recorded_values_or_paths(tmp_path):
    marker = "CONTROLLED_PRIVATE_TERM_CANARY"
    error = assert_invalid(document(pricing_id=marker, unexpected=marker))
    assert marker not in str(error) and marker not in repr(error)
    with pytest.raises(PricingTermsError) as caught:
        load_pricing_terms(tmp_path / marker)
    assert marker not in str(caught.value) and marker not in repr(caught.value)


def test_bundled_standalone_schema_is_independent_valid_and_not_a_view():
    from agent_trajviz.views import view_schemas
    schema = pricing_terms_schema()
    Draft202012Validator.check_schema(schema)
    assert "pricing_terms" not in view_schemas()
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    validator.validate(document())
    validator.validate(validate_pricing_terms(document()).to_dict())
    for invalid in (document(rules=[rule(rates_per_million={"fresh_input": "1"})]),
                    document(rules=[rule(rates_per_million={"input": 1})]),
                    document(rules=[rule(rates_per_million={"input": "1e-6"})]), document(currency="usd")):
        with pytest.raises(ValidationError):
            validator.validate(invalid)
    schema["properties"].clear()
    assert pricing_terms_schema()["properties"]
