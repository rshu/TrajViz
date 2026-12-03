"""Native recorded money stays scoped, precise and separate from pricing."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.pricing_capture import (
    amount_decimal, capture_opencode_message, charge_evidence, is_converter_charge_evidence,
    recorded_charge, validate_charge_evidence,
)
from test_opencode_v2 import capture as v2_capture
from test_pi_sessions import _branched, _header, _message


def _facts(run):
    return [fact for step in run.steps for fact in step.get("_charge_evidence", {}).get("facts", [])]


def _write(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return path


def _jsonl(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


@pytest.mark.parametrize("value,amount,precision", [
    (0, "0", "exact_integer"), (17, "17", "exact_integer"), ("0.1000", "0.1", "decimal_lexeme"),
    ("0.000000000000000000000000001", "0.000000000000000000000000001", "decimal_lexeme"),
    (0.1, "0.1", "binary_float_import"), (1e-9, "0.000000001", "binary_float_import"),
    (False, None, "unknown"), (-1, None, "unknown"), (float("nan"), None, "unknown"),
    (float("inf"), None, "unknown"), ("1e-9", None, "unknown"), (" 0.1", None, "unknown"),
    (10**1000, None, "unknown"), (None, None, "unknown"),
])
def test_native_decimal_conversion_preserves_zero_and_labels_float_precision(value, amount, precision):
    assert amount_decimal(value) == (amount, precision)


def _atif():
    return {"schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "shared",
            "agent": {"name": "Recorded", "version": "1"}, "steps": [
                {"step_id": 1, "source": "user", "message": "Inspect captured work"},
                {"step_id": 2, "source": "agent", "message": "Free source event", "metrics": {"cost_usd": 0}},
                {"step_id": 3, "source": "agent", "message": "No monetary counter"},
                {"step_id": 4, "source": "agent", "message": "Copied history", "is_copied_context": True,
                 "metrics": {"cost_usd": 0.1}},
                {"step_id": 5, "source": "agent", "message": "Current reply", "metrics": {"cost_usd": 0.2}},
            ], "final_metrics": {"total_cost_usd": 0.3}, "subagent_trajectories": [{
                "schema_version": "ATIF-v1.8", "trajectory_id": "child", "session_id": "shared",
                "agent": {"name": "Worker", "version": "1"},
                "steps": [{"step_id": 1, "source": "agent", "message": "Child reply", "metrics": {"cost_usd": 0.1}}],
                "final_metrics": {"total_cost_usd": 0.1},
            }]}


def test_atif_steps_and_document_summaries_have_separate_exact_scopes(tmp_path):
    run = tv.load(_write(tmp_path / "atif.json", _atif()))
    facts = _facts(run)
    assert [fact["amount_decimal"] for fact in facts] == ["0", "0.1", "0.2", "0.1"]
    assert all(fact["currency"] == "USD" and fact["currency_basis"] == "native_profile" for fact in facts)
    assert facts[0]["precision"] == "exact_integer" and facts[1]["precision"] == "binary_float_import"
    assert facts[1]["copied_context"] is True and facts[1]["participates_in_current_recording"] is False
    assert facts[0]["source_refs"][0]["json_pointer"] == "/steps/1/metrics/cost_usd"
    assert facts[-1]["source_refs"][0]["json_pointer"] == "/subagent_trajectories/0/steps/0/metrics/cost_usd"
    summaries = run.raw["_charge_evidence"]["facts"]
    assert [fact["amount_decimal"] for fact in summaries] == ["0.3", "0.1"]
    assert len({fact["scope_identity"]["document_pointer"] for fact in summaries}) == 2
    assert all(fact["kind"] == "source_aggregate" and fact["accounting_scope"] == "document_summary"
               and fact["covered_positions"] is None and fact["includes_children"] is None
               and not fact["participates_in_current_recording"] for fact in summaries)


@pytest.mark.parametrize("part_cost", [0, 0.2])
def test_opencode_message_and_finish_costs_do_not_infer_currency_or_alias_equivalence(tmp_path, part_cost):
    raw = {"info": {"id": "source-session"}, "messages": [
        {"info": {"id": "user", "role": "user"}, "parts": [{"type": "text", "text": "Inspect data"}]},
        {"info": {"id": "answer", "sessionID": "source-session", "role": "assistant", "cost": 0},
         "parts": [{"type": "step-finish", "id": "native-finish", "cost": part_cost}]},
        {"info": {"id": "missing", "role": "assistant"}, "parts": []},
    ]}
    run = tv.load(_write(tmp_path / "opencode.json", raw), format="opencode")
    facts = _facts(run)
    assert len(facts) == 2  # Equal values are still two separate observations.
    assert facts[0]["amount_decimal"] == "0"
    assert facts[1]["amount_decimal"] == str(part_cost)
    assert facts[0]["overlap_group"] == facts[1]["overlap_group"]
    assert all(fact["currency"] is None and fact["currency_basis"] == "unknown" and fact["alias_status"] == "unknown" for fact in facts)
    assert [fact["source_refs"][0]["json_pointer"] for fact in facts] == [
        "/messages/1/info/cost", "/messages/1/parts/0/cost",
    ]


def test_opencode_flat_cost_is_captured_before_normalization_and_idle_removal(tmp_path):
    raw = {"info": {"id": "flat", "version": "1.0"}, "messages": [
        {"type": "idle"}, {"type": "assistant", "id": "answer", "text": "Recorded", "cost": "0.1000"},
    ]}
    run = tv.load(_write(tmp_path / "flat.json", raw), format="opencode")
    fact, = _facts(run)
    assert fact["amount_decimal"] == "0.1" and fact["precision"] == "decimal_lexeme"
    assert fact["source_refs"][0]["raw_index"] == 1
    assert fact["source_refs"][0]["json_pointer"] == "/messages/1/cost"


def test_recent_opencode_records_capture_original_content_cost_locations(tmp_path):
    raw = v2_capture()
    raw["messages"][1]["cost"] = 0.125
    raw["messages"][1]["content"].append({"type": "step-finish", "id": "finish", "cost": 0.25})
    run = tv.load(_write(tmp_path / "v2.json", raw))
    assert [fact["amount_decimal"] for fact in _facts(run)] == ["0.125", "0.25"]
    assert [fact["source_refs"][0]["json_pointer"] for fact in _facts(run)] == [
        "/messages/1/cost", "/messages/1/content/3/cost",
    ]
    assert run.metrics["tokens"]["total"] == 39


def test_repeated_opencode_metadata_conversion_keeps_original_v2_charge_locations():
    from agent_trajviz.insight.formats.opencode import _convert_opencode_metadata

    raw = v2_capture()
    raw["messages"][1]["cost"] = "0.1000"
    _convert_opencode_metadata(raw, capture_charges=True)
    first = copy.deepcopy(raw["messages"][1]["info"]["_charge_evidence"])
    _convert_opencode_metadata(raw, capture_charges=True)
    assert raw["messages"][1]["info"]["_charge_evidence"] == first
    assert first["facts"][0]["source_refs"][0]["json_pointer"] == "/messages/1/cost"


def test_malformed_native_display_id_does_not_replace_exact_charge_location_or_abort_import():
    captured = capture_opencode_message({"info": {"id": 123, "sessionID": [], "cost": 0.1}, "parts": []}, raw_index=7)
    fact, = captured["facts"]
    assert fact["scope_identity"]["message_id"] is None and fact["scope_identity"]["session_id"] is None
    assert fact["amount_decimal"] == "0.1"
    assert fact["source_refs"] == [{"raw_index": 7, "json_pointer": "/messages/7/info/cost"}]


@pytest.mark.parametrize("filename", ["icode_minimal.json", "codearts_minimal.json", "codeagent_minimal.json"])
def test_shared_metadata_helpers_do_not_declare_opencode_charges_for_other_formats(filename):
    run = tv.load(Path(__file__).parent / "fixtures" / filename)
    assert not any("_charge_evidence" in step for step in run.steps)
    for include_raw in (False, True):
        restored = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
        assert restored.metrics["tokens"] == run.metrics["tokens"]
        assert not _facts(restored)


def test_pi_active_branch_cost_is_not_the_all_history_reference_amount(tmp_path):
    events = _branched()
    run = tv.load(_jsonl(tmp_path / "pi.jsonl", events))
    active, = _facts(run)
    assert run.metrics["tokens"]["total"] == 30
    assert active["amount_decimal"] == "0.03" and active["currency"] is None
    assert active["source_refs"][0]["raw_index"] == 4
    assert active["source_refs"][0]["json_pointer"] == "/message/usage/cost/total"
    aggregate, = run.raw["_charge_evidence"]["facts"]
    assert aggregate["amount_decimal"] == "0.15"
    assert aggregate["accounting_scope"] == "whole_session_all_branches"
    assert aggregate["status"] == "derived" and aggregate["precision"] == "binary_float_import"
    assert aggregate["participates_in_current_recording"] is False and aggregate["includes_children"] is None
    assert aggregate["covered_positions"] is None and aggregate["currency"] is None
    assert run.raw["metadata"]["pi_session_usage"]["tokens"]["total"] == 150
    assert run.raw["_pi_entries"] == events


def test_pi_stream_progress_does_not_duplicate_final_charge(tmp_path):
    message = _message("ignored", None, "Final answer", total=10)["message"]
    progress = copy.deepcopy(message)
    progress["usage"]["cost"]["total"] = 999
    rows = [_header(), {"type": "message_start", "message": progress},
            {"type": "message_update", "message": progress}, {"type": "message_end", "message": message},
            {"type": "turn_end", "message": progress}, {"type": "agent_end", "messages": [progress]}]
    run = tv.load(_jsonl(tmp_path / "stream.jsonl", rows))
    fact, = _facts(run)
    assert fact["amount_decimal"] == "0.01" and fact["source_refs"][0]["raw_index"] == 3
    assert run.metrics["tokens"]["total"] == 10


def test_pi_charge_only_final_event_survives_without_inventing_usage(tmp_path):
    rows = [_header(), {"type": "message", "id": "cost-only", "message": {
        "role": "assistant", "content": [], "usage": {"cost": {"total": 0}},
    }}]
    run = tv.load(_jsonl(tmp_path / "cost-only.jsonl", rows))
    fact, = _facts(run)
    assert fact["amount_decimal"] == "0" and fact["status"] == "observed"
    assert len(run.steps) == 1
    assert run.steps[0]["field_evidence"]["tokens.total"]["status"] == "unavailable"


@pytest.mark.parametrize("source", ["atif", "opencode", "pi"])
@pytest.mark.parametrize("include_raw", [False, True])
def test_native_facts_and_reference_summaries_survive_source_deleted_replay(tmp_path, monkeypatch, source, include_raw):
    path = tmp_path / (source + (".jsonl" if source == "pi" else ".json"))
    if source == "atif":
        _write(path, _atif())
    elif source == "opencode":
        raw = v2_capture()
        raw["messages"][1]["cost"] = 0.1
        _write(path, raw)
    else:
        _jsonl(path, _branched())
    run = tv.load(path, format=source)
    facts, summary = _facts(run), run.raw.get("_charge_evidence")
    snapshot = run.to_dict(include_raw=include_raw)
    path.unlink()

    def no_read(*args, **kwargs):
        raise AssertionError("Charge replay must use the portable snapshot only")

    monkeypatch.setattr(Path, "read_text", no_read)
    monkeypatch.setattr(Path, "read_bytes", no_read)
    restored = tv.Trajectory.from_dict(snapshot)
    assert _facts(restored) == facts
    assert restored.raw.get("_charge_evidence") == summary
    assert restored.metrics["tokens"] == run.metrics["tokens"]


def test_untrusted_charge_slots_cannot_replace_converter_facts(tmp_path):
    raw = v2_capture()
    forged = {"schema_version": 1, "producer": "atif", "facts": [{"amount_decimal": "999", "currency": "USD"}]}
    raw["_charge_evidence"] = forged
    raw["messages"][1]["_charge_evidence"] = forged
    raw["messages"][1]["cost"] = 0.1
    run = tv.load(_write(tmp_path / "forged.json", raw))
    fact, = _facts(run)
    assert fact["amount_decimal"] == "0.1" and fact["currency"] is None
    assert not run.raw.get("_charge_evidence", {}).get("facts")


def _fact(**changes):
    return recorded_charge("0.3", producer="opencode", kind="source_step_charge", basis="opencode.message_cost",
                           accounting_scope="loaded_row", scope_identity={"message_id": "native"},
                           source_refs=[{"raw_index": 0, "json_pointer": "/messages/0/info/cost"}], **changes)


@pytest.mark.parametrize("mutate", [
    lambda item: item.update(schema_version=2),
    lambda item: item.update(producer="atif"),
    lambda item: item["facts"][0].update(amount_decimal="NaN"),
    lambda item: item["facts"][0].update(currency="USD"),
    lambda item: item["facts"][0].update(covered_positions=[True]),
    lambda item: item["facts"][0].update(participates_in_current_recording="yes"),
    lambda item: item["facts"][0].update(includes_children=1),
    lambda item: item["facts"][0]["source_refs"][0].update(path="/private/not-authorized"),
    lambda item: item["facts"][0]["scope_identity"].update(document_pointer="/bad~2pointer"),
])
def test_portable_charge_validator_is_strict_bounded_and_non_mutating(mutate):
    original = charge_evidence(producer="opencode", facts=[_fact()])
    incoming = copy.deepcopy(original)
    mutate(incoming)
    before = copy.deepcopy(incoming)
    with pytest.raises(ValueError, match="Invalid recorded charge evidence"):
        validate_charge_evidence(incoming)
    assert incoming == before and validate_charge_evidence(original)["facts"][0]["amount_decimal"] == "0.3"


def test_converter_receipt_does_not_survive_json_as_native_authority():
    native = charge_evidence(producer="opencode", facts=[_fact()])
    assert is_converter_charge_evidence(native)
    assert not is_converter_charge_evidence(json.loads(json.dumps(native)))
    assert not is_converter_charge_evidence(validate_charge_evidence(native))


def test_capture_byte_and_count_limits_report_omitted_facts():
    facts = [recorded_charge(0, producer="opencode", kind="source_component_charge", basis="opencode.step_finish_cost",
                             accounting_scope="loaded_row", scope_identity={"message_id": "中" * 4096, "native_charge_id": str(i)},
                             source_refs=[{"raw_index": i, "message_id": "文" * 4096}]) for i in range(100)]
    result = charge_evidence(producer="opencode", facts=facts)
    assert 0 < len(result["facts"]) < 64
    assert result["truncated_facts"] == len(facts) - len(result["facts"])
    assert len(json.dumps(result, ensure_ascii=True)) < 1_048_576
