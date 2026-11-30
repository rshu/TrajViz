"""Native evidence records source presence independently of normalized defaults."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_trajviz.insight.native_evidence import (
    STATES, STEP_FIELDS, TOOL_FIELDS, attach_source_refs, capture_step_fields,
    capture_tool_fields, field_evidence, get_field_evidence,
)
from agent_trajviz.insight.telemetry_quality import (
    data_quality, field_observed, public_token_totals, supports, tool_field_observed,
    view_availability,
)


@pytest.mark.parametrize("status", STATES)
def test_constructor_copies_only_bounded_source_coordinates(status):
    source = {"step_position": 3, "workflow_index": None, "raw_index": 7, "session_id": "recording"}
    value = field_evidence(status, basis="recorded_fixture", source_refs=[source])
    source["raw_index"] = 99
    assert value == {"status": status, "basis": "recorded_fixture", "reason": None,
                     "source_refs": [{"step_position": 3, "workflow_index": None, "raw_index": 7,
                                      "session_id": "recording"}]}
    json.dumps(value, allow_nan=False)


@pytest.mark.parametrize("arguments", [
    {"status": []}, {"status": "invented"}, {"basis": ""}, {"basis": None},
    {"basis": "x" * 4097}, {"reason": 3}, {"reason": "x" * 4097},
    {"source_refs": {}}, {"source_refs": [{}] * 257},
    {"source_refs": [{"raw_index": True}]}, {"source_refs": [{"raw_index": -1}]},
    {"source_refs": [{"raw_index": float("nan")}]}, {"source_refs": [{"raw_index": 2**60}]},
    {"source_refs": [{"session_id": 3}]}, {"source_refs": [{"path": "/unrelated/source"}]},
    {"source_refs": [{"step_position": None}]}, {"source_refs": [{"thread_id": None}]},
])
def test_constructor_rejects_invalid_states_and_reference_values(arguments):
    args = {"status": "observed", "basis": "recording", **arguments}
    with pytest.raises((TypeError, ValueError)):
        field_evidence(**args)


@pytest.mark.parametrize("value", [0, 0.0, 12, 12.75])
def test_zero_and_valid_finite_counts_are_observed(value):
    record = {"tokens": {key[7:]: value for key in STEP_FIELDS if key.startswith("tokens.")}}
    assert all(capture_step_fields(record)[key]["status"] == "observed"
               for key in STEP_FIELDS if key.startswith("tokens."))


@pytest.mark.parametrize("value", [None, True, False, -1, float("nan"), float("inf"), -float("inf"), 10**1000, "0", [], {}])
def test_invalid_counts_are_unavailable_without_changing_values(value):
    record = {"tokens": {"input": value}}
    fields = capture_step_fields(record)
    assert fields["tokens.input"]["status"] == "unavailable"
    assert fields["tokens.input"]["reason"] == "invalid_source_value"
    assert record["tokens"]["input"] is value
    assert fields["tokens.output"]["reason"] == "not_recorded"


def test_no_inference_of_total_or_zero_after_source_capture():
    fields = capture_step_fields({"tokens": {"input": 0, "output": 0}})
    assert fields["tokens.input"]["status"] == "observed"
    assert fields["tokens.total"]["status"] == "unavailable"
    old = {"tokens": dict.fromkeys(("input", "output", "total"), 0), "duration": 0}
    assert get_field_evidence(old, "tokens.total")["status"] == "unknown"
    assert get_field_evidence(old, "duration")["status"] == "unknown"


def test_estimated_counts_do_not_relabel_recorded_context_occupancy():
    fields = capture_step_fields({"tokens": {"total": 0, "context_window": 0}},
                                 format_id="cursor", tokens_estimated=True)
    assert fields["tokens.total"]["status"] == "estimated"
    assert fields["tokens.input"]["status"] == "unavailable"
    assert fields["context"]["status"] == "observed"


@pytest.mark.parametrize("record,status", [
    ({"text_preview": ""}, "observed"), ({"parts": [{"type": "text", "text": ""}]}, "observed"),
    ({"parts": [{"type": "reasoning", "text": ""}]}, "observed"),
    ({"parts": [{"type": "compaction", "text": "retained"}]}, "observed"),
    ({"parts": [{"type": "reasoning", "text": "hidden", "hidden": True}]}, "unavailable"),
    ({"parts": [{"type": "reasoning", "text": "hidden", "metadata": {"encrypted": True}}]}, "unavailable"),
    ({"parts": [{"type": "reasoning", "text": "", "observability": "hidden"},
                {"type": "text", "text": "visible"}]}, "partial"),
    ({"parts": [{"type": [], "text": "malformed"}]}, "unavailable"),
    ({"text_preview": None}, "unavailable"), ({}, "unavailable"),
])
def test_text_presence_is_distinct_from_empty_redacted_and_missing(record, status):
    assert capture_step_fields(record)["text"]["status"] == status


@pytest.mark.parametrize("record,status", [
    ({"duration": 0}, "observed"), ({"duration": 2.5}, "observed"),
    ({"time_created_ms": 1000, "time_completed_ms": 1000}, "derived"),
    ({"duration": None, "time_created_ms": 1000, "time_completed_ms": 2000}, "derived"),
    ({"time_created_ms": 2000, "time_completed_ms": 1000}, "unavailable"),
    ({"duration": True}, "unavailable"), ({"duration": float("nan")}, "unavailable"),
    ({"duration": -1, "time_created_ms": 1000, "time_completed_ms": 2000}, "unavailable"),
    ({"time_created_ms": 0, "time_completed_ms": 1000}, "unavailable"),
    ({"time_created_ms": True, "time_completed_ms": 1000}, "unavailable"),
    ({}, "unavailable"),
])
def test_duration_distinguishes_native_interval_and_recorded_clock_difference(record, status):
    assert capture_step_fields(record)["duration"]["status"] == status


def test_empty_tool_values_and_known_zero_runtime_are_observations():
    fields = capture_tool_fields({"input": {}, "output": "", "status": "completed", "duration_ms": 0})
    assert set(fields) == set(TOOL_FIELDS)
    assert all(entry["status"] == "observed" for entry in fields.values())
    assert capture_tool_fields({"time_start": 1000, "time_end": 1000})["duration"]["status"] == "derived"


@pytest.mark.parametrize("field,key,flag", [
    ("tool_inputs", "input", "_input_observed"),
    ("tool_outputs", "output", "_output_observed"),
    ("tool_outputs", "output", "output_available"),
    ("tool_outcomes", "status", "_outcome_observed"),
])
def test_explicit_absence_flags_survive_collector_padding(field, key, flag):
    call = {"input": {}, "output": "", "status": "completed", "metadata": {flag: False}}
    assert capture_tool_fields(call)[field]["status"] == "unavailable"


@pytest.mark.parametrize("value", [None, False, True, 1, float("nan")])
def test_tool_scalar_padding_is_not_claimed_as_source_content(value):
    fields = capture_tool_fields({"input": value, "output": value})
    assert fields["tool_inputs"]["status"] == fields["tool_outputs"]["status"] == "unavailable"
    assert fields["tool_inputs"]["reason"] == "invalid_source_value"


@pytest.mark.parametrize("status", [None, "unknown", "running", "pending", [], {}])
def test_missing_and_nonterminal_tool_outcomes_are_unavailable(status):
    assert capture_tool_fields({"status": status})["tool_outcomes"]["status"] == "unavailable"
    assert capture_tool_fields({"error": "explicit failure"})["tool_outcomes"]["status"] == "observed"


def test_native_source_cannot_promote_arbitrary_telemetry_declarations():
    declaration = {"fields": {key: "observed" for key in (*STEP_FIELDS, *TOOL_FIELDS)}}
    assert capture_tool_fields({"metadata": {"_otel": declaration}}, format_id="codeagent")["tool_outputs"]["status"] == "unavailable"
    assert capture_step_fields({"_otel": declaration}, format_id="custom")["tokens.total"]["status"] == "unavailable"
    assert capture_step_fields({"_otel": declaration}, format_id="otlp")["tokens.total"]["status"] == "observed"


def test_telemetry_reader_preserves_existing_contract_without_native_inference():
    step = {"_otel": {"fields": {"tokens.input": "observed", "tokens.output": "unavailable"},
                      "reasons": {"tokens.output": "redacted"}}}
    assert get_field_evidence(step, "tokens.input")["status"] == "observed"
    assert get_field_evidence(step, "tokens.output")["reason"] == "redacted"
    call = {"metadata": {"_otel": {"fields": {"tool_outputs": "partial"}}}}
    assert get_field_evidence(call, "tool_outputs", tool=True)["status"] == "partial"


@pytest.mark.parametrize("sidecar", [[], None, {"status": []}, {"status": "observed", "basis": ""},
                                     {"status": "observed", "basis": "x", "source_refs": [{"raw_index": True}]}])
def test_malformed_sidecar_cannot_crash_or_promote_field(sidecar):
    record = {"field_evidence": {"tokens.total": sidecar}}
    assert get_field_evidence(record, "tokens.total")["status"] == "unknown"


def test_reading_evidence_returns_independent_metadata():
    record = {"field_evidence": {"text": field_evidence("partial", basis="recording", source_refs=[{"raw_index": 2}])}}
    copied = get_field_evidence(record, "text")
    copied["source_refs"][0]["raw_index"] = 99
    assert record["field_evidence"]["text"]["source_refs"][0]["raw_index"] == 2


def test_ref_enrichment_keeps_native_offsets_and_adds_unambiguous_loaded_coordinates():
    call = {"tool_id": "call-1", "metadata": {"field_evidence": capture_tool_fields({"input": {}, "output": ""})}}
    steps = [{"index": 4, "raw_index": 7, "session_id": "child", "message_id": "msg", "agent": "explorer",
              "source_path": "/snapshot.zip!/capture/child.jsonl", "tool_calls": [call],
              "parts": [{"type": "text", "text": "a"}, call],
              "field_evidence": {"text": field_evidence("observed", basis="recorded_message", source_refs=[{"raw_index": 8}])}}]
    raw = {"_import_manifest": {"members": [
        {"id": "container", "role": "container", "status": "included", "session_id": "child"},
        {"id": "child-member", "role": "child", "status": "included", "name": "capture/child.jsonl", "session_id": "child"},
    ]}}
    with patch.object(Path, "open", side_effect=AssertionError("No source paths may be read")):
        attach_source_refs(steps, raw=raw)
    ref = steps[0]["field_evidence"]["text"]["source_refs"][0]
    assert ref == {"step_position": 0, "workflow_index": 4, "session_id": "child", "thread_id": "explorer",
                   "message_id": "msg", "raw_index": 8, "member_id": "child-member"}
    tool_ref = call["metadata"]["field_evidence"]["tool_inputs"]["source_refs"][0]
    assert (tool_ref["tool_call_index"], tool_ref["part_index"], tool_ref["call_id"]) == (0, 1, "call-1")
    snapshot = copy.deepcopy(steps)
    attach_source_refs(steps, raw=raw)
    assert steps == snapshot


def test_ambiguous_or_unrelated_members_and_duplicate_workflow_ids_stay_unresolved():
    steps = [{"index": 5, "source_path": "/unrelated/same.jsonl", "field_evidence": capture_step_fields({})},
             {"index": 5, "session_id": "ambiguous", "field_evidence": capture_step_fields({})},
             {"index": True, "session_id": "skipped", "field_evidence": capture_step_fields({})}]
    raw = {"_import_manifest": {"members": [
        {"id": "included", "name": "same.jsonl", "status": "included", "role": "parent", "session_id": "ambiguous"},
        {"id": "included-two", "name": "other.jsonl", "status": "included", "role": "child", "session_id": "ambiguous"},
        {"id": "skipped", "name": "skipped.jsonl", "status": "skipped", "role": "child", "session_id": "skipped"},
    ]}}
    attach_source_refs(steps, raw=raw)
    for position, step in enumerate(steps):
        ref = step["field_evidence"]["tokens.total"]["source_refs"][0]
        assert ref["step_position"] == position
        assert ref["workflow_index"] is None
        assert ref["member_id"] is None


def test_native_aggregate_preserves_all_six_counts_and_four_summary_states():
    steps = [{"role": "assistant", "field_evidence": {"tokens.total": field_evidence(state, basis="fixture")}}
             for state in STATES]
    steps.insert(0, {"role": "user", "field_evidence": capture_step_fields({"text_preview": "prompt"})})
    quality = data_quality(steps)
    field = quality["fields"]["tokens.total"]
    assert field["status"] == "partial"
    assert field["total"] == 6
    assert all(field[state] == 1 for state in STATES)
    assert sum(field[state] for state in STATES) == field["total"]
    assert quality["capture_complete"] is None
    assert quality["fields"]["tool_outputs"]["status"] == "unknown"
    assert quality["fields"]["tool_outputs"]["total"] == 0
    assert view_availability("token_usage", quality)["status"] == "partial"


@pytest.mark.parametrize("state,expected", [("observed", "observed"), ("derived", "partial"),
                                            ("estimated", "partial"), ("partial", "partial"),
                                            ("unknown", "unknown"), ("unavailable", "unavailable")])
def test_native_availability_distinguishes_computations_and_missing_data(state, expected):
    step = {"role": "assistant", "field_evidence": {"duration": field_evidence(state, basis="fixture")}}
    quality = data_quality([step])
    assert quality["fields"]["duration"]["status"] == expected
    assert view_availability("step_durations", quality)["status"] == expected


def test_tool_coverage_is_per_call_and_independent_of_step_tokens():
    first = {"metadata": {"field_evidence": capture_tool_fields({"input": {}, "output": "", "status": "completed", "duration_ms": 0})}}
    second = {"metadata": {"field_evidence": capture_tool_fields({"input": {}, "status": "running"})}}
    quality = data_quality([{"role": "assistant", "tool_calls": [first, second]}])
    assert quality["fields"]["tool_inputs"]["status"] == "observed"
    assert quality["fields"]["tool_outputs"]["status"] == "partial"
    assert quality["fields"]["tool_outcomes"]["unavailable"] == 1
    assert quality["fields"]["tool_duration"]["total"] == 2
    assert view_availability("tool_durations", quality)["status"] == "partial"


def test_native_numeric_guards_and_totals_remain_backward_compatible():
    step = {"role": "assistant", "tokens": {"total": 0}, "field_evidence": capture_step_fields({})}
    quality = data_quality([step])
    assert field_observed(step, "tokens.total")
    assert supports([step], "tokens.total")
    assert public_token_totals({"total": 0}, quality) == {"total": 0}
    assert tool_field_observed({"metadata": {}}, "tool_outcomes")
    assert not tool_field_observed({"metadata": {"_outcome_observed": False}}, "tool_outcomes")


def test_invalid_loaded_identities_are_omitted_without_modifying_the_source():
    step = {"index": 2**60, "raw_index": 2**60, "session_id": "x" * 4097,
            "message_id": "x" * 4097, "agent": "x" * 4097,
            "field_evidence": capture_step_fields({"tokens": {"total": 0}})}
    attach_source_refs([step])
    ref = step["field_evidence"]["tokens.total"]["source_refs"][0]
    assert ref["workflow_index"] is ref["raw_index"] is ref["session_id"] is ref["message_id"] is None
    assert ref["thread_id"] == "main"
    assert step["raw_index"] == 2**60 and len(step["message_id"]) == 4097


def test_loaded_positions_are_refreshed_without_overwriting_native_record_offsets():
    step = {"index": 2, "field_evidence": {"text": field_evidence(
        "observed", basis="native", source_refs=[{"step_position": 99, "workflow_index": 99, "raw_index": 7}],
    )}}
    attach_source_refs([step])
    ref = step["field_evidence"]["text"]["source_refs"][0]
    assert (ref["step_position"], ref["workflow_index"], ref["raw_index"]) == (0, 2, 7)
