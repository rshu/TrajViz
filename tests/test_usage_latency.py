"""Full-source reconciliation and latency semantics without clocks or I/O guesses."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.tasks import build_task_usage_ledger
from agent_trajviz.insight.usage_latency import UsageLatencyError, build_usage_latency, build_usage_latency_index


LABELS = {"total": "Total Tokens", "input": "Input Tokens", "output": "Output Tokens", "reasoning": "Reasoning Tokens",
          "cache_read": "Cache Read", "cache_write": "Cache Write"}


def fact(status="observed"):
    return field_evidence(status, basis="controlled_source")


def make_run(count=5, format_id="opencode"):
    run = tv.Trajectory.from_steps([
        {"role": "user" if position in {0, 3} else "assistant", "parts": [{"type": "text", "text": f"Recorded {position}"}],
         "session_id": "root", "id": f"m{position}", "tokens": {"total": 10, "input": 6, "output": 4, "reasoning": 0,
                                                                     "cache_read": 2, "cache_write": 0}}
        for position in range(count)
    ], format=format_id)
    for row in run.steps:
        row["field_evidence"] = {"tokens." + field: fact() for field in LABELS}
        row["field_evidence"]["duration"] = fact("unavailable")
        row["duration"] = row["time_created_ms"] = row["time_completed_ms"] = None
        row["_token_total_observed"] = True
        row["_cache_read_observed"] = True
    for row in run.steps:
        if row["role"] == "user":
            row["tokens"] = dict.fromkeys(LABELS, 0)
    return run


def test_tasks_unassigned_and_contexts_reconcile_with_existing_ledger():
    run = make_run()
    expected = build_task_usage_ledger(run)
    before = copy.deepcopy(run.to_dict())
    index = build_usage_latency_index(run)
    for group in ("task", "context", "operation"):
        value = build_usage_latency(run, group_by=group, index=index)
        assert value["usage"]["ledger"] == expected["usage"]
        assert value["reconciliation"]["status"] == "reconciled"
        assert all(row["difference"] == 0 for row in value["reconciliation"]["task_fields"])
        assert all(row["difference"] == 0 for row in value["reconciliation"]["context_fields"])
        assert value["scope"]["total_source_steps"] == 5
    assert run.to_dict() == before
    rows = build_usage_latency(run, index=index)["rows"]
    assert [row["task_id"] for row in rows] == ["task-1", "task-2", None]
    assert sum(row["usage"]["ledger"]["tokens"] for row in rows) == 30


def test_same_task_relaunch_keeps_child_usage_in_the_task_row():
    spawn = {"tool_name": "task", "metadata": {"sessionId": "child"}}
    root = {"session_id": "root"}
    child = {"session_id": "child", "parent_session_id": "root", "is_sub_agent": True}
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the queue", **root},
        {"role": "assistant", "tokens": {"total": 10}, "tool_calls": [spawn], **root},
        {"role": "assistant", "tokens": {"total": 20}, **child},
        {"role": "assistant", "tokens": {"total": 30}, "tool_calls": [spawn], **root},
        {"role": "assistant", "tokens": {"total": 40}, **child},
    ])
    value = build_usage_latency(run)
    task, unassigned = value["rows"]
    assert task["task_id"] == "task-1" and task["usage"]["ledger"]["tokens"] == 100
    assert task["coverage"]["source_steps"] == 5
    assert unassigned["task_id"] is None and unassigned["usage"]["ledger"]["tokens"] == 0
    assert unassigned["coverage"]["source_steps"] == 0
    assert value["reconciliation"]["status"] == "reconciled"


def test_all_timing_missing_is_null_and_source_backed_zero_remains_zero():
    run = make_run(2)
    missing = build_usage_latency(run)
    assert all(value["value"] is None for value in missing["latency"].values())
    run.steps[1]["duration"] = 0
    run.steps[1]["field_evidence"]["duration"] = fact()
    zero = build_usage_latency(run)
    assert zero["latency"]["session_duration"]["value"] == 0
    assert zero["latency"]["session_duration"]["basis"] == "reported_step_duration_sum"
    assert zero["latency"]["generation_residual"]["value"] == 0
    assert zero["latency"]["output_rate"]["value"] is None
    assert zero["latency"]["session_duration"]["source_refs"][0]["step_position"] == 1


def test_duration_sum_is_not_a_timestamp_span():
    run = make_run(3)
    for row in run.steps[1:]:
        row["duration"] = 2
        row["field_evidence"]["duration"] = fact()
    value = build_usage_latency(run)
    assert value["latency"]["session_duration"]["value"] == 4_000_000_000
    assert value["latency"]["session_duration"]["status"] == "estimated"
    assert value["latency"]["recorded_timestamp_span"]["value"] is None
    assert value["latency"]["model_operation_duration"]["value"] == 4_000_000_000
    assert value["latency"]["model_operation_duration"]["additive_scope"] == "cumulative_operations"


def test_exact_timestamp_endpoints_have_covered_population_and_refs():
    run = make_run(4)
    run.steps[1].update(time_created_ms=1000, time_completed_ms=2500)
    run.steps[2].update(time_created_ms=1500, time_completed_ms=5000)
    value = build_usage_latency(run)
    timing = value["latency"]["recorded_timestamp_span"]
    assert timing["value"] == 4_000_000_000
    assert timing["population"]["known"] == 2 and timing["population"]["eligible"] == 4
    assert {ref["step_position"] for ref in timing["source_refs"]} == {1, 2}
    assert timing["status"] == "partial" and timing["clock_comparability"] == "unknown"


@pytest.mark.parametrize("fraction", [0.0, 0.5, 0.25, 0.123])
def test_float_millisecond_span_matches_session_envelope(fraction):
    # Epoch milliseconds times 10**6 exceed float precision; one recorded range
    # must not report two nanosecond values under the same basis.
    start = 1_792_963_200_123 + fraction
    run = make_run(2)
    run.steps[0]["time_created_ms"] = start
    run.steps[1].update(time_created_ms=start + 5927.0, time_completed_ms=start + 5927.0)
    value = build_usage_latency(run)
    for latency in (value["latency"], value["rows"][0]["latency"]):
        span, session = latency["recorded_timestamp_span"], latency["session_duration"]
        assert span["basis"] == session["basis"] == "recorded_timestamp_range"
        assert span["value"] == session["value"] == 5_927_000_000


def test_loader_envelope_has_one_source_summary_not_invented_step_ref():
    run = make_run(3)
    run.raw["timing"] = {"total_duration": 9}
    value = build_usage_latency(run)["latency"]["session_duration"]
    assert value["value"] == 9_000_000_000 and value["population"]["eligible"] == value["population"]["known"] == 1
    assert value["source_refs"] == [] and value["basis"] == "loader_total_duration"


def test_untimed_output_is_not_included_in_timed_rate_population():
    run = make_run(3)
    run.steps[1]["duration"] = 2
    run.steps[1]["field_evidence"]["duration"] = fact()
    run.steps[2]["tokens"]["output"] = 100
    value = build_usage_latency(run)["latency"]["output_rate"]
    assert value["value"] == 2 and value["numerator"] == 4 and value["denominator"] == 2
    assert value["population"]["known"] == 1 and value["population"]["eligible"] == 2
    assert [ref["step_position"] for ref in value["source_refs"]] == [1]


def test_model_operation_and_generation_residual_share_the_request_window():
    # A Claude Code transcript row starts at its first persisted block; its
    # request was recorded 1.2 s earlier and the blocks span 0.3 s.
    run = make_run(2)
    row = run.steps[1]
    row.update(duration=0.3, time_created_ms=1_792_963_210_000, time_completed_ms=1_792_963_210_300,
               request_started_ms=1_792_963_208_800, timing_source="transcript")
    row["field_evidence"]["duration"] = field_evidence("derived", basis="claude-code.transcript_message_interval")
    row["tokens"] = {"total": 130, "input": 100, "output": 30, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    value = build_usage_latency(run)
    step, = [entry for entry in build_usage_latency(run, group_by="operation")["rows"] if entry["id"] == "step:1"]
    for latency in (value["latency"], value["rows"][0]["latency"], step["latency"]):
        model, residual, rate = (latency[key] for key in ("model_operation_duration", "generation_residual", "output_rate"))
        assert model["value"] == residual["value"] == 1_500_000_000
        assert model["status"] == residual["status"] == "derived"
        assert "request_lead" in model["basis"]
        assert rate["value"] == run.metrics["output_tokens_per_sec"] == 20.0
        assert rate["numerator"] == 30 and rate["denominator"] == 1.5


@pytest.mark.parametrize("name", ["astropy__astropy-13033.jsonl", "django__django-11477.jsonl"])
def test_claude_code_generation_residual_never_exceeds_its_model_operation(name):
    run = tv.load(Path(__file__).resolve().parent / "fixtures" / "native_claude_code" / name)
    index = build_usage_latency_index(run)
    compared, offset, has_more = 0, 0, True
    while has_more:
        page = build_usage_latency(run, group_by="operation", offset=offset, limit=200, index=index)
        for row in page["rows"]:
            model, residual = (row["latency"][key]["value"] for key in ("model_operation_duration", "generation_residual"))
            if row["operation_kind"] == "step" and model is not None and residual is not None:
                compared += 1
                assert residual <= model, row["id"]
        offset, has_more = offset + page["window"]["returned"], page["window"]["has_more"]
    assert compared
    latency = index.latency
    assert latency["generation_residual"]["value"] <= latency["model_operation_duration"]["value"]


def test_cache_and_reasoning_are_not_added_to_total_or_between_group_axes():
    run = make_run(2, format_id="codex")
    run.steps[1]["tokens"] = {"total": 140, "input": 100, "output": 40, "reasoning": 10, "cache_read": 60, "cache_write": 0}
    value = build_usage_latency(run)
    assert value["usage"]["known_tokens"]["value"] == 140
    assert value["usage"]["cached_input"]["value"] == 60
    assert value["usage"]["components_additive"] is False
    assert value["usage"]["breakdown"]["fresh_input"]["tokens"] == 40
    assert value["usage"]["breakdown"]["output"]["tokens"] == 40


def test_estimated_total_is_separate_from_nonestimated_partial_component():
    run = make_run(2)
    row = run.steps[1]
    row["field_evidence"]["tokens.total"] = fact("estimated")
    row["tokens"] = {"total": 10, "input": 0, "output": 4, "reasoning": 0, "cache_read": 0, "cache_write": 0}
    value = build_usage_latency(run)
    assert value["usage"]["ledger"]["observed"] == 0
    assert value["usage"]["ledger"]["tokens"] == 4
    assert value["usage"]["estimates"]["value"] == 10
    assert value["usage"]["known_tokens"]["value"] == 4
    assert value["reconciliation"]["status"] == "reconciled"


def test_global_estimates_do_not_enter_reported_usage():
    run = make_run(2)
    from dataclasses import replace
    run = replace(run, tokens_estimated=True)
    value = build_usage_latency(run)
    assert value["usage"]["known_tokens"]["value"] is None
    assert value["usage"]["estimates"]["value"] == 10
    assert value["usage"]["ledger"]["tokens"] == 0
    assert value["usage"]["ledger"]["missing"] == 1


def test_copied_context_cannot_resurrect_loader_history_duration():
    run = make_run(3, format_id="atif")
    run.steps[0]["_atif"] = {"document_pointer": "", "is_copied_context": True}
    run.steps[0].update(time_created_ms=1000, time_completed_ms=2000)
    for row in run.steps[1:]:
        row["_atif"] = {"document_pointer": "", "is_copied_context": False}
    run.steps[1].update(time_created_ms=100000, time_completed_ms=101000)
    run.steps[2].update(time_created_ms=101000, time_completed_ms=102000)
    run.raw["timing"] = {"total_duration": 101}
    value = build_usage_latency(run)
    assert value["latency"]["session_duration"]["value"] == 2_000_000_000
    assert value["scope"]["copied_steps_excluded"] == 1
    assert value["usage"]["known_tokens"]["value"] == 20


def test_operation_rows_allocate_usage_only_once_and_do_not_borrow_model_rate():
    run = make_run(2)
    run.steps[1]["duration"] = 2
    run.steps[1]["field_evidence"]["duration"] = fact()
    run.steps[1]["tool_calls"] = [{"tool_name": "Read", "tool_id": "read", "input": {}, "output": "", "status": "success",
                                  "duration_ms": 100, "time_start": None, "time_end": None,
                                  "metadata": {"field_evidence": {"duration": fact(), "tool_outputs": fact(), "tool_inputs": fact(), "tool_outcomes": fact()}}}]
    run.steps[1]["tool_call_count"] = 1
    value = build_usage_latency(run, group_by="operation")
    assert sum(row["usage"]["ledger"]["tokens"] for row in value["rows"]) == 10
    tool, = [row for row in value["rows"] if row["operation_kind"] == "tool_call"]
    assert tool["latency"]["tool_operation_duration"]["value"] == 100_000_000
    assert tool["latency"]["generation_residual"]["value"] is None
    assert tool["latency"]["output_rate"]["value"] is None
    assert tool["source_ref"]["tool_call_index"] == 0


@pytest.mark.parametrize("options", [{"group_by": "cost"}, {"group_by": True}, {"offset": -1}, {"offset": True},
                                     {"limit": 0}, {"limit": 201}, {"limit": True}, {"limit": 1.5}])
def test_options_reject_ambiguous_or_unbounded_requests(options):
    with pytest.raises(UsageLatencyError, match="^Invalid usage and latency option.$"):
        build_usage_latency(make_run(2), **options)


def test_pages_do_not_change_summary_or_cached_atoms_and_cross_run_index_rejected():
    run = make_run(2105)
    run.steps[2104]["index"] = run.steps[2103]["index"] = 77
    index = build_usage_latency_index(run)
    first = build_usage_latency(run, index=index)
    tail = build_usage_latency(run, group_by="operation", offset=2000, limit=200, index=index)
    for key in ("scope", "usage", "latency", "reconciliation"):
        assert tail[key] == first[key]
    last = next(row for row in tail["rows"] if row["id"] == "step:2104")
    assert last["source_ref"]["step_position"] == 2104 and last["source_ref"]["workflow_index"] is None
    first["usage"]["ledger"]["tokens"] = -10
    assert build_usage_latency(run, index=index)["usage"]["ledger"]["tokens"] > 0
    with pytest.raises(TypeError):
        index.atoms[1]["copied"] = True
    with pytest.raises(UsageLatencyError):
        build_usage_latency(make_run(2), index=index)


def test_full_lightweight_replay_and_analysis_require_no_source_reads(tmp_path):
    from test_atif_workflow_spawn import _family
    run = _family(tmp_path)
    expected = build_usage_latency(run)
    for include_raw in (False, True):
        saved = json.loads(json.dumps(run.to_dict(include_raw=include_raw)))
        with patch("builtins.open", side_effect=AssertionError("no source reads")):
            restored = tv.Trajectory.from_dict(saved)
            assert build_usage_latency(restored) == expected



def test_unstamped_legacy_totals_keep_values_but_both_total_quantities_are_partial():
    run = make_run(2)
    run.steps[1].pop("field_evidence")
    run.steps[1].pop("_token_total_observed")
    run.steps[1].pop("_cache_read_observed")
    value = build_usage_latency(run)["usage"]
    assert value["known_tokens"]["value"] == value["complete_tokens"]["value"] == 10
    assert value["known_tokens"]["status"] == value["complete_tokens"]["status"] == "partial"
    assert "legacy_presence" in value["known_tokens"]["basis"]
    assert value["cached_input"]["status"] == "partial"


def test_unstamped_zero_padding_does_not_become_complete_measured_zero():
    run = tv.Trajectory.from_steps([{"role": "assistant", "parts": []}], format="custom")
    value = build_usage_latency(run)["usage"]
    assert value["known_tokens"]["value"] is None and value["complete_tokens"]["value"] is None
    assert value["cached_input"]["value"] is None


def test_exact_otlp_nanoseconds_prevent_rounded_millisecond_false_zero(tmp_path):
    from test_otlp_mapping_e2e import _span, _write
    spans = [
        _span(1, "interaction", start=0, end=0.000008, user_prompt="Inspect capture"),
        _span(2, "llm_request", parent=1, start=0.0000001, end=0.000003, input_tokens=10, output_tokens=2,
              cache_read_tokens=0, cache_creation_tokens=0),
        _span(3, "tool", parent=1, start=0.000003, end=0.000004, tool_name="Read", tool_use_id="tiny"),
        _span(4, "tool.blocked_on_user", parent=3, start=0.000003, end=0.0000032),
        _span(5, "tool.execution", parent=3, start=0.0000032, end=0.0000039, success=True),
    ]
    run = tv.load(_write(tmp_path / "otlp", spans))
    value = build_usage_latency(run)
    assert value["latency"]["recorded_timestamp_span"]["value"] == 8000
    assert value["latency"]["recorded_timestamp_span"]["basis"] == "recorded_native_nanosecond_range"
    assert value["latency"]["tool_execution_duration"]["value"] == 700
    assert value["latency"]["permission_wait_duration"]["value"] == 200
    assert value["latency"]["session_duration"]["value"] == 8000
    assert value["latency"]["recorded_timestamp_span"]["source_refs"]
    assert all(type(quantity["value"]) is int for quantity in value["latency"].values()
               if quantity["unit"] == "ns" and quantity["value"] is not None)


@pytest.mark.parametrize("invalid", [True, -2, float("nan"), float("inf"), 10**1000])
def test_invalid_source_durations_never_become_latency_values(invalid):
    run = make_run(2)
    run.steps[1]["duration"] = invalid
    run.steps[1]["field_evidence"]["duration"] = fact()
    value = build_usage_latency(run)
    assert value["latency"]["session_duration"]["value"] is None
    assert value["latency"]["model_operation_duration"]["value"] is None
    assert value["latency"]["generation_residual"]["value"] is None
    json.dumps(value, allow_nan=False)


def test_span_storage_anchor_is_not_task_ownership():
    from agent_trajviz.insight.execution_capture import execution_evidence
    from test_execution_evidence import _span
    run = make_run(5, format_id="otlp")
    for position, row in enumerate(run.steps):
        row["_otel"] = {"kind": "prompt" if row["role"] == "user" else "model_request",
                        "trace_id": "trace", "span_id": f"m{position}",
                        "fields": {"tokens." + field: "observed" for field in LABELS}}
    call = {"tool_name": "Read", "tool_id": "owned", "input": {}, "output": "", "status": "unknown",
            "time_start": None, "time_end": None, "duration_ms": None,
            "metadata": {"_otel": {"trace_id": "trace", "span_id": "tool", "fields": {}},
                         "_execution_evidence": execution_evidence(producer="otlp", profile="claude_code_otlp_v1",
                                                                    spans=[_span("tool", start=100, end=1000, kind="operation")])}}
    run.steps[4]["tool_calls"] = [call]
    run.steps[4]["tool_call_count"] = 1
    run.steps[0]["_execution_evidence"] = execution_evidence(producer="otlp", profile="claude_code_otlp_v1",
                                                             spans=[_span("execute", parent="tool", start=200, end=900)])
    value = build_usage_latency(run)
    first, second, unassigned = value["rows"]
    assert first["task_id"] == "task-1" and first["latency"]["tool_execution_duration"]["value"] is None
    assert second["task_id"] == "task-2" and second["latency"]["tool_execution_duration"]["value"] == 700
    assert unassigned["latency"]["tool_execution_duration"]["value"] is None
    operation = next(row for row in build_usage_latency(run, group_by="operation")["rows"]
                     if row["native_span"] and row["native_span"]["span_id"] == "execute")
    assert operation["source_ref"]["step_position"] == 0
    assert operation["source_ref_basis"] == "portable_storage_anchor"
    assert operation["task_id"] == "task-2"


def test_timing_index_truncation_keeps_full_usage_reconciliation_and_marks_time_partial():
    run = make_run(5)
    for row in run.steps:
        if row["role"] == "assistant":
            row["duration"] = 2
            row["field_evidence"]["duration"] = fact()
    with patch("agent_trajviz.insight.execution_evidence.MAX_NODES", 3):
        value = build_usage_latency(run)
    assert value["scope"]["complete_index"] is False and value["scope"]["total_source_steps"] == 5
    assert value["usage"]["ledger"]["tokens"] == 30
    assert value["reconciliation"]["status"] == "reconciled"
    assert value["latency"]["model_operation_duration"]["population"]["eligible"] == 3
    assert value["latency"]["model_operation_duration"]["population"]["known"] == 1
    assert value["latency"]["model_operation_duration"]["status"] == "partial"
