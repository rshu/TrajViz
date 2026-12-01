"""Long turns do not establish prompt/cache, queue or reasoning causes."""
from __future__ import annotations

import copy
import math
import os

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.diagnostics import (
    _classify_performance_cause,
    _supported_prompt_count,
    decompose_hotspot_duration,
    detect_performance_bottlenecks,
    explain_hotspot,
)
from agent_trajviz.insight.native_evidence import field_evidence


def _source_step(*, input_tokens=1000, output_tokens=49000, cache_read=0, duration=18, **extra):
    return tv.Trajectory.from_steps([{
        "role": "assistant", "duration": duration, "timing_source": "model_request",
        "tokens": {"input": input_tokens, "output": output_tokens, "cache_read": cache_read,
                   "cache_write": 0, "reasoning": 0, "total": input_tokens + output_tokens},
        **extra,
    }]).steps[0]


def _decomposition():
    return {"inference_pct": 100, "inference_s": 18, "tool_pct": 0, "tool_s": 0, "idle_pct": 0, "idle_s": 0}


def _outlier(step, *, analytics=None):
    steps = [{"index": position, "role": "assistant", "duration": 1, "tokens": {"total": 10}, "tool_calls": []}
             for position in range(4)]
    step = {**copy.deepcopy(step), "index": 4}
    steps.append(step)
    rows = [{"index": position, "idle_before_s": 0} for position in range(5)]
    rows[-1].update(analytics or {})
    return detect_performance_bottlenecks(steps, rows)


@pytest.mark.parametrize("cache_ratio", [None, 0, 0.01, 0.99, math.nan, math.inf, True, "0.01"])
def test_completion_heavy_usage_is_not_context_or_cache_evidence(cache_ratio):
    step = _source_step()
    assert _supported_prompt_count(step) == 1000
    assert _classify_performance_cause(_decomposition(), step, {"cache_ratio": cache_ratio}) == "inference"
    row = _outlier(step, analytics={"cache_ratio": cache_ratio})[0]
    assert row["cause"] == "inference"
    assert row["title"] == "Long recorded step at #4 (18.0s)"
    assert "Its cause is unknown" in row["why"]
    assert all(phrase not in row["why"] for phrase in ("trim context", "tighten instructions", "oversized reasoning"))


def test_total_only_and_unstamped_counters_cannot_establish_context():
    for tokens in ({"total": 50000}, {"total": 50100, "input": 50000, "output": 100, "cache_read": 0, "cache_write": 0}):
        step = {"role": "assistant", "duration": 18, "tokens": tokens}
        assert _supported_prompt_count(step) is None
        assert _classify_performance_cause(_decomposition(), step, {"cache_ratio": 0}) == "inference"


def test_known_large_inclusive_prompt_is_context_observation_without_causal_advice():
    step = _source_step(input_tokens=50000, output_tokens=100, cache_read=49000)
    assert _supported_prompt_count(step) == 50000
    assert _classify_performance_cause(_decomposition(), step, {"cache_ratio": None}) == "context"
    row = _outlier(step)[0]
    assert row["title"] == "Long step with recorded context at #4 (18.0s)"
    assert "contributions of context size and cache reuse to its duration are unknown" in row["why"]
    assert "trim context" not in row["why"]


def test_known_large_exclusive_input_plus_cache_uses_supported_prompt_equation():
    step = _source_step(input_tokens=100, output_tokens=200, cache_read=50000)
    step["tokens"]["total"] = 50300
    assert _supported_prompt_count(step) == 50100
    assert _classify_performance_cause(_decomposition(), step, None) == "context"


@pytest.mark.parametrize("status", ["estimated", "partial", "unavailable", "unknown"])
def test_estimated_or_missing_prompt_counts_cannot_establish_context(status):
    step = _source_step(input_tokens=50000, output_tokens=100)
    step["field_evidence"]["tokens.input"] = field_evidence(status, basis="controlled_guard")
    assert _supported_prompt_count(step) is None
    assert _classify_performance_cause(_decomposition(), step, {"cache_ratio": 0}) == "inference"


def test_contradictory_usage_equation_is_not_context_evidence():
    step = _source_step(input_tokens=50000, output_tokens=100)
    step["tokens"]["total"] = 12
    assert _supported_prompt_count(step) is None
    assert _classify_performance_cause(_decomposition(), step, None) == "inference"


def test_cache_counts_larger_than_supported_prompt_do_not_establish_context():
    step = _source_step(input_tokens=50000, output_tokens=100, cache_read=60000)
    assert _supported_prompt_count(step) is None
    assert _classify_performance_cause(_decomposition(), step, None) == "inference"


@pytest.mark.parametrize("count", [None, 0, 2])
def test_aggregated_or_unknown_atif_call_count_is_not_request_context(count):
    step = _source_step(input_tokens=50000, output_tokens=100, _atif={"llm_call_count": count})
    assert _supported_prompt_count(step) is None
    assert _classify_performance_cause(_decomposition(), step, None) == "inference"


def test_single_call_atif_keeps_observed_prompt_without_requiring_fake_cache_fields():
    step = _source_step(input_tokens=50000, output_tokens=100, _atif={"llm_call_count": 1})
    step["field_evidence"]["tokens.cache_read"] = field_evidence("unavailable", basis="not_recorded")
    assert _supported_prompt_count(step) == 50000


def test_observed_context_occupancy_is_not_a_cache_hit_ratio():
    step = _source_step()
    step["tokens"]["context_window"] = 50000
    step["field_evidence"]["context"] = field_evidence("observed", basis="recorded_occupancy")
    assert _supported_prompt_count(step) == 50000
    row = _outlier(step, analytics={"cache_ratio": 0})[0]
    assert row["cause"] == "context"
    assert "contributions of context size and cache reuse to its duration are unknown" in row["why"]


@pytest.mark.parametrize("status", ["estimated", "partial", "unavailable", "unknown"])
def test_nonobserved_occupancy_extra_cannot_override_the_recorded_small_prompt(status):
    step = _source_step()
    step["tokens"]["context_window"] = 50000
    step["field_evidence"]["context"] = field_evidence(status, basis="controlled_occupancy_guard")
    assert _supported_prompt_count(step) == 1000
    assert _classify_performance_cause(_decomposition(), step, None) == "inference"


def test_recorded_gap_is_not_queuing_rate_limiting_or_exclusive_wait():
    step = _source_step(duration=3)
    step.pop("timing_source")
    row = _outlier(step, analytics={"idle_before_s": 25})[0]
    assert row["cause"] == "idle" and row["title"] == "Recorded gap before #4 (25s gap)"
    assert "Activity during the gap and its cause are unknown" in row["why"]
    assert "queuing" not in row["explanation"] and "rate limiting" not in row["explanation"]


def test_unknown_tool_timing_remains_incomplete_and_does_not_become_tool_cause():
    step = _source_step()
    step.pop("timing_source")
    step["tool_calls"] = [{"tool_name": "read", "input": {"path": "a.py"}}]
    decomposition = decompose_hotspot_duration(step)
    assert decomposition["timing_incomplete"] and decomposition["tool_s"] == 0
    assert _classify_performance_cause(decomposition, step, None) == "inference"
    explanation = explain_hotspot({**step, "index": 4}, decomposition)
    assert "unattributed step time" in explanation and "LLM inference" not in explanation


def test_recorded_model_request_does_not_subtract_unrelated_tools_or_pre_step_gap():
    step = _source_step()
    step["tool_calls"] = [{"tool_name": "shell", "duration_ms": 50000, "input": {"command": "recorded only"}}]
    decomposition = decompose_hotspot_duration(step, idle_gap=120)
    assert decomposition["inference_s"] == 18 and decomposition["tool_s"] == decomposition["idle_s"] == 0
    assert "model request elapsed" in explain_hotspot({**step, "index": 4}, decomposition)


@pytest.mark.parametrize("value", [True, "18", math.nan, math.inf, -1])
def test_invalid_durations_do_not_enter_outlier_ranking(value):
    step = _source_step()
    step["duration"] = value
    assert _outlier(step) == []


@pytest.mark.parametrize("status", ["estimated", "partial", "unavailable", "unknown"])
def test_explicit_nonobserved_duration_is_not_ranked_as_recorded_time(status):
    step = _source_step()
    step["field_evidence"]["duration"] = field_evidence(status, basis="controlled_duration_guard")
    assert _outlier(step) == []


def test_ambiguous_legacy_index_does_not_attach_another_rows_idle_gap():
    steps = [{"index": 7, "role": "assistant", "duration": 2, "tokens": {"total": 1}, "tool_calls": []}
             for _ in range(5)]
    analytics = [{"index": 7, "idle_before_s": 100} for _ in steps]
    assert detect_performance_bottlenecks(steps, analytics) == []


@pytest.mark.parametrize("position,prompt", [(131, 74900), (187, 87053), (188, 87495)])
def test_opted_in_opencode_long_steps_keep_exact_links_and_high_cache_is_not_weak(position, prompt):
    path = os.environ.get("TRAJVIZ_TASKS_OPENCODE_RUN_1")
    if not path:
        pytest.skip("Set the approved OpenCode source path for the real replay")
    from agent_trajviz.library._sources import load_source

    run, _ = load_source(path)
    step = run.steps[position]
    assert step["index"] == position and _supported_prompt_count(step) == prompt
    decomp = decompose_hotspot_duration(step)
    assert _classify_performance_cause(decomp, step, {"cache_ratio": 0}) == "context"
    assert step["tokens"]["cache_read"] / prompt > 0.99
    rows = detect_performance_bottlenecks(run.steps, run._analysis.step_analytics, max_issues=20)
    row = next(row for row in rows if row["step_idx"] == position)
    assert row["cause"] == "context" and row["title"].startswith("Long step with recorded context")
    assert "contributions of context size and cache reuse to its duration are unknown" in row["why"]
