"""Long turns do not establish prompt/cache, queue or reasoning causes."""
from __future__ import annotations

import copy
import json
import math
import os

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.assistant import _bottleneck_lines, build_analysis_brief
from agent_trajviz.insight.diagnostics import (
    _classify_performance_cause,
    _supported_prompt_count,
    decompose_hotspot_duration,
    detect_performance_bottlenecks,
    explain_hotspot,
)
from agent_trajviz.insight.issues import OverviewIssue
from agent_trajviz.insight.native_evidence import field_evidence, get_field_evidence
from agent_trajviz.insight.presenters.issues import _localize_issue_text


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


_RECORDED_CLOCK = 1_767_225_600_000  # 2026-01-01T00:00:00Z


def _gap_before_last(*, previous, own, gap=665, completed_ms=None):
    """Five recorded steps; the last follows a gap and carries ``own`` duration evidence.

    ``completed_ms`` gives the previous step a completion clock, as a loader would.
    """
    steps = tv.Trajectory.from_steps([
        {"role": "assistant", "duration": 3 if position == 4 else 1, "tokens": {"total": 10}}
        for position in range(5)
    ]).steps
    for position, status in ((3, previous), (4, own)):
        steps[position]["field_evidence"]["duration"] = field_evidence(status, basis="controlled_gap_guard")
    if completed_ms is not None:
        steps[3]["time_completed_ms"] = completed_ms
        steps[4]["time_created_ms"] = _RECORDED_CLOCK + gap * 1000
    rows = [{"index": position, "idle_before_s": gap if position == 4 else 0} for position in range(5)]
    return steps, rows


@pytest.mark.parametrize("own", ["estimated", "partial", "unavailable", "unknown"])
def test_recorded_gap_before_an_unsupported_duration_describes_only_the_gap(own):
    row, = detect_performance_bottlenecks(*_gap_before_last(previous="observed", own=own))
    assert row["cause"] == "idle" and row["step_idx"] == 4
    assert row["title"] == "Recorded gap before #4 (665s gap)"
    decomposition = row["decomposition"]
    assert decomposition["tool_s"] == decomposition["inference_s"] == 0
    assert decomposition["idle_s"] == 665 and decomposition["idle_pct"] == 100
    assert decomposition["timing_incomplete"] is True and decomposition["dominant_tool"] is None
    expected = "Step 4: 665.0s recorded gap before step (cause unknown) [timing incomplete]"
    assert row["detail"] == row["explanation"] == expected
    assert "3.0s" not in row["detail"]
    issue = OverviewIssue(kind="bottleneck", title=row["title"], detail=row["detail"], why=row["why"],
                          steps=(4,), source_id="bottleneck:idle:0:4")
    assert _localize_issue_text(issue)[1] == "第4步： 665.0s 步骤前的记录间隔（原因未知） ［计时记录不完整］"


@pytest.mark.parametrize("own", ["observed", "estimated"])
@pytest.mark.parametrize("previous", ["estimated", "partial", "unavailable", "unknown"])
def test_gap_after_an_unrecorded_completion_is_not_a_recorded_gap(previous, own):
    assert detect_performance_bottlenecks(*_gap_before_last(previous=previous, own=own)) == []


@pytest.mark.parametrize("own", ["observed", "estimated"])
@pytest.mark.parametrize("previous", ["partial", "unavailable", "unknown"])
def test_recorded_completion_clock_starts_a_gap_without_a_supported_previous_duration(previous, own):
    # A source can record when a step ended without recording how long it ran.
    found = detect_performance_bottlenecks(*_gap_before_last(previous=previous, own=own, completed_ms=_RECORDED_CLOCK))
    assert [(row["step_idx"], row["cause"], row["title"]) for row in found] == [
        (4, "idle", "Recorded gap before #4 (665s gap)")]


@pytest.mark.parametrize("own", ["observed", "estimated"])
@pytest.mark.parametrize("previous,completed_ms", [
    ("estimated", _RECORDED_CLOCK), ("unavailable", 0), ("unavailable", -1), ("unavailable", True),
    ("unavailable", math.nan), ("unavailable", math.inf), ("unavailable", str(_RECORDED_CLOCK)),
])
def test_estimated_or_invalid_completion_clock_does_not_start_a_recorded_gap(previous, completed_ms, own):
    steps, rows = _gap_before_last(previous=previous, own=own, completed_ms=completed_ms)
    assert detect_performance_bottlenecks(steps, rows) == []


@pytest.mark.parametrize("gap,titles", [(9.9, []), (10, ["Recorded gap before #4 (10s gap)"])])
def test_gap_without_a_supported_duration_still_needs_the_idle_minimum(gap, titles):
    found = detect_performance_bottlenecks(*_gap_before_last(previous="observed", own="estimated", gap=gap))
    assert [row["title"] for row in found] == titles


@pytest.mark.parametrize("own", ["observed", "derived", "estimated", "unavailable"])
@pytest.mark.parametrize("gap,gap_rows", [
    (117, [(4, "idle", "Recorded gap before #4 (117s gap)")]),
    (10, [(4, "idle", "Recorded gap before #4 (10s gap)")]),
    (9.9, []),
])
def test_one_recorded_gap_rule_holds_whatever_the_steps_own_duration_evidence(own, gap, gap_rows):
    # One long supported step sets the session floor far above the gap. The
    # same recorded gap is judged by the idle minimums alone, so it gives the
    # same card whether the step's own 2 s duration is supported or not.
    steps = tv.Trajectory.from_steps([
        {"role": "assistant", "duration": duration, "tokens": {"total": 10}} for duration in (1, 1, 253, 1, 2)
    ]).steps
    steps[4]["field_evidence"]["duration"] = field_evidence(own, basis="controlled_gap_rule")
    rows = [{"index": position, "idle_before_s": gap if position == 4 else 0} for position in range(5)]
    found = detect_performance_bottlenecks(steps, rows)
    assert [(row["step_idx"], row["cause"], row["title"]) for row in found] == [
        (2, "inference", "Long recorded step at #2 (253.0s)"), *gap_rows]
    if gap_rows:
        assert found[1]["decomposition"]["idle_s"] == gap


@pytest.mark.parametrize("gap", [0, 12])
def test_recorded_gap_does_not_make_a_step_below_the_floor_a_tool_or_inference_card(gap):
    # The 40 s step is below the floor set by the 253 s step. Its 12 s gap is
    # under 40% of its span, so neither a gap card nor a tool card is shown.
    steps = tv.Trajectory.from_steps([
        {"role": "assistant", "duration": duration, "tokens": {"total": 10}} for duration in (1, 1, 253, 1, 40)
    ]).steps
    steps[4]["tool_calls"] = [{"tool_name": "Bash", "input": {"command": "npm test"}, "status": "completed",
                               "duration_ms": 38_000}]
    rows = [{"index": position, "idle_before_s": gap if position == 4 else 0} for position in range(5)]
    found = detect_performance_bottlenecks(steps, rows)
    assert [(row["step_idx"], row["cause"]) for row in found] == [(2, "inference")]


@pytest.mark.parametrize("own", ["derived", "estimated", "unavailable"])
def test_model_request_shows_no_recorded_gap_whatever_its_duration_evidence(own):
    # A preceding row can belong to another agent, so a model request has no
    # gap of its own (decompose_hotspot_duration); a gap-only card agrees.
    steps = tv.Trajectory.from_steps([
        {"role": "assistant", "duration": 3 if position == 4 else 1, "timing_source": "model_request",
         "tokens": {"total": 10}} for position in range(5)
    ]).steps
    steps[4]["field_evidence"]["duration"] = field_evidence(own, basis="controlled_model_request_gap")
    rows = [{"index": position, "idle_before_s": 300 if position == 4 else 0} for position in range(5)]
    assert detect_performance_bottlenecks(steps, rows) == []


def test_estimated_duration_does_not_rank_its_gap_card_above_larger_recorded_time():
    steps = tv.Trajectory.from_steps([
        {"role": "assistant", "duration": duration, "tokens": {"total": 10}} for duration in (1, 1, 1, 1, 500, 1, 3)
    ]).steps
    steps[4]["field_evidence"]["duration"] = field_evidence("estimated", basis="controlled_rank_guard")
    rows = [{"index": position, "idle_before_s": {4: 20, 6: 30}.get(position, 0)} for position in range(7)]
    found = detect_performance_bottlenecks(steps, rows)
    assert [(row["step_idx"], row["cause"]) for row in found] == [(6, "idle"), (4, "idle")]
    assert found[1]["title"] == "Recorded gap before #4 (20s gap)"


@pytest.mark.parametrize("status,gap,causes", [
    ("observed", 0, ["tool"]), ("estimated", 0, []), ("estimated", 665, ["idle"]),
])
def test_estimated_duration_never_becomes_tool_context_or_inference_time(status, gap, causes):
    step = _source_step(input_tokens=50000, output_tokens=100, duration=40)
    step.pop("timing_source")
    step["tool_calls"] = [{"tool_name": "Bash", "input": {"command": "npm test"}, "status": "completed",
                           "duration_ms": 38_000}]
    step["field_evidence"]["duration"] = field_evidence(status, basis="controlled_duration_guard")
    rows = _outlier(step, analytics={"idle_before_s": gap})
    assert [row["cause"] for row in rows] == causes
    if status == "estimated" and rows:
        assert rows[0]["decomposition"]["tool_s"] == rows[0]["decomposition"]["inference_s"] == 0
        assert "40.0s" not in rows[0]["detail"] and "Bash" not in rows[0]["detail"]


def _codex_event(second, kind, payload):
    stamp = f"2026-01-01T{second // 3600:02d}:{second // 60 % 60:02d}:{second % 60:02d}Z"
    return {"timestamp": stamp, "type": kind, "payload": payload}


def _codex_message(second, role, text):
    kind = "input_text" if role == "user" else "output_text"
    return _codex_event(second, "response_item", {"type": "message", "role": role,
                                                  "content": [{"type": kind, "text": text}]})


def _write_codex_turn_without_user_record(tmp_path):
    # The next turn begins without a user record 663 s after task_complete; its
    # first step ends at the following message, so its own duration is estimated.
    events = [
        _codex_event(0, "session_meta", {"id": "s", "cwd": "/w", "originator": "codex_cli_rs", "cli_version": "0.1"}),
        _codex_message(0, "user", "first task"), _codex_message(5, "assistant", "first done"),
        _codex_event(8, "event_msg", {"type": "task_complete"}),
        _codex_event(671, "response_item", {"type": "function_call", "name": "shell", "call_id": "c1",
                                            "arguments": json.dumps({"command": ["bash", "-lc", "ls"]})}),
        _codex_event(671, "response_item", {"type": "function_call_output", "call_id": "c1",
                                            "output": json.dumps({"output": "a.py", "metadata": {"exit_code": 0}})}),
        _codex_event(680, "response_item", {"type": "reasoning", "summary": [{"type": "summary_text", "text": "check"}]}),
        _codex_message(681, "assistant", "second done"),
        _codex_event(683, "event_msg", {"type": "task_complete"}),
    ]
    path = tmp_path / "rollout.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    return path


def test_native_codex_gap_before_a_mid_turn_step_survives_its_estimated_duration(tmp_path):
    run = tv.load(_write_codex_turn_without_user_record(tmp_path))
    assert [step["role"] for step in run.steps] == ["user", "assistant", "assistant", "assistant"]
    assert get_field_evidence(run.steps[1], "duration")["basis"] == "codex.turn_completion_interval"
    assert get_field_evidence(run.steps[2], "duration")["basis"] == "codex.next_message_boundary"
    view = run.view("bottlenecks").to_dict()
    jsonschema.validate(view, tv.view_schema("bottlenecks"))
    row, = view["data"]
    assert row["cause"] == "idle" and row["step_idx"] == 2
    assert row["title"] == "Recorded gap before #2 (663s gap)"
    assert row["decomposition"]["tool_s"] == row["decomposition"]["inference_s"] == 0
    assert row["detail"] == "Step 2: 663.0s recorded gap before step (cause unknown) [timing incomplete]"


def test_analysis_brief_does_not_state_an_estimated_duration_as_the_steps_time(tmp_path):
    run = tv.load(_write_codex_turn_without_user_record(tmp_path))
    assert run.steps[2]["duration"] == 9.0
    section = build_analysis_brief(run.steps, run.raw).split("## BOTTLENECKS\n", 1)[1].split("\n\n", 1)[0]
    assert section.splitlines()[:2] == [
        "- step 2: Recorded gap before #2 (663s gap)",
        "  Step 2: 663.0s recorded gap before step (cause unknown) [timing incomplete]",
    ]
    assert "9.0s" not in section


@pytest.mark.parametrize("own,line", [
    ("observed", "- step 4: 3.0s — Recorded gap before #4 (665s gap)"),
    ("estimated", "- step 4: Recorded gap before #4 (665s gap)"),
])
def test_brief_states_only_a_supported_step_duration(own, line):
    rows = detect_performance_bottlenecks(*_gap_before_last(previous="observed", own=own))
    assert _bottleneck_lines(rows)[0] == line


def _codex_call(second, call_id, name="shell", arguments=None):
    return _codex_event(second, "response_item", {
        "type": "function_call", "name": name, "call_id": call_id,
        "arguments": json.dumps(arguments or {"command": ["bash", "-lc", "ls"]})})


def _codex_output(second, call_id, output=None):
    return _codex_event(second, "response_item", {
        "type": "function_call_output", "call_id": call_id,
        "output": json.dumps(output or {"output": "ok", "metadata": {"exit_code": 0}})})


def _codex_reasoning(second):
    return _codex_event(second, "response_item", {"type": "reasoning", "summary": [{"type": "summary_text", "text": "r"}]})


def _write_codex_family(tmp_path, *, resumed_turn_ends):
    """A root that spawns a child; the child records no task_complete and the root resumes 300 s later."""
    root = [
        _codex_event(0, "session_meta", {"id": "root", "session_id": "root", "cwd": "/w",
                                         "cli_version": "0.164.0", "source": "exec"}),
        _codex_event(0, "turn_context", {"model": "m"}),
        _codex_message(1, "user", "task"),
        _codex_call(2, "spawn-1", "spawn_agent", {"task_name": "review", "message": "Review."}),
        _codex_output(3, "spawn-1", {"task_name": "/root/review"}),
        _codex_reasoning(400),
    ]
    if resumed_turn_ends:
        root += [_codex_message(401, "assistant", "done"), _codex_event(402, "event_msg", {"type": "task_complete"})]
    else:
        root += [_codex_call(401, "c9"), _codex_output(402, "c9"), _codex_reasoning(405),
                 _codex_message(406, "assistant", "done"), _codex_event(407, "event_msg", {"type": "task_complete"})]
    child = [
        _codex_event(3, "session_meta", {
            "id": "child", "session_id": "root", "parent_thread_id": "root", "forked_from_id": "root",
            "subagent_history_start_ordinal": 1, "agent_path": "/root/review", "cwd": "/w", "cli_version": "0.164.0",
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": "root", "depth": 1,
                                                     "agent_path": "/root/review"}}}}),
        _codex_event(3, "turn_context", {"model": "m"}),
        _codex_message(4, "user", "Review."),
        _codex_call(4, "child-test", "exec_command", {"cmd": "python -m pytest"}),
        _codex_output(5, "child-test", {"metadata": {"exit_code": 0}, "output": "2 passed"}),
        _codex_message(100, "assistant", "child done"),
    ]
    for events in (root, child):
        for ordinal, event in enumerate(events):
            event["ordinal"] = ordinal
    (tmp_path / "root" / "subagents").mkdir(parents=True)
    (tmp_path / "root.jsonl").write_text("\n".join(json.dumps(event) for event in root), encoding="utf-8")
    (tmp_path / "root" / "subagents" / "agent-child.jsonl").write_text(
        "\n".join(json.dumps(event) for event in child), encoding="utf-8")
    return tmp_path / "root.jsonl"


@pytest.mark.parametrize("resumed_turn_ends", [True, False])
def test_native_codex_gap_after_a_child_without_turn_completion_is_recorded(tmp_path, resumed_turn_ends):
    # The child's final message ends at its last record (00:01:40) although the
    # child records no task_complete. Both ends of the gap are recorded event times.
    run = tv.load(_write_codex_family(tmp_path, resumed_turn_ends=resumed_turn_ends))
    assert not run.warnings
    child_last, resumed = run.steps[3], run.steps[4]
    assert child_last["session_id"] == "child" and resumed["session_id"] == "root"
    assert child_last["time_completed_ms"] == _RECORDED_CLOCK + 100_000
    assert get_field_evidence(child_last, "duration")["status"] not in {"observed", "derived"}
    expected_own = "derived" if resumed_turn_ends else "estimated"
    assert get_field_evidence(resumed, "duration")["status"] == expected_own
    view = run.view("bottlenecks").to_dict()
    jsonschema.validate(view, tv.view_schema("bottlenecks"))
    row, = view["data"]
    assert (row["step_idx"], row["cause"], row["title"]) == (4, "idle", "Recorded gap before #4 (300s gap)")
    assert row["decomposition"]["idle_s"] == 300
    if not resumed_turn_ends:
        assert row["detail"] == "Step 4: 300.0s recorded gap before step (cause unknown) [timing incomplete]"


def test_one_long_turn_final_step_does_not_hide_later_codex_gaps(tmp_path):
    # Codex supports only turn-final durations. One long command in a turn-final
    # step sets their percentile floor near 178 s; the 117 s gap is still shown.
    events = [_codex_event(0, "session_meta", {"id": "s", "cwd": "/w", "originator": "codex_cli_rs", "cli_version": "0.1"}),
              _codex_message(0, "user", "turn 1")]
    for second in range(0, 30, 5):
        events += [_codex_reasoning(second + 1), _codex_call(second + 2, f"a{second}"), _codex_output(second + 4, f"a{second}")]
    events += [_codex_reasoning(31), _codex_call(32, "long"), _codex_output(282, "long"),
               _codex_message(283, "assistant", "turn 1 done"), _codex_event(284, "event_msg", {"type": "task_complete"})]
    for start, name in ((401, "turn 2"), (1086, "turn 3")):  # 117 s and 663 s after the previous task_complete
        for second in range(start, start + 20, 4):
            events += [_codex_call(second, f"{name}-{second}"), _codex_output(second + 1, f"{name}-{second}"),
                       _codex_reasoning(second + 3)]
        events += [_codex_message(start + 20, "assistant", f"{name} done"),
                   _codex_event(start + 22, "event_msg", {"type": "task_complete"})]
    events += [_codex_message(1136, "user", "turn 4"), _codex_reasoning(1137), _codex_message(1139, "assistant", "done"),
               _codex_event(1140, "event_msg", {"type": "task_complete"})]
    path = tmp_path / "rollout.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    run = tv.load(path)
    supported = [step["duration"] for step in run.steps if step["role"] == "assistant"
                 and get_field_evidence(step, "duration")["status"] in {"observed", "derived"}]
    assert supported == [253.0, 3.0, 3.0, 1.0]
    rows = run.view("bottlenecks").to_dict()["data"]
    assert [(row["step_idx"], row["cause"], row["title"]) for row in rows] == [
        (14, "idle", "Recorded gap before #14 (663s gap)"),
        (7, "inference", "Long recorded step at #7 (253.0s)"),
        (8, "idle", "Recorded gap before #8 (117s gap)"),
    ]


@pytest.mark.parametrize("rounds", [6, 40])
def test_long_turn_final_step_does_not_hide_a_gap_before_a_single_message_turn(tmp_path, rounds):
    # Turns 2 and 3 are one assistant message each, so their own durations are
    # supported (derived from task_complete), like the long turn-final step
    # that sets the session floor. Their recorded gaps are still shown.
    events = [_codex_event(0, "session_meta", {"id": "s", "cwd": "/w", "originator": "codex_cli_rs", "cli_version": "0.1"}),
              _codex_message(0, "user", "turn 1")]
    second = 1
    for _ in range(rounds):
        events += [_codex_reasoning(second), _codex_call(second + 1, f"a{second}"), _codex_output(second + 2, f"a{second}")]
        second += 4
    events += [_codex_reasoning(second), _codex_call(second + 1, "long"), _codex_output(second + 251, "long"),
               _codex_message(second + 252, "assistant", "turn 1 done"),
               _codex_event(second + 253, "event_msg", {"type": "task_complete"})]
    second += 253
    for turn, gap in ((2, 117), (3, 663)):  # no user record starts these turns
        second += gap
        events += [_codex_message(second, "assistant", f"turn {turn} done"),
                   _codex_event(second + 2, "event_msg", {"type": "task_complete"})]
        second += 2
    events += [_codex_message(second + 30, "user", "turn 4"), _codex_reasoning(second + 31),
               _codex_message(second + 33, "assistant", "done"),
               _codex_event(second + 34, "event_msg", {"type": "task_complete"})]
    path = tmp_path / "rollout.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    run = tv.load(path)
    long_step, after_117, after_663 = run.steps[rounds + 1:rounds + 4]
    assert [get_field_evidence(step, "duration")["basis"] for step in (long_step, after_117, after_663)] == [
        "codex.turn_completion_interval"] * 3
    supported = [step["duration"] for step in run.steps if step["role"] == "assistant"
                 and get_field_evidence(step, "duration")["status"] in {"observed", "derived"}]
    assert supported == [253.0, 2.0, 2.0, 1.0]
    rows = run.view("bottlenecks").to_dict()["data"]
    assert [(row["step_idx"], row["cause"], row["title"]) for row in rows] == [
        (rounds + 3, "idle", f"Recorded gap before #{rounds + 3} (663s gap)"),
        (rounds + 1, "inference", f"Long recorded step at #{rounds + 1} (253.0s)"),
        (rounds + 2, "idle", f"Recorded gap before #{rounds + 2} (117s gap)"),
    ]
    assert rows[2]["detail"].startswith(f"Step {rounds + 2}: 2.0s — 117.0s recorded gap before step (cause unknown)")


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
