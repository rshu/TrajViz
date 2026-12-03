from agent_trajviz.api import Trajectory
from agent_trajviz.insight.formats.claude_code import convert_claude_code_events
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.parser import parse_steps
from agent_trajviz.insight.tasks import analyze_session_tasks, build_task_usage_ledger


def _usage(tokens, observed, partial=0, missing=0, *, cached_input=0, cached_input_observed=0):
    return {
        "tokens": tokens, "observed": observed, "partial": partial, "missing": missing,
        "cached_input": cached_input, "cached_input_observed": cached_input_observed,
    }


def _assistant(tokens, **fields):
    return {"role": "assistant", "tokens": {"total": tokens}, **fields}


def _prompt(text, **fields):
    return {"role": "user", "text_preview": text, **fields}


def test_task_boundaries_keep_protocol_messages_and_follow_exact_parent_links():
    run = Trajectory.from_steps([
        _assistant(7, id="orphan"),
        _prompt("First task", id="first"),
        _assistant(50, id="tool-use", tool_calls=[{"tool_name": "read"}]),
        _prompt("[Tool: read]", parts=[{"type": "tool_result"}], parent_id="tool-use"),
        _prompt("Automatic continuation", parts=[{"type": "text", "text": "Continue", "synthetic": True}]),
        {"role": "compaction"},
        _assistant(0, text_preview="Done"),
        _prompt("Second task", id="second"),
        _assistant(80, id="new-reply"),
        _assistant(20, parent_id="tool-use"),
        _prompt("Human continuation"),
        _prompt("hidden", parts=[{"type": "text", "text": "private", "redacted": True}]),
        {"role": "user", "parts": [{"type": "file", "name": "request.png"}]},
    ])
    report = analyze_session_tasks(run)
    assert [task["prompt"] for task in report["tasks"]] == [
        "First task", "Second task", "Human continuation", "", "",
    ]
    assert [task["prompt_step"] for task in report["tasks"]] == [1, 7, 10, 11, 12]
    assert [task["step_positions"] for task in report["tasks"]] == [
        [1, 2, 3, 4, 5, 6, 9], [7, 8], [10], [11], [12],
    ]
    assert [task["usage"] for task in report["tasks"]] == [
        _usage(70, 3), _usage(80, 1), _usage(0, 0), _usage(0, 0), _usage(0, 0),
    ]
    assert report["unassigned_step_positions"] == [0]
    assert report["unassigned_usage"] == _usage(7, 1)
    assert report["usage"] == _usage(157, 5)


def test_delayed_child_and_nested_child_work_stays_with_the_delegating_prompt():
    def spawn(child):
        return [{"tool_name": "task", "metadata": {"sessionId": child}}]

    run = Trajectory.from_steps([
        _prompt("Investigate the failing webhooks", session_id="root"),
        _assistant(10, session_id="root", tool_calls=spawn("child")),
        _prompt("Subagent task", session_id="child", parent_session_id="root", is_sub_agent=True),
        _prompt("Update release notes", session_id="root"),
        _assistant(100, session_id="root"),
        _assistant(20, session_id="child", parent_session_id="root", tool_calls=spawn("grandchild")),
        _assistant(30, session_id="grandchild", parent_session_id="child", is_sub_agent=True),
        _assistant(5, session_id="unlinked-child", parent_session_id="root", is_sub_agent=True),
    ])
    report = analyze_session_tasks(run)
    first, second = report["tasks"]
    assert first["step_positions"] == [0, 1, 2, 5, 6]
    assert first["usage"] == _usage(60, 3)
    assert second["step_positions"] == [3, 4]
    assert second["usage"] == _usage(100, 1)
    assert report["unassigned_step_positions"] == [7]
    assert report["unassigned_usage"] == _usage(5, 1)
    assert report["usage"] == _usage(165, 5)


def test_copied_launch_stays_outside_current_task_ownership():
    spawn = {"tool_name": "task", "metadata": {"sessionId": "child"}}
    run = Trajectory.from_steps([
        _assistant(90, session_id="root", tool_calls=[spawn], _atif={"is_copied_context": True}),
        _prompt("Inspect the queue", session_id="root"),
        _assistant(10, session_id="root", tool_calls=[spawn]),
        _assistant(20, session_id="child", parent_session_id="root", is_sub_agent=True),
    ])
    ledger = build_task_usage_ledger(run)
    task, = ledger["tasks"]
    assert task["step_positions"] == [1, 2, 3]
    assert task["usage"] == _usage(30, 2)
    assert ledger["unassigned_step_positions"] == [0]
    assert ledger["usage"] == _usage(30, 2)


def test_two_recorded_launch_owners_leave_usage_unassigned():
    spawn = {"tool_name": "task", "metadata": {"sessionId": "child"}}
    run = Trajectory.from_steps([
        _prompt("Inspect the queue", session_id="root"),
        _assistant(10, session_id="root", tool_calls=[spawn]),
        _prompt("Review the API", session_id="root"),
        _assistant(30, session_id="root", tool_calls=[spawn]),
        _assistant(20, session_id="child", parent_session_id="root", is_sub_agent=True),
    ])
    ledger = build_task_usage_ledger(run)
    assert [task["usage"] for task in ledger["tasks"]] == [_usage(10, 1), _usage(30, 1)]
    assert ledger["unassigned_step_positions"] == [4]
    assert ledger["unassigned_usage"] == _usage(20, 1)
    assert ledger["usage"] == _usage(60, 3)


def test_same_task_relaunch_keeps_child_usage_with_the_task():
    spawn = {"tool_name": "task", "metadata": {"sessionId": "child"}}
    run = Trajectory.from_steps([
        _prompt("Inspect the queue", session_id="root"),
        _assistant(10, session_id="root", tool_calls=[spawn]),
        _assistant(20, session_id="child", parent_session_id="root", is_sub_agent=True),
        _assistant(30, session_id="root", tool_calls=[spawn]),
        _assistant(40, session_id="child", parent_session_id="root", is_sub_agent=True),
    ])
    ledger = build_task_usage_ledger(run)
    task, = ledger["tasks"]
    assert task["step_positions"] == [0, 1, 2, 3, 4]
    assert task["usage"] == _usage(100, 4)
    assert ledger["unassigned_step_positions"] == []
    assert ledger["unassigned_usage"] == _usage(0, 0)
    assert ledger["usage"] == _usage(100, 4)


def test_nested_relaunch_within_one_task_keeps_grandchild_usage():
    def resume(agent):
        return [{"tool_name": "Task", "metadata": {"agentId": agent}}]

    child = {"session_id": "root", "is_sub_agent": True, "agent": "reviewer"}
    grandchild = {"session_id": "root", "is_sub_agent": True, "agent": "checker", "parent_agent_id": "reviewer"}
    run = Trajectory.from_steps([
        _prompt("Inspect the queue", session_id="root"),
        _assistant(10, session_id="root", tool_calls=resume("reviewer")),
        _assistant(20, **child, tool_calls=resume("checker")),
        _assistant(30, **grandchild),
        _assistant(40, **child, tool_calls=resume("checker")),
        _assistant(50, **grandchild),
        _assistant(60, session_id="root", tool_calls=resume("reviewer")),
        _assistant(70, **child),
    ])
    ledger = build_task_usage_ledger(run)
    task, = ledger["tasks"]
    assert task["step_positions"] == list(range(8))
    assert task["usage"] == _usage(280, 7)
    assert ledger["unassigned_step_positions"] == []
    assert ledger["usage"] == _usage(280, 7)


def test_parent_cycle_and_a_child_it_relaunches_stay_unassigned():
    spawn = {"tool_name": "task", "metadata": {"sessionId": "child"}}
    run = Trajectory.from_steps([
        _prompt("Inspect the queue", session_id="root", id="prompt"),
        _assistant(10, session_id="root", id="a", parent_id="b", tool_calls=[spawn]),
        _assistant(20, session_id="root", id="b", parent_id="a"),
        _assistant(30, session_id="root", id="c", parent_id="b"),
        _assistant(40, session_id="root", tool_calls=[spawn]),
        _assistant(50, session_id="child", parent_session_id="root", is_sub_agent=True),
    ])
    ledger = build_task_usage_ledger(run)
    task, = ledger["tasks"]
    assert task["step_positions"] == [0, 4]
    assert task["usage"] == _usage(40, 1)
    assert ledger["unassigned_step_positions"] == [1, 2, 3, 5]
    assert ledger["unassigned_usage"] == _usage(110, 4)
    assert ledger["usage"] == _usage(150, 5)


def test_incomplete_native_usage_keeps_a_lower_bound_and_excludes_estimates():
    run = Trajectory.from_steps([
        _prompt("Repair the queue"),
        _assistant(0),
        _assistant(10),
        {"role": "assistant", "tokens": {"output": 4, "reasoning": 2}},
        {"role": "assistant"},
        _assistant(-3),
    ])
    exported = Trajectory.from_dict(run.to_dict())
    assert analyze_session_tasks(exported)["usage"] == _usage(14, 2, partial=1, missing=2)
    estimate = Trajectory.from_steps([
        _prompt("Check coverage"),
        {"role": "assistant", "tokens": {"total": 97, "cache_read": 40}},
    ], tokens_estimated=True)
    assert analyze_session_tasks(estimate)["usage"] == _usage(0, 0, missing=1)


def test_field_level_estimates_remain_separate_from_reported_subtotals():
    estimated = field_evidence("estimated", basis="fixture_estimate")
    run = Trajectory.from_steps([
        _prompt("Inspect recorded usage"),
        _assistant(150, field_evidence={"tokens.total": estimated}),
        {"role": "assistant", "tokens": {"total": 150, "input": 100, "output": 8, "cache_read": 40},
         "field_evidence": dict.fromkeys(("tokens.total", "tokens.input", "tokens.cache_read"), estimated)},
    ])
    ledger = build_task_usage_ledger(run)
    assert ledger["usage"] == _usage(8, 0, partial=1, missing=1)
    assert ledger["usage_breakdown"]["output"]["tokens"] == 8
    assert ledger["usage_breakdown"]["input"]["tokens"] is None
    assert ledger["usage_breakdown"]["cached_input"]["tokens"] is None
    assert analyze_session_tasks(run)["usage"] == ledger["usage"]


def test_telemetry_prompt_and_token_coverage_respect_observation_metadata():
    run = Trajectory.from_steps([
        _prompt("Redacted prompt must not leak", _otel={
            "kind": "prompt", "trace_id": "trace", "span_id": "prompt", "fields": {},
        }),
        _prompt("Later prompt"),
        _assistant(20, _otel={
            "kind": "model_request", "trace_id": "trace", "parent_span_id": "prompt",
            "fields": {"tokens.total": "observed"},
        }),
        {"role": "assistant", "tokens": {"input": 9, "output": 3, "cache_read": 8},
         "_otel": {"kind": "model_request", "fields": {
             "tokens.input": "observed", "tokens.output": "observed",
         }}},
        _assistant(999, _otel={"kind": "model_request", "fields": {}}),
        _assistant(101, _otel={"kind": "tool", "fields": {"tokens.total": "observed"}}),
    ], format="otlp")
    report = analyze_session_tasks(run)
    first, second = report["tasks"]
    assert first["prompt"] == ""
    assert first["step_positions"] == [0, 2]
    assert first["usage"] == _usage(20, 1)
    assert second["usage"] == _usage(12, 0, partial=1, missing=1)
    assert report["usage"] == _usage(32, 1, partial=1, missing=1)


def test_cached_input_reconciles_within_totals_and_keeps_separate_coverage():
    run = Trajectory.from_steps([
        {"role": "assistant", "tokens": {"total": 10, "cache_read": 4}},
        _prompt("First task"),
        {"role": "assistant", "tokens": {"total": 100, "input": 90, "output": 10, "cache_read": 80}},
        {"role": "assistant", "tokens": {"total": 0, "cache_read": 0}},
        {"role": "assistant", "tokens": {"total": 6, "cache_read": 8}},
        _assistant(20),
        _prompt("Second task"),
        {"role": "assistant", "tokens": {"cache_read": 5}},
    ], format="codex")
    report = analyze_session_tasks(run)
    first, second = report["tasks"]
    assert first["usage"] == _usage(126, 4, cached_input=80, cached_input_observed=2)
    assert second["usage"] == _usage(5, 0, partial=1, cached_input=5, cached_input_observed=1)
    assert report["unassigned_usage"] == _usage(10, 1, cached_input=4, cached_input_observed=1)
    assert report["usage"] == _usage(141, 5, partial=1, cached_input=89, cached_input_observed=4)


def test_native_claude_compaction_summary_and_reported_zero():
    def record(role, content, index, **fields):
        return {
            "type": role, "sessionId": "session", "uuid": str(index),
            "timestamp": f"2026-11-10T10:00:0{index}Z",
            "message": {"role": role, "content": content},
            **fields,
        }

    records = [
        record("user", "Review the API", 0),
        record("user", "A generated instruction", 1, isMeta=True),
        record("user", "A generated continuation summary", 2, isCompactSummary=True),
        record("assistant", "Recorded zero", 3),
        record("assistant", "Unknown usage", 4),
        record("assistant", "Output-only usage", 5),
        record("assistant", "Recorded zero cache reads", 6),
    ]
    records[3]["message"]["usage"] = {"input_tokens": 0, "output_tokens": 0}
    records[5]["message"]["usage"] = {"output_tokens": 7}
    records[6]["message"]["usage"] = {"input_tokens": 8, "output_tokens": 2, "cache_read_input_tokens": 0}
    raw = convert_claude_code_events(records)
    run = Trajectory(format="claude_code", steps=parse_steps(raw), raw=raw)
    report = analyze_session_tasks(run)
    assert [task["prompt"] for task in report["tasks"]] == ["Review the API"]
    assert report["tasks"][0]["step_positions"] == list(range(7))
    assert report["usage"] == _usage(17, 2, partial=1, missing=1, cached_input_observed=1)
    assert analyze_session_tasks(Trajectory.from_dict(run.to_dict())) == report
