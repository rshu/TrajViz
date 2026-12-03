"""Native adapters retain source presence before shared numeric defaults."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.formats.codeagent import _convert_codeagent_to_internal
from agent_trajviz.insight.formats.cursor import _convert_cursor_to_internal
from agent_trajviz.insight.formats.cursor_stream import convert_cursor_stream
from agent_trajviz.insight.formats.dsh import _convert_dsh_to_internal
from agent_trajviz.insight.parser import parse_steps

FIXTURES = Path(__file__).parent / "fixtures"


def _event(kind, stamp, data):
    return {"type": kind, "time": stamp, "data": data}


def _dsh_events(usage=None, *, version=0, content=None):
    data = {"turn": 1, "step": 1, "message": {
        "id": "answer", "role": "assistant", "source": {"kind": "model"},
        "content": content if content is not None else [{"type": "text", "text": "Recorded answer"}],
    }}
    if usage is not None:
        data["usage"] = usage
    return [{"type": "session", "id": "native-fixture", "version": version, "createdAt": 1000},
            _event("assistant/message", 2000, data)]


def _dsh_steps(events):
    return parse_steps(_convert_dsh_to_internal(events, child_event_lists=[]))


def _state(step, field):
    return step["field_evidence"][field]["status"]


def _tool_state(call, field):
    return call["metadata"]["field_evidence"][field]["status"]


def test_dsh_recorded_zeroes_survive_an_omitted_zero_usage_container():
    usage = {"inputTokens": 0, "outputTokens": 0, "cacheReadTokens": 0, "cacheWriteTokens": 0,
             "reasoningTokens": 0, "totalTokens": 0}
    [step] = _dsh_steps(_dsh_events(usage))
    assert step["tokens"]["total"] == step["tokens"]["input"] == step["tokens"]["output"] == 0
    assert all(_state(step, "tokens." + field) == "observed"
               for field in ("total", "input", "output", "reasoning", "cache_read", "cache_write"))
    assert _state(step, "text") == "observed"


def test_dsh_missing_usage_stays_unavailable_despite_numeric_zeroes():
    [step] = _dsh_steps(_dsh_events())
    assert step["tokens"]["total"] == 0
    assert all(_state(step, "tokens." + field) == "unavailable"
               for field in ("total", "input", "output", "reasoning", "cache_read", "cache_write"))
    assert _state(step, "duration") == "unavailable"


@pytest.mark.parametrize("total,expected,status", [(None, 14, "derived"), (30, 30, "observed"), (1, 14, "derived")])
def test_dsh_total_separates_recorded_values_from_component_sums(total, expected, status):
    usage = {"inputTokens": 2, "outputTokens": 3, "cacheReadTokens": 4, "cacheWriteTokens": 5,
             "reasoningTokens": 7}
    if total is not None:
        usage["totalTokens"] = total
    [step] = _dsh_steps(_dsh_events(usage))
    assert step["tokens"]["total"] == expected
    assert _state(step, "tokens.total") == status
    assert _state(step, "tokens.reasoning") == "observed"


@pytest.mark.parametrize("value,status", [(0, "observed"), (None, "unavailable"),
                                        (-1, "unavailable"), (True, "unavailable"), ("0", "unavailable")])
def test_dsh_partial_usage_does_not_promote_defaults_to_observations(value, status):
    [step] = _dsh_steps(_dsh_events({"inputTokens": value}))
    assert _state(step, "tokens.input") == status
    assert _state(step, "tokens.output") == "unavailable"
    assert _state(step, "tokens.cache_read") == "unavailable"
    assert _state(step, "tokens.total") == ("partial" if status == "observed" else "unavailable")


def test_dsh_legacy_next_message_time_is_estimated_and_native_request_clock_is_derived():
    legacy = _dsh_events({"totalTokens": 0})
    legacy.append(_event("user/message", 3000, {"source": {"kind": "user"}, "content": "Next task"}))
    first, last = _dsh_steps(legacy)
    assert first["duration"] == 1.0 and _state(first, "duration") == "estimated"
    assert _state(last, "duration") == "unavailable"
    modern = _dsh_events({"totalTokens": 0}, version=4)
    modern.insert(1, _event("step/start", 1500, {"turn": 1, "step": 1}))
    [step] = _dsh_steps(modern)
    assert step["duration"] == 0.5 and _state(step, "duration") == "derived"


def _dsh_tool_events(*, result=True, arguments="{}", matched=True):
    events = _dsh_events(content=[{"type": "tool-call", "id": "call-1", "name": "bash", "arguments": arguments}])
    if not matched:
        events = events[:1]
    if matched:
        events.append(_event("tool/call", 2100, {"callId": "call-1", "name": "bash", "arguments": arguments}))
    if result:
        events.append(_event("tool/result", 2200, {"message": {"source": {"callId": "call-1"}, "content": [
            {"type": "tool-result", "toolCallId": "call-1", "content": [], "isError": False},
        ]}}))
    return events


def test_dsh_empty_tool_result_is_observed_and_duration_uses_recorded_endpoints():
    [step] = _dsh_steps(_dsh_tool_events())
    [call] = step["tool_calls"]
    assert call["input"] == {} and call["output"] == "" and call["status"] == "success"
    assert _tool_state(call, "tool_inputs") == _tool_state(call, "tool_outputs") == "observed"
    assert _tool_state(call, "tool_outcomes") == "observed"
    assert _tool_state(call, "duration") == "derived"


def test_dsh_unfinished_tool_preserves_legacy_status_without_claiming_an_outcome():
    [step] = _dsh_steps(_dsh_tool_events(result=False))
    [call] = step["tool_calls"]
    assert call["status"] == "error"  # Numeric and failure behavior remain compatible.
    assert _tool_state(call, "tool_inputs") == "observed"
    assert _tool_state(call, "tool_outputs") == _tool_state(call, "tool_outcomes") == "unavailable"


def test_dsh_unmatched_result_and_invalid_arguments_do_not_become_known_inputs():
    [step] = _dsh_steps(_dsh_tool_events(matched=False))
    [call] = step["tool_calls"]
    assert call["input"] == {} and _tool_state(call, "tool_inputs") == "unavailable"
    assert call["time_end"] is None
    assert _tool_state(call, "tool_outputs") == _tool_state(call, "tool_outcomes") == "observed"
    [step] = _dsh_steps(_dsh_tool_events(arguments="{invalid"))
    [call] = step["tool_calls"]
    assert call["input"] == {"raw": "{invalid"} and _tool_state(call, "tool_inputs") == "unavailable"


def _cursor_capture(*, tokens=None, output_present=False, output="", status=None, duration=None):
    state = {"input": {}}
    if output_present:
        state["output"] = output
    if status is not None:
        state["status"] = status
    if duration is not None:
        state["metadata"] = {"totalDurationMs": duration}
    info = {"role": "assistant", "id": "message", "sessionID": "cursor-fixture"}
    if tokens is not None:
        info["tokens"] = tokens
    return {"info": {"id": "cursor-fixture"}, "messages": [{"info": info, "parts": [
        {"type": "text", "text": ""}, {"type": "tool", "tool": "Read", "callID": "call-1", "state": state},
    ]}], "export_metadata": {"source_format": "cursor_composer"}}


def test_cursor_present_token_zeroes_are_estimates_and_missing_tokens_stay_unavailable():
    [present] = parse_steps(_convert_cursor_to_internal(_cursor_capture(tokens={"total": 0, "input": 0, "context_window": 0})))
    assert _state(present, "tokens.total") == _state(present, "tokens.input") == "estimated"
    assert _state(present, "tokens.output") == "unavailable"
    assert _state(present, "context") == "observed"
    assert _state(present, "text") == "observed"
    [absent] = parse_steps(_convert_cursor_to_internal(_cursor_capture()))
    assert absent["tokens"]["total"] == 0 and _state(absent, "tokens.total") == "unavailable"


@pytest.mark.parametrize("output_present,expected", [(False, "unavailable"), (True, "observed")])
def test_cursor_empty_output_and_zero_tool_duration_remain_distinct(output_present, expected):
    [step] = parse_steps(_convert_cursor_to_internal(_cursor_capture(
        output_present=output_present, status="completed", duration=0,
    )))
    [call] = step["tool_calls"]
    assert call["output"] == "" and call["duration_ms"] == 0
    assert _tool_state(call, "tool_outputs") == expected
    assert _tool_state(call, "duration") == _tool_state(call, "tool_outcomes") == "observed"


def _cursor_cli(*, result=None, arguments=None, completed=True):
    sid = "cli-fixture"
    args = {"args": {}} if arguments is None else {"args": arguments}
    start = {"type": "tool_call", "subtype": "started", "session_id": sid, "call_id": "call-1",
             "model_call_id": "model-1", "tool_call": {"readToolCall": args, "startedAtMs": 1200}}
    events = [{"type": "system", "subtype": "init", "session_id": sid}, start]
    if completed:
        events.append({"type": "tool_call", "subtype": "completed", "session_id": sid, "call_id": "call-1",
                       "model_call_id": "model-1", "tool_call": {
                           "readToolCall": {"result": result if result is not None else {"success": {}}},
                           "completedAtMs": 1200,
                       }})
    events.append({"type": "result", "session_id": sid, "result": "Recorded answer"})
    return events


@pytest.mark.parametrize("result,output_state", [({"success": {}}, "unavailable"),
                                                ({"success": {"content": ""}}, "observed")])
def test_cursor_cli_completion_preserves_input_and_distinguishes_missing_output(result, output_state):
    steps = parse_steps(convert_cursor_stream(_cursor_cli(result=result)))
    [call] = steps[0]["tool_calls"]
    assert call["input"] == {} and _tool_state(call, "tool_inputs") == "observed"
    assert call["duration_ms"] == 0 and _tool_state(call, "duration") == "derived"
    assert _tool_state(call, "tool_outputs") == output_state
    assert _tool_state(call, "tool_outcomes") == "observed"
    assert all(_state(step, "tokens.total") in {"estimated", "unavailable"} for step in steps)
    assert all(_state(step, "duration") == "unavailable" for step in steps)


def test_cursor_cli_unfinished_and_invalid_arguments_are_not_reported_as_observed():
    steps = parse_steps(convert_cursor_stream(_cursor_cli(arguments="{invalid", completed=False)))
    [call] = steps[0]["tool_calls"]
    assert call["input"] == {}
    assert _tool_state(call, "tool_inputs") == _tool_state(call, "tool_outputs") == "unavailable"
    assert _tool_state(call, "tool_outcomes") == _tool_state(call, "duration") == "unavailable"


@pytest.mark.parametrize("with_tokens", [False, True])
def test_codeagent_zero_usage_uses_source_fields_not_nonzero_capability(tmp_path, with_tokens):
    raw = json.loads((FIXTURES / "codeagent_minimal.json").read_text())
    source = raw["session"]["messages"][1]
    source["data"].pop("tokens", None)
    source["parts"] = [{"data": {"type": "text", "text": ""}}]
    if with_tokens:
        source["data"]["tokens"] = {"total": 0, "input": 0, "output": 0, "cache": {"read": 0, "write": 0}}
    raw["session"]["messages"] = [source]
    raw["child_sessions"] = []
    converted = _convert_codeagent_to_internal(raw)
    [step] = parse_steps(converted)
    assert converted["_capabilities"]["has_runtime_token_usage"] is with_tokens
    assert step["tokens"]["total"] == 0
    assert _state(step, "tokens.total") == ("observed" if with_tokens else "unavailable")
    assert _state(step, "text") == "observed"
    assert _state(step, "duration") == "derived"
    if with_tokens:
        path = tmp_path / "codeagent.json"
        path.write_text(json.dumps(raw))
        run = tv.load(path)
        assert run.tokens_estimated is False and run.metrics["tokens"]["total"] == 0
        assert _state(run.steps[0], "tokens.total") == "observed"


@pytest.mark.parametrize("tokens,expected", [({"total": 0}, True), ({"cache": {"read": 0}}, True),
                                           ({"context_window": 0}, False), ({"total": False}, False),
                                           ({"total": -1}, False), ({}, False)])
def test_codeagent_runtime_capability_requires_valid_usage_presence(tokens, expected):
    raw = json.loads((FIXTURES / "codeagent_minimal.json").read_text())
    source = raw["session"]["messages"][1]
    source["data"]["tokens"] = tokens
    source["parts"] = [{"data": {"type": "text", "text": "Recorded answer"}}]
    raw["session"]["messages"] = [source]
    raw["child_sessions"] = []
    converted = _convert_codeagent_to_internal(raw)
    assert converted["_capabilities"]["has_runtime_token_usage"] is expected


def test_codeagent_tool_presence_captures_empty_values_and_does_not_mutate_source():
    raw = json.loads((FIXTURES / "codeagent_minimal.json").read_text())
    source = raw["session"]["messages"][1]
    source["parts"] = [{"data": {"type": "tool", "tool": "Read", "state": {
        "status": "completed", "input": {}, "output": "", "metadata": {"totalDurationMs": 0},
    }}}]
    raw["session"]["messages"] = [source]
    raw["child_sessions"] = []
    before = deepcopy(raw)
    [step] = parse_steps(_convert_codeagent_to_internal(raw))
    [call] = step["tool_calls"]
    assert raw == before
    assert call["input"] == {} and call["output"] == "" and call["duration_ms"] == 0
    assert all(_tool_state(call, field) == "observed" for field in ("tool_inputs", "tool_outputs", "tool_outcomes", "duration"))


@pytest.mark.parametrize("kind", ["dsh", "cursor", "codeagent"])
def test_public_native_evidence_keeps_inert_references_through_lightweight_roundtrip(tmp_path, kind):
    if kind == "dsh":
        path = tmp_path / "session.jsonl"
        path.write_text("".join(json.dumps(event) + "\n" for event in _dsh_events({"totalTokens": 0})))
    else:
        path = tmp_path / "session.json"
        source = (_cursor_capture(tokens={"total": 0}) if kind == "cursor"
                  else json.loads((FIXTURES / "codeagent_minimal.json").read_text()))
        path.write_text(json.dumps(source))
    run = tv.load(path)
    evidence = [deepcopy(step["field_evidence"]) for step in run.steps]
    assert all(fields["tokens.total"]["source_refs"] for fields in evidence)
    path.unlink()
    restored = tv.Trajectory.from_dict(run.to_dict())
    assert [step["field_evidence"] for step in restored.steps] == evidence
    assert restored.metrics["tokens"] == run.metrics["tokens"]
