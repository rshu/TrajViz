"""Native source presence survives normalization, merging, and portable export."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_trajviz import Trajectory, load
from agent_trajviz.insight.formats.claude_code import convert_claude_code_events
from agent_trajviz.insight.formats.codex import _convert_codex_to_internal
from agent_trajviz.insight.formats.pi import _convert_pi_to_internal
from agent_trajviz.insight.parser import parse_steps


def _stamp(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def _claude(role: str, second: int, content: list, **message: object) -> dict:
    return {"type": role, "sessionId": "cc", "uuid": f"{role}-{second}", "timestamp": _stamp(second),
            "message": {"role": role, "content": content, **message}}


def _codex(kind: str, second: int, payload: dict) -> dict:
    return {"type": kind, "timestamp": _stamp(second), "payload": payload}


def _codex_message(role: str, second: int, text: str = "") -> dict:
    return _codex("response_item", second, {"type": "message", "role": role,
                                           "content": [{"type": "input_text" if role == "user" else "output_text",
                                                        "text": text}]})


def _codex_usage(second: int, **usage: dict) -> dict:
    return _codex("event_msg", second, {"type": "token_count", "info": usage})


def _pi(role: str, second: int, content: object, **message: object) -> dict:
    return {"type": "message", "id": f"{role}-{second}", "timestamp": _stamp(second),
            "message": {"role": role, "timestamp": 1767225600000 + second * 1000,
                        "content": content, **message}}


def _steps(raw: dict) -> list[dict]:
    return parse_steps(raw)


def _assistant(steps: list[dict]) -> dict:
    return next(step for step in steps if step["role"] == "assistant")


@pytest.mark.parametrize("usage,total_status,cache_status", [
    ({"input_tokens": 0, "output_tokens": 0}, "partial", "unavailable"),
    ({"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0,
      "cache_creation_input_tokens": 0}, "derived", "observed"),
    ({"input_tokens": None, "output_tokens": False, "cache_read_input_tokens": "0"},
     "unavailable", "unavailable"),
])
def test_claude_zero_missing_and_invalid_usage(usage: dict, total_status: str, cache_status: str) -> None:
    step = _assistant(_steps(convert_claude_code_events([
        _claude("user", 0, [{"type": "text", "text": "work"}]),
        _claude("assistant", 1, [{"type": "text", "text": ""}], usage=usage),
    ])))
    assert step["tokens"]["total"] == 0
    facts = step["field_evidence"]
    assert facts["tokens.total"]["status"] == total_status
    assert facts["tokens.cache_read"]["status"] == cache_status
    assert facts["tokens.cache_write"]["status"] == cache_status
    assert facts["tokens.reasoning"]["status"] == "unavailable"
    assert facts["text"]["status"] == "observed"  # Recorded empty text, rather than an absent field.
    assert step["_token_total_observed"] is (total_status != "unavailable")


def test_claude_split_usage_and_tool_result_source_coordinates() -> None:
    records = [
        _claude("user", 0, [{"type": "text", "text": "work"}]),
        _claude("assistant", 1, [{"type": "thinking", "thinking": "plan"}], id="response"),
        _claude("assistant", 2, [{"type": "tool_use", "id": "call", "name": "Read", "input": {}}],
                id="response", usage={"input_tokens": 10, "output_tokens": 2,
                                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}),
        _claude("user", 3, [{"type": "tool_result", "tool_use_id": "call", "content": "", "is_error": False}]),
    ]
    step = _assistant(_steps(convert_claude_code_events(records)))
    assert step["tokens"]["total"] == 12
    assert step["field_evidence"]["tokens.input"]["source_refs"][0]["raw_index"] == 2
    assert step["field_evidence"]["duration"]["status"] == "derived"
    call = step["tool_calls"][0]
    facts = call["metadata"]["field_evidence"]
    assert facts["tool_inputs"]["status"] == facts["tool_outputs"]["status"] == "observed"
    assert facts["tool_inputs"]["source_refs"][0]["raw_index"] == 2
    assert facts["tool_outputs"]["source_refs"][0]["raw_index"] == 3
    assert facts["tool_outcomes"]["status"] == facts["duration"]["status"] == "derived"


def test_claude_redaction_and_pending_tool_placeholders_are_unavailable() -> None:
    step = _assistant(_steps(convert_claude_code_events([
        _claude("assistant", 1, [{"type": "redacted_thinking", "data": "hidden"},
                                 {"type": "tool_use", "id": "pending", "name": "Read"}]),
    ])))
    assert step["field_evidence"]["text"]["status"] == "unavailable"
    facts = step["tool_calls"][0]["metadata"]["field_evidence"]
    assert all(facts[field]["status"] == "unavailable" for field in
               ("tool_inputs", "tool_outputs", "tool_outcomes", "duration"))


@pytest.mark.parametrize("usage,total_status,cache_status", [
    ({"input": 0, "output": 0}, "partial", "unavailable"),
    ({"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0, "totalTokens": 0},
     "observed", "observed"),
    ({"input": 10, "output": 2, "cacheRead": 3, "cacheWrite": 0, "totalTokens": 12},
     "derived", "observed"),
])
def test_pi_usage_presence_and_disjoint_total(usage: dict, total_status: str, cache_status: str) -> None:
    step = _assistant(_steps(_convert_pi_to_internal([
        {"type": "session", "id": "pi", "version": 3},
        _pi("assistant", 1, [{"type": "text", "text": ""}], usage=usage),
    ])))
    facts = step["field_evidence"]
    assert facts["tokens.input"]["status"] == facts["tokens.output"]["status"] == "observed"
    assert facts["tokens.total"]["status"] == total_status
    assert facts["tokens.cache_read"]["status"] == cache_status
    assert facts["tokens.cache_write"]["status"] == cache_status
    assert facts["tokens.reasoning"]["status"] == "unavailable"
    assert step["tokens"]["total"] == max(usage.get("totalTokens", 0),
                                           sum(usage.get(key, 0) for key in ("input", "output", "cacheRead", "cacheWrite")))


def test_pi_preserves_explicit_zero_usage_only_records() -> None:
    raw = _convert_pi_to_internal([
        {"type": "session", "id": "pi", "version": 3},
        {"type": "usage", "id": "usage", "timestamp": _stamp(1), "usage": {"totalTokens": 0}},
        _pi("assistant", 2, [], usage={"totalTokens": 0}),
    ])
    steps = _steps(raw)
    assert len(steps) == 2
    assert all(step["tokens"]["total"] == 0 for step in steps)
    assert all(step["field_evidence"]["tokens.total"]["status"] == "observed" for step in steps)
    assert all(step["field_evidence"]["tokens.input"]["status"] == "unavailable" for step in steps)
    assert raw["token_usage"]["total_tokens"] == 0


@pytest.mark.parametrize("duration,status,basis", [
    (0, "observed", "pi.reported_message_duration"),
    (None, "derived", "pi.message_persistence_interval"),
])
def test_pi_duration_source_and_tool_evidence(duration: int | None, status: str, basis: str) -> None:
    call = _pi("assistant", 1, [{"type": "toolCall", "name": "read", "id": "call", "arguments": {}}])
    if duration is not None:
        call["message"]["durationMs"] = duration
    result = _pi("toolResult", 2, "", toolCallId="call", isError=False, durationMs=0)
    result["parentId"] = call["id"]
    step = _assistant(_steps(_convert_pi_to_internal([
        {"type": "session", "id": "pi", "version": 3}, call, result,
    ])))
    facts = step["field_evidence"]
    assert facts["duration"]["status"] == status
    assert facts["duration"]["basis"] == basis
    facts = step["tool_calls"][0]["metadata"]["field_evidence"]
    assert facts["tool_inputs"]["status"] == "derived"
    assert facts["tool_outputs"]["status"] == facts["tool_outcomes"]["status"] == facts["duration"]["status"] == "observed"
    assert facts["tool_inputs"]["source_refs"][0]["raw_index"] == 1
    assert facts["tool_outputs"]["source_refs"][0]["raw_index"] == 2


def test_pi_every_fact_points_at_its_jsonl_event_not_the_message_position() -> None:
    call = _pi("assistant", 3, [{"type": "toolCall", "name": "read", "id": "call", "arguments": {}},
                                {"type": "toolCall", "name": "read", "id": "pending", "arguments": {}}],
               usage={"input": 1, "output": 2})
    result = _pi("toolResult", 4, "", toolCallId="call", isError=False,
                 nestedCalls={"calls": [{"id": "nested", "name": "read", "arguments": {}, "status": "ok"}]})
    result["parentId"] = call["id"]
    bash = {"type": "message", "id": "bash-5", "timestamp": _stamp(5),
            "message": {"role": "bashExecution", "command": "ls", "output": "", "exitCode": 0}}
    steps = _steps(_convert_pi_to_internal([
        {"type": "session", "id": "pi", "version": 3},
        {"type": "model_change", "id": "model", "provider": "provider", "modelId": "model"},
        _pi("user", 2, [{"type": "text", "text": "work"}]), call, result, bash,
    ]))
    assert [(step["id"], step["raw_index"]) for step in steps] == [("user-2", 0), ("assistant-3", 1), ("bash-5", 2)]

    def offsets(facts: dict) -> dict:
        return {key: [ref["raw_index"] for ref in fact["source_refs"]] for key, fact in facts.items()}

    for step, offset in zip(steps, (2, 3, 5), strict=True):
        # Unavailable facts too: the loaded-step fallback would name a message position.
        assert offsets(step["field_evidence"]) == dict.fromkeys(step["field_evidence"], [offset])
    tools = {tool["tool_id"]: offsets(tool["metadata"]["field_evidence"])
             for step in steps for tool in step["tool_calls"]}
    assert tools["call"] == {"tool_inputs": [3], "tool_outputs": [4], "tool_outcomes": [4], "duration": [4]}
    assert tools["pending"] == dict.fromkeys(("tool_inputs", "tool_outputs", "tool_outcomes", "duration"), [3])
    assert tools["nested"] == dict.fromkeys(("tool_inputs", "tool_outputs", "tool_outcomes", "duration"), [4])
    assert tools["bash-5"] == dict.fromkeys(("tool_inputs", "tool_outputs", "tool_outcomes", "duration"), [5])


def test_codex_zero_usage_and_unreported_cache_write() -> None:
    step = _assistant(_steps(_convert_codex_to_internal([
        _codex("session_meta", 0, {"id": "codex"}),
        _codex_message("assistant", 1),
        _codex_usage(2, last_token_usage={"input_tokens": 0, "output_tokens": 0, "total_tokens": 0,
                                        "reasoning_output_tokens": 0, "cached_input_tokens": 0}),
    ])))
    assert step["tokens"]["total"] == 0
    facts = step["field_evidence"]
    assert all(facts[f"tokens.{key}"]["status"] == "observed" for key in
               ("total", "input", "output", "reasoning", "cache_read"))
    assert facts["tokens.cache_write"]["status"] == "unavailable"


def test_codex_repeated_zero_notification_retains_presence_without_double_count() -> None:
    step = _assistant(_steps(_convert_codex_to_internal([
        _codex("session_meta", 0, {"id": "codex"}), _codex_message("assistant", 1),
        _codex_usage(2, last_token_usage={}),
        _codex_usage(3, last_token_usage={"input_tokens": 0, "total_tokens": 0}),
    ])))
    assert step["tokens"]["total"] == 0
    assert step["field_evidence"]["tokens.input"]["status"] == "observed"
    assert step["field_evidence"]["tokens.output"]["status"] == "unavailable"


def test_codex_cumulative_deltas_and_next_message_timing_are_derived() -> None:
    steps = _steps(_convert_codex_to_internal([
        _codex("session_meta", 0, {"id": "codex"}), _codex_message("assistant", 1),
        _codex_usage(2, total_token_usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}),
        _codex("event_msg", 3, {"type": "task_complete"}),
        _codex_message("user", 4, "next"), _codex_message("assistant", 5, "response"),
        _codex_usage(6, total_token_usage={"input_tokens": 15, "output_tokens": 3, "total_tokens": 18}),
        _codex_message("user", 7, "next"),
    ]))
    first, second = [step for step in steps if step["role"] == "assistant"]
    assert first["tokens"]["total"] == 12
    assert second["tokens"]["total"] == 6
    assert first["field_evidence"]["tokens.total"]["basis"] == "codex.initial_cumulative_usage"
    assert second["field_evidence"]["tokens.total"]["status"] == "derived"
    assert second["field_evidence"]["tokens.total"]["basis"] == "codex.cumulative_usage_delta"
    assert [ref["raw_index"] for ref in second["field_evidence"]["tokens.input"]["source_refs"]] == [2, 6]
    assert first["field_evidence"]["duration"]["basis"] == "codex.turn_completion_interval"
    assert second["field_evidence"]["duration"]["status"] == "estimated"


def test_codex_message_sums_are_derived_and_missing_component_is_partial() -> None:
    step = _assistant(_steps(_convert_codex_to_internal([
        _codex("session_meta", 0, {"id": "codex"}), _codex_message("assistant", 1, "one"),
        _codex_usage(2, last_token_usage={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
                                        "cached_input_tokens": 0}),
        _codex_message("assistant", 3, "two"),
        _codex_usage(4, last_token_usage={"input_tokens": 5, "output_tokens": 1, "total_tokens": 6}),
    ])))
    assert step["tokens"]["total"] == 18
    assert step["field_evidence"]["tokens.total"]["status"] == "derived"
    assert step["field_evidence"]["tokens.cache_read"]["status"] == "partial"
    assert step["field_evidence"]["tokens.cache_write"]["status"] == "unavailable"


def test_codex_pending_tool_placeholders_and_result_heuristic() -> None:
    steps = _steps(_convert_codex_to_internal([
        _codex("session_meta", 0, {"id": "codex"}),
        _codex("response_item", 1, {"type": "function_call", "name": "exec_command", "call_id": "done",
                                     "arguments": "{}"}),
        _codex("response_item", 2, {"type": "function_call_output", "call_id": "done", "output": ""}),
        _codex("response_item", 3, {"type": "function_call", "name": "exec_command", "call_id": "pending",
                                     "arguments": "{}"}),
    ]))
    calls = [call for step in steps for call in step["tool_calls"]]
    completed = calls[0]["metadata"]["field_evidence"]
    assert completed["tool_inputs"]["status"] == "derived"
    assert completed["tool_outputs"]["status"] == "observed"
    assert completed["tool_outcomes"]["status"] == "estimated"
    pending = calls[1]["metadata"]["field_evidence"]
    assert pending["tool_inputs"]["status"] == "derived"
    assert pending["tool_outputs"]["status"] == pending["tool_outcomes"]["status"] == "unavailable"


def test_large_merged_native_messages_bound_references_without_losing_usage() -> None:
    claude_records = [_claude("assistant", 1, [{"type": "text", "text": f"block {index}"}], id="response")
                      for index in range(300)]
    for index, record in enumerate(claude_records):
        record["uuid"] = f"block-{index}"
    claude_records[-1]["message"]["usage"] = {"input_tokens": 10, "output_tokens": 2}
    step = _assistant(_steps(convert_claude_code_events(claude_records)))
    assert step["tokens"]["total"] == 12
    assert step["field_evidence"]["text"]["status"] == "partial"
    assert len(step["field_evidence"]["text"]["source_refs"]) == 256

    codex_records = [_codex("session_meta", 0, {"id": "codex"})]
    for index in range(300):
        codex_records.extend([
            _codex_message("assistant", 1, f"block {index}"),
            _codex_usage(1, last_token_usage={"total_tokens": 1, "input_tokens": 1},
                         total_token_usage={"total_tokens": index + 1}),
        ])
    step = _assistant(_steps(_convert_codex_to_internal(codex_records)))
    assert step["tokens"]["total"] == 300
    assert step["field_evidence"]["text"]["status"] == "partial"
    assert step["field_evidence"]["tokens.total"]["status"] == "partial"
    assert len(step["field_evidence"]["tokens.total"]["source_refs"]) == 256


def test_codex_source_ref_ignores_invalid_native_ordinal_without_losing_usage() -> None:
    records = [_codex("session_meta", 0, {"id": "codex"}), _codex_message("assistant", 1),
               _codex_usage(2, last_token_usage={"total_tokens": 0})]
    records[-1]["ordinal"] = -1
    raw = _convert_codex_to_internal(records)
    fact = raw["messages"][0]["info"]["field_evidence"]["tokens.total"]
    assert fact["status"] == "observed"
    assert "raw_index" not in fact["source_refs"][0]


@pytest.mark.parametrize("kind", ["claude", "codex", "pi"])
def test_native_evidence_survives_lightweight_export_and_source_deletion(tmp_path: Path, kind: str) -> None:
    usage = {"input_tokens": 0, "output_tokens": 2, "cache_read_input_tokens": 0,
             "cache_creation_input_tokens": 0}
    records = {
        "claude": [_claude("assistant", 1, [{"type": "text", "text": "done"}], usage=usage)],
        "codex": [_codex("session_meta", 0, {"id": "codex"}), _codex_message("assistant", 1, "done"),
                  _codex_usage(2, last_token_usage={"input_tokens": 0, "output_tokens": 2, "total_tokens": 2})],
        "pi": [{"type": "session", "id": "pi", "version": 3},
               _pi("assistant", 1, [{"type": "text", "text": "done"}], usage={"input": 0, "output": 2})],
    }[kind]
    source = tmp_path / f"{kind}.jsonl"
    source.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")
    run = load(source)
    exported = run.to_dict()
    source.unlink()
    replay = Trajectory.from_dict(exported)
    before = _assistant(run.steps)["field_evidence"]
    after = _assistant(replay.steps)["field_evidence"]
    assert before == after
    assert after["tokens.input"]["status"] == "observed"
    assert after["tokens.input"]["source_refs"]
    assert after["tokens.input"]["source_refs"][0]["member_id"] in {
        member["id"] for member in replay.import_report["members"] if member["status"] == "included"
    }
    assert sum(step["tokens"]["total"] for step in run.steps) == sum(step["tokens"]["total"] for step in replay.steps) == 2
