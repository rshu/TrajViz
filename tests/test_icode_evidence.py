"""ICode recorded group contributions and reconstructed context have distinct evidence."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_trajviz import Trajectory, load
from agent_trajviz.insight.formats.icode import _convert_icode_to_internal
from agent_trajviz.insight.parser import parse_steps

_MISSING = object()


def _stamp(second: int) -> str:
    return f"2026-01-01T00:00:{second:02d}Z"


def _message(role: str, second: int, contents: list, count: object = _MISSING) -> dict:
    props: dict = {"_chrys_created_at": _stamp(second)}
    if count is not _MISSING:
        props["_group"] = {"token_count": count}
    return {"role": role, "message_id": f"{role}-{second}", "contents": contents,
            "additional_properties": props}


def _session(messages: list[dict], *, overhead: object = _MISSING, compressed: list | None = None) -> dict:
    state: dict = {"messages": messages}
    if overhead is not _MISSING:
        state["last_usage"] = {"system_overhead_tokens": overhead}
    return {"meta": {"session_id": "icode", "schema_version": 1,
                     "created_at": _stamp(0), "updated_at": _stamp(20)},
            "state": state, "_chrys_export": {"format": "chrys-expanded-session-v1",
                                               "compressed_contexts": compressed or []}}


def _steps(raw: dict) -> list[dict]:
    return parse_steps(_convert_icode_to_internal(raw))


def _text(text: str) -> list[dict]:
    return [{"type": "text", "text": text}]


def _call(call_id: str = "call", *, arguments: object = _MISSING, timing: dict | None = None) -> dict:
    item: dict = {"type": "function_call", "call_id": call_id, "name": "read"}
    if arguments is not _MISSING:
        item["arguments"] = arguments
    if timing is not None:
        item["additional_properties"] = {"_chrys_timing": timing}
    return item


def _result(call_id: str = "call", *, result: object = _MISSING, failed: object = _MISSING) -> dict:
    item: dict = {"type": "function_result", "call_id": call_id, "additional_properties": {}}
    if result is not _MISSING:
        item["result"] = result
    if failed is not _MISSING:
        item["additional_properties"]["failed"] = failed
    return item


@pytest.mark.parametrize("count,status,total", [
    (_MISSING, "unavailable", 0), (None, "unavailable", 0), (False, "unavailable", 0),
    (-1, "unavailable", 0), (0, "observed", 0), (12, "observed", 12), (1.5, "derived", 1),
])
def test_group_counter_presence_before_numeric_defaults(count: object, status: str, total: int) -> None:
    step = _steps(_session([_message("assistant", 1, _text("response"), count)]))[0]
    assert step["tokens"]["total"] == total
    fields = step["field_evidence"]
    assert fields["tokens.total"]["status"] == status
    assert all(fields[f"tokens.{key}"]["status"] == "unavailable" for key in
               ("input", "output", "reasoning", "cache_read", "cache_write"))
    assert fields["context"]["status"] == ("partial" if status != "unavailable" else "unavailable")
    assert fields["text"]["status"] == "observed"


@pytest.mark.parametrize("call_count,result_count,status,total", [
    (5, 3, "derived", 8), (5, _MISSING, "partial", 5), (0, 0, "derived", 0),
    (_MISSING, 0, "partial", 0), (_MISSING, _MISSING, "unavailable", 0),
])
def test_split_call_result_group_contributions(call_count: object, result_count: object,
                                             status: str, total: int) -> None:
    step = _steps(_session([
        _message("assistant", 1, [_call(arguments={})], call_count),
        _message("tool", 2, [_result(result="", failed=False)], result_count),
    ]))[0]
    assert step["tokens"]["total"] == total
    assert step["field_evidence"]["tokens.total"]["status"] == status
    fields = step["tool_calls"][0]["metadata"]["field_evidence"]
    assert fields["tool_inputs"]["status"] == "derived"
    assert fields["tool_outputs"]["status"] == "observed"
    assert fields["tool_outcomes"]["status"] == "derived"
    assert fields["duration"]["status"] == "estimated"
    assert fields["tool_inputs"]["source_refs"][0]["raw_index"] == 0
    assert fields["tool_outputs"]["source_refs"][0]["raw_index"] == 1


def test_result_message_contribution_is_credited_only_once_for_multiple_calls() -> None:
    step = _steps(_session([
        _message("assistant", 1, [_call("one", arguments={}), _call("two", arguments={})], 10),
        _message("tool", 2, [_result("one", result="a"), _result("two", result="b")], 6),
    ]))[0]
    assert step["tokens"]["total"] == 16
    fact = step["field_evidence"]["tokens.total"]
    assert fact["status"] == "derived"
    assert [ref["raw_index"] for ref in fact["source_refs"]] == [0, 1]


def test_missing_and_orphan_tool_fields_never_observe_synthetic_placeholders() -> None:
    pending = _steps(_session([_message("assistant", 1, [_call()], 0)]))[0]["tool_calls"][0]
    assert pending["status"] == "error"  # Existing normalized missing-result behavior.
    fields = pending["metadata"]["field_evidence"]
    assert all(fields[key]["status"] == "unavailable" for key in fields)
    orphan = _steps(_session([_message("tool", 1, [_result(result="")], 0)]))[0]["tool_calls"][0]
    assert orphan["metadata"]["field_evidence"]["tool_inputs"]["status"] == "unavailable"
    assert orphan["metadata"]["field_evidence"]["tool_outputs"]["status"] == "observed"
    assert orphan["metadata"]["field_evidence"]["tool_outcomes"]["status"] == "estimated"


def test_recorded_call_clocks_and_message_completion_estimates_are_separate() -> None:
    steps = _steps(_session([
        _message("assistant", 1, [_call(arguments={}, timing={"started_at": _stamp(1), "finished_at": _stamp(2)})], 5),
        _message("tool", 3, [_result(result="ok", failed=False)], 3),
        _message("assistant", 4, _text("done"), 2),
    ]))
    assert steps[0]["tool_calls"][0]["metadata"]["field_evidence"]["duration"]["basis"] == "icode.recorded_call_endpoints"
    assert steps[0]["field_evidence"]["duration"]["status"] == "estimated"
    assert steps[0]["field_evidence"]["duration"]["basis"] == "icode.next_message_boundary"
    assert steps[-1]["field_evidence"]["duration"]["basis"] == "icode.session_updated_boundary"


def test_context_reconstruction_and_compaction_summary_estimate() -> None:
    messages = [_message("assistant", 1, _text("one"), 10),
                _message("assistant", 2, _text("two"), 20),
                _message("assistant", 3, _text("three"), 5)]
    steps = _steps(_session(messages, overhead=0, compressed=[{
        "message_start": 0, "message_end": 2, "summary_text": "12345678",
    }]))
    assert [step["tokens"].get("context_window") for step in steps] == [10, 30, 2, 7]
    assert [step["field_evidence"]["context"]["status"] for step in steps] == ["derived", "derived", "estimated", "estimated"]
    checkpoint = steps[2]
    assert checkpoint["field_evidence"]["tokens.total"]["status"] == "unavailable"
    assert checkpoint["field_evidence"]["text"]["status"] == "derived"
    assert "four characters" in steps[-1]["field_evidence"]["context"]["reason"]
    assert sum(step["tokens"]["total"] for step in steps) == 35


def test_no_source_context_defaults_and_unrendered_group_are_explicit() -> None:
    missing = _steps(_session([_message("assistant", 1, _text("no counters"))]))[0]
    assert missing["tokens"]["context_window"] == 0
    assert missing["field_evidence"]["context"]["status"] == "unavailable"
    dropped = _message("user", 1, [], 10)
    step = _steps(_session([dropped, _message("assistant", 2, _text("done"), 2)], overhead=0))[0]
    # This unrendered user contribution is retained by the existing converter.
    assert step["tokens"]["context_window"] == 12
    assert step["field_evidence"]["context"]["status"] == "derived"
    ignored = _message("tool", 1, [], 10)
    step = _steps(_session([ignored, _message("assistant", 2, _text("done"), 2)], overhead=0))[0]
    assert step["tokens"]["context_window"] == 2  # Preserve the existing numeric projection.
    assert step["field_evidence"]["context"]["status"] == "partial"


def test_bounded_context_references_preserve_large_session_totals() -> None:
    messages = [_message("assistant", 1, _text(str(index)), 1) for index in range(300)]
    steps = _steps(_session(messages, overhead=0))
    assert sum(step["tokens"]["total"] for step in steps) == 300
    assert steps[-1]["tokens"]["context_window"] == 300
    fact = steps[-1]["field_evidence"]["context"]
    assert fact["status"] == "partial"
    assert len(fact["source_refs"]) == 256


def test_zero_usage_and_evidence_survive_lightweight_export(tmp_path: Path) -> None:
    source = tmp_path / "icode.json"
    source.write_text(json.dumps(_session([_message("assistant", 1, _text("done"), 0)], overhead=0)), encoding="utf-8")
    run = load(source)
    assert not run.tokens_estimated
    saved = run.to_dict()
    source.unlink()
    replay = Trajectory.from_dict(saved)
    assert replay.steps[0]["tokens"]["total"] == 0
    assert replay.steps[0]["field_evidence"] == run.steps[0]["field_evidence"]
    assert replay.steps[0]["field_evidence"]["tokens.total"]["status"] == "observed"
    assert replay.steps[0]["field_evidence"]["tokens.input"]["status"] == "unavailable"
    assert replay.steps[0]["field_evidence"]["context"]["status"] == "derived"


def test_committed_icode_fixture_retains_native_totals_and_source_semantics() -> None:
    fixture = Path(__file__).parent / "fixtures" / "icode_minimal.json"
    run = load(fixture)
    main = [step for step in run.steps if step.get("session_id") == "session-main-0001"]
    assert [step["tokens"]["total"] for step in main if step["role"] == "assistant"] == [60, 55, 110, 70]
    assert main[-1]["tokens"]["context_window"] == 267
    assert main[-1]["field_evidence"]["context"]["status"] == "estimated"
    assert run.raw["token_usage"] == {"total_tokens": 1200, "prompt_tokens": 1000, "completion_tokens": 200}
    assert all(step["field_evidence"]["tokens.input"]["status"] == "unavailable" for step in run.steps)
