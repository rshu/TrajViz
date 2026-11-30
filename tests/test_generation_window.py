"""Parallel tool calls must not be double-counted, and a collapsed generation
window must not contribute output tokens against zero seconds.

Agents issue tool calls in parallel inside one step. Summing per-call
durations over-counts the overlap, which both inflates Tool time and drives
the output tok/s denominator to zero -- at which point the step's tokens are
credited to no time at all and the headline rate runs away.
"""

from __future__ import annotations

import unittest

from agent_trajviz.insight.metrics import (
    build_message_metrics,
    compute_metrics,
    generation_seconds,
    non_spawn_tool_seconds,
)


def _step(index, *, duration, tool_calls=None, output_tokens=100):
    calls = tool_calls or []
    return {
        "index": index,
        "role": "assistant",
        "duration": duration,
        "parts": [],
        "tool_calls": calls,
        "tool_call_count": len(calls),
        "finish": "stop",
        "tokens": {"total": output_tokens, "input": 0, "output": output_tokens,
                   "reasoning": 0, "cache_read": 0, "cache_write": 0},
        "time_created_ms": 0,
        "time_completed_ms": int(duration * 1000),
    }


def _call(name, *, start_ms=None, end_ms=None, duration_ms=None):
    tc = {"tool_name": name, "status": "success"}
    if start_ms is not None:
        tc["time_start"] = start_ms
        tc["time_end"] = end_ms
    if duration_ms is not None:
        tc["duration_ms"] = duration_ms
    return tc


class ParallelToolWindowTests(unittest.TestCase):
    def test_overlapping_calls_count_their_union_not_their_sum(self):
        # Three calls issued together, each 8s, overlapping into one 10s window.
        step = _step(0, duration=20.0, tool_calls=[
            _call("bash", start_ms=0, end_ms=8_000),
            _call("bash", start_ms=1_000, end_ms=9_000),
            _call("bash", start_ms=2_000, end_ms=10_000),
        ])
        # Sum would be 24s -- more than the union and more than a 20s step.
        self.assertAlmostEqual(non_spawn_tool_seconds(step), 10.0, places=3)

    def test_disjoint_calls_still_add_up(self):
        step = _step(0, duration=20.0, tool_calls=[
            _call("bash", start_ms=0, end_ms=3_000),
            _call("bash", start_ms=10_000, end_ms=14_000),
        ])
        self.assertAlmostEqual(non_spawn_tool_seconds(step), 7.0, places=3)

    def test_touching_windows_are_one_run(self):
        step = _step(0, duration=20.0, tool_calls=[
            _call("bash", start_ms=0, end_ms=5_000),
            _call("bash", start_ms=5_000, end_ms=9_000),
        ])
        self.assertAlmostEqual(non_spawn_tool_seconds(step), 9.0, places=3)

    def test_unstamped_durations_are_summed_as_before(self):
        step = _step(0, duration=20.0, tool_calls=[
            _call("bash", duration_ms=4_000),
            _call("bash", duration_ms=6_000),
        ])
        self.assertAlmostEqual(non_spawn_tool_seconds(step), 10.0, places=3)

    def test_generation_window_reflects_the_union(self):
        step = _step(0, duration=20.0, tool_calls=[
            _call("bash", start_ms=0, end_ms=8_000),
            _call("bash", start_ms=1_000, end_ms=9_000),
        ])
        gen_s, tool_wait_s = generation_seconds(step)
        self.assertAlmostEqual(tool_wait_s, 9.0, places=3)
        self.assertAlmostEqual(gen_s, 11.0, places=3)


class CollapsedGenerationWindowTests(unittest.TestCase):
    def test_step_with_no_generation_window_is_left_out_of_the_rate(self):
        # The tool stamps span the entire step: there is no measurable
        # generation time, so crediting 100 output tokens to it is meaningless.
        step = _step(0, duration=10.0, output_tokens=100,
                     tool_calls=[_call("bash", start_ms=0, end_ms=10_000)])
        m = compute_metrics([step], {}, build_message_metrics([step]))
        self.assertEqual(m["output_throughput_timed_steps"], 0)
        self.assertIsNone(m["output_tokens_per_sec"])
        # The omission is disclosed rather than silent.
        self.assertTrue(m["output_throughput_incomplete"])
        self.assertEqual(m["output_throughput_total_steps"], 1)

    def test_normal_step_still_produces_a_rate(self):
        step = _step(0, duration=10.0, output_tokens=100,
                     tool_calls=[_call("bash", start_ms=0, end_ms=5_000)])
        m = compute_metrics([step], {}, build_message_metrics([step]))
        self.assertEqual(m["output_throughput_timed_steps"], 1)
        self.assertEqual(m["output_tokens_per_sec"], 20.0)


if __name__ == "__main__":
    unittest.main()


def _claude_transcript(tmp_path):
    """A prompt at 0 s, then one response persisted as a thinking block at 20 s and text at 21 s.

    Claude Code writes each content block when it finishes, so all 20 s before
    the first block are generation of that block, not idle time.
    """
    import json

    sid = "gen-window"
    base = "2026-10-26T10:00:"
    blocks = [({"type": "thinking", "thinking": "Plan the answer carefully."}, "20.000Z"),
              ({"type": "text", "text": "Here is the answer."}, "21.000Z")]
    records = [{"type": "user", "sessionId": sid, "uuid": "u1", "timestamp": base + "00.000Z",
                "message": {"role": "user", "content": "Explain the bug."}}]
    for n, (block, stamp) in enumerate(blocks):
        records.append({"type": "assistant", "sessionId": sid, "uuid": f"a{n}", "parentUuid": "u1" if not n else "a0",
                        "timestamp": base + stamp,
                        "message": {"role": "assistant", "id": "m1", "model": "claude-x", "content": [block],
                                    "stop_reason": "end_turn" if n else None,
                                    "usage": {"input_tokens": 10, "output_tokens": 630}}})
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return path


def test_claude_generation_rate_counts_time_before_the_first_persisted_block(tmp_path):
    import agent_trajviz as tv

    run = tv.load(_claude_transcript(tmp_path))
    # 630 output tokens from the request at 0 s to the last block at 21 s: 30 tok/s, not 630.
    assert run.metrics["output_tokens_per_sec"] == 30.0


def test_claude_generation_before_the_first_block_is_not_reported_as_idle(tmp_path):
    import json

    import agent_trajviz as tv

    # A tool result lands at 3 s; the next response's first block is persisted at 23 s.
    sid, base = "idle-gap", "2026-10-26T10:00:"
    records = [
        {"type": "user", "sessionId": sid, "uuid": "u1", "timestamp": base + "00.000Z",
         "message": {"role": "user", "content": "Run the tests."}},
        {"type": "assistant", "sessionId": sid, "uuid": "a1", "parentUuid": "u1", "timestamp": base + "02.000Z",
         "message": {"role": "assistant", "id": "m1", "model": "claude-x", "stop_reason": "tool_use",
                     "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "pytest"}}],
                     "usage": {"input_tokens": 10, "output_tokens": 20}}},
        {"type": "user", "sessionId": sid, "uuid": "u2", "parentUuid": "a1", "timestamp": base + "03.000Z",
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "1 failed"}]}},
        {"type": "assistant", "sessionId": sid, "uuid": "a2", "parentUuid": "u2", "timestamp": base + "23.000Z",
         "message": {"role": "assistant", "id": "m2", "model": "claude-x",
                     "content": [{"type": "thinking", "thinking": "Why did it fail?"}],
                     "usage": {"input_tokens": 30, "output_tokens": 630}}},
        {"type": "assistant", "sessionId": sid, "uuid": "a3", "parentUuid": "a2", "timestamp": base + "24.000Z",
         "message": {"role": "assistant", "id": "m2", "model": "claude-x", "stop_reason": "end_turn",
                     "content": [{"type": "text", "text": "The fixture is stale."}],
                     "usage": {"input_tokens": 30, "output_tokens": 630}}},
    ]
    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    rows = tv.load(path).view("step_analytics").data
    rows = rows.get("steps", rows) if isinstance(rows, dict) else rows
    answer = [row for row in rows if row["role"] == "assistant"][-1]
    assert answer["idle_before_s"] == 0.0


def _request_capture_timing_records():
    """A captured request starts after 20 seconds of client-side preparation."""
    return [
        {"type": "user", "sessionId": "captured", "uuid": "u1", "timestamp": "2026-11-30T00:00:00Z",
         "message": {"role": "user", "content": "Explain the change."}},
        {"type": "api-request", "sessionId": "captured", "id": "r1", "parentUuid": "u1",
         "timestamp": "2026-11-30T00:00:20Z", "params": {"model": "claude-x", "max_tokens": 1000}},
        {"type": "assistant", "sessionId": "captured", "uuid": "a1", "parentUuid": "u1",
         "timestamp": "2026-11-30T00:00:21Z",
         "message": {"role": "assistant", "id": "m1", "model": "claude-x",
                     "content": [{"type": "thinking", "thinking": "Check the change."}],
                     "usage": {"input_tokens": 10, "output_tokens": 200}}},
        {"type": "assistant", "sessionId": "captured", "uuid": "a2", "parentUuid": "a1",
         "timestamp": "2026-11-30T00:00:22Z",
         "message": {"role": "assistant", "id": "m1", "model": "claude-x", "stop_reason": "end_turn",
                     "content": [{"type": "text", "text": "The change is complete."}],
                     "usage": {"input_tokens": 10, "output_tokens": 200}}},
    ]


def _load_request_capture_records(tmp_path, records):
    import json

    import agent_trajviz as tv

    path = tmp_path / "session.jsonl"
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(path)


def test_claude_captured_request_excludes_client_preparation_from_generation(tmp_path):
    run = _load_request_capture_records(tmp_path, _request_capture_timing_records())
    assert len(run.steps) == 2  # Request captures never become conversation steps.
    assert run.metrics["output_tokens_per_sec"] == 100.0  # 200 tokens / (22 - 20) s.
    assert run.steps[-1]["request_started_ms"] == 1795996820000


def test_claude_request_capture_uses_identity_when_requests_overlap(tmp_path):
    records = _request_capture_timing_records()
    records.insert(2, {"type": "api-request", "sessionId": "captured", "id": "r2", "parentUuid": "u1",
                       "timestamp": "2026-11-30T00:00:20.500Z", "params": {"model": "claude-x"}})
    records[3]["requestId"] = "r1"
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996820000


def test_claude_ambiguous_request_captures_do_not_choose_the_latest(tmp_path):
    records = _request_capture_timing_records()
    records.insert(2, {"type": "api-request", "sessionId": "captured", "id": "r2", "parentUuid": "u1",
                       "timestamp": "2026-11-30T00:00:20.500Z", "params": {"model": "claude-x"}})
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996800000  # Transcript fallback, no request pairing.


def test_claude_request_capture_does_not_cross_compaction(tmp_path):
    records = _request_capture_timing_records()
    records.insert(2, {"type": "system", "subtype": "compact_boundary", "sessionId": "captured",
                       "uuid": "compact", "timestamp": "2026-11-30T00:00:20.500Z"})
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996820500


def test_claude_request_capture_rejects_a_different_parent(tmp_path):
    records = _request_capture_timing_records()
    records[1]["parentUuid"] = "a-different-user-turn"
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996800000


def test_claude_request_capture_keeps_agent_streams_separate(tmp_path):
    records = _request_capture_timing_records()
    records.insert(2, {"type": "api-request", "sessionId": "captured", "agentId": "reviewer",
                       "id": "child-request", "parentUuid": "u1",
                       "timestamp": "2026-11-30T00:00:20.500Z", "params": {"model": "claude-x"}})
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996820000


def test_claude_request_capture_keeps_sessions_separate(tmp_path):
    records = _request_capture_timing_records()
    records[1]["sessionId"] = "other-session"
    run = _load_request_capture_records(tmp_path, records)
    assert run.steps[-1]["request_started_ms"] == 1795996800000
