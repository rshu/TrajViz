"""Real local monotonic recording, independent arithmetic and inert replay."""
from __future__ import annotations

from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from threading import Event, Thread
from time import monotonic_ns
from unittest.mock import patch

import pytest

import agent_trajviz as tv


def _work(rounds):
    digest = hashlib.sha256()
    for _ in range(rounds):
        digest.update(b"offline controlled computation" * 1024)
    return digest.hexdigest()


def _record(tmp_path):
    rows = [{"role": "assistant", "text_preview": "Recorded local setup checksum.", "tool_calls": [
        {"tool_name": "local_digest", "tool_id": f"setup-{i}", "input": {"size": 1},
         "output": hashlib.sha256(bytes([i])).hexdigest()}]} for i in range(120)]
    rows.extend({"role": "assistant", "text_preview": "Recorded local operation."} for _ in range(7))
    captured = {}
    gate = Event()

    def worker(name, rounds):
        gate.wait()
        start = monotonic_ns()
        output = _work(rounds)
        end = monotonic_ns()
        captured[name] = start, end, output

    workers = {name: Thread(target=worker, args=(name, rounds)) for name, rounds in (("a", 32), ("b", 64))}
    for thread in workers.values():
        thread.start()
    start = monotonic_ns()
    before_output = _work(16)
    request = monotonic_ns()
    gate.set()
    wait_start = monotonic_ns()
    for thread in workers.values():
        thread.join()
    resume = monotonic_ns()
    middle_output = _work(128)
    final_request = monotonic_ns()
    final_wait_start = monotonic_ns()
    workers["b"].join()  # Already satisfied: retain the envelope, no blocking claim.
    final_resume = monotonic_ns()
    after_output = _work(16)
    sink = monotonic_ns()
    def ref(position):
        return [{"step_position": position}]
    stamps = {"start": (start, 120), "request": (request, 123), "wait-start": (wait_start, 123), "resume": (resume, 123),
              "final-request": (final_request, 125), "final-wait-start": (final_wait_start, 125),
              "final-resume": (final_resume, 125), "sink": (sink, 126)}
    for name, (lo, hi, _) in captured.items():
        stamps[name + "-start"], stamps[name + "-end"] = (lo, 121 if name == "a" else 122), (hi, 121 if name == "a" else 122)
    operations = [("before", "parent", "start", "request", 120, before_output),
                  ("a", "worker-a", "a-start", "a-end", 121, captured["a"][2]),
                  ("b", "worker-b", "b-start", "b-end", 122, captured["b"][2]),
                  ("middle", "parent", "resume", "final-request", 124, middle_output),
                  ("after", "parent", "final-resume", "sink", 126, after_output)]
    intervals, segments = [], []
    for name, owner, left, right, position, output in operations:
        rows[position]["tool_calls"] = [{"tool_name": "local_hash", "tool_id": name, "input": {"operation": name}, "output": output}]
        intervals.append({"id": name, "operation_id": name, "owner_id": owner, "kind": "execution",
            "start_ns": stamps[left][0], "end_ns": stamps[right][0], "evidence": "observed", "exclusive": True,
            "copied": False, "envelope": False, "alias_of": None, "source_refs": ref(position)})
        segments.append({"id": "segment-" + name, "interval_id": name, "from_event_id": left, "to_event_id": right, "source_refs": ref(position)})
    for position in (123, 125):
        rows[position]["tool_calls"] = [{"tool_name": "local_join", "tool_id": str(position), "input": {}, "output": "Returned"}]
    source = tmp_path / "local-recording.json"
    source.write_text(json.dumps(tv.Trajectory.from_steps(rows).to_dict()), encoding="utf-8")
    run = tv.load(source)
    capture = {"type": "trajviz-monotonic-wait-capture", "schema_version": 1, "profile": "trajviz_monotonic_v1", "capture_id": "controlled-recording",
        "source": {"snapshot_sha256": run.wait_capture_snapshot_sha256, "step_count": len(rows), "complete": True,
                   "omitted_intervals": 0, "omitted_events": 0, "omitted_dependencies": 0},
        "clock": {"domain_id": "single-process-monotonic", "origin_id": "one-local-recording", "kind": "monotonic", "unit": "ns"},
        "scope": {"id": "recorded-workflow", "kind": "joined_workflow", "start_ns": start, "end_ns": sink,
                  "source_event_id": "start", "sink_event_id": "sink", "source_refs": ref(120) + ref(126)},
        "intervals": intervals, "events": [{"id": identity, "at_ns": at, "source_refs": ref(position)} for identity, (at, position) in stamps.items()],
        "segments": segments, "prerequisites": [{"id": "launch-" + name, "from_event_id": "request", "to_event_id": name + "-start",
            "semantics": "specific", "source_refs": ref(121 if name == "a" else 122)} for name in ("a", "b")],
        "joins": [{"id": "all-workers", "owner_id": "parent", "request_event_id": "request", "wait_start_event_id": "wait-start",
                   "resume_event_id": "resume", "wait_mode": "all", "targets": ["a-end", "b-end"], "satisfied_by": ["a-end", "b-end"],
                   "outcome": "satisfied", "blocking_continuation": max(captured[name][1] for name in captured) > wait_start, "source_refs": ref(123)},
                  {"id": "already-finished", "owner_id": "parent", "request_event_id": "final-request", "wait_start_event_id": "final-wait-start",
                   "resume_event_id": "final-resume", "wait_mode": "specific", "targets": ["b-end"], "satisfied_by": ["b-end"],
                   "outcome": "satisfied", "blocking_continuation": False, "source_refs": ref(125)}]}
    return run, capture, source


def _union_and_concurrency(intervals):
    changes = defaultdict(int)
    cumulative = 0
    for row in intervals:
        lo, hi = row["start_ns"], row["end_ns"]
        cumulative += hi - lo
        if hi > lo:
            changes[lo] += 1
            changes[hi] -= 1
    union = concurrent = peak = count = 0
    previous = None
    for at in sorted(changes):
        if previous is not None:
            union += at - previous if count else 0
            concurrent += at - previous if count >= 2 else 0
        count += changes[at]
        peak = max(peak, count)
        previous = at
    return union, cumulative, concurrent, peak


@pytest.mark.parametrize("include_raw", [False, True])
def test_real_monotonic_recording_reconciles_and_replays_after_source_removal(tmp_path, include_raw):
    run, capture, source = _record(tmp_path)
    attached = run.with_wait_capture(capture)
    assert run.wait_capture is None  # Attachment is immutable and explicitly selected.
    result = attached.view("wait_accounting").to_dict()
    data = result["data"]
    actual = data["parallel"]
    oracle = _union_and_concurrency(capture["intervals"])
    assert actual["status"] == "qualified"
    assert (actual["elapsed_union_ns"], actual["cumulative_execution_ns"], actual["concurrent_union_ns"], actual["peak_concurrency"]) == oracle
    intervals = {row["id"]: row for row in capture["intervals"]}
    def duration(identity):
        return intervals[identity]["end_ns"] - intervals[identity]["start_ns"]
    expected_chain = duration("before") + max(duration("a"), duration("b")) + duration("middle") + duration("after")
    path = data["timing_capture"]["path"]
    assert path["longest_chain_ns"] == expected_chain
    assert "resume" in path["representative_event_ids"] and "final-request" in path["representative_event_ids"]
    assert path["unclassified_gap_ns"] == capture["scope"]["end_ns"] - capture["scope"]["start_ns"] - expected_chain
    assert path["complete_elapsed_ns"] is None if path["unclassified_gap_ns"] else path["complete_elapsed_ns"] == expected_chain
    first, second = data["timing_capture"]["joins"]
    assert first["wait_mode"] == "all" and second["wait_mode"] == "specific"
    assert second["observed_window_ns"] >= 0 and second["exclusive_blocked_ns"] is None
    focused = attached.view("wait_accounting", focus_position=125).data["timing_capture"]
    assert focused["joins"][0]["id"] == "already-finished"
    portable = json.loads(json.dumps(attached.to_dict(include_raw=include_raw)))
    source.unlink()

    def no_io(*args, **kwargs):
        raise AssertionError("Saved recording replay must not execute actions or read source paths")

    with ExitStack() as stack:
        for target in ("builtins.open", "os.open", "pathlib.Path.open", "pathlib.Path.read_bytes", "pathlib.Path.read_text", "subprocess.run", "subprocess.Popen", "os.system"):
            stack.enter_context(patch(target, no_io))
        restored = tv.Trajectory.from_dict(portable)
        assert restored.wait_capture == attached.wait_capture
        assert restored.view("wait_accounting").to_dict() == result
