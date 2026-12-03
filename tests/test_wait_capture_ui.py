"""Explicit timing attachments stay scoped to one recording and browser."""
from __future__ import annotations

from copy import deepcopy
import json
from urllib.error import HTTPError
from urllib.parse import quote
from urllib.request import urlopen

from gradio_client import Client, handle_file
from jsonschema import Draft202012Validator
from test_view_schemas import _strict
import pytest

import agent_trajviz as tv
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


def make_timing_run(marker="CAPTURED", count=126):
    return tv.Trajectory.from_steps([
        {"index": 7, "role": "assistant", "session_id": "run", "id": f"m-{position}",
         "parts": [{"type": "text", "text": f"{marker}-{position}"}]}
        for position in range(count)
    ])


def make_capture(run):
    refs = [{"step_position": len(run.steps) - 1}]
    return {
        "type": "trajviz-monotonic-wait-capture", "schema_version": 1, "profile": "trajviz_monotonic_v1",
        "capture_id": "captured-two-leaves", "clock": {"domain_id": "controlled", "origin_id": "capture-clock", "kind": "monotonic", "unit": "ns"},
        "source": {"snapshot_sha256": run.wait_capture_snapshot_sha256, "step_count": len(run.steps), "complete": True,
                   "omitted_intervals": 0, "omitted_events": 0, "omitted_dependencies": 0},
        "scope": {"id": "tested-join", "kind": "joined_workflow", "start_ns": 0, "end_ns": 10,
                  "source_event_id": "start", "sink_event_id": "resume", "source_refs": refs},
        "intervals": [{"id": owner, "operation_id": owner, "owner_id": owner, "kind": "execution", "start_ns": 0,
                       "end_ns": end, "evidence": "observed", "exclusive": True, "copied": False, "envelope": False,
                       "alias_of": None, "source_refs": refs} for owner, end in (("worker-a", 10), ("worker-b", 4))],
        "events": [{"id": event, "at_ns": at, "source_refs": refs} for event, at in
                   (("start", 0), ("end-a", 10), ("end-b", 4), ("resume", 10))],
        "segments": [{"id": "segment-" + owner, "interval_id": owner, "from_event_id": "start", "to_event_id": event,
                      "source_refs": refs} for owner, event in (("worker-a", "end-a"), ("worker-b", "end-b"))],
        "prerequisites": [],
        "joins": [{"id": "join-workers", "owner_id": "main", "request_event_id": "start", "wait_start_event_id": "start",
                   "resume_event_id": "resume", "wait_mode": "all", "targets": ["end-a", "end-b"], "satisfied_by": ["end-a", "end-b"],
                   "outcome": "satisfied", "blocking_continuation": True, "source_refs": refs}],
    }


def test_scoped_timing_capture_roundtrips_and_can_be_detached():
    run = make_timing_run(count=3)
    capture = make_capture(run)
    schema = tv.wait_capture_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(capture)
    attached = run.with_wait_capture(capture)
    view = attached.view("wait_accounting").to_dict()
    Draft202012Validator(_strict(tv.view_schema("wait_accounting"))).validate(view)
    data = view["data"]
    assert data["critical_path"]["duration_ns"] == 10
    assert data["parallel"]["elapsed_union_ns"] == 10
    assert data["parallel"]["cumulative_execution_ns"] == 14
    assert data["parallel"]["concurrent_union_ns"] == 4
    assert data["timing_capture"]["blocked_waits"]["union_ns"] == 10
    assert data["scope"]["capture_complete"] is None
    assert run.wait_capture is None
    detached = attached.with_wait_capture(None)
    assert detached.wait_capture is None and detached.view("wait_accounting").data["critical_path"]["duration_ns"] is None
    assert attached.wait_capture == capture
    for include_raw in (False, True):
        portable = attached.to_dict(include_raw=include_raw)
        restored = tv.Trajectory.from_dict(json.loads(json.dumps(portable)))
        assert restored.wait_capture == capture
        assert restored.view("wait_accounting").to_dict() == view
        portable["wait_capture"]["source"]["snapshot_sha256"] = "0" * 64
        with pytest.raises(ValueError):
            tv.Trajectory.from_dict(portable)
    invalid = deepcopy(capture)
    invalid["clock"]["kind"] = "wall"
    with pytest.raises(ValueError):
        run.with_wait_capture(invalid)
    changing_recording = make_timing_run(marker="DIFFERENT", count=3)
    with pytest.raises(ValueError):
        changing_recording.with_wait_capture(capture)
    raw_claim = tv.Trajectory.from_dict({**run.to_dict(), "raw": {"wait_capture": capture}})
    assert raw_claim.wait_capture is None


def test_timing_only_pages_in_combined_view():
    run = make_timing_run(count=3)
    attached = run.with_wait_capture(make_capture(run))
    first = attached.view("wait_accounting", limit=1).data
    assert first["waits"] == [] and first["window"]["next_offset"] == 1
    second = attached.view("wait_accounting", offset=first["window"]["next_offset"], limit=1).data
    assert second["timing_capture"]["rows"][0]["id"] == "worker-b"
    assert second["window"]["next_offset"] is None
    assert second["parallel"] == first["parallel"]
    focused = attached.view("wait_accounting", focus_position=0).data
    assert focused["timing_capture"]["rows"] == [] and focused["parallel"] == first["parallel"]


def test_served_attach_clear_download_and_session_isolation(tasks_dashboard, tmp_path):
    run = make_timing_run()
    trajectory = tmp_path / "session.json"
    timing = tmp_path / "timing.json"
    trajectory.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    timing.write_text(json.dumps(make_capture(run)), encoding="utf-8")
    app = tasks_dashboard
    first, second = (Client(app.local_url, verbose=False, download_files=False) for _ in range(2))
    for client in (first, second):
        _load(app, client, trajectory)

    mounted = _call(app, first, "attach", {"Attach timing capture": handle_file(str(timing))})
    assert "Timing capture attached." in mounted["wait-capture-status"]
    assert "captured-two-leaves" in mounted["wait-accounting-result"]
    assert 'href="#tv-position-125"' in mounted["wait-accounting-result"]
    other = second.predict(False, api_name="/wait_accounting_inspect")
    assert "captured-two-leaves" not in other
    download = mounted["Export trajectory with timing capture"]
    if isinstance(download, dict):
        download = download.get("path") or download.get("value")
    if isinstance(download, dict):
        download = download.get("path")
    assert isinstance(download, str)
    endpoint = app.local_url.rstrip("/") + "/gradio_api/file=" + quote(download, safe="/")
    with urlopen(endpoint, timeout=20) as response:
        restored = tv.Trajectory.from_dict(json.load(response))
    assert restored.wait_capture == make_capture(run)
    assert restored.view("wait_accounting").data["critical_path"]["duration_ns"] == 10
    cleared = _call(app, first, "detach")
    assert "Timing capture cleared." in cleared["wait-capture-status"]
    assert "captured-two-leaves" not in cleared["wait-accounting-result"]
    with pytest.raises(HTTPError):
        urlopen(endpoint, timeout=20)
    replacement = tmp_path / "replacement.json"
    replacement.write_text(json.dumps(make_timing_run("REPLACED").to_dict()), encoding="utf-8")
    _load(app, first, replacement)
    rejected = _call(app, first, "attach", {"Attach timing capture": handle_file(str(timing))})
    assert "This timing capture belongs to a different trajectory." in rejected["wait-capture-status"]
