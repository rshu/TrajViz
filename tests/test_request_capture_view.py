"""Saved request views preserve field availability through selection and replay."""

from __future__ import annotations

import json

from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from test_request_capture import document, run_steps
from test_view_schemas import _strict
from test_wait_capture_ui import make_capture


def test_request_evolution_compares_common_fields_and_explicit_predecessors():
    base = tv.Trajectory.from_steps(run_steps(), format="opencode", sha256="b" * 64)
    capture = document()
    first, second = capture["requests"]
    first["branch_id"] = second["branch_id"] = "same-position"
    first["body"]["system"] = "Original rules"
    first["body"]["parameters"] = {"temperature": 0, "cache_control": {"enabled": False}}
    second["body"]["system"] = "Updated rules"
    second["body"]["parameters"] = {"temperature": None, "cache_control": {"enabled": 0}, "stream": False}
    second["body"].pop("messages")
    second["redacted_fields"] = ["messages"]
    capture["requests"].append({
        "request_id": "request-three", "canonical_position": 3,
        "body": {"system": "A separate request"}, "branch_id": "same-position",
    })
    # Prepare the pin from the public API. from_steps normalizes its input.
    capture["source"]["snapshot_sha256"] = base.request_capture_snapshot_sha256
    run = base.with_request_capture(capture)
    inspected = run.view("prompt_construction", request_id="request-two")
    Draft202012Validator(_strict(tv.view_schema("prompt_construction"))).validate(inspected.to_dict())
    detail = inspected.data["selected_request"]
    assert detail["step_position"] == 3 and detail["step_index"] == base.steps[3]["index"]
    assert detail["evidence_quality"]["provider_request_verified"] is False
    assert detail["field_availability"]["messages"] == "redacted"
    assert detail["field_availability"]["tools"] == "recorded"
    assert detail["changes"]["groups_changed"] == {
        "system": True, "tools": False, "messages": None, "parameters": True,
    }
    assert all(item["kind"] != "message" for item in detail["changes"]["removed_components"])
    assert detail["changes"]["estimated_token_delta"] is None
    changes = {item["name"]: item for item in detail["changes"]["parameter_changes"]}
    assert changes["temperature"]["before"] == 0 and changes["temperature"]["after_known"]
    assert changes["temperature"]["after"] is None
    assert changes["stream"]["after"] is False and changes["stream"]["before_known"] is False
    assert set(changes) == {"temperature", "stream", "cache_control"}
    assert detail["text_evolution"]["rewrites"][0]["after_text"] == "Updated rules"
    assert not run.view("prompt_construction").data["selected_request"]["changes"]["available"]
    assert all(row["observed_prompt_tokens"] is None for row in inspected.data["evolution"])
    assert run.view("prompt_construction", evidence_source="trajectory").data == base.view("prompt_construction").data
    assert not base.view("prompt_construction", evidence_source="captured").data["available"]
    with pytest.raises(ValueError, match="Unknown prompt evidence source"):
        run.view("prompt_construction", evidence_source="incorrect")


def test_request_and_timing_captures_coexist_and_can_be_detached_independently():
    base = tv.Trajectory.from_steps(run_steps(), format="opencode", sha256="b" * 64)
    capture = document()
    capture["source"]["snapshot_sha256"] = base.request_capture_snapshot_sha256
    timing = make_capture(base)
    together = base.with_request_capture(capture).with_wait_capture(timing)
    reverse = base.with_wait_capture(timing).with_request_capture(capture)
    assert together.to_dict() == reverse.to_dict()
    expected = together.view("prompt_construction").to_dict()
    for include_raw in (True, False):
        replay = tv.Trajectory.from_dict(json.loads(json.dumps(together.to_dict(include_raw=include_raw))))
        assert replay.view("prompt_construction").to_dict() == expected
        assert replay.wait_capture == timing and replay.request_capture == capture
        assert replay.with_request_capture(None).wait_capture == timing
        assert replay.with_wait_capture(None).request_capture == capture
        draft = replay.request_capture
        draft["requests"][0]["body"]["system"] = "edited by caller"
        assert replay.request_capture == capture
    raw_only = {**base.to_dict(), "raw": {"request_capture": capture}}
    assert tv.Trajectory.from_dict(raw_only).request_capture is None


def test_a_changed_recording_cannot_project_or_export_a_stale_capture():
    base = tv.Trajectory.from_steps(run_steps(), format="opencode", sha256="b" * 64)
    capture = document()
    capture["source"]["snapshot_sha256"] = base.request_capture_snapshot_sha256
    run = base.with_request_capture(capture)
    base.steps[3]["role"] = "user"
    for operation in (lambda: run.view("prompt_construction"), run.to_dict):
        with pytest.raises(tv.RequestCaptureError) as caught:
            operation()
        assert caught.value.code == "capture_snapshot_mismatch"
    assert "request_capture" not in run.with_request_capture(None).to_dict()
