"""Explicit source links are checked against the pinned local request and step values."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import socket

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight import request_source
from agent_trajviz.insight.native_evidence import field_evidence, get_field_evidence
from test_prompt_browser_regressions import _function, _load_http, served_prompt_app as served_prompt_app
from test_request_capture_providers import ANTHROPIC_MESSAGES, OPENAI_RESPONSES, _document as provider_document, _queue
from test_request_capture_ui import _upload_capture
from test_tasks_workflow_http import _call
from test_view_schemas import _strict


VALUE = "Review a test fixture 中文."


def _steps():
    return [
        {"role": "user", "parts": [{"type": "text", "text": VALUE}], "time_completed_ms": 1760000000000},
        {"role": "assistant", "parts": [{"type": "text", "text": "Check fixture inputs"}],
         "tool_calls": [{"tool_name": "read", "tool_id": "tool-1", "input": {"empty": False, "limit": 0},
                         "output": "Fixture contents", "status": "completed", "time_end": 1760000000100}]},
        {"role": "assistant", "parts": [{"type": "text", "text": "Check passed"}]},
    ]


def _run(default=None):
    return tv.Trajectory.from_steps(_steps() if default is None else default, format="opencode")


def _binding(target, *, source=0, pointer="/parts/0/text"):
    return {"request_pointer": target, "step_position": source, "source_pointer": pointer}


def _capture(run, *, with_bindings=True):
    first = {"request_id": "first", "canonical_position": 1,
             "body": {"messages": [{"role": "user", "content": VALUE}]}}
    second = {"request_id": "second", "canonical_position": 2, "previous_request_id": "first",
              "body": {"messages": [{"role": "user", "content": VALUE}, {"role": "user", "content": VALUE},
                                    {"role": "tool", "content": "Fixture contents"},
                                    {"role": "assistant", "content": [{"type": "tool_use", "input": {"limit": 0, "empty": False}}]}]}}
    if with_bindings:
        first["source_bindings"] = [_binding("/body/messages/0/content")]
        second["source_bindings"] = [
            _binding("/body/messages/1/content"),
            _binding("/body/messages/2/content", source=1, pointer="/tool_calls/0/output"),
            _binding("/body/messages/3/content/0/input", source=1, pointer="/tool_calls/0/input"),
        ]
    return {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
            "capture_id": "local-test", "source": {"step_count": len(run.steps), "snapshot_sha256": run.request_capture_snapshot_sha256},
            "requests": [first, second]}


def _detail(run, identifier="second"):
    return run.view("prompt_construction", request_id=identifier).data["selected_request"]


def test_snapshot_pinned_binding_replays_and_keeps_occurrence_identity_separate(tmp_path, monkeypatch):
    base = _run()
    saved = _capture(base)
    before = deepcopy(saved)
    Draft202012Validator(tv.request_capture_schema()).validate(saved)
    original = base.with_request_capture(_capture(base, with_bindings=False))

    def forbidden(*args, **kwargs):
        pytest.fail("Request inclusion must not open files or network resources")

    with monkeypatch.context() as context:
        context.setattr(Path, "open", forbidden)
        context.setattr(socket, "socket", forbidden)
        attached = base.with_request_capture(saved)
        first, second = _detail(attached, "first"), _detail(attached)
    assert saved == before and attached.request_capture == before and base.request_capture is None
    assert first["source_bindings"][0]["source_id"] == second["source_bindings"][0]["source_id"]
    assert first["source_bindings"][0]["value_sha256"] == second["source_bindings"][0]["value_sha256"]
    assert first["source_bindings"][0]["occurrence_id"] != second["source_bindings"][0]["occurrence_id"]
    assert all(row["request_evidence"] == "recorded_value" and row["origin_evidence"] == "declared_exact_match"
               for row in second["source_bindings"])
    assert "Fixture contents" not in json.dumps(second["source_bindings"])
    assert [row["request_pointer"] for row in second["source_bindings"]] == [
        "/body/messages/1/content", "/body/messages/2/content", "/body/messages/3/content/0/input"]
    identity = ("id", "logical_id", "content_hash", "occurrence_id", "location")
    assert [[component[key] for key in identity] for component in second["components"]] == [
        [component[key] for key in identity] for component in _detail(original)["components"]]
    assert second["changes"] == _detail(original)["changes"]
    assert "source_bindings" not in _detail(original)
    assert second["evidence_quality"]["provider_request_verified"] is False
    report = attached.view("prompt_construction", request_id="second")
    Draft202012Validator(_strict(tv.view_schema("prompt_construction"))).validate(report.to_dict())
    for raw in (True, False):
        path = tmp_path / f"portable-{raw}.json"
        path.write_text(json.dumps(attached.to_dict(include_raw=raw)), encoding="utf-8")
        replay = tv.load(path)
        assert replay.request_capture == saved and _detail(replay) == second


@pytest.mark.parametrize("profile", ["canonical", "recorded"])
def test_analysis_bundle_includes_source_bindings_only_by_explicit_selection(profile):
    run = _run()
    saved = _capture(run)
    attached = run.with_request_capture(saved)
    omitted = tv.read_analysis_bundle(tv.prepare_analysis_bundle(attached, profile=profile).to_zip_bytes())
    assert omitted.run.request_capture is None
    assert "source_bindings" not in omitted.run.view("prompt_construction").data["selected_request"]
    included = tv.read_analysis_bundle(
        tv.prepare_analysis_bundle(attached, profile=profile, include_request_capture=True).to_zip_bytes(),
    )
    assert included.run.request_capture == saved
    assert _detail(included.run)["source_bindings"] == _detail(attached)["source_bindings"]


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_provider_profiles_accept_and_replay_normalized_request_bindings(profile):
    base = _run()
    capture = provider_document(profile, base)
    capture["requests"][0]["source_bindings"] = [_binding("/body/messages/0/content")]
    schema = Draft202012Validator(tv.request_capture_schema(profile=profile))
    schema.validate(capture)
    attached = base.with_request_capture(capture)
    value = _detail(attached, "client-1")["source_bindings"][0]
    assert value["request_pointer"] == "/body/messages/0/content" and value["step_position"] == 0
    assert attached.request_capture["requests"][0]["source_bindings"] == capture["requests"][0]["source_bindings"]
    assert "source_bindings" not in _detail(attached, "client-2")


@pytest.mark.parametrize("update,code", [
    ({"step_position": 2}, "invalid_source_binding_position"),
    ({"step_position": True}, "invalid_source_binding_position"),
    ({"request_pointer": "/body/messages/0/content~9"}, "invalid_source_binding_pointer"),
    ({"request_pointer": "/body/messages/01/content"}, "unresolved_source_binding_pointer"),
    ({"request_pointer": "/body/messages/99/content"}, "unresolved_source_binding_pointer"),
    ({"request_pointer": "/source/local/private/file"}, "invalid_source_binding_pointer"),
    ({"request_pointer": "/body/messages"}, "invalid_source_binding_pointer"),
    ({"request_pointer": "/body/messages/2/content"}, "source_binding_value_mismatch"),
    ({"source_pointer": "/path/to/private/file"}, "ineligible_source_binding_value"),
    ({"source_pointer": "/text_preview"}, "ineligible_source_binding_value"),
    ({"source_pointer": "/parts/1/text"}, "unresolved_source_binding_pointer"),
    ({"file_path": "private"}, "invalid_source_binding"),
])
def test_invalid_explicit_binding_fails_without_disclosing_content(update, code):
    run = _run()
    document = _capture(run)
    document["requests"][1]["source_bindings"][0].update(update)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(document)
    assert caught.value.code == code and VALUE not in str(caught.value)


@pytest.mark.parametrize("source_patch", [{"branch_id": "other"}, {"is_sub_agent": True, "agent": "child"}])
def test_origin_cannot_cross_a_claimed_source_lane(source_patch):
    steps = _steps()
    steps[0].update(source_patch)
    run = _run(steps)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(_capture(run))
    assert caught.value.code == "source_binding_context_mismatch"


@pytest.mark.parametrize("part_patch", [{"synthetic": True}, {"hidden": True}, {"redacted": True},
                                         {"metadata": {"derived_from_text_preview": True}}, {"type": "reasoning"}])
def test_hidden_redacted_and_reconstructed_parts_do_not_certify_origin(part_patch):
    steps = _steps()
    steps[0]["parts"][0].update(part_patch)
    run = _run(steps)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(_capture(run))
    assert caught.value.code == "ineligible_source_binding_value"


def test_unavailable_legacy_telemetry_output_cannot_verify_source_inclusion():
    steps = _steps()
    steps[1]["tool_calls"][0]["metadata"] = {
        "_otel": {"fields": {"tool_outputs": "unavailable"}},
        "field_evidence": {"tool_outputs": field_evidence("observed", basis="otlp.captured_field")},
    }
    run = _run(steps)
    assert get_field_evidence(run.steps[1]["tool_calls"][0], "tool_outputs", tool=True)["status"] == "observed"
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(_capture(run))
    assert caught.value.code == "ineligible_source_binding_value"


def test_qualified_telemetry_field_supersedes_a_legacy_presence_flag():
    steps = _steps()
    steps[1]["tool_calls"][0]["metadata"] = {"_otel": {
        "profile": "claude_code",
        "fields": {"tool_outputs": "unavailable", "tool_inputs": "observed"},
        "field_evidence": {"tool_outputs": field_evidence("observed", basis="otlp.captured_field")},
    }}
    run = _run(steps)
    attached = run.with_request_capture(_capture(run))
    assert any(row["source_pointer"] == "/tool_calls/0/output" for row in _detail(attached)["source_bindings"])


def test_known_clock_conflict_and_json_type_mismatch_are_rejected():
    base = _run()
    clock = _capture(base)
    clock["requests"][1]["timestamp_ms"] = 1760000000050
    types = _capture(base)
    types["requests"][1]["body"]["messages"][3]["content"][0]["input"]["empty"] = 0
    for document, code in ((clock, "source_binding_clock_conflict"), (types, "source_binding_value_mismatch")):
        with pytest.raises(tv.RequestCaptureError) as caught:
            base.with_request_capture(document)
        assert caught.value.code == code


def test_source_bindings_are_bounded_and_unambiguous(monkeypatch):
    run = _run()
    document = _capture(run)
    second = document["requests"][1]
    second["source_bindings"].append(second["source_bindings"][0])
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(document)
    assert caught.value.code == "duplicate_source_binding_target"
    monkeypatch.setattr(request_source, "MAX_BINDINGS", 2)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(_capture(run))
    assert caught.value.code == "source_binding_limit"
    monkeypatch.setattr(request_source, "MAX_BINDINGS", 10000)
    monkeypatch.setattr(request_source, "_MAX_COMPARE_BYTES", 6)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(_capture(run))
    assert caught.value.code == "source_binding_limit"


def test_binding_requires_fresh_snapshot_even_after_successful_attachment():
    base = _run()
    source = _capture(base)
    attached = base.with_request_capture(source)
    base.steps[0]["parts"][0]["text"] = "Changed"
    for action in (lambda: base.with_request_capture(source), lambda: _detail(attached), attached.to_dict):
        with pytest.raises(tv.RequestCaptureError) as caught:
            action()
        assert caught.value.code == "capture_snapshot_mismatch"


def test_served_queued_binding_links_open_canonical_workflow_positions(served_prompt_app, tmp_path):
    app, _config = served_prompt_app
    baseline = _run().to_dict()
    baseline["steps"][0]["index"] = baseline["steps"][1]["index"] = 88
    run = tv.Trajectory.from_dict(baseline)
    original = tmp_path / "trajectory.json"
    original.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    capture = tmp_path / "capture.json"
    capture.write_text(json.dumps(_capture(run)), encoding="utf-8")
    client = Client(app.local_url, verbose=False)
    _load_http(app, client, original)
    attached = _queue(app, client, "capture_attach", file=_upload_capture(client, capture), language="zh-CN")
    assert attached[-1]["source_bindings"] == _detail(run.with_request_capture(_capture(run)))["source_bindings"]
    navigation = _function(app, "navigate")
    state = app.state_holder[client.session_hash][navigation.inputs[1]._id]
    for position in (0, 1):
        assert f"href='#tv-position-{position}' data-prompt-source-epoch='{state['epoch']}'" in attached[7]
    assert 'data-tv-i18n="Recorded source links"' in attached[7]
    assert translate("Recorded source links", "zh-CN") == "已记录的来源链接"
    selected = _call(app, client, "navigate", {"wf-navigation-request": json.dumps({
        "epoch": state["epoch"], "kind": "position", "value": 0, "request_id": 1,
    })})
    assert 'data-step-position="0"' in selected["wf-window"] and VALUE in selected["wf-detail-panel"]
    detached = _queue(app, client, "capture_detach")
    assert "source_bindings" not in detached[-1] and "data-prompt-source-epoch" not in detached[7]

    replacement = tmp_path / "replacement.json"
    other_steps = _steps()
    other_steps[0]["parts"][0]["text"] = "A different recorded request."
    other = _run(other_steps)
    replacement.write_text(json.dumps(other.to_dict()), encoding="utf-8")
    _load_http(app, client, replacement)
    current = app.state_holder[client.session_hash][navigation.inputs[1]._id]
    assert current["epoch"] != state["epoch"]
    refused = _queue(app, client, "capture_attach", file=_upload_capture(client, capture))
    assert "source_bindings" not in refused[-1] and "data-prompt-source-epoch" not in refused[7]
