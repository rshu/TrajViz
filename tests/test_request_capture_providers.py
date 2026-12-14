"""Offline request/response pairs shaped from both published API references."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
import socket
import subprocess
import urllib.request

import gradio as gr
import httpx
from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.request_capture import ANTHROPIC_MESSAGES, OPENAI_RESPONSES, PROFILE, read_request_capture_file
from test_prompt_browser_regressions import (
    _decode_prompt_output, _function, _load_http, served_prompt_app as served_prompt_app,
)
from test_request_capture_ui import _upload_capture
from test_view_schemas import _strict


def _responses_pairs() -> list[dict]:
    # https://developers.openai.com/api/reference/resources/responses/methods/create
    model = "gpt-test"
    schema = {"type": "object", "properties": {"key_name": {"type": "string"}}, "additionalProperties": False}
    tool = {"type": "function", "name": "lookup", "description": "Find a test setting", "parameters": schema, "strict": True}
    first_request = {"model": model, "instructions": "Inspect evidence first.", "input": "Review a test fixture 中文.",
                     "tools": [tool], "temperature": 0, "parallel_tool_calls": False, "max_output_tokens": 512,
                     "reasoning": {"effort": "low"}}
    next_request = {**first_request, "instructions": "Validate evidence before reporting.", "input": [
        {"role": "developer", "content": [{"type": "input_text", "text": "Keep trace IDs stable."}]},
        {"type": "function_call", "id": "fc_test", "call_id": "call_test", "name": "lookup", "arguments": '{"key_name":"demo"}'},
        {"type": "function_call_output", "call_id": "call_test", "output": "fixture output"},
    ], "previous_response_id": "resp_fixture_1", "temperature": None, "store": False}
    first_response = {"object": "response", "id": "resp_fixture_1", "model": model, "status": "completed",
                      "output": [{"type": "function_call", "id": "fc_test", "call_id": "call_test",
                                  "name": "lookup", "arguments": '{"key_name":"demo"}'}],
                      "usage": {"input_tokens": 120, "output_tokens": 12, "total_tokens": 132}}
    next_response = {"object": "response", "id": "resp_fixture_2", "model": model, "status": "incomplete",
                     "output": [{"type": "message", "id": "msg_fixture", "role": "assistant", "status": "incomplete",
                                 "content": [{"type": "output_text", "text": "Wire reply placeholder", "annotations": []}]}],
                     "incomplete_details": {"reason": "max_output_tokens"}}
    return [_pair(1, first_request, first_response), _pair(2, next_request, next_response)]


def _messages_pairs() -> list[dict]:
    # https://platform.claude.com/docs/en/api/messages/create
    model = "claude-test"
    tool = {"name": "lookup", "description": "Find a test setting", "input_schema": {"type": "object",
            "properties": {"key_name": {"type": "string"}}}, "cache_control": {"type": "ephemeral"}}
    first_request = {"model": model, "max_tokens": 2048, "temperature": 0,
                     "system": [{"type": "text", "text": "Inspect evidence first.", "cache_control": {"type": "ephemeral"}}],
                     "messages": [{"role": "user", "content": "Review a test fixture 中文."}], "tools": [tool]}
    next_request = {**first_request, "system": [{"type": "text", "text": "Validate evidence before reporting."}],
                    "output_config": {"effort": "low"}, "stream": False, "temperature": 0.2, "messages": [
        *first_request["messages"],
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_fixture", "name": "lookup", "input": {"key_name": "demo"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_fixture", "content": "fixture output"}]},
    ]}
    first_response = {"type": "message", "id": "msg_fixture_1", "role": "assistant", "model": model, "stop_reason": "tool_use",
                      "content": [{"type": "tool_use", "id": "toolu_fixture", "name": "lookup", "input": {"key_name": "demo"}}],
                      "usage": {"input_tokens": 120, "output_tokens": 12}}
    next_response = {"type": "message", "id": "msg_fixture_2", "role": "assistant", "model": model, "stop_reason": "end_turn",
                     "content": [{"type": "text", "text": "Wire reply placeholder"}]}
    return [_pair(1, first_request, first_response), _pair(2, next_request, next_response)]


def _pair(number: int, request: dict, response: dict) -> dict:
    # The fixture has a user at position 0 and two assistant boundaries.
    return {"canonical_position": number, "request_id": f"client-{number}", "request": request,
            "response": response, **({"previous_request_id": "client-1"} if number == 2 else {})}


def _document(profile: str, run) -> dict:
    pairs = _responses_pairs() if profile == OPENAI_RESPONSES else _messages_pairs()
    return {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": profile,
            "capture_id": f"controlled-{profile}", "source": {"snapshot_sha256": run.request_capture_snapshot_sha256,
                                                               "step_count": len(run.steps)}, "requests": pairs}


def _run():
    return tv.Trajectory.from_steps([{"role": "user", "text_preview": "Check a saved request fixture"},
                                     {"role": "assistant", "text_preview": "Inspecting the fixture"},
                                     {"role": "assistant", "text_preview": "Finished validating it"}], format="opencode")


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_saved_provider_body_pairs_survive_validated_capture_and_both_replays(profile, tmp_path, monkeypatch):
    baseline = _run()
    document = _document(profile, baseline)
    old = deepcopy(document)
    provider_schema = Draft202012Validator(tv.request_capture_schema(profile=profile))
    provider_schema.check_schema(provider_schema.schema)
    provider_schema.validate(document)
    body_path = tmp_path / "saved-body-pairs.json"
    body_path.write_text(json.dumps(document), encoding="utf-8")
    local = read_request_capture_file(body_path)

    def forbidden(*args, **kwargs):
        pytest.fail("Saved provider import accessed a file, a process, or a network")

    with monkeypatch.context() as context:
        context.setattr(socket, "socket", forbidden)
        context.setattr(subprocess, "Popen", forbidden)
        context.setattr(urllib.request, "urlopen", forbidden)
        context.setattr(Path, "open", forbidden)
        run = baseline.with_request_capture(local)
    assert document == old and local == old
    assert baseline.request_capture is None and run.steps == baseline.steps
    canonical = run.request_capture
    Draft202012Validator(tv.request_capture_schema()).validate(canonical)
    assert canonical["profile"] == PROFILE
    first, second = canonical["requests"]
    assert second["body"]["tools"] == old["requests"][1]["request"]["tools"]
    assert second["body"]["parameters"]["stream" if profile == ANTHROPIC_MESSAGES else "store"] is False
    assert first["body"]["parameters"]["temperature"] == 0
    if profile == OPENAI_RESPONSES:
        assert first["body"]["messages"] == [{"role": "user", "content": "Review a test fixture 中文."}]
        assert first["response"] == {"response_id": "resp_fixture_1", "status": "completed"}
        assert second["body"]["parameters"]["previous_response_id"] == "resp_fixture_1"
        assert second["body"]["parameters"]["temperature"] is None
        assert second["body"]["messages"] == old["requests"][1]["request"]["input"]
        assert second["body"]["system"] == "Validate evidence before reporting."
        assert second["response"] == {"response_id": "resp_fixture_2", "status": "incomplete",
                                      "finish_reason": "max_output_tokens"}
    else:
        assert first["body"]["system"] == old["requests"][0]["request"]["system"]
        assert second["body"]["messages"] == old["requests"][1]["request"]["messages"]
        assert second["response"] == {"response_id": "msg_fixture_2", "finish_reason": "end_turn"}

    view = run.view("prompt_construction", request_id="client-2").to_dict()
    Draft202012Validator(_strict(tv.view_schema("prompt_construction"))).validate(view)
    detail = view["data"]["selected_request"]
    assert detail["step_position"] == 2 and detail["previous_request_id"] == "client-1"
    assert detail["provider"] == second["provider"] and detail["response"] == second["response"]
    assert detail["changes"]["available"] and detail["evidence_quality"]["provider_request_verified"] is False
    assert detail["evidence_quality"]["content_complete"] is (profile == ANTHROPIC_MESSAGES)
    assert all(row["observed_prompt_tokens"] is None for row in view["data"]["evolution"])
    for include_raw in (False, True):
        path = tmp_path / f"portable-{include_raw}.json"
        path.write_text(json.dumps(run.to_dict(include_raw=include_raw)), encoding="utf-8")
        assert "Wire reply placeholder" not in path.read_text(encoding="utf-8")
        replay = tv.load(path)
        assert replay.request_capture == canonical
        assert replay.view("prompt_construction", request_id="client-2").to_dict() == view
        assert replay.with_request_capture(None).request_capture is None


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_explicit_redaction_and_inert_literal_tool_schemas(profile):
    run = _run()
    source = _document(profile, run)
    row = source["requests"][0]
    body = row["request"]
    system_key = "instructions" if profile == OPENAI_RESPONSES else "system"
    messages_key = "input" if profile == OPENAI_RESPONSES else "messages"
    settings_schema_key = "parameters" if profile == OPENAI_RESPONSES else "input_schema"
    body.pop(system_key)
    body.pop(messages_key)
    row["redacted_fields"] = ["system", "messages"]
    body["tools"][0][settings_schema_key]["properties"]["api_key"] = {"type": "string"}
    Draft202012Validator(tv.request_capture_schema(profile=profile)).validate(source)
    detail = run.with_request_capture(source).view("prompt_construction", request_id="client-1").data["selected_request"]
    assert detail["field_availability"]["system"] == detail["field_availability"]["messages"] == "redacted"
    assert detail["field_availability"]["tools"] == "recorded"
    assert detail["tools"][0][settings_schema_key]["properties"]["api_key"] == {"type": "string"}


def test_saved_responses_failure_status_survives_without_error_payload():
    run = _run()
    source = _document(OPENAI_RESPONSES, run)
    response = source["requests"][0]["response"]
    response.update(status="failed", output=[], error={"code": "local_error", "message": "omitted error detail"})
    replay = run.with_request_capture(source)
    expected = {"response_id": "resp_fixture_1", "status": "failed"}
    assert replay.request_capture["requests"][0]["response"] == expected
    snapshot = json.dumps(replay.to_dict())
    assert "omitted error detail" not in snapshot
    restored = tv.Trajectory.from_dict(json.loads(snapshot))
    detail = restored.view("prompt_construction", request_id="client-1").data["selected_request"]
    assert detail["response"] == expected


def test_messages_continuation_reports_unavailable_provider_history():
    run = _run()
    source = _document(ANTHROPIC_MESSAGES, run)
    source["requests"][1]["request"]["previous_message_id"] = "external_message"
    detail = run.with_request_capture(source).view("prompt_construction", request_id="client-2").data["selected_request"]
    assert set(detail["field_availability"].values()) == {"recorded"}
    assert detail["evidence_quality"]["status"] == "partial"
    assert detail["evidence_quality"]["content_complete"] is False
    assert any("provider-side history" in item for item in detail["limitations"])


@pytest.mark.parametrize("edit,code", [
    (lambda doc: doc.update(profile="not-a-profile"), "unsupported_request_capture_profile"),
    (lambda doc: doc.update(schema_version=2), "unsupported_request_capture_profile"),
    (lambda doc: doc["source"].update(snapshot_sha256="0" * 64), "capture_snapshot_mismatch"),
    (lambda doc: doc["source"].update(step_count=4), "capture_step_count_mismatch"),
    (lambda doc: doc["requests"][0].update(canonical_position=True), "invalid_request_position"),
    (lambda doc: doc["requests"][0].update(canonical_position=0), "invalid_response_anchor"),
    (lambda doc: doc["requests"][0].update(canonical_position=3), "invalid_request_position"),
    (lambda doc: doc["requests"][1]["response"].update(id="resp_fixture_1"), "duplicate_response_id"),
    (lambda doc: doc["requests"][0].update(request_headers={"secret": "sensitive-marker"}), "transport_metadata_not_allowed"),
    (lambda doc: doc["requests"][0]["request"].update(api_key="sensitive-marker"), "transport_metadata_not_allowed"),
    (lambda doc: doc["requests"][0]["response"].update(Authorization="sensitive-marker"), "transport_metadata_not_allowed"),
    (lambda doc: doc["requests"][0]["response"].update(response_headers={"key": "sensitive-marker"}), "transport_metadata_not_allowed"),
    (lambda doc: doc["requests"][0]["request"].update(reasoning={"api-key": "sensitive-marker"}), "transport_metadata_not_allowed"),
    (lambda doc: doc["requests"][0]["request"].update(input=[{"role": "user", "content": "x", "id": {"api_key": "sensitive-marker"}}]),
     "invalid_provider_capture_shape"),
    (lambda doc: doc["requests"][0]["request"].update(input=[{"type": "input_image", "image_url": "sensitive-marker"}]), "unsupported_provider_content"),
    (lambda doc: doc["requests"][0]["request"].update(tools=[{"type": "mcp", "server_url": "sensitive-marker"}]), "unsupported_provider_capture_fields"),
    (lambda doc: doc["requests"][0]["response"].update(object="chat.completion"), "invalid_provider_capture_shape"),
    (lambda doc: doc["requests"][0]["response"].update(status=["failed"]), "invalid_provider_capture_shape"),
])
def test_pairs_refuse_invalid_anchors_wrappers_transport_and_unsupported_bodies(edit, code):
    run = _run()
    source = _document(OPENAI_RESPONSES, run)
    edit(source)
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.with_request_capture(source)
    assert caught.value.code == code and "sensitive-marker" not in str(caught.value)


def _queue(app, client, name, *, file=None, language="en"):
    fn = _function(app, name)
    arguments = []
    for component in fn.inputs:
        if isinstance(component, gr.State):
            arguments.append(None)
        elif getattr(component, "elem_id", None) == "prompt-capture-upload":
            arguments.append(file)
        elif isinstance(component, gr.Radio):
            arguments.append(language)
        else:
            arguments.append(component.value)
    base = app.local_url.rstrip("/") + "/gradio_api/queue/"
    queued = httpx.post(base + "join", json={"fn_index": fn._id, "data": arguments,
                        "session_hash": client.session_hash}, timeout=20)
    queued.raise_for_status()
    event = queued.json()["event_id"]
    with httpx.stream("GET", base + "data", params={"session_hash": client.session_hash}, timeout=30) as events:
        events.raise_for_status()
        for line in events.iter_lines():
            if not line.startswith("data: "):
                continue
            packet = json.loads(line[6:])
            if packet.get("event_id") == event and packet.get("msg") == "process_completed":
                assert packet["success"], packet.get("output", {}).get("error")
                return _decode_prompt_output(packet["output"]["data"])
    pytest.fail(f"Missing served completion for {name}")


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_served_provider_upload_selection_replay_and_detach(profile, served_prompt_app, tmp_path):
    app, _config = served_prompt_app
    run = _run()
    trajectory = tmp_path / "trajectory.json"
    trajectory.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    capture = tmp_path / "body-pair.json"
    capture.write_text(json.dumps(_document(profile, run)), encoding="utf-8")
    first = Client(app.local_url, verbose=False)
    second = Client(app.local_url, verbose=False)
    _load_http(app, first, trajectory)
    _load_http(app, second, trajectory)
    attached = _queue(app, first, "capture_attach", file=_upload_capture(first, capture), language="zh-CN")
    assert attached[-1]["id"] == "client-2" and attached[-1]["step_position"] == 2
    assert 'data-tv-i18n="Request capture attached."' in attached[3]
    assert 'data-tv-i18n="Response ID"' in attached[7]
    if profile == OPENAI_RESPONSES:
        assert 'data-tv-i18n="Recorded response status"' in attached[7]
        assert translate("Recorded response status", "zh-CN") == "记录中的响应状态"
    assert attached[2]["choices"][1][0] == "客户端请求记录"
    assert translate("Response ID", "zh-CN") == "响应 ID"
    expected = run.with_request_capture(_document(profile, run))
    assert attached[-1]["response"] == expected.request_capture["requests"][1]["response"]
    other = _queue(app, second, "on_prompt_load")
    assert other[-1]["scope"] == "trajectory_estimate"
    for full in (False, True):
        snapshot = tmp_path / f"replay-{full}.json"
        snapshot.write_text(json.dumps(expected.to_dict(include_raw=full)), encoding="utf-8")
        _load_http(app, first, snapshot)
        replay = _queue(app, first, "on_prompt_load")
        assert replay[-1]["response"] == attached[-1]["response"]
    detached = _queue(app, first, "capture_detach")
    assert detached[-1]["scope"] == "trajectory_estimate"
