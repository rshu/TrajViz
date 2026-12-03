"""Record completed local exchanges and replay the selected request in Prompt."""

from __future__ import annotations

from copy import deepcopy
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import socket
import subprocess
from threading import Thread

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.request_capture import ANTHROPIC_MESSAGES, OPENAI_RESPONSES, PROFILE
from test_prompt_browser_regressions import _load_http, served_prompt_app as served_prompt_app
from test_request_capture_providers import _messages_pairs, _queue, _responses_pairs, _run
from test_request_capture_ui import _upload_capture
from test_view_schemas import _strict


def _completed_pairs(profile):
    pairs = _responses_pairs() if profile == OPENAI_RESPONSES else _messages_pairs()
    if profile == OPENAI_RESPONSES:
        response = pairs[-1]["response"]
        response.pop("incomplete_details")
        response["status"] = response["output"][0]["status"] = "completed"
    return pairs


def _observed_exchanges(profile):
    pairs = _completed_pairs(profile)
    endpoint = "/v1/responses" if profile == OPENAI_RESPONSES else "/v1/messages"
    seen = []

    class SimulatedProvider(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            pair = pairs[len(seen)]
            if self.path != endpoint or request != pair["request"] or self.headers.get("X-Fixture") != "loopback-only":
                self.send_error(400)
                return
            seen.append(request)
            body = json.dumps(pair["response"]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Fixture", "provider-transport-only")
            self.end_headers()
            self.wfile.write(body)

    result = []
    with HTTPServer(("127.0.0.1", 0), SimulatedProvider) as server:
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
        thread.start()
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=4)
        try:
            for pair in pairs:
                # The simulated client retains only the JSON values it chose
                # and the observed status, outside of the HTTP transport.
                request = pair["request"]
                connection.request("POST", endpoint, body=json.dumps(request).encode(),
                                   headers={"Content-Type": "application/json", "X-Fixture": "loopback-only"})
                reply = connection.getresponse()
                assert reply.status == 200 and reply.getheader("X-Fixture") == "provider-transport-only"
                response = json.loads(reply.read())
                assert response == pair["response"]
                result.append({**pair, "request": request, "response": response, "status_code": reply.status})
        finally:
            connection.close()
            server.shutdown()
            thread.join(timeout=5)
    assert not thread.is_alive() and seen == [pair["request"] for pair in pairs]
    return result


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_completed_http_exchanges_replay_from_saved_capture(profile, served_prompt_app, tmp_path, monkeypatch):
    # The local server is a simulated provider. The HTTP request and reply
    # really travel over an ephemeral loopback socket.
    exchanges = _observed_exchanges(profile)
    recorded = deepcopy(exchanges)
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "Review a test fixture 中文."}]},
        *({"role": "assistant", "parts": [{"type": "text", "text": f"Received {pair['response']['id']}"}]}
          for pair in exchanges),
    ], format="opencode")

    def forbidden(*_args, **_kwargs):
        pytest.fail("The producer attempted file, process, or network I/O")

    with monkeypatch.context() as offline:
        offline.setattr(Path, "open", forbidden)
        offline.setattr(socket, "socket", forbidden)
        offline.setattr(subprocess, "Popen", forbidden)
        saved = run.record_request_exchanges(profile=profile, capture_id="loopback-recording", exchanges=exchanges)
    assert exchanges == recorded and run.request_capture is None
    Draft202012Validator(tv.request_capture_schema()).validate(saved)
    assert saved["profile"] == PROFILE
    assert saved["source"] == {"snapshot_sha256": run.request_capture_snapshot_sha256, "step_count": 3}
    assert [row["canonical_position"] for row in saved["requests"]] == [1, 2]
    assert [row["request_id"] for row in saved["requests"]] == ["client-1", "client-2"]
    assert [row["response"]["response_id"] for row in saved["requests"]] == [pair["response"]["id"] for pair in recorded]
    assert [row["response"]["status_code"] for row in saved["requests"]] == [200, 200]
    assert saved["requests"][0]["body"]["tools"] == recorded[0]["request"]["tools"]
    assert saved["requests"][0]["body"]["parameters"]["temperature"] == 0
    assert saved["requests"][1]["previous_request_id"] == "client-1"
    if profile == ANTHROPIC_MESSAGES:
        assert saved["requests"][1]["response"]["finish_reason"] == "end_turn"
    assert run.record_request_exchanges(profile=profile, capture_id="loopback-recording", exchanges=exchanges) == saved
    serialized = json.dumps(saved, ensure_ascii=False)
    assert "127.0.0.1" not in serialized and "X-Fixture" not in serialized and "Wire reply placeholder" not in serialized
    capture_path = tmp_path / "local-request-capture.json"
    capture_path.write_text(serialized, encoding="utf-8")
    base_path = tmp_path / "trajectory.json"
    base_path.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    attached = run.with_request_capture(saved)
    expected = attached.view("prompt_construction", request_id="client-2").to_dict()
    Draft202012Validator(_strict(tv.view_schema("prompt_construction"))).validate(expected)
    assert expected["data"]["selected_request"]["changes"]["lineage_verified"]
    assert expected["data"]["selected_request"]["changes"]["available"]
    assert expected["data"]["selected_request"]["response"] == saved["requests"][1]["response"]

    app, _ = served_prompt_app
    first = Client(app.local_url, verbose=False)
    second = Client(app.local_url, verbose=False)
    _load_http(app, first, base_path)
    _load_http(app, second, base_path)
    output = _queue(app, first, "capture_attach", file=_upload_capture(first, capture_path), language="zh-CN")
    assert output[-1]["step_position"] == 2 and output[-1]["response"] == saved["requests"][1]["response"]
    assert output[-1]["changes"]["lineage_verified"] and 'data-tv-i18n="Response ID"' in output[7]
    assert _queue(app, second, "on_prompt_load")[-1]["scope"] == "trajectory_estimate"
    for full in (False, True):
        path = tmp_path / f"replay-{full}.json"
        path.write_text(json.dumps(attached.to_dict(include_raw=full)), encoding="utf-8")
        restored = tv.load(path)
        assert restored.view("prompt_construction", request_id="client-2").to_dict() == expected
        _load_http(app, first, path)
        replay = _queue(app, first, "on_prompt_load")
        assert replay[-1]["response"] == output[-1]["response"]
    assert _queue(app, first, "capture_detach")[-1]["scope"] == "trajectory_estimate"
    default = tv.read_analysis_bundle(tv.prepare_analysis_bundle(attached).to_zip_bytes()).run
    assert default.request_capture is None
    selected = tv.prepare_analysis_bundle(attached, include_request_capture=True)
    bundled = tv.read_analysis_bundle(selected.to_zip_bytes()).run
    assert bundled.request_capture == saved
    assert bundled.view("prompt_construction", request_id="client-2").to_dict() == expected
    with pytest.raises(tv.RequestCaptureError) as wrong_owner:
        _run().with_request_capture(saved)
    assert wrong_owner.value.code == "capture_snapshot_mismatch"


@pytest.mark.parametrize("profile", [OPENAI_RESPONSES, ANTHROPIC_MESSAGES])
def test_recorder_retains_schema_field_names_without_credential_values(profile):
    exchange = {**_completed_pairs(profile)[0], "status_code": 200}
    tools = exchange["request"]["tools"]
    parameter_key = "parameters" if profile == OPENAI_RESPONSES else "input_schema"
    properties = {"api_key": {"type": "string", "writeOnly": True}, "headers": {"type": "object"}}
    schema = {"type": "object", "properties": {"nested": {"type": "object", "properties": properties}}}
    tools[0][parameter_key] = schema
    output_key = "text" if profile == OPENAI_RESPONSES else "output_config"
    exchange["request"][output_key] = {"format": {"type": "json_schema", "schema": schema}}
    run = _run()
    saved = run.record_request_exchanges(profile=profile, capture_id="schema-names", exchanges=[exchange])
    body = saved["requests"][0]["body"]
    assert body["tools"][0][parameter_key] == schema
    assert body["parameters"][output_key]["format"]["schema"] == schema


@pytest.mark.parametrize(("case", "code"), [
    ("unauthorized", "unsuccessful_provider_exchange"),
    ("redirect", "unsuccessful_provider_exchange"),
    ("accepted", "unsuccessful_provider_exchange"),
    ("no_content", "unsuccessful_provider_exchange"),
    ("reset_content", "unsuccessful_provider_exchange"),
    ("partial", "unsuccessful_provider_exchange"),
    ("boolean_status", "unsuccessful_provider_exchange"),
    ("failed_body", "unsuccessful_provider_exchange"),
    ("unfinished_output", "unsuccessful_provider_exchange"),
    ("incomplete_response", "unsuccessful_provider_exchange"),
    ("background_response", "unsupported_provider_exchange"),
    ("predecessor_mismatch", "provider_request_predecessor_mismatch"),
    ("stream", "unsupported_provider_exchange"),
    ("background", "unsupported_provider_exchange"),
    ("headers", "transport_metadata_not_allowed"),
    ("configuration_path", "transport_metadata_not_allowed"),
    ("schema_field_default", "transport_metadata_not_allowed"),
    ("schema_field_example", "transport_metadata_not_allowed"),
    ("schema_spoof", "transport_metadata_not_allowed"),
    ("nested_response", "transport_metadata_not_allowed"),
    ("serialized_arguments", "transport_metadata_not_allowed"),
    ("duplicate_argument_keys", "invalid_provider_capture_shape"),
    ("wrong_anchor", "invalid_response_anchor"),
    ("unsupported_shape", "unsupported_provider_capture_fields"),
])
def test_producer_rejects_unsafe_or_unqualified_input_without_echo(case, code):
    run = _run()
    first, second = [{**pair, "status_code": 200} for pair in _completed_pairs(OPENAI_RESPONSES)]
    supplied = "unpersisted synthetic marker"
    statuses = {"unauthorized": 401, "redirect": 302, "accepted": 202, "no_content": 204,
                "reset_content": 205, "partial": 206, "boolean_status": True}
    if case in statuses:
        first["status_code"] = statuses[case]
    elif case == "failed_body":
        first["response"]["status"] = "failed"
    elif case == "unfinished_output":
        first["response"]["output"][0]["status"] = "in_progress"
    elif case == "incomplete_response":
        first["response"]["incomplete_details"] = {"reason": "max_output_tokens"}
    elif case == "background_response":
        first["response"]["background"] = True
    elif case == "predecessor_mismatch":
        second["request"]["previous_response_id"] = "resp_different"
    elif case in {"stream", "background"}:
        first["request"][case] = True
    elif case == "headers":
        first["request"]["headers"] = {"Authorization": supplied}
    elif case == "configuration_path":
        first["request"]["reasoning"]["configuration_path"] = supplied
    elif case in {"schema_field_default", "schema_field_example"}:
        example = {"default": supplied} if case == "schema_field_default" else {"examples": [supplied]}
        first["request"]["tools"][0]["parameters"]["properties"]["api_key"] = {"type": "string", **example}
    elif case == "schema_spoof":
        first["request"]["reasoning"]["properties"] = {"api_key": {"type": "string"}}
    elif case == "nested_response":
        first["response"]["metadata"] = {"extra_headers": {"X-Private": supplied}}
    elif case == "serialized_arguments":
        second["request"]["input"][1]["arguments"] = json.dumps({"options": {"api_key": supplied}})
    elif case == "duplicate_argument_keys":
        second["request"]["input"][1]["arguments"] = '{"option": {}, "option": {}}'
    elif case == "wrong_anchor":
        first["canonical_position"] = 0
    else:
        first["request"]["unsupported_payload"] = supplied
    with pytest.raises(tv.RequestCaptureError) as rejected:
        run.record_request_exchanges(profile=OPENAI_RESPONSES, capture_id="selected", exchanges=[first, second])
    assert rejected.value.code == code and supplied not in str(rejected.value)
    assert run.request_capture is None
