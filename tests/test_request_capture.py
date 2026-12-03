"""Bounded saved client records retain presence, pins and explicit lineage."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import socket
import subprocess
import traceback
from types import SimpleNamespace
import urllib.request

import jsonschema
import pytest

from agent_trajviz.insight import request_capture as module
from agent_trajviz.insight.request_capture import (
    RequestCapture, RequestCaptureError, decode_request_capture, request_capture_schema,
    read_request_capture_file, request_capture_snapshot_sha256,
)
from agent_trajviz.errors import TrajVizError


def run_steps():
    return [{"index": 7, "role": role, "session_id": "recorded-session", "source_path": "/recorded/session.jsonl",
             "text_preview": f"recorded-{index}", "tokens": {"total": index}}
            for index, role in enumerate(["user", "assistant", "user", "assistant"])]


def recording(steps=None):
    return SimpleNamespace(format="opencode", sha256="b" * 64, tokens_estimated=False,
                           steps=run_steps() if steps is None else steps)


def document(steps=None):
    pin = request_capture_snapshot_sha256(recording(steps))
    return {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
            "capture_id": "redacted-example", "source": {"snapshot_sha256": pin, "step_count": len(run_steps() if steps is None else steps)},
            "requests": [{"request_id": "request-one", "canonical_position": 1,
                          "body": {"system": "Recorded rules", "tools": [],
                                   "messages": [{"role": "user", "content": "Task"}], "parameters": {"temperature": 0.2}},
                          "session_id": "recorded-session", "timestamp_ms": 0},
                         {"request_id": "request-two", "canonical_position": 3, "previous_request_id": "request-one",
                          "body": {"system": "Recorded rules", "tools": [],
                                   "messages": [{"role": "user", "content": "Task"}, {"role": "assistant", "content": "Earlier response"}],
                                   "parameters": {"temperature": 0.7}},
                          "response": {"response_id": "response-two", "status_code": 200, "finish_reason": "stop"}}]}


def decode(value=None, *, steps=None, pin=None):
    steps = run_steps() if steps is None else steps
    return decode_request_capture(document(steps) if value is None else value,
        expected_snapshot_sha256=request_capture_snapshot_sha256(recording(steps)) if pin is None else pin, steps=steps)


def test_saved_fields_are_exact_immutable_and_do_not_change_canonical_steps():
    steps = run_steps()
    source = document(steps)
    before = copy.deepcopy((source, steps))
    capture = decode(source, steps=steps)
    assert (source, steps) == before
    assert capture.profile == "trajviz_client_json_v1" and capture.capture_id == "redacted-example"
    assert capture.step_count == 4 and len(capture.requests) == 2
    assert capture.by_id["request-two"]["previous_request_id"] == "request-one"
    assert capture.lineage_ids["request-one"] == capture.lineage_ids["request-two"]
    assert capture.availability["request-one"] == dict.fromkeys(module.BODY_FIELDS, "recorded")
    assert capture.to_dict() == source
    source["requests"][0]["body"]["system"] = "MUTATED"
    exported = capture.to_dict()
    exported["requests"][0]["body"]["parameters"]["temperature"] = 999
    assert capture.to_dict()["requests"][0]["body"]["system"] == "Recorded rules"
    assert capture.to_dict()["requests"][0]["body"]["parameters"]["temperature"] == 0.2
    with pytest.raises(TypeError):
        capture.requests[0]["body"]["system"] = "MUTATED"
    with pytest.raises(FrozenInstanceError):
        capture.sha256 = "MUTATED"


def test_unknown_redacted_and_recorded_empty_fields_are_different():
    source = document()
    source["requests"][0]["body"] = {"system": "", "tools": [], "parameters": {}}
    source["requests"][1].update(body={}, redacted_fields=["system", "messages"])
    capture = decode(source)
    assert capture.availability["request-one"] == {"system": "recorded", "tools": "recorded",
                                                   "messages": "unavailable", "parameters": "recorded"}
    assert capture.availability["request-two"] == {"system": "redacted", "tools": "unavailable",
                                                   "messages": "redacted", "parameters": "unavailable"}
    assert "messages" not in capture.requests[0]["body"]
    assert capture.to_dict()["requests"][0]["body"]["system"] == ""
    assert capture.requests[0]["timestamp_ms"] == 0
    assert "timestamp_ms" not in capture.requests[1]


def test_packaged_schema_validates_and_is_defensively_copied():
    schema = request_capture_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    validator.validate(document())
    missing = document()
    missing["requests"][0]["body"] = {}
    validator.validate(missing)
    schema["properties"].clear()
    assert "source" in request_capture_schema()["properties"]


def test_independent_content_digest_is_canonical_and_exports_revalidate():
    source = document()
    capture = decode(source)
    assert decode(json.loads(json.dumps(source))).sha256 == capture.sha256
    reordered = dict(reversed(list(source.items())))
    assert decode(reordered).sha256 == capture.sha256
    assert decode(capture.to_dict()).sha256 == capture.sha256


def test_snapshot_pin_is_stable_after_source_relocation_and_ignores_attachments():
    original = recording()
    pin = request_capture_snapshot_sha256(original)
    relocated = copy.deepcopy(original)
    for step in relocated.steps:
        step["source_path"] = "/moved/session.jsonl"
    relocated._wait_capture = {"private": "inert attachment"}
    relocated._request_capture = {"private": "another attachment"}
    assert request_capture_snapshot_sha256(relocated) == pin
    a, b = decode(document(), steps=original.steps), decode(document(), steps=relocated.steps)
    assert a.lineage_ids == b.lineage_ids
    changed = copy.deepcopy(relocated)
    changed.steps[1]["text_preview"] += " changed"
    assert request_capture_snapshot_sha256(changed) != pin
    changed = copy.deepcopy(relocated)
    changed.steps.reverse()
    assert request_capture_snapshot_sha256(changed) != pin


def test_explicit_source_pin_and_step_count_must_match():
    for change, code in [("pin", "capture_snapshot_mismatch"), ("count", "capture_step_count_mismatch")]:
        source = document()
        if change == "pin":
            source["source"]["snapshot_sha256"] = "c" * 64
        else:
            source["source"]["step_count"] = 3
        with pytest.raises(RequestCaptureError) as caught:
            decode(source)
        assert caught.value.code == code


def test_multiple_attempts_on_one_responding_step_are_not_deduplicated_or_given_implicit_lineage():
    source = document()
    source["requests"][1]["canonical_position"] = 1
    capture = decode(source)
    assert len(capture.requests) == 2
    assert capture.requests[0]["canonical_position"] == capture.requests[1]["canonical_position"] == 1
    del source["requests"][1]["previous_request_id"]
    assert "previous_request_id" not in decode(source).requests[1]


@pytest.mark.parametrize("mutation,code", [
    (lambda value: value["requests"][1].update(request_id="request-one"), "duplicate_request_id"),
    (lambda value: value["requests"][1].update(previous_request_id="absent"), "unresolved_request_predecessor"),
    (lambda value: value["requests"][0].update(previous_request_id="request-two"), "unresolved_request_predecessor"),
    (lambda value: value["requests"][1].update(canonical_position=0), "invalid_response_anchor"),
    (lambda value: value["requests"][1].update(canonical_position=4), "invalid_request_position"),
    (lambda value: value["requests"][1].update(canonical_position=True), "invalid_request_position"),
])
def test_ids_predecessors_and_positions_are_unambiguous(mutation, code):
    source = document()
    mutation(source)
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == code


def test_record_order_does_not_allow_a_future_canonical_response_as_predecessor():
    source = document()
    source["requests"][0]["canonical_position"] = 3
    source["requests"][1]["canonical_position"] = 1
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == "future_request_predecessor"


@pytest.mark.parametrize("patch", [{"is_sub_agent": True, "agent": "reviewer"}, {"branch_id": "sibling"},
                                  {"session_id": "different"}, {"source_path": "/sibling/session.jsonl"}])
def test_predecessor_cannot_cross_known_canonical_contexts(patch):
    steps = run_steps()
    steps[3].update(patch)
    with pytest.raises(RequestCaptureError) as caught:
        decode(document(steps), steps=steps)
    assert caught.value.code == "cross_lineage_request_predecessor"


def test_unknown_children_are_not_joined_by_self_declared_agent_labels():
    steps = run_steps()
    for position in (1, 3):
        steps[position].update(is_sub_agent=True, agent="", parent_session_id="recorded-session")
    source = document(steps)
    for row in source["requests"]:
        row["agent_id"] = "invented-shared-child"
    with pytest.raises(RequestCaptureError) as caught:
        decode(source, steps=steps)
    assert caught.value.code == "cross_lineage_request_predecessor"


@pytest.mark.parametrize("patch", [{"_atif": {"is_copied_context": True}}, {"_atif": {"llm_call_count": 0}},
                                  {"is_compaction_checkpoint": True}, {"message_type": "compaction"}])
def test_nonrequest_response_anchors_cannot_be_upgraded_by_saved_metadata(patch):
    steps = run_steps()
    steps[1].update(patch)
    with pytest.raises(RequestCaptureError) as caught:
        decode(document(steps), steps=steps)
    assert caught.value.code == "invalid_response_anchor"


def test_copied_history_may_still_be_literal_input_without_becoming_a_new_response_anchor():
    source = document()
    source["requests"][0]["body"]["messages"].append({"role": "assistant", "content": "Inherited history"})
    steps = run_steps()
    steps[0]["_atif"] = {"is_copied_context": True}
    source["source"]["snapshot_sha256"] = request_capture_snapshot_sha256(recording(steps))
    assert "Inherited history" in json.dumps(decode(source, steps=steps).to_dict())


@pytest.mark.parametrize("key", ["headers", "request_headers", "Authorization", "x-api-key", "api_key", "cookies", "base_url", " API_KEY "])
def test_transport_authentication_fields_cannot_be_stored_as_generation_parameters(key):
    source = document()
    source["requests"][0]["body"]["parameters"][key] = "private-transport-value"
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == "transport_metadata_not_allowed"
    assert "private-transport-value" not in str(caught.value)
    assert not jsonschema.Draft202012Validator(request_capture_schema()).is_valid(source)


def test_literal_tool_schemas_and_prompt_data_are_not_rewritten_as_transport_fields():
    source = document()
    source["requests"][0]["body"]["tools"] = [{"name": "example", "input_schema": {"properties": {"api_key": {"type": "string"}}}}]
    source["requests"][0]["body"]["messages"] = [{"role": "user", "content": [{"type": "text", "text": "Explain a header"},
        {"type": "image", "source": {"url": "https://example.invalid/image"}}]}]
    assert decode(source).to_dict() == source


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(schema_version=True), lambda value: value.update(profile="unknown"),
    lambda value: value.update(headers={"Authorization":"private"}),
    lambda value: value["requests"][0].update(headers={"Authorization":"private"}),
    lambda value: value["requests"][0].update(canonical_position=1.0),
    lambda value: value["requests"][0].update(timestamp_ms=float("nan")),
    lambda value: value["requests"][0].update(timestamp_ms=True),
    lambda value: value["requests"][0].update(request_id="unsafe\nidentifier"),
    lambda value: value["requests"][0].update(redacted_fields=["system"]),
    lambda value: value["requests"][0].update(redacted_fields=["invalid"]),
    lambda value: value["requests"][0].update(redacted_fields=["parameters","parameters"]),
    lambda value: value["requests"][0]["body"].update(system=None),
    lambda value: value["requests"][0]["body"].update(tools=None),
    lambda value: value["requests"][0]["body"].update(messages="not a list"),
    lambda value: value["requests"][0]["body"].update(parameters=[]),
    lambda value: value["requests"][0].update(response={"headers":{}}),
    lambda value: value["requests"][0].update(response={"status_code":True}),
])
def test_strict_canonical_shape_rejects_transport_extra_null_and_malformed_values(mutation):
    source = document()
    mutation(source)
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert str(caught.value) == "Invalid saved client request capture."


def test_known_metadata_conflicts_are_rejected_without_altering_payloads():
    source = document()
    source["requests"][0]["session_id"] = "different"
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == "request_context_mismatch"
    source = document()
    source["requests"][0].update(model="different")
    source["requests"][0]["body"]["parameters"]["model"] = "actual"
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == "conflicting_request_model"


def test_payload_limits_fail_closed_before_returning_a_prefix(monkeypatch):
    monkeypatch.setattr(module, "MAX_BYTES", 100)
    with pytest.raises(RequestCaptureError):
        decode()
    monkeypatch.setattr(module, "MAX_BYTES", 8*1024*1024)
    monkeypatch.setattr(module, "MAX_REQUESTS", 1)
    with pytest.raises(RequestCaptureError):
        decode()


def test_pins_and_mapping_validation_do_not_read_files_make_requests_or_start_processes(monkeypatch):
    source = document()
    steps = run_steps()
    pin = source["source"]["snapshot_sha256"]
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected external action")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    assert request_capture_snapshot_sha256(recording(steps)) == pin
    assert decode_request_capture(source, expected_snapshot_sha256=pin, steps=steps).capture_id == "redacted-example"


def test_late_canonical_position_remains_exact_with_duplicate_legacy_indices():
    steps = [{"role": "assistant", "index": 7, "text_preview": str(position)} for position in range(134)]
    source = document(steps)
    source["requests"] = [{"request_id": "late", "canonical_position": 132, "body": {"messages": []}}]
    capture = decode(source, steps=steps)
    assert capture.requests[0]["canonical_position"] == 132 and capture.step_count == 134
    assert "step_index" not in capture.requests[0]


def test_direct_constructor_validates_and_snapshot_limits_are_bounded(monkeypatch):
    source = document()
    source["profile"] = "forged"
    with pytest.raises(RequestCaptureError):
        RequestCapture(source, "a"*64, run_steps())
    monkeypatch.setattr(module, "MAX_STEPS", 3)
    with pytest.raises(RequestCaptureError) as caught:
        request_capture_snapshot_sha256(recording())
    assert caught.value.code == "snapshot_limit"


def test_explicit_local_json_reader_is_bounded_and_duplicate_free(tmp_path, monkeypatch):
    path = tmp_path / "selected.json"
    path.write_text(json.dumps(document()), encoding="utf-8")
    assert decode(read_request_capture_file(path)).to_dict() == document()
    path.write_text('{"profile":"first","profile":"second"}', encoding="utf-8")
    with pytest.raises(RequestCaptureError):
        read_request_capture_file(path)
    path.write_text(json.dumps(document()), encoding="utf-8")
    monkeypatch.setattr(module, "MAX_BYTES", 10)
    with pytest.raises(RequestCaptureError) as caught:
        read_request_capture_file(path)
    assert caught.value.code == "size_limit"
    assert str(path) not in str(caught.value)


@pytest.mark.parametrize("source", ["https://example.invalid/capture.json", "file:///tmp/capture.json", "//remote/share.json"])
def test_local_reader_does_not_fetch_urls_or_remote_shares(source, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("No remote fetch")
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    with pytest.raises(RequestCaptureError) as caught:
        read_request_capture_file(source)
    assert caught.value.code == "not_local_path"


@pytest.mark.parametrize("surrogate", ["\ud800", "\udbff", "\udc00", "\udfff"])
@pytest.mark.parametrize("location", ["body_value", "body_key", "identifier", "response"])
def test_surrogates_are_rejected_before_consumer_hashes_and_display(surrogate, location):
    source = document()
    if location == "body_value":
        source["requests"][0]["body"]["messages"][0]["content"] = "private-prefix" + surrogate
    elif location == "body_key":
        source["requests"][0]["body"]["tools"] = [{"schema": {surrogate: "private-value"}}]
    elif location == "identifier":
        source["capture_id"] = surrogate
    else:
        source["requests"][1]["response"]["finish_reason"] = surrogate
    with pytest.raises(RequestCaptureError) as caught:
        decode(source)
    assert caught.value.code == "invalid_unicode"
    assert isinstance(caught.value, TrajVizError) and isinstance(caught.value, ValueError)
    assert caught.value.__cause__ is None
    assert "private-prefix" not in "".join(traceback.format_exception(caught.value))


def test_valid_chinese_astral_and_json_escaped_pairs_roundtrip_exactly(tmp_path):
    source = document()
    source["capture_id"] = "简体中文🚀"
    source["requests"][0]["body"]["system"] = "保持 Unicode：𠀀、🙂、e\u0301"
    source["requests"][0]["body"]["parameters"] = {"中文🙂": {"𠀀": "值🚀"}}
    captured = decode(source)
    assert captured.to_dict() == source
    assert decode(json.loads(json.dumps(source, ensure_ascii=True))).sha256 == captured.sha256
    path = tmp_path / "valid-unicode.json"
    path.write_text(json.dumps(source, ensure_ascii=True), encoding="utf-8")
    loaded = read_request_capture_file(path)
    assert decode(loaded).to_dict() == source
    assert json.loads('"\\ud83d\\ude80"') == "🚀"


def test_local_reader_rejects_lone_surrogate_keys_and_values_with_fixed_error(tmp_path):
    path = tmp_path / "unicode.json"
    for data in ('{"key":"\\ud800"}', '{"\\udfff":"value"}'):
        path.write_text(data, encoding="utf-8")
        with pytest.raises(RequestCaptureError) as caught:
            read_request_capture_file(path)
        assert caught.value.code == "invalid_unicode" and caught.value.__cause__ is None


def test_public_wrapping_suppresses_raw_exception_causality():
    source = document()
    source["requests"][0]["body"]["parameters"]["value"] = object()
    with pytest.raises(TrajVizError) as caught:
        decode(source)
    assert isinstance(caught.value, RequestCaptureError)
    assert caught.value.__cause__ is None and caught.value.__suppress_context__
    trace = "".join(traceback.format_exception(caught.value))
    assert "contains non-JSON data" not in trace
