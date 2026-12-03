"""Field provenance for saved telemetry resolves to the field actually selected."""

from __future__ import annotations

import json
import zipfile
from collections import Counter
from pathlib import Path

import jsonschema
import pytest
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.insight.assistant import _metrics_lines
from agent_trajviz.insight.formats.otlp_claude import convert_otlp_claude
from agent_trajviz.insight.formats.otlp_files import read_otlp_capture
from agent_trajviz.insight.native_evidence import get_field_evidence
from test_otlp_mapping_e2e import _attributes, _batch, _log, _span, _write
from test_otlp_quality import strict
from test_otlp_recorded_latest import CONTENT, REDACTED
from test_tasks_workflow_http import _call, _function, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


@pytest.fixture(params=[REDACTED, CONTENT], ids=["redacted", "reviewer-content"])
def recorded(request):
    return request.param


def _members(fixture, report):
    return {member["id"]: {"requests": [json.loads(line) for line in
                                      (fixture / Path(member["name"]).name).read_text(encoding="utf-8").splitlines()
                                      if line.strip()]}
            for member in report["members"] if member["role"] == "data"}


def _resolve(root, pointer):
    for key in pointer.split("/")[1:]:
        root = root[int(key)] if isinstance(root, list) else root[key.replace("~1", "/").replace("~0", "~")]
    return root


def _wire_values(entry, requests, records, position, tool_index=None):
    values = []
    for ref in entry["source_refs"]:
        assert ref["step_position"] == ref["workflow_index"] == position
        assert ref.get("tool_call_index") == tool_index
        source = records[ref["member_id"], ref["raw_index"]]["source"]
        pointer = ref["json_pointer"]
        assert len(pointer) <= 512
        assert any(pointer.startswith(source[key] + "/") for key in ("json_pointer", "resource_pointer"))
        actual = _resolve(requests[ref["member_id"]], pointer)
        values.append(next(iter(actual.values())) if pointer.endswith("/value") else actual)
    return values


def test_recorded_source_refs_resolve_and_survive_no_raw_and_full_replay(recorded, monkeypatch):
    capture = read_otlp_capture(recorded)
    converted = convert_otlp_claude(capture)["_otlp_parsed_steps"]
    run = tv.load(recorded)
    requests = _members(recorded, run.import_report)
    records = {(record["source"]["member_id"], record["source"]["index"]): record
               for record in [*capture.spans, *capture.logs]}
    schema = jsonschema.Draft202012Validator(strict(tv.view_schema("field_evidence")))
    views, measured = [], Counter()
    for position, step in enumerate(converted):
        view = run.view("field_evidence", step_position=position).to_dict()
        schema.validate(view)
        views.append(view)
        data = view["data"]
        for name, field in data["fields"].items():
            wires = _wire_values(field, requests, records, position)
            raw_field = get_field_evidence(step, name)
            assert field["status"] == raw_field["status"] and field["reason"] == raw_field["reason"]
            assert [ref["json_pointer"] for ref in field["source_refs"]] == [ref["json_pointer"] for ref in raw_field["source_refs"]]
            measured[field["status"], bool(wires)] += 1
            if name == "duration":
                assert field["status"] == "derived" and len(wires) == 2
                assert (int(wires[1]) - int(wires[0])) / 1e9 == pytest.approx(data["values"][name])
            elif name == "tokens.total" and field["status"] == "derived":
                assert len(wires) == 4 and sum(map(int, wires)) == data["values"][name]
            elif field["status"] == "observed":
                assert len(wires) == 1
                assert (int(wires[0]) if name.startswith("tokens.") else wires[0]) == data["values"][name]
            elif field["reason"] == "redacted":
                assert wires == ["<REDACTED>"] and data["values"][name] is None
            else:
                assert field["reason"] == "not_recorded" and not wires and data["values"][name] is None
        for index, item in enumerate(data["tool_calls"]):
            call = step["tool_calls"][index]
            for name, field in item["fields"].items():
                wires = _wire_values(field, requests, records, position, index)
                assert field["status"] == get_field_evidence(call, name, tool=True)["status"]
                measured[field["status"], bool(wires)] += 1
                if name == "duration":
                    assert field["status"] == "derived" and len(wires) == 2
                    assert (int(wires[1]) - int(wires[0])) / 1e6 == pytest.approx(call["duration_ms"])
                elif name == "tool_outcomes":
                    assert field["status"] == "observed" and len(wires) == 1
                    assert wires[0] in (True, "true", 1, "STATUS_CODE_OK") and call["status"] == "success"
                elif field["status"] == "observed":
                    assert len(wires) == 1
                    assert (json.loads(wires[0]) if name == "tool_inputs" else wires[0]) == call[
                        "input" if name == "tool_inputs" else "output"]
                else:
                    assert field["status"] == "unavailable" and field["reason"] == "not_recorded" and not wires
    assert measured == ({("unavailable", False): 11, ("observed", True): 5, ("derived", True): 4,
                         ("unavailable", True): 2} if recorded == REDACTED else
                        {("unavailable", False): 18, ("observed", True): 33, ("derived", True): 14})
    quality = run.view("data_quality")
    jsonschema.validate(quality.to_dict(), strict(tv.view_schema("data_quality")))
    requests_total = sum(step["role"] == "assistant" for step in run.steps)
    total = quality.data["fields"]["tokens.total"]
    duration = quality.data["fields"]["duration"]
    assert all(item["observed"] == 0 and item["derived"] == requests_total and item["status"] == "observed"
               for item in (total, duration))
    assert quality.data["fields"]["tokens.input"]["observed"] == requests_total
    tools = run.view("tool_durations")
    jsonschema.validate(tools.to_dict(), strict(tv.view_schema("tool_durations")))
    timed = tools.availability["fields"]["tool_duration"]
    assert timed["observed"] == 0 and timed["derived"] == run.metrics["tool_call_count"]
    assert tools.availability["status"] == "observed" and tools.data["tools"]
    with monkeypatch.context() as context:
        context.setattr(Path, "read_bytes", lambda *_: pytest.fail("Replay must not read source members"))
        for include_raw in (False, True):
            restored = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=include_raw))))
            assert restored.metrics == run.metrics
            assert restored.view("data_quality").to_dict() == quality.to_dict()
            assert restored.view("tool_durations").to_dict() == tools.to_dict()
            assert [restored.view("field_evidence", step_position=position).to_dict()
                    for position in range(len(views))] == views


def test_legacy_normalized_otlp_placeholders_do_not_override_capture_flags():
    run = tv.load(REDACTED)
    for include_raw in (False, True):
        data = run.to_dict(include_raw=include_raw)
        metadata = data["steps"][1]["tool_calls"][0]["metadata"]
        metadata["_otel"].pop("field_evidence")
        metadata["field_evidence"] = {key: {"status": "observed", "basis": "custom:source_field", "reason": None,
                                             "source_refs": [{"raw_index": 0}]}
                                      for key in ("tool_inputs", "tool_outputs")}
        restored = tv.Trajectory.from_dict(data)
        fields = restored.view("field_evidence", step_position=1).data["tool_calls"][0]["fields"]
        for key in ("tool_inputs", "tool_outputs"):
            assert fields[key] == {"status": "unavailable", "basis": "captured_operation", "reason": "not_recorded",
                                   "source_refs": []}


def test_selected_response_never_inherits_another_source_truncation_flag(tmp_path):
    span = _span(1, "llm_request", request_id="one", response="Complete span response")
    log = _log("assistant_response", request_id="one", response="Truncated log response", response_truncated=True)
    run = tv.load(_write(tmp_path, [span], [log]))
    view = run.view("field_evidence").data
    assert view["values"]["text"] == "Complete span response"
    field = view["fields"]["text"]
    assert field["status"] == "observed"
    assert len(field["source_refs"]) == 1
    assert "/resourceSpans/" in field["source_refs"][0]["json_pointer"]


def test_executed_partial_inputs_take_precedence_over_a_complete_permission_proposal(tmp_path):
    tool = _span(1, "tool", tool_name="Bash", tool_use_id="rewritten")
    logs = [_log("tool_decision", tool_use_id="rewritten", decision="accept", tool_input={"command": "proposed"}),
            _log("tool_result", tool_use_id="rewritten", success=True, tool_parameters={"full_command": "executed"},
                 tool_parameters_truncated=True)]
    run = tv.load(_write(tmp_path, [tool], logs))
    call = run.steps[0]["tool_calls"][0]
    assert call["input"]["command"] == "executed"
    field = run.view("field_evidence").data["tool_calls"][0]["fields"]["tool_inputs"]
    assert field["status"] == "partial" and field["reason"] == "truncated"
    refs = field["source_refs"]
    assert len(refs) == 2 and all("/logRecords/1/" in row["json_pointer"] for row in refs)


def test_permission_only_inputs_keep_source_coordinates_without_claiming_execution(tmp_path):
    tool = _span(1, "tool", tool_name="Read", tool_use_id="denied")
    decision = _log("tool_decision", tool_use_id="denied", decision="reject", tool_input={"file_path": "proposed.py"})
    run = tv.load(_write(tmp_path, [tool], [decision]))
    assert run.steps[0]["tool_calls"][0]["input"] == {}
    field = run.view("field_evidence").data["tool_calls"][0]["fields"]["tool_inputs"]
    assert field["status"] == "unavailable" and field["reason"] == "permission_proposal_only"
    assert len(field["source_refs"]) == 1 and "/logRecords/0/" in field["source_refs"][0]["json_pointer"]


def test_replay_usage_respects_explicit_provenance_ahead_of_legacy_coverage_flags(tmp_path):
    usage = {"output_tokens": 1, "cache_read_tokens": 0, "cache_creation_tokens": 0}
    spans = [_span(1, "llm_request", input_tokens=111, **usage),
             _span(2, "llm_request", start=1, end=2, input_tokens=222, **usage)]
    raw = tv.load(_write(tmp_path, spans)).to_dict()
    telemetry = raw["steps"][0]["_otel"]
    assert telemetry["fields"]["tokens.input"] == "observed"
    telemetry["field_evidence"]["tokens.input"].update(status="unavailable", reason="redacted")
    telemetry["field_evidence"]["tokens.total"].update(status="unavailable", reason="redacted")
    telemetry["field_evidence"]["duration"].update(status="unknown", reason="malformed_field_evidence")
    restored = tv.Trajectory.from_dict(raw)
    assert restored.view("data_quality").data["fields"]["tokens.input"]["observed"] == 1
    assert restored.metrics["tokens"]["input"] == 222
    assert restored.metrics["tokens"]["total"] == 223
    assert restored.metrics["total_duration"] == 1
    assert "step_tokens_min/max/avg: 223 / 223 / 223" in _metrics_lines(restored.metrics, restored.steps)


def test_replay_tool_duration_does_not_use_an_unavailable_value(tmp_path):
    tool = _span(1, "tool", tool_name="Read", tool_use_id="read")
    execution = _span(2, "tool.execution", parent=1)
    raw = tv.load(_write(tmp_path, [tool, execution])).to_dict()
    evidence = raw["steps"][0]["tool_calls"][0]["metadata"]["_otel"]["field_evidence"]
    evidence["duration"].update(status="unavailable", reason="invalid_clock_interval")
    view = tv.Trajectory.from_dict(raw).view("tool_durations")
    assert view.availability["status"] == "unavailable"
    assert not view.data["tools"]


def test_reversed_elapsed_clock_retains_invalid_endpoint_coordinates(tmp_path):
    run = tv.load(_write(tmp_path, [_span(1, "llm_request", start=2, end=1)]))
    view = run.view("field_evidence").data
    assert view["values"]["duration"] is None
    field = view["fields"]["duration"]
    assert field["status"] == "unavailable" and field["reason"] == "invalid_clock_interval"
    assert [ref["json_pointer"].rsplit("/", 1)[-1] for ref in field["source_refs"]] == [
        "startTimeUnixNano", "endTimeUnixNano"]


def test_mixed_dialect_uses_exact_alias_log_event_and_resource_locations(tmp_path):
    root = _span(1, "interaction", user_prompt="", end=6)
    request = _span(2, "llm_request", parent=1, start=1, end=2, request_id="one",
                    input_tokens=0, cache_read_input_tokens=3)
    request["start_time_unix_nano"] = request.pop("startTimeUnixNano")
    request["end_time_unix_nano"] = request.pop("endTimeUnixNano")
    tool = _span(3, "tool", parent=1, start=3, end=4, tool_name="Read", tool_use_id="call", request_id="one")
    tool["events"] = [{"name": "unrelated"}, {"name": "tool.output", "attributes": _attributes({
        "content": "Some retained text", "content_truncated": True})}]
    old = _span(4, "tool", parent=1, start=4, end=5, tool_name="Write", tool_use_id="other", file_path="[REDACTED]")
    first = _span(5, "tool.execution", parent=4, start=4, end=4.2)
    second = _span(6, "tool.execution", parent=4, start=4.2, end=4.3)
    spans = _batch([root, request, tool, old, first, second])["resourceSpans"]
    scopes = spans[0].pop("scopeSpans")
    spans[0]["scope_spans"] = scopes
    spans[0]["resource"]["attributes"] += _attributes({"cache_creation_tokens": 0})
    logs = _batch([_log("api_request", request_id="one", input_tokens=8, output_tokens=5),
                   _log("assistant_response", request_id="one", response="Recorded answer"),
                   _log("tool_result", tool_use_id="call", duration_ms=0, success=True, tool_parameters='{"file_path":"demo"}')],
                  logs=True)["resourceLogs"]
    logs[0]["scope_logs"] = logs[0].pop("scopeLogs")
    logs[0]["scope_logs"][0]["log_records"] = logs[0]["scope_logs"][0].pop("logRecords")
    path = tmp_path / "saved.jsonl"
    path.write_text(json.dumps({"resource_spans": spans}) + "\n\n" + json.dumps({"resource_logs": logs}) + "\n", encoding="utf-8")
    run = tv.load(path)
    model = run.view("field_evidence", step_position=1).data
    assert model["values"]["tokens.total"] == 8
    assert model["values"]["tokens.input"] == 0
    fields = model["fields"]

    def pointers(entry):
        return [ref["json_pointer"] for ref in entry["source_refs"]]

    assert pointers(fields["tokens.input"]) == ["/requests/0/resource_spans/0/scope_spans/0/spans/1/attributes/2/value"]
    assert pointers(fields["tokens.cache_read"]) == ["/requests/0/resource_spans/0/scope_spans/0/spans/1/attributes/3/value"]
    assert pointers(fields["tokens.cache_write"]) == ["/requests/0/resource_spans/0/resource/attributes/1/value"]
    assert pointers(fields["tokens.output"]) == ["/requests/1/resource_logs/0/scope_logs/0/log_records/0/attributes/4/value"]
    assert pointers(fields["text"]) == ["/requests/1/resource_logs/0/scope_logs/0/log_records/1/attributes/3/value"]
    assert pointers(fields["duration"]) == [f"/requests/0/resource_spans/0/scope_spans/0/spans/1/{key}_time_unix_nano"
                                            for key in ("start", "end")]
    inputs, outputs, outcome, duration = (model["tool_calls"][0]["fields"][key]
                                          for key in ("tool_inputs", "tool_outputs", "tool_outcomes", "duration"))
    assert inputs["status"] == outputs["status"] == "partial"
    assert inputs["reason"] == "selected_attributes_only" and outputs["reason"] == "truncated"
    assert pointers(inputs) == ["/requests/1/resource_logs/0/scope_logs/0/log_records/2/attributes/5/value"]
    assert pointers(outputs) == [f"/requests/0/resource_spans/0/scope_spans/0/spans/2/events/1/attributes/{index}/value"
                                 for index in (0, 1)]
    assert pointers(outcome) == ["/requests/1/resource_logs/0/scope_logs/0/log_records/2/attributes/4/value"]
    assert pointers(duration) == ["/requests/1/resource_logs/0/scope_logs/0/log_records/2/attributes/3/value"]
    fallback = run.view("field_evidence", step_position=2).data["tool_calls"][0]["fields"]
    assert fallback["tool_inputs"]["reason"] == "redacted" and len(pointers(fallback["tool_inputs"])) == 1
    assert fallback["tool_outputs"]["reason"] == "not_recorded" and not pointers(fallback["tool_outputs"])
    assert fallback["duration"]["status"] == "unknown" and fallback["duration"]["reason"] == "multiple_execution_intervals"
    assert not pointers(fallback["duration"])


def test_served_recorded_bundle_workflow_and_field_evidence(tasks_dashboard, tmp_path, recorded):
    bundle = tmp_path / "capture.zip"
    with zipfile.ZipFile(bundle, "w") as archive:
        for name in ("manifest.json", "traces.jsonl", "logs.jsonl"):
            archive.write(recorded / name, f"recording/{name}")
    expected = tv.load(bundle)
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, bundle)
    assert json.loads(loaded["field-evidence-json"]) == expected.view("field_evidence").data
    schema = jsonschema.Draft202012Validator(strict(tv.view_schema("field_evidence")))
    nav = _function(tasks_dashboard, "navigate")
    state = tasks_dashboard.state_holder[client.session_hash][nav.inputs[1]._id]
    for position in range(len(expected.steps)):
        result = _call(tasks_dashboard, client, "inspect_evidence", {"field-evidence-position": position})
        data = json.loads(result["field-evidence-json"])
        target = expected.view("field_evidence", step_position=position).to_dict()
        assert data == target["data"]
        schema.validate({**target, "data": data})
        details = result["field-evidence-details"]
        assert "Source coordinates" in details and "来源坐标" in details
        assert f"href='#tv-position-{position}'" in details
        assert all(word not in details for word in (str(tmp_path), "/Users/", "&lt;REDACTED&gt;"))
        intent = {"epoch": state["epoch"], "kind": "position", "value": position, "request_id": position + 1}
        selected = _call(tasks_dashboard, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
        assert f'data-step-position="{position}"' in selected["wf-window"]
        preview = expected.steps[position]["text_preview"]
        if preview and not preview.startswith("[Tool:"):
            assert preview.strip() in selected["wf-detail-panel"]
