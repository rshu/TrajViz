"""Public field inspection follows actual native presence and survives replay."""

from __future__ import annotations

import copy
import json
import os
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.presenters.evidence import quality_summary_html, step_evidence_html
from agent_trajviz.insight.ui import raw_tab


def native(tmp_path, tokens, *, flat=False, v2=False):
    info = {"id": "test-session", "version": "2.2.5" if v2 else "1.2.0", "time": {"created": 1000, "updated": 3000}}
    message = {"role": "assistant", "time": {"created": 1000, "completed": 2000}, "tokens": tokens, "id": "m1"}
    record = {"info": message, "parts": [{"type": "text", "text": "Checked the recorded implementation."}]}
    if flat:
        record = {"type": "assistant", **{key: value for key, value in message.items() if key != "role"},
                  "content": [{"type": "text", "text": "Checked the recorded implementation."}]}
    path = tmp_path / "native.json"
    path.write_text(json.dumps({"info": info, "messages": [record]}), encoding="utf-8")
    return tv.load(path, format="opencode")


def test_observed_zero_is_distinct_from_missing_in_source_api_and_ui(tmp_path):
    run = native(tmp_path, {"total": 0, "input": 0, "output": 0, "cache": {"read": 0}})
    details = run.view("field_evidence").data
    assert details["fields"]["tokens.input"]["status"] == "observed"
    assert details["values"]["tokens.input"] == 0
    assert details["fields"]["tokens.cache_write"]["status"] == "unavailable"
    assert details["values"]["tokens.cache_write"] is None
    assert details["fields"]["tokens.reasoning"]["status"] == "unavailable"
    assert details["fields"]["duration"]["status"] == "derived"
    jsonschema.validate(run.view("field_evidence").to_dict(), tv.view_schema("field_evidence"))
    packed = raw_tab.pack_load(SimpleNamespace(run=run, raw=run.raw))
    assert json.loads(packed["field_evidence_json"]) == details
    assert "Missing fields are not measured zeros" in packed["field_evidence_summary"]
    assert "已记录" in packed["field_evidence_details"]
    assert "&lt;" not in details["fields"]["tokens.input"]["basis"]


@pytest.mark.parametrize("v2,total", [(False, 7), (True, 10)])
def test_opencode_filled_total_is_derived_from_the_right_components(tmp_path, v2, total):
    run = native(tmp_path, {"input": 2, "output": 1, "reasoning": 3, "cache": {"read": 4, "write": 0}}, flat=True, v2=v2)
    details = run.view("field_evidence").data
    assert details["values"]["tokens.total"] == total
    assert details["fields"]["tokens.total"]["status"] == "derived"
    assert details["fields"]["tokens.input"]["status"] == "observed"
    assert run.metrics["tokens"]["total"] == total


def test_unfilled_total_and_partial_component_sum_are_not_observed(tmp_path):
    run = native(tmp_path, {"input": 8, "cache": {"read": 0}})
    assert run.view("field_evidence").data["fields"]["tokens.total"]["status"] == "unavailable"
    flat = native(tmp_path, {"input": 8, "cache": {"read": 0}}, flat=True)
    assert flat.view("field_evidence").data["fields"]["tokens.total"]["status"] == "partial"
    v2 = native(tmp_path, {"input": 8}, flat=True, v2=True)
    details = v2.view("field_evidence").data
    assert details["fields"]["tokens.total"]["status"] == "unavailable"
    assert details["values"]["tokens.total"] is None


@pytest.mark.parametrize("content", ["unsupported output", {"text": "unsupported object"}])
def test_unsupported_v2_content_does_not_certify_normalized_empty_output(tmp_path, content):
    run = native(tmp_path, {}, flat=True, v2=True)
    path = Path(run.source)
    document = json.loads(path.read_text())
    document["messages"][0]["content"] = [{"type": "tool", "name": "read", "id": "call1",
        "state": {"status": "completed", "input": {}, "content": content}}]
    path.write_text(json.dumps(document))
    loaded = tv.load(path)
    tool = loaded.view("field_evidence").data["tool_calls"][0]
    assert tool["fields"]["tool_outputs"]["status"] == "unavailable"


def test_native_source_cannot_replace_adapter_evidence_with_its_own_claims(tmp_path):
    run = native(tmp_path, {})
    path = Path(run.source)
    document = json.loads(path.read_text())
    claimed = {"status": "observed", "basis": "untrusted native claim", "reason": None, "source_refs": []}
    document["messages"][0]["info"]["field_evidence"] = {"tokens.total": claimed}
    document["messages"][0]["parts"] = [{"type": "tool", "tool": "read", "state": {
        "status": "running", "metadata": {"field_evidence": {"tool_outputs": claimed, "tool_outcomes": claimed}}
    }}]
    path.write_text(json.dumps(document))
    details = tv.load(path).view("field_evidence").data
    assert details["fields"]["tokens.total"]["status"] == "unavailable"
    for field in ("tool_outputs", "tool_outcomes"):
        assert details["tool_calls"][0]["fields"][field]["status"] == "unavailable"


@pytest.mark.parametrize(("fixture", "calls", "inputs", "outputs"), [
    ("otlp_claude_2_1_310", 1, 0, 0),
    ("otlp", 3, 3, 2),
    ("otlp_claude_2_1_310_content", 5, 5, 4),
])
def test_otlp_tool_calls_report_recorded_fields_not_normalized_placeholders(fixture, calls, inputs, outputs):
    run = tv.load(Path(__file__).parent / "fixtures" / fixture)
    quality = run.view("data_quality").data["fields"]
    expected = {"tool_inputs": inputs, "tool_outputs": outputs, "tool_outcomes": calls}
    counted = {field: Counter() for field in expected}
    for position, step in enumerate(run.steps):
        inspected = run.view("field_evidence", step_position=position).data["tool_calls"]
        for index, call in enumerate(step["tool_calls"]):
            fields = inspected[index]["fields"]
            telemetry = call["metadata"]["_otel"]
            duration = fields["duration"]
            assert duration == telemetry["field_evidence"]["duration"]
            assert duration["status"] == "derived"
            assert len(duration["source_refs"]) == 2
            for field in expected:
                entry = fields[field]
                status = entry["status"]
                assert status == telemetry["fields"][field]
                if status == "observed":
                    assert entry == telemetry["field_evidence"][field]
                    assert len(entry["source_refs"]) == 1
                else:
                    assert entry == {"status": "unavailable", "basis": "captured_operation",
                                     "reason": "not_recorded", "source_refs": []}
                counted[field][status] += 1
            for field, key, placeholder in (("tool_inputs", "input", {}), ("tool_outputs", "output", "")):
                if fields[field]["status"] == "unavailable":
                    assert call[key] == placeholder
            assert "field_evidence" not in call["metadata"]
    for field, observed in expected.items():
        states = {"observed": observed, "unavailable": calls - observed}
        assert counted[field] == Counter(states)
        assert {state: quality[field][state] for state in states} == states


def test_large_raw_preview_is_bounded_valid_json_and_explicitly_incomplete():
    from agent_trajviz.insight.presenters.raw import raw_json_text

    raw = {"text": "large \"<recorded>\" 中文" * 100_000}
    before = copy.deepcopy(raw)
    text = raw_json_text(raw)
    parsed = json.loads(text)
    assert parsed["preview_only"] is True
    assert "text_limit" in parsed["limits_hit"]
    assert json.loads(parsed["preview"])["text"] != raw["text"]
    assert "Download complete trajectory JSON" in parsed["note"]
    assert len(text.encode("utf-8")) < 500_000
    assert raw == before
    assert json.loads(raw_json_text({"message": "complete"})) == {"message": "complete"}


def test_old_portable_normalized_padding_remains_unknown(tmp_path):
    document = native(tmp_path, {"total": 0, "input": 0}).to_dict()
    document["steps"][0].pop("field_evidence")
    restored = tv.Trajectory.from_dict(document)
    details = restored.view("field_evidence").data
    assert details["fields"]["tokens.input"]["status"] == "unknown"
    assert details["values"]["tokens.input"] is None


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_reload_preserves_every_field_source_without_live_reads(tmp_path, include_raw, monkeypatch):
    run = native(tmp_path, {"total": 1, "input": 0, "output": 1})
    expected = run.view("field_evidence").to_dict()
    document = json.loads(json.dumps(run.to_dict(include_raw=include_raw)))
    Path(run.source).unlink()
    with monkeypatch.context() as context:
        context.setattr(Path, "read_bytes", lambda *_: pytest.fail("Source paths must remain inert"))
        restored = tv.Trajectory.from_dict(document)
        assert restored.view("field_evidence").to_dict() == expected
        assert restored.view("data_quality").data == run.view("data_quality").data


@pytest.mark.parametrize("position", [-1, 1, True, 0.5, None, "0"])
def test_invalid_selected_position_never_exposes_previous_data(tmp_path, position):
    run = native(tmp_path, {"total": 1})
    with pytest.raises((TypeError, ValueError)):
        run.view("field_evidence", step_position=position)
    rendered, contents = raw_tab.inspect_evidence(run, position)
    assert contents == "" and "Choose a valid step" in rendered


def test_inspector_uses_literal_json_and_bilingual_labels():
    with gr.Blocks(analytics_enabled=False):
        refs = raw_tab.layout()
    assert isinstance(refs.evidence_json, gr.Code)
    assert refs.evidence_json.max_lines == 20
    assert raw_tab.inspect_evidence(None, 0)[1] == ""


@pytest.mark.parametrize("tokens,measured_total", [
    ({"input": 100, "output": 20}, "partial"),
    ({"input": 100, "output": 20, "cache_read": 0, "cache_write": 0}, "derived"),
    ({"total": 97, "cache_read": 40}, "observed"),
])
def test_from_steps_token_estimates_are_not_reported_as_observations(tokens, measured_total):
    steps = [{"role": "user"}, {"role": "assistant", "tokens": tokens}]
    counted = {f"tokens.{key}" for key in tokens} | {"tokens.total"}
    run = tv.Trajectory.from_steps(steps, tokens_estimated=True)
    facts = run.view("field_evidence", step_position=1).data["fields"]
    assert {key: facts[key]["status"] for key in counted} == dict.fromkeys(counted, "estimated")
    assert facts["tokens.total"]["reason"] == "heuristic_token_estimate"
    quality = run.view("data_quality").data["fields"]
    assert {key: (quality[key]["estimated"], quality[key]["observed"]) for key in counted} == dict.fromkeys(counted, (1, 0))
    restored = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict())))
    assert restored.view("field_evidence", step_position=1).data == run.view("field_evidence", step_position=1).data
    # Without the declaration the same counts remain source observations.
    measured = tv.Trajectory.from_steps(steps).view("field_evidence", step_position=1).data["fields"]
    components = counted - {"tokens.total"}
    assert {key: measured[key]["status"] for key in components} == dict.fromkeys(components, "observed")
    assert measured["tokens.total"]["status"] == measured_total


def test_component_sum_with_a_supplied_estimate_is_an_estimate():
    estimate = {"status": "estimated", "basis": "caller_tokenizer", "reason": None, "source_refs": []}
    run = tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"input": 100, "output": 20},
                                     "field_evidence": {"tokens.input": estimate}}])
    facts = run.view("field_evidence").data["fields"]
    assert (facts["tokens.input"]["status"], facts["tokens.output"]["status"]) == ("estimated", "observed")
    assert (facts["tokens.total"]["status"], facts["tokens.total"]["reason"]) == ("estimated", "heuristic_token_estimate")


def test_untrusted_evidence_strings_are_inert_and_do_not_mutate_source():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"input": 0, "total": 0}}])
    details = run.view("field_evidence").data
    attack = '<img src="https://example.invalid/x" onerror="steal()"><script>steal()</script>'
    details["fields"]["tokens.input"].update(basis=attack, reason=attack)
    before = copy.deepcopy(details)
    rendered = step_evidence_html(details)
    assert "<img" not in rendered and "<script>" not in rendered
    assert "&lt;img" in rendered and "&lt;script&gt;" in rendered
    assert details == before
    summary = quality_summary_html({"fields": {attack: {"observed": attack, "total": attack}}})
    assert "<img" not in summary and "&lt;img" in summary


def test_invalid_sidecar_is_unknown_and_stale_inspection_cannot_replace_a_new_session(monkeypatch):
    from agent_trajviz.insight.ui.shared import record_latest_run

    run = tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"total": 0}}])
    run.steps[0]["field_evidence"]["tokens.total"] = {"status": [], "basis": "invalid"}
    assert run.view("field_evidence").data["fields"]["tokens.total"]["status"] == "unknown"
    request = SimpleNamespace(session_hash="field-evidence-stale-test")
    record_latest_run(request.session_hash, run)
    original_view = run.view

    def replacing_view(self, *args, **kwargs):
        record_latest_run(request.session_hash, None)
        return original_view(*args, **kwargs)

    monkeypatch.setattr(tv.Trajectory, "view", replacing_view)
    first, second = raw_tab.inspect_evidence(run, 0, request)
    assert first == second == gr.skip()


@pytest.mark.parametrize("env,steps,tokens,cached", [
    ("TRAJVIZ_TASKS_OPENCODE_RUN_1", 204, 13286804, 13165312),
    ("TRAJVIZ_TASKS_OPENCODE_RUN_2", 104, 7084932, 6968576),
])
def test_real_opencode_totals_and_task_ledger_remain_exact(env, steps, tokens, cached):
    path = os.environ.get(env)
    if not path:
        pytest.skip("Authorized local OpenCode capture was not provided")
    run = tv.load(path)
    assert len(run.steps) == steps
    assert run.metrics["tokens"]["total"] == tokens
    assert run.metrics["tokens"]["cache_read"] == cached
    tasks = run.view("session_tasks").data
    assert len(tasks["tasks"]) == 2
    for position in (0, 1, steps // 2, steps - 1):
        view = run.view("field_evidence", step_position=position)
        assert view.data["step_position"] == position
        jsonschema.validate(view.to_dict(), tv.view_schema("field_evidence"))
