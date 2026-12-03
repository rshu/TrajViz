"""Public and served wait projections preserve measured evidence and qualification."""
from __future__ import annotations

import json
from pathlib import Path

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.presenters.wait_accounting import build_wait_accounting_outputs
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard
from test_wait_observations import _native


@pytest.mark.parametrize(("name", "permission_ns"), [
    ("otlp", 2_000_000_000), ("otlp_claude_2_1_310", 5_333_291), ("otlp_claude_2_1_310_content", 13_710_335),
])
def test_recorded_permission_wait_and_unavailable_qualification_agree_after_portable_replay(name, permission_ns):
    source = Path(__file__).parent / "fixtures" / name / "manifest.json"
    run = tv.load(source)
    view = run.view("wait_accounting").to_dict()
    Draft202012Validator(tv.view_schema("wait_accounting")).validate(view)
    data = view["data"]
    assert data["recorded_categories"]["permission_wait"]["value"] == permission_ns
    assert data["parallel"]["status"] == data["critical_path"]["status"] == "unavailable"
    assert data["parallel"]["elapsed_union_ns"] is None and data["critical_path"]["duration_ns"] is None
    assert all(row["blocked_ns"] is None for row in data["waits"])
    for include_raw in (False, True):
        replay = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=include_raw))))
        assert replay.view("wait_accounting").to_dict() == view


@pytest.mark.parametrize("name", ["otlp", "otlp_claude_2_1_310", "otlp_claude_2_1_310_content"])
def test_otlp_permission_wait_rows_link_and_focus_on_their_owning_call(name):
    run = tv.load(Path(__file__).parent / "fixtures" / name / "manifest.json")
    # OTLP stores every span record on the first step; the recorded span parent names the call that waited.
    nodes = {node["id"]: node for node in run._execution_index.nodes}
    owners = {relation["to_node_id"]: nodes[relation["from_node_id"]]["source_ref"]
              for relation in run._execution_index.relations if relation["kind"] == "contains_permission_wait"}
    waits = [row for row in run.view("wait_accounting").data["waits"] if row["kind"] == "permission_wait"]
    assert waits and {row["source_node_id"] for row in waits} == set(owners)
    for row in waits:
        owner = owners[row["source_node_id"]]
        position = owner["step_position"]
        assert position != 0 and type(owner["tool_call_index"]) is int
        for ref in (row["source_ref"], row["request_refs"][0]):
            assert (ref["step_position"], ref["tool_call_index"], ref["call_id"]) == (
                position, owner["tool_call_index"], owner["call_id"])
        assert row["timing"]["source_refs"][0]["member_id"]  # The interval still cites its stored record.
        focused = run.view("wait_accounting", focus_position=position).data["waits"]
        assert row["id"] in {item["id"] for item in focused}
        html = build_wait_accounting_outputs(run, focus_position=position)["wait_accounting_html"]
        assert "Permission interval recorded" in html and f'href="#tv-position-{position}"' in html
    assert not any(row["kind"] == "permission_wait" for row in run.view("wait_accounting", focus_position=0).data["waits"])
    assert "Permission interval recorded" not in build_wait_accounting_outputs(run, focus_position=0)["wait_accounting_html"]


def test_focusing_request_preserves_recording_coverage_and_return_status():
    run = _native(output={"status": {"a": "shutdown"}, "timed_out": False})
    all_waits = run.view("wait_accounting").data
    row, = all_waits["waits"]
    position = row["source_ref"]["step_position"]
    focused = run.view("wait_accounting", focus_position=position).data
    assert focused["waits"] == [row]
    assert focused["window"]["focus_position"] == position
    assert focused["coverage"] == all_waits["coverage"]
    assert len(row["requested_targets"]) == 2 and row["observed_terminals"][0]["status"] == "shutdown"
    assert row["blocked_ns"] is None
    assert run.view("wait_accounting", offset=1000).data["waits"] == []
    with pytest.raises(ValueError, match="Invalid wait observation option"):
        run.view("wait_accounting", focus_position=True)


def test_wait_history_pages_and_links_to_late_step_then_clears(tasks_dashboard, tmp_path):
    run = tv.Trajectory.from_steps([
        {"index": 7, "role": "assistant", "session_id": "run", "id": f"m-{position}",
         "parts": [{"type": "text", "text": f"WAIT-EVIDENCE-{position}"}],
         "tool_calls": [{"tool_name": "wait_agent", "tool_id": f"wait-{position}", "duration_ms": 0}]}
        for position in range(205)
    ], format="codex")
    data = tmp_path / "waits.json"
    data.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    assert "<table" not in _load(app, client, data)["wait-accounting-result"]
    initial = client.predict(False, api_name="/wait_accounting_inspect")
    assert "Wait observations" in initial and 'href="#tv-position-0"' in initial
    client.predict(False, api_name="/wait_accounting_next")
    last = client.predict(False, api_name="/wait_accounting_next")
    assert 'href="#tv-position-204"' in last
    fn = next(fn for fn in app.fns.values() if fn.api_name == "wait_accounting_inspect")
    navigation = app.state_holder[client.session_hash][fn.inputs[1]._id]
    assert ('data-wait-accounting-epoch="' + navigation["epoch"] + '"') in last
    intent = {"epoch": navigation["epoch"], "kind": "position", "value": 204, "request_id": 1}
    selected = _call(app, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert "WAIT-EVIDENCE-204" in selected["wf-detail-panel"]
    focused = client.predict(True, api_name="/wait_accounting_focus")
    assert 'href="#tv-position-204"' in focused
    assert 'href="#tv-position-203"' not in focused
    assert "<table" not in _load(app, client, None)["wait-accounting-result"]
