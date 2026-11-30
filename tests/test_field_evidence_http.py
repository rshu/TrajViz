"""The served inspector uses each browser's loaded recording and clears safely."""

from __future__ import annotations

import json
from pathlib import Path

import jsonschema
from gradio_client import Client

import agent_trajviz as tv
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


def test_served_selected_field_evidence_matches_api_and_schema(tasks_dashboard):
    path = Path(__file__).parent / "fixtures" / "codearts_minimal.json"
    run = tv.load(path)
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, path)
    assert json.loads(loaded["field-evidence-json"]) == run.view("field_evidence").data
    for position in (0, 1, len(run.steps) - 1):
        result = _call(tasks_dashboard, client, "inspect_evidence", {"field-evidence-position": position})
        detail = json.loads(result["field-evidence-json"])
        assert detail == run.view("field_evidence", step_position=position).data
        assert "data-tv-i18n-zh" in result["field-evidence-details"]
        assert f"href='#tv-step-{detail['workflow_index']}'" in result["field-evidence-details"]
        jsonschema.validate({**run.view("field_evidence").to_dict(), "data": detail}, tv.view_schema("field_evidence"))


def test_served_evidence_stays_private_and_clears_with_the_loaded_session(tasks_dashboard, tmp_path):
    source = Path(__file__).parent / "fixtures" / "codearts_minimal.json"
    first = Client(tasks_dashboard.local_url, verbose=False)
    second = Client(tasks_dashboard.local_url, verbose=False)
    original = _load(tasks_dashboard, first, source)
    document = json.loads(source.read_text())
    document["info"]["id"] = "second-client-session"
    other = tmp_path / "other.json"
    other.write_text(json.dumps(document), encoding="utf-8")
    different = _load(tasks_dashboard, second, other)
    assert original["field-evidence-json"] != different["field-evidence-json"]
    again = _call(tasks_dashboard, first, "inspect_evidence", {"field-evidence-position": 0})
    assert again["field-evidence-json"] == original["field-evidence-json"]
    cleared = _load(tasks_dashboard, first, None)
    assert cleared["field-evidence-json"] == ""
    assert "Load a session" in cleared["field-evidence-details"]
    empty = _call(tasks_dashboard, first, "inspect_evidence", {"field-evidence-position": 0})
    assert empty["field-evidence-json"] == ""
    still_second = _call(tasks_dashboard, second, "inspect_evidence", {"field-evidence-position": 0})
    assert still_second["field-evidence-json"] == different["field-evidence-json"]
