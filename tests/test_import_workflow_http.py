"""The served dashboard displays canonical import reports without re-importing them."""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import zipfile
from pathlib import Path

import gradio as gr
import jsonschema
import pytest
from gradio_client import Client

import agent_trajviz as tv
from test_tasks_workflow_http import _function, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard

FIXTURES = Path(__file__).parent / "fixtures"


def _native_json(tmp_path, name="native.json", marker="NATIVE"):
    document = json.loads((FIXTURES / "codearts_minimal.json").read_text(encoding="utf-8"))
    document["ui_import_marker"] = marker
    target = tmp_path / name
    target.write_text(json.dumps(document), encoding="utf-8")
    return target


def _codex_zip(tmp_path):
    target = tmp_path / "codex-family.zip"
    root = FIXTURES / "codex_current"
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("capture/root.jsonl", (root / "root.jsonl").read_bytes())
        archive.writestr("capture/root/subagents/agent-child.jsonl",
                         (root / "root/subagents/agent-child.jsonl").read_bytes())
        archive.writestr("capture/readme.txt", "Archive metadata only; no command should execute.")
    return target


def _shown_report(outputs, expected):
    report = json.loads(outputs["import-report-json"])
    assert report == expected.import_report
    view = expected.view("import_report").to_dict()
    assert report == view["data"]
    jsonschema.validate({**view, "data": report}, tv.view_schema("import_report"))
    body = outputs["import-report-details"]
    assert "Import details are unavailable" not in body
    assert "data-tv-i18n-en" in body and "data-tv-i18n-zh" in body
    assert report["adapter"]["id"] in body
    for member in report["members"]:
        assert member["name"] in body
        if member["sha256"]:
            assert member["sha256"] in body
    return report


def _server_run(app, client):
    # The export takes the loaded trajectory first, followed by review state
    # when the editor is present. These values are held on the server.
    function = _function(app, "prepare_tasks_download")
    assert function.inputs and all(isinstance(component, gr.State) and component.skip_api
                                   for component in function.inputs)
    return app.state_holder[client.session_hash][function.inputs[0]._id]


def test_native_json_import_details_match_the_api_and_shipped_schema(tasks_dashboard, tmp_path):
    path = _native_json(tmp_path)
    expected = tv.load(path)
    client = Client(tasks_dashboard.local_url, verbose=False)
    report = _shown_report(_load(tasks_dashboard, client, path), expected)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["source"]["sha256"] == digest
    assert report["record_counts"]["normalized"] == len(expected.steps)
    assert report["capture_complete"] is report["mapping_complete"] is None
    assert [member["name"] for member in report["members"]] == [path.name]


def test_codex_zip_import_details_preserve_the_entire_selected_family(tasks_dashboard, tmp_path):
    path = _codex_zip(tmp_path)
    expected = tv.load(path)
    assert expected.format == "codex" and len(expected.steps) == 4
    assert expected.metrics["tokens"]["total"] == 22
    client = Client(tasks_dashboard.local_url, verbose=False)
    report = _shown_report(_load(tasks_dashboard, client, path), expected)
    assert report["source"]["container"] == "archive"
    assert report["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["record_counts"]["normalized"] == 4
    included = {member["role"]: member for member in report["members"] if member["status"] == "included"}
    assert set(included) == {"container", "parent", "child"}
    assert included["parent"]["sha256"] == hashlib.sha256((FIXTURES / "codex_current/root.jsonl").read_bytes()).hexdigest()
    assert included["child"]["sha256"] == hashlib.sha256(
        (FIXTURES / "codex_current/root/subagents/agent-child.jsonl").read_bytes()).hexdigest()
    assert _server_run(tasks_dashboard, client).metrics["tokens"]["total"] == 22


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_report_reloads_in_the_dashboard_after_source_disappears(tasks_dashboard, tmp_path, include_raw):
    source = _native_json(tmp_path, "original-source.json")
    original = tv.load(source)
    document = original.to_dict(include_raw=include_raw)
    destination = tmp_path / "relocated"
    destination.mkdir()
    portable = destination / "portable-export.json"
    portable.write_text(json.dumps(document), encoding="utf-8")
    source.unlink()
    expected = tv.load(portable)
    client = Client(tasks_dashboard.local_url, verbose=False)
    shown = _load(tasks_dashboard, client, portable)
    report = _shown_report(shown, expected)
    assert report == original.import_report
    assert report["source"]["sha256"] != hashlib.sha256(portable.read_bytes()).hexdigest()
    assert "original-source.json" in shown["import-report-details"]
    assert "portable-export.json" not in shown["import-report-details"]
    assert _server_run(tasks_dashboard, client).steps == original.steps
    assert not source.exists()


def test_import_reports_clear_and_fail_per_client_without_cross_session_replacement(tasks_dashboard, tmp_path):
    a_path = _native_json(tmp_path, "alpha-source.json", "ALPHA")
    b_path = _native_json(tmp_path, "beta-source.json", "BETA")
    expected_a, expected_b = tv.load(a_path), tv.load(b_path)
    assert expected_a.sha256 != expected_b.sha256
    a, b = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    a_shown = _load(tasks_dashboard, a, a_path)
    b_shown = _load(tasks_dashboard, b, b_path)
    report_a = _shown_report(a_shown, expected_a)
    report_b = _shown_report(b_shown, expected_b)
    assert "beta-source" not in a_shown["import-report-details"]
    assert "alpha-source" not in b_shown["import-report-details"]
    assert _server_run(tasks_dashboard, a).import_report == report_a
    assert _server_run(tasks_dashboard, b).import_report == report_b

    cleared = _load(tasks_dashboard, a, None)
    assert cleared["import-report-json"] == ""
    assert "Load a session to inspect" in cleared["import-report-details"]
    assert "alpha-source" not in cleared["import-report-details"]
    assert _server_run(tasks_dashboard, a) is None
    assert _server_run(tasks_dashboard, b).import_report == report_b

    broken = tmp_path / "broken.json"
    broken.write_text("{not valid JSON", encoding="utf-8")
    failed = _load(tasks_dashboard, b, broken)
    assert failed["import-report-json"] == ""
    assert "Load a session to inspect" in failed["import-report-details"]
    assert "beta-source" not in failed["import-report-details"]
    assert _server_run(tasks_dashboard, b) is None
    assert _shown_report(_load(tasks_dashboard, a, a_path), expected_a) == report_a


def test_both_language_callbacks_change_captions_without_rewriting_import_data(tasks_dashboard, tmp_path):
    original = tv.load(_native_json(tmp_path))
    document = original.to_dict(include_raw=True)
    literal = "Keep 原文 <literal> and Adapter version as recorded text"
    document["import_report"]["declarations"]["metadata"] = {"note": literal}
    document["import_report"]["declarations"]["basis"] = "adapter_declared"
    portable = tmp_path / "literal-report.json"
    portable.write_text(json.dumps(document), encoding="utf-8")
    expected = tv.load(portable)
    client = Client(tasks_dashboard.local_url, verbose=False)
    before = _shown_report(_load(tasks_dashboard, client, portable), expected)
    changes = [function for function in tasks_dashboard.fns.values()
               if getattr(function.fn, "__name__", "") == "change"
               and any(getattr(component, "elem_id", None) == "tv-language-selector" for component in function.inputs)]
    assert len(changes) == 1
    change = changes[0]
    assert all(getattr(component, "elem_id", None) != "import-report-details" for component in change.outputs)
    for language, label in (("zh-CN", "导入报告 JSON 预览"), ("en", "Import report JSON preview")):
        updates = asyncio.run(tasks_dashboard.process_api(
            change, [language], state=tasks_dashboard.state_holder[client.session_hash],
            request=gr.Request(session_hash=client.session_hash), session_hash=client.session_hash))["data"]
        changed = {getattr(component, "elem_id", None): value
                   for component, value in zip(change.outputs, updates, strict=True)}
        assert changed["import-report-json"]["label"] == label
        assert "value" not in changed["import-report-json"]
        assert _server_run(tasks_dashboard, client).import_report == before
        current = _shown_report(_load(tasks_dashboard, client, portable), expected)
        assert current == before
        assert current["declarations"]["metadata"]["note"] == literal


@pytest.mark.parametrize("number,steps,tokens", [(1, 204, 13286804), (2, 104, 7084932)])
def test_real_opencode_import_reports_over_http(number, steps, tokens, tasks_dashboard):
    value = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not value:
        pytest.skip(f"Set TRAJVIZ_TASKS_OPENCODE_RUN_{number} for the real-session import-report replay")
    path = Path(value)
    expected = tv.load(path)
    assert len(expected.steps) == steps and expected.metrics["tokens"]["total"] == tokens
    client = Client(tasks_dashboard.local_url, verbose=False)
    report = _shown_report(_load(tasks_dashboard, client, path), expected)
    assert report["source"]["format"] == "opencode"
    assert report["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["record_counts"]["normalized"] == steps
