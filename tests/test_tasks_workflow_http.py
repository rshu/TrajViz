"""The Tasks load/download workflow through a served, isolated dashboard."""

from __future__ import annotations

import asyncio
import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from unittest.mock import patch

import gradio as gr
import pytest
from gradio_client import Client, handle_file

import agent_trajviz as tv
from test_task_evidence_e2e import build_mixed_codex_session


def _function(app, name):
    matches = [fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == name]
    # The same post-load handler can be wired to upload and catalog events.
    # Require an identical callable and component contract before choosing its
    # canonical endpoint; distinct functions sharing a name remain an error.
    assert matches, name
    assert len({(id(fn.fn), tuple(component._id for component in fn.inputs),
                 tuple(component._id for component in fn.outputs)) for fn in matches}) == 1, name
    return matches[0]


def _key(component, index):
    return getattr(component, "elem_id", None) or getattr(component, "label", None) or f"{type(component).__name__}_{index}"


def _call(app, client, name, values=None):
    fn = _function(app, name)
    values = values or {}
    inputs = [component for component in fn.inputs if not component.skip_api]
    arguments = [next((values[key] for key in (_key(component, i), getattr(component, "label", None)) if key in values),
                      component.value) for i, component in enumerate(inputs)]
    result = client.predict(*arguments, api_name="/" + fn.api_name)
    outputs = [component for component in fn.outputs if not component.skip_api]
    results = [] if not outputs else [result] if len(outputs) == 1 else list(result)
    assert len(results) == len(outputs)
    return {_key(component, i): value for i, (component, value) in enumerate(zip(outputs, results, strict=True))}


def _load(app, client, path):
    return _call(app, client, "_do_load", {
        "Trajectory (.json / .jsonl / .zstd / .zip)": handle_file(str(path)) if path else None,
        "Format": "", "Captured session": None,
    })


def _download(app, client):
    """Call the published load-success handler and read its real file URL."""
    fn = _function(app, "prepare_tasks_download")
    endpoint = app.local_url.rstrip("/") + "/gradio_api/call/" + fn.api_name
    assert all(isinstance(component, gr.State) for component in fn.inputs)
    # Gradio 6.14 validates arity before replacing State placeholders with the
    # server-side session values. Never serialize the trajectory into this call.
    payload = json.dumps({"data": [None for _ in fn.inputs], "session_hash": client.session_hash}).encode()
    with urllib.request.urlopen(urllib.request.Request(endpoint, payload, {"Content-Type": "application/json"}), timeout=30) as response:
        event_id = json.load(response)["event_id"]
    # Gradio6.14 associates call streams with sessions; newer releases also
    # accept event ids. Prefer the established session path used by our tests.
    del event_id
    with urllib.request.urlopen(endpoint + "/" + client.session_hash, timeout=30) as response:
        lines = response.read().decode().splitlines()
    completion = lines.index("event: complete")
    payload = lines[completion + 1]
    assert payload.startswith("data: ")
    [update] = json.loads(payload.removeprefix("data: "))
    value = update.get("value")
    if not value:
        return update, None, None
    assert isinstance(value, dict) and value.get("path")
    url = value.get("url") or app.local_url.rstrip("/") + "/gradio_api/file=" + urllib.parse.quote(value["path"], safe="/")
    if url.startswith("/"):
        url = app.local_url.rstrip("/") + url
    with urllib.request.urlopen(url, timeout=30) as response:
        report = json.load(response)
    return update, url, report


@pytest.fixture(scope="module")
def tasks_dashboard():
    from agent_trajviz.insight import insight

    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "",
                                 "ANALYZE_BASE_URL": "", "ANALYZE_MODEL": ""}), patch.object(insight, "load_env_files"):
        app = insight.build_ui()
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        try:
            # These tests check the live API. Gradio's extra HTML readiness probe
            # can time out on a busy runner after the API is already serving.
            app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True,
                       quiet=True, inbrowser=False, share=False, _frontend=False)
            yield app
        finally:
            app.close()


def test_load_and_download_task_evidence_over_real_http(tasks_dashboard, tmp_path):
    path, expected = build_mixed_codex_session(tmp_path / "loaded")
    # A browser file picker uploads one file. Package the already-loaded native
    # family as a canonical snapshot so the delayed child remains in the input.
    portable = path.parent / "whole-session.json"
    portable.write_text(json.dumps(tv.load(path).to_dict(include_raw=True)), encoding="utf-8")
    client = Client(tasks_dashboard.local_url, verbose=False)
    result = _load(tasks_dashboard, client, portable)
    shown = result["session-tasks-report"]
    assert "MIXED-REQUEST-1" in shown and "MIXED-REQUEST-5" in shown
    assert "35,153" in shown and "16,612" in shown
    assert "src/cache_v2.py" in shown and "tests/test_cache.py" in shown
    assert "pytest tests/test_review.py -q" in shown
    assert "data-tv-i18n-en" in shown and "data-tv-i18n-zh" in shown
    assert not expected["marker"].exists()
    update, url, exported = _download(tasks_dashboard, client)
    assert update["interactive"] and url
    assert exported == tv.load(path).view("session_tasks").to_dict()
    assert len(exported["data"]["tasks"]) == 5
    assert all(task["evidence"]["outcome"]["official_result"]["status"] == "not_recorded"
               for task in exported["data"]["tasks"])
    assert not expected["marker"].exists()


def test_native_file_upload_reports_only_the_steps_in_the_selected_file(tasks_dashboard, tmp_path):
    path, expected = build_mixed_codex_session(tmp_path / "native")
    client = Client(tasks_dashboard.local_url, verbose=False)
    _load(tasks_dashboard, client, path)
    _update, _url, exported = _download(tasks_dashboard, client)
    report = exported["data"]
    # The sidecar is not included in an individual native-file browser upload.
    assert len(report["tasks"]) == 5
    assert report["usage"]["tokens"] == sum(expected["tokens"]) - 17
    assert report["usage"]["cached_input"] == sum(expected["cached_input"]) - 5
    assert all("test_review" not in row["command"] for task in report["tasks"] for row in task["evidence"]["tests"])
    assert not expected["marker"].exists()


def test_task_sessions_and_private_downloads_clear_without_cross_session_leakage(tasks_dashboard, tmp_path):
    first, _ = build_mixed_codex_session(tmp_path / "first", marker="ALPHA")
    second, _ = build_mixed_codex_session(tmp_path / "second", marker="BETA")
    a, b = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    _load(tasks_dashboard, a, first)
    _update_a, first_url, _first_report = _download(tasks_dashboard, a)
    result_b = _load(tasks_dashboard, b, second)
    assert "BETA-REQUEST-1" in result_b["session-tasks-report"]
    assert "ALPHA-REQUEST" not in result_b["session-tasks-report"]
    _update_b, second_url, second_report = _download(tasks_dashboard, b)
    assert first_url != second_url
    _update_a, first_url, first_report = _download(tasks_dashboard, a)
    assert first_report["data"]["tasks"][0]["prompt"].startswith("ALPHA-REQUEST")
    assert second_report["data"]["tasks"][0]["prompt"].startswith("BETA-REQUEST")
    cleared = _load(tasks_dashboard, a, None)
    assert "ALPHA-REQUEST" not in cleared["session-tasks-report"]
    update, url, report = _download(tasks_dashboard, a)
    assert not update["interactive"] and url is None and report is None
    with pytest.raises(urllib.error.HTTPError) as missing:
        urllib.request.urlopen(first_url, timeout=30)
    assert missing.value.code in (403, 404)
    with urllib.request.urlopen(second_url, timeout=30) as response:
        assert json.load(response) == second_report
    assert _download(tasks_dashboard, b)[2] == second_report
    broken = tmp_path / "broken.json"
    broken.write_text("{broken", encoding="utf-8")
    failed = _load(tasks_dashboard, b, broken)
    assert "BETA-REQUEST" not in failed["session-tasks-report"]
    update, url, report = _download(tasks_dashboard, b)
    assert not update["interactive"] and url is None and report is None


def test_both_language_options_preserve_task_evidence_and_download(tasks_dashboard, tmp_path):
    path, _ = build_mixed_codex_session(tmp_path / "language", marker="LITERAL")
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, path)
    body = loaded["session-tasks-report"]
    _initial, _url, original = _download(tasks_dashboard, client)
    changes = [fn for fn in tasks_dashboard.fns.values()
               if getattr(fn.fn, "__name__", "") == "change"
               and any(getattr(component, "elem_id", None) == "tv-language-selector" for component in fn.inputs)]
    assert len(changes) == 1
    change = changes[0]
    task_tab = next(
        component for component in tasks_dashboard.blocks.values()
        if isinstance(component, gr.Tab) and component.elem_id == "session-tasks"
    )
    groups = [
        component for component in tasks_dashboard.blocks.values()
        if isinstance(component, gr.Tabs) and task_tab in component.children
    ]
    assert len(groups) == 1
    assert "tv-local-tab-captions" in groups[0].elem_classes
    assert task_tab.label == "Tasks"
    assert task_tab not in change.outputs
    assert all(getattr(component, "elem_id", None) != "session-tasks-report" for component in change.outputs)
    download_output = next(
        index for index, component in enumerate(change.outputs)
        if getattr(component, "elem_id", None) == "session-tasks-export"
    )
    for language, label in (("zh-CN", "下载任务证据 JSON"), ("en", "Download task evidence JSON")):
        updates = asyncio.run(tasks_dashboard.process_api(
            change, [language], state=tasks_dashboard.state_holder[client.session_hash],
            request=gr.Request(session_hash=client.session_hash), session_hash=client.session_hash))["data"]
        assert updates[download_output]["label"] == label
        _button, _url, downloaded = _download(tasks_dashboard, client)
        assert downloaded == original
    assert "LITERAL-REQUEST-1: Repair request coalescing" in body
    assert "pytest tests/test_docs_integration.py -q" in body


@pytest.mark.parametrize("number,steps,tokens", [(1, 204, 13286804), (2, 104, 7084932)])
def test_real_opencode_task_download(number, steps, tokens, tasks_dashboard):
    value = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not value:
        pytest.skip(f"Set TRAJVIZ_TASKS_OPENCODE_RUN_{number} for the real-session HTTP replay")
    client = Client(tasks_dashboard.local_url, verbose=False)
    shown = _load(tasks_dashboard, client, Path(value))["session-tasks-report"]
    assert "Wrap-up checkpoint" in shown
    _update, _url, report = _download(tasks_dashboard, client)
    assert len(tv.load(value).steps) == steps
    assert report["data"]["usage"]["tokens"] == tokens
    assert len(report["data"]["tasks"]) == 2
