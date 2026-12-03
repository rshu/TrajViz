"""Explicit masked replay download and snapshot ownership on the served dashboard."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
import urllib.parse
import urllib.request
from unittest.mock import patch

import gradio as gr
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.ui import raw_tab, upload
from agent_trajviz.insight.ui.shared import record_latest_run
from test_masked_replay import controlled
from test_raw_download_http import _missing, _staged
from test_tasks_workflow_http import _function, _load, tasks_dashboard as tasks_dashboard


def _masked(app, client):
    callback = _function(app, "prepare_masked_replay_download")
    assert [type(component) for component in callback.inputs] == [gr.State]
    endpoint = app.local_url.rstrip("/") + "/gradio_api/call/" + callback.api_name
    data = json.dumps({"data": [None], "session_hash": client.session_hash}).encode()
    request = urllib.request.Request(endpoint, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=30) as response:
        assert json.load(response)["event_id"]
    with urllib.request.urlopen(endpoint + "/" + client.session_hash, timeout=30) as response:
        lines = response.read().decode().splitlines()
    assert "event: complete" in lines
    complete = lines.index("event: complete")
    update, status = json.loads(next(line.removeprefix("data: ") for line in lines[complete + 1:] if line.startswith("data: ")))
    value = update.get("value")
    if not value:
        return update, status, None, None
    url = value.get("url") or "/gradio_api/file=" + urllib.parse.quote(value["path"], safe="/")
    if url.startswith("/"):
        url = app.local_url.rstrip("/") + url
    with urllib.request.urlopen(url, timeout=30) as response:
        return update, status, url, response.read()


def _cleanup(app, client):
    # Drive the load-success callback's real Gradio state and request contract.
    callback = _function(app, "clear_raw_downloads_after_load")
    request = gr.Request(session_hash=client.session_hash)
    asyncio.run(app.process_api(callback, [None], state=app.state_holder[client.session_hash],
                                request=request, session_hash=client.session_hash))


def test_masked_download_is_lazy_isolated_and_reloads_via_primary_upload(tasks_dashboard, tmp_path):
    run = controlled()
    original = tmp_path / "original.json"
    original.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    app = tasks_dashboard
    browser = Client(app.local_url, verbose=False)
    separate = Client(app.local_url, verbose=False)
    empty, _, url, body = _masked(app, separate)
    assert not empty["interactive"] and url is body is None

    with patch.object(raw_tab, "prepare_masked_replay", side_effect=AssertionError("eager masking")):
        load = _load(app, browser, original)
        assert load["masked-replay-export"]["value"] is None
    _full, full_url, full_run = _staged(app, browser)
    assert "RAW PRIVATE STATE" in json.dumps(full_run)
    final, status, url, body = _masked(app, browser)
    assert final["interactive"] and "Review it before sharing." in status
    assert 'data-tv-i18n="Masked replay is ready. Review it before sharing."' in status
    assert translate("Masked replay is ready. Review it before sharing.", "zh-CN") == "脱敏回放已就绪，请在分享前检查。"
    assert body is not None and b"RAW PRIVATE STATE" not in body and b"[REDACTED]" in body
    portable = tmp_path / "prepared.json"
    portable.write_bytes(body)
    _load(app, separate, portable)
    imported = tv.load(portable)
    assert imported.metrics["tokens"]["total"] == 27
    assert imported.format_label == "Masked replay"
    assert len(imported.steps) == 3
    _button, _, separate_url, separate_body = _masked(app, separate)
    assert separate_url != url and separate_body

    _, _, second_url, second_body = _masked(app, browser)
    assert second_body == body and second_url != url
    _missing(url)
    with urllib.request.urlopen(full_url, timeout=30) as response:
        assert json.load(response) == full_run
    reset = _load(app, browser, None)
    assert reset["masked-replay-export"]["value"] is None
    _cleanup(app, browser)
    _missing(second_url)
    with urllib.request.urlopen(separate_url, timeout=30) as response:
        assert response.read() == separate_body


def test_masked_export_aborts_a_superseded_browser_without_stale_file(tmp_path, monkeypatch):
    first = controlled()
    second = tv.Trajectory.from_steps([{"role": "user", "parts": [{"type": "text", "text": "replacement"}]}])
    request = SimpleNamespace(session_hash="masked-replay-superseded")
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio-cache"))
    real_stage = raw_tab.stage_gradio_download

    def replace_after_stage(*args, **kwargs):
        update = real_stage(*args, **kwargs)
        record_latest_run(request.session_hash, second)
        return update

    record_latest_run(request.session_hash, first)
    try:
        with patch.object(raw_tab, "stage_gradio_download", replace_after_stage):
            assert raw_tab.prepare_masked_replay_download(first, request) == (gr.skip(), gr.skip())
        assert (request.session_hash, "masked_replay") not in upload._last_temp_export_dirs
    finally:
        upload.cleanup_session_export(request)
