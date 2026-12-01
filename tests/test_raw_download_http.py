"""Complete portable Raw Data downloads through real, session-scoped HTTP."""
from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.parse
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
from gradio_client import Client
import pytest

import agent_trajviz as tv
from agent_trajviz.library import SessionLibrary
from agent_trajviz.insight.ui import raw_tab, upload
from agent_trajviz.insight.ui.shared import record_latest_run
from test_library_ui import make_sources, _open, _search
from test_tasks_workflow_http import _function, _load, _download


def _staged(app, client, name="prepare_trajectory_download", *, html=False):
    fn = _function(app, name)
    endpoint = app.local_url.rstrip("/") + "/gradio_api/call/" + fn.api_name
    assert all(isinstance(component, gr.State) for component in fn.inputs)
    payload = json.dumps({"data": [None for _ in fn.inputs], "session_hash": client.session_hash}).encode()
    with urllib.request.urlopen(urllib.request.Request(endpoint, payload, {"Content-Type": "application/json"}), timeout=30) as response:
        assert json.load(response)["event_id"]
    with urllib.request.urlopen(endpoint + "/" + client.session_hash, timeout=30) as response:
        lines = response.read().decode().splitlines()
    assert "event: complete" in lines
    [update] = json.loads(next(line.removeprefix("data: ") for line in lines if line.startswith("data: ")))
    value = update.get("value")
    if not value:
        return update, None, None
    url = value.get("url") or app.local_url.rstrip("/") + "/gradio_api/file=" + urllib.parse.quote(value["path"], safe="/")
    if url.startswith("/"):
        url = app.local_url.rstrip("/") + url
    with urllib.request.urlopen(url, timeout=30) as response:
        body = response.read()
    return update, url, body.decode() if html else json.loads(body)


def _missing(url):
    with pytest.raises(urllib.error.HTTPError) as missing:
        urllib.request.urlopen(url, timeout=30)
    assert missing.value.code in (403, 404)


@pytest.fixture(scope="module")
def raw_dashboard(tmp_path_factory):
    from agent_trajviz.insight import insight

    directory = tmp_path_factory.mktemp("raw-complete-download")
    sources = make_sources(directory / "selected")
    document = json.loads(sources[0].read_text(encoding="utf-8"))
    document["raw"] = {"recorded_payload": "PRESERVED-SOURCE-中文 " * 45_000}
    sources[0].write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    library = SessionLibrary(directory / "catalog.sqlite", create=True)
    library.add_root(sources[0].parent, index_text=True)
    assert library.refresh()["counts"]["ready"] == 2
    with (patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}),
          patch.object(insight, "load_env_files")):
        app = insight.build_ui(library_path=str(library.path))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True,
                   quiet=True, inbrowser=False, share=False)
        try:
            yield SimpleNamespace(app=app, sources=sources, library=library, preserved=document["raw"]["recorded_payload"])
        finally:
            app.close()


def test_library_download_is_complete_when_raw_preview_is_bounded(raw_dashboard):
    setup = raw_dashboard
    client = Client(setup.app.local_url, verbose=False)
    opened = _open(setup.app, client, _search(setup.app, client, "LATE-HIT"))
    preview = json.loads(opened["Trajectory JSON preview"])
    assert preview["preview_only"] is True and "Download complete trajectory JSON" in preview["note"]
    assert len(preview["preview"]) < len(setup.preserved)
    update, _url, document = _staged(setup.app, client)
    assert update["interactive"] and document["type"] == "agent-trajviz-trajectory"
    restored = tv.Trajectory.from_dict(document)
    assert len(restored.steps) == 2105
    assert restored.metrics["tokens"]["total"] == 21030
    assert restored.metrics["tokens"]["cache_read"] == 12618
    assert "LATE-HIT" in restored.steps[2104]["text_preview"]
    assert document["raw"]["recorded_payload"] == setup.preserved
    assert document == setup.library.open(setup.library.search("LATE-HIT")["items"][0]["entry_id"]).to_dict(include_raw=True)
    callbacks = [fn for fn in setup.app.fns.values() if fn.fn is raw_tab.prepare_trajectory_download]
    assert {setup.app.fns[fn.trigger_after].fn.__name__ for fn in callbacks} == {
        "_do_load", "open_library_entry", "open_trial_baseline", "open_trial_candidate",
        "open_verified_analysis_bundle",
    }
    assert len(callbacks) == 5


def test_upload_export_replacement_and_session_cleanup_keep_other_exports(raw_dashboard):
    setup = raw_dashboard
    a, b = Client(setup.app.local_url, verbose=False), Client(setup.app.local_url, verbose=False)
    _open(setup.app, a, _search(setup.app, a, "LATE-HIT"))
    _first, first_url, first = _staged(setup.app, a)
    _tasks_button, tasks_url, tasks = _download(setup.app, a)
    _html_button, html_url, html = _staged(setup.app, a, "prepare_html_export", html=True)
    _load(setup.app, b, setup.sources[1])
    _other, other_url, other = _staged(setup.app, b)
    assert len(first["steps"]) == 2105 and len(other["steps"]) == 2 and first_url != other_url
    assert tv.Trajectory.from_dict(other).metrics["tokens"]["total"] == 7
    _replacement, next_url, repeated = _staged(setup.app, a)
    assert repeated == first and next_url != first_url
    _missing(first_url)
    with urllib.request.urlopen(tasks_url, timeout=30) as response:
        assert json.load(response) == tasks
    with urllib.request.urlopen(html_url, timeout=30) as response:
        assert response.read().decode() == html
    # The same existing callback is bound to browser unload; verify its file
    # ownership through the actual served URLs rather than a cache-path mock.
    upload.cleanup_session_export(SimpleNamespace(session_hash=a.session_hash))
    for removed in (next_url, tasks_url, html_url):
        _missing(removed)
    with urllib.request.urlopen(other_url, timeout=30) as response:
        assert json.load(response) == other
    assert any(fn.fn is upload.cleanup_session_export and any(target[1] == "unload" for target in fn.targets)
               for fn in setup.app.fns.values())


def test_failed_library_load_and_upload_reset_clear_complete_download(raw_dashboard):
    setup = raw_dashboard
    client = Client(setup.app.local_url, verbose=False)
    selected = _search(setup.app, client, "LATE-HIT")
    _open(setup.app, client, selected)
    _button, old_url, _document = _staged(setup.app, client)
    before = setup.sources[0].read_bytes()
    try:
        setup.sources[0].write_bytes(before + b"\n")
        failed = _open(setup.app, client, selected)
        assert failed["raw-trajectory-export"]["value"] is None
        update, url, document = _staged(setup.app, client)
        assert not update["interactive"] and url is document is None
        _missing(old_url)
    finally:
        setup.sources[0].write_bytes(before)
        setup.library.refresh()
    _load(setup.app, client, setup.sources[1])
    _button, upload_url, _document = _staged(setup.app, client)
    reset = _load(setup.app, client, None)
    assert reset["raw-trajectory-export"]["value"] is None
    update, url, document = _staged(setup.app, client)
    assert not update["interactive"] and url is document is None
    _missing(upload_url)


def test_superseded_export_cannot_rearm_the_previous_snapshot(tmp_path, monkeypatch):
    request = SimpleNamespace(session_hash="raw-superseded-test")
    first = tv.Trajectory.from_steps([{"role": "user", "text_preview": "first"}])
    second = tv.Trajectory.from_steps([{"role": "user", "text_preview": "second"}])
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "gradio-cache"))
    original = raw_tab.stage_gradio_download

    def supersede(*args, **kwargs):
        update = original(*args, **kwargs)
        record_latest_run(request.session_hash, second)
        return update

    record_latest_run(request.session_hash, first)
    try:
        with patch.object(raw_tab, "stage_gradio_download", supersede):
            assert raw_tab.prepare_trajectory_download(first, request=request) == gr.skip()
        assert (request.session_hash, "trajectory") not in upload._last_temp_export_dirs
    finally:
        upload.cleanup_session_export(request)
