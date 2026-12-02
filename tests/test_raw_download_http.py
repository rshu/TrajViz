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
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz.library import SessionLibrary
from agent_trajviz.insight.ui import raw_tab, upload
from agent_trajviz.insight.ui.shared import record_latest_run
from test_analysis_bundle_ui import _upload
from test_import_report_ui import _member
from test_library_ui import make_sources, _open, _search, _value
from test_tasks_workflow_http import _function, _key, _load, _download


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
    complete = lines.index("event: complete")
    [update] = json.loads(next(line.removeprefix("data: ") for line in lines[complete + 1:] if line.startswith("data: ")))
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


def _queue_event(app, client, name, values=None):
    """Call a UI-only event through the browser's real queue and SSE transport."""
    callback = _function(app, name)
    fn_index = next(index for index, fn in app.fns.items() if fn is callback)
    values = values or {}
    inputs = [None if isinstance(component, gr.State) else values.get(_key(component, i), component.value)
              for i, component in enumerate(callback.inputs)]
    base = app.local_url.rstrip("/") + "/gradio_api/queue/"
    response = httpx.post(base + "join", json={
        "data": inputs, "event_data": None, "fn_index": fn_index, "trigger_id": None,
        "session_hash": client.session_hash,
    }, timeout=60)
    response.raise_for_status()
    event_id = response.json()["event_id"]
    with httpx.stream("GET", base + "data", params={"session_hash": client.session_hash}, timeout=60) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if not line.startswith("data: "):
                continue
            message = json.loads(line[6:])
            if message.get("event_id") == event_id and message.get("msg") == "process_completed":
                assert message["success"], message.get("output")
                return {_key(component, i): value for i, (component, value) in enumerate(
                    zip(callback.outputs, message["output"]["data"], strict=True))}
    raise AssertionError("The served Raw Data callback did not acknowledge completion")


def _assert_unprepared_and_available(loaded, client):
    for kind, prefix in (("trajectory", "raw-trajectory"), ("import_report", "raw-import-report")):
        assert loaded[f"{prefix}-export"]["value"] is None
        assert not loaded[f"{prefix}-export"]["interactive"]
        assert loaded[f"{prefix}-prepare"]["interactive"]
        assert (client.session_hash, kind) not in upload._last_temp_export_dirs


@pytest.fixture(scope="module")
def raw_dashboard(tmp_path_factory):
    from agent_trajviz.insight import insight

    directory = tmp_path_factory.mktemp("raw-complete-download")
    sources = make_sources(directory / "selected")
    document = json.loads(sources[0].read_text(encoding="utf-8"))
    document["raw"] = {"recorded_payload": "PRESERVED-SOURCE-中文 " * 45_000}
    document["import_report"]["members"] = [
        _member(f"source-member-{position:03}.jsonl", status="included" if position % 2 == 0 else "skipped")
        for position in range(203)
    ]
    document["import_report"]["members"][-1]["name"] = "source-member-202.jsonl <literal> 原文"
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
    searched = _search(setup.app, client, "LATE-HIT")
    opened = _queue_event(setup.app, client, "open_library_entry", {
        "Catalog entry": _value(searched["Catalog entry"]),
        "Matching step": _value(searched["Matching step"]),
    })
    _assert_unprepared_and_available(opened, client)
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
    for fn, elem_id in (
        (raw_tab.prepare_trajectory_download, "raw-trajectory-prepare"),
        (raw_tab.prepare_import_report_download, "raw-import-report-prepare"),
    ):
        [callback] = [bound for bound in setup.app.fns.values() if bound.fn is fn]
        assert callback.trigger_after is None
        [(target, action)] = callback.targets
        assert action == "click" and setup.app.blocks[target].elem_id == elem_id
    cleanup = [callback for callback in setup.app.fns.values() if callback.fn is raw_tab.clear_raw_downloads_after_load]
    assert {setup.app.fns[callback.trigger_after].fn.__name__ for callback in cleanup} == {
        "_do_load", "open_library_entry", "open_trial_baseline", "open_trial_candidate",
        "open_verified_analysis_bundle",
    }


def test_source_member_pages_and_complete_report_download_use_real_http(raw_dashboard):
    setup = raw_dashboard
    app = setup.app
    a, b = [Client(app.local_url, verbose=False) for _ in range(2)]

    def load(client):
        return _queue_event(app, client, "_do_load", {
            "Trajectory (.json / .jsonl / .zstd / .zip)": _upload(client, setup.sources[0]),
            "Format": "", "Captured session": None,
        })

    first = load(a)
    _assert_unprepared_and_available(first, a)
    assert first["import-report-page"]["value"] == 1 and first["import-report-page"]["maximum"] == 3
    assert first["import-report-next"]["interactive"] and not first["import-report-prev"]["interactive"]
    assert "Showing members 1–100 of 203" in first["import-report-details"]
    assert "source-member-099.jsonl" in first["import-report-details"]
    assert "source-member-100.jsonl" not in first["import-report-details"]
    compact = json.loads(first["import-report-json"])
    assert compact["preview_only"] is True and len(json.loads(compact["preview"])["members"]) < 203

    middle = _queue_event(app, a, "next_import_members")
    assert middle["import-report-page"]["value"] == 2
    assert middle["import-report-prev"]["interactive"] and middle["import-report-next"]["interactive"]
    assert "Showing members 101–200 of 203" in middle["import-report-details"]
    assert "source-member-100.jsonl" in middle["import-report-details"] and "source-member-199.jsonl" in middle["import-report-details"]
    assert "source-member-099.jsonl" not in middle["import-report-details"]
    last = _queue_event(app, a, "go_to_import_member_page", {"import-report-page": 3})
    assert last["import-report-page"]["value"] == 3
    assert last["import-report-prev"]["interactive"] and not last["import-report-next"]["interactive"]
    members = last["import-report-details"]
    assert "Showing members 201–203 of 203" in members
    assert "source-member-199.jsonl" not in members
    assert "source-member-202.jsonl &lt;literal&gt; 原文" in members
    returned = _queue_event(app, a, "previous_import_members")
    assert returned["import-report-details"] == middle["import-report-details"]

    other = load(b)
    assert other["import-report-details"] == first["import-report-details"]
    assert "source-member-202.jsonl" not in other["import-report-details"]
    assert not any((a.session_hash, kind) in upload._last_temp_export_dirs for kind in ("trajectory", "import_report"))

    report_button, report_url, report = _staged(app, a, "prepare_import_report_download")
    assert report_button["interactive"] and report_url
    assert report == tv.load(setup.sources[0]).import_report
    assert len(report["members"]) == 203 and report["record_counts"]["normalized"] == 2105
    assert report["members"][-1]["name"] == "source-member-202.jsonl <literal> 原文"
    _button, _url, trajectory = _staged(app, a)
    assert trajectory["import_report"] == report
    assert tv.Trajectory.from_dict(trajectory).import_report == report


def test_upload_export_replacement_and_session_cleanup_keep_other_exports(raw_dashboard):
    setup = raw_dashboard
    a, b = Client(setup.app.local_url, verbose=False), Client(setup.app.local_url, verbose=False)
    _open(setup.app, a, _search(setup.app, a, "LATE-HIT"))
    _first, first_url, first = _staged(setup.app, a)
    _report_button, report_url, report = _staged(setup.app, a, "prepare_import_report_download")
    _tasks_button, tasks_url, tasks = _download(setup.app, a)
    _html_button, html_url, html = _staged(setup.app, a, "prepare_html_export", html=True)
    _load(setup.app, b, setup.sources[1])
    _other, other_url, other = _staged(setup.app, b)
    _other_report_button, other_report_url, other_report = _staged(setup.app, b, "prepare_import_report_download")
    assert len(first["steps"]) == 2105 and len(other["steps"]) == 2 and first_url != other_url
    assert report == first["import_report"] and other_report == other["import_report"] and report_url != other_report_url
    assert tv.Trajectory.from_dict(other).metrics["tokens"]["total"] == 7
    _replacement, next_url, repeated = _staged(setup.app, a)
    assert repeated == first and next_url != first_url
    _missing(first_url)
    # A late cleanup from the same load must leave the freshly prepared files.
    _queue_event(setup.app, a, "clear_raw_downloads_after_load")
    with urllib.request.urlopen(next_url, timeout=30) as response:
        assert json.load(response) == first
    with urllib.request.urlopen(report_url, timeout=30) as response:
        assert json.load(response) == report
    with urllib.request.urlopen(tasks_url, timeout=30) as response:
        assert json.load(response) == tasks
    with urllib.request.urlopen(html_url, timeout=30) as response:
        assert response.read().decode() == html
    # The same existing callback is bound to browser unload; verify its file
    # ownership through the actual served URLs rather than a cache-path mock.
    upload.cleanup_session_export(SimpleNamespace(session_hash=a.session_hash))
    for removed in (next_url, report_url, tasks_url, html_url):
        _missing(removed)
    with urllib.request.urlopen(other_url, timeout=30) as response:
        assert json.load(response) == other
    with urllib.request.urlopen(other_report_url, timeout=30) as response:
        assert json.load(response) == other_report
    assert any(fn.fn is upload.cleanup_session_export and any(target[1] == "unload" for target in fn.targets)
               for fn in setup.app.fns.values())


def test_failed_library_load_and_upload_reset_clear_complete_download(raw_dashboard):
    setup = raw_dashboard
    client = Client(setup.app.local_url, verbose=False)
    selected = _search(setup.app, client, "LATE-HIT")
    _open(setup.app, client, selected)
    _button, old_url, _document = _staged(setup.app, client)
    _button, old_report_url, _document = _staged(setup.app, client, "prepare_import_report_download")
    before = setup.sources[0].read_bytes()
    try:
        setup.sources[0].write_bytes(before + b"\n")
        failed = _open(setup.app, client, selected)
        assert failed["raw-trajectory-export"]["value"] is None
        assert failed["raw-import-report-export"]["value"] is None
        _queue_event(setup.app, client, "clear_raw_downloads_after_load")
        _missing(old_url)
        _missing(old_report_url)
        update, url, document = _staged(setup.app, client)
        assert not update["interactive"] and url is document is None
    finally:
        setup.sources[0].write_bytes(before)
        setup.library.refresh()
    _load(setup.app, client, setup.sources[1])
    _button, upload_url, _document = _staged(setup.app, client)
    _button, upload_report_url, _document = _staged(setup.app, client, "prepare_import_report_download")
    reset = _load(setup.app, client, None)
    assert reset["raw-trajectory-export"]["value"] is None
    assert reset["raw-import-report-export"]["value"] is None
    _queue_event(setup.app, client, "clear_raw_downloads_after_load")
    _missing(upload_url)
    _missing(upload_report_url)
    update, url, document = _staged(setup.app, client)
    assert not update["interactive"] and url is document is None


@pytest.mark.parametrize(("prepare", "kind"), [
    (raw_tab.prepare_trajectory_download, "trajectory"),
    (raw_tab.prepare_import_report_download, "import_report"),
])
def test_superseded_export_cannot_rearm_the_previous_snapshot(tmp_path, monkeypatch, prepare, kind):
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
            assert prepare(first, request=request) == gr.skip()
        assert (request.session_hash, kind) not in upload._last_temp_export_dirs
    finally:
        upload.cleanup_session_export(request)
