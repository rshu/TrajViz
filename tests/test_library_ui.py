"""Catalog search opens verified runs through the real dashboard load path."""

from __future__ import annotations

import html
import json
import os
import re
import socket
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from gradio_client import Client
from gradio_client.exceptions import AppError
import pytest

import agent_trajviz as tv
from agent_trajviz.library import SessionLibrary
from test_tasks_workflow_http import _call, _download


def make_sources(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for position in range(2105):
        user = position in {0, 1055}
        text = f"Recorded operation {position}."
        if user:
            text = "Request alpha: implement CSV ingestion." if position == 0 else "Request beta: validate cache behavior."
        if position == 2104:
            text = 'LATE-HIT 中文检索 <img src="https://example.invalid/pixel" onerror="steal()"> OR 1=1'
        rows.append({"role": "user" if user else "assistant", "parts": [{"type": "text", "text": text}],
                     "session_id": "shared-native-id", "model_id": "recorded-model", "provider_id": "recorded-provider",
                     "tokens": {} if user else {"total": 10, "input": 8, "output": 2, "cache_read": 6}})
    run = tv.Trajectory.from_steps(rows, format="opencode")
    first = directory / "long.json"
    first.write_text(json.dumps(run.to_dict(), ensure_ascii=False), encoding="utf-8")
    second = directory / "other.json"
    second.write_text(json.dumps(tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "SECOND-ONLY separate work"}]},
        {"role": "assistant", "parts": [{"type": "text", "text": "Recorded independent reply"}], "tokens": {"total": 7}},
    ], format="opencode").to_dict()), encoding="utf-8")
    return first, second


@pytest.fixture(scope="module")
def library_dashboard(tmp_path_factory):
    from agent_trajviz.insight import insight

    directory = tmp_path_factory.mktemp("library-dashboard")
    sources = make_sources(directory / "selected")
    db = directory / "catalog.sqlite"
    library = SessionLibrary(db, create=True)
    library.add_root(directory / "selected", index_text=True, label="Controlled examples")
    report = library.refresh()
    assert report["counts"]["ready"] == 2, report
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}), patch.object(insight, "load_env_files"):
        app = insight.build_ui(library_path=str(db))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True,
                   quiet=True, inbrowser=False, share=False)
        try:
            yield SimpleNamespace(app=app, library=library, db=db, sources=sources)
        finally:
            app.close()


def _search(app, client, query):
    return _call(app, client, "search_library", {"Search indexed messages": query})


def _value(update):
    return update.get("value") if isinstance(update, dict) else update


def _open(app, client, searched):
    return _call(app, client, "open_library_entry", {
        "Catalog entry": _value(searched["Catalog entry"]),
        "Matching step": _value(searched["Matching step"]),
    })


def _workflow_state(response):
    match = re.search(r"data-wf-navigation='([^']+)'", response["wf-detail-store"])
    assert match is not None
    return json.loads(html.unescape(match.group(1)))


def test_catalog_hit_after_render_window_opens_full_usage_and_exact_inert_evidence(library_dashboard):
    setup = library_dashboard
    client = Client(setup.app.local_url, verbose=False)
    searched = _search(setup.app, client, "中文检索")
    table = searched["library-results"]
    assert "1 matching sessions" in table and "&lt;img" in table
    assert '<img src="https://example.invalid' not in table
    opened = _open(setup.app, client, searched)
    detail = opened["library-hit-detail"]
    assert "step position 2104" in detail and "href='#tv-position-2104'" in detail
    assert "&lt;img" in detail and "#tv-step-2104" not in detail
    assert "21,030" in opened["session-tasks-report"]
    assert "Session totals, task usage, and Workflow navigation" in json.dumps(opened)
    initial = _workflow_state(opened)
    assert initial["selected_position"] == 1
    destination = int(re.search(r"href='#tv-position-(\d+)'", detail).group(1))
    jumped = _call(setup.app, client, "navigate", {
        "wf-navigation-request": json.dumps({
            "epoch": initial["epoch"], "kind": "position", "value": destination, "request_id": 1,
        }),
    })
    assert _workflow_state(jumped)["selected_position"] == 2104
    assert "LATE-HIT" in jumped["wf-detail-panel"]
    assert "data-b64" not in json.dumps(jumped)
    assert 0 < jumped["wf-window"].count("data-step-position=") <= 100
    _button, _url, tasks = _download(setup.app, client)
    assert tasks["data"]["usage"]["tokens"] == 21030
    assert len(tasks["data"]["tasks"]) == 2


def test_catalog_open_is_session_scoped_and_source_replacement_clears_previous_run(library_dashboard):
    setup = library_dashboard
    a, b = Client(setup.app.local_url, verbose=False), Client(setup.app.local_url, verbose=False)
    first = _search(setup.app, a, "LATE-HIT")
    second = _search(setup.app, b, "SECOND-ONLY")
    _open(setup.app, a, first)
    other = _open(setup.app, b, second)
    assert "SECOND-ONLY" in other["session-tasks-report"] and "LATE-HIT" not in other["session-tasks-report"]
    assert _download(setup.app, a)[2]["data"]["usage"]["tokens"] == 21030
    old = setup.sources[0].read_bytes()
    try:
        setup.sources[0].write_bytes(old + b"\n")
        failed = _open(setup.app, a, first)
        assert not failed["library-hit-detail"]
        assert "source revision changed" in failed["library-status"]
        assert _download(setup.app, a)[2] is None
        assert _download(setup.app, b)[2]["data"]["usage"]["tokens"] == 7
    finally:
        setup.sources[0].write_bytes(old)


def test_catalog_group_pins_reviewed_revision_and_cannot_open_unselected_id(library_dashboard):
    setup = library_dashboard
    client = Client(setup.app.local_url, verbose=False)
    searched = _search(setup.app, client, "SECOND-ONLY")
    selected = _value(searched["Catalog entry"])
    _call(setup.app, client, "add_library_group", {"Runs from this page": [selected]})
    saved = _call(setup.app, client, "save_library_group", {"Run group name": "Reviewed local pair"})
    assert "Saved pinned run group" in saved["library-status"]
    [manifest] = [item for item in setup.library.list_cohorts() if item["name"] == "Reviewed local pair"]
    cohort = setup.library.get_cohort(manifest["id"])
    assert cohort["members"][0]["entry_id"] == selected
    assert cohort["members"][0]["revision"] == setup.library.get(selected)["revision"]
    with pytest.raises(AppError, match="not in the list of choices"):
        _call(setup.app, client, "open_library_entry", {"Catalog entry": "/private/not-a-catalog-entry"})
    assert _download(setup.app, client)[2] is None


def test_catalog_pages_pin_exact_revisions_and_forget_keeps_sources(library_dashboard):
    setup = library_dashboard
    directory = setup.sources[0].parent.parent / "pagination"
    directory.mkdir()
    sources = []
    for number in range(54):
        source = directory / f"recording-{number:02d}.json"
        source.write_text(json.dumps(tv.Trajectory.from_steps([
            {"role": "user", "parts": [{"type": "text", "text": f"PAGING-SENTINEL-{number:02d}"}]},
            {"role": "assistant", "parts": [{"type": "text", "text": "A recorded answer."}]},
        ], format="opencode").to_dict()), encoding="utf-8")
        sources.append(source)
    setup.library.add_root(directory, label="Pagination validation", index_text=True)
    setup.library.refresh()
    client = Client(setup.app.local_url, verbose=False)
    inputs = {"Search indexed messages": "PAGING-SENTINEL", "Project filter": "Pagination validation"}
    first = _call(setup.app, client, "search_library", inputs)
    assert "54 matching sessions" in first["library-results"]
    first_id = _value(first["Catalog entry"])
    _call(setup.app, client, "add_library_group", {"Runs from this page": [first_id]})
    second = _call(setup.app, client, "next_library_page", inputs)
    assert "Page 2" in second["library-status"]
    second_id = _value(second["Catalog entry"])
    assert second_id != first_id
    _call(setup.app, client, "add_library_group", {"Runs from this page": [second_id]})
    saved = _call(setup.app, client, "save_library_group", {"Run group name": "Reviewed across pages"})
    assert "2 revisions" in saved["library-status"]
    [manifest] = [item for item in setup.library.list_cohorts() if item["name"] == "Reviewed across pages"]
    members = setup.library.get_cohort(manifest["id"])["members"]
    assert {item["entry_id"] for item in members} == {first_id, second_id}
    assert all(item["revision"] == setup.library.get(item["entry_id"])["revision"] for item in members)
    back = _call(setup.app, client, "previous_library_page", inputs)
    assert "Page 1" in back["library-status"] and _value(back["Catalog entry"]) == first_id
    forgotten = _call(setup.app, client, "forget_library_entry", {**inputs, "Catalog entry": first_id})
    assert "53 matching sessions" in forgotten["library-results"]
    assert "source file was kept" in forgotten["library-status"]
    assert all(source.exists() for source in sources)
    validation = setup.library.validate_cohort(manifest["id"])
    assert validation["available"] is False


def test_exposed_dashboard_does_not_create_any_library_controls_or_callbacks(tmp_path, monkeypatch):
    from agent_trajviz.insight import insight

    monkeypatch.setattr(insight, "load_env_files", lambda: None)
    app = insight.build_ui(allow_server_paths=False, library_path=str(tmp_path / "must-not-open.sqlite"))
    assert not any(getattr(component, "elem_id", "") in {"session-library-panel", "library-results"}
                   for component in app.blocks.values())
    assert not any("library" in getattr(fn.fn, "__name__", "") for fn in app.fns.values())
    assert not (tmp_path / "must-not-open.sqlite").exists()
