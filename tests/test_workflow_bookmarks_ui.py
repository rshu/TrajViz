"""Pin and reopen exact Workflow positions through the served dashboard."""
from __future__ import annotations

import json
from urllib.parse import urljoin

from gradio_client import Client
import httpx

import agent_trajviz as tv
from agent_trajviz.i18n import validate_catalog
from test_analysis_bundle_ui import _upload
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard
from test_workflow_playback import long_recording
from test_workflow_playback_ui import _intent


def _display(meta):
    return json.dumps({"epoch": meta["epoch"], "position": meta["selected_position"], "revision": meta["render_revision"]})


def _add(app, client, meta, title):
    return _session_review(app, client, "add_workflow_bookmark", {
        "workflow-bookmark-new-title": title,
        "workflow-bookmark-expectation": _display(meta),
    })


def test_bookmarks_persist_exact_late_positions_with_preview_apply_and_source_guards(tasks_dashboard, tmp_path):
    validate_catalog()
    app = tasks_dashboard
    first, other = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    source = long_recording()
    path = tmp_path / "source.json"
    path.write_text(json.dumps(source.to_dict(include_raw=True)), encoding="utf-8")
    _load(app, first, path)
    original_accounting = _download(app, first)[2]
    early, _ = _intent(app, first, "position", 3)
    late, _ = _intent(app, first, "position", 2104)
    stale = _add(app, first, early, "Stale")
    assert "selected step changed" in stale["workflow-bookmark-status"]
    added = _add(app, first, late, "Tail <script>literal</script> 原文")
    assert "Bookmark saved" in added["workflow-bookmark-status"]
    [(title, key)] = added["workflow-bookmark-chosen"]["choices"]
    assert title == "Tail <script>literal</script> 原文"
    assert added["workflow-bookmark-new-title"] == ""
    assert 'href="#tv-position-2104"' in added["workflow-bookmark-source"]
    assert "data-workflow-bookmark-epoch" in added["workflow-bookmark-source"]
    assert "<script>" not in added["workflow-bookmark-source"]
    renamed = _session_review(app, first, "rename_workflow_bookmark", {
        "workflow-bookmark-chosen": key, "workflow-bookmark-title": "Renamed 原文",
    })
    assert renamed["workflow-bookmark-chosen"]["choices"] == [["Renamed 原文", key]]

    prepared = _session_review(app, first, "prepare_workflow_bookmarks")
    button = prepared["workflow-bookmark-download"]
    assert button["interactive"] is True
    url = urljoin(app.local_url, button["value"]["url"])
    response = httpx.get(url, timeout=30)
    response.raise_for_status()
    book = tmp_path / "saved-bookmarks.json"
    book.write_bytes(response.content)
    durable = tv.read_workflow_bookmarks(source, response.content)
    assert durable.to_dict()["bookmarks"] == [{"id": key, "step_position": 2104, "title": "Renamed 原文"}]
    assert b"PRIVATE_SOURCE_BODY" not in response.content

    different = tmp_path / "different.json"
    different.write_text(json.dumps(long_recording(145).to_dict()), encoding="utf-8")
    _load(app, other, different)
    mismatched = _session_review(app, other, "inspect_workflow_bookmarks", {"workflow-bookmark-upload": _upload(other, book)})
    assert "belongs to another recording" in mismatched["workflow-bookmark-import-status"]
    assert mismatched["workflow-bookmark-apply"]["interactive"] is False
    untouched = _session_review(app, first, "choose_workflow_bookmark", {"workflow-bookmark-chosen": key})
    assert 'href="#tv-position-2104"' in untouched["workflow-bookmark-source"]
    assert _download(app, first)[2] == original_accounting

    _load(app, other, path)
    previewed = _session_review(app, other, "inspect_workflow_bookmarks", {"workflow-bookmark-upload": _upload(other, book)})
    assert previewed["workflow-bookmark-apply"]["interactive"] is True
    applied = _session_review(app, other, "apply_workflow_bookmarks")
    assert applied["workflow-bookmark-chosen"]["choices"] == [["Renamed 原文", key]]
    assert 'href="#tv-position-2104"' in applied["workflow-bookmark-source"]

    removed = _session_review(app, first, "delete_workflow_bookmark", {"workflow-bookmark-chosen": key})
    assert "Bookmark removed" in removed["workflow-bookmark-status"]
    assert removed["workflow-bookmark-download"]["interactive"] is False
    assert removed["workflow-bookmark-source"] == ""
    assert httpx.get(url, timeout=30).status_code in (403, 404)
    isolated = _session_review(app, other, "choose_workflow_bookmark", {"workflow-bookmark-chosen": key})
    assert 'href="#tv-position-2104"' in isolated["workflow-bookmark-source"]
