"""The served dashboard previews, downloads and opens exact offline bundles."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urljoin

import gradio as gr
from gradio_client import Client
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import validate_catalog
from test_review_notes_ui import source
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def _upload(client, path):
    with path.open("rb") as handle:
        response = httpx.post(client.upload_url, files=[("files", (path.name, handle))], timeout=30)
    response.raise_for_status()
    return {"path": response.json()[0], "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}


def _write_bundle(path, run):
    notes = tv.create_review_notes(run, review_id="bundle-review")
    notes = tv.revise_review_note(run, notes, note_id="final-source", reviewer="private-alias",
        timestamp="2026-01-01T00:00:00Z", step_position=len(run.steps) - 1, body="Private local opinion 中文")
    plan = tv.prepare_analysis_bundle(run, notes=notes)
    path.write_bytes(plan.to_zip_bytes())
    return notes


def test_served_import_verifies_both_members_before_opening_and_keeps_other_client(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    first = tmp_path / "other-source.json"
    first.write_text(json.dumps(source().to_dict()), encoding="utf-8")
    _load(app, b, first)
    untouched = _download(app, b)[2]
    run = source(2105)
    path = tmp_path / "recording.zip"
    notes = _write_bundle(path, run)
    values = {"analysis-bundle-upload": _upload(a, path)}
    staged = _session_review(app, a, "inspect_bundle_upload", values)
    assert staged["analysis-bundle-open"]["interactive"] is True
    visible = staged["analysis-bundle-import-preview"]
    assert "2105 recorded steps" in visible and "review-notes.json" in visible
    assert "private-alias" not in visible and "Private local opinion" not in visible
    result = _session_review(app, a, "open_verified_analysis_bundle", values)
    assert "Opened the verified recording" in result["analysis-bundle-import-status"]
    assert json.loads(result["review-notes-payload"]) == notes.to_dict()
    assert "#tv-position-2104" in result["review-notes-report"]
    assert _download(app, a)[2]["data"]["usage"]["tokens"] == 21030
    assert _download(app, b)[2] == untouched


def test_bundle_preview_cannot_open_changed_bytes_or_replace_current_run(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    first = tmp_path / "existing-source.json"
    first.write_text(json.dumps(source().to_dict()), encoding="utf-8")
    _load(app, client, first)
    untouched = _download(app, client)[2]
    path = tmp_path / "tampered.zip"
    _write_bundle(path, source(146))
    file_data = _upload(client, path)
    values = {"analysis-bundle-upload": file_data}
    staged = _session_review(app, client, "inspect_bundle_upload", values)
    assert staged["analysis-bundle-open"]["interactive"] is True
    target = Path(file_data["path"])
    target.write_bytes(target.read_bytes() + b"trailing-data")
    with pytest.raises(gr.Error, match="could not be opened"):
        _session_review(app, client, "open_verified_analysis_bundle", values)
    assert _download(app, client)[2] == untouched
    assert _session_review(app, client, "inspect_bundle_upload", values)["analysis-bundle-open"]["interactive"] is False


def test_real_download_matches_preview_and_option_changes_disarm_it(tasks_dashboard, tmp_path):
    validate_catalog()
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    first = tmp_path / "source.json"
    first.write_text(json.dumps(source().to_dict()), encoding="utf-8")
    _load(app, client, first)
    before = _download(app, client)[2]
    result = _session_review(app, client, "preview_bundle_export", {"analysis-bundle-requests": True, "analysis-bundle-timing": True})
    button = result["analysis-bundle-download"]
    assert button["interactive"] is True
    download = httpx.get(urljoin(app.local_url, button["value"]["url"]), timeout=30)
    download.raise_for_status()
    bundle = tv.read_analysis_bundle(download.content)
    assert len(bundle.run.steps) == 145 and bundle.notes is None
    assert bundle.physical_report["sha256"] in result["analysis-bundle-export-preview"]
    assert "No saved client requests are available" in result["analysis-bundle-export-preview"]
    assert "No saved timing capture is available" in result["analysis-bundle-export-preview"]
    edit = {"review-notes-reviewer": "local-reviewer", "review-notes-body": "Included only by explicit choice"}
    _session_review(app, client, "review_note_preview", edit)
    saved = _session_review(app, client, "review_note_save", edit)
    selected = _session_review(app, client, "preview_bundle_export", {"analysis-bundle-notes": True})
    review_button = selected["analysis-bundle-download"]
    response = httpx.get(urljoin(app.local_url, review_button["value"]["url"]), timeout=30)
    response.raise_for_status()
    assert tv.read_analysis_bundle(response.content).notes.to_dict() == json.loads(saved["review-notes-payload"])
    assert "Included only by explicit choice" not in selected["analysis-bundle-export-preview"]
    changed = _session_review(app, client, "bundle_options_changed")
    assert changed["analysis-bundle-download"]["interactive"] is False
    assert changed["analysis-bundle-export-preview"] == ""
    assert _download(app, client)[2] == before


@pytest.mark.parametrize("filename", ["index.json", "trajectory.json", "source.zip"])
def test_export_refuses_to_overwrite_consumed_archive_and_aliases(tmp_path, filename):
    path = tmp_path / filename
    data = tv.prepare_analysis_bundle(source()).to_zip_bytes()
    path.write_bytes(data)
    replay = tv.read_analysis_bundle(path).run
    if filename == "source.zip":
        (tmp_path / "metrics.json").hardlink_to(path)
    with pytest.raises(ValueError, match="overwrite input source"):
        tv.export_json(replay, tmp_path, only=["metrics"])
    with pytest.raises(tv.ReportError, match="overwrite input source"):
        tv.write_report(replay, path)
    assert path.read_bytes() == data
    assert str(path) not in replay.view("metrics").to_json()


def test_notes_extracted_from_a_bundle_keep_its_export_protection(tmp_path):
    original = source()
    path = tmp_path / "review_notes.json"
    _write_bundle(path, original)
    before = path.read_bytes()
    notes = tv.read_analysis_bundle(path).notes
    view = original.view("review_notes", notes=notes)
    assert str(path) not in view.to_json()
    with pytest.raises(ValueError, match="overwrite input source"):
        tv.export_json(dict(review_notes=view), tmp_path)
    assert path.read_bytes() == before
