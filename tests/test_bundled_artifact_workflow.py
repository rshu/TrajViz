"""Portable derivatives stay linked to exact references across bundle replay."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from threading import Event
from urllib.parse import urljoin
from unittest.mock import patch
from zipfile import ZipFile

import gradio as gr
from gradio_client import Client
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz._analysis_bundle_archive import build_bundle_archive
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.presenters import artifact_inventory as artifact_presenter
from agent_trajviz.insight.ui import analysis_bundle_panel
from agent_trajviz.insight.ui.shared import record_latest_run
from test_analysis_bundle_ui import _upload
from test_artifact_inventory import controlled_artifacts_run
from test_artifact_preview import insert_png, raster
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


_SECRET = "sk-" + "D" * 32
_TEXT = f"Controlled report 中文 <literal>\napi_key={_SECRET}\n".encode()


def _run(count=145):
    steps = [{"index": 7, "role": "user" if i == 0 else "assistant", "text_preview": f"Recorded position {i}",
              "tokens": {"total": 10 if i else 0, "input": 8 if i else 0, "output": 2 if i else 0}}
             for i in range(count)]
    steps[-1]["parts"] = [{"type": "file", "mime": "text/plain", "path": "../never-open.txt"}]
    return tv.Trajectory.from_steps(steps)


def _reference(run):
    [row] = run.view("artifact_inventory").data["rows"]
    assert row["kind"] == "file" and row["availability"] == "reference_only"
    return row["id"]


def test_v2_masks_text_and_preserves_source_and_existing_v1():
    run = _run()
    key = _reference(run)
    legacy = tv.prepare_analysis_bundle(run)
    assert legacy.manifest["schema_version"] == 1
    assert tv.prepare_analysis_bundle(run, artifacts={}).to_zip_bytes() == legacy.to_zip_bytes()
    assert tv.read_analysis_bundle(legacy.to_zip_bytes()).artifact(key) is None
    plan = tv.prepare_analysis_bundle(run, artifacts={key: _TEXT})
    assert plan.manifest["schema_version"] == plan.preview()["schema_version"] == 2
    assert plan.manifest["selection"]["artifact_previews"] is True
    assert _SECRET not in json.dumps(plan.preview())
    assert "Controlled report" not in json.dumps(plan.preview())
    assert plan.preview()["artifact_previews"][0]["masked_matches"] == 1
    archive = plan.to_zip_bytes()
    assert archive == tv.prepare_analysis_bundle(run, artifacts={key: _TEXT}).to_zip_bytes()
    assert _SECRET.encode() not in archive
    bundle = tv.read_analysis_bundle(archive)
    asset = bundle.artifact(key)
    assert asset is not None and asset.status == "ready"
    assert asset.text is not None and "<literal>" in asset.text and _SECRET not in asset.text
    assert asset.original_sha256 == hashlib.sha256(_TEXT).hexdigest()
    assert bundle.preview() == plan.preview()
    assert _reference(bundle.run) == key
    assert bundle.run.view("session_tasks").data == run.view("session_tasks").data


def test_repacked_integrity_cannot_move_the_asset_to_another_position():
    run = _run()
    key = _reference(run)
    plan = tv.prepare_analysis_bundle(run, artifacts={key: _TEXT})
    manifest = plan.manifest
    [descriptor] = [row for row in manifest["members"] if row["role"] == "artifact_preview"]
    descriptor["source_binding"]["step_position"] -= 1
    with ZipFile(io.BytesIO(plan.to_zip_bytes())) as original:
        members = {name: original.read(name) for name in original.namelist() if name != "manifest.json"}
    changed = build_bundle_archive(manifest, members)
    with pytest.raises(tv.BundleError):
        tv.read_analysis_bundle(changed)


def test_png_preview_and_review_notes_reopen_offline_without_originals():
    run = controlled_artifacts_run()
    row = next(value for value in run.view("artifact_inventory").data["rows"]
               if value["kind"] == "image" and value["source_ref"]["step_position"] == 100)
    marker = b"CONTROLLED_PNG_METADATA"
    image = insert_png(raster("PNG"), b"tEXt", b"comment\x00" + marker)
    notes = tv.create_review_notes(run, review_id="artifact-review")
    notes = tv.revise_review_note(run, notes, note_id="image-evidence", reviewer="local",
                                  step_position=100, body="Inspect the saved preview.", timestamp="2026-01-01T00:00:00Z")
    plan = tv.prepare_analysis_bundle(run, artifacts={row["id"]: image}, notes=notes)
    archive = plan.to_zip_bytes()
    assert marker not in archive
    assert plan.preview()["artifact_previews"][0]["transform"] == "metadata_free_png"
    with patch("builtins.open", side_effect=AssertionError("No source reopening")), \
         patch("socket.create_connection", side_effect=AssertionError("No network")), \
         patch("PIL.Image.open", side_effect=AssertionError("No image decoder during bundle read")):
        bundle = tv.read_analysis_bundle(archive)
        media = bundle.artifact(row["id"])
    assert media is not None and media.preview_mime == "image/png"
    assert media.preview_bytes is not None and marker not in media.preview_bytes
    assert media.original_sha256 == hashlib.sha256(image).hexdigest()
    assert bundle.notes is not None and bundle.notes.to_dict() == notes.to_dict()


def test_served_bundled_asset_export_import_and_exact_reference_preview(tasks_dashboard, tmp_path, monkeypatch):
    run = _run(2105)
    source, first = tmp_path / "source.json", tmp_path / "artifact.txt"
    source.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    first.write_bytes(_TEXT)
    app = tasks_dashboard
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    _load(app, a, source)
    untouched = _download(app, a)[2]
    not_selected = _session_review(app, a, "preview_bundle_export", {"analysis-bundle-artifact": True})
    assert "Choose a recorded reference and a local file" in not_selected["analysis-bundle-export-status"]

    def inspect(client):
        return _session_review(app, client, "inspect_artifacts", {"artifact-position": 2104})

    report = inspect(a)
    reference = report["artifact-reference"]["value"]
    values = {"analysis-bundle-artifact": True, "artifact-reference": reference, "artifact-upload": _upload(a, first)}
    exported = _session_review(app, a, "preview_bundle_export", values)
    button = exported["analysis-bundle-download"]
    assert button["interactive"] is True
    assert "Credential-shaped matches masked before clipping (1)" in exported["analysis-bundle-export-preview"]
    assert _SECRET not in exported["analysis-bundle-export-preview"]
    downloaded = httpx.get(urljoin(app.local_url, button["value"]["url"]), timeout=30)
    downloaded.raise_for_status()
    payload = tmp_path / "bundle.zip"
    payload.write_bytes(downloaded.content)
    disarmed = _session_review(app, a, "artifact_selection_changed")
    assert disarmed["analysis-bundle-download"]["interactive"] is False

    upload = {"analysis-bundle-upload": _upload(b, payload)}
    staged = _session_review(app, b, "inspect_bundle_upload", upload)
    assert staged["analysis-bundle-open"]["interactive"] is True
    opened = _session_review(app, b, "open_verified_analysis_bundle", upload)
    assert opened["artifact-preview-bundled"]["visible"]
    assert inspect(b)["artifact-reference"]["value"] == reference
    shown = _session_review(app, b, "preview_bundled_artifact", {"artifact-reference": reference})["artifact-selected"]
    assert "Bundled artifact preview" in shown and "Controlled report 中文 &lt;literal&gt;" in shown
    assert _SECRET not in shown and "<literal>" not in shown
    assert _download(app, a)[2] == untouched

    render = artifact_presenter.render_selected

    def replace_during_render(*args, **kwargs):
        record_latest_run(b.session_hash, _run(146))
        return render(*args, **kwargs)

    monkeypatch.setattr(artifact_presenter, "render_selected", replace_during_render)
    stale = _session_review(app, b, "preview_bundled_artifact", {"artifact-reference": reference})
    assert stale["artifact-selected"]["__type__"] == "update" and "value" not in stale["artifact-selected"]
    _load(app, b, source)
    preview_callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "preview_bundled_artifact")
    assert app.state_holder[b.session_hash][preview_callback.inputs[-1]._id] is None
    assert translate("Preview bundled artifact", "zh-CN") == "预览包中的产物"
    validate_catalog()


def test_replacing_the_selected_file_cancels_running_and_queued_artifact_exports(tasks_dashboard, tmp_path, monkeypatch):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    run = _run(12)
    source = tmp_path / "recording.json"
    source.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    _load(app, client, source)
    report = _session_review(app, client, "inspect_artifacts", {"artifact-position": 11})
    reference = report["artifact-reference"]["value"]
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    first.write_bytes(b"First explicitly selected attachment.")
    second.write_bytes(b"Second explicitly selected attachment.")
    original = {"analysis-bundle-artifact": True, "analysis-bundle-revision": "1",
                "analysis-bundle-artifact-revision": "3", "artifact-reference": reference,
                "artifact-upload": _upload(client, first)}
    replacement = {**original, "analysis-bundle-artifact-revision": "4", "artifact-upload": _upload(client, second)}
    old = _session_review(app, client, "preview_bundle_export", original)["analysis-bundle-download"]["value"]
    assert httpx.get(urljoin(app.local_url, old["url"]), timeout=5).is_success
    pause, resume = Event(), Event()
    prepare = analysis_bundle_panel.prepare_analysis_bundle

    def wait_for_replacement(*args, **kwargs):
        pause.set()
        assert resume.wait(10)
        return prepare(*args, **kwargs)

    monkeypatch.setattr(analysis_bundle_panel, "prepare_analysis_bundle", wait_for_replacement)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(_session_review, app, client, "preview_bundle_export", original)
        try:
            assert pause.wait(10)
            changed = _session_review(app, client, "artifact_selection_changed", replacement)
            assert changed["analysis-bundle-download"]["interactive"] is False
            assert not httpx.get(urljoin(app.local_url, old["url"]), timeout=5).is_success
        finally:
            resume.set()
        assert pending.result(timeout=10)["analysis-bundle-download"] == gr.skip()
    assert _session_review(app, client, "preview_bundle_export", original)["analysis-bundle-download"] == gr.skip()
    prepared = _session_review(app, client, "preview_bundle_export", replacement)["analysis-bundle-download"]["value"]
    archive = httpx.get(urljoin(app.local_url, prepared["url"]), timeout=5)
    archive.raise_for_status()
    assert tv.read_analysis_bundle(archive.content).artifact(reference).text == "Second explicitly selected attachment."
