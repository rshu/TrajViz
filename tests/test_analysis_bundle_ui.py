"""The served dashboard previews, downloads and opens exact offline bundles."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from threading import Event
from urllib.parse import urljoin

import gradio as gr
from gradio_client import Client
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz import _analysis_bundle_archive as bundle_archive, analysis_bundle
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.ui import analysis_bundle_panel, upload
from agent_trajviz.insight.ui.load import resolve_upload_path
from test_analysis_bundle import rewrite
from test_review_notes_ui import source
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard

CAPTURE_SOURCE = ("Uses only captures saved in the loaded trajectory. Captures attached or cleared in "
                  "Workflow or Prompt Evolution do not change the bundle.")
ATTACHED_CAPTURES = ("Captures attached in Workflow or Prompt Evolution are not included. "
                     "Load a trajectory saved with the capture to include it.")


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


def test_gradio_filepath_can_be_exported_to_a_bundle(tmp_path):
    path = tmp_path / "browser-upload.json"
    path.write_text(json.dumps({"messages": [
        {"info": {"role": "user"}, "parts": [{"type": "text", "text": "Inspect the parser"}]},
        {"info": {"role": "assistant"}, "parts": [{"type": "text", "text": "Read the source"}]},
    ]}), encoding="utf-8")
    uploaded = gr.utils.NamedString(str(path))
    run = tv.load(resolve_upload_path(uploaded), format="opencode")
    assert type(run.source) is str
    bundle = tv.read_analysis_bundle(tv.prepare_analysis_bundle(run).to_zip_bytes())
    assert bundle.run.steps == run.steps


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
    # Client a never loaded a run, so its picker is still the disabled layout
    # default; the session copy shows what the browser merges the update into.
    picker = next(block for block in app.blocks.values() if getattr(block, "elem_id", None) == "review-notes-note")
    assert app.state_holder[a.session_hash][picker._id].interactive is True
    assert result["review-notes-note"].get("interactive") is True
    assert [value for _label, value in result["review-notes-note"]["choices"]] == ["", "final-source"]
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


def test_delayed_bundle_upload_change_preserves_only_the_same_verified_upload(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    masked = tv.Trajectory.from_dict(json.loads(tv.prepare_masked_replay(source(12)).to_json_bytes()))
    first, second = tmp_path / "selected.zip", tmp_path / "replacement.zip"
    first.write_bytes(tv.prepare_analysis_bundle(masked).to_zip_bytes())
    second.write_bytes(tv.prepare_analysis_bundle(source(20)).to_zip_bytes())
    original = {"analysis-bundle-upload": _upload(client, first)}
    replacement = {"analysis-bundle-upload": _upload(client, second)}

    verified = _session_review(app, client, "inspect_bundle_upload", original)
    assert verified["analysis-bundle-open"]["interactive"] is True
    delayed = _session_review(app, client, "bundle_upload_changed", original)
    status_update = delayed["analysis-bundle-import-status"]
    assert status_update["__type__"] == "update" and "value" not in status_update.get("props", status_update)
    assert delayed["analysis-bundle-open"] == gr.skip()
    assert delayed["analysis-bundle-inspect"]["interactive"] is True
    opened = _session_review(app, client, "open_verified_analysis_bundle", original)
    assert "Opened the verified recording" in opened["analysis-bundle-import-status"]

    _session_review(app, client, "inspect_bundle_upload", original)
    changed = _session_review(app, client, "bundle_upload_changed", replacement)
    assert changed["analysis-bundle-import-status"] == ""
    assert changed["analysis-bundle-open"]["interactive"] is False
    assert changed["analysis-bundle-inspect"]["interactive"] is True
    with pytest.raises(gr.Error, match="could not be opened"):
        _session_review(app, client, "open_verified_analysis_bundle", original)
    assert _session_review(app, client, "inspect_bundle_upload", replacement)["analysis-bundle-open"]["interactive"] is True

    cleared = _session_review(app, client, "bundle_upload_changed")
    assert cleared["analysis-bundle-open"]["interactive"] is False
    assert cleared["analysis-bundle-inspect"]["interactive"] is False


def test_open_reuses_the_preview_and_decodes_the_recording_once(tasks_dashboard, tmp_path, monkeypatch):
    # Open runs in the analysis-bundle slot every session shares, so it must
    # not repeat the preview's privacy scan or decode the recording twice.
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    path = tmp_path / "previewed.zip"
    notes = _write_bundle(path, source(146))
    values = {"analysis-bundle-upload": _upload(client, path)}
    scans, decodes = [], []
    privacy, decode = analysis_bundle._privacy, bundle_archive.decode_bundle_json
    monkeypatch.setattr(analysis_bundle, "_privacy", lambda *args: scans.append(1) or privacy(*args))

    def counted(data, **limits):
        if limits.get("max_bytes") == bundle_archive.MAX_RECORDING_BYTES:
            decodes.append(len(data))
        return decode(data, **limits)

    monkeypatch.setattr(bundle_archive, "decode_bundle_json", counted)
    staged = _session_review(app, client, "inspect_bundle_upload", values)
    assert staged["analysis-bundle-open"]["interactive"] is True and (len(scans), len(decodes)) == (1, 1)
    scans.clear()
    decodes.clear()
    result = _session_review(app, client, "open_verified_analysis_bundle", values)
    assert "Opened the verified recording" in result["analysis-bundle-import-status"]
    assert json.loads(result["review-notes-payload"]) == notes.to_dict()
    assert (len(scans), len(decodes)) == (0, 1)
    # Other valid bytes at the previewed path are refused before decoding.
    opened = _download(app, client)[2]
    assert _session_review(app, client, "inspect_bundle_upload", values)["analysis-bundle-open"]["interactive"] is True
    Path(values["analysis-bundle-upload"]["path"]).write_bytes(tv.prepare_analysis_bundle(source(146)).to_zip_bytes())
    decodes.clear()
    with pytest.raises(gr.Error, match="could not be opened"):
        _session_review(app, client, "open_verified_analysis_bundle", values)
    assert decodes == [] and _download(app, client)[2] == opened


def test_bundle_with_non_text_source_is_not_verified_or_opened(tasks_dashboard, tmp_path):
    # The overview formats the source as a path, so the preview refuses it
    # instead of arming an Open that fails without a message.
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    plan = tv.prepare_analysis_bundle(source())
    recording = tv.read_analysis_bundle(plan.to_zip_bytes()).run.to_dict()
    path = tmp_path / "numeric-source.zip"
    path.write_bytes(rewrite(plan, recording={**recording, "source": 123}))
    values = {"analysis-bundle-upload": _upload(client, path)}
    staged = _session_review(app, client, "inspect_bundle_upload", values)
    assert "could not be verified" in staged["analysis-bundle-import-status"]
    assert staged["analysis-bundle-open"]["interactive"] is False
    with pytest.raises(gr.Error, match="could not be opened"):
        _session_review(app, client, "open_verified_analysis_bundle", values)


def test_unexpected_open_failure_keeps_current_run_with_the_standard_message(tasks_dashboard, tmp_path, monkeypatch, caplog):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    first = tmp_path / "existing-source.json"
    first.write_text(json.dumps(source().to_dict()), encoding="utf-8")
    _load(app, client, first)
    untouched = _download(app, client)[2]
    path = tmp_path / "verified.zip"
    path.write_bytes(tv.prepare_analysis_bundle(source(146)).to_zip_bytes())
    values = {"analysis-bundle-upload": _upload(client, path)}
    assert _session_review(app, client, "inspect_bundle_upload", values)["analysis-bundle-open"]["interactive"] is True

    def failing_presentation(*_args, **_kwargs):
        raise RuntimeError("private path or text from the bundle")

    monkeypatch.setattr(analysis_bundle_panel, "pack_load_outputs", failing_presentation)
    with pytest.raises(gr.Error, match="could not be opened"):
        _session_review(app, client, "open_verified_analysis_bundle", values)
    # Bundle presentation can fail on recorded content. Keep it out of logs and the browser error.
    logged = [record for record in caplog.records if record.name == analysis_bundle_panel.__name__]
    assert [record.getMessage() for record in logged] == ["Opening the verified analysis bundle failed."]
    assert all(record.exc_info is None for record in logged)
    assert "private path or text from the bundle" not in caplog.text
    assert _download(app, client)[2] == untouched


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
    assert result["analysis-bundle-export-preview"].count(">" + ATTACHED_CAPTURES + "</span>") == 1
    edit = {"review-notes-reviewer": "local-reviewer", "review-notes-body": "Included only by explicit choice"}
    _session_review(app, client, "review_note_preview", edit)
    saved = _session_review(app, client, "review_note_save", edit)
    selected = _session_review(app, client, "preview_bundle_export", {"analysis-bundle-notes": True})
    review_button = selected["analysis-bundle-download"]
    response = httpx.get(urljoin(app.local_url, review_button["value"]["url"]), timeout=30)
    response.raise_for_status()
    assert tv.read_analysis_bundle(response.content).notes.to_dict() == json.loads(saved["review-notes-payload"])
    assert "Included only by explicit choice" not in selected["analysis-bundle-export-preview"]
    assert 'data-bundle-choices="00010"' in selected["analysis-bundle-export-preview"]
    assert ATTACHED_CAPTURES not in selected["analysis-bundle-export-preview"]
    changed = _session_review(app, client, "bundle_options_changed")
    assert changed["analysis-bundle-download"]["interactive"] is False
    assert changed["analysis-bundle-export-preview"] == ""
    assert _download(app, client)[2] == before


@pytest.mark.parametrize("phase", ["other-browser", "prepare", "write"])
def test_changing_options_revokes_the_old_bundle_and_a_pending_export(tasks_dashboard, tmp_path, monkeypatch, phase):
    app = tasks_dashboard
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    path = tmp_path / "browser-trajectory.json"
    path.write_text(json.dumps(source(12).to_dict()), encoding="utf-8")
    _load(app, a, path)
    _load(app, b, path)
    edit = {"review-notes-reviewer": "reviewer", "review-notes-body": "Keep this note in the selected bundle."}
    _session_review(app, a, "review_note_preview", edit)
    _session_review(app, a, "review_note_save", edit)
    with_notes = {"analysis-bundle-notes": True}
    old = _session_review(app, a, "preview_bundle_export", with_notes)["analysis-bundle-download"]["value"]
    other = _session_review(app, b, "preview_bundle_export")["analysis-bundle-download"]["value"]
    callbacks = {fn.name: fn for fn in app.fns.values()}
    assert callbacks["preview_bundle_export"].queue
    for name in ("bundle_options_changed", "applied_notes_changed", "loaded_source_changed"):
        assert callbacks[name].queue is False
    [options_event] = [fn for fn in app.fns.values() if fn.name == "bundle_options_changed"]
    assert options_event.trigger_mode == "always_last"
    assert len(options_event.targets) == 5

    started, resume = Event(), Event()
    if phase == "other-browser":
        bundle_input = tmp_path / "other-session.zip"
        bundle_input.write_bytes(tv.prepare_analysis_bundle(source(13)).to_zip_bytes())
        values = {"analysis-bundle-upload": _upload(b, bundle_input)}
        original = analysis_bundle_panel.read_analysis_bundle

        def paused(*args, **kwargs):
            started.set()
            assert resume.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(analysis_bundle_panel, "read_analysis_bundle", paused)
    elif phase == "prepare":
        original = analysis_bundle_panel.prepare_analysis_bundle

        def paused(*args, **kwargs):
            started.set()
            assert resume.wait(10)
            return original(*args, **kwargs)

        monkeypatch.setattr(analysis_bundle_panel, "prepare_analysis_bundle", paused)
    else:
        original = Path.write_bytes

        def paused(target, data):
            result = original(target, data)
            if target.name == "trajectory-analysis.zip":
                started.set()
                assert resume.wait(10)
            return result

        monkeypatch.setattr(Path, "write_bytes", paused)

    with ThreadPoolExecutor() as pool:
        if phase == "other-browser":
            pending = pool.submit(_session_review, app, b, "inspect_bundle_upload", values)
        else:
            pending = pool.submit(_session_review, app, a, "preview_bundle_export", with_notes)
        try:
            assert started.wait(10)
            if phase == "other-browser":
                assert httpx.get(urljoin(app.local_url, old["url"]), timeout=5).is_success
            disarmed = _session_review(app, a, "bundle_options_changed")
            assert disarmed["analysis-bundle-download"]["interactive"] is False
            assert not httpx.get(urljoin(app.local_url, old["url"]), timeout=5).is_success
            assert httpx.get(urljoin(app.local_url, other["url"]), timeout=5).is_success
        finally:
            resume.set()
        finished = pending.result(timeout=10)
        if phase == "other-browser":
            assert finished["analysis-bundle-open"]["interactive"] is True
        else:
            assert finished["analysis-bundle-download"] == gr.skip()
    assert (a.session_hash, "analysis_bundle") not in upload._last_temp_export_dirs

    # An earlier click still queued when its checkbox changed cannot publish either.
    queued = _session_review(app, a, "preview_bundle_export", with_notes)
    assert queued["analysis-bundle-download"] == gr.skip()
    fresh = _session_review(app, a, "preview_bundle_export")["analysis-bundle-download"]["value"]
    content = httpx.get(urljoin(app.local_url, fresh["url"]), timeout=10).content
    assert tv.read_analysis_bundle(content).notes is None
    assert httpx.get(urljoin(app.local_url, other["url"]), timeout=5).is_success


def test_preview_uses_new_browser_choices_without_waiting_for_an_older_edit(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    path = tmp_path / "browser-trajectory.json"
    path.write_text(json.dumps(source(12).to_dict()), encoding="utf-8")
    _load(app, client, path)
    earlier = {"analysis-bundle-revision": "3", "analysis-bundle-raw": True}
    _session_review(app, client, "bundle_options_changed", earlier)
    current = {"analysis-bundle-revision": "5", "analysis-bundle-timing": True}
    previewed = _session_review(app, client, "preview_bundle_export", current)
    target = previewed["analysis-bundle-download"]["value"]
    assert 'data-bundle-choices="00100"' in previewed["analysis-bundle-export-preview"]
    assert "No saved timing capture is available" in previewed["analysis-bundle-export-preview"]
    for stale in (earlier, {**earlier, "analysis-bundle-revision": "4"}, current):
        ignored = _session_review(app, client, "bundle_options_changed", stale)
        assert ignored["analysis-bundle-download"] == gr.skip()
    ignored = _session_review(app, client, "preview_bundle_export", earlier)
    assert ignored["analysis-bundle-download"] == gr.skip()
    assert httpx.get(urljoin(app.local_url, target["url"]), timeout=5).is_success


def test_capture_options_say_panel_attachments_are_not_bundled(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    blocks = {getattr(block, "elem_id", None): block for block in app.blocks.values()}
    assert blocks["analysis-bundle-requests"].info == blocks["analysis-bundle-timing"].info == CAPTURE_SOURCE
    for message in (CAPTURE_SOURCE, ATTACHED_CAPTURES):
        assert translate(message, "zh-CN") != message
    validate_catalog()
    # The hint is for the exporter. A recipient's preview of a bundle whose
    # requested captures were unavailable reports the omission only.
    client = Client(app.local_url, verbose=False)
    path = tmp_path / "requested-captures.zip"
    path.write_bytes(tv.prepare_analysis_bundle(source(), include_request_capture=True,
                                                include_wait_capture=True).to_zip_bytes())
    staged = _session_review(app, client, "inspect_bundle_upload", {"analysis-bundle-upload": _upload(client, path)})
    visible = staged["analysis-bundle-import-preview"]
    assert "No saved timing capture is available" in visible and ATTACHED_CAPTURES not in visible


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
