"""Workflow inventory and preview actions through the dashboard's session state."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time
from unittest.mock import patch

import gradio as gr
import pytest
from gradio_client import Client
from PIL import Image, PngImagePlugin

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.presenters.artifact_inventory import render_references
from test_analysis_bundle_ui import _upload
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def _source(tmp_path):
    steps = [
        {"index": 7, "role": "user" if i == 0 else "assistant", "text_preview": f"Recorded step {i}",
         "tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}}
        for i in range(2105)
    ]
    for position in range(100, 124):
        steps[position]["parts"] = [
            {"type": "image", "mime": "image/png", "path": f"https://invalid.example/recorded/{position}.png"},
        ]
    steps[-1]["parts"] = [
        {"type": "file", "mime": "text/plain", "path": "recorded/<script>原文</script>.txt"},
        {"type": "image", "mime": "image/png", "path": "data:image/png;base64,INLINE_PAYLOAD_SENTINEL"},
        {"type": "video", "mime": "video/mp4", "path": "../unopened/recording.mp4"},
    ]
    path = tmp_path / "artifact-recording.json"
    path.write_text(json.dumps(tv.Trajectory.from_steps(steps).to_dict()), encoding="utf-8")
    return path


def test_artifact_inventory_pages_and_preserves_loaded_accounting(tasks_dashboard, tmp_path):
    validate_catalog()
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _source(tmp_path))
    original = _download(app, client)[2]
    assert original["data"]["usage"]["tokens"] > 20_000

    first = _session_review(app, client, "inspect_artifacts")
    assert first["artifact-previous"]["interactive"] is False
    assert first["artifact-next"]["interactive"] is True
    assert len(first["artifact-reference"]["choices"]) == 20
    table = first["artifact-results"]
    assert 'href="#tv-position-100"' in table and "data-artifact-epoch" in table
    assert 'href="#tv-position-2104"' not in table
    assert "https://invalid.example/recorded/100.png" in table
    assert 'src=' not in table

    with patch("agent_trajviz.insight.artifact_inventory.build_artifact_inventory_index",
               side_effect=AssertionError("reuse the existing recording index")):
        second = _session_review(app, client, "next_artifacts")
        previous = _session_review(app, client, "previous_artifacts")
    assert second["artifact-previous"]["interactive"] is True
    assert second["artifact-next"]["interactive"] is False
    assert len(second["artifact-reference"]["choices"]) == 7
    assert 'href="#tv-position-2104"' in second["artifact-results"]
    assert previous["artifact-results"] == table

    filtered = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2104})
    assert "recorded/&lt;script&gt;原文&lt;/script&gt;.txt" in filtered["artifact-results"]
    assert "INLINE_PAYLOAD_SENTINEL" not in filtered["artifact-results"]
    assert len(filtered["artifact-reference"]["choices"]) == 3
    assert filtered["artifact-selected"] == ""
    empty = _session_review(app, client, "inspect_artifacts", {"artifact-position": 49})
    assert "No recognized artifact references" in empty["artifact-results"]
    assert "Media inside tool outputs may not be indexed." in empty["artifact-results"]
    assert empty["artifact-preview"]["interactive"] is False
    invalid = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2105})
    assert "Choose a valid Workflow position" in invalid["artifact-status"]
    assert _download(app, client)[2] == original


def test_inspect_reuses_the_index_built_for_the_loaded_recording(tasks_dashboard, tmp_path):
    # The loaded run does not change within its navigation epoch, so a new
    # position filter, even after an invalid one, reuses the built index.
    from agent_trajviz.insight import artifact_inventory

    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    source = _source(tmp_path)
    _load(app, client, source)
    with patch.object(artifact_inventory, "build_artifact_inventory_index",
                      wraps=artifact_inventory.build_artifact_inventory_index) as built:
        first = _session_review(app, client, "inspect_artifacts")
        filtered = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2104})
        invalid = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2105})
        again = _session_review(app, client, "inspect_artifacts", {"artifact-position": 100})
        assert built.call_count == 1
        _load(app, client, source)
        loaded = built.call_count
        reloaded = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2104})
        assert built.call_count == loaded + 1
    assert len(first["artifact-reference"]["choices"]) == 20
    assert len(filtered["artifact-reference"]["choices"]) == 3
    assert "Choose a valid Workflow position" in invalid["artifact-status"]
    assert invalid["artifact-preview"]["interactive"] is False and invalid["artifact-results"] == ""
    assert len(again["artifact-reference"]["choices"]) == 1
    assert reloaded["artifact-reference"]["choices"] == filtered["artifact-reference"]["choices"]


def test_inspect_remembers_a_snapshot_failure(tasks_dashboard, tmp_path):
    # A long recording can exceed the snapshot budget before any part is
    # indexed. Inspect names that limit, and another filter on the same
    # recording reports it again without repeating the failing traversal.
    from agent_trajviz.insight import artifact_inventory

    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    source = _source(tmp_path)
    _load(app, client, source)
    with patch.object(artifact_inventory, "build_artifact_inventory_index",
                      side_effect=artifact_inventory.ArtifactInventoryError("snapshot_limit")) as built:
        shown = [_session_review(app, client, "inspect_artifacts", values)
                 for values in ({}, {"artifact-position": 100}, {"artifact-position": 2105})]
        assert built.call_count == 1
        _load(app, client, source)
        shown.append(_session_review(app, client, "inspect_artifacts"))
        assert built.call_count == 2
    for result in shown:
        status = result["artifact-status"]
        assert "No references were indexed" in status and "Some references" not in status
        assert "8,000,000 keys and values, 256 MiB, or 64 nesting levels" in status
        assert result["artifact-preview"]["interactive"] is False and result["artifact-results"] == ""
        assert result["artifact-reference"]["choices"] == []
        [template] = re.findall(r'data-tv-i18n="([^"]*)"', status)
        [args] = re.findall(r'data-tv-i18n-args="([^"]*)"', status)
        assert translate(html.unescape(template), "zh-CN", **json.loads(html.unescape(args))) == (
            "未索引任何引用：此记录超出快照上限（8,000,000 个键和值、256 MiB 或 64 层嵌套）。")


def test_local_previews_are_explicit_literal_and_scoped_to_the_loaded_recording(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    viewer, other = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    source = _source(tmp_path)
    _load(app, viewer, source)
    _load(app, other, source)
    report = _session_review(app, viewer, "inspect_artifacts", {"artifact-position": 2104})
    [(_, text_ref), (_, png_ref), (_, video_ref)] = report["artifact-reference"]["choices"]

    literal = tmp_path / "local-text.txt"
    literal_bytes = "<script>SELECTED_CONTENT</script> 原文".encode()
    literal.write_bytes(literal_bytes)
    text_input = {"artifact-reference": text_ref, "artifact-upload": _upload(viewer, literal)}
    untouched = _session_review(app, other, "preview_local_artifact",
                                {"artifact-upload": text_input["artifact-upload"]})["artifact-selected"]
    assert untouched["__type__"] == "update" and "value" not in untouched
    text_preview = _session_review(app, viewer, "preview_local_artifact", text_input)["artifact-selected"]
    assert "&lt;script&gt;SELECTED_CONTENT&lt;/script&gt; 原文" in text_preview
    assert "<script>" not in text_preview
    assert hashlib.sha256(literal_bytes).hexdigest() in text_preview

    image = tmp_path / "local-image.png"
    pnginfo = PngImagePlugin.PngInfo()
    pnginfo.add_text("comment", "STRIP_ORIGINAL_METADATA")
    Image.new("RGB", (16, 8), "#2563eb").save(image, pnginfo=pnginfo)
    uploaded = _upload(viewer, image)
    image_preview = _session_review(app, viewer, "preview_local_artifact",
                                    {"artifact-reference": png_ref, "artifact-upload": uploaded})["artifact-selected"]
    preview_bytes = base64.b64decode(image_preview.split("data:image/png;base64,", 1)[1].split('"', 1)[0])
    with Image.open(io.BytesIO(preview_bytes)) as decoded:
        assert decoded.size == (16, 8) and decoded.getpixel((0, 0)) == (37, 99, 235)
    assert b"STRIP_ORIGINAL_METADATA" not in preview_bytes
    assert hashlib.sha256(image.read_bytes()).hexdigest() in image_preview
    assert "different media type" in _session_review(app, viewer, "preview_local_artifact",
        {"artifact-reference": text_ref, "artifact-upload": uploaded})["artifact-selected"]
    assert "no local preview" in _session_review(app, viewer, "preview_local_artifact",
        {"artifact-reference": video_ref, "artifact-upload": uploaded})["artifact-selected"]

    remote = {"path": "https://invalid.example/remote.png", "meta": {"_type": "gradio.FileData"}}
    with (
        patch("gradio.processing_utils.async_ssrf_protected_download",
              side_effect=AssertionError("local preview must not fetch an input URL")),
        pytest.raises(gr.Error, match="Choose a local file"),
    ):
        _session_review(app, viewer, "preview_local_artifact",
                        {"artifact-reference": png_ref, "artifact-upload": remote})

    _load(app, viewer, source)
    untouched = _session_review(app, viewer, "preview_local_artifact",
                                {"artifact-upload": text_input["artifact-upload"]})["artifact-selected"]
    assert untouched["__type__"] == "update" and "value" not in untouched


def test_artifact_markup_never_interprets_recorded_declarations_or_epoch():
    run = tv.Trajectory.from_steps([{"parts": [{"type": "file", "path": '<img src="x" onerror="leak()">'}]}])
    report = run.view("artifact_inventory")
    assert report.availability["status"] == "partial"
    markup = render_references(report.data["rows"], epoch='test" data-canary="escaped')
    assert 'data-artifact-epoch="test&quot; data-canary=&quot;escaped"' in markup
    assert '<img src=' not in markup and "&lt;img" in markup


def test_empty_state_does_not_claim_tool_output_media_is_absent(tmp_path):
    # Claude Code returns a read screenshot inside a tool_result block, which
    # the index does not traverse, so "none" would overstate the index.
    events = [
        {"type": "user", "sessionId": "s1", "uuid": "u1", "timestamp": "2026-11-01T09:00:00.000Z",
         "message": {"role": "user", "content": [{"type": "text", "text": "Inspect the screenshot."}]}},
        {"type": "assistant", "sessionId": "s1", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-11-01T09:00:01.000Z",
         "message": {"role": "assistant", "id": "r1", "model": "fixture-model", "usage": {"input_tokens": 3, "output_tokens": 1},
                     "content": [{"type": "tool_use", "id": "toolu_1", "name": "Read", "input": {"file_path": "/controlled/shot.png"}}]}},
        {"type": "user", "sessionId": "s1", "uuid": "u2", "parentUuid": "a1", "timestamp": "2026-11-01T09:00:02.000Z",
         "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [
             {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "TOOL_OUTPUT_CANARY"}}]}]}},
    ]
    path = tmp_path / "tool-output-image.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    report = tv.load(path).view("artifact_inventory").data
    assert report["rows"] == [] and report["scope"]["adapter_coverage"] == "recognized_normalized_parts_only"
    markup = render_references(report["rows"], epoch="epoch")
    assert "No recognized artifact references in this view." in markup
    assert "Media inside tool outputs may not be indexed." in markup
    assert "TOOL_OUTPUT_CANARY" not in markup
    [template] = re.findall(r'data-tv-i18n="([^"]*)"', markup)
    assert translate(html.unescape(template), "zh-CN") == "当前视图没有可识别的附件引用。工具输出中的媒体可能未被索引。"


def test_tool_output_caveat_allows_indexed_atif_observation_media(tmp_path):
    # ATIF observation content is a tool output that the index does traverse,
    # so neither the panel nor the README may say such media is never indexed.
    document = {"schema_version": "ATIF-v1.8", "agent": {"name": "Controlled agent", "version": "1"},
                "trajectory_id": "t1", "session_id": "s1", "steps": [
                    {"step_id": 1, "source": "user", "message": "Inspect the screenshot."},
                    {"step_id": 2, "source": "agent", "message": "Reading it.",
                     "tool_calls": [{"tool_call_id": "c1", "function_name": "read_file",
                                     "arguments": {"path": "/controlled/shot.png"}}],
                     "observation": {"results": [{"source_call_id": "c1", "content": [
                         {"type": "image", "source": {"media_type": "image/png", "path": "/controlled/shot.png"}}]}]}},
                    {"step_id": 3, "source": "agent", "message": "Done."}]}
    path = tmp_path / "tool-output-image.atif.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    run = tv.load(path)
    [row] = run.view("artifact_inventory").data["rows"]
    assert row["source_ref_basis"] == "atif_observation" and row["source_ref"]["call_id"] == "c1"
    assert row["source_ref"]["step_position"] == 1
    empty = run.view("artifact_inventory", step_position=0).data
    assert empty["rows"] == []
    markup = render_references(empty["rows"], epoch="epoch")
    assert "Media inside tool outputs may not be indexed." in markup
    assert "is not indexed" not in markup
    readme = " ".join((Path(__file__).resolve().parents[1] / "README.md").read_text(encoding="utf-8").split())
    caveats = [sentence for sentence in re.split(r"(?<=\.) ", readme) if "inside tool outputs" in sentence]
    assert caveats and all("ATIF observation" in sentence for sentence in caveats)


def test_importing_artifact_upload_needs_no_package_writes(tmp_path):
    source = Path(__file__).resolve().parents[1] / "agent_trajviz/insight/ui/local_artifact_upload.py"
    fixture = tmp_path / source.name
    fixture.write_bytes(source.read_bytes())
    stub = fixture.with_suffix(".pyi")
    stub.write_bytes(source.with_suffix(".pyi").read_bytes())
    result = subprocess.run(
        [sys.executable, "-B", "-c", """
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

path = Path(sys.argv[1])
writes = []
write_text = Path.write_text
def watch_write(target, *args, **kwargs):
    if target == path.with_suffix(".pyi"):
        writes.append(target)
    return write_text(target, *args, **kwargs)
with patch.object(Path, "write_text", watch_write):
    runpy.run_path(str(path))
assert not writes, writes
""", str(fixture)],
        check=False, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr


def test_malformed_recorded_mime_does_not_hide_the_selected_file(tasks_dashboard, tmp_path):
    # The recording, not the selected file, is malformed: a control character
    # in a declared type must not make every chosen file "unavailable".
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    declared = ["text/plain\r\n", "text/plain\t", "text/plain\x7f", "text/\x00plain", "\x1b[0mtext/plain"]
    path = tmp_path / "control-mime.json"
    path.write_text(json.dumps(tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Read these.",
         "parts": [{"type": "file", "mime": mime, "path": f"notes-{number}.txt"} for number, mime in enumerate(declared)]},
        {"role": "assistant", "text_preview": "Done."}]).to_dict()), encoding="utf-8")
    _load(app, client, path)
    choices = _session_review(app, client, "inspect_artifacts")["artifact-reference"]["choices"]
    assert len(choices) == len(declared)
    selected = tmp_path / "notes.txt"
    selected.write_text("SELECTED_NOTES 原文", encoding="utf-8")
    upload = _upload(client, selected)
    for _, reference in choices:
        preview = _session_review(app, client, "preview_local_artifact",
                                  {"artifact-reference": reference, "artifact-upload": upload})["artifact-selected"]
        assert "SELECTED_NOTES 原文" in preview and "unavailable" not in preview
    # Surrounding whitespace is ignored as when types are compared, so a
    # trailing CRLF still declares a type that a PNG does not match.
    image = tmp_path / "local-image.png"
    Image.new("RGB", (4, 4), "#2563eb").save(image)
    mismatch = _session_review(app, client, "preview_local_artifact",
                               {"artifact-reference": choices[0][1], "artifact-upload": _upload(client, image)})
    assert "different media type" in mismatch["artifact-selected"]


def test_unlaunched_mount_copies_only_files_from_the_upload_folder(tmp_path, monkeypatch):
    # gr.mount_gradio_app never sets Blocks.has_launched, and Gradio skips its
    # own "was this uploaded?" check until then. The component must refuse a
    # server path before anything is copied into the upload folder, and also a
    # file in that folder that the upload route did not store, such as a copy
    # that another input made of a forged path.
    from gradio import processing_utils
    from gradio.context import LocalContext

    from agent_trajviz.insight.ui.local_artifact_upload import LocalArtifactUpload

    uploads = tmp_path / "uploads"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    secret = tmp_path / "server" / "id_ed25519"
    secret.parent.mkdir()
    secret.write_text("SERVER_SECRET_CANARY\n", encoding="utf-8")
    uploaded = uploads / "0" / "notes.txt"
    uploaded.parent.mkdir(parents=True)
    uploaded.write_text("UPLOADED_NOTES", encoding="utf-8")
    link = uploads / "1" / "notes.txt"
    link.parent.mkdir()
    link.symlink_to(secret)
    staged = uploads / "2" / secret.name
    staged.parent.mkdir()
    staged.write_bytes(secret.read_bytes())
    with gr.Blocks() as blocks:
        upload = LocalArtifactUpload(type="filepath")
    assert not blocks.has_launched
    blocks.upload_file_set.add(str(uploaded))  # as Gradio's upload route records it

    def move(path):
        return asyncio.run(processing_utils.async_move_files_to_cache(
            {"path": str(path), "meta": {"_type": "gradio.FileData"}}, upload, check_in_upload_folder=True))

    token = LocalContext.blocks.set(blocks)
    try:
        for forged in (secret, uploads / ".." / "server" / secret.name, link, staged):
            with pytest.raises(gr.Error, match="Choose a local file"):
                move(forged)
            with pytest.raises(gr.Error, match="Choose a local file"):
                upload.move_resource_to_block_cache(forged)
        assert move(uploaded)["path"] == str(uploaded)
    finally:
        LocalContext.blocks.reset(token)
    # Without the running app's upload record, nothing is accepted.
    with pytest.raises(gr.Error, match="Choose a local file"):
        upload.move_resource_to_block_cache(uploaded)
    copies = [path for path in uploads.rglob("*") if path.is_file() and not path.is_symlink()]
    assert sorted(copies) == [uploaded, staged]


@pytest.fixture
def mounted_dashboard(tmp_path, monkeypatch):
    # Serve the dashboard as an embedding application does: mounted on its own
    # FastAPI app without launch(), so Gradio never marks the Blocks launched.
    import uvicorn
    from fastapi import FastAPI

    from agent_trajviz.dashboard import insight_app
    from agent_trajviz.insight import insight

    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path / "uploads"))
    # The client's heartbeat stream holds the server open until its next beat,
    # which Gradio 6.14 sends only every 15 seconds.
    monkeypatch.setenv("GRADIO_HEARTBEAT_INTERVAL", "0.25")
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "",
                                 "ANALYZE_BASE_URL": "", "ANALYZE_MODEL": ""}), patch.object(insight, "load_env_files"):
        app = insight_app(allow_server_paths=False)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(gr.mount_gradio_app(FastAPI(), app, path="/"), host="127.0.0.1",
                                               port=port, log_level="warning", timeout_graceful_shutdown=1))
        thread = threading.Thread(target=server.run, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 30
            while not server.started:
                assert thread.is_alive() and time.monotonic() < deadline, "the mounted dashboard did not start"
                time.sleep(0.01)
            client = Client(f"http://127.0.0.1:{port}/", verbose=False)
            try:
                yield app, client
            finally:
                client.close()
        finally:
            app.close(verbose=False)
            server.should_exit = True
            thread.join(timeout=30)


def test_mounted_dashboard_previews_only_uploaded_files(mounted_dashboard, tmp_path):
    app, client = mounted_dashboard
    assert not app.has_launched
    path = tmp_path / "mounted-recording.json"
    path.write_text(json.dumps(tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Read these.",
         "parts": [{"type": "file", "mime": "text/plain", "path": "notes.txt"},
                   {"type": "image", "mime": "image/png", "path": "shot.png"}]},
        {"role": "assistant", "text_preview": "Done."}]).to_dict()), encoding="utf-8")
    _load(app, client, path)
    [(_, text_ref), (_, _png_ref)] = _session_review(app, client, "inspect_artifacts")["artifact-reference"]["choices"]

    selected = tmp_path / "notes.txt"
    selected.write_text("UPLOADED_NOTES 原文", encoding="utf-8")
    preview = _session_review(app, client, "preview_local_artifact",
                              {"artifact-reference": text_ref, "artifact-upload": _upload(client, selected)})
    assert "UPLOADED_NOTES 原文" in preview["artifact-selected"]


def test_local_upload_button_refuses_forged_paths_on_unlaunched_blocks(tmp_path, monkeypatch):
    import asyncio
    from gradio import processing_utils
    from gradio.context import LocalContext

    from agent_trajviz.insight.ui.local_artifact_upload import LocalUploadButton

    uploads = tmp_path / "uploads"
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(uploads))
    secret = tmp_path / "server" / "secret.json"
    secret.parent.mkdir()
    secret.write_text('{"secret": true}', encoding="utf-8")
    uploaded = uploads / "0" / "ok.json"
    uploaded.parent.mkdir(parents=True)
    uploaded.write_text('{"ok": true}', encoding="utf-8")
    with gr.Blocks() as blocks:
        button = LocalUploadButton("Upload", type="filepath")
    assert not blocks.has_launched
    blocks.upload_file_set.add(str(uploaded))

    def move(path):
        return asyncio.run(processing_utils.async_move_files_to_cache(
            {"path": str(path), "meta": {"_type": "gradio.FileData"}}, button, check_in_upload_folder=True))

    token = LocalContext.blocks.set(blocks)
    try:
        with pytest.raises(gr.Error, match="Choose a local file"):
            move(secret)
        assert move(uploaded)["path"] == str(uploaded)
    finally:
        LocalContext.blocks.reset(token)


def test_all_dashboard_upload_inputs_use_local_upload_guards():
    from agent_trajviz.dashboard import converge_app, insight_app
    from agent_trajviz.insight.ui.local_artifact_upload import LocalArtifactUpload, LocalUploadButton

    for app in (insight_app(allow_server_paths=False), converge_app()):
        for block in app.blocks.values():
            if isinstance(block, gr.File) and getattr(block, "interactive", True) is not False:
                assert isinstance(block, LocalArtifactUpload), f"Unprotected gr.File input: {block.label!r}"
            if isinstance(block, gr.UploadButton):
                assert isinstance(block, LocalUploadButton), f"Unprotected gr.UploadButton input: {block.label!r}"
