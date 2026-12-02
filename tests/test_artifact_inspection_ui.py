"""Workflow inventory and preview actions through the dashboard's session state."""
from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import gradio as gr
import pytest
from gradio_client import Client
from PIL import Image, PngImagePlugin

import agent_trajviz as tv
from agent_trajviz.i18n import validate_catalog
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
    assert "No recorded artifact references" in empty["artifact-results"]
    assert empty["artifact-preview"]["interactive"] is False
    invalid = _session_review(app, client, "inspect_artifacts", {"artifact-position": 2105})
    assert "Choose a valid Workflow position" in invalid["artifact-status"]
    assert _download(app, client)[2] == original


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
    assert "different media type" in _session_review(app, viewer, "preview_local_artifact",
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
