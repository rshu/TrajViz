"""Local media playback and source selection through actual dashboard HTTP events."""

from __future__ import annotations

import base64
from html import unescape
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import wave

import gradio as gr
from gradio_client import Client
import httpx
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import validate_catalog
from agent_trajviz.insight import artifact_media
from test_analysis_bundle_ui import _upload
from test_artifact_media import _format, _minimal_mp4, _riff, _wave_chunk
from test_artifact_media import native_video_tools as native_video_tools
from test_tasks_workflow_http import _download, _function, _key, _load, tasks_dashboard as tasks_dashboard

_LAST = 2104
_MANUAL = 2100
_WITHOUT_ARTIFACT = 2101
_FOLLOW = {"artifact-follow-selected": True}


def _http_event(app, client, name, values=None):
    """Dispatch Gradio's real queue request and read the session event stream."""
    callback = _function(app, name)
    index = next(key for key, candidate in app.fns.items() if candidate is callback)
    values = values or {}
    inputs = [None if isinstance(component, gr.State) else values.get(_key(component, i), component.value)
              for i, component in enumerate(callback.inputs)]
    base = app.local_url.rstrip("/")
    response = httpx.post(base + "/gradio_api/queue/join", json={
        "data": inputs, "event_data": None, "fn_index": index, "trigger_id": None, "session_hash": client.session_hash,
    }, timeout=60)
    response.raise_for_status()
    identifier = response.json()["event_id"]
    with httpx.stream("GET", base + "/gradio_api/queue/data", params={"session_hash": client.session_hash}, timeout=60) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data: "):
                continue
            message = json.loads(line[6:])
            if message.get("event_id") == identifier and message.get("msg") == "process_completed":
                assert message["success"], message.get("output")
                return {_key(component, i): value for i, (component, value) in
                        enumerate(zip(callback.outputs, message["output"]["data"], strict=True))}
    raise AssertionError(f"No served completion for {name}")


def _source(tmp_path, *, name="mixed-artifacts"):
    steps = [{"role": "user" if point == 0 else "assistant",
              "text_preview": f"Synthetic event {point}",
              "tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}} for point in range(_LAST + 1)]
    steps[_MANUAL]["parts"] = [{"type": "file", "mime": "text/plain", "path": "manual-reference.txt"}]
    steps[_LAST]["parts"] = [
        {"type": "audio", "path": "https://invalid.example/never-open/audio.wav"},
        {"type": "video", "mime": "video/mp4", "path": "../never-open/recorded.mp4"},
        {"type": "audio", "hidden": True, "path": "hidden-location-canary.wav"},
        {"type": "video", "redacted": True, "path": "redacted-location-canary.mp4"},
        {"type": "audio", "path": "data:audio/wav;base64,RAW_RECORDED_CANARY"},
        {"type": "audio", "observability": "unknown", "path": "/never-open/unknown.wav"},
    ]
    recording = tv.Trajectory.from_steps(steps).to_dict()
    for step in recording["steps"]:
        step["index"] = 7
    path = tmp_path / f"{name}.json"
    path.write_text(json.dumps(recording), encoding="utf-8")
    return path


def _selection(output):
    markup = output["wf-detail-store"]
    return json.loads(unescape(markup.split("data-wf-navigation='", 1)[1].split("'", 1)[0]))


def _preview_payload(markup, tag, mime):
    player = markup.split(f"<{tag} ", 1)[1].split(">", 1)[0]
    assert 'controls preload="metadata"' in player and "autoplay" not in player
    assert 'data-artifact-media-error hidden role="status"' in markup
    source = re.search(r'\ssrc="data:' + re.escape(mime) + r';base64,([^"]+)"', player)
    assert source is not None and " src=" not in markup.split(f"<{tag} ", 1)[0]
    return base64.b64decode(source.group(1), validate=True)


def _preview(app, client, reference, value=None):
    return _http_event(app, client, "preview_local_artifact", {
        "artifact-reference": reference, "artifact-upload": value,
    })["artifact-selected"]


def _unchanged(value):
    return value.get("__type__") == "update" and "value" not in value and "value" not in value.get("props", {})


def test_media_panel_follows_exact_position_and_never_confuses_missing_bytes(tasks_dashboard, tmp_path, monkeypatch):
    validate_catalog()
    app = tasks_dashboard
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    snapshot = _source(tmp_path)
    assert {step["index"] for step in tv.load(snapshot).steps} == {7}
    for client in (a, b):
        _load(app, client, snapshot)
    before = _download(app, a)[2]["data"]
    assert before["usage"]["tokens"] > 20_000

    manual = _http_event(app, a, "inspect_artifacts", {"artifact-position": _MANUAL})
    assert "#tv-position-2100" in manual["artifact-results"]
    selected = _selection(_http_event(app, a, "go", {"Workflow position": _LAST}))
    assert selected["selected_position"] == _LAST and selected["total_steps"] == _LAST + 1
    follow = _http_event(app, a, "change_artifact_follow", {"artifact-position": _MANUAL, **_FOLLOW})
    table = follow["artifact-results"]
    assert follow["artifact-position"]["value"] == _LAST and not follow["artifact-position"]["interactive"]
    assert f'data-artifact-epoch="{selected["epoch"]}"' in table and "#tv-position-2104" in table
    assert "never-open/audio.wav" in table and "manual-reference.txt" not in table
    assert all(marker not in table for marker in (" src=", "hidden-location-canary", "redacted-location-canary", "RAW_RECORDED_CANARY"))
    choices = follow["artifact-reference"]["choices"]
    assert len(choices) == 6 and all("position 2104" in label for label, _ in choices)
    audio, video, hidden, redacted, inline, unknown = (value for _, value in choices)
    assert "Choose a local file to preview" in _preview(app, a, audio)

    waveform = tmp_path / "synthetic-local.wav"
    samples = struct.pack("<hhhh", -777, 225, -12, 17) * 1_000
    waveform.write_bytes(_riff(_format(), _wave_chunk(b"LIST", b"PRIVATE_SYNTHETIC_AUDIO_METADATA"), _wave_chunk(b"data", samples)))
    uploaded_wave = _upload(a, waveform)
    payload = _preview(app, a, audio, uploaded_wave)
    assert f'data-artifact-media-epoch="{selected["epoch"]}"' in payload
    assert 'data-artifact-media-position="2104" data-artifact-media-follow="true"' in payload
    assert "#tv-position-2104" in payload and "Part 1" in payload
    assert "invalid.example" not in payload and "../never-open/" not in payload
    audio_bytes = _preview_payload(payload, "audio", "audio/wav")
    assert b"PRIVATE_SYNTHETIC_AUDIO_METADATA" not in audio_bytes
    with wave.open(io.BytesIO(audio_bytes), "rb") as decoder:
        assert decoder.getframerate() == 8_000 and decoder.getnchannels() == 1 and decoder.readframes(4_000) == samples
    with pytest.raises(AssertionError, match="not in the list of choices"):
        _preview(app, b, audio, uploaded_wave)
    assert _unchanged(_preview(app, b, None, uploaded_wave))
    same_position = _http_event(app, a, "follow_artifact_selection", _FOLLOW)
    assert _unchanged(same_position["artifact-selected"])

    literal = tmp_path / "valid-but-wrong-media.txt"
    literal.write_text("This is a valid UTF-8 preview for a file reference.")
    mismatch = _preview(app, a, audio, _upload(a, literal))
    assert "different media type" in mismatch and "<audio " not in mismatch and "<pre>" not in mismatch
    for reference, explanation in ((hidden, "Hidden in the recording"), (redacted, "Redacted in the recording")):
        blocked = _http_event(app, a, "select_artifact_reference", {"artifact-reference": reference})
        assert not blocked["artifact-upload"]["interactive"] and not blocked["artifact-preview"]["interactive"]
        assert explanation in _preview(app, a, reference, uploaded_wave)
    for reference, explanation in ((inline, "without the media bytes"), (unknown, "does not say whether media is available")):
        result = _http_event(app, a, "select_artifact_reference", {"artifact-reference": reference})
        assert explanation in result["artifact-selected"] and result["artifact-upload"]["interactive"]

    missing = tmp_path / "removed.wav"
    missing.write_bytes(_riff(_format(), _wave_chunk(b"data", b"\x00\x00")))
    missing_handle = _upload(a, missing)
    Path(missing_handle["path"]).unlink()
    assert "selected file is unavailable" in _preview(app, a, audio, missing_handle)
    oversized = tmp_path / "oversize.wav"
    with oversized.open("wb") as sink:
        sink.truncate(artifact_media.MAX_MEDIA_BYTES + 1)
    assert "exceeds the preview limits" in _preview(app, a, audio, _upload(a, oversized))

    unavailable_video = tmp_path / "sdktest.mp4"
    unavailable_video.write_bytes(_minimal_mp4())
    tools = artifact_media.shutil.which
    with monkeypatch.context() as patch:
        patch.setattr(artifact_media.shutil, "which", lambda name: None if name in {"ffmpeg", "ffprobe"} else tools(name))
        unsupported = _preview(app, a, video, _upload(a, unavailable_video))
    assert "MP4 previews require a compatible local FFmpeg and FFprobe" in unsupported and "<video " not in unsupported

    _http_event(app, a, "go", {"Workflow position": _WITHOUT_ARTIFACT})
    blank = _http_event(app, a, "follow_artifact_selection", _FOLLOW)
    assert blank["artifact-position"]["value"] == _WITHOUT_ARTIFACT
    assert "No recorded artifact references" in blank["artifact-results"]
    assert blank["artifact-selected"] == "" and not blank["artifact-preview"]["interactive"]
    manual = _http_event(app, a, "change_artifact_follow", {"artifact-position": _WITHOUT_ARTIFACT, "artifact-follow-selected": False})
    assert manual["artifact-position"]["value"] == _MANUAL and manual["artifact-position"]["interactive"]
    assert "manual-reference.txt" in manual["artifact-results"]
    _http_event(app, a, "go", {"Workflow position": _LAST})
    ignored = _http_event(app, a, "follow_artifact_selection", {"artifact-follow-selected": False})
    assert _unchanged(ignored["artifact-results"])
    assert _download(app, a)[2]["data"] == _download(app, b)[2]["data"] == before

    # A fresh source, even with identical rows, has a new navigation epoch.
    _load(app, a, snapshot)
    with pytest.raises(AssertionError, match="not in the list of choices"):
        _preview(app, a, audio, uploaded_wave)
    assert _unchanged(_preview(app, a, None, uploaded_wave))
    independently = _http_event(app, b, "inspect_artifacts", {"artifact-position": _LAST})
    assert independently["artifact-position"]["value"] == _LAST
    assert f'data-artifact-epoch="{selected["epoch"]}"' not in independently["artifact-results"]


def test_served_video_control_contains_a_playable_local_derivative(tasks_dashboard, tmp_path, native_video_tools):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _source(tmp_path, name="video-artifacts"))
    inventory = _http_event(app, client, "inspect_artifacts", {"artifact-position": _LAST})
    _, video = inventory["artifact-reference"]["choices"][1]
    ffmpeg, ffprobe = native_video_tools
    movie = tmp_path / "synthetic-selected.mp4"
    subprocess.run([ffmpeg, "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=green:s=64x48:r=8:d=0.5",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-metadata", "comment=PRIVATE_LOCAL_INPUT",
                    "-f", "mp4", str(movie)], check=True, timeout=10)
    payload = _preview(app, client, video, _upload(client, movie))
    assert "#tv-position-2104" in payload and "Part 2" in payload
    assert 'data-artifact-media-follow="false"' in payload and "recorded.mp4" not in payload
    raw = _preview_payload(payload, "video", "video/mp4")
    assert b"PRIVATE_LOCAL_INPUT" not in raw and len(raw) <= artifact_media.MAX_MEDIA_PREVIEW_BYTES
    derivative = tmp_path / "served-derivative.mp4"
    derivative.write_bytes(raw)
    probe = subprocess.run([ffprobe, "-v", "error", "-show_entries", "format=duration:stream=codec_name,width,height",
                            "-of", "json", str(derivative)], capture_output=True, check=True, timeout=10)
    report = json.loads(probe.stdout)
    assert report["streams"] == [{"codec_name": "h264", "width": 64, "height": 48}]
    assert float(report["format"]["duration"]) == 0.5
