"""Bounded media derivatives preserve playable content and discard source metadata."""

from __future__ import annotations

import builtins
import io
import json
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import wave

import pytest

from agent_trajviz.insight import artifact_media as media


def _wave_chunk(kind: bytes, data: bytes) -> bytes:
    return kind + struct.pack("<I", len(data)) + data + (b"\x00" if len(data) % 2 else b"")


def _riff(*chunks: bytes) -> bytes:
    body = b"WAVE" + b"".join(chunks)
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _format(*, channels: int = 1, rate: int = 8_000, format_tag: int = 1, bits: int = 16,
            bytes_per_frame: int | None = None) -> bytes:
    block = channels * (bits // 8) if bytes_per_frame is None else bytes_per_frame
    return _wave_chunk(b"fmt ", struct.pack("<HHIIHH", format_tag, channels, rate, rate * block, block, bits))


def _box(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I4s", len(data) + 8, kind) + data


def _minimal_mp4() -> bytes:
    return _box(b"ftyp", b"isom\x00\x00\x00\x00") + _box(b"moov", b"placeholder") + _box(b"mdat", b"placeholder")


@pytest.mark.parametrize("channels,rate", [(1, 8_000), (2, 48_000)])
def test_wave_rebuilds_canonical_header_and_keeps_only_pcm_samples(channels, rate, monkeypatch):
    samples = struct.pack("<hhhh", -8_100, 17, 240, 1_254) * channels
    fmt = _format(channels=channels, rate=rate)
    chosen = _riff(_wave_chunk(b"bext", b"PRIVATE_BWF"), fmt, _wave_chunk(b"LIST", b"INFO location"),
                   _wave_chunk(b"data", samples), _wave_chunk(b"JUNK", b"tail"))

    def forbidden(*args, **kwargs):
        pytest.fail("WAV preview does not open a path, socket or subprocess")

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", forbidden)
        patch.setattr(Path, "open", forbidden)
        patch.setattr(socket, "socket", forbidden)
        patch.setattr(subprocess, "Popen", forbidden)
        result, fields = media.build_media_derivative(chosen, "audio/wav")
    assert result == _riff(fmt, _wave_chunk(b"data", samples))
    assert fields == {"transform_profile": "trajviz_wave_pcm_preview_v1", "metadata_stripped": True,
                      "metadata_items": 3, "duration_s": 4 / rate, "sample_rate": rate, "channels": channels}
    with wave.open(io.BytesIO(result), "rb") as decoded:
        assert decoded.getparams()[:4] == (channels, 2, rate, 4)
        assert decoded.readframes(4) == samples


@pytest.mark.parametrize(("chosen", "status", "reason"), [
    (b"not RIFF", "invalid_bytes", "invalid_wave_header"),
    (_riff(_format(), _wave_chunk(b"data", b"s0")) + b"other-data", "invalid_bytes", "invalid_wave_size"),
    (_riff(_format(), b"data\x20\x00\x00\x00"), "invalid_bytes", "truncated_wave_chunk"),
    (_riff(_format(), _format(), _wave_chunk(b"data", b"s0")), "invalid_bytes", "invalid_wave_format"),
    (_riff(_wave_chunk(b"data", b"s0"), _format()), "invalid_bytes", "invalid_wave_samples"),
    (_riff(_format(), _wave_chunk(b"data", b"s")), "invalid_bytes", "invalid_wave_alignment"),
    (_riff(_format(bytes_per_frame=1), _wave_chunk(b"data", b"s0")), "invalid_bytes", "invalid_wave_alignment"),
    (_riff(_format(format_tag=3), _wave_chunk(b"data", b"s0")), "unsupported_preview", "unsupported_wave_encoding"),
    (_riff(_format(bits=24), _wave_chunk(b"data", b"s0")), "unsupported_preview", "unsupported_wave_format"),
    (_riff(_format(channels=4), _wave_chunk(b"data", b"s0")), "unsupported_preview", "unsupported_wave_format"),
    (_riff(_format(rate=96_000), _wave_chunk(b"data", b"s0")), "unsupported_preview", "unsupported_wave_format"),
    (_riff(_format(), _wave_chunk(b"data", b"")), "invalid_bytes", "invalid_wave_samples"),
    (_riff(_format(), _wave_chunk(b"data", b"s0"), _wave_chunk(b"data", b"s1")), "invalid_bytes", "invalid_wave_samples"),
    (_riff(*[_wave_chunk(b"JUNK", b"")] * 257), "size_limited", "wave_chunk_limit"),
])
def test_wave_rejects_malformed_or_unsupported_streams(chosen, status, reason):
    with pytest.raises(media.MediaPreviewError, match="^The selected media could not be previewed\\.$") as caught:
        media.build_media_derivative(chosen, "audio/wav")
    assert (caught.value.status, caught.value.reason_code) == (status, reason)


def test_wave_enforces_duration_and_selected_byte_limits():
    at_limit = _riff(_format(), _wave_chunk(b"data", b"\x00\x00" * 8_000 * media.MAX_MEDIA_SECONDS))
    assert media.build_media_derivative(at_limit, "audio/wav")[1]["duration_s"] == media.MAX_MEDIA_SECONDS
    beyond = _riff(_format(), _wave_chunk(b"data", b"\x00\x00" * (8_000 * media.MAX_MEDIA_SECONDS + 1)))
    with pytest.raises(media.MediaPreviewError) as caught:
        media.build_media_derivative(beyond, "audio/wav")
    assert caught.value.status == "size_limited" and caught.value.reason_code == "media_duration_or_preview_limit"
    with pytest.raises(media.MediaPreviewError) as caught:
        media.build_media_derivative(bytes(media.MAX_MEDIA_BYTES + 1), "video/mp4")
    assert caught.value.status == "size_limited" and caught.value.reason_code == "selected_byte_limit"


@pytest.mark.parametrize("chosen", [
    b"0000ftypisom",
    _minimal_mp4() + b"tail",
    _minimal_mp4() + _box(b"moov", b"second track declaration"),
    _minimal_mp4() + struct.pack(">I4sQ", 1, b"skip", 2**63),
    _box(b"ftyp", b"isom\x00\x00\x00\x00") + _box(b"moov", b"placeholder"),
])
def test_invalid_mp4_boxes_fail_before_native_tool_discovery(chosen, monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda name: pytest.fail("malformed MP4 reached decoder discovery"))
    with pytest.raises(media.MediaPreviewError) as caught:
        media.build_media_derivative(chosen, "video/mp4")
    assert caught.value.reason_code == "invalid_mp4_container"


def test_missing_decoder_has_a_fixed_unavailable_state(monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda name: None)
    with pytest.raises(media.MediaPreviewError) as caught:
        media.build_media_derivative(_minimal_mp4(), "video/mp4")
    assert (caught.value.status, caught.value.reason_code) == ("unsupported_preview", "video_decoder_unavailable")


def _probe_description(*, duration="0.5", width=64, height=48, fps="8/1", audio=()) -> dict:
    return {"format": {"duration": duration}, "streams": [
        {"index": 0, "codec_type": "video", "codec_name": "h264", "width": width, "height": height,
         "duration": duration, "avg_frame_rate": fps, "r_frame_rate": fps}, *audio]}


@pytest.mark.parametrize(("description", "reason"), [
    (_probe_description(duration="1e99999999"), "invalid_video_duration"),
    (_probe_description(duration="20.000001"), "media_duration_or_preview_limit"),
    (_probe_description(width=4_096, height=2_160), "video_dimension_limit"),
    (_probe_description(fps="61/1"), "video_frame_rate_limit"),
    (_probe_description(fps="0/0"), "invalid_video_frame_rate"),
    (_probe_description(audio=({"index": 1, "codec_type": "audio", "codec_name": "mp3"},)), "unsupported_mp4_tracks"),
    (_probe_description(audio=({"index": 1, "codec_type": "audio", "codec_name": "aac", "channels": 6,
                                "sample_rate": "48000"},)), "unsupported_mp4_audio"),
    ({"format": {}, "streams": [{}] * 5}, "video_stream_limit"),
])
def test_invalid_probe_bounds_stop_before_video_encoding(monkeypatch, description, reason):
    monkeypatch.setattr(media.shutil, "which", lambda program: "/available/" + program)

    def probe(program, arguments, source, *, output):
        assert program.endswith("ffprobe")
        assert source.read_bytes() == _minimal_mp4()
        output.write(json.dumps(description).encode())

    monkeypatch.setattr(media, "_run_tool", probe)
    with pytest.raises(media.MediaPreviewError) as caught:
        media.build_media_derivative(_minimal_mp4(), "video/mp4")
    assert caught.value.reason_code == reason


@pytest.mark.parametrize(("error", "status", "reason"), [
    (subprocess.TimeoutExpired("private-token", 10), "size_limited", "video_decode_deadline"),
    (subprocess.CalledProcessError(1, "private-token", stderr=b"recorded secret"), "invalid_bytes", "video_decode_failed"),
    (FileNotFoundError("/path/secret"), "unsupported_preview", "video_decoder_unavailable"),
])
def test_native_process_failures_reveal_no_input_or_decoder_details(error, status, reason, monkeypatch):
    monkeypatch.setattr(media.shutil, "which", lambda program: "/available/" + program)

    def failed(*args, **kwargs):
        raise error

    monkeypatch.setattr(media.subprocess, "run", failed)
    with pytest.raises(media.MediaPreviewError, match="^The selected media could not be previewed\\.$") as caught:
        media.build_media_derivative(_minimal_mp4(), "video/mp4")
    assert (caught.value.status, caught.value.reason_code) == (status, reason)
    assert caught.value.__suppress_context__


@pytest.fixture(scope="module")
def native_video_tools():
    video = shutil.which("ffmpeg")
    probe = shutil.which("ffprobe")
    if not video or not probe:
        pytest.skip("FFmpeg and ffprobe are optional")
    for tool in (video, probe):
        result = subprocess.run([tool, "-hide_banner", "-protocols"], capture_output=True, check=True, timeout=10)
        if b"fd" not in {line.strip() for line in result.stdout.splitlines()}:
            pytest.skip("This FFmpeg build lacks the seekable fd protocol")
    options = subprocess.run([video, "-hide_banner", "-encoders"], capture_output=True, check=True, timeout=10)
    if b"libx264" not in options.stdout:
        pytest.skip("This FFmpeg build lacks the H.264 preview encoder")
    return video, probe


@pytest.mark.parametrize(("faststart", "with_audio"), [(False, False), (True, True)])
def test_mp4_transcodes_both_index_layouts_and_discards_source_metadata(native_video_tools, tmp_path, monkeypatch,
                                                                      faststart, with_audio):
    ffmpeg, ffprobe = native_video_tools
    selected_path = tmp_path / "synthetic-local-source.mp4"
    chapter = tmp_path / "chapter-metadata.txt"
    chapter.write_text(";FFMETADATA1\n[CHAPTER]\nTIMEBASE=1/1000\nSTART=0\nEND=500\ntitle=PRIVATE_CHAPTER\n")
    canary = b"PRIVATE_VIDEO_USER_DATA"
    inputs = ["-f", "lavfi", "-i", "testsrc2=d=0.5:s=64x48:r=24"]
    stream_maps = ["-map", "0:v:0"]
    if with_audio:
        inputs.extend(("-f", "lavfi", "-i", "sine=frequency=400:sample_rate=32000:duration=0.5"))
        stream_maps.extend(("-map", "1:a:0", "-c:a", "aac"))
    chapter_index = "2" if with_audio else "1"
    inputs.extend(("-f", "ffmetadata", "-i", str(chapter)))
    source_options = ["-map_chapters", chapter_index, "-metadata", "comment=PRIVATE_COMMENT",
                      "-pix_fmt", "yuv420p", "-c:v", "libx264",
                      "-bsf:v", f"h264_metadata=sei_user_data=12345678123456781234567812345678+{canary.decode()}"]
    if faststart:
        source_options.extend(("-movflags", "+faststart"))
    subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-v", "error", *inputs, *stream_maps,
                    *source_options, "-f", "mp4", str(selected_path)], check=True, timeout=10)
    selected = selected_path.read_bytes()
    assert (selected.index(b"moov") < selected.index(b"mdat")) is faststart
    assert all(marker in selected for marker in (canary, b"PRIVATE_COMMENT", b"PRIVATE_CHAPTER"))

    real_run = subprocess.run
    calls = []

    def isolated(argv, *, stdin, stdout, stderr, check, timeout, env):
        calls.append(argv)
        assert Path(argv[0]).is_absolute()
        assert argv[argv.index("-i") + 1] == "fd:"
        assert argv[argv.index("-protocol_whitelist") + 1] == "fd"
        assert argv[argv.index("-enable_drefs") + 1] == "0"
        assert argv[argv.index("-use_absolute_path") + 1] == "0"
        assert stderr == subprocess.DEVNULL and check and 0 < timeout <= 10
        assert "FFREPORT" not in env and "HTTP_PROXY" not in env
        assert selected_path.name not in " ".join(argv) and stdin.seekable()
        return real_run(argv, stdin=stdin, stdout=stdout, stderr=stderr, check=check, timeout=timeout, env=env)

    with monkeypatch.context() as patch:
        patch.setenv("FFREPORT", "private-user-report")
        patch.setenv("HTTP_PROXY", "https://example.invalid")
        patch.setattr(media.subprocess, "run", isolated)
        result, info = media.build_media_derivative(selected, "video/mp4")
    assert len(calls) == 3
    assert result.index(b"moov") < result.index(b"mdat")
    assert all(marker not in result for marker in (canary, b"PRIVATE_COMMENT", b"PRIVATE_CHAPTER"))
    assert info["duration_s"] == pytest.approx(0.5, abs=0.08)
    assert (info["width"], info["height"]) == (64, 48)
    assert info["has_audio"] is with_audio
    assert info["frame_rate"] <= media.MAX_PREVIEW_FPS and info["metadata_stripped"]
    path = tmp_path / "derivative.mp4"
    path.write_bytes(result)
    decoded = real_run([ffprobe, "-v", "error", "-show_chapters", "-show_streams", "-of", "json", str(path)],
                       check=True, capture_output=True, timeout=10)
    observed = json.loads(decoded.stdout)
    assert observed["chapters"] == []
    assert [(s["codec_type"], s["codec_name"]) for s in observed["streams"]] == (
        [("video", "h264"), ("audio", "aac")] if with_audio else [("video", "h264")])
