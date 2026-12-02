"""Build capped, metadata-free media previews from explicitly selected bytes."""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile
from typing import IO, Any

from ..errors import TrajVizError

MAX_MEDIA_BYTES = 8_388_608
MAX_MEDIA_PREVIEW_BYTES = 4_194_304
MAX_MEDIA_SECONDS = 20
MAX_INPUT_PIXELS = 1920 * 1080
MAX_INPUT_EDGE = 1920
MAX_PREVIEW_WIDTH = 1280
MAX_PREVIEW_HEIGHT = 720
MAX_INPUT_FPS = 60
MAX_PREVIEW_FPS = 15
_MAX_STREAMS = 4
_MAX_CONTAINER_ENTRIES = 256
_MAX_PROBE_BYTES = 16_384
_DECODE_TIMEOUT = 10
_WAVE_FORMAT = struct.Struct("<HHIIHH")
_MEDIA_NUMBER = re.compile(r"[0-9]{1,12}(?:[./][0-9]{1,12})?")
_VIDEO_INPUT = ("-protocol_whitelist", "fd", "-f", "mov", "-enable_drefs", "0", "-use_absolute_path", "0",
                "-max_streams", str(_MAX_STREAMS), "-max_pixels", str(MAX_INPUT_PIXELS), "-threads", "1", "-i", "fd:")


class MediaPreviewError(TrajVizError, ValueError):
    """A fixed message and bounded reason for a failed media preview."""

    def __init__(self, status: str, reason_code: str) -> None:
        self.status = status
        self.reason_code = reason_code
        super().__init__("The selected media could not be previewed.")


def _need(condition: bool, reason: str, *, status: str = "invalid_bytes") -> None:
    if not condition:
        raise MediaPreviewError(status, reason)


def _wav(data: bytes) -> tuple[bytes, dict[str, Any]]:
    _need(len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE", "invalid_wave_header")
    _need(struct.unpack_from("<I", data, 4)[0] + 8 == len(data), "invalid_wave_size")
    offset = 12
    fmt = None
    sample_range = None
    metadata_items = entries = 0
    while offset < len(data):
        _need(offset + 8 <= len(data), "truncated_wave_chunk")
        kind, size = struct.unpack_from("<4sI", data, offset)
        start, end = offset + 8, offset + 8 + size
        offset = end + (size & 1)
        _need(offset <= len(data), "truncated_wave_chunk")
        entries += 1
        _need(entries <= _MAX_CONTAINER_ENTRIES, "wave_chunk_limit", status="size_limited")
        if kind == b"fmt ":
            _need(fmt is None and sample_range is None and size >= _WAVE_FORMAT.size, "invalid_wave_format")
            fmt = _WAVE_FORMAT.unpack_from(data, start)
            _need(fmt[0] == 1, "unsupported_wave_encoding", status="unsupported_preview")
            _need(size == 16 or size == 18 and data[start + 16:end] == b"\x00\x00", "invalid_wave_format")
        elif kind == b"data":
            _need(fmt is not None and sample_range is None and size > 0, "invalid_wave_samples")
            sample_range = start, end
        else:
            metadata_items += 1
    _need(fmt is not None and sample_range is not None, "invalid_wave_samples")
    assert fmt is not None and sample_range is not None
    encoding, channels, rate, byte_rate, block, bits = fmt
    _need(channels in (1, 2) and 8_000 <= rate <= 48_000 and bits == 16,
          "unsupported_wave_format", status="unsupported_preview")
    start, end = sample_range
    size = end - start
    _need(block == channels * 2 and byte_rate == block * rate and size % block == 0, "invalid_wave_alignment")
    _need(size <= byte_rate * MAX_MEDIA_SECONDS and size + 44 <= MAX_MEDIA_PREVIEW_BYTES,
          "media_duration_or_preview_limit", status="size_limited")
    result = (b"RIFF" + struct.pack("<I", size + 36) + b"WAVEfmt " + struct.pack("<I", _WAVE_FORMAT.size)
              + _WAVE_FORMAT.pack(encoding, channels, rate, byte_rate, block, bits)
              + b"data" + struct.pack("<I", size) + data[start:end])
    return result, {"transform_profile": "trajviz_wave_pcm_preview_v1", "metadata_stripped": True,
                    "metadata_items": metadata_items, "duration_s": size / byte_rate,
                    "sample_rate": rate, "channels": channels}


def _mp4_boxes(data: bytes, *, derivative: bool = False) -> None:
    """Bound top-level box parsing before the fixed MOV demuxer handles track internals."""
    offset = 0
    boxes: list[bytes] = []
    while offset < len(data):
        _need(offset + 8 <= len(data), "invalid_mp4_container")
        size, kind = struct.unpack_from(">I4s", data, offset)
        head = 8
        if size == 1:
            _need(offset + 16 <= len(data), "invalid_mp4_container")
            size = struct.unpack_from(">Q", data, offset + 8)[0]
            head = 16
        elif size == 0:
            _need(kind == b"mdat", "invalid_mp4_container")
            size = len(data) - offset
        _need(head <= size <= len(data) - offset, "invalid_mp4_container")
        if kind == b"ftyp":
            _need(not boxes and 8 <= size - head <= 1024 and (size - head) % 4 == 0, "invalid_mp4_container")
        if kind in {b"mdat", b"moov"}:
            _need(size > head, "invalid_mp4_container")
        boxes.append(kind)
        _need(len(boxes) <= _MAX_CONTAINER_ENTRIES, "video_box_limit", status="size_limited")
        offset += size
    _need(bool(boxes) and boxes[0] == b"ftyp" and boxes.count(b"moov") == 1 and b"mdat" in boxes, "invalid_mp4_container")
    if derivative:
        _need(set(boxes) <= {b"ftyp", b"moov", b"free", b"mdat"} and boxes.index(b"moov") < boxes.index(b"mdat"),
              "invalid_mp4_derivative")


def _decoder_env() -> dict[str, str]:
    # Native tools need no provider env, paths or FFREPORT logging. Windows
    # needs SystemRoot for DLL search; the tool executable path is absolute.
    env = {"PATH": os.defpath, "LC_ALL": "C"}
    if os.name == "nt" and "SYSTEMROOT" in os.environ:
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


def _run_tool(program: str, arguments: tuple[str, ...], source: Path, *, output: IO[bytes] | int = subprocess.DEVNULL) -> None:
    # A seekable stdin handles both head and tail MP4 indexes. Neither binary
    # sees an input filename. The sole input protocol is fd, and the MOV
    # demuxer's external references are explicitly disabled.
    try:
        with source.open("rb") as selected:
            subprocess.run((program, *arguments), stdin=selected, stdout=output, stderr=subprocess.DEVNULL,
                           check=True, timeout=_DECODE_TIMEOUT, env=_decoder_env())
    except subprocess.TimeoutExpired:
        raise MediaPreviewError("size_limited", "video_decode_deadline") from None
    except subprocess.CalledProcessError:
        raise MediaPreviewError("invalid_bytes", "video_decode_failed") from None
    except OSError:
        raise MediaPreviewError("unsupported_preview", "video_decoder_unavailable") from None


@dataclass(frozen=True)
class _VideoTrack:
    index: int
    audio_index: int | None
    width: int
    height: int
    duration: Fraction
    fps: Fraction
    streams: int


def _positive_fraction(raw: Any, *, reason: str) -> Fraction:
    _need(isinstance(raw, str) and _MEDIA_NUMBER.fullmatch(raw) is not None, reason)
    try:
        value = Fraction(raw)
    except (ValueError, ZeroDivisionError, OverflowError):
        raise MediaPreviewError("invalid_bytes", reason) from None
    _need(value > 0, reason)
    return value


def _track_index(row: dict[str, Any]) -> int:
    index = row.get("index")
    _need(type(index) is int and 0 <= index < _MAX_STREAMS, "invalid_video_stream_index")
    assert type(index) is int
    return index


def _probe(program: str, source: Path, report: Path) -> _VideoTrack:
    fields = ("format=duration:stream=index,codec_type,codec_name,width,height,duration,"
              "avg_frame_rate,r_frame_rate,sample_rate,channels:stream_disposition=attached_pic")
    arguments = ("-hide_banner", "-v", "error", "-max_alloc", "67108864", "-show_entries", fields,
                 "-of", "json", *_VIDEO_INPUT)
    with report.open("w+b") as output:
        _run_tool(program, arguments, source, output=output)
        output.seek(0)
        content = output.read(_MAX_PROBE_BYTES + 1)
    _need(len(content) <= _MAX_PROBE_BYTES, "video_probe_limit", status="size_limited")
    try:
        info = json.loads(content)
    except (UnicodeError, ValueError, RecursionError):
        raise MediaPreviewError("invalid_bytes", "invalid_video_probe") from None
    _need(isinstance(info, dict) and isinstance(info.get("streams"), list)
          and isinstance(info.get("format"), dict), "invalid_video_probe")
    streams = info["streams"]
    _need(0 < len(streams) <= _MAX_STREAMS, "video_stream_limit", status="size_limited")
    _need(all(isinstance(row, dict) and isinstance(row.get("disposition", {}), dict) for row in streams),
          "invalid_video_probe")
    used = {_track_index(row) for row in streams}
    _need(len(used) == len(streams), "invalid_video_stream_index")
    videos = [row for row in streams if row.get("codec_type") == "video" and not row.get("disposition", {}).get("attached_pic")]
    sounds = [row for row in streams if row.get("codec_type") == "audio"]
    _need(len(videos) == 1 and videos[0].get("codec_name") == "h264" and len(sounds) <= 1
          and all(row.get("codec_name") == "aac" for row in sounds), "unsupported_mp4_tracks", status="unsupported_preview")
    duration = _positive_fraction(info["format"].get("duration"), reason="invalid_video_duration")
    _need(duration <= MAX_MEDIA_SECONDS, "media_duration_or_preview_limit", status="size_limited")
    video = videos[0]
    width, height = video.get("width"), video.get("height")
    _need(type(width) is int and type(height) is int and width >= 2 and height >= 2, "invalid_video_dimensions")
    _need(max(width, height) <= MAX_INPUT_EDGE and width * height <= MAX_INPUT_PIXELS,
          "video_dimension_limit", status="size_limited")
    fps = _positive_fraction(video.get("avg_frame_rate"), reason="invalid_video_frame_rate")
    nominal = _positive_fraction(video.get("r_frame_rate"), reason="invalid_video_frame_rate")
    _need(max(fps, nominal) <= MAX_INPUT_FPS, "video_frame_rate_limit", status="size_limited")
    for row in (video, *sounds):
        if row.get("duration") not in (None, "N/A"):
            track_duration = _positive_fraction(row["duration"], reason="invalid_video_duration")
            _need(track_duration <= MAX_MEDIA_SECONDS, "media_duration_or_preview_limit", status="size_limited")
    if sounds:
        sound = sounds[0]
        rate = _positive_fraction(sound.get("sample_rate"), reason="invalid_video_audio")
        _need(type(sound.get("channels")) is int and sound["channels"] in (1, 2) and 8_000 <= rate <= 48_000,
              "unsupported_mp4_audio", status="unsupported_preview")
    return _VideoTrack(_track_index(video), _track_index(sounds[0]) if sounds else None,
                       width, height, duration, fps, len(streams))


def _encode(program: str, source: Path, output: Path, video: _VideoTrack) -> None:
    scale = min(1.0, MAX_PREVIEW_WIDTH / video.width, MAX_PREVIEW_HEIGHT / video.height)
    width = max(2, int(video.width * scale) // 2 * 2)
    height = max(2, int(video.height * scale) // 2 * 2)
    fps = min(video.fps, Fraction(MAX_PREVIEW_FPS))
    video_filter = f"fps={fps},scale={width}:{height},setsar=1,sidedata=mode=delete"
    audio = ("-an",) if video.audio_index is None else (
        "-map", f"0:{video.audio_index}", "-af", "asidedata=mode=delete",
        "-c:a", "aac", "-b:a", "96k", "-ar", "48000",
    )
    common = ("-nostdin", "-hide_banner", "-loglevel", "error", "-xerror", "-max_alloc", "67108864",
              "-filter_threads", "1", "-noautorotate", *_VIDEO_INPUT)
    # Decode/re-encode the selected streams. The output has no copied
    # metadata, arbitrary supplemental H.264 NAL units or ancillary tracks.
    _run_tool(program, (*common, "-map", f"0:{video.index}", "-sn", "-dn", *audio,
                        "-map_metadata", "-1", "-map_metadata:s", "-1", "-map_chapters", "-1",
                        "-vf", video_filter, "-pix_fmt", "yuv420p", "-c:v", "libx264", "-threads", "1",
                        "-preset", "veryfast", "-profile:v", "baseline", "-level:v", "3.1",
                        "-maxrate", "1200k", "-bufsize", "1200k", "-bsf:v", "filter_units=remove_types=6",
                        "-t", str(MAX_MEDIA_SECONDS), "-frames:v", str(MAX_MEDIA_SECONDS * MAX_PREVIEW_FPS),
                        "-fs", str(MAX_MEDIA_PREVIEW_BYTES), "-movflags", "+faststart", "-f", "mp4", str(output)), source)


def _mp4(data: bytes) -> tuple[bytes, dict[str, Any]]:
    _mp4_boxes(data)
    ffmpeg, ffprobe = shutil.which("ffmpeg"), shutil.which("ffprobe")
    _need(ffmpeg is not None and ffprobe is not None, "video_decoder_unavailable", status="unsupported_preview")
    assert ffmpeg is not None and ffprobe is not None
    ffmpeg, ffprobe = str(Path(ffmpeg).resolve()), str(Path(ffprobe).resolve())
    try:
        with tempfile.TemporaryDirectory(prefix="trajviz-media-") as directory:
            root = Path(directory)
            source, output, report = root / "input.bin", root / "preview.mp4", root / "probe.json"
            source.write_bytes(data)
            original = _probe(ffprobe, source, report)
            _encode(ffmpeg, source, output, original)
            with output.open("rb") as result:
                body = result.read(MAX_MEDIA_PREVIEW_BYTES + 1)
            _need(len(body) <= MAX_MEDIA_PREVIEW_BYTES, "media_duration_or_preview_limit", status="size_limited")
            _mp4_boxes(body, derivative=True)
            preview = _probe(ffprobe, output, report)
    except OSError:
        raise MediaPreviewError("invalid_bytes", "media_preview_unavailable") from None
    has_audio = preview.audio_index is not None
    _need(preview.streams == 1 + has_audio and has_audio == (original.audio_index is not None)
          and preview.width <= MAX_PREVIEW_WIDTH and preview.height <= MAX_PREVIEW_HEIGHT
          and preview.fps <= MAX_PREVIEW_FPS, "invalid_mp4_derivative")
    return body, {"transform_profile": "trajviz_h264_mp4_preview_v1", "metadata_stripped": True,
                  "duration_s": float(preview.duration), "width": preview.width, "height": preview.height,
                  "has_audio": has_audio, "frame_rate": float(preview.fps)}


def build_media_derivative(data: bytes, mime: str) -> tuple[bytes, dict[str, Any]]:
    """Return browser-playable bytes and observed preview metadata for an explicit media selection."""
    _need(type(data) is bytes and type(mime) is str, "invalid_media_selection")
    _need(len(data) <= MAX_MEDIA_BYTES, "selected_byte_limit", status="size_limited")
    if mime == "audio/wav":
        return _wav(data)
    if mime == "video/mp4":
        return _mp4(data)
    raise MediaPreviewError("unsupported_preview", "unsupported_media_type")
