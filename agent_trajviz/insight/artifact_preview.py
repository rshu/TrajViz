"""Bounded byte-only raster derivatives and literal UTF-8 text previews.

Selected-file identity is independent of any recorded reference. Original
metadata never enters a generated PNG; no path, URL or source locator is read.
Pillow is imported only for supported, structurally bounded raster input.
Text control characters other than TAB, LF and CR are shown as Unicode
Control Pictures (for example ESC as U+241B).
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from importlib import import_module
import io
import re
import struct
from types import MappingProxyType
from typing import Any
import zlib

from ..errors import TrajVizError

MAX_ARTIFACT_BYTES = 8_388_608
MAX_SELECTED_BYTES = MAX_ARTIFACT_BYTES
MAX_TEXT_BYTES = 1_048_576
MAX_TEXT_CHARACTERS = 20_000
MAX_WIDTH = 4096
MAX_HEIGHT = 4096
MAX_PIXELS = 16_000_000
MAX_PREVIEW_EDGE = 1600
# Used when the PNG at MAX_PREVIEW_EDGE exceeds MAX_PREVIEW_BYTES, as for some
# detailed photos. Even incompressible RGBA at this edge (4,000,000 pixel bytes
# plus PNG overhead) fits MAX_PREVIEW_BYTES, so the retry is not refused.
FALLBACK_PREVIEW_EDGE = 1000
MAX_PREVIEW_PIXELS = 2_560_000
MAX_PREVIEW_BYTES = 4_194_304
MAX_METADATA_BYTES = 1_048_576
MAX_CHUNKS = 4096
MAX_JPEG_SCANS = 32
_PNG = b"\x89PNG\r\n\x1a\n"
_TEXT_MIMES = frozenset({"text/plain", "text/markdown", "text/x-log", "text/x-diff", "text/x-patch", "application/json"})
_CONTROLS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _control_picture(match: re.Match[str]) -> str:
    code = ord(match[0])
    return "\u2421" if code == 0x7F else chr(0x2400 + code)


class ArtifactPreviewError(TrajVizError, ValueError):
    """Invalid caller options, with no selected data in the fixed message."""

    def __init__(self) -> None:
        self.code = "invalid_artifact_preview_input"
        super().__init__("Invalid selected artifact preview input.")


def valid_expected_mime(value: object) -> bool:
    """Whether :func:`build_artifact_preview` accepts ``value`` as ``expected_mime``."""
    return isinstance(value, str) and len(value) <= 512 and not any(ord(char) < 32 or ord(char) == 127 for char in value)


@dataclass(frozen=True)
class ArtifactPreview:
    """Owned safe derivative/literal payload and separate selected-byte identity."""

    status: str
    reason_code: str | None
    original_sha256: str | None
    original_byte_size: int
    sniffed_mime: str | None
    preview_mime: str | None = None
    preview_sha256: str | None = None
    preview_bytes: bytes | None = field(default=None, repr=False)
    text: str | None = field(default=None, repr=False)
    text_truncated: bool = False
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def to_dict(self) -> dict[str, Any]:
        """Return metadata only; literal text and raster bytes are explicit payloads."""
        return {"status": self.status, "reason_code": self.reason_code,
            "original_sha256": self.original_sha256, "original_byte_size": self.original_byte_size,
            "sniffed_mime": self.sniffed_mime, "preview_mime": self.preview_mime,
            "preview_sha256": self.preview_sha256, "preview_byte_size": len(self.preview_bytes) if self.preview_bytes is not None else None,
            "text_truncated": self.text_truncated, "metadata": dict(self.metadata)}


class _Reject(Exception):
    def __init__(self, status: str, reason: str) -> None:
        self.status, self.reason = status, reason


def _need(condition: bool, reason: str, *, status: str = "invalid_bytes") -> None:
    if not condition:
        raise _Reject(status, reason)


def _dimensions(width: int, height: int) -> None:
    _need(width > 0 and height > 0, "invalid_image_dimensions")
    _need(width <= MAX_WIDTH and height <= MAX_HEIGHT and width * height <= MAX_PIXELS,
          "image_dimension_limit", status="size_limited")


def _png(data: bytes) -> tuple[bytes, dict[str, Any]]:
    _need(data.startswith(_PNG), "invalid_png_signature")
    position, chunks, metadata_bytes = 8, 0, 0
    width = height = color = bits = 0
    seen: set[bytes] = set()
    idat_ended = False
    palette_entries = 0
    metadata: dict[str, Any] = {"format": "PNG", "frames": 1, "metadata_items": 0, "metadata_bytes": 0,
        "exif_present": False, "icc_present": False, "text_metadata_items": 0, "additional_image_bytes_ignored": 0}
    clean = bytearray(_PNG)
    while position < len(data):
        _need(position + 12 <= len(data), "truncated_png_chunk")
        length = struct.unpack_from(">I", data, position)[0]
        end = position + 12 + length
        _need(end <= len(data), "truncated_png_chunk")
        kind = data[position + 4:position + 8]
        _need(all(65 <= char <= 90 or 97 <= char <= 122 for char in kind) and 65 <= kind[2] <= 90, "invalid_png_chunk")
        payload = data[position + 8:position + 8 + length]
        crc = struct.unpack_from(">I", data, position + 8 + length)[0]
        _need(zlib.crc32(payload, zlib.crc32(kind)) == crc, "invalid_png_crc")
        chunks += 1
        _need(chunks <= MAX_CHUNKS, "image_structure_limit", status="size_limited")
        _need(bool(seen) or kind == b"IHDR", "invalid_png_order")
        if kind in {b"acTL", b"fcTL", b"fdAT"}:
            raise _Reject("unsupported_preview", "multiple_or_animated_frames")
        if kind == b"IHDR":
            _need(not seen and length == 13, "invalid_png_header")
            width, height, bits, color, compression, filtering, interlace = struct.unpack(">IIBBBBB", payload)
            _dimensions(width, height)
            allowed = {0: {1, 2, 4, 8, 16}, 2: {8, 16}, 3: {1, 2, 4, 8}, 4: {8, 16}, 6: {8, 16}}
            _need(color in allowed and bits in allowed[color] and compression == filtering == 0 and interlace in {0, 1}, "invalid_png_header")
            _need(bits <= 8, "unsupported_png_bit_depth", status="unsupported_preview")
            metadata.update(original_width=width, original_height=height, source_bit_depth=bits)
        elif kind == b"PLTE":
            _need(kind not in seen and b"IDAT" not in seen and color in {2, 3, 6}
                  and 0 < length <= 768 and length % 3 == 0, "invalid_png_palette")
            palette_entries = length // 3
            _need(color != 3 or palette_entries <= 2**bits, "invalid_png_palette")
        elif kind == b"tRNS":
            _need(kind not in seen and b"IDAT" not in seen and (color == 0 and length == 2 or color == 2 and length == 6
                  or color == 3 and 0 < length <= palette_entries), "invalid_png_transparency")
        elif kind == b"IDAT":
            _need(not idat_ended and (color != 3 or palette_entries > 0), "invalid_png_order")
        elif kind == b"IEND":
            _need(length == 0 and b"IDAT" in seen and end == len(data), "invalid_png_end")
        elif kind[0] & 32 == 0:
            raise _Reject("unsupported_preview", "unsupported_png_critical_chunk")
        else:
            metadata_bytes += length
            metadata["metadata_items"] += 1
            metadata["text_metadata_items"] += kind in {b"tEXt", b"zTXt", b"iTXt"}
            metadata["exif_present"] |= kind == b"eXIf"
            metadata["icc_present"] |= kind == b"iCCP"
            _need(metadata_bytes <= MAX_METADATA_BYTES, "image_metadata_limit", status="size_limited")
        if kind in {b"IHDR", b"PLTE", b"tRNS", b"IDAT", b"IEND"}:
            clean.extend(data[position:end])
        if b"IDAT" in seen and kind != b"IDAT":
            idat_ended = True
        seen.add(kind)
        position = end
    _need(b"IEND" in seen, "truncated_png_end")
    metadata["metadata_bytes"] = metadata_bytes
    return bytes(clean), metadata


def _jpeg(data: bytes) -> tuple[bytes, dict[str, Any]]:
    _need(data.startswith(b"\xff\xd8"), "invalid_jpeg_signature")
    position, segments, scans, metadata_bytes = 2, 0, 0, 0
    frame_seen = multi_picture = False
    metadata: dict[str, Any] = {"format": "JPEG", "frames": 1, "metadata_items": 0, "metadata_bytes": 0,
        "exif_present": False, "icc_present": False, "text_metadata_items": 0, "additional_image_bytes_ignored": 0}
    clean = bytearray(b"\xff\xd8")
    while position < len(data):
        _need(data[position] == 255, "invalid_jpeg_marker")
        while position < len(data) and data[position] == 255:
            position += 1
        _need(position < len(data), "truncated_jpeg_marker")
        marker = data[position]
        position += 1
        segments += 1
        _need(segments <= MAX_CHUNKS, "image_structure_limit", status="size_limited")
        if marker == 0xD9:
            # A multi-picture (MPF) file, such as a phone photo with a depth
            # or gain map, appends its other images after the primary image's
            # EOI. Only the primary image is decoded; the appended bytes are
            # never parsed or copied. Other trailing bytes stay invalid.
            _need(frame_seen and scans > 0 and (position == len(data) or multi_picture), "invalid_jpeg_end")
            clean.extend(b"\xff\xd9")
            metadata.update(metadata_bytes=metadata_bytes, additional_image_bytes_ignored=len(data) - position)
            return bytes(clean), metadata
        _need(marker not in {0, 1, 0xD8} and not 0xD0 <= marker <= 0xD7, "invalid_jpeg_marker")
        _need(position + 2 <= len(data), "truncated_jpeg_segment")
        length = struct.unpack_from(">H", data, position)[0]
        _need(length >= 2 and position + length <= len(data), "truncated_jpeg_segment")
        payload = data[position + 2:position + length]
        segment = bytes((255, marker)) + data[position:position + length]
        position += length
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            metadata_bytes += len(payload)
            metadata["metadata_items"] += 1
            metadata["exif_present"] |= marker == 0xE1 and payload.startswith(b"Exif\x00\x00")
            metadata["icc_present"] |= marker == 0xE2 and payload.startswith(b"ICC_PROFILE\x00")
            metadata["text_metadata_items"] += marker == 0xFE
            _need(metadata_bytes <= MAX_METADATA_BYTES, "image_metadata_limit", status="size_limited")
            multi_picture |= marker == 0xE2 and payload.startswith(b"MPF\x00")
            # Adobe's fixed-size numeric color-transform marker has no user
            # metadata strings. Retain its decoding semantics, never its bytes
            # or info mapping in the generated PNG.
            if marker == 0xEE and len(payload) == 12 and payload.startswith(b"Adobe"):
                clean.extend(segment)
            continue
        if marker in {0xC0, 0xC1, 0xC2}:
            _need(not frame_seen and len(payload) >= 6, "invalid_jpeg_frame")
            precision, height, width, components = struct.unpack_from(">BHHB", payload)
            _dimensions(width, height)
            _need(components in {1, 3, 4} and len(payload) == 6 + 3 * components, "invalid_jpeg_frame")
            _need(precision == 8, "unsupported_jpeg_precision", status="unsupported_preview")
            frame_seen = True
            metadata.update(original_width=width, original_height=height, source_bit_depth=precision)
        elif marker == 0xDA:
            _need(frame_seen and bool(payload) and 1 <= payload[0] <= 4 and len(payload) == 4 + 2 * payload[0], "invalid_jpeg_scan")
            scans += 1
            _need(scans <= MAX_JPEG_SCANS, "image_structure_limit", status="size_limited")
        elif marker == 0xDD:
            _need(len(payload) == 2, "invalid_jpeg_restart_interval")
        elif marker not in {0xC4, 0xDB}:
            raise _Reject("unsupported_preview", "unsupported_jpeg_process")
        clean.extend(segment)
        if marker == 0xDA:
            start = position
            while position < len(data):
                if data[position] != 255:
                    position += 1
                    continue
                end = position + 1
                while end < len(data) and data[end] == 255:
                    end += 1
                _need(end < len(data), "truncated_jpeg_scan")
                if data[end] == 0 or 0xD0 <= data[end] <= 0xD7:
                    position = end + 1
                else:
                    break
            _need(position < len(data), "truncated_jpeg_scan")
            clean.extend(data[start:position])
    raise _Reject("invalid_bytes", "truncated_jpeg_end")


class _OutputLimit(Exception):
    pass


class _PreviewBuffer(io.BytesIO):
    def write(self, data: Any) -> int:
        if self.tell() + len(data) > MAX_PREVIEW_BYTES:
            raise _OutputLimit
        return super().write(data)


def _encode_preview(image_module: Any, image: Any, edge: int) -> bytes:
    """Scale ``image`` in place to ``edge`` and return its PNG, or raise _OutputLimit."""
    image.thumbnail((edge, edge), image_module.Resampling.LANCZOS, reducing_gap=3.0)
    _need(image.width * image.height <= MAX_PREVIEW_PIXELS, "preview_dimension_limit", status="size_limited")
    # A fresh pixel image prevents input info/EXIF/text/ICC and
    # decoder-specific attributes from reaching the encoder.
    with image_module.frombytes(image.mode, image.size, image.tobytes()) as fresh:
        output = _PreviewBuffer()
        try:
            fresh.save(output, format="PNG", optimize=False, compress_level=6)
            return output.getvalue()
        finally:
            output.close()


def _raster(data: bytes, mime: str) -> tuple[bytes, dict[str, Any]]:
    cleaned, metadata = _png(data) if mime == "image/png" else _jpeg(data)
    try:
        image_module = import_module("PIL.Image")
    except ImportError:
        raise _Reject("unsupported_preview", "image_decoder_unavailable") from None
    try:
        with image_module.open(io.BytesIO(cleaned), formats=[metadata["format"]]) as source:
            _need(source.size == (metadata["original_width"], metadata["original_height"]), "image_dimension_mismatch")
            _need(getattr(source, "n_frames", 1) == 1 and not getattr(source, "is_animated", False),
                  "multiple_or_animated_frames", status="unsupported_preview")
            source.load()
            converted = source.convert("RGBA" if source.mode in {"RGBA", "LA"} or "transparency" in source.info else "RGB")
            try:
                reduced = False
                try:
                    result = _encode_preview(image_module, converted, MAX_PREVIEW_EDGE)
                except _OutputLimit:
                    # Too detailed for MAX_PREVIEW_BYTES at the full edge:
                    # show the same pixels smaller instead of refusing them.
                    reduced = True
                    result = _encode_preview(image_module, converted, FALLBACK_PREVIEW_EDGE)
                metadata.update(preview_width=converted.width, preview_height=converted.height,
                    preview_edge_reduced=reduced, transform_profile="trajviz_raster_png_pixels_v1",
                    metadata_stripped=True, exif_orientation_applied=False, icc_transform_applied=False)
                return result, metadata
            finally:
                converted.close()
    except _Reject:
        raise
    except _OutputLimit:
        raise _Reject("size_limited", "preview_byte_limit") from None
    except Exception:
        raise _Reject("invalid_bytes", "image_decode_failed") from None


def _sniff(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG"):
        return "image/png"
    if data.startswith(b"\xff\xd8"):
        return "image/jpeg"
    for prefix, mime in ((b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"), (b"%PDF-", "application/pdf"),
                         (b"PK\x03\x04", "application/zip")):
        if data.startswith(prefix):
            return mime
    if data.startswith(b"RIFF") and len(data) >= 12:
        return {b"WEBP": "image/webp", b"WAVE": "audio/wav", b"AVI ": "video/x-msvideo"}.get(data[8:12], "application/octet-stream")
    if len(data) >= 12 and data[4:8] == b"ftyp":
        return "video/mp4"
    prefix = data[:512].lstrip().lower()
    if prefix.startswith((b"<svg", b"<?xml")):
        return "image/svg+xml"
    if prefix.startswith((b"<!doctype html", b"<html")):
        return "text/html"
    return None


def build_artifact_preview(data: bytes, *, expected_mime: str | None = None) -> ArtifactPreview:
    """Inspect explicitly supplied bytes only; no reference resolution or I/O.

    ``expected_mime`` is an optional supported recorded declaration, never a
    filename-derived identity. The caller renders ``text`` as literal escaped
    text and serves only ``preview_bytes`` with its fixed ``preview_mime``.
    In ``text``, C0 controls other than TAB, LF and CR, and DEL, are replaced
    by their Unicode Control Pictures; the metadata counts the replacements.
    A raster whose PNG would exceed ``MAX_PREVIEW_BYTES`` at
    ``MAX_PREVIEW_EDGE`` is previewed at ``FALLBACK_PREVIEW_EDGE``, and the
    metadata sets ``preview_edge_reduced``. Of a multi-picture (MPF) JPEG only
    the primary image is decoded; ``additional_image_bytes_ignored`` counts
    the appended bytes, which the selected-file checksum still covers.
    """
    if type(data) is not bytes or expected_mime is not None and not valid_expected_mime(expected_mime):
        raise ArtifactPreviewError
    if len(data) > MAX_SELECTED_BYTES:
        return ArtifactPreview("size_limited", "selected_byte_limit", None, len(data), None)
    identity = hashlib.sha256(data).hexdigest()
    mime = _sniff(data)
    expected = expected_mime.split(";", 1)[0].strip().lower() if expected_mime is not None else None
    if expected == "application/octet-stream":
        expected = None
    try:
        if expected is not None and expected not in {"image/png", "image/jpeg", *_TEXT_MIMES}:
            raise _Reject("unsupported_preview", "unsupported_declared_type")
        if mime is not None and mime not in {"image/png", "image/jpeg"}:
            raise _Reject("unsupported_preview", "unsupported_media_type")
        if expected is not None and (mime in {"image/png", "image/jpeg"} and expected != mime
                or mime is None and expected in {"image/png", "image/jpeg"}):
            raise _Reject("type_mismatch", "declared_type_mismatch")
        if mime in {"image/png", "image/jpeg"}:
            assert mime is not None
            preview, metadata = _raster(data, mime)
            return ArtifactPreview("ready", None, identity, len(data), mime, "image/png",
                hashlib.sha256(preview).hexdigest(), preview, metadata=MappingProxyType(metadata))
        _need(len(data) <= MAX_TEXT_BYTES, "text_byte_limit", status="size_limited")
        try:
            text = data.decode("utf-8")
        except UnicodeError:
            raise _Reject("invalid_bytes", "invalid_utf8") from None
        if expected == "application/json":
            from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
            try:
                decode_bundle_json(data, max_bytes=MAX_TEXT_BYTES, max_nodes=100000, max_depth=32)
            except BundleArchiveError:
                raise _Reject("invalid_bytes", "invalid_or_unbounded_json") from None
        # Terminal output (ANSI colors, progress backspaces, form feeds) stays
        # readable and inert: each control is shown as a visible symbol.
        shown, controls = _CONTROLS.subn(_control_picture, text[:MAX_TEXT_CHARACTERS])
        return ArtifactPreview("ready", None, identity, len(data), "text/plain", "text/plain",
            text=shown, text_truncated=len(text) > MAX_TEXT_CHARACTERS,
            metadata=MappingProxyType({
                "transform_profile": "trajviz_utf8_control_pictures_v1" if controls else "trajviz_utf8_literal_v1",
                "text_characters": len(text), "visible_characters": min(len(text), MAX_TEXT_CHARACTERS),
                "control_characters_shown": controls, "json_validated": expected == "application/json"}))
    except _Reject as error:
        return ArtifactPreview(error.status, error.reason, identity, len(data), mime)
