"""Selected artifact bytes stay bounded, inert and separate from source references."""
from __future__ import annotations

import builtins
from dataclasses import FrozenInstanceError
import hashlib
import io
from pathlib import Path
import random
import socket
import struct
import subprocess
import zlib

from PIL import Image, PngImagePlugin
import pytest

from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import artifact_preview as previews


def raster(fmt: str = "PNG", *, mode: str = "RGB", size: tuple[int, int] = (7, 5), **kwargs: object) -> bytes:
    color = (27, 90, 130, 71) if mode == "RGBA" else (27, 90, 130, 0) if mode == "CMYK" else (27, 90, 130)
    with Image.new(mode, size, color) as image:
        output = io.BytesIO()
        image.save(output, format=fmt, **kwargs)
        return output.getvalue()


def png_chunk(kind: bytes, payload: bytes) -> bytes:
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(payload, zlib.crc32(kind)))


def insert_png(data: bytes, kind: bytes, payload: bytes) -> bytes:
    return data[:33] + png_chunk(kind, payload) + data[33:]


def jpeg_segment(marker: int, payload: bytes) -> bytes:
    return bytes((255, marker)) + struct.pack(">H", len(payload) + 2) + payload


def assert_failure(result: previews.ArtifactPreview, status: str, reason: str | None = None) -> None:
    assert result.status == status
    if reason is not None:
        assert result.reason_code == reason
    assert result.preview_bytes is None and result.text is None
    assert result.preview_sha256 is None and result.preview_mime is None


def test_png_derivative_strips_metadata_before_decode_and_preserves_alpha(monkeypatch: pytest.MonkeyPatch) -> None:
    canary = "private-camera-location-canary"
    info = PngImagePlugin.PngInfo()
    info.add_text("Description", canary)
    info.add_text("Compressed", canary, zip=True)
    data = raster(mode="RGBA", pnginfo=info)
    data = insert_png(data, b"iCCP", b"private-profile\x00\x00" + zlib.compress(canary.encode()))
    data = insert_png(data, b"eXIf", canary.encode())
    real_open = Image.open
    decoder_inputs: list[bytes] = []

    def selected_stream_only(source: object, *args: object, **kwargs: object) -> Image.Image:
        assert isinstance(source, io.BytesIO)
        decoder_inputs.append(source.getvalue())
        return real_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", selected_stream_only)
    result = previews.build_artifact_preview(data, expected_mime="image/png")
    assert result.status == "ready"
    assert result.original_sha256 == hashlib.sha256(data).hexdigest()
    assert result.original_byte_size == len(data)
    assert result.preview_bytes is not None
    assert result.preview_sha256 == hashlib.sha256(result.preview_bytes).hexdigest()
    assert len(decoder_inputs) == 1 and canary.encode() not in decoder_inputs[0]
    assert all(chunk not in decoder_inputs[0] for chunk in (b"tEXt", b"zTXt", b"iCCP", b"eXIf"))
    assert canary.encode() not in result.preview_bytes
    assert result.metadata["metadata_items"] == 4
    assert result.metadata["exif_present"] is True and result.metadata["icc_present"] is True
    with real_open(io.BytesIO(result.preview_bytes)) as safe:
        assert safe.format == "PNG" and safe.info == {}
        assert safe.mode == "RGBA" and safe.getpixel((0, 0)) == (27, 90, 130, 71)
    assert result.metadata["metadata_stripped"] is True
    assert result.metadata["exif_orientation_applied"] is False
    assert result.metadata["icc_transform_applied"] is False


@pytest.mark.parametrize("mode", ["RGB", "CMYK"])
def test_jpeg_derivative_has_no_exif_icc_comment_or_app_values(mode: str) -> None:
    canary = b"private-jpeg-location-canary"
    data = raster("JPEG", mode=mode)
    data = data[:2] + jpeg_segment(0xE1, b"Exif\x00\x00" + canary) + jpeg_segment(0xE2, b"ICC_PROFILE\x00\x01\x01" + canary) + jpeg_segment(0xFE, canary) + data[2:]
    result = previews.build_artifact_preview(data)
    assert result.status == "ready" and result.sniffed_mime == "image/jpeg"
    assert result.preview_bytes is not None and canary not in result.preview_bytes
    assert result.metadata["exif_present"] and result.metadata["icc_present"]
    with Image.open(io.BytesIO(result.preview_bytes)) as safe:
        assert safe.info == {} and safe.mode == "RGB"
        assert safe.size == (7, 5)


def test_palette_transparency_and_progressive_jpeg_keep_pixel_interpretation() -> None:
    with Image.new("P", (2, 2), 0) as image:
        image.putpalette([8, 30, 70] + [0] * 765)
        output = io.BytesIO()
        image.save(output, format="PNG", transparency=0)
    result = previews.build_artifact_preview(output.getvalue())
    assert result.status == "ready" and result.preview_bytes is not None
    with Image.open(io.BytesIO(result.preview_bytes)) as safe:
        assert safe.mode == "RGBA" and safe.getpixel((0, 0)) == (8, 30, 70, 0)
    progressive = previews.build_artifact_preview(raster("JPEG", progressive=True))
    assert progressive.status == "ready" and progressive.preview_bytes is not None


def test_compressed_metadata_is_removed_without_expansion(monkeypatch: pytest.MonkeyPatch) -> None:
    # The selected file is small while its unused text metadata expands greatly.
    compressed = zlib.compress(b"private-canary" * 1_000_000)
    data = insert_png(raster(), b"zTXt", b"Comment\x00\x00" + compressed)
    real_open = Image.open

    def metadata_free(source: object, *args: object, **kwargs: object) -> Image.Image:
        assert isinstance(source, io.BytesIO) and b"zTXt" not in source.getvalue()
        return real_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", metadata_free)
    result = previews.build_artifact_preview(data)
    assert result.status == "ready" and result.metadata["metadata_bytes"] == 9 + len(compressed)


def test_derivative_scales_to_preview_bounds() -> None:
    result = previews.build_artifact_preview(raster(size=(3200, 2000)))
    assert result.status == "ready"
    assert result.metadata["original_width"] == 3200
    assert result.metadata["preview_width"] == 1600 and result.metadata["preview_height"] == 1000
    assert result.metadata["preview_edge_reduced"] is False
    assert result.preview_bytes is not None and len(result.preview_bytes) <= previews.MAX_PREVIEW_BYTES


@pytest.mark.parametrize(("fmt", "mode", "edge"), [("JPEG", "RGB", 1200), ("PNG", "RGBA", 1400)])
def test_detailed_photo_retries_at_a_smaller_edge_instead_of_refusing(fmt: str, mode: str, edge: int) -> None:
    # Noise is the least compressible detail. Its PNG at the full preview edge
    # exceeds MAX_PREVIEW_BYTES, although the selected file is within bounds.
    pixels = random.Random(7).randbytes(edge * edge * len(mode))
    with Image.frombytes(mode, (edge, edge), pixels) as image:
        output = io.BytesIO()
        image.save(output, format=fmt, **({"quality": 90} if fmt == "JPEG" else {"compress_level": 0}))
    data = output.getvalue()
    assert len(data) <= previews.MAX_SELECTED_BYTES
    result = previews.build_artifact_preview(data)
    assert result.status == "ready" and result.reason_code is None
    assert result.preview_bytes is not None and len(result.preview_bytes) <= previews.MAX_PREVIEW_BYTES
    assert result.metadata["preview_edge_reduced"] is True
    assert result.metadata["preview_width"] == result.metadata["preview_height"] == previews.FALLBACK_PREVIEW_EDGE
    with Image.open(io.BytesIO(result.preview_bytes)) as safe:
        assert safe.size == (previews.FALLBACK_PREVIEW_EDGE,) * 2
        assert safe.mode == mode and safe.info == {}


def test_image_and_text_call_no_path_network_or_process_open(monkeypatch: pytest.MonkeyPatch) -> None:
    data = raster()
    # Warm the one allowed in-memory Pillow codec, then forbid external I/O.
    assert previews.build_artifact_preview(data).status == "ready"

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("external I/O is forbidden")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert previews.build_artifact_preview(data).status == "ready"
    assert previews.build_artifact_preview(b"https://example.invalid/private\n/etc/passwd").text == "https://example.invalid/private\n/etc/passwd"
    assert previews.build_artifact_preview(b'{"path":"/private/not-read"}', expected_mime="application/json").status == "ready"


@pytest.mark.parametrize("data", [bytearray(b"text"), memoryview(b"text"), "text", Path("not-read"), None])
def test_only_owned_bytes_input_is_accepted(data: object) -> None:
    with pytest.raises(previews.ArtifactPreviewError, match="^Invalid selected artifact preview input\\.$") as caught:
        previews.build_artifact_preview(data)  # type: ignore[arg-type]
    assert isinstance(caught.value, TrajVizError)


@pytest.mark.parametrize("mime", [3, "image/png\nprivate", "x" * 513])
def test_invalid_options_have_fixed_safe_errors(mime: object) -> None:
    with pytest.raises(previews.ArtifactPreviewError):
        previews.build_artifact_preview(b"text", expected_mime=mime)  # type: ignore[arg-type]


@pytest.mark.parametrize(("data", "expected"), [(b"plain", "image/png"), (raster(), "image/jpeg"), (raster(), "text/plain")])
def test_complete_recorded_declaration_mismatch_is_separate(data: bytes, expected: str) -> None:
    assert_failure(previews.build_artifact_preview(data, expected_mime=expected), "type_mismatch", "declared_type_mismatch")


def test_mime_parameters_and_generic_octet_stream_do_not_invent_identity() -> None:
    assert previews.build_artifact_preview(raster(), expected_mime="Image/PNG; charset=binary").status == "ready"
    result = previews.build_artifact_preview(b"hello", expected_mime="application/octet-stream")
    assert result.status == "ready" and result.sniffed_mime == "text/plain"
    assert "source_ref" not in result.to_dict() and "associated" not in result.to_dict()


@pytest.mark.parametrize("data", [b"GIF89a", b"%PDF-1.7", b"PK\x03\x04", b"<svg>private</svg>", b"<?xml version='1.0'?>", b"<!DOCTYPE html><html></html>", b"RIFF0000WEBP", b"RIFF0000WAVE", b"RIFF0000AVI ", b"0000ftypisom"])
def test_recognized_unsupported_codecs_never_enter_decoder(data: bytes, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("unsupported decoder called"))
    assert_failure(previews.build_artifact_preview(data), "unsupported_preview", "unsupported_media_type")


def test_unsupported_recorded_declaration_stays_explicit() -> None:
    assert_failure(previews.build_artifact_preview(b"text", expected_mime="text/html"), "unsupported_preview", "unsupported_declared_type")


@pytest.mark.parametrize("transform", [lambda data: data[:4], lambda data: data[:-1], lambda data: data + b"private trailing", lambda data: data[:29] + b"BAD!" + data[33:]])
def test_png_truncation_crc_and_trailing_bytes_fail(transform: object) -> None:
    assert_failure(previews.build_artifact_preview(transform(raster())), "invalid_bytes")  # type: ignore[operator]


@pytest.mark.parametrize(("kind", "payload", "status", "reason"), [(b"acTL", struct.pack(">II", 1, 1), "unsupported_preview", "multiple_or_animated_frames"), (b"ABCD", b"", "unsupported_preview", "unsupported_png_critical_chunk"), (b"tEXt", b"x" * (previews.MAX_METADATA_BYTES + 1), "size_limited", "image_metadata_limit")])
def test_png_animation_unknown_critical_and_metadata_budgets(kind: bytes, payload: bytes, status: str, reason: str) -> None:
    assert_failure(previews.build_artifact_preview(insert_png(raster(), kind, payload)), status, reason)


@pytest.mark.parametrize("fmt", ["PNG", "JPEG"])
def test_dimensions_rejected_before_pillow_decoder(fmt: str, monkeypatch: pytest.MonkeyPatch) -> None:
    if fmt == "PNG":
        data = b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", struct.pack(">IIBBBBB", 5000, 1, 8, 2, 0, 0, 0))
    else:
        payload = struct.pack(">BHHB", 8, 1, 5000, 3) + b"\x01\x11\x00\x02\x11\x00\x03\x11\x00"
        data = b"\xff\xd8" + jpeg_segment(0xC0, payload)
    monkeypatch.setattr(Image, "open", lambda *args, **kwargs: pytest.fail("oversized decoder called"))
    assert_failure(previews.build_artifact_preview(data), "size_limited", "image_dimension_limit")


def test_png_pixel_limit_and_unsupported_16bit_profile() -> None:
    header = struct.pack(">IIBBBBB", 4096, 4096, 8, 2, 0, 0, 0)
    assert_failure(previews.build_artifact_preview(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)), "size_limited", "image_dimension_limit")
    header = struct.pack(">IIBBBBB", 1, 1, 16, 0, 0, 0, 0)
    assert_failure(previews.build_artifact_preview(b"\x89PNG\r\n\x1a\n" + png_chunk(b"IHDR", header)), "unsupported_preview", "unsupported_png_bit_depth")


@pytest.mark.parametrize(("transform", "reason"), [(lambda data: data[:-2], "truncated_jpeg_scan"), (lambda data: data + b"trailing", "invalid_jpeg_end"), (lambda data: data[:2] + b"\xff\xe1\x00\x01" + data[2:], "truncated_jpeg_segment")])
def test_jpeg_malformed_or_trailing_bytes_fail(transform: object, reason: str) -> None:
    # Bytes after the EOI are accepted only after an MPF segment.
    assert_failure(previews.build_artifact_preview(transform(raster("JPEG"))), "invalid_bytes", reason)  # type: ignore[operator]


def test_multi_picture_jpeg_previews_only_the_primary_image(monkeypatch: pytest.MonkeyPatch) -> None:
    # Phone cameras append depth or gain-map images after the primary JPEG and
    # announce them in an APP2 MPF segment.
    with Image.new("RGB", (40, 30), (200, 40, 10)) as primary, Image.new("RGB", (8, 6), (10, 200, 40)) as appended:
        output = io.BytesIO()
        primary.save(output, format="MPO", save_all=True, append_images=[appended])
    data = output.getvalue()
    real_open = Image.open
    decoder_inputs: list[bytes] = []

    def selected_stream_only(source: object, *args: object, **kwargs: object) -> Image.Image:
        assert isinstance(source, io.BytesIO)
        decoder_inputs.append(source.getvalue())
        return real_open(source, *args, **kwargs)

    monkeypatch.setattr(Image, "open", selected_stream_only)
    result = previews.build_artifact_preview(data, expected_mime="image/jpeg")
    assert result.status == "ready" and result.sniffed_mime == "image/jpeg"
    assert result.original_sha256 == hashlib.sha256(data).hexdigest() and result.original_byte_size == len(data)
    # One image without the MPF segment reaches the decoder. The appended
    # image starts right after the primary image's EOI and is never decoded.
    [stream] = decoder_inputs
    assert stream.count(b"\xff\xd8") == 1 and stream.endswith(b"\xff\xd9") and b"MPF\x00" not in stream
    ignored = result.metadata["additional_image_bytes_ignored"]
    assert 0 < ignored < len(data)
    assert data[:-ignored].endswith(b"\xff\xd9") and data[-ignored:].startswith(b"\xff\xd8")
    assert result.preview_bytes is not None
    with real_open(io.BytesIO(result.preview_bytes)) as safe:
        assert safe.size == (40, 30) and safe.info == {}
        assert all(abs(shown - recorded) <= 8 for shown, recorded in zip(safe.getpixel((20, 15)), (200, 40, 10), strict=True))
    # An MPF segment without appended images previews the same way.
    jpeg = raster("JPEG")
    alone = previews.build_artifact_preview(jpeg[:2] + jpeg_segment(0xE2, b"MPF\x00private") + jpeg[2:])
    assert alone.status == "ready" and alone.metadata["additional_image_bytes_ignored"] == 0


def test_structure_scan_and_output_budgets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(previews, "MAX_CHUNKS", 2)
    assert_failure(previews.build_artifact_preview(raster()), "size_limited", "image_structure_limit")
    monkeypatch.setattr(previews, "MAX_CHUNKS", 4096)
    monkeypatch.setattr(previews, "MAX_JPEG_SCANS", 0)
    assert_failure(previews.build_artifact_preview(raster("JPEG")), "size_limited", "image_structure_limit")
    monkeypatch.setattr(previews, "MAX_PREVIEW_BYTES", 10)
    assert_failure(previews.build_artifact_preview(raster()), "size_limited", "preview_byte_limit")


def test_text_is_literal_unicode_and_empty_is_recorded_zero() -> None:
    text = "简体中文 😀\n<script>alert('literal')</script>\n--- old\n+++ new\n"
    result = previews.build_artifact_preview(text.encode())
    assert result.status == "ready" and result.text == text
    assert result.preview_mime == "text/plain" and result.preview_bytes is None
    empty = previews.build_artifact_preview(b"")
    assert empty.status == "ready" and empty.text == "" and empty.metadata["text_characters"] == 0


def test_text_clip_size_invalid_utf8_and_controls() -> None:
    result = previews.build_artifact_preview(("中" * 20_001).encode())
    assert result.text == "中" * 20_000 and result.text_truncated is True
    assert result.metadata["text_characters"] == 20_001 and result.metadata["visible_characters"] == 20_000
    assert_failure(previews.build_artifact_preview(b"x" * (previews.MAX_TEXT_BYTES + 1)), "size_limited", "text_byte_limit")
    assert_failure(previews.build_artifact_preview(b"\xffprivate"), "invalid_bytes", "invalid_utf8")
    # A control character is shown as its Unicode Control Picture, not refused.
    shown = previews.build_artifact_preview(b"private\x00text")
    assert shown.status == "ready" and shown.text == "private\u2400text"


@pytest.mark.parametrize("expected", [None, "text/plain", "text/x-log"])
def test_terminal_controls_are_shown_as_control_pictures(expected: str | None) -> None:
    # Colored test and build logs (ESC), progress output (BS) and form feeds
    # are text. The escaped preview shows each control instead of refusing it.
    log = b"\x1b[31mFAIL\x1b[0m tests/a.py\b\b\fnext\x7f\tend\r\n"
    result = previews.build_artifact_preview(log, expected_mime=expected)
    assert result.status == "ready" and result.reason_code is None
    assert result.text == "\u241b[31mFAIL\u241b[0m tests/a.py\u2408\u2408\u240cnext\u2421\tend\r\n"
    assert result.original_sha256 == hashlib.sha256(log).hexdigest() and result.original_byte_size == len(log)
    assert result.metadata["transform_profile"] == "trajviz_utf8_control_pictures_v1"
    assert result.metadata["control_characters_shown"] == 6
    assert result.metadata["text_characters"] == result.metadata["visible_characters"] == len(log)


def test_every_c0_control_and_delete_has_a_visible_picture() -> None:
    result = previews.build_artifact_preview(bytes(range(32)) + b"\x7f")
    assert result.status == "ready"
    assert result.text == "".join(chr(code if code in (9, 10, 13) else 0x2400 + code) for code in range(32)) + "\u2421"
    assert result.metadata["control_characters_shown"] == 30
    literal = previews.build_artifact_preview(b"plain\ttext\r\n" + b"x" * previews.MAX_TEXT_CHARACTERS + b"\x1b")
    assert literal.text == ("plain\ttext\r\n" + "x" * previews.MAX_TEXT_CHARACTERS)[:previews.MAX_TEXT_CHARACTERS]
    assert literal.metadata["transform_profile"] == "trajviz_utf8_literal_v1"
    assert literal.metadata["control_characters_shown"] == 0


@pytest.mark.parametrize("data", [b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":Infinity}', b'{"x":"\\ud800"}', b"[" * 33 + b"0" + b"]" * 33, b"{malformed"])
def test_declared_json_is_strict_and_bounded(data: bytes) -> None:
    assert_failure(previews.build_artifact_preview(data, expected_mime="application/json"), "invalid_bytes", "invalid_or_unbounded_json")


def test_valid_json_stays_literal_without_reference_reads() -> None:
    text = '{"url":"https://example.invalid/private","path":"/private/absent","x":[0,null,"中"]}'
    result = previews.build_artifact_preview(text.encode(), expected_mime="application/json")
    assert result.status == "ready" and result.text == text and result.metadata["json_validated"] is True


def test_oversized_selected_bytes_skip_hash_and_payload() -> None:
    data = b"x" * (previews.MAX_ARTIFACT_BYTES + 1)
    result = previews.build_artifact_preview(data)
    assert_failure(result, "size_limited", "selected_byte_limit")
    assert result.original_sha256 is None and result.original_byte_size == len(data)


def test_optional_image_decoder_unavailable_and_settings_unchanged(monkeypatch: pytest.MonkeyPatch) -> None:
    data = raster()
    original_import = previews.import_module
    settings = Image.MAX_IMAGE_PIXELS

    def no_pillow(name: str) -> object:
        if name == "PIL.Image":
            raise ImportError("private module details")
        return original_import(name)

    monkeypatch.setattr(previews, "import_module", no_pillow)
    assert_failure(previews.build_artifact_preview(data), "unsupported_preview", "image_decoder_unavailable")
    assert previews.build_artifact_preview(b"text").status == "ready"
    assert settings == Image.MAX_IMAGE_PIXELS


def test_decoder_errors_are_fixed_and_do_not_reveal_source(monkeypatch: pytest.MonkeyPatch) -> None:
    data = raster()

    def broken(*args: object, **kwargs: object) -> None:
        raise RuntimeError("private decoder and source details")

    monkeypatch.setattr(Image, "open", broken)
    result = previews.build_artifact_preview(data)
    assert_failure(result, "invalid_bytes", "image_decode_failed")
    assert "private" not in repr(result)


def test_results_are_immutable_and_metadata_export_excludes_payload() -> None:
    result = previews.build_artifact_preview(b"private literal canary")
    with pytest.raises(FrozenInstanceError):
        result.text = "changed"  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.metadata["changed"] = True  # type: ignore[index]
    exported = result.to_dict()
    exported["metadata"]["changed"] = True
    assert "changed" not in result.metadata
    assert "private literal canary" not in repr(result)
    assert "text" not in exported and "preview_bytes" not in exported
