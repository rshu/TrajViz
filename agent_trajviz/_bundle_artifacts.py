"""Source-bound, explicitly supplied artifact derivatives for offline bundles.

Recorded locators are inert. The writer transforms selected bytes; the reader
validates only bounded derivative bytes and never imports an image decoder.
Original identities remain manifest claims, separate from the saved preview.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import re
import struct
from types import MappingProxyType
from typing import TYPE_CHECKING, Any
import zlib

from ._analysis_bundle_archive import (
    MAX_ARTIFACT_PREVIEWS as MAX_BUNDLE_ARTIFACTS,
    MAX_ARTIFACT_PREVIEW_BYTES as MAX_BUNDLE_ARTIFACT_BYTES,
    MAX_ARTIFACT_PREVIEW_TOTAL_BYTES as MAX_BUNDLE_ARTIFACT_TOTAL_BYTES,
    MAX_ORIGINAL_ARTIFACT_BYTES as MAX_BUNDLE_ARTIFACT_ORIGINAL_BYTES,
)
from ._redact import redact
from .errors import TrajVizError
from .insight.artifact_inventory import ArtifactInventoryIndex, build_artifact_inventory_index
from .insight.artifact_preview import (
    MAX_PREVIEW_EDGE, MAX_PREVIEW_PIXELS,
    MAX_TEXT_BYTES, MAX_TEXT_CHARACTERS, ArtifactPreview, _CONTROLS, _Reject, _control_picture, _png,
    build_artifact_preview, valid_expected_mime,
)

if TYPE_CHECKING:
    from .api import Trajectory

_ID = re.compile(r"artifact:[0-9a-f]{32}")
_SHA = re.compile(r"[0-9a-f]{64}")
_DESCRIPTOR_KEYS = frozenset({"id", "name", "role", "media_type", "byte_size", "sha256", "document_type",
                               "document_schema_version", "source_binding", "derivative"})
_DERIVATIVE_KEYS = frozenset({"transform", "original_sha256", "original_byte_size", "text_truncated", "masked_matches"})
_ERRORS = frozenset({"invalid_bundle_artifacts", "bundle_artifact_limit", "bundle_artifact_source_mismatch",
                     "bundle_artifact_reference_unavailable", "bundle_artifact_unsupported", "bundle_artifact_payload_invalid",
                     "bundle_artifact_identity_mismatch"})


class BundleArtifactError(TrajVizError, ValueError):
    """A closed safe code and fixed message, without a recorded locator or byte."""

    def __init__(self, code: str = "invalid_bundle_artifacts") -> None:
        self.code = code if code in _ERRORS else "invalid_bundle_artifacts"
        super().__init__("Bundled artifact preview could not be validated.")


def _need(condition: bool, code: str = "invalid_bundle_artifacts") -> None:
    if not condition:
        raise BundleArtifactError(code)


def _integer(value: Any, maximum: int) -> bool:
    return type(value) is int and 0 <= value <= maximum


def _index(run: Trajectory) -> ArtifactInventoryIndex:
    try:
        result = build_artifact_inventory_index(run)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise BundleArtifactError("bundle_artifact_source_mismatch") from None
    _need(result.scope.get("index_complete") is True and len(result.rows) == len(result.row_by_id),
          "bundle_artifact_reference_unavailable")
    _need(len({row["id"] for row in result.rows}) == len(result.rows), "bundle_artifact_reference_unavailable")
    return result


def _row(index: ArtifactInventoryIndex, identifier: Any) -> Mapping[str, Any]:
    _need(type(identifier) is str and _ID.fullmatch(identifier) is not None)
    row = index.row_by_id.get(identifier)
    _need(row is not None, "bundle_artifact_reference_unavailable")
    assert row is not None
    _need(row.get("observability") == "recorded" and row.get("kind") in {"image", "file"}
          and not row.get("truncated_fields"), "bundle_artifact_reference_unavailable")
    return row


def _binding(index: ArtifactInventoryIndex, row: Mapping[str, Any]) -> dict[str, Any]:
    return {"snapshot_sha256": index.scope["snapshot_sha256"], "step_count": index.scope["total_source_steps"],
            "step_position": row["source_ref"]["step_position"]}


def _recorded_mime(row: Mapping[str, Any]) -> str | None:
    expected = row["declared_mime"]
    expected = expected.strip() if isinstance(expected, str) else None
    return expected if expected and valid_expected_mime(expected) else None


def _compatible(row: Mapping[str, Any], image: bool) -> bool:
    expected = _recorded_mime(row)
    if expected is None:
        return image or row["kind"] == "file"
    expected = expected.split(";", 1)[0].strip().lower()
    if expected == "application/octet-stream":
        return image or row["kind"] == "file"
    return expected in ({"image/png", "image/jpeg"} if image else {
        "text/plain", "text/markdown", "text/x-log", "text/x-diff", "text/x-patch", "application/json"})


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8")
    except UnicodeError:
        raise BundleArtifactError("bundle_artifact_payload_invalid") from None


def _text(data: bytes) -> str:
    value = _decode_text(data)
    _need(all(ord(char) >= 32 and ord(char) != 127 or char in "\r\n\t" for char in value),
          "bundle_artifact_payload_invalid")
    return value


def _raster(data: bytes) -> None:
    """Validate a complete metadata-free RGB/RGBA PNG without a raster library."""
    try:
        clean, metadata = _png(data)
        _need(clean == data and metadata["metadata_items"] == 0, "bundle_artifact_payload_invalid")
        width, height, bits, color, compression, filtering, interlace = struct.unpack_from(">IIBBBBB", data, 16)
        _need(bits == 8 and color in {2, 6} and compression == filtering == interlace == 0,
              "bundle_artifact_payload_invalid")
        _need(width <= MAX_PREVIEW_EDGE and height <= MAX_PREVIEW_EDGE and width * height <= MAX_PREVIEW_PIXELS,
              "bundle_artifact_limit")
        compressed: list[bytes] = []
        offset = 8
        while offset < len(data):
            size = struct.unpack_from(">I", data, offset)[0]
            kind = data[offset + 4:offset + 8]
            _need(kind in {b"IHDR", b"IDAT", b"IEND"}, "bundle_artifact_payload_invalid")
            if kind == b"IDAT":
                compressed.append(data[offset + 8:offset + 8 + size])
            offset += size + 12
        del clean
        stride = width * (3 if color == 2 else 4) + 1
        expected = stride * height
        decoder = zlib.decompressobj()
        pixels = decoder.decompress(b"".join(compressed), expected + 1)
        _need(len(pixels) == expected and decoder.eof and not decoder.unused_data and not decoder.unconsumed_tail,
              "bundle_artifact_payload_invalid")
        _need(all(pixels[start] <= 4 for start in range(0, expected, stride)), "bundle_artifact_payload_invalid")
    except (_Reject, struct.error, zlib.error):
        raise BundleArtifactError("bundle_artifact_payload_invalid") from None


def prepare_bundle_artifacts(
    run: Trajectory, replay: Trajectory, artifacts: Mapping[str, bytes] | None,
) -> tuple[dict[str, bytes], list[dict[str, Any]]]:
    """Transform explicit bytes for exact references surviving canonical replay.

    Input originals are bounded to 8 MiB each and 16 MiB combined; derivatives
    are at most 4 MiB each and 16 MiB combined. Text uses the existing 1 MiB
    input limit and masks the full input before the 20,000-character preview.
    Terminal controls are displayed as the same Unicode symbols as local previews.
    No original bytes or recorded paths are retained in the resulting members.
    """
    if artifacts is None:
        return {}, []
    _need(isinstance(artifacts, Mapping))
    _need(len(artifacts) <= MAX_BUNDLE_ARTIFACTS, "bundle_artifact_limit")
    selected = list(artifacts.items())
    _need(len(selected) <= MAX_BUNDLE_ARTIFACTS, "bundle_artifact_limit")
    if not selected:
        return {}, []
    _need(all(type(key) is str and _ID.fullmatch(key) is not None and type(value) is bytes for key, value in selected))
    _need(len({key for key, _ in selected}) == len(selected))
    _need(all(len(value) <= MAX_BUNDLE_ARTIFACT_ORIGINAL_BYTES for _, value in selected)
          and sum(len(value) for _, value in selected) <= MAX_BUNDLE_ARTIFACT_TOTAL_BYTES, "bundle_artifact_limit")
    current, restored = _index(run), _index(replay)
    _need(current.scope["snapshot_sha256"] == restored.scope["snapshot_sha256"], "bundle_artifact_source_mismatch")
    members: dict[str, bytes] = {}
    descriptors: list[dict[str, Any]] = []
    total = 0
    for identifier, original in sorted(selected):
        row, replay_row = _row(current, identifier), _row(restored, identifier)
        _need(all(row.get(key) == replay_row.get(key) for key in ("source_ref", "kind", "source_ref_basis", "content_index")),
              "bundle_artifact_source_mismatch")
        try:
            preview = build_artifact_preview(original, expected_mime=_recorded_mime(row))
        except ValueError:
            raise BundleArtifactError("bundle_artifact_unsupported") from None
        _need(preview.status == "ready", "bundle_artifact_unsupported")
        controls = 0
        if preview.preview_mime == "image/png" and preview.preview_bytes is not None:
            body, extension, transform = preview.preview_bytes, "png", "metadata_free_png"
            truncated, matches = False, 0
            _raster(body)
        else:
            _need(row["kind"] == "file" and preview.preview_mime == "text/plain" and len(original) <= MAX_TEXT_BYTES,
                  "bundle_artifact_unsupported")
            shown, controls = _CONTROLS.subn(_control_picture, _decode_text(original))
            masked, matches = redact(shown)
            truncated = len(masked) > MAX_TEXT_CHARACTERS
            body, extension, transform = masked[:MAX_TEXT_CHARACTERS].encode("utf-8"), "txt", "masked_utf8_preview"
        _need(len(body) <= MAX_BUNDLE_ARTIFACT_BYTES, "bundle_artifact_limit")
        total += len(body)
        _need(total <= MAX_BUNDLE_ARTIFACT_TOTAL_BYTES, "bundle_artifact_limit")
        name = "artifacts/" + identifier.removeprefix("artifact:") + "." + extension
        members[name] = body
        derivative = {"transform": transform, "original_sha256": hashlib.sha256(original).hexdigest(),
                      "original_byte_size": len(original), "text_truncated": truncated, "masked_matches": matches}
        if controls:
            derivative["control_characters_shown"] = controls
        descriptors.append({"id": identifier, "name": name, "role": "artifact_preview",
            "media_type": "image/png" if extension == "png" else "text/plain", "byte_size": len(body),
            "sha256": hashlib.sha256(body).hexdigest(), "document_type": "agent-trajviz-artifact-preview",
            "document_schema_version": 1, "source_binding": _binding(restored, replay_row), "derivative": derivative})
    return members, descriptors


def read_bundle_artifacts(
    run: Trajectory, descriptors: Sequence[Mapping[str, Any]], members: Mapping[str, bytes],
) -> dict[str, ArtifactPreview]:
    """Validate source bindings and safe derivatives, with stdlib-only decoding.

    ``descriptors`` contains artifact descriptors only. ``members`` may also
    contain the fixed bundle documents; extra artifact paths are rejected.
    Original checksums are declared identities, not reconstructed originals.
    """
    _need(isinstance(descriptors, (list, tuple)) and isinstance(members, Mapping))
    _need(len(descriptors) <= MAX_BUNDLE_ARTIFACTS and len(members) <= MAX_BUNDLE_ARTIFACTS + 3, "bundle_artifact_limit")
    _need(all(type(key) is str for key in members))
    artifact_names = {key for key in members if type(key) is str and key.startswith("artifacts/")}
    if not descriptors:
        _need(not artifact_names)
        _need(set(members) <= {"recording.json", "review-notes.json", "manifest.json"})
        return {}
    index = _index(run)
    result: dict[str, ArtifactPreview] = {}
    names: set[str] = set()
    total = 0
    original_total = 0
    for descriptor in descriptors:
        _need(isinstance(descriptor, Mapping) and set(descriptor) == _DESCRIPTOR_KEYS)
        identifier = descriptor["id"]
        row = _row(index, identifier)
        _need(identifier not in result)
        derivative = descriptor["derivative"]
        _need(isinstance(derivative, Mapping) and _DERIVATIVE_KEYS <= set(derivative) <= _DERIVATIVE_KEYS | {"control_characters_shown"})
        controls = derivative.get("control_characters_shown", 0)
        image = derivative["transform"] == "metadata_free_png"
        _need(image or derivative["transform"] == "masked_utf8_preview")
        _need(_compatible(row, image), "bundle_artifact_unsupported")
        extension, mime = ("png", "image/png") if image else ("txt", "text/plain")
        name = "artifacts/" + identifier.removeprefix("artifact:") + "." + extension
        _need(descriptor["name"] == name and name not in names and name in members
              and descriptor["role"] == "artifact_preview" and descriptor["media_type"] == mime
              and descriptor["document_type"] == "agent-trajviz-artifact-preview"
              and type(descriptor["document_schema_version"]) is int and descriptor["document_schema_version"] == 1)
        binding = descriptor["source_binding"]
        _need(isinstance(binding, Mapping) and set(binding) == {"snapshot_sha256", "step_count", "step_position"}
              and type(binding["step_count"]) is int and type(binding["step_position"]) is int
              and type(binding["snapshot_sha256"]) is str and binding == _binding(index, row), "bundle_artifact_source_mismatch")
        _need(type(derivative["original_sha256"]) is str and _SHA.fullmatch(derivative["original_sha256"]) is not None
              and _integer(derivative["original_byte_size"], MAX_BUNDLE_ARTIFACT_ORIGINAL_BYTES)
              and type(derivative["text_truncated"]) is bool
              and _integer(derivative["masked_matches"], MAX_TEXT_BYTES))
        original_total += derivative["original_byte_size"]
        _need(original_total <= MAX_BUNDLE_ARTIFACT_TOTAL_BYTES, "bundle_artifact_limit")
        body = members[name]
        _need(type(body) is bytes and len(body) <= MAX_BUNDLE_ARTIFACT_BYTES, "bundle_artifact_limit")
        total += len(body)
        _need(total <= MAX_BUNDLE_ARTIFACT_TOTAL_BYTES, "bundle_artifact_limit")
        _need(type(descriptor["sha256"]) is str and descriptor["sha256"] == hashlib.sha256(body).hexdigest()
              and type(descriptor["byte_size"]) is int and descriptor["byte_size"] == len(body),
              "bundle_artifact_identity_mismatch")
        literal = None
        if image:
            _need(not derivative["text_truncated"] and derivative["masked_matches"] == 0
                  and derivative["original_byte_size"] > 0 and type(controls) is int and controls == 0)
            _raster(body)
        else:
            _need(row["kind"] == "file" and derivative["original_byte_size"] <= MAX_TEXT_BYTES
                  and _integer(controls, derivative["original_byte_size"]))
            literal = _text(body)
            _need(len(literal) <= MAX_TEXT_CHARACTERS and redact(literal)[1] == 0, "bundle_artifact_payload_invalid")
            _need(not derivative["text_truncated"] or len(literal) == MAX_TEXT_CHARACTERS)
            _need(derivative["masked_matches"] <= derivative["original_byte_size"])
            if derivative["masked_matches"] == 0:
                # Each represented single-byte control takes three UTF-8 bytes.
                shown_bytes = derivative["original_byte_size"] + 2 * controls
                _need(shown_bytes > len(body) if derivative["text_truncated"] else shown_bytes == len(body))
        names.add(name)
        metadata: dict[str, Any] = {"original": "bundle_manifest_identity_claim", "attachment": "explicit_source_bound_derivative"}
        if controls:
            metadata["control_characters_shown"] = controls
        result[identifier] = ArtifactPreview("ready", None, derivative["original_sha256"], derivative["original_byte_size"],
            None, mime, descriptor["sha256"], body, text=literal, text_truncated=derivative["text_truncated"],
            metadata=MappingProxyType(metadata))
    _need(names == artifact_names)
    _need(not (set(members) - names - {"recording.json", "review-notes.json", "manifest.json"}))
    return result
