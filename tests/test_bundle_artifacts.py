"""Bundled previews bind exact inert references and retain safe derivatives only."""
from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
import struct
from unittest.mock import patch
import zlib

from PIL import Image, PngImagePlugin
import pytest

import agent_trajviz as tv
from agent_trajviz import _bundle_artifacts as bundles
from agent_trajviz.insight.artifact_inventory import build_artifact_inventory_index


def source(*, mime="text/plain", kind="file", flags=None, count=145):
    steps = [{"role": "user" if i == 0 else "assistant", "parts": []} for i in range(count)]
    steps[-1]["parts"] = [{"type": kind, "mime": mime, "path": "https://invalid.example/unopened", **(flags or {})}]
    run = tv.Trajectory.from_steps(steps)
    [row] = build_artifact_inventory_index(run).rows
    return run, str(row["id"])


def replay(run):
    return tv.Trajectory.from_dict(run.to_dict(include_raw=False))


def png(*, rgba=False, metadata=True):
    image = Image.new("RGBA" if rgba else "RGB", (3, 2), (10, 20, 30, 40) if rgba else (10, 20, 30))
    output = io.BytesIO()
    info = PngImagePlugin.PngInfo()
    if metadata:
        info.add_text("Comment", "CONTROLLED_PRIVATE_METADATA")
    image.save(output, format="PNG", pnginfo=info)
    image.close()
    return output.getvalue()


def chunk(kind, payload):
    return struct.pack(">I", len(payload)) + kind + payload + struct.pack(">I", zlib.crc32(payload, zlib.crc32(kind)))


def shaped_png(width=1, height=1, *, color=2, bits=8, interlace=0, pixels=b"\0\0\0\0", compressed=None, extra=b""):
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, bits, color, 0, 0, interlace))
            + extra + chunk(b"IDAT", zlib.compress(pixels) if compressed is None else compressed) + chunk(b"IEND", b""))


def prepared(body=b"Literal text", **options):
    run, identifier = source(**options)
    members, descriptors = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: body})
    return run, identifier, members, descriptors


def set_body(members, descriptors, body):
    copied = deepcopy(descriptors)
    copied[0].update(byte_size=len(body), sha256=hashlib.sha256(body).hexdigest())
    return {copied[0]["name"]: body}, copied


def no_io():
    stack = ExitStack()
    for name in ("builtins.open", "io.open", "os.open", "pathlib.Path.open", "pathlib.Path.read_bytes", "pathlib.Path.read_text",
                 "socket.create_connection", "socket.socket.connect", "subprocess.run", "subprocess.Popen"):
        stack.enter_context(patch(name, side_effect=AssertionError("No path, network or process access")))
    return stack


def test_empty_selection_has_no_indexing_or_reads():
    with patch.object(bundles, "_index", side_effect=AssertionError("No eager index")), no_io():
        assert bundles.prepare_bundle_artifacts(None, None, None) == ({}, [])
        assert bundles.prepare_bundle_artifacts(None, None, {}) == ({}, [])
        assert bundles.read_bundle_artifacts(None, [], {"recording.json": b"{}"}) == {}


def test_mask_full_text_before_clipping_and_keep_original_identity_separate():
    original = ("A" * 19990 + " sk-" + "X9" * 40 + "\n" + "B" * 30000 + "\napi_key=AnotherSecret9abcdefgh").encode()
    run, identifier, members, descriptors = prepared(original)
    [descriptor] = descriptors
    [body] = members.values()
    assert descriptor["id"] == identifier and descriptor["name"] == "artifacts/" + identifier[9:] + ".txt"
    assert descriptor["source_binding"]["step_position"] == 144 and descriptor["source_binding"]["step_count"] == 145
    assert descriptor["derivative"] == {"transform": "masked_utf8_preview", "original_sha256": hashlib.sha256(original).hexdigest(),
        "original_byte_size": len(original), "text_truncated": True, "masked_matches": 2}
    assert len(body.decode()) == 20000 and b"sk-" not in body and b"X9" * 10 not in body
    assert b"AnotherSecret9" not in body and body != original
    with no_io():
        value = bundles.read_bundle_artifacts(replay(run), descriptors, members)[identifier]
    assert value.text == body.decode() and value.preview_bytes == body and value.preview_sha256 == hashlib.sha256(body).hexdigest()
    assert value.original_sha256 == hashlib.sha256(original).hexdigest() and value.text_truncated
    assert set(value.metadata) == {"original", "attachment"}
    assert "https://invalid.example" not in json.dumps(descriptors)


@pytest.mark.parametrize("rgba", [False, True])
def test_png_derivative_is_metadata_free_and_reader_never_imports_pillow(rgba):
    original = png(rgba=rgba)
    run, identifier, members, descriptors = prepared(original, mime="image/png", kind="image")
    [body] = members.values()
    assert b"CONTROLLED_PRIVATE_METADATA" not in body and b"tEXt" not in body and body != original
    assert descriptors[0]["derivative"]["transform"] == "metadata_free_png"
    with no_io(), patch("agent_trajviz.insight.artifact_preview.import_module", side_effect=AssertionError("No optional decoder")):
        result = bundles.read_bundle_artifacts(replay(run), descriptors, members)[identifier]
    assert result.preview_bytes == body and result.preview_mime == "image/png" and result.text is None
    assert result.original_sha256 != result.preview_sha256


def test_jpeg_writer_transforms_and_source_file_never_opens():
    output = io.BytesIO()
    Image.new("RGB", (5, 3), (15, 20, 25)).save(output, format="JPEG", comment=b"PRIVATE_JPEG")
    run, identifier = source(mime="image/jpeg", kind="image")
    with no_io():
        members, descriptors = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: output.getvalue()})
        result = bundles.read_bundle_artifacts(run, descriptors, members)[identifier]
    assert result.preview_bytes.startswith(b"\x89PNG") and b"PRIVATE_JPEG" not in result.preview_bytes


@pytest.mark.parametrize("flags", [{"redacted": True}, {"hidden": True}, {"observability": "unknown"}])
def test_restricted_reference_cannot_authorize_selected_bytes(flags):
    run, identifier = source(flags=flags)
    with pytest.raises(bundles.BundleArtifactError) as caught:
        bundles.prepare_bundle_artifacts(run, replay(run), {identifier: b"Literal"})
    assert caught.value.code == "bundle_artifact_reference_unavailable"


@pytest.mark.parametrize("options", [{"mime": "x" * 513}, {"flags": {"path": "x" * 4097}}, {"kind": "audio"}, {"kind": "video"}])
def test_truncated_or_unsupported_reference_is_refused(options):
    run, identifier = source(**options)
    with pytest.raises(bundles.BundleArtifactError):
        bundles.prepare_bundle_artifacts(run, replay(run), {identifier: b"Literal"})


def test_replay_snapshot_must_match_and_reference_members_are_explicit():
    run, identifier = source()
    changed = replay(run)
    changed.steps[0]["parts"] = [{"type": "text", "text": "Different recording"}]
    with pytest.raises(bundles.BundleArtifactError, match="could not be validated") as caught:
        bundles.prepare_bundle_artifacts(run, changed, {identifier: b"Literal"})
    assert caught.value.code == "bundle_artifact_source_mismatch"
    with pytest.raises(bundles.BundleArtifactError):
        bundles.prepare_bundle_artifacts(run, replay(run), {"artifact:" + "0" * 32: b"Literal"})


def test_same_snapshot_digest_never_overrides_conflicting_canonical_coordinates():
    run, identifier = source()
    index = build_artifact_inventory_index(run)
    changed = dict(index.rows[0])
    changed["source_ref"] = {**changed["source_ref"], "part_index": 99}
    alternate = replace(index, rows=(changed,), row_by_id={identifier: changed})
    with patch.object(bundles, "build_artifact_inventory_index", side_effect=[index, alternate]), pytest.raises(bundles.BundleArtifactError) as caught:
        bundles.prepare_bundle_artifacts(run, run, {identifier: b"Literal"})
    assert caught.value.code == "bundle_artifact_source_mismatch"


def test_duplicate_legacy_indices_preserve_exact_late_canonical_position():
    run, _identifier = source()
    for step in run.steps:
        step["index"] = 7
    [row] = build_artifact_inventory_index(run).rows
    assert row["source_ref"]["workflow_index"] is None
    identifier = row["id"]
    members, descriptors = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: b"Late literal"})
    assert descriptors[0]["source_binding"]["step_position"] == 144
    assert bundles.read_bundle_artifacts(replay(run), descriptors, members)[identifier].text == "Late literal"


def test_incomplete_or_colliding_index_refuses_even_a_present_reference():
    run, identifier = source()
    index = build_artifact_inventory_index(run)
    incomplete = replace(index, scope={**index.scope, "index_complete": False})
    collided = replace(index, rows=(*index.rows, index.rows[0]))
    for altered in (incomplete, collided):
        with patch.object(bundles, "build_artifact_inventory_index", return_value=altered), pytest.raises(bundles.BundleArtifactError):
            bundles.prepare_bundle_artifacts(run, run, {identifier: b"Literal"})


def test_presence_only_and_empty_recorded_text_remain_valid_explicit_associations():
    run, identifier = source(mime=None, flags={"path": None})
    members, descriptors = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: b""})
    result = bundles.read_bundle_artifacts(run, descriptors, members)[identifier]
    assert result.text == "" and result.original_byte_size == 0 and result.preview_bytes == b""


@pytest.mark.parametrize("value", ["/not/read", bytearray(b"x"), None])
def test_writer_requires_original_bytes(value):
    run, identifier = source()
    with pytest.raises(bundles.BundleArtifactError):
        bundles.prepare_bundle_artifacts(run, run, {identifier: value})


def test_limits_apply_before_transform_or_index(monkeypatch):
    run, identifier = source()
    monkeypatch.setattr(bundles, "MAX_BUNDLE_ARTIFACT_ORIGINAL_BYTES", 3)
    with patch.object(bundles, "_index", side_effect=AssertionError("No index")), pytest.raises(bundles.BundleArtifactError) as caught:
        bundles.prepare_bundle_artifacts(run, run, {identifier: b"1234"})
    assert caught.value.code == "bundle_artifact_limit"
    monkeypatch.setattr(bundles, "MAX_BUNDLE_ARTIFACT_ORIGINAL_BYTES", 8)
    monkeypatch.setattr(bundles, "MAX_BUNDLE_ARTIFACT_TOTAL_BYTES", 3)
    with pytest.raises(bundles.BundleArtifactError):
        bundles.prepare_bundle_artifacts(run, run, {identifier: b"1234"})
    with pytest.raises(bundles.BundleArtifactError):
        bundles.prepare_bundle_artifacts(run, run, {"artifact:" + format(i, "032x"): b"" for i in range(9)})


@pytest.mark.parametrize("mime", ["text/plain\r\n", "text/plain\nCONTROLLED_PRIVATE"])
def test_malformed_recorded_mime_does_not_hide_an_explicit_literal_preview(mime):
    run, identifier = source(mime=mime)
    plan = tv.prepare_analysis_bundle(run, artifacts={identifier: b"Literal"})
    assert tv.read_analysis_bundle(plan.to_zip_bytes()).artifact(identifier).text == "Literal"
    assert "CONTROLLED_PRIVATE" not in json.dumps(plan.preview())


def test_terminal_controls_in_a_bundle_match_the_literal_local_preview():
    run, identifier = source(mime="text/x-log")
    original = b"\x1b[32m2 passed\x1b[0m\n"
    plan = tv.prepare_analysis_bundle(run, artifacts={identifier: original})
    bundle = tv.read_analysis_bundle(plan.to_zip_bytes())
    shown = bundle.artifact(identifier)
    assert shown.text == "␛[32m2 passed␛[0m\n"
    assert shown.metadata["control_characters_shown"] == 2
    assert shown.original_byte_size == len(original)
    assert plan.preview()["artifact_previews"][0]["control_characters_shown"] == 2


def test_declared_original_total_is_bounded_on_read(monkeypatch):
    run, _identifier, members, descriptors = prepared()
    monkeypatch.setattr(bundles, "MAX_BUNDLE_ARTIFACT_TOTAL_BYTES", descriptors[0]["derivative"]["original_byte_size"] - 1)
    with pytest.raises(bundles.BundleArtifactError) as caught:
        bundles.read_bundle_artifacts(run, descriptors, members)
    assert caught.value.code == "bundle_artifact_limit"


@pytest.mark.parametrize("change", [
    lambda d: d.update(extra=True), lambda d: d.update(name="../outside.txt"), lambda d: d.update(sha256="0" * 64),
    lambda d: d.update(byte_size=True), lambda d: d.update(document_schema_version=True),
    lambda d: d["source_binding"].update(step_position=0), lambda d: d["source_binding"].update(step_count=True),
    lambda d: d["derivative"].update(original_byte_size=True), lambda d: d["derivative"].update(masked_matches=True),
    lambda d: d["derivative"].update(text_truncated=1), lambda d: d["derivative"].update(original_sha256="invalid"),
])
def test_reader_validates_closed_descriptors_exact_values_and_binding(change):
    run, _identifier, members, descriptors = prepared()
    altered = deepcopy(descriptors)
    change(altered[0])
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, altered, members)


@pytest.mark.parametrize("body", [b"sk-" + b"A9" * 30, b"api_key=MixedSecret9abcdefgh", b"bad\0control", b"\xff", b"x" * 20001])
def test_reader_rejects_unmasked_or_invalid_text_even_with_correct_member_hash(body):
    run, _identifier, members, descriptors = prepared()
    members, descriptors = set_body(members, descriptors, body)
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, descriptors, members)


@pytest.mark.parametrize("change", [
    {"text_truncated": True}, {"original_byte_size": 0}, {"original_byte_size": 1},
    {"masked_matches": 1000},
])
def test_text_descriptor_must_match_possible_transform_lengths_and_counts(change):
    run, _identifier, members, descriptors = prepared()
    descriptors[0]["derivative"].update(change)
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, descriptors, members)


@pytest.mark.parametrize("body", [
    shaped_png(pixels=b"\x05\0\0\0"), shaped_png(pixels=b"\0\0\0"), shaped_png(pixels=b"\0" * 1000000),
    shaped_png(compressed=zlib.compress(b"\0\0\0\0") + b"trailing"), shaped_png(color=0, pixels=b"\0\0"),
    shaped_png(interlace=1), shaped_png(extra=chunk(b"tEXt", b"private\0metadata")),
    shaped_png(extra=chunk(b"PLTE", b"\0\0\0")), shaped_png() + b"tail", shaped_png(width=1601),
])
def test_core_png_reader_rejects_non_derivatives_and_bounded_inflate_mismatch(body):
    run, _identifier, members, descriptors = prepared(png(), mime="image/png", kind="image")
    members, descriptors = set_body(members, descriptors, body)
    with patch("agent_trajviz.insight.artifact_preview.import_module", side_effect=AssertionError("No Pillow")), pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, descriptors, members)


def test_unknown_members_duplicate_descriptors_and_derived_type_mismatch_refuse():
    run, identifier, members, descriptors = prepared()
    for supplied in ([*descriptors, *descriptors], []):
        with pytest.raises(bundles.BundleArtifactError):
            bundles.read_bundle_artifacts(run, supplied, members)
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, descriptors, {**members, "artifacts/" + "0" * 32 + ".txt": b"extra"})
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, descriptors, {**members, "unknown.bin": b"extra"})
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(None, [], {"unknown.bin": b"extra"})
    members, altered = set_body(members, descriptors, shaped_png())
    altered[0].update(name="artifacts/" + identifier[9:] + ".png", media_type="image/png")
    altered[0]["derivative"]["transform"] = "metadata_free_png"
    renamed = {altered[0]["name"]: next(iter(members.values()))}
    with pytest.raises(bundles.BundleArtifactError):
        bundles.read_bundle_artifacts(run, altered, renamed)


def test_determinism_originals_never_retained_and_returns_do_not_share_descriptor_dicts():
    run, identifier = source()
    original = b"Authorization: Bearer CONTROLLEDSECRET123456789"
    before = deepcopy(run.to_dict(include_raw=True))
    first = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: original})
    second = bundles.prepare_bundle_artifacts(run, replay(run), {identifier: original})
    assert first == second and original not in first[0].values()
    first[1][0]["source_binding"]["step_position"] = 0
    assert second[1][0]["source_binding"]["step_position"] == 144
    assert run.to_dict(include_raw=True) == before


def test_error_never_echoes_source_or_input():
    error = bundles.BundleArtifactError("PRIVATE_SOURCE_CANARY")
    assert error.code == "invalid_bundle_artifacts" and "PRIVATE_SOURCE_CANARY" not in str(error)
    assert isinstance(error, ValueError)
