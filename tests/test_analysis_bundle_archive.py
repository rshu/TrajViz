"""Fixed-file archive integrity, hostile metadata and bounded actual reads."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import stat
import struct
import subprocess
import tracemalloc
from unittest.mock import patch
import zipfile

import pytest
from jsonschema import Draft202012Validator

from agent_trajviz import _analysis_bundle_archive as archive
from agent_trajviz.errors import TrajVizError


def fixture(*, notes=False, body=None):
    if body is None:
        body = '{"source":"/not-read","value":"中文"}'.encode()
    members = {"recording.json": body}
    descriptors = [{"id": "recording", "name": "recording.json", "role": "canonical_trajectory",
        "media_type": "application/json", "byte_size": len(body), "sha256": hashlib.sha256(body).hexdigest(),
        "document_type": "agent-trajviz-trajectory", "document_schema_version": 1}]
    if notes:
        members["review-notes.json"] = b'{"local":"opinion"}'
        descriptors.append({"id": "review_notes", "name": "review-notes.json", "role": "review_notes",
            "media_type": "application/json", "byte_size": len(members["review-notes.json"]),
            "sha256": hashlib.sha256(members["review-notes.json"]).hexdigest(),
            "document_type": "agent-trajviz-review-notes", "document_schema_version": 1,
            "source_binding": {"snapshot_sha256": "a" * 64, "step_count": 145}})
    selection = {"profile": "canonical", "raw": False, "request_capture": False, "wait_capture": False, "review_notes": notes}
    manifest = {"type": "agent-trajviz-analysis-bundle", "schema_version": 1,
        "producer": {"name": "agent-trajviz", "version": "controlled"}, "primary_member": "recording",
        "members": descriptors, "selection": selection,
        "omissions": [{"component": key, "reason": "not_selected"} for key in
                      ("raw", "request_capture", "wait_capture", "review_notes") if not selection[key]]}
    return manifest, members


def zip_bytes(manifest=None, members=None, *, compression=zipfile.ZIP_STORED, names=None, configure=None, comment=b""):
    if manifest is None:
        manifest, members = fixture()
    entries = {"manifest.json": json.dumps(manifest).encode(), **members}
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w", compression=compression) as output:
        output.comment = comment
        for name in names if names is not None else entries:
            info = zipfile.ZipInfo(name)
            info.compress_type = compression
            if configure:
                configure(info)
            output.writestr(info, entries.get(name, b"{}"))
    return target.getvalue()


def mutate_header(data, field, value, *, local=True, central=True, member="recording.json"):
    result = bytearray(data)
    with zipfile.ZipFile(io.BytesIO(data)) as file:
        offset = file.getinfo(member).header_offset
    cursor = data.index(b"PK\x01\x02")
    while data[cursor + 46:cursor + 46 + struct.unpack_from("<H", data, cursor + 28)[0]].decode() != member:
        cursor += 46 + sum(struct.unpack_from("<3H", data, cursor + 28))
    positions = {"flags": (6, 8, "H"), "method": (8, 10, "H"), "crc": (14, 16, "I"),
                 "compressed": (18, 20, "I"), "expanded": (22, 24, "I")}
    lp, cp, kind = positions[field]
    if local:
        struct.pack_into("<" + kind, result, offset + lp, value)
    if central:
        struct.pack_into("<" + kind, result, cursor + cp, value)
    return bytes(result)


@pytest.mark.parametrize("notes", [False, True])
def test_deterministic_writer_and_verified_owned_members(notes):
    manifest, members = fixture(notes=notes)
    before = copy.deepcopy(manifest)
    first = archive.build_bundle_archive(manifest, members)
    assert first == archive.build_bundle_archive(manifest, members)
    result = archive.read_bundle_archive(first)
    assert dict(result.manifest) == manifest == before
    assert result.byte_size == len(first) and result.sha256 == hashlib.sha256(first).hexdigest()
    assert result.input_sources == ()
    assert {name: result.members[name] for name in members} == members
    assert archive.decode_bundle_json(result.members["recording.json"])["source"] == "/not-read"
    with pytest.raises(TypeError):
        result.members["recording.json"] = b"changed"
    defensive = result.manifest["members"]
    defensive[0]["sha256"] = "changed"
    assert result.manifest["members"] == manifest["members"]
    with zipfile.ZipFile(io.BytesIO(first)) as file:
        assert file.namelist() == ["manifest.json", "recording.json", *(["review-notes.json"] if notes else [])]
        assert all(item.compress_type == 0 and item.date_time == (1980, 1, 1, 0, 0, 0) for item in file.infolist())


def test_deflated_input_and_pure_import_never_extract_or_open_declared_references():
    data = zip_bytes(compression=zipfile.ZIP_DEFLATED)
    with patch.object(Path, "open", side_effect=AssertionError), patch("builtins.open", side_effect=AssertionError), \
            patch.object(zipfile, "ZipFile", side_effect=AssertionError), \
            patch("socket.socket", side_effect=AssertionError), patch.object(subprocess, "Popen", side_effect=AssertionError):
        result = archive.read_bundle_archive(data)
        assert archive.decode_bundle_json(result.members["recording.json"])["source"] == "/not-read"


@pytest.mark.parametrize("name", ["../recording.json", "/recording.json", "C:/recording.json", "//server/recording.json",
    "folder/recording.json", "Recording.json", "payload.html", "nested.zip", "media.png", "recording.json\x00hidden"])
def test_unknown_unsafe_and_ambiguous_flat_names_are_rejected(name):
    data = zip_bytes(names=["manifest.json", name])
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(data)


def test_duplicate_names_missing_roles_comments_and_trailing_data_reject():
    with pytest.warns(UserWarning, match="Duplicate name"):
        duplicate = zip_bytes(names=["manifest.json", "recording.json", "recording.json"])
    for data in (duplicate,
                 zip_bytes(names=["manifest.json", "review-notes.json"]), zip_bytes(comment=b"not part of the profile"),
                 zip_bytes() + b"hidden trailing data"):
        with pytest.raises(archive.BundleArchiveError):
            archive.read_bundle_archive(data)


@pytest.mark.parametrize("flags", [1, 8, 0x40, 0x2000, 2])
def test_encryption_descriptors_and_unsupported_flags_reject_before_decompression(flags):
    data = mutate_header(zip_bytes(compression=zipfile.ZIP_DEFLATED), "flags", flags)
    with patch.object(archive.zlib, "decompressobj", side_effect=AssertionError), pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(data)


@pytest.mark.parametrize("mode", [stat.S_IFLNK | 0o777, stat.S_IFIFO | 0o600, stat.S_IFDIR | 0o700])
def test_nonregular_external_attributes_reject(mode):
    data = zip_bytes(configure=lambda info: setattr(info, "external_attr", mode << 16))
    with pytest.raises(archive.BundleArchiveError) as error:
        archive.read_bundle_archive(data)
    assert error.value.code == "unsafe_member"


def test_extras_entry_comments_unsupported_compression_and_zip64_count_reject():
    targets = [zip_bytes(configure=lambda info: setattr(info, "extra", b"\xaa\xaa\x00\x00")),
               zip_bytes(configure=lambda info: setattr(info, "comment", b"unlisted metadata")),
               mutate_header(zip_bytes(), "method", 12)]
    data = bytearray(zip_bytes())
    struct.pack_into("<HH", data, len(data) - 22 + 8, 0xFFFF, 0xFFFF)
    targets.append(bytes(data))
    for target in targets:
        with pytest.raises(archive.BundleArchiveError):
            archive.read_bundle_archive(target)


def test_crc_sha_and_size_checks_use_actual_member_bytes():
    manifest, members = fixture()
    forged = copy.deepcopy(manifest)
    forged["members"][0]["sha256"] = "0" * 64
    targets = [zip_bytes(forged, members), mutate_header(zip_bytes(), "crc", 0),
               mutate_header(zip_bytes(), "expanded", 1), mutate_header(zip_bytes(), "expanded", 1000),
               mutate_header(zip_bytes(), "crc", 0, local=False)]
    for target in targets:
        with pytest.raises(archive.BundleArchiveError):
            archive.read_bundle_archive(target)
    with pytest.raises(archive.BundleArchiveError):
        archive.build_bundle_archive(forged, members)


def test_overlapping_local_entries_and_central_offsets_reject():
    data = bytearray(zip_bytes())
    central = data.index(b"PK\x01\x02")
    second = central + 46 + sum(struct.unpack_from("<3H", data, central + 28))
    struct.pack_into("<I", data, second + 42, 0)
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(bytes(data))


def test_deflate_trailing_compressed_junk_is_not_hidden_inside_a_verified_payload():
    data = zip_bytes(compression=zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(io.BytesIO(data)) as file:
        info = file.getinfo("recording.json")
        payload = info.header_offset + 30 + len(info.filename)
        end = payload + info.compress_size
    padding = b"hidden unused compressed bytes"
    result = bytearray(data[:end] + padding + data[end:])
    central = bytes(result).index(b"PK\x01\x02")
    second = central + 46 + sum(struct.unpack_from("<3H", result, central + 28))
    struct.pack_into("<I", result, info.header_offset + 18, info.compress_size + len(padding))
    struct.pack_into("<I", result, second + 20, info.compress_size + len(padding))
    struct.pack_into("<I", result, len(result) - 22 + 16, central)
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(bytes(result))


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(schema_version=2), lambda value: value.update(untrusted_path="/not-read"),
    lambda value: value["producer"].update(version="bad\ud800"),
    lambda value: value["members"][0].update(byte_size=True),
    lambda value: value["members"][0].update(document_schema_version=True),
    lambda value: value["selection"].update(raw=True), lambda value: value["selection"].update(review_notes=True),
    lambda value: value["omissions"].pop(), lambda value: value["omissions"].append(copy.deepcopy(value["omissions"][0])),
])
def test_manifest_contract_is_closed_presence_aware_and_fixed_safe(mutation):
    manifest, members = fixture()
    mutation(manifest)
    with pytest.raises(archive.BundleArchiveError) as error:
        archive.read_bundle_archive(zip_bytes(manifest, members))
    assert isinstance(error.value, (TrajVizError, ValueError))
    assert str(error.value) == "Invalid portable analysis bundle archive."


@pytest.mark.parametrize("raw", [b'{"duplicate":1,"duplicate":2}', b'{"n":NaN}', b'{"n":Infinity}', b'{"n":1e309}',
    b'{"bad":"\\ud800"}', b'{"\\ud800":1}', b'0' * 1025, b'\xef\xbb\xbf{}', b'\xff'])
def test_strict_json_rejects_duplicates_nonfinite_surrogates_and_unsupported_text(raw):
    with pytest.raises(archive.BundleArchiveError):
        archive.decode_bundle_json(raw)


def test_json_depth_and_node_limits_precede_decoder_allocation():
    for data, kwargs in ((b'[[[0]]]', {"max_depth": 1}), (b'[0,0,0]', {"max_nodes": 3}),
                         (b'{"value":0}', {"max_depth": 0})):
        with patch.object(archive.json, "loads", side_effect=AssertionError), pytest.raises(archive.BundleArchiveError):
            archive.decode_bundle_json(data, **kwargs)
    assert archive.decode_bundle_json(b'{"value":0}', max_nodes=2, max_depth=1) == {"value": 0}
    assert archive.decode_bundle_json('"中文 🙂"'.encode(), max_nodes=1, max_depth=0) == "中文 🙂"


def test_actual_expansion_ratio_member_total_and_selected_source_caps(monkeypatch, tmp_path):
    manifest, members = fixture(body=b"x" * 10000)
    compressed = zip_bytes(manifest, members, compression=zipfile.ZIP_DEFLATED)
    with monkeypatch.context() as scoped:
        scoped.setattr(archive, "MAX_COMPRESSION_RATIO", 2)
        with pytest.raises(archive.BundleArchiveError) as error:
            archive.read_bundle_archive(compressed)
        assert error.value.code == "compression_ratio_limit"
    with monkeypatch.context() as scoped:
        scoped.setattr(archive, "MAX_RECORDING_BYTES", 10)
        with pytest.raises(archive.BundleArchiveError):
            archive.read_bundle_archive(compressed)
    data = zip_bytes()
    with monkeypatch.context() as scoped:
        scoped.setattr(archive, "MAX_EXPANDED_BYTES", 10)
        with pytest.raises(archive.BundleArchiveError):
            archive.read_bundle_archive(data)
    selected = tmp_path / "selected.zip"
    selected.write_bytes(data)
    monkeypatch.setattr(archive, "MAX_ARCHIVE_BYTES", len(data) - 1)
    with patch.object(archive.os, "read", side_effect=AssertionError), pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(selected)


def test_selected_regular_file_is_bounded_and_never_follows_leaf_symlink(tmp_path):
    data = zip_bytes()
    selected = tmp_path / "selected.zip"
    selected.write_bytes(data)
    real_read = archive.os.read
    calls = []
    def read(descriptor, count):
        calls.append(count)
        return real_read(descriptor, count)
    with patch.object(archive.os, "read", read):
        result = archive.read_bundle_archive(selected)
    assert result.input_sources == (str(selected),) and result.sha256 == hashlib.sha256(data).hexdigest()
    assert calls and max(calls) <= 65536
    link = tmp_path / "alias.zip"
    try:
        link.symlink_to(selected)
    except (OSError, NotImplementedError):
        pytest.skip("Symlink unavailable on this host")
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(link)


def test_selected_source_change_is_detected_or_prevented_by_held_handle(tmp_path):
    data = zip_bytes()
    selected = tmp_path / "source.zip"
    selected.write_bytes(data)
    real_read = archive.os.read
    attempted, prevented = False, False
    def changing_read(descriptor, count):
        nonlocal attempted, prevented
        result = real_read(descriptor, count)
        if not attempted:
            attempted = True
            try:
                selected.write_bytes(data + b"changed")
            except PermissionError:
                prevented = True
        return result
    with patch.object(archive.os, "read", changing_read):
        try:
            result = archive.read_bundle_archive(selected)
        except archive.BundleArchiveError as error:
            assert attempted and not prevented and error.code == "source_changed"
        else:
            assert attempted and prevented and result.sha256 == hashlib.sha256(data).hexdigest()
            assert selected.read_bytes() == data


def test_ancestor_symlink_is_not_an_approved_source_scope(tmp_path):
    original = tmp_path / "real"
    original.mkdir()
    (original / "source.zip").write_bytes(zip_bytes())
    alias = tmp_path / "alias"
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlink unavailable on this host")
    with pytest.raises(archive.BundleArchiveError):
        archive.read_bundle_archive(alias / "source.zip")


def test_tiny_selected_zip_does_not_preallocate_the_archive_limit(tmp_path):
    selected = tmp_path / "small.zip"
    selected.write_bytes(zip_bytes())
    tracemalloc.start()
    try:
        archive.read_bundle_archive(selected)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 8 * 1024 * 1024


def test_closed_manifest_schema_matches_writer_and_is_defensive():
    schema = archive.analysis_bundle_manifest_schema()
    Draft202012Validator.check_schema(schema)
    for notes in (False, True):
        manifest, _members = fixture(notes=notes)
        Draft202012Validator(schema).validate(manifest)
    schema.clear()
    assert archive.analysis_bundle_manifest_schema()["title"]
