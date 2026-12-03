"""Fixed-file archive integrity, hostile metadata and bounded actual reads."""
from __future__ import annotations

import copy
import hashlib
import io
import json
from pathlib import Path
import random
import stat
import struct
import subprocess
import time
import tracemalloc
from unittest.mock import patch
import zipfile
import zlib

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


class HeldOutput:
    """Consume every input byte but keep output beyond each cap, as zlib may."""

    unconsumed_tail = b""
    _inflate = staticmethod(zlib.decompressobj)  # the original, before a test patches it

    def __init__(self, wbits):
        self._inner = self._inflate(wbits)
        self._held = b""

    @property
    def eof(self):
        return self._inner.eof and not self._held

    @property
    def unused_data(self):
        return self._inner.unused_data

    def decompress(self, data, max_length):
        self._held += self._inner.decompress(data)
        out, self._held = self._held[:max_length], self._held[max_length:]
        return out


@pytest.mark.parametrize("size", [65537, 65540, 196609])
def test_deflated_member_with_pending_output_after_last_chunk_is_accepted(size):
    body = b"a" * size
    data = zip_bytes(*fixture(body=body), compression=zipfile.ZIP_DEFLATED)
    assert archive.read_bundle_archive(data).members["recording.json"] == body
    # Whether zlib holds output after its last input depends on the build.
    with patch.object(archive.zlib, "decompressobj", HeldOutput):
        assert archive.read_bundle_archive(data).members["recording.json"] == body
        with pytest.raises(archive.BundleArchiveError) as error:
            archive.read_bundle_archive(mutate_header(data, "expanded", size - 1))
        assert error.value.code == "member_size_limit"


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


def _oracle_preflight(text, max_depth, max_nodes):
    """The per-character structural scan the decoder shipped with: True when it accepts."""
    stack, nodes = [], 0
    in_string = escaped = primitive = False
    for char in text:
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char.isspace():
            continue
        if char in "{[":
            nodes += 1
            if len(stack) >= max_depth + 1:
                return False
            stack.append([char, char == "{"])
            primitive = False
        elif char in "}]":
            if not stack:
                return False
            stack.pop()
            primitive = False
        elif char == '"':
            if not stack or stack[-1] != ["{", True]:
                if len(stack) > max_depth:
                    return False
                nodes += 1
            in_string, primitive = True, False
        elif char == ":":
            if stack:
                stack[-1][1] = False
            primitive = False
        elif char == ",":
            if stack and stack[-1][0] == "{":
                stack[-1][1] = True
            primitive = False
        elif not primitive:
            if len(stack) > max_depth:
                return False
            nodes += 1
            primitive = True
        if nodes > max_nodes:
            return False
    return not in_string and not stack


_REJECTED = object()


def _oracle_decode(data, max_depth, max_nodes):
    try:
        text = data.decode("utf-8")
        if not _oracle_preflight(text, max_depth, max_nodes):
            return _REJECTED
        value = json.loads(text, object_pairs_hook=archive._unique, parse_int=archive._integer,
                           parse_float=archive._float, parse_constant=archive._invalid_constant)
    except (UnicodeError, ValueError, TypeError, RecursionError, OverflowError):
        return _REJECTED
    pending = [value]
    while pending:
        item = pending.pop()
        if isinstance(item, str) and any(0xD800 <= ord(char) <= 0xDFFF for char in item):
            return _REJECTED
        pending.extend([*item.keys(), *item.values()] if isinstance(item, dict) else item if isinstance(item, list) else ())
    return value


class _Decoded(Exception):
    """json.loads was reached, so the structural preflight accepted the text."""


def _reach(*_args, **_kwargs):
    raise _Decoded


def _decoded(data, max_depth, max_nodes):
    try:
        return archive.decode_bundle_json(data, max_depth=max_depth, max_nodes=max_nodes)
    except archive.BundleArchiveError:
        return _REJECTED


def _random_text(rng, surrogates):
    alphabet = ["a", "Z", "0", " ", '"', "\\", "/", "\n", "\t", "\x00", "\x7f", "中", "🙂", "\u2028",
                "{", "}", "[", "]", ":", ",", "u", "d8", *(["\ud800", "\udfff"] if surrogates else [])]
    return "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 6)))


def _random_value(rng, depth, surrogates):
    kind = rng.randrange(8 if depth < 5 else 5)
    if kind in {0, 1}:
        return _random_text(rng, surrogates)
    if kind == 2:
        return rng.choice([True, False, None, 0, -17, 10**30, 0.5, -1.25e-7])
    if kind == 3:
        return ""
    if kind == 4:
        return rng.randint(-10**6, 10**6)
    if kind in {5, 6}:
        return [_random_value(rng, depth + 1, surrogates) for _ in range(rng.randint(0, 4))]
    return {_random_text(rng, surrogates): _random_value(rng, depth + 1, surrogates) for _ in range(rng.randint(0, 4))}


def _samples(seed, count):
    rng = random.Random(seed)
    for _ in range(count):
        ascii_only = rng.random() < 0.5
        text = json.dumps(_random_value(rng, 0, ascii_only), ensure_ascii=ascii_only, indent=rng.choice([None, 1, "\t"]),
                          separators=rng.choice([None, (",", ":"), (" , ", " : ")]))
        limits = rng.randint(0, 5), rng.randint(1, 40)
        yield text, limits
        # Invalid snippets: truncation, deletion, insertion and random structural noise.
        cut = rng.randint(0, len(text))
        noise = "".join(rng.choice('{}[]:,"\\ x0') for _ in range(rng.randint(1, 12)))
        for broken in (text[:cut], text[:cut] + text[cut + 1:], text[:cut] + rng.choice('{}[]:,"\\') + text[cut:], noise):
            yield broken, limits


@pytest.mark.parametrize("window", [1, 2, 3, 5, 8, None])
def test_faster_preflight_agrees_with_the_per_character_scan(monkeypatch, window):
    # Tiny windows cut strings and escapes at every position; None keeps the shipped window.
    if window is not None:
        monkeypatch.setattr(archive, "_STRUCTURE_WINDOW", window, raising=False)
    for text, (max_depth, max_nodes) in _samples(window or 0, 1000):
        data = text.encode("utf-8")
        expected = _oracle_decode(data, max_depth, max_nodes)
        result = _decoded(data, max_depth, max_nodes)
        assert result is _REJECTED if expected is _REJECTED else result == expected, text
        with patch.object(archive.json, "loads", _reach):
            try:
                archive.decode_bundle_json(data, max_depth=max_depth, max_nodes=max_nodes)
            except _Decoded:
                accepted = True
            except archive.BundleArchiveError:
                accepted = False
        assert accepted is _oracle_preflight(text, max_depth, max_nodes), text


def test_preflight_skips_string_bodies(monkeypatch):
    # The structural scan is per character in Python, so it must not visit
    # recorded text, only the structure around it.
    preflight, seen = archive._json_preflight, []

    def spy(text, max_depth, max_nodes):
        text = "".join(text)
        seen.append(text)
        return preflight(text, max_depth, max_nodes)

    monkeypatch.setattr(archive, "_json_preflight", spy)
    steps = [{"text_preview": 'Recorded "quoted" text \\ with escapes 中文 ' * 200, "tool_calls": [
        {"tool_name": "bash", "input": {"cmd": "printf '%s\\n' \"value\""}, "output": "line\n" * 500}]} for _ in range(40)]
    data = json.dumps({"steps": steps}, ensure_ascii=False, separators=(",", ":")).encode()
    assert archive.decode_bundle_json(data) == {"steps": steps}
    assert len(seen) == 1 and len(seen[0]) * 100 < len(data)
    assert seen[0].startswith('{"":[{"":"",""')


def test_surrogate_check_walks_values_only_for_surrogate_escapes(monkeypatch):
    def walked(_value):
        raise AssertionError("walked decoded values without a surrogate escape")

    with monkeypatch.context() as scoped:
        scoped.setattr(archive, "_unicode", walked)
        plain = {"text": "中文 🙂 \"q\" \\ \n", "\u00e9": ["\u2028", "\\x"]}
        assert archive.decode_bundle_json(json.dumps(plain, ensure_ascii=False).encode()) == plain
        assert archive.decode_bundle_json(b'{"escaped":"\\u00e9\\u4e2d\\uFFFD"}') == {"escaped": "\u00e9\u4e2d\ufffd"}
    for raw in (b'{"bad":"\\ud800"}', b'{"\\udfff":1}', b'["\\uDBFF"]', b'{"low":"x\\uDE00y"}', b'["\\ud83d","\\ude00"]'):
        with pytest.raises(archive.BundleArchiveError):
            archive.decode_bundle_json(raw)
    assert archive.decode_bundle_json(b'{"pair":"\\ud83d\\ude00","max":"\\uDBFF\\uDFFF"}') == {"pair": "😀", "max": "\U0010ffff"}
    assert archive.decode_bundle_json(b'{"lit":"\\\\ud800"}') == {"lit": "\\ud800"}


# Named ids: pytest would otherwise spell each 2 MB input into its test id.
@pytest.mark.parametrize("data", [b'"' + b'\\"' * 1_000_000, b'"' + b'\\n' * 1_000_000 + b'"',
                                  b"{" + b'""' * 1_000_000 + b"}", b'{"a":"' + b"x" * 2_000_000],
                         ids=["unterminated-escaped-quotes", "escaped-newlines", "million-empty-keys",
                              "unterminated-long-string"])
def test_hostile_strings_and_escape_runs_stay_linear_and_bounded(data):
    # One string of escapes, an unterminated escaped-quote run and millions of
    # empty keys: neither regex backtracking nor a substitution list may grow with them.
    expected = _oracle_decode(data, archive.MAX_JSON_DEPTH, archive.MAX_JSON_NODES)
    started = time.perf_counter()
    result = _decoded(data, archive.MAX_JSON_DEPTH, archive.MAX_JSON_NODES)
    assert time.perf_counter() - started < 10
    assert result is _REJECTED if expected is _REJECTED else result == expected
    tracemalloc.start()
    try:
        _decoded(data, archive.MAX_JSON_DEPTH, archive.MAX_JSON_NODES)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # The 2 MB text and its decoded value fit; per-string or per-escape state would not.
    assert peak < 16 * 1024 * 1024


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
