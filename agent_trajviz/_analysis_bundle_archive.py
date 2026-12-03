"""Closed-member, bounded portable analysis ZIPs with no extraction."""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
import io
from importlib.resources import files
from itertools import chain
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
from types import MappingProxyType
from typing import Any, cast
import zipfile
import zlib

from ._json_contracts import copy_json
from .errors import TrajVizError

MAX_ARCHIVE_BYTES = 268_435_456
MAX_RECORDING_BYTES = 134_217_728
MAX_NOTES_BYTES = 1_048_576
MAX_MANIFEST_BYTES = 262_144
MAX_EXPANDED_BYTES = 268_435_456
MAX_COMPRESSION_RATIO = 1000
MAX_JSON_NODES = 8_000_000
MAX_JSON_DEPTH = 64
MAX_ARTIFACT_PREVIEWS = 8
MAX_ARTIFACT_PREVIEW_BYTES = 4_194_304
MAX_ARTIFACT_PREVIEW_TOTAL_BYTES = 16_777_216
MAX_ORIGINAL_ARTIFACT_BYTES = 8_388_608
_NAMES = ("manifest.json", "recording.json", "review-notes.json")
_NAME_BYTES = frozenset(name.encode("ascii") for name in _NAMES)
_ARTIFACT_NAME = re.compile(rb"artifacts/[0-9a-f]{32}\.(?:png|txt)\Z")
_ARTIFACT_ID = re.compile(r"artifact:[0-9a-f]{32}\Z")
_COMPONENTS = {"raw", "request_capture", "wait_capture", "review_notes"}
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_CODES = frozenset({"not_local_bundle", "source_unavailable", "source_changed", "bundle_size_limit", "invalid_zip",
    "unsupported_zip", "unsafe_member", "duplicate_member", "member_size_limit", "compression_ratio_limit",
    "invalid_json", "invalid_manifest", "unsupported_bundle_version", "member_set_mismatch", "member_integrity_mismatch"})


class BundleArchiveError(TrajVizError, ValueError):
    """Fixed-safe archive failures with a closed machine-readable code."""

    def __init__(self, code: str = "invalid_zip") -> None:
        self.code = code if code in _CODES else "invalid_zip"
        super().__init__("Invalid portable analysis bundle archive.")


def _need(condition: bool, code: str = "invalid_zip") -> None:
    if not condition:
        raise BundleArchiveError(code)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, eq=False)
class _Manifest(Mapping[str, Any]):
    _data: Mapping[str, Any] = field(repr=False)

    def __getitem__(self, key: str) -> Any:
        return _plain(self._data[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


@dataclass(frozen=True)
class ArchiveRead:
    """Owned verified member bytes and one physical selected-file identity."""

    members: Mapping[str, bytes] = field(repr=False)
    manifest: Mapping[str, Any] = field(repr=False)
    sha256: str
    byte_size: int
    input_sources: tuple[str, ...] = field(default=(), repr=False)


# One JSON string, its body skipped in C. Possessive quantifiers keep no
# backtracking state per escape, and the optional closing quote means a match
# never fails and restarts at a later quote (quadratic on runs of \").
_STRING = re.compile(r'"[^"\\]*+(?:\\.[^"\\]*+)*+(")?', re.S)
_STRING_REST = re.compile(r'[^"\\]*+(?:\\.[^"\\]*+)*+(")?', re.S)
_STRUCTURE_WINDOW = 65536
# Strict UTF-8 decoding rejects encoded surrogates, so only a \uD800-\uDFFF escape adds one.
_SURROGATE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F]")
_SURROGATE = re.compile(r"[\ud800-\udfff]")


def _structure(text: str) -> Iterator[str]:
    """Yield the text with string bodies removed, in bounded pieces.

    Each string becomes "" and an unterminated one a lone quote, so the
    preflight counts the same nodes and depth without visiting recorded text.
    Windows keep the substitution's per-string list small when a text holds
    millions of short strings.
    """
    position, size = 0, len(text)
    while position < size:
        stop = min(size, position + _STRUCTURE_WINDOW)
        piece = _STRING.sub(r'"\1', text[position:stop])
        position = stop
        # A closed string leaves two quotes, so an odd count means the window
        # ended inside the last one: finish that string in the whole text.
        if stop < size and piece.count('"') % 2:
            if piece.endswith("\\"):  # the window ended between an escape's two characters
                piece, stop = piece[:-1], stop + 1
            rest = _STRING_REST.match(text, stop)
            assert rest is not None  # every part of the pattern may be empty
            piece += '"' if rest.group(1) else ""
            position = rest.end()
        yield piece


def _json_preflight(text: Iterable[str], max_depth: int, max_nodes: int) -> None:
    stack: list[list[Any]] = []
    in_string = escaped = primitive = False
    nodes = 0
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
            _need(len(stack) < max_depth + 1, "invalid_json")
            stack.append([char, char == "{"])
            primitive = False
        elif char in "}]":
            _need(bool(stack), "invalid_json")
            stack.pop()
            primitive = False
        elif char == '"':
            if not stack or stack[-1] != ["{", True]:
                _need(len(stack) <= max_depth, "invalid_json")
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
            _need(len(stack) <= max_depth, "invalid_json")
            nodes += 1
            primitive = True
        _need(nodes <= max_nodes, "invalid_json")
    _need(not in_string and not stack, "invalid_json")


def _unique(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _need(key not in result, "invalid_json")
        result[key] = value
    return result


def _integer(value: str) -> int:
    _need(len(value.lstrip("-")) <= 1024, "invalid_json")
    return int(value)


def _float(value: str) -> float:
    number = float(value)
    _need(math.isfinite(number), "invalid_json")
    return number


def _invalid_constant(_value: str) -> Any:
    raise BundleArchiveError("invalid_json")


def _unicode(value: Any) -> None:
    if isinstance(value, str):
        _need(_SURROGATE.search(value) is None, "invalid_json")
    elif isinstance(value, dict):
        for key, item in value.items():
            _unicode(key)
            _unicode(item)
    elif isinstance(value, list):
        for item in value:
            _unicode(item)


def decode_bundle_json(data: bytes, *, max_bytes: int = MAX_RECORDING_BYTES,
                       max_nodes: int = MAX_JSON_NODES, max_depth: int = MAX_JSON_DEPTH) -> Any:
    """Strict finite Unicode JSON, bounded before object decoding allocates it."""
    _need(all(type(limit) is int and limit > 0 for limit in (max_bytes, max_nodes))
          and type(max_depth) is int and max_depth >= 0, "invalid_json")
    _need(type(data) is bytes and len(data) <= max_bytes, "member_size_limit")
    try:
        text = data.decode("utf-8")
        _json_preflight(chain.from_iterable(_structure(text)), max_depth, max_nodes)
        value = json.loads(text, object_pairs_hook=_unique, parse_int=_integer, parse_float=_float,
                           parse_constant=_invalid_constant)
        if _SURROGATE_ESCAPE.search(text) is not None:
            _unicode(value)
        return value
    except BundleArchiveError:
        raise
    except (UnicodeError, ValueError, TypeError, RecursionError, OverflowError):
        raise BundleArchiveError("invalid_json") from None


def _text(value: Any) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= 128 and value == value.strip()
            and all(ord(char) >= 32 and ord(char) != 127 and not 0xD800 <= ord(char) <= 0xDFFF for char in value))


def _artifact_descriptor(member: dict[str, Any], fields: set[str]) -> None:
    _need(set(member) == fields | {"source_binding", "derivative"}, "invalid_manifest")
    identifier = member["id"]
    _need(isinstance(identifier, str) and _ARTIFACT_ID.fullmatch(identifier) is not None, "invalid_manifest")
    image = member["media_type"] == "image/png"
    extension, transform = ("png", "metadata_free_png") if image else ("txt", "masked_utf8_preview")
    _need((image or member["media_type"] == "text/plain")
          and member["name"] == "artifacts/" + identifier.removeprefix("artifact:") + "." + extension
          and member["document_type"] == "agent-trajviz-artifact-preview"
          and type(member["document_schema_version"]) is int and member["document_schema_version"] == 1,
          "invalid_manifest")
    _need(type(member["byte_size"]) is int and 0 <= member["byte_size"] <= MAX_ARTIFACT_PREVIEW_BYTES, "member_size_limit")
    _need(isinstance(member["sha256"], str) and _SHA.fullmatch(member["sha256"]) is not None, "invalid_manifest")
    binding = member["source_binding"]
    _need(isinstance(binding, dict) and set(binding) == {"snapshot_sha256", "step_count", "step_position"}, "invalid_manifest")
    _need(isinstance(binding["snapshot_sha256"], str) and _SHA.fullmatch(binding["snapshot_sha256"]) is not None
          and type(binding["step_count"]) is int and 1 <= binding["step_count"] <= 100_000
          and type(binding["step_position"]) is int and 0 <= binding["step_position"] < binding["step_count"], "invalid_manifest")
    derivative = member["derivative"]
    required = {"transform", "original_sha256", "original_byte_size", "text_truncated", "masked_matches"}
    _need(isinstance(derivative, dict) and required <= set(derivative) <= required | {"control_characters_shown"}, "invalid_manifest")
    controls = derivative.get("control_characters_shown", 0)
    _need(derivative["transform"] == transform
          and isinstance(derivative["original_sha256"], str) and _SHA.fullmatch(derivative["original_sha256"]) is not None
          and type(derivative["original_byte_size"]) is int and 0 <= derivative["original_byte_size"] <= MAX_ORIGINAL_ARTIFACT_BYTES
          and type(derivative["text_truncated"]) is bool
          and type(derivative["masked_matches"]) is int and 0 <= derivative["masked_matches"] <= 2**53 - 1
          and type(controls) is int and 0 <= controls <= min(derivative["original_byte_size"], 1_048_576)
          and (not image or not derivative["text_truncated"] and derivative["masked_matches"] == controls == 0), "invalid_manifest")


def _manifest(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="analysis bundle manifest", max_bytes=MAX_MANIFEST_BYTES, max_nodes=10000, max_depth=12)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise BundleArchiveError("invalid_manifest") from None
    _need(isinstance(data, dict) and set(data) == {"type", "schema_version", "producer", "primary_member", "members", "selection", "omissions"}, "invalid_manifest")
    _need(data["type"] == "agent-trajviz-analysis-bundle" and type(data["schema_version"]) is int
          and data["schema_version"] in {1, 2}, "unsupported_bundle_version")
    with_assets = data["schema_version"] == 2
    producer = data["producer"]
    _need(isinstance(producer, dict) and set(producer) == {"name", "version"}
          and producer["name"] == "agent-trajviz" and _text(producer["version"]), "invalid_manifest")
    _need(data["primary_member"] == "recording", "invalid_manifest")
    selection = data["selection"]
    selection_keys = {"profile", *_COMPONENTS}
    if with_assets:
        selection_keys.add("artifact_previews")
    _need(isinstance(selection, dict) and set(selection) == selection_keys, "invalid_manifest")
    _need(not with_assets or selection["artifact_previews"] is True, "invalid_manifest")
    _need(isinstance(selection["profile"], str) and selection["profile"] in {"canonical", "recorded"}
          and all(type(selection[key]) is bool for key in _COMPONENTS)
          and selection["raw"] == (selection["profile"] == "recorded"), "invalid_manifest")
    members = data["members"]
    maximum = 2 + MAX_ARTIFACT_PREVIEWS if with_assets else 2
    _need(isinstance(members, list) and 1 <= len(members) <= maximum, "invalid_manifest")
    seen: set[str] = set()
    artifacts: set[str] = set()
    asset_bytes = 0
    original_bytes = 0
    fields = {"id", "name", "role", "media_type", "byte_size", "sha256", "document_type", "document_schema_version"}
    for member in members:
        _need(isinstance(member, dict), "invalid_manifest")
        if member.get("role") == "artifact_preview":
            _need(with_assets, "invalid_manifest")
            _artifact_descriptor(member, fields)
            _need(member["id"] not in artifacts, "duplicate_member")
            artifacts.add(member["id"])
            asset_bytes += member["byte_size"]
            original_bytes += member["derivative"]["original_byte_size"]
            continue
        notes = member.get("id") == "review_notes"
        expected = ("review_notes", "review-notes.json", "review_notes", "agent-trajviz-review-notes") if notes else (
            "recording", "recording.json", "canonical_trajectory", "agent-trajviz-trajectory")
        _need(set(member) == (fields | {"source_binding"} if notes else fields), "invalid_manifest")
        _need(tuple(member[key] for key in ("id", "name", "role", "document_type")) == expected, "invalid_manifest")
        _need(member["id"] not in seen, "duplicate_member")
        seen.add(member["id"])
        _need(member["media_type"] == "application/json" and type(member["document_schema_version"]) is int
              and member["document_schema_version"] == 1, "invalid_manifest")
        limit = MAX_NOTES_BYTES if notes else MAX_RECORDING_BYTES
        _need(type(member["byte_size"]) is int and 0 <= member["byte_size"] <= limit, "member_size_limit")
        _need(isinstance(member["sha256"], str) and _SHA.fullmatch(member["sha256"]) is not None, "invalid_manifest")
        if notes:
            binding = member["source_binding"]
            _need(isinstance(binding, dict) and set(binding) == {"snapshot_sha256", "step_count"}, "invalid_manifest")
            _need(isinstance(binding["snapshot_sha256"], str) and _SHA.fullmatch(binding["snapshot_sha256"]) is not None
                  and type(binding["step_count"]) is int and 0 <= binding["step_count"] <= 100000, "invalid_manifest")
    _need(seen == ({"recording", "review_notes"} if selection["review_notes"] else {"recording"}), "member_set_mismatch")
    _need(not with_assets or 1 <= len(artifacts) <= MAX_ARTIFACT_PREVIEWS, "member_set_mismatch")
    _need(max(asset_bytes, original_bytes) <= MAX_ARTIFACT_PREVIEW_TOTAL_BYTES, "member_size_limit")
    omissions = data["omissions"]
    _need(isinstance(omissions, list) and len(omissions) <= 4, "invalid_manifest")
    absent: set[str] = set()
    for omission in omissions:
        _need(isinstance(omission, dict) and set(omission) == {"component", "reason"}, "invalid_manifest")
        component, reason = omission["component"], omission["reason"]
        _need(isinstance(component, str) and component in _COMPONENTS and component not in absent
              and not selection[component] and isinstance(reason, str)
              and reason in {"profile_omission", "not_selected", "not_available"}, "invalid_manifest")
        absent.add(component)
    _need(absent == {key for key in _COMPONENTS if not selection[key]}, "invalid_manifest")
    return cast("dict[str, Any]", data)


def _selected_bytes(source: bytes | str | os.PathLike[str]) -> tuple[bytes, tuple[str, ...]]:
    if isinstance(source, bytes):
        _need(len(source) <= MAX_ARCHIVE_BYTES, "bundle_size_limit")
        return source, ()
    from ._fileio import SourceReadError, _source_descriptor, lexical_path, private_source_path

    try:
        name = os.fspath(source)
    except TypeError:
        raise BundleArchiveError("not_local_bundle") from None
    _need(isinstance(name, str) and bool(name) and "\x00" not in name and not name.startswith(("//", "\\\\"))
          and (not re.match(r"[A-Za-z][A-Za-z0-9+.-]*:", name) or bool(re.match(r"[A-Za-z]:[\\/]", name))), "not_local_bundle")
    path = lexical_path(Path(name).expanduser())
    _need(not private_source_path(path), "not_local_bundle")
    descriptor = final = None
    try:
        descriptor = _source_descriptor(path)
        before = os.fstat(descriptor)
        _need(before.st_size <= MAX_ARCHIVE_BYTES, "bundle_size_limit")
        body = bytearray()
        while len(body) <= MAX_ARCHIVE_BYTES:
            block = os.read(descriptor, min(65536, MAX_ARCHIVE_BYTES + 1 - len(body)))
            if not block:
                break
            body.extend(block)
        _need(len(body) <= MAX_ARCHIVE_BYTES, "bundle_size_limit")
        after = os.fstat(descriptor)
        final = _source_descriptor(path)
        named = os.fstat(final)
        def identity(value: os.stat_result) -> tuple[int, int, int, int, int]:
            return value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns
        _need(identity(before) == identity(after) == identity(named) and len(body) == before.st_size, "source_changed")
        return bytes(body), (str(path),)
    except BundleArchiveError:
        raise
    except (OSError, SourceReadError):
        raise BundleArchiveError("source_unavailable") from None
    finally:
        if final is not None:
            os.close(final)
        if descriptor is not None:
            os.close(descriptor)


def _directory(data: bytes) -> list[tuple[str, int, int, int, int, int]]:
    """Bound central metadata before any ZIP object can allocate an index."""
    _need(len(data) >= 22)
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 65557))
    _need(end >= 0 and end + 22 == len(data))
    _sig, disk, start_disk, disk_count, count, size, offset, comment = struct.unpack_from("<4s4H2IH", data, end)
    _need(disk == start_disk == comment == 0 and disk_count == count and 2 <= count <= 3 + MAX_ARTIFACT_PREVIEWS, "unsupported_zip")
    _need(size != 0xFFFFFFFF and offset != 0xFFFFFFFF and offset + size == end, "unsupported_zip")
    rows = []
    names: set[str] = set()
    artifact_count = 0
    artifact_bytes = 0
    cursor = offset
    for _ in range(count):
        _need(cursor + 46 <= end)
        values = struct.unpack_from("<4s6H3I5H2I", data, cursor)
        sig, made, version, flags, method, _time, _date, crc, compressed, expanded, nlen, extra, note, member_disk, internal, external, local = values
        _need(sig == b"PK\x01\x02")
        _need(version <= 20 and made >> 8 in {0, 3} and flags & ~0x800 == 0 and method in {0, 8}
              and extra == note == member_disk == 0 and internal in {0, 1}, "unsupported_zip")
        _need(cursor + 46 + nlen <= end)
        name_bytes = data[cursor + 46:cursor + 46 + nlen]
        if name_bytes not in _NAME_BYTES:
            _need(_ARTIFACT_NAME.fullmatch(name_bytes) is not None, "unsafe_member")
            artifact_count += 1
            artifact_bytes += expanded
            _need(artifact_count <= MAX_ARTIFACT_PREVIEWS and expanded <= MAX_ARTIFACT_PREVIEW_BYTES
                  and artifact_bytes <= MAX_ARTIFACT_PREVIEW_TOTAL_BYTES, "member_size_limit")
        name = name_bytes.decode("ascii")
        _need(name not in names, "duplicate_member")
        names.add(name)
        mode = external >> 16
        _need(stat.S_IFMT(mode) in {0, stat.S_IFREG} and not external & 0x10
              and external & 0xFFFF & ~0x21 == 0, "unsafe_member")
        _need(local + 30 <= offset)
        lsig, lversion, lflags, lmethod, _ltime, _ldate, lcrc, lcompressed, lexpanded, lname, lextra = struct.unpack_from("<4s5H3I2H", data, local)
        _need(lsig == b"PK\x03\x04" and (lversion, lflags, lmethod, lcrc, lcompressed, lexpanded) ==
              (version, flags, method, crc, compressed, expanded) and lname == nlen and lextra == 0)
        payload = local + 30 + lname
        _need(data[local + 30:payload] == name_bytes and payload + compressed <= offset)
        rows.append((name, local, payload, compressed, expanded, crc))
        cursor += 46 + nlen
    _need(cursor == end)
    previous = 0
    for _name, local, payload, compressed, _expanded, _crc in sorted(rows, key=lambda row: row[1]):
        _need(local == previous)
        previous = payload + compressed
    _need(previous == offset)
    return rows


def _member(data: bytes, row: tuple[str, int, int, int, int, int]) -> bytes:
    name, local, payload, compressed, expanded, crc = row
    limit = {"manifest.json": MAX_MANIFEST_BYTES, "recording.json": MAX_RECORDING_BYTES,
             "review-notes.json": MAX_NOTES_BYTES}.get(name, MAX_ARTIFACT_PREVIEW_BYTES)
    _need(expanded <= limit, "member_size_limit")
    _need(expanded <= max(1, compressed) * MAX_COMPRESSION_RATIO, "compression_ratio_limit")
    method = struct.unpack_from("<H", data, local + 8)[0]
    body = bytearray()
    checksum = 0
    decompressor = zlib.decompressobj(-15) if method == 8 else None

    def take(out: bytes) -> None:
        nonlocal checksum
        _need(len(body) + len(out) <= expanded and len(body) + len(out) <= limit, "member_size_limit")
        body.extend(out)
        checksum = zlib.crc32(out, checksum)

    try:
        for position in range(payload, payload + compressed, 65536):
            chunk = data[position:min(position + 65536, payload + compressed)]
            while chunk:
                take(decompressor.decompress(chunk, min(65536, expanded + 1 - len(body))) if decompressor else chunk)
                chunk = decompressor.unconsumed_tail if decompressor else b""
            if decompressor:
                _need(not decompressor.unused_data, "invalid_zip")
        # A capped call can consume the last input while zlib still holds output.
        while decompressor is not None and not decompressor.eof:
            out = decompressor.decompress(b"", min(65536, expanded + 1 - len(body)))
            if not out:
                break
            take(out)
        _need(decompressor is None or decompressor.eof and not decompressor.unused_data, "invalid_zip")
        _need(len(body) == expanded and checksum == crc, "member_integrity_mismatch")
        _need(len(body) <= max(1, compressed) * MAX_COMPRESSION_RATIO, "compression_ratio_limit")
        return bytes(body)
    except zlib.error:
        raise BundleArchiveError("invalid_zip") from None


def read_bundle_archive(source: bytes | str | os.PathLike[str]) -> ArchiveRead:
    """Read one selected snapshot and verify all declared bytes without extracting."""
    data, inputs = _selected_bytes(source)
    try:
        rows = _directory(data)
        _need(sum(row[4] for row in rows) <= MAX_EXPANDED_BYTES, "bundle_size_limit")
        members: dict[str, bytes] = {}
        for row in rows:
            members[row[0]] = _member(data, row)
            _need(sum(map(len, members.values())) <= MAX_EXPANDED_BYTES, "bundle_size_limit")
        _need("manifest.json" in members and "recording.json" in members, "member_set_mismatch")
        manifest = _manifest(decode_bundle_json(members["manifest.json"], max_bytes=MAX_MANIFEST_BYTES, max_nodes=10000, max_depth=12))
        expected = {"manifest.json", *(member["name"] for member in manifest["members"])}
        _need(set(members) == expected, "member_set_mismatch")
        for member in manifest["members"]:
            body = members[member["name"]]
            _need(len(body) == member["byte_size"] and hashlib.sha256(body).hexdigest() == member["sha256"], "member_integrity_mismatch")
        return ArchiveRead(MappingProxyType(members), _Manifest(_freeze(manifest)), hashlib.sha256(data).hexdigest(), len(data), inputs)
    except BundleArchiveError:
        raise
    except (ValueError, TypeError, KeyError, struct.error, OverflowError):
        raise BundleArchiveError("invalid_zip") from None


def build_bundle_archive(manifest: Mapping[str, Any], members: Mapping[str, bytes]) -> bytes:
    """Produce deterministic stored ZIP bytes with a closed member order."""
    selected = _manifest(manifest)
    _need(isinstance(members, Mapping) and set(members) == {item["name"] for item in selected["members"]}, "member_set_mismatch")
    for item in selected["members"]:
        body = members[item["name"]]
        _need(type(body) is bytes and len(body) == item["byte_size"]
              and hashlib.sha256(body).hexdigest() == item["sha256"], "member_integrity_mismatch")
    manifest_bytes = json.dumps(selected, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    _need(len(manifest_bytes) <= MAX_MANIFEST_BYTES, "member_size_limit")
    payloads = {"manifest.json": manifest_bytes, **members}
    _need(sum(map(len, payloads.values())) <= MAX_EXPANDED_BYTES, "bundle_size_limit")
    planned_size = sum(len(body) + 76 + 2 * len(name.encode()) for name, body in payloads.items()) + 22
    _need(planned_size <= MAX_ARCHIVE_BYTES, "bundle_size_limit")
    target = io.BytesIO()
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_STORED, allowZip64=False) as archive:
        for name in (*_NAMES, *sorted(set(payloads) - set(_NAMES))):
            if name in payloads:
                info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                info.create_system = 3
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                info.compress_type = zipfile.ZIP_STORED
                archive.writestr(info, payloads[name])
    result = target.getvalue()
    _need(len(result) <= MAX_ARCHIVE_BYTES, "bundle_size_limit")
    return result


def analysis_bundle_manifest_schema() -> dict[str, Any]:
    """Return the standalone installed closed manifest schema."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath(
        "schemas", "bundles", "analysis_bundle_manifest.schema.json").read_text(encoding="utf-8")))
