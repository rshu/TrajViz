"""Import an explicitly selected, fingerprinted ATIF family ZIP."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import io
from pathlib import PurePosixPath
import re
import stat
import struct
from typing import Any
import zipfile
import zlib

from ..._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from ..._json_contracts import SnapshotDigest
from ..import_report import builtin_adapter, manifest_member, portable_name, stamp_file_import
from ..pricing_capture import charge_evidence
from .atif import MAX_DOCUMENTS, MAX_EMBEDDED_DEPTH, MAX_JSON_BYTES, MAX_JSON_DEPTH, MAX_JSON_NODES, MAX_STEPS, _convert, _InvalidAtif, _pointer

_MANIFEST = "atif-family.json"
_TYPE = "agent-trajviz-atif-family"
_MAX_MANIFEST_BYTES = 262_144
_MAX_PATH = 1024
_MAX_DIRECTORY_BYTES = 524_288
_MAX_COMPRESSION_RATIO = 1000
_SHA = re.compile(r"[0-9a-f]{64}")
_URI = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
_ORDER_WARNING = "ATIF archive rows follow the recorded document order and explicit family links. Cross-member timing and continuation task attribution are unavailable."


def _error(message: str, *, code: str = "invalid_atif_family") -> _InvalidAtif:
    return _InvalidAtif("", message, code=code)


def _name(value: object) -> str:
    if (not isinstance(value, str) or not value or len(value) > _MAX_PATH or value.startswith("/")
            or _URI.match(value) or "\\" in value or "#" in value or "?" in value
            or any(ord(char) < 32 or ord(char) == 127 for char in value)
            or len(value.split("/")) > MAX_EMBEDDED_DEPTH
            or any(part in {"", ".", ".."} for part in value.split("/"))):
        raise _error("ATIF family members require simple relative POSIX paths.", code="unsafe_atif_member")
    return value


def _directory_count(data: bytes) -> int | None:
    """Bound the ZIP central directory and return its declared entry count."""
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 65_557))
    if end < 0 or end + 22 > len(data):
        return None
    _, disk, start_disk, disk_count, count, size, offset, comment = struct.unpack_from("<4s4H2IH", data, end)
    if (disk == start_disk == 0 and disk_count == count and 1 <= count <= MAX_DOCUMENTS * 2 + 1
            and size <= _MAX_DIRECTORY_BYTES and offset + size == end and end + 22 + comment == len(data)):
        return count
    return None


def _members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    if len(archive.infolist()) > MAX_DOCUMENTS * 2 + 1:
        raise _error("ATIF archive member count exceeds the import limit.", code="size_limit")
    members: dict[str, zipfile.ZipInfo] = {}
    names: set[str] = set()
    for item in archive.infolist():
        directory = item.is_dir()
        original = item.orig_filename
        name = _name(original[:-1] if directory and original.endswith("/") else original)
        mode = stat.S_IFMT(item.external_attr >> 16)
        if mode not in {0, stat.S_IFDIR if directory else stat.S_IFREG} or name in names:
            raise _error("Unsafe or duplicate member in ATIF family archive.", code="unsafe_atif_member")
        names.add(name)
        if directory:
            continue
        if (item.flag_bits & 1 or item.compress_type not in {zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED}
                or item.file_size > max(1, item.compress_size) * _MAX_COMPRESSION_RATIO):
            raise _error("Unsupported compression or expansion ratio in ATIF family archive.", code="unsafe_atif_member")
        members[name] = item
    return members


def _read(archive: zipfile.ZipFile, info: zipfile.ZipInfo, limit: int) -> bytes:
    if info.file_size > limit:
        raise _error("ATIF archive expanded member size exceeds the import limit.", code="size_limit")
    with archive.open(info) as source:
        data = source.read(limit + 1)
    if len(data) != info.file_size or len(data) > limit:
        raise _error("ATIF archive expanded member size mismatches its receipt.", code="atif_member_integrity")
    return data


def _manifest(data: bytes) -> tuple[str, dict[str, str]]:
    value = decode_bundle_json(data, max_bytes=_MAX_MANIFEST_BYTES, max_nodes=4096, max_depth=8)
    if (not isinstance(value, dict) or set(value) != {"type", "schema_version", "root", "members"}
            or value["type"] != _TYPE or type(value["schema_version"]) is not int or value["schema_version"] != 1
            or not isinstance(value["members"], dict) or not 1 <= len(value["members"]) <= MAX_DOCUMENTS):
        raise _error("Expected a v1 ATIF family manifest with a root and SHA-256 member list.")
    root = _name(value["root"])
    hashes = {}
    fingerprints = set()
    for member, digest in value["members"].items():
        path = _name(member)
        if not path.endswith(".json") or path == _MANIFEST or not isinstance(digest, str) or not _SHA.fullmatch(digest):
            raise _error("ATIF family members require JSON paths and lowercase SHA-256 digests.")
        if digest in fingerprints:
            raise _error("ATIF family members require distinct source fingerprints.")
        hashes[path] = digest
        fingerprints.add(digest)
    if root not in hashes:
        raise _error("ATIF family root must appear in the member list.")
    return root, hashes


@dataclass(frozen=True)
class Link:
    target: str
    kind: str
    origin: str
    source_ref: dict[str, Any]
    launch: tuple[str, str, str] | None = None


def _linked_member(member: str, reference: str, family: dict, warnings: set[str]) -> str | None:
    if not reference or any(ord(char) < 32 or ord(char) == 127 for char in reference):
        raise _error("Malformed trajectory path in ATIF family.")
    if reference.startswith(("/", "\\")) or _URI.match(reference):
        warnings.add("External ATIF trajectory references are retained without opening paths.")
        return None
    target = str(PurePosixPath(member).parent / _name(reference))
    if target not in family:
        raise _error("A relative ATIF reference does not name an explicitly listed archive member.")
    return target


def _links(family: dict, root: str, warnings: set[str]) -> dict[str, list[Link]]:
    outgoing: dict[str, list[Link]] = defaultdict(list)
    incoming = set()

    def add(member: str, link: Link) -> None:
        if link.target == root or link.target in incoming:
            raise _error("ATIF archive relationships have a cycle or competing owners.")
        incoming.add(link.target)
        outgoing[member].append(link)

    for member, result in family.items():
        documents = result["_atif_documents"]
        members = {document["document_pointer"]: document for document in documents}
        embedded = {(document["parent_document_pointer"], document["trajectory_id"]) for document in documents[1:]}
        member_id = documents[0]["member_id"]
        for document in documents:
            reference = document["continued_trajectory_ref"]
            if reference is None:
                continue
            target = _linked_member(member, reference, family, warnings)
            if target is None:
                continue
            before, after = document["session_id"], family[target]["_atif_documents"][0]["session_id"]
            if before and after and before != after:
                raise _error("ATIF continuation records disagree on their session identity.")
            pointer = _pointer(document["native_document_pointer"], "continued_trajectory_ref")
            add(member, Link(target, "continuation", document["document_pointer"],
                             {"member_id": member_id, "json_pointer": pointer}))
        for row in result["_atif_parsed_steps"]:
            scope = row["_atif"]["document_pointer"]
            for part in row["parts"]:
                if part["type"] != "observation":
                    continue
                observation = part["_atif"]
                for position, ref in enumerate(observation.get("subagent_trajectory_ref") or []):
                    identity, path = ref.get("trajectory_id"), ref.get("trajectory_path")
                    has_embedded = (scope, identity) in embedded
                    if path is None:
                        if not has_embedded:
                            warnings.add("Some ATIF child references remain unresolved.")
                        continue
                    target = _linked_member(member, path, family, warnings)
                    if target is None:
                        continue
                    if has_embedded:
                        raise _error("An ATIF child reference identifies both an embedded and an archive document.")
                    selected = family[target]["_atif_documents"][0]
                    if identity is not None and identity != selected["trajectory_id"]:
                        raise _error("An ATIF child reference disagrees with the selected archive document identity.")
                    session = ref.get("session_id")
                    if session and selected["session_id"] and session != selected["session_id"]:
                        raise _error("An ATIF child reference disagrees with the selected archive session identity.")
                    if row["_atif"]["is_copied_context"] is True:
                        warnings.add("Copied-context references alone do not attach ATIF archive members.")
                        continue
                    call = observation["source_call_id"]
                    launch = (row["id"], row["message_id"], call) if call is not None else None
                    pointer = f"{observation['json_pointer']}/subagent_trajectory_ref/{position}/trajectory_path"
                    add(member, Link(target, "subagent", scope,
                                     {"member_id": members[scope]["member_id"], "json_pointer": pointer}, launch))
    return outgoing


def _place_children(
    result: dict, parent: dict | None, via: Link | None,
    placed_documents: dict[str, dict], depth_by_scope: dict[str, int], first_rows: dict[str, dict],
) -> None:
    """Retain structural lane ancestry independently of qualified call ownership."""
    documents = result["_atif_documents"]
    rows: dict[str, list[dict]] = defaultdict(list)
    for row in result["_atif_parsed_steps"]:
        rows[row["_atif"]["document_pointer"]].append(row)
    for item in documents:
        scope = item["document_pointer"]
        original_parent = item["parent_document_pointer"]
        if item is documents[0] and parent is not None and via is not None:
            if via.kind == "subagent":
                item["parent_document_pointer"] = via.origin
            else:
                # Retain the continued lane's ancestry, without carrying forward a launch.
                item["parent_document_pointer"] = parent["parent_document_pointer"]
                item["continued_from_document_pointer"] = via.origin
        ancestor = item["parent_document_pointer"]
        depth = depth_by_scope[ancestor] + 1 if ancestor is not None else 0
        if depth > MAX_EMBEDDED_DEPTH:
            raise _error("ATIF family hierarchy exceeds the nesting limit.", code="size_limit")
        depth_by_scope[scope] = depth
        placed_documents[scope] = item
        first_rows[scope] = rows[scope][0]
        parent_row = first_rows.get(ancestor)
        for row in rows[scope]:
            meta = row["_atif"]
            meta["parent_document_pointer"] = ancestor
            row["is_sub_agent"], row["session_depth"] = depth > 0, depth
            if parent_row is not None:
                row.update(parent_agent_id=parent_row["agent"] if depth > 1 else "",
                           parent_session_id=parent_row["session_id"])
            if item is documents[0] and via is not None:
                meta["archive_relation"] = via.kind
                meta["archive_relationship_source_ref"] = via.source_ref
                if via.kind == "continuation":
                    meta["continued_from_document_pointer"] = via.origin
                elif via.launch is not None:
                    owner_id, message_id, call_id = via.launch
                    row.update(_spawn_call_id=call_id, parent_id=owner_id)
                    meta.update(launch_parent_document_pointer=via.origin,
                                launch_parent_message_id=message_id, launch_parent_step_id=owner_id)
            elif original_parent is not None and depth <= 1:
                # Preserve the existing first-level embedded label convention.
                row["parent_agent_id"] = ""


def _combine(family: dict, root: str, warnings: set[str]) -> dict:
    outgoing = _links(family, root, warnings)
    pending = [(root, None, 0)]
    ordered = []
    visited = set()
    placed_documents: dict[str, dict] = {}
    depths: dict[str, int] = {}
    first_rows: dict[str, dict] = {}
    receipts = []
    while pending:
        member, via, depth = pending.pop()
        if member in visited or depth > MAX_EMBEDDED_DEPTH:
            raise _error("ATIF archive family relationships are cyclic or exceed the nesting limit.")
        visited.add(member)
        result = family[member]
        ordered.append(result)
        parent = placed_documents.get(via.origin) if via is not None else None
        _place_children(result, parent, via, placed_documents, depths, first_rows)
        if via is not None:
            receipts.append({"kind": via.kind, "source_ref": via.source_ref,
                             "target_member_id": result["_atif_documents"][0]["member_id"]})
        pending.extend((link.target, link, depth + 1) for link in reversed(outgoing[member]))
    if visited != family.keys():
        raise _error("ATIF archive contains members without an unambiguous reference from the declared root.")
    combined = dict(family[root])
    combined["_atif_parsed_steps"] = [row for result in ordered for row in result["_atif_parsed_steps"]]
    combined["_atif_documents"] = list(placed_documents.values())
    combined["_atif_archive"] = {
        "schema_version": 1, "root": root, "links": receipts,
        "members": {member: result["_atif_document"] for member, result in family.items()},
    }
    combined["_charge_evidence"] = charge_evidence(
        producer="atif", facts=(fact for result in ordered for fact in result["_charge_evidence"]["facts"]),
        truncated_facts=sum(result["_charge_evidence"]["truncated_facts"] for result in ordered),
    )
    omitted = []
    field_bytes = 0
    for result in ordered:
        scope = result["_atif_documents"][0]["document_pointer"]
        for pointer in result["_atif_unsupported_fields"]:
            entry = scope + pointer
            size = len(entry.encode())
            if len(omitted) < 1000 and field_bytes + size <= 512 * 1024:
                omitted.append(entry)
                field_bytes += size
    combined["_atif_unsupported_fields"] = omitted
    combined["_atif_unsupported_fields_total"] = sum(result["_atif_unsupported_fields_total"] for result in ordered)
    if len(omitted) < combined["_atif_unsupported_fields_total"]:
        warnings.add("Unsupported ATIF field locations are shown as a bounded preview.")
    for result in ordered:
        warnings.update(result["_load_warnings"])
    if len(ordered) > 1:
        warnings.add(_ORDER_WARNING)
        combined["timing"] = {"total_duration": None, "started_at": "", "finished_at": ""}
    combined["_load_warnings"] = sorted(warnings)
    child_count = sum(len(result["_atif_documents"]) - 1 for result in ordered) + sum(
        receipt["kind"] == "subagent" for receipt in receipts
    )
    combined["metadata"] = {**combined["metadata"], "sub_agent_count": child_count}
    combined["_capabilities"] = {
        **combined["_capabilities"],
        "has_session_hierarchy": child_count > 0,
        "has_tool_calls": any(result["_capabilities"]["has_tool_calls"] for result in ordered),
        "has_runtime_token_usage": any(result["_capabilities"]["has_runtime_token_usage"] for result in ordered),
        "has_reasoning_content": any(result["_capabilities"]["has_reasoning_content"] for result in ordered),
        "has_complete_tool_outcomes": all(result["_capabilities"]["has_complete_tool_outcomes"] for result in ordered),
    }
    return combined


def _load(archive: zipfile.ZipFile, data: bytes, source_path: str, source_sha: str) -> dict:
    files = _members(archive)
    manifest_data = _read(archive, files[_MANIFEST], _MAX_MANIFEST_BYTES)
    root, hashes = _manifest(manifest_data)
    if files.keys() != {_MANIFEST, *hashes}:
        raise _error("ATIF family archive files must exactly match the manifest.")
    if sum(files[name].file_size for name in hashes) > MAX_JSON_BYTES:
        raise _error("ATIF family JSON exceeds the expanded import budget.", code="size_limit")
    family: dict[str, dict] = {}
    receipts = [
        manifest_member(portable_name(source_path), "container", sha256=source_sha, byte_size=len(data)),
        manifest_member(_MANIFEST, "manifest", data=manifest_data, records=1),
    ]
    document_count = step_count = 0
    identities = set()
    json_budget = SnapshotDigest(max_bytes=MAX_JSON_BYTES * 2, max_nodes=MAX_JSON_NODES,
                                 error_type=lambda _code: _error("ATIF family JSON exceeds the import budget.", code="size_limit"))
    for member in (root, *sorted(hashes.keys() - {root})):
        body = _read(archive, files[member], MAX_JSON_BYTES)
        sha256 = hashlib.sha256(body).hexdigest()
        if sha256 != hashes[member]:
            raise _error("ATIF archive member SHA-256 does not match the manifest.", code="atif_member_integrity")
        document = decode_bundle_json(body, max_bytes=MAX_JSON_BYTES,
                                      max_nodes=max(1, MAX_JSON_NODES - json_budget.nodes), max_depth=MAX_JSON_DEPTH)
        json_budget.add(document)
        receipt = manifest_member(member, "parent" if member == root else "data", sha256=sha256,
                                  byte_size=len(body), records=1)
        projection = _convert(document, f"{source_path}!/{member}", member_id=receipt["id"],
                              scope_prefix=_pointer("/members", member), label_prefix=member if member != root else "")
        native = projection["_atif_documents"][0]
        identity = native["trajectory_id"]
        if identity:
            if identity in identities:
                raise _error("ATIF archive root documents need distinct recorded trajectory IDs.")
            identities.add(identity)
        document_count += len(projection["_atif_documents"])
        step_count += len(projection["_atif_parsed_steps"])
        if document_count > MAX_DOCUMENTS or step_count > MAX_STEPS:
            raise _error("ATIF family document or step count exceeds the import limit.", code="size_limit")
        receipt["session_id"] = native["session_id"]
        receipts.append(receipt)
        family[member] = projection
    result = _combine(family, root, set())
    result.update(_source_path=source_path, _source_sha256=source_sha, _input_files=[source_path],
                  _adapter_declarations={"metadata": {"family_schema_version": 1, "root_member": root,
                                                      "document_order": "explicit_family_links",
                                                      "cross_member_clock_comparability": "unknown"},
                                         "capabilities": ["verified_local_atif_archive_members"], "provenance": {}})
    stamp_file_import(result, format_id="atif", source_path=source_path, source_sha=source_sha,
                      adapter=builtin_adapter("atif", dialect=result["_atif_document"]["schema_version"]),
                      members=receipts, container="archive")
    return result


def parse_atif_archive(data: bytes | None, *, source_path: str, source_sha: str, explicit: bool = False) -> dict | None:
    """Recognize only the dedicated manifest in the already selected ZIP bytes."""
    count = _directory_count(data) if data is not None else None
    if data is None or count is None:
        return {"_error": "Unsupported or over-limit ATIF family ZIP directory.", "_error_code": "invalid_atif_family"} if explicit else None
    recognized = explicit
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            if _MANIFEST not in archive.namelist():
                return {"_error": "An ATIF archive requires atif-family.json at its root.",
                        "_error_code": "invalid_atif_family"} if explicit else None
            recognized = True
            if len(archive.infolist()) != count:
                raise _error("ATIF archive entry count disagrees with the ZIP directory.")
            return _load(archive, data, source_path, source_sha)
    except _InvalidAtif as error:
        return {"_error": str(error), "_error_code": error.code}
    except BundleArchiveError:
        return {"_error": "ATIF family manifest or member is not bounded, valid JSON.",
                "_error_code": "invalid_atif_family"}
    except (OSError, ValueError, RuntimeError, NotImplementedError, zipfile.BadZipFile, EOFError, zlib.error):
        return {"_error": "Could not read an ATIF family archive member.",
                "_error_code": "invalid_atif_family"} if recognized else None
