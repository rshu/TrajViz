"""Inert provenance of bytes consumed while importing a saved trajectory.

Manifest construction happens at the read boundary, using buffers already read
by the loader. Inspection and restored manifests never resolve or open paths.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from typing import Any

from .._json_contracts import copy_json

_SHA256 = re.compile(r"[0-9a-fA-F]{64}\Z")
_ROLES = {"parent", "child", "manifest", "data", "container"}
_LIMITATIONS = [
    "This report describes the loaded snapshot; saved fingerprints are not freshly verified against disk.",
    "Member names and adapter declarations are provenance, not permission to open files or discover sessions.",
    "An empty unsupported-fields list does not establish that every source field was mapped.",
    "Source records can merge into steps or supply metadata; read and normalized counts are not a subtraction rule for skipped records.",
    "The read count covers included source members, not every rejected candidate inspected during selection.",
    "Capture completeness and mapping completeness are not established by this report.",
    "Portable reports are limited to 8 MiB and 100,000 JSON nodes; each metadata or provenance declaration is limited to 1 MiB and 10,000 nodes.",
]


def _digest(value: object) -> str | None:
    return value.lower() if isinstance(value, str) and _SHA256.fullmatch(value) else None


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def record_count(payload: object) -> int | None:
    """Number of parsed source records where the input container establishes it."""
    return len(payload) if isinstance(payload, list) else 1 if isinstance(payload, dict) else None


def portable_name(value: str) -> str:
    """A display name relative to a container, without consulting the filesystem."""
    value = value.replace("\\", "/")
    return value.split("!/", 1)[1] if "!/" in value else value.rsplit("/", 1)[-1]


def manifest_member(
    name: str, role: str, *, data: bytes | None = None, sha256: str | None = None,
    byte_size: int | None = None, payload: object = None, records: int | None = None,
    session_id: str | None = None, parent_id: str | None = None,
    status: str = "included", reason: str | None = None,
) -> dict[str, Any]:
    """Describe one already-consumed buffer or a known skipped member."""
    return {
        "id": f"{role}:{name}", "role": role, "name": name,
        "sha256": hashlib.sha256(data).hexdigest() if data is not None else _digest(sha256),
        "byte_size": len(data) if data is not None else _count(byte_size),
        "session_id": session_id if isinstance(session_id, str) and session_id else None,
        "parent_id": parent_id if isinstance(parent_id, str) and parent_id else None,
        "records": _count(records) if records is not None else record_count(payload),
        "status": status, "reason": reason,
    }


def builtin_adapter(format_id: str, *, dialect: str | None = None) -> dict[str, Any]:
    """The bundled adapter's mapping revision, separate from package releases."""
    return {"id": format_id, "version": "1", "api_version": 1, "dialect": dialect}


def _read_count(members: list[dict[str, Any]]) -> int | None:
    records = [member.get("records") for member in members
               if member.get("status") == "included" and member.get("role") != "container"]
    return sum(records) if records and all(type(n) is int and n >= 0 for n in records) else None


def stamp_file_import(
    raw: dict[str, Any], *, format_id: str, source_path: str, source_sha: str | None,
    payload: object = None, byte_size: int | None = None,
    adapter: Mapping[str, Any] | None = None, members: list[dict[str, Any]] | None = None,
    container: str = "file",
) -> None:
    """Stamp provenance from a loader's exact selected-file read, without rereading.

    Explicit *members* are the complete inspected-member list when supplied;
    otherwise the selected file is represented as one parent member.
    """
    if members is None:
        members = [manifest_member(portable_name(source_path), "parent", sha256=source_sha,
                                   byte_size=byte_size, payload=payload)]
    raw["_import_manifest"] = {
        "adapter": dict(adapter) if adapter is not None else {
            "id": format_id, "version": None, "api_version": 1, "dialect": None,
        },
        "container": container, "members": members, "read_count": _read_count(members),
        "skipped_count": None,
    }


def _object(value: object, fields: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or not fields <= value.keys():
        raise ValueError(f"invalid import report {label}: expected fields {', '.join(sorted(fields))}")
    return value


def _text(value: object, label: str, *, nullable: bool = False) -> None:
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value:
        raise ValueError(f"invalid import report {label}: expected a nonempty string")


def _strings(value: object, label: str) -> None:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError(f"invalid import report {label}: expected strings")


def _nullable_count(value: object, label: str) -> None:
    if value is not None and _count(value) is None:
        raise ValueError(f"invalid import report {label}: expected a nonnegative integer or null")


def _sha(value: object, label: str) -> None:
    if value is not None and _digest(value) is None:
        raise ValueError(f"invalid import report {label}: expected a SHA-256 digest or null")


def validate_import_report(value: object) -> dict[str, Any]:
    """Copy and validate a portable v1 report; unknown v1 fields remain inert."""
    try:
        copied = copy_json(value, name="import report", max_depth=64, max_nodes=100_000, max_bytes=8 * 1024 * 1024)
    except TypeError as error:
        raise ValueError(str(error)) from error
    report = _object(copied, {
        "schema_version", "adapter", "source", "members", "record_counts", "warnings",
        "unsupported_fields", "capture_complete", "mapping_complete", "limitations", "declarations",
    }, "envelope")
    if type(report["schema_version"]) is not int or report["schema_version"] != 1:
        raise ValueError("unsupported import report schema_version; expected 1")
    adapter = _object(report["adapter"], {"id", "version", "api_version", "dialect"}, "adapter")
    _text(adapter["id"], "adapter.id")
    _text(adapter["version"], "adapter.version", nullable=True)
    _text(adapter["dialect"], "adapter.dialect", nullable=True)
    if type(adapter["api_version"]) is not int or adapter["api_version"] != 1:
        raise ValueError("unsupported import report adapter api_version; expected 1")
    source = _object(report["source"], {"format", "sha256", "identity_basis", "container"}, "source")
    _text(source["format"], "source.format")
    _sha(source["sha256"], "source.sha256")
    if source["identity_basis"] != "loaded_snapshot" or source["container"] not in ("file", "archive", "memory"):
        raise ValueError("invalid import report source identity")
    if not isinstance(report["members"], list):
        raise ValueError("invalid import report members: expected an array")
    seen = set()
    for member in report["members"]:
        member = _object(member, {"id", "role", "name", "sha256", "byte_size", "session_id", "parent_id",
                                  "records", "status", "reason"}, "member")
        for key in ("id", "name"):
            _text(member[key], f"member.{key}")
        if member["id"] in seen:
            raise ValueError("invalid import report member: duplicate id")
        seen.add(member["id"])
        if member["role"] not in tuple(_ROLES) or member["status"] not in ("included", "skipped"):
            raise ValueError("invalid import report member role or status")
        _sha(member["sha256"], "member.sha256")
        for key in ("byte_size", "records"):
            _nullable_count(member[key], f"member.{key}")
        for key in ("session_id", "parent_id", "reason"):
            _text(member[key], f"member.{key}", nullable=True)
    counts = _object(report["record_counts"], {"read", "normalized", "skipped"}, "record_counts")
    for key in ("read", "skipped"):
        _nullable_count(counts[key], f"record_counts.{key}")
    if _count(counts["normalized"]) is None:
        raise ValueError("invalid import report normalized record count")
    for key in ("warnings", "unsupported_fields", "limitations"):
        _strings(report[key], key)
    if report["capture_complete"] is not None or report["mapping_complete"] is not None:
        raise ValueError("import reports do not establish capture or mapping completeness")
    declarations = _object(report["declarations"], {"basis", "capabilities", "metadata", "provenance"}, "declarations")
    if declarations["basis"] not in ("adapter_declared", "unspecified"):
        raise ValueError("invalid import report declarations basis")
    _strings(declarations["capabilities"], "declarations.capabilities")
    for key in ("metadata", "provenance"):
        if not isinstance(declarations[key], dict):
            raise ValueError(f"invalid import report declarations.{key}: expected an object")
        try:
            declarations[key] = copy_json(declarations[key], name=f"import report declarations.{key}",
                                          max_depth=32, max_nodes=10_000, max_bytes=1024 * 1024)
        except TypeError as error:
            raise ValueError(str(error)) from error
    return report


def restore_import_report(value: object, *, normalized_steps: int) -> dict[str, Any]:
    """Restore inert provenance with a bounded count for the current snapshot."""
    if _count(normalized_steps) is None:
        raise ValueError("normalized_steps must be a nonnegative integer")
    report = validate_import_report(value)
    original = report["record_counts"]["normalized"]
    if original != normalized_steps:
        report["record_counts"]["normalized"] = normalized_steps
        warning = (f"The import report recorded {original} normalized steps at origin; "
                   f"the current loaded snapshot contains {normalized_steps}. Source fingerprints were not reverified.")
        if warning not in report["warnings"]:
            report["warnings"].append(warning)
        # A correction or earlier alias migration must still fit the contract.
        return validate_import_report(report)
    return report


def build_import_report(run: Any, *, adapter: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Describe import provenance using only the already-loaded snapshot."""
    raw = run.raw if isinstance(getattr(run, "raw", None), Mapping) else {}
    saved = raw.get("_saved_import_report")
    if saved is not None:
        return restore_import_report(saved, normalized_steps=len(run.steps))
    manifest = raw.get("_import_manifest")
    manifest = manifest if isinstance(manifest, Mapping) else {}
    declarations = raw.get("_adapter_declarations")
    declarations = declarations if isinstance(declarations, Mapping) else {}
    adapter_data = adapter or declarations.get("adapter") or manifest.get("adapter")
    adapter_data = dict(adapter_data) if isinstance(adapter_data, Mapping) else {
        "id": str(run.format), "version": None, "api_version": 1, "dialect": None,
    }
    members = manifest.get("members", [])
    members = members if isinstance(members, list) else []
    capabilities = declarations.get("capabilities", [])
    provenance = declarations.get("provenance", {})
    unsupported = provenance.get("unsupported_fields", []) if isinstance(provenance, Mapping) else []
    if run.format == "atif" and raw.get("_atif_format") is True:
        unsupported = raw.get("_atif_unsupported_fields", [])
    report = {
        "schema_version": 1, "adapter": adapter_data,
        "source": {"format": str(run.format), "sha256": _digest(getattr(run, "sha256", None)),
                   "identity_basis": "loaded_snapshot", "container": manifest.get("container", "memory")},
        "members": members,
        "record_counts": {"read": _count(manifest.get("read_count")), "normalized": len(run.steps),
                          "skipped": _count(manifest.get("skipped_count"))},
        "warnings": list(dict.fromkeys(str(warning) for warning in getattr(run, "warnings", ()))),
        "unsupported_fields": unsupported if isinstance(unsupported, list) and all(isinstance(item, str) for item in unsupported) else [],
        "capture_complete": None, "mapping_complete": None, "limitations": list(_LIMITATIONS),
        "declarations": {
            "basis": "adapter_declared" if declarations else "unspecified",
            "capabilities": list(capabilities) if isinstance(capabilities, (list, tuple)) else [],
            "metadata": declarations.get("metadata", {}), "provenance": provenance,
        },
    }
    return validate_import_report(report)
