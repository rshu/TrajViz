"""Private, read-only physical source imports for the explicit session library.

Saved provenance is an inert description of an earlier import. Only the scope
and buffers opened during this call can become current source dependencies.
"""
from __future__ import annotations

import hashlib
import json
import os
import stat
from pathlib import Path
from typing import Any
from collections.abc import Iterable

from .._fileio import (MAX_RECEIPT_FILES, MAX_RECEIPT_DIRECTORIES, SourceReadError, SourceReadScope,
                      _source_descriptor, lexical_path, private_source_path, source_directory_entries)

SourceError = SourceReadError

_NON_TRAJECTORY_FILES = frozenset({"package.json", "package-lock.json", "tsconfig.json", "pyproject.json"})


class SourceSessions(list[dict[str, Any]]):
    """Session choices plus actual physical discovery bytes, including empty lists."""

    def __init__(self, rows: Iterable[dict[str, Any]] = (), *, read_bytes: int = 0, sidecar: bool = False) -> None:
        super().__init__(rows)
        self.read_bytes = read_bytes
        self.sidecar = sidecar


def source_name_allowed(path: Path, *, directory: bool = False) -> bool:
    """Conservative filesystem allowlist, applied before reading file contents."""
    name = path.name.lower()
    if private_source_path(path, directory=directory):
        return False
    if directory:
        return not name.startswith(".")
    if name in _NON_TRAJECTORY_FILES:
        return False
    return path.suffix.lower() in {".json", ".jsonl", ".zip"} or (name.startswith("session") and name.endswith(".jsonl.zstd"))


def broad_source_scope(path: str | Path) -> bool:
    """Whether ``path`` is a filesystem root or the account's home, in any spelling.

    The same directory can be typed in another letter case or, on Windows, with
    8.3 short names, so a directory is also compared with both by identity.
    """
    target = lexical_path(path)
    broad = (Path(target.anchor), Path.home())
    if target in broad:
        return True
    try:
        info = os.stat(target)
    except OSError:
        return False
    if not stat.S_ISDIR(info.st_mode):
        return False
    for directory in broad:
        try:
            if os.path.samestat(info, os.stat(directory)):
                return True
        except OSError:
            continue
    return False


def _new_scope(path: str | Path, *, approved_roots: Iterable[str | Path], include_family: bool,
               remaining_bytes: int | None, excluded_paths: Iterable[str | Path]) -> SourceReadScope:
    from ..insight.loaders import MAX_SELECTED_SOURCE_BYTES

    selected = lexical_path(path)
    approved_roots = tuple(lexical_path(root) for root in approved_roots)
    if approved_roots and not any(selected == root or selected.is_relative_to(root) for root in approved_roots):
        raise SourceError("scope_unavailable")
    if not source_name_allowed(selected, directory=selected.is_dir()):
        raise SourceError("scope_unavailable")
    scope = SourceReadScope(selected, approved_roots=approved_roots, include_family=include_family,
                            remaining_bytes=remaining_bytes, excluded_paths=excluded_paths,
                            source_limit=MAX_SELECTED_SOURCE_BYTES)
    # An approved root is a directory selected by the user. A selected file may
    # be loaded alone; it never acquires a neighboring directory implicitly.
    if selected in scope.excluded or not scope.allowed(selected):
        raise SourceError("scope_unavailable")
    return scope


def _family_state(scope: SourceReadScope, directory: Path) -> tuple[str | None, int | None]:
    if not scope.family_directory(directory):
        return None, None
    entries = source_directory_entries(directory, max_entries=1024)
    shape = [(name, stat.S_IFMT(info.st_mode), bool(getattr(info, "st_file_attributes", 0) & 0x400))
             for name, info in sorted(entries) if directory / name not in scope.excluded]
    digest = hashlib.sha256(json.dumps(shape, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    return digest, len(shape)


def _make_receipt(scope: SourceReadScope, run: Any, *, selector: str | None) -> dict[str, Any]:
    base = scope.selected if scope.is_directory else scope.selected.parent
    encompassing = [root for root in scope.roots if root.is_dir()
                    and all(path.is_relative_to(root) for path in scope.files)]
    if encompassing:
        base = max(encompassing, key=lambda root: len(root.parts))
    def relative_name(path: Path) -> str:
        try:
            return path.relative_to(base).as_posix()
        except ValueError:
            # Disjoint explicitly approved roots retain stable scoped labels,
            # never host paths, in the relocation-independent physical digest.
            return next((f"approved-root-{index}/{path.relative_to(root).as_posix()}"
                         for index, root in enumerate(scope.roots) if path.is_relative_to(root)), path.name)
    consumed = []
    for path, entry in sorted(scope.files.items(), key=lambda pair: str(pair[0])):
        consumed.append({"path": str(path), "relative_path": relative_name(path), "sha256": entry["sha256"],
                         "byte_size": entry["byte_size"], "stat_identity": dict(entry["stat_identity"])})
    family_state = []
    for directory in sorted(scope.family_directories):
        digest, count = _family_state(scope, directory)
        family_state.append({"path": str(directory), "relative_path": relative_name(directory),
                             "sha256": digest, "entries": count})
    selected_entry = scope.files.get(scope.selected)
    selected = {"path": str(scope.selected), "kind": "directory" if scope.is_directory else "file",
                "sha256": selected_entry["sha256"] if selected_entry else None,
                "byte_size": selected_entry["byte_size"] if selected_entry else None}
    physical = {"schema_version": 1, "selector": selector,
                "consumed": [{key: member[key] for key in ("relative_path", "sha256", "byte_size")} for member in consumed],
                "family_state": [{key: member[key] for key in ("relative_path", "sha256", "entries")} for member in family_state]}
    digest = hashlib.sha256(json.dumps(physical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    adapter = run.import_report.get("adapter", {})
    return {"schema_version": 1, "selected": selected, "selector": selector, "consumed": consumed,
            "family_directories": sorted(str(path) for path in scope.family_directories),
            "family_state": family_state,
            "origin_sha256": run.sha256,
            "adapter": {key: adapter.get(key) for key in ("id", "version", "dialect")},
            "physical_digest": digest, "read_bytes": scope.read_bytes}


def _translate_error(exc: Exception, scope: SourceReadScope) -> SourceError:
    if scope.failure is not None:
        error = scope.failure
    elif isinstance(exc, SourceError):
        error = exc
    elif isinstance(exc, FileNotFoundError):
        error = SourceError("source_missing")
    elif getattr(exc, "code", None) == "size_limit":
        error = SourceError("size_limit")
    else:
        error = SourceError("parse_failed")
    error.read_bytes = scope.read_bytes
    return error


def load_source(path: str | Path, *, approved_roots: Iterable[str | Path] = (), include_family: bool = False,
                selector: str | None = None, remaining_bytes: int | None = None,
                excluded_paths: Iterable[str | Path] = ()) -> tuple[Any, dict[str, Any]]:
    """Load built-in formats only, with a current physical receipt and bounded IO."""
    from ..api import _load_with_receipt

    scope = _new_scope(path, approved_roots=approved_roots, include_family=include_family,
                       remaining_bytes=remaining_bytes, excluded_paths=excluded_paths)
    try:
        return _load_with_receipt(path, scope=scope, session_id=selector)
    except Exception as exc:
        raise _translate_error(exc, scope) from None


def _is_sidecar(scope: SourceReadScope, kind: str) -> bool:
    """Confirm a paired file using the same bounded bytes as format discovery."""
    if kind not in {"agent_metadata", "step_labels"}:
        return False
    try:
        with scope.open(scope.selected) as stream:
            data = json.load(stream)
    except (ValueError, RecursionError):
        return False
    if not isinstance(data, dict) or any(key in data for key in ("type", "messages", "resourceSpans")):
        return False
    if kind == "agent_metadata":
        return isinstance(data.get("agentType"), str) and "steps" not in data
    return (isinstance(data.get("taxonomy_version"), str) and bool(data["taxonomy_version"])
            and isinstance(data.get("trajectory_file"), str) and isinstance(data.get("steps"), list))


def list_source_sessions(path: str | Path, *, approved_roots: Iterable[str | Path] = (),
                         remaining_bytes: int | None = None, excluded_paths: Iterable[str | Path] = (),
                         candidate_kind: str = "file") -> SourceSessions:
    """List saved OTLP session selectors; native sources have no selector rows."""
    from ..api import list_sessions
    from ..insight.formats.otlp_files import looks_like_otlp_source

    scope = _new_scope(path, approved_roots=approved_roots, include_family=True,
                       remaining_bytes=remaining_bytes, excluded_paths=excluded_paths)
    try:
        with scope:
            rows = list_sessions(path) if looks_like_otlp_source(path) else []
            sidecar = not rows and _is_sidecar(scope, candidate_kind)
        return SourceSessions(rows, read_bytes=scope.read_bytes, sidecar=sidecar)
    except Exception as exc:
        raise _translate_error(exc, scope) from None


def verify_source_receipt(path: str | Path, receipt: dict[str, Any], *,
                          approved_roots: Iterable[str | Path] = (), include_family: bool = False,
                          remaining_bytes: int | None = None, excluded_paths: Iterable[str | Path] = ()) -> tuple[bool, int]:
    """Hash current approved dependencies without parsing unchanged recordings.

    ``path`` and configured roots authorize the reads. Saved origin provenance
    is never consulted. A family membership change requests a complete import.
    """
    if not isinstance(receipt, dict):
        return False, 0
    selected = receipt.get("selected")
    members, families = receipt.get("consumed"), receipt.get("family_state")
    if (receipt.get("schema_version") != 1 or not isinstance(selected, dict)
            or selected.get("path") != str(lexical_path(path)) or not isinstance(members, list)
            or not members or len(members) > MAX_RECEIPT_FILES or not isinstance(families, list)
            or len(families) > MAX_RECEIPT_DIRECTORIES):
        return False, 0
    scope = _new_scope(path, approved_roots=approved_roots, include_family=include_family,
                       remaining_bytes=remaining_bytes, excluded_paths=excluded_paths)
    try:
        with scope:
            if families and not include_family:
                return False, 0
            seen = set()
            for family in families:
                if not isinstance(family, dict) or not isinstance(family.get("path"), str):
                    return False, scope.read_bytes
                directory = lexical_path(family["path"])
                if not scope.allowed(directory, directory=True):
                    return False, scope.read_bytes
                digest, entries = _family_state(scope, directory)
                if (digest, entries) != (family.get("sha256"), family.get("entries")):
                    return False, scope.read_bytes
            for member in members:
                if (not isinstance(member, dict) or not isinstance(member.get("path"), str)
                        or not isinstance(member.get("sha256"), str) or len(member["sha256"]) != 64
                        or type(member.get("byte_size")) is not int or member["byte_size"] < 0):
                    return False, scope.read_bytes
                source = lexical_path(member["path"])
                if source in seen or not scope.allowed(source):
                    return False, scope.read_bytes
                if not include_family and not scope.is_directory and source != scope.selected:
                    # Multi-file bundles require an explicitly approved root;
                    # exact native files cannot gain dependencies from metadata.
                    if receipt.get("adapter", {}).get("id") != "otlp" or not scope.roots:
                        return False, scope.read_bytes
                seen.add(source)
                descriptor = _source_descriptor(source)
                try:
                    if os.fstat(descriptor).st_size != member["byte_size"]:
                        return False, scope.read_bytes
                finally:
                    os.close(descriptor)
                with scope.open(source):
                    pass
                if scope.files[source]["sha256"] != member["sha256"]:
                    return False, scope.read_bytes
            if not scope.is_directory and scope.selected not in seen:
                return False, scope.read_bytes
        return True, scope.read_bytes
    except Exception as exc:
        raise _translate_error(exc, scope) from None
