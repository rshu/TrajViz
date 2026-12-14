"""Bounded enumeration of an explicitly selected source, without content reads."""
from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any
from collections.abc import Iterable, Mapping

from .._fileio import SourceReadError, _source_descriptor, _stat_identity, lexical_path, source_directory_entries
from ._sources import broad_source_scope, source_name_allowed

_DEFAULTS = {"scan_depth": 12, "candidate_files_per_refresh": 10000,
             "visited_directories_per_refresh": 20000,
             "total_read_bytes_per_refresh": 512 * 1024 * 1024}


def scan_sources(path: str | Path, *, recursive: bool = True, excluded_paths: Iterable[str | Path] = (),
                 limits: Mapping[str, int] | None = None) -> dict[str, Any]:
    """Return candidates and explicit scan completeness; never read file bytes.

    The candidate limit also bounds inspected file entries, including skipped
    files, so a directory of unrelated files cannot cause unbounded work.
    """
    selected = lexical_path(path)
    excluded = {lexical_path(value) for value in excluded_paths}
    caps = dict(_DEFAULTS)
    if limits:
        for key in caps:
            if key in limits:
                value = limits[key]
                if type(value) is not int or value < (0 if key == "total_read_bytes_per_refresh" else 1):
                    raise ValueError("scan limits must be positive integers")
                caps[key] = value
    result: dict[str, Any] = {"candidates": [], "complete": True, "warnings": [],
                              "counts": {"files": 0, "directories": 0, "candidates": 0, "skipped": 0},
                              "dependency_directories": [], "unavailable_paths": []}
    counts = result["counts"]

    def incomplete(message: str) -> None:
        result["complete"] = False
        if message not in result["warnings"]:
            result["warnings"].append(message)

    if selected in excluded:
        counts["skipped"] += 1
        result["unavailable_paths"].append({"path": str(selected), "code": "scope_unavailable", "directory": False})
        return result
    # Never traverse broad implicit stores. The caller must choose a narrower
    # directory than the filesystem or account root.
    if broad_source_scope(selected):
        raise SourceReadError("scope_unavailable")
    try:
        before = selected.lstat()
    except FileNotFoundError:
        result["missing"] = True
        return result
    except OSError:
        incomplete("The selected source could not be inspected safely.")
        return result
    if stat.S_ISLNK(before.st_mode):
        incomplete("Symlinked source paths were skipped.")
        counts["skipped"] += 1
        result["unavailable_paths"].append({"path": str(selected), "code": "scope_unavailable", "directory": True})
        return result
    if stat.S_ISREG(before.st_mode):
        counts["files"] = 1
        if source_name_allowed(selected):
            try:
                descriptor = _source_descriptor(selected)
                os.close(descriptor)
            except SourceReadError:
                incomplete("The selected source could not be inspected safely.")
                result["unavailable_paths"].append({"path": str(selected), "code": "scope_unavailable", "directory": False})
            else:
                result["candidates"].append({"path": str(selected), "relative_source": selected.name, "kind": "file"})
                counts["candidates"] = 1
        else:
            counts["skipped"] += 1
            result["unavailable_paths"].append({"path": str(selected), "code": "scope_unavailable", "directory": False})
        return result
    if not stat.S_ISDIR(before.st_mode) or not source_name_allowed(selected, directory=True):
        counts["skipped"] += 1
        incomplete("Unsupported source paths were skipped.")
        result["unavailable_paths"].append({"path": str(selected), "code": "scope_unavailable", "directory": True})
        return result

    pending = [(selected, 0)]
    directory_identities: dict[Path, dict[str, int]] = {}
    visited_entries = 0
    entry_limit = caps["candidate_files_per_refresh"] + caps["visited_directories_per_refresh"]
    while pending:
        directory, depth = pending.pop(0)
        if counts["directories"] >= caps["visited_directories_per_refresh"]:
            incomplete("The source scan reached its directory limit; unvisited entries were not checked.")
            break
        try:
            descriptor = _source_descriptor(directory, directory=True)
        except SourceReadError:
            incomplete("A source directory could not be inspected safely.")
            result["unavailable_paths"].append({"path": str(directory), "code": "scope_unavailable", "directory": True})
            continue
        counts["directories"] += 1
        result["dependency_directories"].append(str(directory))
        directory_identities[directory] = _stat_identity(os.fstat(descriptor))
        entries = []
        try:
            if visited_entries >= entry_limit:
                incomplete("The source scan reached its entry limit; remaining entries were not checked.")
                break
            entries = source_directory_entries(directory, max_entries=entry_limit - visited_entries)
            visited_entries += len(entries)
        except (OSError, SourceReadError):
            incomplete("A source directory could not be inspected safely.")
        finally:
            os.close(descriptor)
        names = {name for name, info in entries if stat.S_ISREG(info.st_mode)}
        manifests = sorted(names & {"manifest.json", "otlp-manifest.json"})
        if len(manifests) == 1:
            # Content validation belongs to the scoped loader. A conventional
            # manifest is one bounded bundle candidate, never implicit authority.
            result["candidates"].append({"path": str(directory),
                                          "relative_source": directory.relative_to(selected).as_posix(),
                                          "kind": "otlp_directory"})
            counts["candidates"] += 1
            if counts["candidates"] >= caps["candidate_files_per_refresh"]:
                incomplete("The source scan reached its candidate limit; remaining entries were not checked.")
                break
        for name, info in sorted(entries):
            child = directory / name
            if len(manifests) == 1 and name == manifests[0]:
                continue
            if child in excluded or stat.S_ISLNK(info.st_mode) or getattr(info, "st_file_attributes", 0) & 0x400:
                counts["skipped"] += 1
                result["unavailable_paths"].append({"path": str(child), "code": "scope_unavailable", "directory": True})
                continue
            if stat.S_ISDIR(info.st_mode):
                if not source_name_allowed(child, directory=True):
                    counts["skipped"] += 1
                    result["unavailable_paths"].append({"path": str(child), "code": "scope_unavailable", "directory": True})
                elif not recursive:
                    continue
                elif depth >= caps["scan_depth"]:
                    incomplete("The source scan reached its depth limit; deeper entries were not checked.")
                elif counts["directories"] + len(pending) >= caps["visited_directories_per_refresh"]:
                    incomplete("The source scan reached its directory limit; remaining directories were not checked.")
                else:
                    pending.append((child, depth + 1))
                continue
            counts["files"] += 1
            if counts["files"] > caps["candidate_files_per_refresh"]:
                incomplete("The source scan reached its file limit; remaining entries were not checked.")
                pending.clear()
                break
            if stat.S_ISREG(info.st_mode) and source_name_allowed(child):
                # Flag possible sidecars only for directory scans. The scoped
                # reader checks their contents before omitting any candidate.
                kind = "file"
                if (directory.name == "subagents" and name.startswith("agent-")
                        and name.endswith(".meta.json") and name.removesuffix(".meta.json") + ".jsonl" in names):
                    kind = "agent_metadata"
                elif name.endswith("_labeled.json"):
                    stem = name.removesuffix("_labeled.json")
                    if any(stem + ext in names for ext in (".json", ".jsonl", ".zip", ".zstd")):
                        kind = "step_labels"
                result["candidates"].append({"path": str(child), "relative_source": child.relative_to(selected).as_posix(), "kind": kind})
                counts["candidates"] += 1
            else:
                counts["skipped"] += 1
                result["unavailable_paths"].append({"path": str(child), "code": "scope_unavailable", "directory": False})
    # A source can reappear in an already visited directory while a later
    # directory is enumerated. Such a scan cannot authorize a missing state.
    for directory, identity in directory_identities.items():
        try:
            descriptor = _source_descriptor(directory, directory=True)
        except SourceReadError:
            incomplete("A source directory changed during scanning; unseen entries were not checked.")
            continue
        try:
            if _stat_identity(os.fstat(descriptor)) != identity:
                incomplete("A source directory changed during scanning; unseen entries were not checked.")
        finally:
            os.close(descriptor)
    return result
