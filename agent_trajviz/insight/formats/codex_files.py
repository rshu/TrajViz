"""Bounded, explicit Codex rollout trees; never search a user's global store."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from ..._fileio import allow_family_directory, open_source, source_read_scope, walk_source_tree

from .parse import _parse_trajectory_text
from ..import_report import manifest_member

MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
MAX_CHILDREN = 256
MAX_DEPTH = 16
_SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*\Z")


@dataclass
class CodexSessionFiles:
    events: list
    children: dict[str, dict] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    child_hashes: dict[str, str] = field(default_factory=dict)
    members: list[dict] = field(default_factory=list)
    parent_member: str = ""


def session_meta(events: list) -> dict:
    """The owning header comes first; forked history may contain older headers."""
    for event in events:
        if isinstance(event, dict) and event.get("type") == "session_meta":
            payload = event.get("payload")
            return payload if isinstance(payload, dict) else {}
    return {}


def parent_thread_id(meta: dict) -> str:
    source = meta.get("source")
    source = source if isinstance(source, dict) else {}
    subagent = source.get("subagent")
    subagent = subagent if isinstance(subagent, dict) else {}
    spawned = subagent.get("thread_spawn")
    spawned = spawned if isinstance(spawned, dict) else {}
    direct, nested = meta.get("parent_thread_id"), spawned.get("parent_thread_id")
    # Disagreement is not evidence of an owning parent.
    if direct and nested and direct != nested:
        return ""
    value = direct or nested
    return value if isinstance(value, str) else ""


def agent_path(meta: dict) -> str:
    value = meta.get("agent_path")
    if isinstance(value, str) and value:
        return value
    source = meta.get("source")
    subagent = source.get("subagent") if isinstance(source, dict) else None
    spawned = subagent.get("thread_spawn") if isinstance(subagent, dict) else None
    value = spawned.get("agent_path") if isinstance(spawned, dict) else None
    return value if isinstance(value, str) else ""


def own_codex_events(events: list) -> tuple[list, list[str]]:
    """Remove copied parent history using Codex's declared ordinal boundary."""
    meta = session_meta(events)
    boundary = meta.get("subagent_history_start_ordinal")
    if boundary is None:
        return events, []
    if isinstance(boundary, bool) or not isinstance(boundary, int) or boundary < 0:
        return [], ["Codex child has an invalid inherited-history boundary; skipped to avoid double counting."]
    first = next((event for event in events if isinstance(event, dict) and event.get("type") == "session_meta"), None)
    records = [event for event in events if isinstance(event, dict)
               and isinstance(event.get("ordinal"), int) and not isinstance(event.get("ordinal"), bool)
               and event["ordinal"] >= boundary and event.get("type") != "session_meta"]
    # An unnumbered body cannot be safely assigned before/after the boundary.
    unnumbered = any(isinstance(event, dict) and event.get("type") != "session_meta"
                     and (not isinstance(event.get("ordinal"), int) or isinstance(event.get("ordinal"), bool))
                     for event in events)
    warnings = ["Codex child has unnumbered records outside its history boundary; those records were skipped."] if unnumbered else []
    return ([first] if first else []) + records, warnings


def read_codex_events(path: Path, *, base: Path | None = None) -> tuple[list, bytes]:
    """Read a regular non-symlink rollout once and retain exactly those bytes."""
    if path.is_symlink():
        raise ValueError("symlinked rollout")
    before = path.lstat()
    if not stat.S_ISREG(before.st_mode):
        raise ValueError("rollout is not a regular file")
    if before.st_size > MAX_MEMBER_BYTES:
        raise ValueError("rollout size limit exceeded")
    if source_read_scope() is not None:
        with open_source(path, max_bytes=MAX_MEMBER_BYTES) as handle:
            data = handle.read(MAX_MEMBER_BYTES + 1)
        events, error = _parse_trajectory_text(data.decode("utf-8-sig"), str(path))
        if error or not isinstance(events, list) or not session_meta(events):
            raise ValueError(error or "not a native Codex rollout")
        return events, data
    directories = []
    try:
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0)
        if base is not None and os.open in os.supports_dir_fd and hasattr(os, "O_NOFOLLOW"):
            relative = path.relative_to(base)
            current = os.open(base, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            directories.append(current)
            for part in relative.parts[:-1]:
                current = os.open(part, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=current)
                directories.append(current)
            descriptor = os.open(relative.name, flags, dir_fd=current)
        else:
            descriptor = os.open(path, flags)
        with os.fdopen(descriptor, "rb") as handle:
            opened = os.fstat(handle.fileno())
            if not stat.S_ISREG(opened.st_mode) or (opened.st_dev, opened.st_ino) != (before.st_dev, before.st_ino):
                raise ValueError("rollout changed while opening")
            data = handle.read(MAX_MEMBER_BYTES + 1)
    finally:
        for directory in reversed(directories):
            os.close(directory)
    if len(data) > MAX_MEMBER_BYTES:
        raise ValueError("rollout size limit exceeded")
    events, error = _parse_trajectory_text(data.decode("utf-8-sig"), str(path))
    if error or not isinstance(events, list) or not session_meta(events):
        raise ValueError(error or "not a native Codex rollout")
    return events, data


def _delegation_paths(events: list) -> set[str]:
    paths = set()
    calls = set()
    for event in events:
        payload = event.get("payload") if isinstance(event, dict) else None
        if not isinstance(payload, dict):
            continue
        if payload.get("type") == "function_call" and str(payload.get("name", "")).split(".")[-1] == "spawn_agent":
            calls.add(payload.get("call_id"))
        elif payload.get("type") == "function_call_output" and payload.get("call_id") in calls:
            output = payload.get("output")
            try:
                output = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                continue
            if isinstance(output, dict):
                value = output.get("task_name") or output.get("agent_id") or output.get("thread_id")
                if isinstance(value, str) and value:
                    paths.add(value)
    return paths


def discover_codex_children(events: list, source_path: str) -> CodexSessionFiles:
    """Read only ``<selected stem>/subagents`` and verify header parent links.

    Recent Codex versions return canonical agent names rather than thread UUIDs
    from ``spawn_agent``. Such UUIDs are available to the explicit collector;
    loading a file never looks them up in global state or neighboring sessions.
    """
    bundle = CodexSessionFiles(events)
    source = Path(source_path)
    tree = source.with_suffix("") / "subagents"
    base = source.parent
    scope = source_read_scope()
    if scope is not None and not scope.include_family:
        # Child rollouts were never looked for, so they are not reported missing.
        if _delegation_paths(events):
            bundle.warnings.append("Codex delegation was recorded; child rollouts outside the selected file were not read.")
        return bundle
    if not allow_family_directory(tree):
        return bundle
    if any(path.is_symlink() for path in (tree, tree.parent)):
        bundle.warnings.append("Symlinked Codex subagent tree was skipped.")
        return bundle
    pending = {}
    pending_members = {}
    ambiguous = set()
    total = 0
    inspected = 0
    directory_count = 0
    if tree.is_dir():
        for current, dirs, files in walk_source_tree(tree, max_depth=MAX_DEPTH, max_directories=MAX_CHILDREN * 2):
            directory_count += 1
            if directory_count > MAX_CHILDREN * 2:
                bundle.warnings.append("Codex child directory count limit reached.")
                break
            directory = Path(current)
            dirs[:] = sorted(name for name in dirs if not (directory / name).is_symlink())
            if len(directory.relative_to(tree).parts) >= MAX_DEPTH:
                dirs[:] = []
            for name in sorted(files):
                if not name.startswith("agent-") or not name.endswith(".jsonl"):
                    continue
                if inspected >= MAX_CHILDREN:
                    bundle.warnings.append(f"Only the first {MAX_CHILDREN} Codex child rollouts were inspected.")
                    break
                path = directory / name
                label = path.relative_to(base).as_posix()
                inspected += 1
                child = None
                data = None
                identity = None
                try:
                    # Charge invalid files too; damaged children cannot bypass
                    # either the number of inspections or the byte budget.
                    size = path.lstat().st_size
                    if total + size > MAX_TOTAL_BYTES:
                        raise ValueError("rollout tree size limit exceeded")
                    total += size
                    child, data = read_codex_events(path, base=base)
                    meta = session_meta(child)
                    identity = meta.get("id")
                    if not isinstance(identity, str) or not _SAFE_ID.fullmatch(identity):
                        raise ValueError("invalid child thread ID")
                    if path.stem != f"agent-{identity}":
                        raise ValueError("child filename disagrees with its header ID")
                    if identity in pending or identity in ambiguous:
                        _reject_duplicate(bundle, pending, pending_members, ambiguous, identity)
                        raise ValueError("ambiguous duplicate child thread ID")
                    pending[identity] = {"events": child, "source_path": str(path),
                                         "parent_thread_id": parent_thread_id(meta),
                                         "sha256": hashlib.sha256(data).hexdigest()}
                    pending_members[identity] = manifest_member(
                        label, "child", data=data, payload=child, session_id=identity,
                        parent_id=parent_thread_id(meta),
                    )
                except (OSError, ValueError, UnicodeError, RecursionError) as exc:
                    bundle.warnings.append(f"Codex child {label} could not be read ({exc}); skipped.")
                    bundle.members.append(manifest_member(label, "child", data=data, payload=child,
                                                          status="skipped", reason="ambiguous_child_identity"
                                                          if isinstance(identity, str) and identity in ambiguous else "invalid_native_session"))
    _attach_children(bundle, pending, pending_members)
    return bundle


def _attach_children(bundle: CodexSessionFiles, pending: dict, pending_members: dict) -> None:
    """Apply the same recorded parent and inherited-history rules to files and ZIPs."""
    events = bundle.events
    root = session_meta(events).get("id")
    root = root if isinstance(root, str) else None
    if root in pending:
        pending.pop(root)
        member = pending_members.pop(root)
        member.update(status="skipped", reason="root_identity_collision")
        bundle.members.append(member)
        bundle.warnings.append("Codex child identity collides with the selected root; skipped.")
    accepted = {root}
    depths = {root: 0}
    for _ in range(MAX_DEPTH):
        changed = False
        for identity, info in sorted(pending.items()):
            if identity in accepted or info["parent_thread_id"] not in accepted:
                continue
            depth = depths[info["parent_thread_id"]] + 1
            if depth >= MAX_DEPTH:
                continue
            bundle.children[identity] = info
            bundle.child_hashes[f"{info['parent_thread_id']}/{identity}"] = info["sha256"]
            bundle.members.append(pending_members[identity])
            accepted.add(identity)
            depths[identity] = depth
            changed = True
        if not changed:
            break
    for identity in sorted(set(pending) - accepted):
        bundle.warnings.append(f"Codex child {identity} has no verified parent in the selected tree; skipped.")
        member = pending_members[identity]
        member.update(status="skipped", reason="unverified_parent")
        bundle.members.append(member)
    expected = _delegation_paths(events)
    found = set(bundle.children)
    found.update(agent_path(session_meta(info["events"])) for info in bundle.children.values())
    if expected - found:
        bundle.warnings.append("Codex delegation was recorded but some child rollouts are missing; "
                               "collect the session with agent-trajviz-collect codex to include them.")


def _reject_duplicate(bundle: CodexSessionFiles, pending: dict, pending_members: dict,
                       ambiguous: set, identity: str) -> None:
    """Neither copy of an ambiguous identity may acquire recorded ownership."""
    ambiguous.add(identity)
    pending.pop(identity, None)
    first = pending_members.pop(identity, None)
    if first is not None:
        first.update(status="skipped", reason="ambiguous_child_identity")
        bundle.members.append(first)


def parse_codex_zip(file_path: str, *, data: bytes | None = None) -> CodexSessionFiles | dict | None:
    """Read one bounded native Codex family from an explicit archive only.

    No archive entry is extracted, no native global store is searched, and
    source paths inside messages never participate in member selection.
    """
    from .claude_files import _read_member, _safe_member

    try:
        with zipfile.ZipFile(io.BytesIO(data) if data is not None else file_path) as archive:
            members = {}
            for info in archive.infolist():
                path = _safe_member(info)
                if path is None or info.is_dir() or path.suffix != ".jsonl" or "__MACOSX" in path.parts:
                    continue
                if path in members:
                    return {"_error": f"Duplicate JSONL member in zip: {path}"}
                members[path] = info
            parents = [path for path in members if "subagents" not in path.parts and not path.name.startswith("agent-")]
            if not parents:
                parents = [path for path in members if "subagents" not in path.parts]
            budget = [0]
            candidates = []
            inspected = []
            # Other native archive adapters retain their own selection rules.
            # Limit how much this detector reads while looking for a Codex root.
            for path in sorted(parents, key=str)[:MAX_CHILDREN + 1]:
                raw = None
                events = None
                metadata = {}
                try:
                    raw = _read_member(archive, members[path], budget)
                    events, error = _parse_trajectory_text(raw.decode("utf-8-sig"), str(path))
                    metadata = session_meta(events) if isinstance(events, list) else {}
                except (OSError, ValueError, UnicodeError, RecursionError, RuntimeError, zipfile.BadZipFile,
                        EOFError, zlib.error):
                    error = "invalid candidate"
                entry = manifest_member(str(path), "parent", data=raw, payload=events if not error else None,
                                        session_id=metadata.get("id"), parent_id=parent_thread_id(metadata))
                if not error and metadata:
                    candidates.append((path, events))
                    if len(candidates) > 1:
                        return {"_error": "Zip contains multiple Codex parent sessions; bundle one session at a time."}
                else:
                    entry.update(status="skipped", reason="not_native_codex_session")
                inspected.append(entry)
            if not candidates:
                return None
            if len(members) > MAX_CHILDREN * 4 or len(parents) > MAX_CHILDREN + 1:
                return {"_error": "Codex archive member count limit exceeded.", "_error_code": "size_limit"}
            parent, events = candidates[0]
            bundle = CodexSessionFiles(events, members=inspected, parent_member=str(parent))
            roots = {parent.parent / parent.stem / "subagents", parent.parent / "subagents"}
            pending = {}
            pending_members = {}
            ambiguous = set()
            inspected_children = 0
            for path, info in sorted(members.items(), key=lambda item: str(item[0])):
                if path == parent or not any(path.is_relative_to(root) for root in roots):
                    continue
                if inspected_children >= MAX_CHILDREN:
                    bundle.warnings.append(f"Only the first {MAX_CHILDREN} Codex child rollouts were inspected.")
                    break
                inspected_children += 1
                raw = None
                child = None
                entry = None
                identity = None
                try:
                    raw = _read_member(archive, info, budget)
                    child, error = _parse_trajectory_text(raw.decode("utf-8-sig"), str(path))
                    metadata = session_meta(child) if isinstance(child, list) else {}
                    identity = metadata.get("id")
                    entry = manifest_member(str(path), "child", data=raw, payload=child if not error else None,
                                            session_id=identity, parent_id=parent_thread_id(metadata))
                    if error or not metadata or not isinstance(identity, str) or not _SAFE_ID.fullmatch(identity):
                        raise ValueError("invalid child rollout identity")
                    canonical_name = path.name == f"agent-{identity}.jsonl"
                    directory_name = path.name == "session.jsonl" and path.parent.name == identity
                    if not canonical_name and not directory_name:
                        raise ValueError("child filename disagrees with its header ID")
                    if identity in pending or identity in ambiguous:
                        _reject_duplicate(bundle, pending, pending_members, ambiguous, identity)
                        raise ValueError("ambiguous duplicate child thread ID")
                    pending[identity] = {"events": child, "source_path": f"{file_path}!/{path}",
                                         "parent_thread_id": parent_thread_id(metadata),
                                         "sha256": hashlib.sha256(raw).hexdigest()}
                    pending_members[identity] = entry
                except (OSError, ValueError, UnicodeError, RecursionError, RuntimeError, zipfile.BadZipFile,
                        EOFError, zlib.error) as exc:
                    bundle.warnings.append(f"Codex child {path} could not be read ({exc}); skipped.")
                    entry = entry or manifest_member(str(path), "child", data=raw, payload=child)
                    entry.update(status="skipped", reason="ambiguous_child_identity"
                                 if isinstance(identity, str) and identity in ambiguous else "invalid_native_session")
                    bundle.members.append(entry)
            _attach_children(bundle, pending, pending_members)
            return bundle
    except (OSError, ValueError, UnicodeError, RecursionError, RuntimeError, zipfile.BadZipFile, EOFError, zlib.error) as exc:
        return {"_error": f"Could not read Codex session zip: {exc}"}
