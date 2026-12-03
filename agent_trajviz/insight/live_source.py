"""Refresh an explicitly selected native JSONL source as stable snapshots."""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
import hashlib
import io
import json
import math
import os
from pathlib import Path
import secrets
from typing import TYPE_CHECKING, Any, Never

from .._fileio import SourceReadError, SourceReadScope, lexical_path, private_source_path, walk_source_tree
from ..errors import LoadError
from .live_codex_append import _MAX_RESUME_EVENTS, _AppendCheckpoint, _LiveCodexAppendReadScope
from .live_codex_members import _LiveFamilyReadScope, _MemberCheckpoint

if TYPE_CHECKING:
    from ..api import Trajectory

# As in the loader's decode_session_text, either mark at the start selects UTF-16.
_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


_FAMILY_FORMATS = frozenset({"claude_code", "codex"})
_REPLACEMENTS = frozenset({"replaced", "truncated", "rewritten"})
_MAX_CHILDREN = 256
_MAX_DEPTH = 16
_MAX_CHILD_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class _ObservedFile:
    file_id: tuple[int, int]
    sha256: str
    byte_size: int

    @classmethod
    def from_entry(cls, entry: dict[str, Any]) -> _ObservedFile:
        info = entry["stat_identity"]
        return cls((info["device"], info["inode"]), entry["sha256"], entry["byte_size"])


@dataclass(frozen=True)
class LiveRevision:
    """Identity and normalized run from one complete source observation."""

    run: Trajectory = field(repr=False)
    source_id: str = field(repr=False)
    file_id: tuple[int, int] = field(repr=False)
    sha256: str
    byte_size: int
    number: int
    _observed_children: tuple[tuple[Path, _ObservedFile], ...] = field(default=(), repr=False)
    _included_children: frozenset[Path] = field(default_factory=frozenset, repr=False)
    _codex_checkpoints: tuple[_MemberCheckpoint, ...] = field(default=(), repr=False)
    _codex_append_checkpoint: _AppendCheckpoint | None = field(default=None, repr=False)


@dataclass(frozen=True)
class LiveRefresh:
    """A safe status and the last accepted revision, if one exists."""

    status: str
    revision: LiveRevision | None


def _reject_nonfinite(_value: str) -> Never:
    raise ValueError("nonfinite JSON number")


def _finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        _reject_nonfinite(value)
    return number


def _record_issue(data: bytes, start: int, *, empty: str, require_family_root: bool = False,
                  collected: list[dict] | None = None) -> str | None:
    """Validate complete lines, and recognize a new family parent before opening children."""
    from ..api import TRAJECTORY_TYPE
    from .formats.sniff import _looks_like_claude_code_events, _looks_like_codex_jsonl

    if data.startswith(_UTF16_BOMS):
        decoder = codecs.getincrementaldecoder("utf-16")()
        try:
            # A trailing partial character stays buffered until a later refresh.
            text = decoder.decode(data)
        except UnicodeDecodeError:
            return "invalid_record"
        if decoder.getstate()[0]:
            return "pending_tail"
        if not text.strip():
            return empty
        if not text.endswith(("\n", "\r")):
            return "pending_tail"
        lines = io.StringIO(text, newline=None)
    else:
        if not data.strip():
            return empty
        if not data.endswith((b"\n", b"\r")):
            return "pending_tail"
        lines = io.TextIOWrapper(io.BytesIO(data[start:]), encoding="utf-8-sig" if start == 0 else "utf-8")
    recognized, first = not require_family_root, True
    try:
        with lines:
            for line in lines:
                if not line.strip():
                    continue
                parsed = json.loads(line, parse_constant=_reject_nonfinite, parse_float=_finite_float)
                if not isinstance(parsed, dict) or parsed.get("type") == TRAJECTORY_TYPE:
                    return "invalid_record"
                # One surplus record is enough to require the full converter.
                if collected is not None and len(collected) <= _MAX_RESUME_EVENTS:
                    collected.append(parsed)
                if not recognized:
                    recognized = ((first and _looks_like_codex_jsonl([parsed]))
                                  or _looks_like_claude_code_events([parsed]))
                    first = False
    except (ValueError, RecursionError):
        return "invalid_record"
    return None if recognized else "unsupported_source"


def _file_change(current: _ObservedFile, previous: LiveRevision | _ObservedFile | None,
                 data: bytes) -> tuple[str, int]:
    if previous is None:
        return "opened", 0
    if current.file_id != previous.file_id:
        return "replaced", 0
    if current.sha256 == previous.sha256:
        return "unchanged", 0
    if current.byte_size < previous.byte_size:
        return "truncated", 0
    if (current.byte_size > previous.byte_size
            and hashlib.sha256(memoryview(data)[:previous.byte_size]).hexdigest() == previous.sha256):
        return "appended", previous.byte_size
    return "rewritten", 0


def _observe_children(scope: SourceReadScope, tree: Path) -> dict[Path, _ObservedFile]:
    """Pin only candidate rollouts in the loader's canonical adjacent tree."""
    observed: dict[Path, _ObservedFile] = {}
    for directory, _subdirs, files in walk_source_tree(tree, max_depth=_MAX_DEPTH, max_directories=2 * _MAX_CHILDREN):
        for name in files:
            if not (name.startswith("agent-") and name.endswith(".jsonl")):
                continue
            child = Path(directory) / name
            if not scope.allowed(child):
                continue
            if len(observed) == _MAX_CHILDREN:
                scope.fail("size_limit")
            with scope.open(child, max_bytes=_MAX_CHILD_BYTES):
                observed[child] = _ObservedFile.from_entry(scope.files[child])
    return observed


class LiveSource:
    """Read-only capability bound to a file chosen by the local caller.

    No background work is created. Each caller retains its own last accepted
    revision. An eligible Codex file can resume after a completed turn, and
    unchanged Codex family members can reuse a bounded private checkpoint.
    """

    def __init__(self, source: str | os.PathLike[str], *, include_family: bool = False,
                 source_limit: int | None = None, snapshot_only: bool = False) -> None:
        try:
            selected = lexical_path(os.fspath(source))
        except (TypeError, ValueError, OSError):
            raise SourceReadError("scope_unavailable") from None
        if selected.suffix.lower() != ".jsonl" or private_source_path(selected):
            raise SourceReadError("scope_unavailable")
        if source_limit is not None and (type(source_limit) is not int or source_limit < 0):
            raise SourceReadError("size_limit")
        self._source: Path = selected
        self._family_root = selected.with_suffix("") / "subagents" if include_family else None
        self._source_id = secrets.token_hex(16)
        self._source_limit = source_limit
        self._snapshot_only = snapshot_only

    @property
    def includes_family(self) -> bool:
        return self._family_root is not None

    def refresh(self, previous: LiveRevision | None = None, *, accept_replacement: bool = False) -> LiveRefresh:
        """Return a stable revision or a status that keeps the last good run.

        Rewritten, truncated or replaced files require explicit acknowledgement.
        An incomplete final line is held until a newline arrives.
        """
        from ..api import _load
        from .formats.sniff import _EVENT_FORMATS
        from .loaders import MAX_SELECTED_SOURCE_BYTES

        if previous is not None and previous.source_id != self._source_id:
            raise ValueError("The saved revision belongs to a different live source.")
        tree = self._family_root
        limit = MAX_SELECTED_SOURCE_BYTES if self._source_limit is None else min(self._source_limit, MAX_SELECTED_SOURCE_BYTES)
        try:
            family_scope = None if tree is None or self._snapshot_only else _LiveFamilyReadScope(
                self._source, tree, source_limit=limit,
            )
            stream_scope = None if tree is not None or self._snapshot_only else _LiveCodexAppendReadScope(
                self._source, source_limit=limit,
            )
            scope: SourceReadScope = family_scope or stream_scope or SourceReadScope(
                self._source, approved_roots=() if tree is None else (tree,), include_family=tree is not None,
                source_limit=limit, remaining_bytes=limit, log_load_errors=not self._snapshot_only,
                verify_cached=tree is not None or self._snapshot_only,
            )
            with scope:
                with scope.open(self._source):
                    entry = scope.files[self._source]
                original = entry["data"]
                parent = _ObservedFile.from_entry(entry)
                status, start = _file_change(parent, previous, original)
                if tree is None and status == "unchanged":
                    return LiveRefresh("unchanged", previous)
                if status in _REPLACEMENTS and not accept_replacement:
                    return LiveRefresh(status + "_needs_confirmation", previous)
                seed = (previous._codex_append_checkpoint if stream_scope is not None and stream_scope.can_retain()
                        and previous is not None and previous.run.format == "codex" and status == "appended"
                        and len(original) - start <= max(4096, start // 4)
                        and not accept_replacement else None)
                suffix = [] if seed is not None else None
                if status != "unchanged" and (issue := _record_issue(
                    original, start, empty="waiting_for_records", require_family_root=tree is not None and start == 0,
                    collected=suffix,
                )):
                    return LiveRefresh(issue, previous)
                if stream_scope is not None and seed is not None and suffix is not None:
                    stream_scope.reuse(seed, suffix)
                observed_children: dict[Path, _ObservedFile] = {}
                earlier_children = dict(previous._observed_children) if previous is not None else {}
                earlier_included = previous._included_children if previous is not None else frozenset()
                if tree is not None:
                    observed_children = _observe_children(scope, tree)
                    if status == "unchanged" and observed_children == earlier_children:
                        return LiveRefresh("unchanged", previous)
                    changed_children = {
                        path: _file_change(mark, earlier_children.get(path), scope.files[path]["data"])
                        for path, mark in observed_children.items() if mark != earlier_children.get(path)
                    }
                    removed_or_replaced = (earlier_included.difference(observed_children)
                                           or any(change in _REPLACEMENTS and path in earlier_included
                                                  for path, (change, _offset) in changed_children.items()))
                    if removed_or_replaced and not accept_replacement:
                        return LiveRefresh("replaced_needs_confirmation", previous)
                    for path, (_, offset) in changed_children.items():
                        if issue := _record_issue(scope.files[path]["data"], offset, empty="pending_tail"):
                            return LiveRefresh(issue, previous)
                    if removed_or_replaced:
                        status = "replaced"
                    elif status == "unchanged":
                        status = "appended"
                if (family_scope is not None and previous is not None and previous.run.format == "codex"
                        and status == "appended" and not accept_replacement):
                    family_scope.reuse(previous._codex_checkpoints, earlier_included)
                run = _load(self._source, allow_plugins=False)
                allowed_formats = _EVENT_FORMATS if tree is None else _FAMILY_FORMATS
                if run.format not in allowed_formats or set(scope.files) != {self._source, *observed_children}:
                    return LiveRefresh("unsupported_source", previous)
                if previous is not None and status == "appended" and run.format != previous.run.format:
                    return LiveRefresh("unsupported_source", previous)
                included_children = frozenset()
                if tree is not None:
                    included = {lexical_path(path) for path in run.raw.get("_input_files", ())}
                    included_children = frozenset(included - {self._source})
                    if not included_children.issubset(observed_children):
                        return LiveRefresh("unsupported_source", previous)
                    if not earlier_included.issubset(included_children):
                        if not accept_replacement:
                            return LiveRefresh("replaced_needs_confirmation", previous)
                        status = "replaced"
                revision = LiveRevision(run, self._source_id, parent.file_id, parent.sha256, parent.byte_size,
                                        1 if previous is None else previous.number + 1,
                                        tuple(observed_children.items()), included_children,
                                        family_scope.checkpoint() if family_scope is not None else (),
                                        stream_scope.checkpoint if stream_scope is not None else None)
        except SourceReadError as exc:
            return LiveRefresh(exc.code, previous)
        except LoadError as exc:
            # Format loaders report a failed scoped read as a load error.
            if scope.failure is not None:
                return LiveRefresh(scope.failure.code, previous)
            return LiveRefresh("waiting_for_records" if exc.code == "no_steps" else "unsupported_source", previous)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError, OSError):
            return LiveRefresh("invalid_record", previous)
        return LiveRefresh(status, revision)
