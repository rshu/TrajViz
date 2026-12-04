"""Private, in-memory normalization checkpoints for a scoped live family."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import json
from pathlib import Path

from .._fileio import SourceReadScope, lexical_path


_MAX_MEMBERS = 4
_MAX_MEMBER_INPUT_BYTES = 2 * 1024 * 1024
_MAX_CHECKPOINT_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True)
class _MemberIdentity:
    path: Path
    device: int
    inode: int
    byte_size: int
    sha256: str


@dataclass(frozen=True)
class _MemberCheckpoint:
    identity: _MemberIdentity = field(repr=False)
    encoded: bytes = field(repr=False)


def _encode(normalized: dict, limit: int) -> bytes | None:
    """Retain only bounded member output that makes a faithful JSON copy."""
    buffer = bytearray()
    encoder = json.JSONEncoder(allow_nan=False, ensure_ascii=True, separators=(",", ":"))
    try:
        for piece in encoder.iterencode(normalized):
            if len(piece) > limit - len(buffer):
                return None
            buffer.extend(piece.encode("ascii"))
        if json.loads(buffer) != normalized:
            return None
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    return bytes(buffer)


class _LiveFamilyReadScope(SourceReadScope):
    """Only the selected live read can seed or collect Codex checkpoints."""

    def __init__(self, selected: Path, tree: Path, *, source_limit: int) -> None:
        super().__init__(selected, approved_roots=(tree,), include_family=True,
                         source_limit=source_limit, remaining_bytes=source_limit)
        self._previous: dict[_MemberIdentity, _MemberCheckpoint] = {}
        self._previous_children: frozenset[Path] = frozenset()
        self._captured: dict[_MemberIdentity, _MemberCheckpoint] = {}
        self._used_bytes = 0

    def reuse(self, checkpoints: tuple[_MemberCheckpoint, ...], children: frozenset[Path]) -> None:
        self._previous = {item.identity: item for item in checkpoints}
        self._previous_children = children

    def checkpoint(self) -> tuple[_MemberCheckpoint, ...]:
        return tuple(self._captured.values())

    def codex_normalizer(self, source_path: str, children: list[str]) -> Callable[[list[dict], str], dict] | None:
        if lexical_path(source_path) != self.selected:
            return None
        if not self._previous_children.issubset(lexical_path(path) for path in children):
            self._previous.clear()
        return self._normalize

    def _normalize(self, events: list[dict], source_path: str) -> dict:
        from .formats.codex import _convert_codex_member

        path = lexical_path(source_path)
        entry = self.files.get(path)
        if entry is None or entry["byte_size"] > _MAX_MEMBER_INPUT_BYTES:
            return _convert_codex_member(events, source_path)
        stat = entry["stat_identity"]
        identity = _MemberIdentity(path, stat["device"], stat["inode"], entry["byte_size"], entry["sha256"])
        cached = self._previous.get(identity)
        # Merge and API postprocessing can mutate any returned data. Decode a
        # fresh value while keeping the accepted checkpoint itself immutable.
        result = json.loads(cached.encoded) if cached is not None else _convert_codex_member(events, source_path)
        remaining = _MAX_CHECKPOINT_BYTES - self._used_bytes
        if len(self._captured) < _MAX_MEMBERS and remaining and identity not in self._captured:
            encoded = cached.encoded if cached is not None else _encode(result, remaining)
            if encoded is not None and len(encoded) <= remaining:
                self._captured[identity] = _MemberCheckpoint(identity, encoded)
                self._used_bytes += len(encoded)
        return result
