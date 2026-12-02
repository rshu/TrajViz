"""Private checkpoints for completed turns in one selected Codex rollout."""

from __future__ import annotations

from codecs import BOM_UTF16_BE, BOM_UTF16_LE
import json
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .._fileio import SourceReadScope, lexical_path
from .live_codex_members import _encode

_MAX_INPUT_BYTES = 2 * 1024 * 1024
_MAX_STATE_BYTES = 8 * 1024 * 1024
_MIN_EVENTS = 256
_MAX_EVENTS = 12_000
_MAX_RESUME_EVENTS = 64
_MAX_NODES = 150_000
_MAX_DEPTH = 32


def _freeze(value: Any, budget: list[int], depth: int = 0) -> Any:
    budget[0] -= 1
    if budget[0] < 0 or depth > _MAX_DEPTH:
        raise ValueError("checkpoint limit")
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item, budget, depth + 1) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item, budget, depth + 1) for item in value)
    if type(value) is float and not math.isfinite(value):
        raise ValueError("checkpoint numeric value")
    return value


def _copy(value: Any) -> Any:
    if isinstance(value, MappingProxyType):
        return {key: _copy(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_copy(item) for item in value]
    return value


def _owning_rollout(events: list[dict]) -> bool:
    """The proof applies to a single owner without inherited history."""
    if not events or not isinstance(events[0], dict) or events[0].get("type") != "session_meta":
        return False
    meta = events[0].get("payload")
    if not isinstance(meta, dict) or not isinstance(meta.get("id"), str) or not meta["id"]:
        return False
    source = meta.get("source")
    return ("subagent_history_start_ordinal" not in meta and not meta.get("parent_thread_id")
            and not (isinstance(source, dict) and "subagent" in source)
            and all(isinstance(event, dict) and event.get("type") != "session_meta" for event in events[1:]))


@dataclass(frozen=True)
class _AppendCheckpoint:
    events: tuple[Mapping[str, Any], ...] = field(repr=False)
    state: bytes = field(repr=False)
    messages: tuple[bytes, ...] = field(repr=False)
    remaining_event_nodes: int = field(repr=False)


class _LiveCodexAppendReadScope(SourceReadScope):
    """An append seed exists only behind LiveSource's same-file prefix proof."""

    def __init__(self, selected: Path, *, source_limit: int) -> None:
        super().__init__(selected, source_limit=source_limit, remaining_bytes=source_limit, verify_cached=False)
        self._prior: _AppendCheckpoint | None = None
        self._suffix: list[dict] = []
        self.checkpoint: _AppendCheckpoint | None = None

    def can_retain(self) -> bool:
        entry = self.files.get(self.selected)
        return (entry is not None and entry["byte_size"] <= _MAX_INPUT_BYTES
                and not entry["data"].startswith((BOM_UTF16_LE, BOM_UTF16_BE)))

    def reuse(self, checkpoint: _AppendCheckpoint, suffix: list[dict]) -> None:
        if (len(suffix) <= _MAX_RESUME_EVENTS and len(checkpoint.events) + len(suffix) <= _MAX_EVENTS
                and all(event.get("type") != "session_meta" for event in suffix)):
            self._prior, self._suffix = checkpoint, suffix
            self.verify_cached = True

    def decoded_payload(self, source_path: str) -> list[dict] | None:
        if self._prior is None or lexical_path(source_path) != self.selected:
            return None
        return [*(_copy(event) for event in self._prior.events), *self._suffix]

    def codex_normalizer(self, source_path: str, children: list[str]) -> Callable[[list[dict], str], dict] | None:
        return self._normalize if not children and lexical_path(source_path) == self.selected else None

    def _normalize(self, events: list[dict], source_path: str) -> dict:
        from .formats.codex import _convert_codex_member

        if not self.can_retain() or not _MIN_EVENTS <= len(events) <= _MAX_EVENTS or not _owning_rollout(events):
            return _convert_codex_member(events, source_path)

        prior = self._prior

        def seal(state: dict, messages: list[dict], changed_from: int) -> None:
            # Rows before the first reducer amendment are exactly the ones
            # already sealed; only the rest need to be copied and checked.
            retained_messages = prior.messages[:changed_from] if prior is not None else ()
            remaining = _MAX_STATE_BYTES - (len(messages) + 1) - sum(map(len, retained_messages))
            encoded = _encode(state, remaining)
            if encoded is None:
                return
            remaining -= len(encoded)
            encoded_messages = []
            for message in messages[changed_from:]:
                data = _encode(message, remaining)
                if data is None:
                    return
                remaining -= len(data)
                encoded_messages.append(data)
            retained_events = prior.events if prior is not None else ()
            budget = [prior.remaining_event_nodes if prior is not None else _MAX_NODES]
            try:
                added_events = tuple(_freeze(event, budget, 1) for event in events[len(retained_events):])
            except (ValueError, RecursionError):
                return
            self.checkpoint = _AppendCheckpoint((*retained_events, *added_events), encoded,
                                                (*retained_messages, *encoded_messages), budget[0])

        resume = None
        if prior is not None:
            resume = json.loads(prior.state)
            resume["messages"] = json.loads(b"[" + b",".join(prior.messages) + b"]")
        return _convert_codex_member(events, source_path, resume=resume, seal=seal)
