"""Refresh one explicitly selected native JSONL file as stable snapshots."""

from __future__ import annotations

import codecs
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
from pathlib import Path
import secrets
from typing import TYPE_CHECKING

from .._fileio import SourceReadError, SourceReadScope, lexical_path, private_source_path
from ..errors import LoadError

if TYPE_CHECKING:
    from ..api import Trajectory

# As in the loader's decode_session_text, either mark at the start selects UTF-16.
_UTF16_BOMS = (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)


@dataclass(frozen=True)
class LiveRevision:
    """Identity and normalized run from one complete source observation."""

    run: Trajectory = field(repr=False)
    source_id: str = field(repr=False)
    file_id: tuple[int, int] = field(repr=False)
    sha256: str
    byte_size: int
    number: int


@dataclass(frozen=True)
class LiveRefresh:
    """A safe status and the last accepted revision, if one exists."""

    status: str
    revision: LiveRevision | None


def _valid_records(lines: io.TextIOBase) -> bool:
    """Validate JSONL records without printing or interpreting their data."""
    from ..api import TRAJECTORY_TYPE

    try:
        with lines:
            for line in lines:
                if not line.strip():
                    continue
                parsed = json.loads(line)
                if not isinstance(parsed, dict) or parsed.get("type") == TRAJECTORY_TYPE:
                    return False
    except (ValueError, RecursionError):
        return False
    return True


def _hold_status(data: bytes, start: int) -> str | None:
    """The status that keeps the previous revision instead of *data*, or None.

    UTF-8 records are validated from *start*, the end of the accepted revision
    this snapshot extends. A UTF-16 file is marked only at its start, so it is
    decoded and validated whole.
    """
    if data.startswith(_UTF16_BOMS):
        decoder = codecs.getincrementaldecoder("utf-16")()
        try:
            # Not final: an odd trailing byte or a lone high surrogate stays
            # buffered as a character still being written.
            text = decoder.decode(data)
        except UnicodeDecodeError:
            return "invalid_record"
        partial = bool(decoder.getstate()[0])
        if not (partial or text.strip()):
            return "waiting_for_records"
        if partial or not text.endswith(("\n", "\r")):
            return "pending_tail"
        return None if _valid_records(io.StringIO(text, newline=None)) else "invalid_record"
    if not data.strip():
        return "waiting_for_records"
    if not data.endswith((b"\n", b"\r")):
        return "pending_tail"
    lines = io.TextIOWrapper(io.BytesIO(data[start:]), encoding="utf-8-sig" if start == 0 else "utf-8")
    return None if _valid_records(lines) else "invalid_record"


class LiveSource:
    """Read-only capability bound to an exact file chosen by the local caller.

    No background work is created. Each caller retains its own last accepted
    revision. Full normalization is repeated for a changed snapshot because a
    newly appended native event can amend an earlier displayed step.
    """

    def __init__(self, source: str | os.PathLike[str]) -> None:
        try:
            selected = lexical_path(os.fspath(source))
        except (TypeError, ValueError, OSError):
            raise SourceReadError("scope_unavailable") from None
        if selected.suffix.lower() != ".jsonl" or private_source_path(selected):
            raise SourceReadError("scope_unavailable")
        self._source: Path = selected
        self._source_id = secrets.token_hex(16)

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
        scope: SourceReadScope | None = None
        try:
            # The loader parses only the bytes verified while they were read,
            # and the revision records their digest. Growth during
            # normalization is left to the next refresh to report.
            with SourceReadScope(self._source, source_limit=MAX_SELECTED_SOURCE_BYTES,
                                 verify_cached=False) as scope:
                with scope.open(self._source):
                    entry = scope.files[self._source]
                original = entry["data"]
                identity = entry["stat_identity"]
                file_id = identity["device"], identity["inode"]
                digest = entry["sha256"]
                size = entry["byte_size"]
                extends_prior = (previous is not None and size > previous.byte_size
                                 and hashlib.sha256(memoryview(original)[:previous.byte_size]).hexdigest() == previous.sha256)
                if previous is None:
                    status, start = "opened", 0
                elif file_id != previous.file_id:
                    status, start = "replaced", 0
                elif digest == previous.sha256:
                    return LiveRefresh("unchanged", previous)
                elif size < previous.byte_size:
                    status, start = "truncated", 0
                elif extends_prior:
                    status, start = "appended", previous.byte_size
                else:
                    status, start = "rewritten", 0
                if status in {"replaced", "truncated", "rewritten"} and not accept_replacement:
                    return LiveRefresh(status + "_needs_confirmation", previous)
                held = _hold_status(original, start)
                if held is not None:
                    return LiveRefresh(held, previous)
                run = _load(self._source, allow_plugins=False)
                if run.format not in _EVENT_FORMATS or set(scope.files) != {self._source}:
                    return LiveRefresh("unsupported_source", previous)
                if previous is not None and status == "appended" and run.format != previous.run.format:
                    return LiveRefresh("unsupported_source", previous)
                revision = LiveRevision(run, self._source_id, file_id, digest, size,
                                        1 if previous is None else previous.number + 1)
        except SourceReadError as exc:
            return LiveRefresh(exc.code, previous)
        except LoadError as exc:
            # Format loaders report a failed scoped read as a load error.
            if scope is not None and scope.failure is not None:
                return LiveRefresh(scope.failure.code, previous)
            return LiveRefresh("waiting_for_records" if exc.code == "no_steps" else "unsupported_source", previous)
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError, OverflowError, OSError):
            return LiveRefresh("invalid_record", previous)
        return LiveRefresh(status, revision)
