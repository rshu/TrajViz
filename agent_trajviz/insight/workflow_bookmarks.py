"""Literal local navigation aids pinned to one saved canonical recording.

Bookmarks neither change source rows nor record reviewer evidence, outcomes,
history or runtime actions. Importing bytes never opens declared paths.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from .._json_contracts import copy_json
from ..errors import TrajVizError
from .review_notes import ReviewNotesError, _portable_review_snapshot_sha256, review_snapshot_sha256

if TYPE_CHECKING:
    from ..api import Trajectory

TYPE = "agent-trajviz-workflow-bookmarks"
MAX_BYTES = 1_048_576
MAX_BOOKMARKS = 500
MAX_TITLE_CHARACTERS = 120
MAX_STEPS = 100_000
_MAX_NODES = 10_000
_MAX_DEPTH = 8
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_CODES = frozenset({
    "invalid_workflow_bookmarks", "unsupported_workflow_bookmarks", "workflow_bookmarks_limit",
    "workflow_bookmarks_snapshot_mismatch", "invalid_workflow_bookmark_id", "duplicate_workflow_bookmark_id",
    "invalid_workflow_bookmark_position", "invalid_workflow_bookmark_title", "workflow_bookmark_not_found",
    "invalid_workflow_bookmarks_json", "invalid_workflow_bookmarks_source",
})


class WorkflowBookmarksError(TrajVizError, ValueError):
    """Closed safe error codes; no title, source body or physical path is echoed."""

    def __init__(self, code: str = "invalid_workflow_bookmarks") -> None:
        self.code = code if code in _CODES else "invalid_workflow_bookmarks"
        super().__init__("Invalid source-bound Workflow bookmarks.")


def _check(condition: bool, code: str = "invalid_workflow_bookmarks") -> None:
    if not condition:
        raise WorkflowBookmarksError(code)


def _identifier(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _title(value: Any) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= MAX_TITLE_CHARACTERS and bool(value.strip())
            and all(ord(character) >= 32 and ord(character) != 127
                    and not 0xD800 <= ord(character) <= 0xDFFF for character in value))


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    return value


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _document(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="Workflow bookmarks", max_depth=_MAX_DEPTH,
                         max_nodes=_MAX_NODES, max_bytes=MAX_BYTES)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise WorkflowBookmarksError("invalid_workflow_bookmarks_json") from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "bookmarks"})
    _check(data["type"] == TYPE and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "unsupported_workflow_bookmarks")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(isinstance(source["snapshot_sha256"], str) and _SHA256.fullmatch(source["snapshot_sha256"]) is not None)
    _check(type(source["step_count"]) is int and 0 <= source["step_count"] <= MAX_STEPS)
    rows = data["bookmarks"]
    _check(isinstance(rows, list))
    _check(len(rows) <= MAX_BOOKMARKS, "workflow_bookmarks_limit")
    identities: set[str] = set()
    for row in rows:
        _check(isinstance(row, dict) and set(row) == {"id", "step_position", "title"})
        _check(_identifier(row["id"]), "invalid_workflow_bookmark_id")
        _check(row["id"] not in identities, "duplicate_workflow_bookmark_id")
        _check(type(row["step_position"]) is int and 0 <= row["step_position"] < source["step_count"],
               "invalid_workflow_bookmark_position")
        _check(_title(row["title"]), "invalid_workflow_bookmark_title")
        identities.add(row["id"])
    return cast("dict[str, Any]", data)


@dataclass(frozen=True)
class WorkflowBookmarks:
    """Owned immutable closed document, with defensive JSON copies."""

    document: Mapping[str, Any] = field(repr=False)
    sha256: str = field(init=False)
    _payload: bytes = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        data = _document(self.document)
        payload = _json_bytes(data)
        _check(len(payload) <= MAX_BYTES, "workflow_bookmarks_limit")
        object.__setattr__(self, "document", _freeze(data))
        object.__setattr__(self, "_payload", payload)
        object.__setattr__(self, "sha256", hashlib.sha256(payload).hexdigest())

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON; literal titles never become executable content."""
        return cast("dict[str, Any]", _plain(self.document))

    def to_json_bytes(self) -> bytes:
        """Return deterministic UTF-8 bytes for explicit local persistence."""
        return self._payload

    def __deepcopy__(self, memo: dict[int, Any]) -> WorkflowBookmarks:
        return self


def _bookmark_binding(run: Trajectory, *, legacy: bool = False) -> str:
    try:
        if legacy:
            source = review_snapshot_sha256(run)
            prefix = b"trajviz_workflow_bookmarks_snapshot_v1\0"
        else:
            source = _portable_review_snapshot_sha256(run)
            kind = b"estimated" if run.tokens_estimated else b"recorded"
            prefix = b"trajviz_workflow_bookmarks_portable_v1\0" + kind + b"\0"
    except (ReviewNotesError, TypeError, ValueError, OverflowError, RecursionError):
        raise WorkflowBookmarksError("invalid_workflow_bookmarks_source") from None
    return hashlib.sha256(prefix + source.encode("ascii")).hexdigest()


def workflow_bookmarks_snapshot_sha256(run: Trajectory) -> str:
    """Pin ordered recording rows while ignoring physical import labels."""
    return _bookmark_binding(run)


def create_workflow_bookmarks(run: Trajectory) -> WorkflowBookmarks:
    """Start an empty document without copying a prompt, native ID or source label."""
    return WorkflowBookmarks({"type": TYPE, "schema_version": 1,
        "source": {"snapshot_sha256": workflow_bookmarks_snapshot_sha256(run), "step_count": len(run.steps)},
        "bookmarks": []})


def validate_workflow_bookmarks(
    run: Trajectory, value: WorkflowBookmarks | Mapping[str, Any],
) -> WorkflowBookmarks:
    """Revalidate exact source identity; never reanchor or mutate a document."""
    selected = value if isinstance(value, WorkflowBookmarks) else WorkflowBookmarks(value)
    source = selected.document["source"]
    _check(source["step_count"] == len(run.steps), "workflow_bookmarks_snapshot_mismatch")
    pin = source["snapshot_sha256"]
    if pin != workflow_bookmarks_snapshot_sha256(run):
        _check(pin == _bookmark_binding(run, legacy=True), "workflow_bookmarks_snapshot_mismatch")
    return selected


def read_workflow_bookmarks(run: Trajectory, data: bytes) -> WorkflowBookmarks:
    """Read one explicitly supplied strict JSON byte string, without file access."""
    _check(type(data) is bytes, "invalid_workflow_bookmarks_json")
    _check(len(data) <= MAX_BYTES, "workflow_bookmarks_limit")
    try:
        decoded = decode_bundle_json(data, max_bytes=MAX_BYTES, max_nodes=_MAX_NODES, max_depth=_MAX_DEPTH)
    except BundleArchiveError:
        raise WorkflowBookmarksError("invalid_workflow_bookmarks_json") from None
    _check(isinstance(decoded, Mapping), "invalid_workflow_bookmarks_json")
    return validate_workflow_bookmarks(run, decoded)


def save_workflow_bookmark(
    run: Trajectory, doc: WorkflowBookmarks | Mapping[str, Any], *,
    step_position: int, title: str, bookmark_id: str | None = None,
) -> WorkflowBookmarks:
    """Copy-on-write add/update of one literal exact-position navigation aid."""
    _check(type(step_position) is int and 0 <= step_position < len(run.steps), "invalid_workflow_bookmark_position")
    _check(_title(title), "invalid_workflow_bookmark_title")
    _check(bookmark_id is None or _identifier(bookmark_id), "invalid_workflow_bookmark_id")
    original = validate_workflow_bookmarks(run, doc)
    data = original.to_dict()
    rows = data["bookmarks"]
    existing = {row["id"]: index for index, row in enumerate(rows)}
    identifier = bookmark_id
    if identifier is None:
        identifier = next(f"bookmark-{number}" for number in range(1, MAX_BOOKMARKS + 2)
                          if f"bookmark-{number}" not in existing)
    row = {"id": identifier, "step_position": step_position, "title": title}
    if identifier in existing:
        rows[existing[identifier]] = row
    else:
        _check(len(rows) < MAX_BOOKMARKS, "workflow_bookmarks_limit")
        rows.append(row)
    return WorkflowBookmarks(data)


def remove_workflow_bookmark(
    run: Trajectory, doc: WorkflowBookmarks | Mapping[str, Any], *, bookmark_id: str,
) -> WorkflowBookmarks:
    """Remove one bookmark from a new document; no revision history is kept."""
    _check(_identifier(bookmark_id), "invalid_workflow_bookmark_id")
    original = validate_workflow_bookmarks(run, doc)
    data = original.to_dict()
    _check(any(row["id"] == bookmark_id for row in data["bookmarks"]), "workflow_bookmark_not_found")
    data["bookmarks"] = [row for row in data["bookmarks"] if row["id"] != bookmark_id]
    return WorkflowBookmarks(data)


def workflow_bookmarks_schema() -> dict[str, Any]:
    """Return the installed standalone bookmarks input/output schema."""
    resource = files("agent_trajviz").joinpath("schemas", "navigation", "workflow_bookmarks.schema.json")
    return cast("dict[str, Any]", json.loads(resource.read_text(encoding="utf-8")))
