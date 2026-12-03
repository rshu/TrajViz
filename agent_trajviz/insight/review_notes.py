"""Offline reviewer opinions pinned to exact saved canonical source rows.

Revision history retains previous note text. Withdrawal appends a body-free
tombstone; it does not erase earlier revisions or independently saved copies.
Reviewer aliases and timestamps are local assertions, not authentication.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
import hashlib
from importlib.resources import files
import json
from os import PathLike
from pathlib import Path
import re
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, cast

from .._json_contracts import SnapshotDigest, copy_json
from ..errors import TrajVizError

if TYPE_CHECKING:
    from ..api import Trajectory

TYPE = "agent-trajviz-review-notes"
MAX_BYTES = 1_048_576
MAX_NOTES = 500
MAX_REVISIONS = 2000
MAX_NOTE_REVISIONS = 100
MAX_STEPS = 100_000
MAX_WINDOW = 200
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_TIME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-]\d{2}:\d{2})\Z")


class ReviewNotesError(TrajVizError, ValueError):
    """Fixed-safe review failures without note text or source paths."""

    def __init__(self, code: str = "invalid_review_notes") -> None:
        self.code = code
        super().__init__("Invalid source-bound review notes.")


def _check(condition: bool, code: str = "invalid_review_notes") -> None:
    if not condition:
        raise ReviewNotesError(code)


def _sha(value: Any) -> bool:
    return isinstance(value, str) and _SHA.fullmatch(value) is not None


def _id(value: Any) -> bool:
    return isinstance(value, str) and _ID.fullmatch(value) is not None


def _text(value: Any, maximum: int, *, multiline: bool = False) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= maximum and bool(value.strip())
            and all((ord(char) >= 32 or multiline and char in "\n\r\t")
                    and ord(char) != 127 and not 0xD800 <= ord(char) <= 0xDFFF for char in value))


def _timestamp(value: Any) -> bool:
    if not isinstance(value, str) or _TIME.fullmatch(value) is None or value.endswith("-00:00"):
        return False
    if value[-1] != "Z" and (int(value[-5:-3]) >= 24 or int(value[-2:]) >= 60):
        return False
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).utcoffset() is not None
    except ValueError:
        return False


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _step_hash(step: Mapping[str, Any]) -> str:
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=ReviewNotesError)
    digest.add(["trajviz_review_step_v1", {key: value for key, value in step.items() if key != "source_path"}])
    return digest.hash.hexdigest()


def review_snapshot_sha256(run: Trajectory) -> str:
    """Hash source rows without physical source labels or optional overlays."""
    _check(len(run.steps) <= MAX_STEPS, "snapshot_limit")
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=ReviewNotesError)
    digest.add(["trajviz_review_notes_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in run.steps:
        _check(isinstance(step, Mapping), "invalid_snapshot")
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


def _document(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="review notes", max_bytes=MAX_BYTES, max_nodes=30_000, max_depth=12)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise ReviewNotesError("review_limit_or_invalid_json") from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "review_id", "notes"})
    _check(data["type"] == TYPE and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "unsupported_review_notes")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(_sha(source["snapshot_sha256"]) and type(source["step_count"]) is int
           and 0 <= source["step_count"] <= MAX_STEPS)
    _check(_id(data["review_id"]))
    notes = data["notes"]
    _check(isinstance(notes, list) and len(notes) <= MAX_NOTES, "review_limit")
    identities: set[str] = set()
    total_revisions = 0
    for note in notes:
        _check(isinstance(note, dict) and set(note) == {"id", "anchor", "revisions"})
        _check(_id(note["id"]) and note["id"] not in identities, "duplicate_or_invalid_note_id")
        identities.add(note["id"])
        anchor = note["anchor"]
        _check(isinstance(anchor, dict), "invalid_review_anchor")
        if anchor.get("kind") == "recording":
            _check(set(anchor) == {"kind"}, "invalid_review_anchor")
        else:
            _check(set(anchor) == {"kind", "step_position", "step_sha256"} and anchor.get("kind") == "step",
                   "invalid_review_anchor")
            _check(type(anchor["step_position"]) is int and 0 <= anchor["step_position"] < source["step_count"]
                   and _sha(anchor["step_sha256"]), "invalid_review_anchor")
        revisions = note["revisions"]
        _check(isinstance(revisions, list) and 1 <= len(revisions) <= MAX_NOTE_REVISIONS, "review_limit")
        total_revisions += len(revisions)
        _check(total_revisions <= MAX_REVISIONS, "review_limit")
        parent = None
        for number, revision in enumerate(revisions, 1):
            _check(isinstance(revision, dict))
            common = {"revision", "parent_sha256", "state", "reviewer", "timestamp"}
            _check(set(revision) == (common | {"body", "tags"} if revision.get("state") == "current" else common))
            _check(type(revision["revision"]) is int and revision["revision"] == number, "invalid_review_revision")
            _check(revision["parent_sha256"] == parent, "invalid_review_parent")
            _check(isinstance(revision["state"], str) and revision["state"] in {"current", "withdrawn"}
                   and (number > 1 or revision["state"] == "current"))
            _check(_text(revision["reviewer"], 128) and revision["reviewer"] == revision["reviewer"].strip())
            _check(_timestamp(revision["timestamp"]), "invalid_review_timestamp")
            if revision["state"] == "current":
                _check(_text(revision["body"], 4096, multiline=True))
                tags = revision["tags"]
                _check(isinstance(tags, list) and len(tags) <= 10 and all(
                    _text(tag, 48) and tag == tag.strip() for tag in tags))
                _check(len(set(tags)) == len(tags))
            parent = _digest(revision)
    return cast("dict[str, Any]", data)


@dataclass(frozen=True, eq=False)
class _ReadReviewNotes(Mapping[str, Any]):
    """Read-only result with defensive JSON values and private consumed paths."""

    _document: Mapping[str, Any] = field(repr=False)
    _input_sources: tuple[str, ...] = field(repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_document", _freeze(_plain(self._document)))

    def __getitem__(self, key: str) -> Any:
        return _plain(self._document[key])

    def __iter__(self) -> Iterator[str]:
        return iter(self._document)

    def __len__(self) -> int:
        return len(self._document)

    def copy(self) -> _ReadReviewNotes:
        """An immutable copy preserves its private consumed-file provenance."""
        return self


@dataclass(frozen=True)
class ReviewNotes:
    """Owned immutable sidecar; projection revalidates it against the run."""

    document: Mapping[str, Any]
    sha256: str = field(init=False)
    revision: int = field(init=False)
    _input_sources: tuple[str, ...] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        sources = self.document._input_sources if isinstance(self.document, _ReadReviewNotes) else ()
        data = _document(self.document)
        object.__setattr__(self, "document", _freeze(data))
        object.__setattr__(self, "sha256", _digest(data))
        object.__setattr__(self, "revision", sum(len(note["revisions"]) for note in data["notes"]))
        object.__setattr__(self, "_input_sources", sources)

    def to_dict(self) -> dict[str, Any]:
        """Return independent JSON, including retained revision bodies."""
        return cast("dict[str, Any]", _plain(self.document))


def review_notes_input_sources(value: ReviewNotes | Mapping[str, Any] | None) -> tuple[str, ...]:
    """Private export preflight only; JSON declarations never grant path access."""
    return value._input_sources if isinstance(value, (ReviewNotes, _ReadReviewNotes)) else ()


def _derived_notes(data: Mapping[str, Any], *parents: ReviewNotes) -> ReviewNotes:
    sources = tuple(dict.fromkeys(path for parent in parents for path in parent._input_sources))
    return ReviewNotes(_ReadReviewNotes(data, sources)) if sources else ReviewNotes(data)


def validate_review_notes(run: Trajectory, value: Mapping[str, Any] | ReviewNotes) -> ReviewNotes:
    """Validate exact loaded source and each canonical step anchor, without I/O."""
    notes = value if isinstance(value, ReviewNotes) else ReviewNotes(value)
    source = notes.document["source"]
    _check(source["snapshot_sha256"] == review_snapshot_sha256(run) and source["step_count"] == len(run.steps),
           "review_snapshot_mismatch")
    hashes: dict[int, str] = {}
    for note in notes.document["notes"]:
        anchor = note["anchor"]
        if anchor["kind"] == "step":
            position = anchor["step_position"]
            if position not in hashes:
                hashes[position] = _step_hash(run.steps[position])
            _check(anchor["step_sha256"] == hashes[position], "review_step_mismatch")
    return notes


def create_review_notes(run: Trajectory, *, review_id: str) -> ReviewNotes:
    """Create an empty notebook for this exact recording and explicit local ID."""
    return ReviewNotes({"type": TYPE, "schema_version": 1,
        "source": {"snapshot_sha256": review_snapshot_sha256(run), "step_count": len(run.steps)},
        "review_id": review_id, "notes": []})


def validate_review_notes_import(
    run: Trajectory, current: ReviewNotes | Mapping[str, Any] | None,
    incoming: ReviewNotes | Mapping[str, Any], *, expected_document_sha256: str | None = None,
) -> ReviewNotes:
    """Preserve same-notebook history; a different ID is explicit replacement.

    The caller must preview and explicitly apply a different notebook. This
    helper neither merges branches nor writes a shared store.
    """
    previous = validate_review_notes(run, current) if current is not None else None
    if expected_document_sha256 is not None:
        _check(previous is not None and _sha(expected_document_sha256)
               and previous.sha256 == expected_document_sha256, "review_revision_conflict")
    selected = validate_review_notes(run, incoming)
    if previous is None:
        return selected
    sources = tuple(dict.fromkeys((*previous._input_sources, *selected._input_sources)))
    if previous.document["review_id"] != selected.document["review_id"]:
        return selected if selected._input_sources == sources else _derived_notes(selected.to_dict(), previous, selected)
    old = previous.to_dict()
    new = {note["id"]: note for note in selected.to_dict()["notes"]}
    for note in old["notes"]:
        candidate = new.get(note["id"])
        _check(candidate is not None and candidate["anchor"] == note["anchor"]
               and candidate["revisions"][:len(note["revisions"])] == note["revisions"], "review_import_conflict")
    return selected if selected._input_sources == sources else _derived_notes(selected.to_dict(), previous, selected)


def revise_review_note(
    run: Trajectory, notes: ReviewNotes | Mapping[str, Any], *, note_id: str, reviewer: str,
    timestamp: str, body: str | None = None, tags: Sequence[str] = (), step_position: int | None = None,
    withdraw: bool = False, expected_document_sha256: str | None = None,
    expected_note_revision: int | None = None,
) -> ReviewNotes:
    """Append one explicit local revision; never modify a source or old object."""
    current = validate_review_notes(run, notes)
    if expected_document_sha256 is not None:
        _check(_sha(expected_document_sha256) and expected_document_sha256 == current.sha256, "review_revision_conflict")
    _check(type(withdraw) is bool and _id(note_id))
    _check(isinstance(tags, (list, tuple)) and len(tags) <= 10)
    if expected_note_revision is not None:
        _check(type(expected_note_revision) is int and expected_note_revision >= 0, "invalid_review_revision")
    _check(step_position is None or type(step_position) is int and 0 <= step_position < len(run.steps), "invalid_review_anchor")
    data = current.to_dict()
    note = next((item for item in data["notes"] if item["id"] == note_id), None)
    if note is None:
        _check(not withdraw and expected_note_revision in (None, 0), "review_note_missing")
        anchor = ({"kind": "recording"} if step_position is None else
                  {"kind": "step", "step_position": step_position, "step_sha256": _step_hash(run.steps[step_position])})
        note = {"id": note_id, "anchor": anchor, "revisions": []}
        data["notes"].append(note)
    else:
        head = note["revisions"][-1]
        _check(expected_note_revision is None or expected_note_revision == head["revision"], "review_revision_conflict")
        if step_position is not None:
            _check(note["anchor"].get("step_position") == step_position, "review_anchor_immutable")
        _check(not withdraw or head["state"] != "withdrawn", "review_already_withdrawn")
    revisions = note["revisions"]
    revision: dict[str, Any] = {"revision": len(revisions) + 1,
        "parent_sha256": _digest(revisions[-1]) if revisions else None,
        "state": "withdrawn" if withdraw else "current", "reviewer": reviewer, "timestamp": timestamp}
    if withdraw:
        _check(body is None and not tags)
    else:
        revision.update(body=body, tags=list(tags))
    revisions.append(revision)
    return validate_review_notes(run, _derived_notes(data, current))


def _window(items: Sequence[Any], offset: int, limit: int) -> tuple[list[Any], dict[str, Any]]:
    _check(type(offset) is int and offset >= 0 and type(limit) is int and 1 <= limit <= MAX_WINDOW, "invalid_review_window")
    start = min(offset, len(items))
    rows = list(items[start:start + limit])
    return rows, {"offset": start, "limit": limit, "returned": len(rows), "total": len(items), "has_more": start + len(rows) < len(items)}


def build_review_notes(
    run: Trajectory, notes: ReviewNotes | Mapping[str, Any] | None = None, *, offset: int = 0, limit: int = 100,
    include_withdrawn: bool = False, selected_position: int | None = None,
    history_note_id: str | None = None, history_offset: int = 0,
) -> dict[str, Any]:
    """Bound current heads and history independently, retaining global counts."""
    _check(type(include_withdrawn) is bool)
    _check(selected_position is None or type(selected_position) is int and 0 <= selected_position < len(run.steps), "invalid_review_anchor")
    if notes is None:
        _check(history_note_id is None, "review_note_missing")
        rows, window = _window([], offset, limit)
        history_rows, history_window = _window([], history_offset, limit)
        return {"schema_version": 1, "scope": {"snapshot_sha256": None, "step_count": len(run.steps),
            "review_id": None, "document_sha256": None, "document_revision": 0,
            "total_notes": 0, "current_notes": 0, "withdrawn_notes": 0, "total_revisions": 0,
            "history_retained": True, "reviewer_identity": "local_assertion"},
            "rows": rows, "window": window,
            "history": {"note_id": None, "rows": history_rows, "window": history_window},
            "limitations": ["No review sidecar is attached."]}
    current = validate_review_notes(run, notes)
    data = current.to_dict()
    active = sum(note["revisions"][-1]["state"] == "current" for note in data["notes"])
    candidates = [note for note in data["notes"] if (include_withdrawn or note["revisions"][-1]["state"] == "current")
        and (selected_position is None or note["anchor"].get("step_position") == selected_position)]
    candidates.sort(key=lambda note: (note["anchor"].get("step_position", -1), note["id"]))
    page, window = _window(candidates, offset, limit)
    rows = [{"id": note["id"], "anchor": note["anchor"], **_plain(note["revisions"][-1]),
             "revision_sha256": _digest(note["revisions"][-1]), "history_count": len(note["revisions"])} for note in page]
    history = []
    if history_note_id is not None:
        _check(_id(history_note_id))
        selected = next((note for note in data["notes"] if note["id"] == history_note_id), None)
        _check(selected is not None, "review_note_missing")
        assert selected is not None
        history = [{**_plain(revision), "revision_sha256": _digest(revision)} for revision in selected["revisions"]]
    history_rows, history_window = _window(history, history_offset, limit)
    return {"schema_version": 1, "scope": {**data["source"], "review_id": data["review_id"],
        "document_sha256": current.sha256, "document_revision": current.revision,
        "total_notes": len(data["notes"]), "current_notes": active, "withdrawn_notes": len(data["notes"]) - active,
        "total_revisions": current.revision, "history_retained": True, "reviewer_identity": "local_assertion"},
        "rows": rows, "window": window,
        "history": {"note_id": history_note_id, "rows": history_rows, "window": history_window},
        "limitations": ["Reviewer aliases and timestamps are local assertions, not authenticated identity.",
            "Withdrawal retains previous revision text; it is not erasure.",
            "Review notes do not change recorded labels, task ownership, measurements or outcomes."]}


def read_review_notes_file(source: str | PathLike[str]) -> Mapping[str, Any]:
    """Read one explicitly selected bounded JSON sidecar, never its references."""
    from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes

    try:
        value = _decode_pricing_json(_load_local_bytes(source, max_bytes=MAX_BYTES))
    except PricingTermsError:
        raise ReviewNotesError("review_file_unavailable") from None
    _check(isinstance(value, dict))
    checked = ReviewNotes(value)
    path = Path(source).expanduser()
    sources = tuple(dict.fromkeys((str(path.absolute()), str(path.resolve()))))
    return _ReadReviewNotes(checked.document, sources)


def review_notes_schema() -> dict[str, Any]:
    """Return independent installed input schema JSON."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath(
        "schemas", "review", "review_notes.schema.json").read_text(encoding="utf-8")))
