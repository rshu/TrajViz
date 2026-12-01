"""Explicit text-only derivatives for local review before sharing.

The derivative omits all unselected fields. Credential masking recognizes
common text patterns; users still review the selected text before sharing.
No path, URL, capture, tool output or model is opened or executed.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
import re
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from ._redact import redact
from .errors import TrajVizError
from .insight.review_notes import ReviewNotesError, review_snapshot_sha256

if TYPE_CHECKING:
    from .api import Trajectory

TYPE = "agent-trajviz-review-extract"
MAX_FIELDS = 250
MAX_FIELD_CHARACTERS = 50_000
MAX_OUTPUT_FIELD_CHARACTERS = 100_000
MAX_TOTAL_CHARACTERS = 250_000
MAX_JSON_BYTES = 2_097_152
MAX_PARTS_PER_STEP = 10_000
MAX_WINDOW = 100
MAX_COORDINATE = 2**53 - 1
_SURROGATE = re.compile(r"[\ud800-\udfff]")


class ReviewExtractError(TrajVizError, ValueError):
    """Fixed-safe failures without selected content or source locators."""

    def __init__(self, code: str = "invalid_review_extract_selection") -> None:
        self.code = code
        super().__init__("The selected text could not be prepared as a review extract.")


class ExtractField(TypedDict):
    step_position: int
    part_index: int
    role: Literal["user", "assistant"]
    text_characters: int


class ExtractExcerpt(TypedDict):
    step_position: int
    part_index: int
    role: Literal["user", "assistant"]
    text: str


def _check(condition: bool, code: str = "invalid_review_extract_selection") -> None:
    if not condition:
        raise ReviewExtractError(code)


def _restricted(owner: Mapping[str, Any]) -> bool:
    flags = ("hidden", "redacted", "encrypted", "inherited", "is_copied_context", "synthetic",
             "derived_from_text_preview")
    # Malformed nonboolean visibility flags are not permission to share.
    if any(key in owner and owner[key] is not False and owner[key] is not None for key in flags):
        return True
    return any(key in owner and owner[key] is not None and owner[key] not in ("recorded", "visible", "public")
               for key in ("observability", "visibility"))


def _owners(value: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    return (value, *(owner for key in ("metadata", "_atif")
                     if isinstance(owner := value.get(key), Mapping)))


def _step_parts(run: Trajectory, position: int) -> tuple[Mapping[str, Any], list[Any]]:
    _check(type(position) is int and 0 <= position <= MAX_COORDINATE and position < len(run.steps))
    step = run.steps[position]
    _check(isinstance(step, Mapping), "invalid_review_extract_snapshot")
    parts = step.get("parts")
    if not isinstance(parts, list):
        return step, []
    _check(len(parts) <= MAX_PARTS_PER_STEP, "review_extract_limit")
    return step, parts


def _eligible_text(step: Mapping[str, Any], part: Any) -> str | None:
    if step.get("role") not in ("user", "assistant") or step.get("is_compaction_checkpoint"):
        return None
    if not isinstance(part, Mapping) or part.get("type") != "text":
        return None
    if any(_restricted(owner) for value in (step, part) for owner in _owners(value)):
        return None
    text = part.get("text")
    if not isinstance(text, str) or len(text) > MAX_FIELD_CHARACTERS:
        return None
    if _SURROGATE.search(text):
        return None
    return text


@dataclass(frozen=True, init=False)
class ReviewExtract:
    """Immutable prepared bytes; creation goes through explicit field selection."""

    selection: tuple[tuple[int, int], ...]
    source_snapshot_sha256: str = field(repr=False)
    _payload: bytes = field(repr=False)
    _text_characters: int = field(repr=False)
    _redaction_count: int = field(repr=False)

    def __init__(self) -> None:
        raise ReviewExtractError("prepare_review_extract_required")

    def to_json_bytes(self) -> bytes:
        """Return only the closed, already-masked text derivative."""
        return self._payload

    def preview(self) -> dict[str, Any]:
        """Return body-free counts; masking is heuristic and review is required."""
        return {
            "schema_version": 1, "excerpt_count": len(self.selection),
            "text_characters": self._text_characters, "redaction_count": self._redaction_count,
            "byte_size": len(self._payload), "sha256": hashlib.sha256(self._payload).hexdigest(),
            "credential_masking": "deterministic_heuristics", "review_required": True,
        }


def review_extract_fields(
    run: Trajectory, step_position: int, *, offset: int = 0, limit: int = 20,
) -> dict[str, Any]:
    """List selectable coordinates and lengths for one row, never its text."""
    _check(type(offset) is int and 0 <= offset <= MAX_COORDINATE
           and type(limit) is int and 1 <= limit <= MAX_WINDOW)
    step, parts = _step_parts(run, step_position)
    fields: list[ExtractField] = []
    for part_index, part in enumerate(parts):
        text = _eligible_text(step, part)
        if text is not None:
            role: Literal["user", "assistant"] = "user" if step["role"] == "user" else "assistant"
            fields.append({"step_position": step_position, "part_index": part_index,
                           "role": role, "text_characters": len(text)})
    rows = fields[offset:offset + limit]
    return {"schema_version": 1, "step_position": step_position, "fields": rows,
            "window": {"offset": offset, "limit": limit, "returned": len(rows),
                       "total": len(fields), "has_more": offset + len(rows) < len(fields)}}


def prepare_review_extract(
    run: Trajectory, *, fields: Iterable[tuple[int, int]],
) -> ReviewExtract:
    """Prepare complete explicitly selected text parts with credential masking.

    Positions identify the loaded canonical rows, independently of legacy step
    indexes. Empty selection exports an empty derivative. No field is clipped.
    """
    _check(not isinstance(fields, (str, bytes, bytearray, Mapping)))
    selected: set[tuple[int, int]] = set()
    try:
        for pair in fields:
            _check(len(selected) < MAX_FIELDS, "review_extract_limit")
            _check(type(pair) is tuple and len(pair) == 2
                   and all(type(value) is int and 0 <= value <= MAX_COORDINATE for value in pair))
            _check(pair not in selected, "duplicate_review_extract_field")
            selected.add(pair)
    except ReviewExtractError:
        raise
    except Exception:
        raise ReviewExtractError from None
    selection = tuple(sorted(selected))
    excerpts: list[ExtractExcerpt] = []
    source_characters = text_characters = redactions = 0
    for position, part_index in selection:
        step, parts = _step_parts(run, position)
        _check(part_index < len(parts), "review_extract_field_not_eligible")
        text = _eligible_text(step, parts[part_index])
        _check(text is not None, "review_extract_field_not_eligible")
        assert text is not None
        source_characters += len(text)
        _check(source_characters <= MAX_TOTAL_CHARACTERS, "review_extract_limit")
        masked, count = redact(text)
        text_characters += len(masked)
        _check(len(masked) <= MAX_OUTPUT_FIELD_CHARACTERS and text_characters <= MAX_TOTAL_CHARACTERS,
               "review_extract_limit")
        redactions += count
        excerpts.append({"step_position": position, "part_index": part_index,
                         "role": "user" if step["role"] == "user" else "assistant", "text": masked})
    payload = json.dumps({"type": TYPE, "schema_version": 1, "excerpts": excerpts},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    _check(len(payload) <= MAX_JSON_BYTES, "review_extract_limit")
    try:
        snapshot = review_snapshot_sha256(run)
    except (ReviewNotesError, TypeError, ValueError, OverflowError, RecursionError):
        raise ReviewExtractError("invalid_review_extract_snapshot") from None
    result = object.__new__(ReviewExtract)
    object.__setattr__(result, "selection", selection)
    object.__setattr__(result, "source_snapshot_sha256", snapshot)
    object.__setattr__(result, "_payload", payload)
    object.__setattr__(result, "_text_characters", text_characters)
    object.__setattr__(result, "_redaction_count", redactions)
    return result


def review_extract_schema() -> dict[str, Any]:
    """Return the bundled closed schema for shareable derivative bytes."""
    resource = files("agent_trajviz").joinpath("schemas", "review", "review_extract.schema.json")
    return json.loads(resource.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
