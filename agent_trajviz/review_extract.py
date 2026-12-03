"""Explicit text-only derivatives for local review before sharing.

The derivative omits all unselected fields. Credential masking recognizes
common text patterns; users still review the selected text before sharing.
No path, URL, capture, tool output or model is opened or executed.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
import hashlib
from importlib.resources import files
import json
import re
from typing import TYPE_CHECKING, Any, Literal, TypedDict, cast

from ._redact import redact
from .errors import TrajVizError
from .insight.review_notes import ReviewNotesError, review_snapshot_sha256
from .insight.workflow_role import workflow_role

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
ExcerptRole = Literal["user", "assistant", "task"]


class ReviewExtractError(TrajVizError, ValueError):
    """Fixed-safe failures without selected content or source locators."""

    def __init__(self, code: str = "invalid_review_extract_selection") -> None:
        self.code = code
        super().__init__("The selected text could not be prepared as a review extract.")


class ExtractField(TypedDict):
    step_position: int
    part_index: int
    role: ExcerptRole
    text_characters: int


class ExtractExcerpt(TypedDict):
    step_position: int
    part_index: int
    role: ExcerptRole
    text: str


def _check(condition: bool, code: str = "invalid_review_extract_selection") -> None:
    if not condition:
        raise ReviewExtractError(code)


def _restricted(owner: Mapping[str, Any]) -> bool:
    flags = ("hidden", "redacted", "encrypted", "inherited", "is_copied_context", "synthetic",
             "derived_from_text_preview", "is_compaction_checkpoint")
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


def _excerpt_role(step: Mapping[str, Any]) -> ExcerptRole | None:
    # Roles match Workflow, so a recipient can tell who wrote the text: a user
    # message in a sub-agent thread is the prompt its parent agent or a harness
    # sent (Task). User messages Workflow shows as compaction or system are withheld.
    role = step.get("role")
    if role == "assistant":
        return "assistant"
    if role != "user":
        return None
    kind = workflow_role(cast("dict[str, Any]", step))
    if kind == "task":
        return "task"
    return "user" if kind == "user" else None


def _candidate_text(step: Mapping[str, Any], part: Any) -> str | None:
    """Return a visible text part's text before the size and Unicode checks."""
    # Callers check the step's _excerpt_role first, once per step.
    if not isinstance(part, Mapping) or part.get("type") != "text":
        return None
    if any(_restricted(owner) for value in (step, part) for owner in _owners(value)):
        return None
    text = part.get("text")
    return text if isinstance(text, str) else None


def _shareable(text: str) -> bool:
    return len(text) <= MAX_FIELD_CHARACTERS and not _SURROGATE.search(text)


def _eligible_text(step: Mapping[str, Any], part: Any) -> str | None:
    text = _candidate_text(step, part)
    return text if text is not None and _shareable(text) else None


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
        return _preview(self._payload, len(self.selection), self._text_characters, self._redaction_count)


def _preview(payload: bytes, count: int, text_characters: int, redactions: int) -> dict[str, Any]:
    return {
        "schema_version": 1, "excerpt_count": count,
        "text_characters": text_characters, "redaction_count": redactions,
        "byte_size": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
        "credential_masking": "deterministic_heuristics", "review_required": True,
    }


def review_extract_fields(
    run: Trajectory, step_position: int, *, offset: int = 0, limit: int = 20,
) -> dict[str, Any]:
    """List selectable coordinates and lengths for one row, never its text.

    Only ``parts`` of type ``"text"`` on user and assistant steps are offered;
    text recorded only as a step's ``text_preview`` is not. Roles match
    Workflow: a user message in a sub-agent thread is listed as ``"task"``, and
    user messages Workflow shows as compaction or system are not offered.
    ``over_limit`` counts visible text parts left out because they are longer
    than ``MAX_FIELD_CHARACTERS``. Text withheld for any other reason, such as
    hidden text, is never counted.
    """
    _check(type(offset) is int and 0 <= offset <= MAX_COORDINATE
           and type(limit) is int and 1 <= limit <= MAX_WINDOW)
    step, parts = _step_parts(run, step_position)
    fields: list[ExtractField] = []
    over_limit = 0
    role = _excerpt_role(step)
    if role is not None:
        for part_index, part in enumerate(parts):
            text = _candidate_text(step, part)
            if text is None:
                continue
            if len(text) > MAX_FIELD_CHARACTERS:
                over_limit += 1
            elif _shareable(text):
                fields.append({"step_position": step_position, "part_index": part_index,
                               "role": role, "text_characters": len(text)})
    rows = fields[offset:offset + limit]
    return {"schema_version": 1, "step_position": step_position, "fields": rows,
            "window": {"offset": offset, "limit": limit, "returned": len(rows),
                       "total": len(fields), "has_more": offset + len(rows) < len(fields)},
            "over_limit": over_limit}


def _selection(fields: Iterable[tuple[int, int]]) -> tuple[tuple[int, int], ...]:
    """Validate at most ``MAX_FIELDS`` distinct coordinates and sort them."""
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
    return tuple(sorted(selected))


def _selected_texts(
    run: Trajectory, selection: tuple[tuple[int, int], ...],
) -> Iterator[tuple[int, int, ExcerptRole, str]]:
    """Yield each selected field's role and recorded text, rejecting any not offered."""
    # Classifying a step reads all of its parts, so do it once per step.
    roles: dict[int, ExcerptRole | None] = {}
    for position, part_index in selection:
        step, parts = _step_parts(run, position)
        if position not in roles:
            roles[position] = _excerpt_role(step)
        role = roles[position]
        _check(role is not None and part_index < len(parts), "review_extract_field_not_eligible")
        assert role is not None
        text = _eligible_text(step, parts[part_index])
        _check(text is not None, "review_extract_field_not_eligible")
        assert text is not None
        yield position, part_index, role, text


def _selected_characters(run: Trajectory, fields: Iterable[tuple[int, int]]) -> int:
    """Count the recorded characters prepare_review_extract first checks, before masking.

    Raises ``ReviewExtractError`` with the code preparation would raise. The
    work is proportional to the selection, never to the whole run.
    """
    return sum(len(text) for *_, text in _selected_texts(run, _selection(fields)))


def _prepare_payload(run: Trajectory, selection: tuple[tuple[int, int], ...]) -> tuple[bytes, int, int]:
    excerpts: list[ExtractExcerpt] = []
    source_characters = text_characters = redactions = 0
    for position, part_index, role, text in _selected_texts(run, selection):
        source_characters += len(text)
        _check(source_characters <= MAX_TOTAL_CHARACTERS, "review_extract_limit")
        masked, count = redact(text)
        text_characters += len(masked)
        _check(len(masked) <= MAX_OUTPUT_FIELD_CHARACTERS and text_characters <= MAX_TOTAL_CHARACTERS,
               "review_extract_limit")
        redactions += count
        excerpts.append({"step_position": position, "part_index": part_index, "role": role, "text": masked})
    payload = json.dumps({"type": TYPE, "schema_version": 1, "excerpts": excerpts},
                         ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    _check(len(payload) <= MAX_JSON_BYTES, "review_extract_limit")
    return payload, text_characters, redactions


def _prepare_review_extract_preview(
    run: Trajectory, *, fields: Iterable[tuple[int, int]],
) -> tuple[bytes, dict[str, Any]]:
    """Prepare shareable bytes before rendering, without publishing a source pin."""
    selection = _selection(fields)
    payload, text_characters, redactions = _prepare_payload(run, selection)
    return payload, _preview(payload, len(selection), text_characters, redactions)


def prepare_review_extract(
    run: Trajectory, *, fields: Iterable[tuple[int, int]],
) -> ReviewExtract:
    """Prepare complete explicitly selected text parts with credential masking.

    Positions identify the loaded canonical rows, independently of legacy step
    indexes. Empty selection exports an empty derivative. Each excerpt keeps
    the role :func:`review_extract_fields` lists for it. The source snapshot is
    pinned at preparation time and kept outside the shareable bytes.
    """
    selection = _selection(fields)
    payload, text_characters, redactions = _prepare_payload(run, selection)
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
