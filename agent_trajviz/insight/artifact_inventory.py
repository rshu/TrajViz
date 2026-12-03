"""Inert media and file declarations in an already-loaded recording.

This inventory never opens a locator, decodes an inline payload, or inspects a
tool output for possible media. A declaration does not establish that bytes
exist, were supplied to a model, or match a file selected for local preview.
"""
from __future__ import annotations

import hashlib
import json
import math
import weakref
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from itertools import islice
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .._json_contracts import SnapshotDigest

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_STEPS = 100_000
MAX_PARTS = 200_000
MAX_CONTENT_ITEMS = 200_000
MAX_REFERENCES = 200_000
MAX_PAGE = 100
MAX_LOCATOR = 4096
MAX_MIME = 512
# The whole recording is hashed within this budget before any part is indexed.
# The nesting limit is the one SnapshotDigest itself fixes.
MAX_SNAPSHOT_NODES = 8_000_000
MAX_SNAPSHOT_BYTES = 268_435_456
MAX_SNAPSHOT_DEPTH = 64
_KINDS = ("image", "audio", "video", "file")
# An attached document (for example a Claude Code PDF block) is a file, as
# task and Workflow-role detection already treat it.
_KIND_ALIASES = {"document": "file"}
_OBSERVABILITY = ("recorded", "redacted", "hidden", "unknown")
_DETAILS = ("declared_reference", "presence_only", "not_retained")
_LIMITATIONS = (
    "Only recognized normalized media and file declarations are indexed; other source content may contain additional references.",
    "Declared paths, URLs and MIME types are recorded assertions. No referenced resource is opened or verified.",
    "Inline media payloads and hidden or redacted declarations are not copied into this inventory.",
    "A selected local preview is separate from the recorded reference and does not prove model perception or task outcomes.",
)


class ArtifactInventoryError(ValueError):
    """A fixed-safe option, snapshot-budget or index-ownership failure."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Artifact references could not be inspected.")


@dataclass(frozen=True)
class ArtifactInventoryIndex:
    """Owned immutable inventory; projections return independent JSON data."""

    owner_ref: Any
    scope: Mapping[str, Any]
    coverage: Mapping[str, Any]
    rows: tuple[Mapping[str, Any], ...]
    row_by_id: Mapping[str, Mapping[str, Any]]


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def artifact_snapshot_sha256(run: Trajectory) -> str:
    """Hash canonical recorded rows, excluding local source-path authority."""
    digest = SnapshotDigest(max_bytes=MAX_SNAPSHOT_BYTES, max_nodes=MAX_SNAPSHOT_NODES, error_type=ArtifactInventoryError)
    digest.add(["trajviz_artifact_inventory_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in run.steps:
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _identity(value: Any) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= 4096 else None


def _coordinate(value: Any) -> int | None:
    return value if type(value) is int and 0 <= value <= 2**53 - 1 else None


def _pointer(value: Any) -> str | None:
    if not isinstance(value, str) or len(value) > 4096 or value and not value.startswith("/"):
        return None
    if any(char == "~" and (i + 1 >= len(value) or value[i + 1] not in "01") for i, char in enumerate(value)):
        return None
    return value


def _source_ref(step: Mapping[str, Any], position: int, part_index: int, indices: Counter[int],
                *, format_id: str, pointer: str | None = None, call_id: str | None = None) -> dict[str, Any]:
    index = _coordinate(step.get("index"))
    ref: dict[str, Any] = {
        "step_position": position,
        "workflow_index": index if index is not None and indices[index] == 1 else None,
        "session_id": _identity(step.get("session_id")),
        "thread_id": _identity(step.get("thread_id")) or _identity(step.get("agent")) or _identity(step.get("session_id")) or "main",
        "message_id": _identity(step.get("message_id")) or _identity(step.get("id")),
        "raw_index": _coordinate(step.get("raw_index")),
        "part_index": part_index,
        "tool_call_index": None,
        "call_id": call_id,
        "member_id": None,
    }
    # A physical member is retained only when the row's supplied evidence has
    # one unambiguous member. No path or source-report field grants authority.
    members: set[str] = set()
    for entry in islice(_mapping(step.get("field_evidence")).values(), 64):
        refs = _mapping(entry).get("source_refs")
        if isinstance(refs, (list, tuple)):
            for item in refs[:256]:
                member = _identity(_mapping(item).get("member_id"))
                if member:
                    members.add(member)
    if len(members) == 1:
        ref["member_id"] = next(iter(members))
    if format_id == "atif":
        native = _mapping(step.get("_atif"))
        ref["trajectory_id"] = _identity(native.get("trajectory_id"))
        if pointer is not None:
            ref["json_pointer"] = pointer
    return ref


def _observability(part: Mapping[str, Any], parent: Mapping[str, Any]) -> str:
    owners = (part, _mapping(part.get("metadata")), parent, _mapping(parent.get("metadata")))
    if any(owner.get("redacted") is True or owner.get("observability") == "redacted" for owner in owners):
        return "redacted"
    if any(owner.get("hidden") is True or owner.get("encrypted") is True
           or owner.get("observability") == "hidden" for owner in owners):
        return "hidden"
    if any(owner.get("observability") == "unknown" for owner in owners):
        return "unknown"
    return "recorded"


def _first_text(*values: Any) -> str | None:
    return next((value for value in values if isinstance(value, str) and value), None)


def _clip(value: str | None, maximum: int, key: str, truncated: dict[str, int]) -> str | None:
    if value is not None and len(value) > maximum:
        truncated[key] = len(value) - maximum
        return value[:maximum]
    return value


def _declarations(part: Mapping[str, Any], *, basis: str) -> tuple[str | None, str | None, int | float | None, bool]:
    """Return the declared MIME, locator and duration, and whether the payload is inline."""
    if basis == "codex_presence":
        return None, None, None, False
    if basis == "pi_image_marker":
        return _first_text(_mapping(_mapping(part.get("metadata")).get("pi_image")).get("mimeType")), None, None, False
    source = _mapping(part.get("source"))
    if basis == "claude_content":
        # A native content block declares its type and any URL on its source.
        # Base64, text and content sources hold the payload inline.
        return (_first_text(source.get("media_type")), _first_text(source.get("url")), None,
                "data" in source or "content" in source)
    if basis in {"atif_content", "atif_observation"}:
        mime = _first_text(source.get("media_type"))
        locator = _first_text(source.get("path"))
        duration = source.get("duration_sec")
    else:
        # OpenCode 2.x typed attachments keep their declaration under ``data``.
        data = _mapping(part.get("data")) if basis == "opencode_file" else {}
        mime = _first_text(part.get("mime"), part.get("mime_type"), part.get("media_type"), source.get("media_type"),
                           data.get("mime"))
        locator = _first_text(part.get("url"), part.get("path"), source.get("path"), part.get("filename"),
                              data.get("url"), data.get("path"), data.get("filename"))
        duration = part.get("duration_sec", source.get("duration_sec"))
    try:
        duration = duration if isinstance(duration, (int, float)) and not isinstance(duration, bool) and duration >= 0 and math.isfinite(duration) else None
    except OverflowError:
        duration = None
    return mime, locator, duration, False


def _row(snapshot: str, step: Mapping[str, Any], position: int, part_index: int, part: Mapping[str, Any],
         *, parent: Mapping[str, Any], kind: str, basis: str, indices: Counter[int], format_id: str,
         content_index: int | None = None, pointer: str | None = None, call_id: str | None = None,
         base_ref: dict[str, Any] | None = None) -> dict[str, Any]:
    observability = _observability(part, parent)
    mime, locator, duration, inline = _declarations(part, basis=basis)
    reasons = ["referenced_bytes_not_selected"]
    detail = "declared_reference" if locator is not None else "presence_only"
    if inline or locator is not None and locator.lstrip().lower().startswith("data:"):
        locator = None
        detail = "not_retained"
        reasons.append("inline_payload_not_retained")
    if observability in {"hidden", "redacted"}:
        mime, locator, duration = None, None, None
        detail = "not_retained"
        reasons = ["source_" + observability]
    elif observability == "unknown":
        reasons.append("source_observability_unknown")
    elif detail == "presence_only":
        reasons.append("normalized_presence_only")
    truncated: dict[str, int] = {}
    mime = _clip(mime, MAX_MIME, "declared_mime", truncated)
    locator = _clip(locator, MAX_LOCATOR, "declared_locator", truncated)
    if truncated:
        reasons.append("declaration_preview_limited")
    ref = dict(base_ref) if base_ref is not None else _source_ref(step, position, part_index, indices, format_id=format_id)
    ref.update(part_index=part_index, call_id=call_id)
    if format_id == "atif" and pointer is not None:
        ref["json_pointer"] = pointer
    anchor = [snapshot, position, part_index, content_index, basis, pointer]
    identity = hashlib.sha256(json.dumps(anchor, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    return {
        "id": "artifact:" + identity[:32], "kind": kind, "source_ref": ref, "source_ref_basis": basis,
        "content_index": content_index, "observability": observability, "reference_detail": detail,
        "availability": observability if observability in {"redacted", "hidden", "unknown"} else "reference_only",
        "declared_mime": mime, "declared_locator": locator, "declared_duration_s": duration,
        "recorded_hash": None, "truncated_fields": truncated, "reason_codes": reasons,
    }


def build_artifact_inventory_index(run: Trajectory) -> ArtifactInventoryIndex:
    """Index recognized normalized declarations without inspecting any bytes."""
    snapshot = artifact_snapshot_sha256(run)
    steps = run.steps
    indices: Counter[int] = Counter(step["index"] for step in steps if type(step.get("index")) is int)
    total_parts = sum(len(step["parts"]) for step in steps if isinstance(step.get("parts"), list))
    rows: list[dict[str, Any]] = []
    indexed_steps = indexed_parts = content_items = 0
    content_limited = False
    complete = True
    for position, step in enumerate(steps):
        if position >= MAX_STEPS or indexed_parts >= MAX_PARTS or len(rows) >= MAX_REFERENCES:
            complete = False
            break
        indexed_steps += 1
        parts = step.get("parts")
        if not isinstance(parts, list):
            continue
        base_ref = _source_ref(step, position, 0, indices, format_id=run.format)
        for part_index, raw_part in enumerate(parts):
            if indexed_parts >= MAX_PARTS or len(rows) >= MAX_REFERENCES:
                complete = False
                break
            indexed_parts += 1
            if not isinstance(raw_part, Mapping):
                continue
            part: Mapping[str, Any] = raw_part
            kind = part.get("type")
            kind = _KIND_ALIASES.get(kind, kind) if isinstance(kind, str) else kind
            basis = "canonical_part"
            pointer = None
            if run.format == "pi" and kind == "text" and isinstance(_mapping(part.get("metadata")).get("pi_image"), Mapping):
                kind, basis = "image", "pi_image_marker"
            elif run.format == "codex" and kind in _KINDS:
                basis = "codex_presence"
            elif run.format == "atif" and kind in _KINDS:
                basis = "atif_content"
                pointer = _pointer(part.get("_atif_pointer"))
            elif run.format == "opencode" and kind in _KINDS and isinstance(part.get("raw"), Mapping):
                part = _mapping(part["raw"])
                basis = "opencode_file"
            elif run.format == "claude_code" and kind in _KINDS and isinstance(part.get("raw"), Mapping):
                part = _mapping(part["raw"])
                basis = "claude_content"
            if kind in _KINDS:
                rows.append(_row(snapshot, step, position, part_index, part, parent=raw_part, kind=kind, basis=basis,
                                 indices=indices, format_id=run.format, pointer=pointer, base_ref=base_ref))
            # Only ATIF's typed observation array is a supported nested source.
            # The tool's flattened output and duplicate observation metadata
            # are deliberately not traversed.
            if run.format != "atif" or kind != "observation" or not isinstance(part.get("content"), list):
                continue
            native = _mapping(part.get("_atif"))
            result_pointer = _pointer(native.get("json_pointer"))
            for content_index, item in enumerate(part["content"]):
                if content_items >= MAX_CONTENT_ITEMS or len(rows) >= MAX_REFERENCES:
                    content_limited = True
                    complete = False
                    break
                content_items += 1
                child = _mapping(item)
                if child.get("type") not in _KINDS:
                    continue
                pointer = _pointer(f"{result_pointer}/content/{content_index}") if result_pointer is not None else None
                rows.append(_row(snapshot, step, position, part_index, child, parent=part, kind=child["type"],
                                 basis="atif_observation", indices=indices, format_id=run.format,
                                 content_index=content_index, pointer=pointer,
                                 call_id=_identity(native.get("source_call_id")), base_ref=base_ref))
    scope = {
        "snapshot_sha256": snapshot, "format": run.format, "total_source_steps": len(steps),
        "indexed_steps": indexed_steps, "total_source_parts": total_parts, "indexed_parts": indexed_parts,
        "indexed_content_items": content_items, "total_references": len(rows), "index_complete": complete,
        "capture_complete": None, "adapter_coverage": "recognized_normalized_parts_only",
    }
    coverage = {
        "by_kind": {key: sum(row["kind"] == key for row in rows) for key in _KINDS},
        "by_observability": {key: sum(row["observability"] == key for row in rows) for key in _OBSERVABILITY},
        "by_reference_detail": {key: sum(row["reference_detail"] == key for row in rows) for key in _DETAILS},
        "steps_with_references": len({row["source_ref"]["step_position"] for row in rows}),
        "fields_truncated": sum(len(row["truncated_fields"]) for row in rows),
        "unindexed_steps": len(steps) - indexed_steps, "unindexed_parts": total_parts - indexed_parts,
        "content_items_limited": content_limited,
    }
    frozen_rows = tuple(_freeze(row) for row in rows)
    return ArtifactInventoryIndex(weakref.ref(run), _freeze(scope), _freeze(coverage), frozen_rows,
                                  MappingProxyType({str(row["id"]): row for row in frozen_rows}))


def build_artifact_inventory(
    run: Trajectory, *, step_position: int | None = None, reference_id: str | None = None,
    offset: int = 0, limit: int = 100, index: ArtifactInventoryIndex | None = None,
) -> dict[str, Any]:
    """Page source-order declarations and optionally look up one exact ID.

    Scope and coverage always describe the complete retained index. Lookup is
    independent of the selected-step/page filter. An incomplete index cannot
    establish that an unrecognized ID is absent from the recording.
    """
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_PAGE:
        raise ArtifactInventoryError("invalid_window")
    if step_position is not None and (type(step_position) is not int or not 0 <= step_position < len(run.steps)):
        raise ArtifactInventoryError("invalid_position")
    if reference_id is not None and (not isinstance(reference_id, str) or not reference_id or len(reference_id) > 128):
        raise ArtifactInventoryError("invalid_reference_id")
    if index is None:
        index = build_artifact_inventory_index(run)
    elif not isinstance(index, ArtifactInventoryIndex) or index.owner_ref() is not run:
        raise ArtifactInventoryError("index_source_mismatch")
    matching = index.rows if step_position is None else tuple(
        row for row in index.rows if row["source_ref"]["step_position"] == step_position)
    page = matching[offset:offset + limit]
    selected = index.row_by_id.get(reference_id) if reference_id is not None else None
    lookup = "not_requested" if reference_id is None else "found" if selected is not None else (
        "not_found" if index.scope["index_complete"] else "unknown_due_to_index_limit")
    stop = offset + len(page)
    return {
        "schema_version": 1, "scope": _plain(index.scope), "coverage": _plain(index.coverage),
        "rows": [_plain(row) for row in page], "selected": _plain(selected),
        "lookup": {"reference_id": reference_id, "status": lookup},
        "window": {"step_position": step_position, "offset": offset, "limit": limit, "returned": len(page),
                   "total": len(matching), "has_more": stop < len(matching),
                   "next_offset": stop if stop < len(matching) else None},
        "limits": {"max_steps": MAX_STEPS, "max_parts": MAX_PARTS, "max_content_items": MAX_CONTENT_ITEMS,
                   "max_references": MAX_REFERENCES, "max_page": MAX_PAGE,
                   "max_locator_characters": MAX_LOCATOR, "max_mime_characters": MAX_MIME},
        "limitations": list(_LIMITATIONS),
    }
