"""Measure exact visible content presence along explicit request predecessors."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from itertools import islice
from typing import TYPE_CHECKING, Any

from .native_evidence import is_copied_context
from .prompt_components import _hash
from .prompt_construction import _is_compaction, _matching_child_checkpoint
from .request_capture import _context, _plain

if TYPE_CHECKING:
    from ..api import Trajectory
    from .request_capture import RequestCapture

_FIELDS = ("system", "tools", "messages")
_MAX_HISTORY = 200
_MAX_COMPONENTS = 200
_MAX_CHECKPOINTS = 40
# Readers that turn every native compaction record they read into a
# checkpoint step, a compaction part or a summary turn. CodeArts uses the
# OpenCode reader. Tool-output pruning is checked separately.
_MAPPED_COMPACTION_FORMATS = frozenset({"codearts", "icode", "opencode", "otlp", "pi"})


def _request_ref(record: Mapping[str, Any]) -> dict:
    return {"request_id": record["request_id"], "step_position": record["canonical_position"]}


def _recorded_components(record: Mapping[str, Any], field: str) -> tuple:
    value = record["body"].get(field)
    # The profile freezes arrays as tuples. A recorded empty string has no
    # text components, while a missing field is handled by availability.
    return value if isinstance(value, tuple) else (value,) if isinstance(value, str) and value else ()


def _components_by_request(capture: RequestCapture, history: list[Mapping[str, Any]]) -> dict:
    indexes = {}
    for record in history:
        identifier = record["request_id"]
        indexes[identifier] = {
            field: Counter(_hash(_plain(value)) for value in _recorded_components(record, field))
            if capture.availability[identifier][field] == "recorded" else None
            for field in _FIELDS
        }
    return indexes


def _presence(history: list[Mapping[str, Any]], indexes: dict, selected: Mapping[str, Any]) -> tuple[list[dict], int]:
    recorded = {field: values for field, values in indexes[selected["request_id"]].items() if values is not None}
    # Share the row cap so many values in one field cannot crowd out another.
    # A field below its equal share keeps every value and passes the unused
    # rows on. Rounding gives spare rows to larger fields, messages first on a tie.
    shares, remaining = {}, _MAX_COMPONENTS
    for count, field in enumerate(sorted(recorded, key=lambda name: len(recorded[name]))):
        shares[field] = min(len(recorded[field]), remaining // (len(recorded) - count))
        remaining -= shares[field]
    rows = []
    for field, current in recorded.items():
        # Each hash represents one exact value, regardless of multiplicity.
        # It cannot prove that two identical copies are the same instance.
        positions = {}
        for offset, value in enumerate(_recorded_components(selected, field)):
            positions.setdefault(_hash(_plain(value)), offset)
        for fingerprint, copies in islice(current.items(), shares[field]):
            present, absent, unknown, consecutive = [], 0, 0, 0
            suffix = True
            for record in history:
                field_index = indexes[record["request_id"]][field]
                if field_index is None:
                    unknown += 1
                    suffix = False
                elif field_index[fingerprint]:
                    present.append(record)
                    consecutive += int(suffix)
                else:
                    absent += 1
                    suffix = False
            rows.append({
                "field": field, "content_hash": fingerprint, "copies": copies,
                "field_index": positions[fingerprint], "first_observed": _request_ref(present[-1]),
                "present_boundaries": len(present), "absent_boundaries": absent,
                "unknown_boundaries": unknown, "consecutive_observed_boundaries": consecutive,
            })
    return rows, sum(len(values) for values in recorded.values())


def _comparison(indexes: dict, selected: Mapping[str, Any], previous: Mapping[str, Any] | None) -> list[dict]:
    rows = []
    current = indexes[selected["request_id"]]
    before = indexes[previous["request_id"]] if previous is not None else {}
    for field in _FIELDS:
        earlier, later = before.get(field), current[field]
        counts = {"before": sum(earlier.values()) if earlier is not None else None,
                  "after": sum(later.values()) if later is not None else None}
        if earlier is None or later is None:
            counts.update(retained=None, removed=None, added=None)
        else:
            counts.update(retained=sum((earlier & later).values()), removed=sum((earlier - later).values()),
                          added=sum((later - earlier).values()))
        rows.append({"field": field, "comparable": earlier is not None and later is not None, **counts})
    return rows


def _maps_native_compaction(run: Trajectory) -> bool:
    """Whether a missing checkpoint shows that no compaction was recorded.

    The listed readers map every native compaction record they read. OpenCode
    and CodeArts also prune old tool outputs, which only a tool call's
    ``time_compacted`` stamp records, so a run with any stamp cannot show
    absence. Claude Code maps compact boundaries but not microcompaction, so
    its converter counts the records it skipped. Codex drops its compaction
    records. The other built-in formats, plugin formats, custom steps and
    exports without the Claude Code count cannot show absence either.
    """
    if run.format in _MAPPED_COMPACTION_FORMATS:
        return not any(isinstance(call, dict) and call.get("time_compacted") is not None
                       for step in run.steps for call in step.get("tool_calls") or ())
    skipped = run.raw.get("_claude_code_unmapped_compactions")
    return run.format == "claude_code" and type(skipped) is int and skipped == 0


def _compactions(run: Trajectory, capture: RequestCapture, selected: Mapping[str, Any],
                 previous: Mapping[str, Any] | None) -> tuple[list[dict], int, str]:
    if previous is None:
        return [], 0, "no_predecessor"
    before, after = previous["canonical_position"], selected["canonical_position"]
    steps = run.steps
    owner, target = _context(steps[after], after), dict(steps[after])
    checkpoints, total, after_record = [], 0, False
    for position in range(before + 1, after):
        step = dict(steps[position])
        if is_copied_context(step):
            continue
        if _context(step, position) != owner and not _matching_child_checkpoint(step, target):
            continue
        parts = step.get("parts")
        recorded = _is_compaction(step) or (isinstance(parts, list) and any(
            isinstance(part, dict) and part.get("type") == "compaction" for part in parts
        ))
        # OpenCode writes each compaction summary as an assistant turn. Newer
        # versions record a compaction part on the user turn just before it,
        # and the pair is one compaction. Older versions record only the summary.
        summary = step.get("role") == "assistant" and step.get("summary") is True
        counted = recorded or (summary and not after_record)
        after_record = recorded or summary
        if not counted:
            continue
        total += 1
        if len(checkpoints) < _MAX_CHECKPOINTS:
            checkpoints.append({"step_position": position})
    if not total:
        return [], 0, "none_observed" if _maps_native_compaction(run) else "unmapped"
    siblings, descendants = [], {selected["request_id"]}
    for row in capture.requests:
        # Validation keeps each predecessor earlier in the capture, so one
        # pass finds every request that continues from the selected one.
        if row.get("previous_request_id") in descendants:
            descendants.add(row["request_id"])
        position = row["canonical_position"]
        if _context(steps[position], position) == owner:
            siblings.append(row)
    contexts = {capture.lineage_ids[row["request_id"]] for row in siblings}
    # Multiple declared branches sharing the same canonical owner can make a
    # native checkpoint ambiguous. A fork with a competing anchored request
    # inside this predecessor window has the same problem even with one ID.
    # The selected request's own successors can share its position; they
    # continue this lineage after it and do not compete for its checkpoints.
    competing = any(
        before < row["canonical_position"] <= after and row["request_id"] not in descendants for row in siblings
    )
    if len(contexts) > 1 or competing:
        return [], 0, "ambiguous_owner"
    return checkpoints, total, "recorded"


def build_context_lifetime(run: Trajectory, *, request_id: str | None = None) -> dict:
    """Return bounded content presence and a direct predecessor comparison.

    This version uses saved client JSON only. It observes exact recorded
    objects, never hidden input, model attention, provider cache behavior,
    or whether the meaning of removed content survives in a replacement.
    """
    if request_id is not None and not isinstance(request_id, str):
        raise TypeError("request_id must be a string or None")
    capture = run._bound_request_capture()
    if capture is None:
        return {"available": False, "reason": "no_saved_client_requests", "selected_request": None,
                "previous_request": None, "history_boundaries": 0, "earlier_history_omitted": False,
                "components": [], "total_components": 0, "comparison": [],
                "checkpoints": [], "total_checkpoints": 0, "checkpoint_status": "no_predecessor"}
    selected = capture.requests[-1] if request_id is None else capture.by_id.get(request_id)
    if selected is None:
        raise ValueError("Unknown saved context request ID")
    history, row = [], selected
    while row is not None and len(history) < _MAX_HISTORY:
        history.append(row)
        row = capture.by_id.get(row.get("previous_request_id"))
    previous = history[1] if len(history) > 1 else None
    indexes = _components_by_request(capture, history)
    components, total_components = _presence(history, indexes, selected)
    checkpoints, total_checkpoints, checkpoint_status = _compactions(run, capture, selected, previous)
    return {
        "available": True, "reason": None, "selected_request": _request_ref(selected),
        "previous_request": _request_ref(previous) if previous is not None else None,
        "history_boundaries": len(history), "earlier_history_omitted": row is not None,
        "components": components, "total_components": total_components,
        "comparison": _comparison(indexes, selected, previous), "checkpoints": checkpoints,
        "total_checkpoints": total_checkpoints, "checkpoint_status": checkpoint_status,
    }
