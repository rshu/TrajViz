"""Pure position-based navigation over an already loaded recording.

These helpers read no files, render no HTML, and execute no recorded actions.
Positions always refer to the complete loaded sequence, never a filtered page.
An index is a legacy display identifier and is usable only when unique.
"""
from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Protocol, TypedDict

DEFAULT_WINDOW = 100
MAX_WINDOW = 200

StepLike = Mapping[str, Any]


class StepContainer(Protocol):
    @property
    def steps(self) -> Sequence[StepLike]: ...


class NavigationError(ValueError):
    """An invalid navigation request; messages never echo recorded content."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__("Invalid Workflow navigation request.")


class SelectionResolution(TypedDict):
    position: int | None
    basis: Literal["position", "legacy_index"] | None
    error: str | None


class WorkflowWindow(TypedDict):
    positions: list[int]
    rows: list[tuple[int, StepLike]]
    offset: int
    stop: int
    total: int
    limit: int
    previous_offset: int | None
    next_offset: int | None
    selected_position: int | None
    selected_ordinal: int | None
    selected_hidden: bool
    selected_in_window: bool


def _steps(value: Sequence[StepLike] | StepContainer) -> Sequence[StepLike]:
    rows = value if isinstance(value, Sequence) else getattr(value, "steps", None)
    if (not isinstance(rows, Sequence) or isinstance(rows, (str, bytes, bytearray))
            or any(not isinstance(row, Mapping) for row in rows)):
        raise NavigationError("invalid_steps")
    return rows


def _positions(value: Sequence[int] | None, total: int) -> Sequence[int]:
    if value is None:
        return range(total)
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise NavigationError("invalid_positions")
    previous = -1
    for position in value:
        if type(position) is not int or not previous < position < total:
            raise NavigationError("invalid_positions")
        previous = position
    return value


def resolve_step_position(
    steps_or_run: Sequence[StepLike] | StepContainer,
    *,
    position: object = None,
    legacy_index: object = None,
) -> SelectionResolution:
    """Resolve a strict integer position or an exact unique legacy index.

    A supplied position has priority, including when invalid: an invalid
    position never falls back to an index that could select a different row.
    Strings, floats and booleans are not integer coordinates at this boundary.
    """
    steps = _steps(steps_or_run)
    if position is not None:
        if type(position) is not int:
            return {"position": None, "basis": None, "error": "invalid_position"}
        if not 0 <= position < len(steps):
            return {"position": None, "basis": None, "error": "position_out_of_range"}
        return {"position": position, "basis": "position", "error": None}
    if legacy_index is None:
        return {"position": None, "basis": None, "error": "missing_reference"}
    if type(legacy_index) is not int:
        return {"position": None, "basis": None, "error": "invalid_legacy_index"}
    match = None
    for ordinal, step in enumerate(steps):
        index = step.get("index")
        if type(index) is int and index == legacy_index:
            if match is not None:
                return {"position": None, "basis": None, "error": "ambiguous_legacy_index"}
            match = ordinal
    if match is None:
        return {"position": None, "basis": None, "error": "legacy_index_not_found"}
    return {"position": match, "basis": "legacy_index", "error": None}


def resolve_navigation(
    steps_or_run: Sequence[StepLike] | StepContainer, *, kind: str = "position", value: object
) -> int | None:
    """Convenience resolver for a typed position/index navigation event."""
    if kind == "position":
        return resolve_step_position(steps_or_run, position=value)["position"]
    if kind == "index":
        return resolve_step_position(steps_or_run, legacy_index=value)["position"]
    return None


def build_workflow_window(
    steps_or_run: Sequence[StepLike] | StepContainer,
    *,
    matching_positions: Sequence[int] | None = None,
    selected_position: int | None = None,
    offset: int = 0,
    limit: int = DEFAULT_WINDOW,
    center_selection: bool = False,
    keep_window: bool = False,
) -> WorkflowWindow:
    """Return at most 200 original-position rows in recorded source order.

    Filtering belongs to the caller and must use the full loaded run. Selection
    and paging are separate: a paging request need not return to the selected
    row. ``keep_window`` narrows ``center_selection`` to a selection that the
    window at ``offset`` lacks, so selecting a row already shown keeps its page.
    ``selected_hidden`` means excluded by filters; ``selected_in_window``
    additionally reflects the current page. No hidden selection is replaced
    with a neighboring match. Returned rows reference the original mappings;
    callers must keep them read-only.
    """
    steps = _steps(steps_or_run)
    positions = _positions(matching_positions, len(steps))
    return _window_for_positions(steps, positions, selected_position=selected_position,
                                 offset=offset, limit=limit, center_selection=center_selection, keep_window=keep_window)


def _window_for_positions(
    steps: Sequence[StepLike], positions: Sequence[int], *,
    selected_position: int | None, offset: int, limit: int, center_selection: bool, keep_window: bool,
) -> WorkflowWindow:
    """Slice positions already validated or produced by the loaded-run filter."""
    if type(limit) is not int or not 1 <= limit <= MAX_WINDOW:
        raise NavigationError("invalid_limit")
    if type(offset) is not int:
        raise NavigationError("invalid_offset")
    if type(center_selection) is not bool:
        raise NavigationError("invalid_center_selection")
    if type(keep_window) is not bool:
        raise NavigationError("invalid_keep_window")
    if selected_position is not None and (type(selected_position) is not int or not 0 <= selected_position < len(steps)):
        raise NavigationError("invalid_selection")
    total = len(positions)
    selected_ordinal = None
    if selected_position is not None:
        candidate = bisect_left(positions, selected_position)
        if candidate < total and positions[candidate] == selected_position:
            selected_ordinal = candidate
    last_page = ((total - 1) // limit) * limit if total else 0
    start = max(0, offset) if offset < total else last_page
    if (center_selection and selected_ordinal is not None
            and not (keep_window and start <= selected_ordinal < start + limit)):
        start = max(0, min(selected_ordinal - limit // 2, max(total - limit, 0)))
    stop = min(start + limit, total)
    visible = list(positions[start:stop])
    return {"positions": visible, "rows": [(position, steps[position]) for position in visible],
            "offset": start, "stop": stop, "total": total, "limit": limit,
            "previous_offset": max(0, start - limit) if start else None,
            "next_offset": stop if stop < total else None,
            "selected_position": selected_position, "selected_ordinal": selected_ordinal,
            "selected_hidden": selected_position is not None and selected_ordinal is None,
            "selected_in_window": selected_ordinal is not None and start <= selected_ordinal < stop}
