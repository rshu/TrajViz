"""Bounded projections of recorded waits and their timing qualification."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

from .execution_evidence import _plain

if TYPE_CHECKING:
    from ..api import Trajectory
    from .wait_observations import WaitObservationIndex

MAX_WINDOW = 200


class WaitAccountingError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid wait observation option.")


class WaitAccountingData(TypedDict):
    schema_version: int
    scope: dict[str, Any]
    coverage: dict[str, Any]
    recorded_categories: dict[str, Any]
    waits: list[dict[str, Any]]
    parallel: dict[str, Any]
    critical_path: dict[str, Any]
    timing_capture: dict[str, Any] | None
    window: dict[str, Any]
    findings: list[dict[str, Any]]


def _touches_position(wait: Mapping[str, Any], position: int) -> bool:
    """Match only explicitly cited canonical positions, across request and result."""
    owner = wait.get("source_ref")
    return (isinstance(owner, Mapping) and owner.get("step_position") == position) or any(
        ref.get("step_position") == position for key in ("request_refs", "result_refs")
        for ref in wait.get(key, ()) if isinstance(ref, Mapping)
    )


def build_wait_accounting(
    run: Trajectory, *, focus_position: int | None = None, offset: int = 0, limit: int = 100,
    index: WaitObservationIndex | None = None,
) -> WaitAccountingData:
    """Project wait receipts without treating returned statuses as joins."""
    if focus_position is not None and (type(focus_position) is not int or not 0 <= focus_position < len(run.steps)):
        raise WaitAccountingError("invalid_focus_position")
    if type(offset) is not int or offset < 0:
        raise WaitAccountingError("invalid_offset")
    if type(limit) is not int or not 1 <= limit <= MAX_WINDOW:
        raise WaitAccountingError("invalid_limit")

    from .wait_observations import WaitObservationIndex

    execution = run._execution_index
    recorded = index if index is not None else run._wait_observation_index
    if not isinstance(recorded, WaitObservationIndex) or recorded.owner_ref() is not run:
        raise WaitAccountingError("mismatched_index")
    observations = recorded.observations
    if focus_position is not None:
        observations = tuple(wait for wait in observations if _touches_position(wait, focus_position))
    captured: dict[str, Any] | None = None
    profile_scope: dict[str, Any] | None = None
    start = min(offset, len(observations))
    capture_more = False
    parallel = {"status": "unavailable", "profile_scope": None, "elapsed_union_ns": None,
                "cumulative_execution_ns": None, "concurrent_union_ns": None,
                "peak_concurrency": None, "source_refs": [],
                "reason_codes": _plain(execution.parallel_intervals["reason_codes"])}
    critical = _plain(execution.critical_path)
    if run._wait_capture is not None:
        from .wait_capture import project_wait_capture

        captured = project_wait_capture(run._wait_capture, focus_position=focus_position, offset=offset, limit=limit)
        capture_window = captured["window"]
        start = max(start, capture_window["offset"])
        capture_more = capture_window["has_more"]
        receipt, scope = captured["capture"], captured["scope"]
        profile_scope = {"profile": receipt["profile"], "capture_id": receipt["id"], "scope_id": scope["id"],
                         "scope_kind": scope["kind"], "clock_domain": scope["clock"]["domain_id"],
                         "complete": receipt["complete"]}
        accounting = captured["accounting"]
        totals = accounting["totals"]
        parallel = {"status": "qualified" if totals is not None else accounting["status"],
                    "profile_scope": profile_scope, "elapsed_union_ns": totals["execution_union_ns"] if totals else None,
                    "cumulative_execution_ns": totals["execution_cumulative_ns"] if totals else None,
                    "concurrent_union_ns": totals["concurrent_execution_ns"] if totals else None,
                    "peak_concurrency": totals["peak_execution_concurrency"] if totals else None,
                    "source_refs": accounting["source_refs"][:4], "reason_codes": accounting["reason_codes"]}
        path = captured["path"]
        qualified_path = path["status"] == "complete" and path["complete_elapsed_ns"] is not None
        critical = {"status": "qualified" if qualified_path else "unavailable",
                    "duration_ns": path["complete_elapsed_ns"] if qualified_path else None,
                    "node_ids": path["representative_event_ids"] if qualified_path else [],
                    "qualified_scope": profile_scope if qualified_path else None,
                    "reason_codes": path["reason_codes"], "capture_complete": receipt["complete"]}

    page = observations[start:start + limit]
    has_more = start + len(page) < len(observations) or capture_more
    return {"schema_version": 1, "scope": {
        "identity_scope": "loaded_snapshot", "total_source_steps": len(run.steps),
        "indexed_steps": execution.scope["indexed_steps"], "index_complete": recorded.scope["index_complete"],
        "capture_complete": None, "qualified_profile_scope": profile_scope,
    }, "coverage": _plain(recorded.coverage), "recorded_categories": _plain(recorded.recorded_categories),
        "waits": _plain(page), "parallel": parallel, "critical_path": critical, "timing_capture": captured,
        "window": {"focus_position": focus_position, "offset": start, "limit": limit, "returned": len(page),
                   "total": len(observations), "has_more": has_more, "next_offset": start + limit if has_more else None},
        "findings": _plain(recorded.findings)}
