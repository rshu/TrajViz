"""Join recorded change and verification evidence to recorded request units."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from .repository_evolution import build_repository_evolution
from .task_evidence import evidence_context
from .tasks import build_task_usage_ledger
from .verification_lineage import build_verification_lineage

if TYPE_CHECKING:
    from ..api import Trajectory


def _request_owner(row: Mapping[str, Any], owners: Mapping[int, dict[str, Any]]) -> dict[str, Any] | None:
    refs = [row.get("source_ref"), row.get("result_source_ref")]
    positions = [
        ref["step_position"]
        for ref in refs
        if isinstance(ref, Mapping) and type(ref.get("step_position")) is int
    ]
    if not positions:
        return None
    owner = owners.get(positions[0])
    return owner if owner is not None and all(owners.get(position) is owner for position in positions) else None


def build_repository_evidence(run: Trajectory, *, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """Page each type of evidence by the same offset, preserving exact references."""
    if type(offset) is not int or offset < 0:
        raise ValueError("offset must be a non-negative integer")
    if type(limit) is not int or not 1 <= limit <= 200:
        raise ValueError("limit must be an integer from 1 to 200")

    context = evidence_context(run)
    changes = build_repository_evolution(run)
    verification = build_verification_lineage(run)
    total_changes = len(changes["rows"])
    total_tests = len(verification["rows"])
    max_rows = max(total_changes, total_tests)
    start = min(offset, max_rows)
    end = start + limit
    change_page = changes["rows"][start:end]
    verification_page = verification["rows"][start:end]
    owners = {}
    if change_page or verification_page:
        ledger = build_task_usage_ledger(run, context=context)
        for task in ledger["tasks"]:
            owner = {"id": task["id"], "stable_id": task["stable_id"], "prompt_ref": task["prompt_ref"]}
            for position in task["step_positions"]:
                owners[position] = owner
    return {
        "schema_version": 1,
        "source": context["source"],
        "changes": {**changes, "rows": [{**row, "task": _request_owner(row, owners)} for row in change_page]},
        "verification": {**verification, "rows": [{**row, "task": _request_owner(row, owners)} for row in verification_page]},
        "window": {"offset": start, "limit": limit, "total_changes": total_changes, "total_tests": total_tests,
                   "next_offset": end if end < max_rows else None},
    }
