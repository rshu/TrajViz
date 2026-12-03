"""Connect a local evaluator report to one attributable result in a recording."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from importlib.resources import files
from typing import TYPE_CHECKING, Any, cast

from .evaluator_report import inspect_swebench_report
from .task_definitions import TaskDefinitionsError, task_definitions_snapshot_sha256
from .tasks import build_task_usage_ledger
from .verification_lineage import build_verification_lineage

if TYPE_CHECKING:
    from ..api import Trajectory


def swebench_result_receipt_schema() -> dict[str, Any]:
    """Return the schema for a recorded SWE-bench result receipt."""
    source = files("agent_trajviz.schemas").joinpath("review/swebench_result_receipt.schema.json")
    return cast("dict[str, Any]", json.loads(source.read_text(encoding="utf-8")))


def _position(ref: Any, total: int) -> int | None:
    value = ref.get("step_position") if isinstance(ref, Mapping) else None
    return value if type(value) is int and 0 <= value < total else None


def _receipt_digest(source: str, attempt: Mapping[str, Any], receipt: Mapping[str, Any]) -> str:
    coordinates = []
    for key in ("source_ref", "result_source_ref"):
        ref = attempt[key]
        coordinates.append({field: ref.get(field) for field in ("step_position", "tool_call_index", "part_index")})
    payload = json.dumps([source, coordinates, dict(receipt)], ensure_ascii=True, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(b"trajviz_evaluator_result_binding_v1\0" + payload.encode("ascii")).hexdigest()


def link_swebench_report(run: Trajectory, data: bytes) -> dict[str, Any]:
    """Inspect a supplied SWE-bench report and resolve its recorded result link.

    Linking requires the exact original artifact bytes, an unambiguous
    result-side receipt, source coordinates, and one causally owned request.
    The receipt identifies the repository, benchmark base, and patch hash.
    The report's origin remains unverified, and the loaded run is immutable.
    """
    report = inspect_swebench_report(data)
    unbound: dict[str, Any] = {"status": "unbound", "reason": "no_matching_recorded_receipt", "snapshot_sha256": None,
                               "verification": None, "task": None, "evaluated_state": None}
    result: dict[str, Any] = {"schema_version": 1, "report": report, "binding": unbound}
    evidence = build_verification_lineage(run, include_evaluator_receipts=True)
    if evidence["scope"]["rows_truncated"]:
        unbound["reason"] = "verification_coverage_truncated"
        return result
    matches = [(row, receipt) for row in evidence["rows"]
               if (receipt := row.get("evaluator_receipt")) is not None
               and receipt["report_sha256"] == report["artifact_sha256"]]
    if not matches:
        return result
    if len(matches) > 1:
        unbound["reason"] = "ambiguous_recorded_receipt"
        return result
    attempt, receipt = matches[0]
    if receipt["instance_id"] != report["instance_id"]:
        unbound["reason"] = "recorded_instance_mismatch"
        return result
    call_position = _position(attempt["source_ref"], len(run.steps))
    result_position = _position(attempt["result_source_ref"], len(run.steps))
    if call_position is None or result_position is None:
        unbound["reason"] = "exact_result_reference_unavailable"
        return result

    try:
        ledger = build_task_usage_ledger(run)
        positions = {call_position, result_position}
        owners = [task for task in ledger["tasks"] if positions.issubset(task["step_positions"])]
        if len(owners) != 1:
            unbound["reason"] = "request_ownership_unavailable"
            return result
        owner = owners[0]
        snapshot = task_definitions_snapshot_sha256(run, ledger=ledger)
    except TaskDefinitionsError:
        unbound["reason"] = "source_snapshot_unavailable"
        return result

    result["binding"] = {
        "status": "linked", "reason": None, "snapshot_sha256": snapshot,
        "verification": {"id": attempt["id"], "call_position": call_position, "result_position": result_position,
                         "receipt_sha256": _receipt_digest(snapshot, attempt, receipt),
                         "process": dict(attempt["process"])},
        "task": {"id": owner["id"], "prompt_position": owner["prompt_ref"]["step_position"]},
        "evaluated_state": {"basis": "recorded_base_revision_and_patch", "repository_id": receipt["repository_id"],
                            "base_revision": receipt["base_revision"], "patch_sha256": receipt["patch_sha256"]},
    }
    return result
