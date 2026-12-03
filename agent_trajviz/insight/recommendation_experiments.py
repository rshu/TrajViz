"""Bind an observed check pair to a versioned recommendation and recording pair."""

from __future__ import annotations

from collections.abc import Mapping
import re
from typing import TYPE_CHECKING, Any, cast

from .._json_contracts import copy_json
from ..errors import TrajVizError
from .execution_evidence import _reference
from .native_evidence import get_field_evidence, is_copied_context, is_deterministic_step
from .review_notes import _review_row, _review_source, _use_opencode_review_coordinates
from .task_evidence import evidence_context
from .tasks import build_task_usage_ledger
from .verification_lineage import build_verification_lineage
from .workflow_diagnostics import _snapshot

if TYPE_CHECKING:
    from ..api import Trajectory

_KIND = "agent-trajviz-recommendation-experiment"
_FIELDS = {"type", "schema_version", "proposal_id", "baseline_snapshot_sha256", "candidate_snapshot_sha256",
           "baseline_verification_id", "candidate_verification_id", "candidate_intervention_position"}
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_UNAVAILABLE = frozenset({"blocked", "encrypted", "hidden", "partial", "redacted", "unavailable", "unknown"})


class RecommendationExperimentError(TrajVizError, ValueError):
    """A fixed-message problem selecting or resolving a recorded experiment."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__("Invalid recommendation experiment receipt.")


def _check(condition: bool, reason: str) -> None:
    if not condition:
        raise RecommendationExperimentError(reason)


def _check_at(rows: list[dict[str, Any]], *, position: int) -> dict[str, Any]:
    _check(type(position) is int and position >= 0, "invalid_check_position")
    matches = [row for row in rows if (row["source_ref"] or {}).get("step_position") == position]
    _check(len(matches) == 1, "ambiguous_check_position")
    return matches[0]


def recommendation_experiment_receipt(
    run: Trajectory, candidate: Trajectory, *, proposal_id: str, baseline_check: int,
    candidate_check: int, intervention: int,
) -> dict[str, Any]:
    """Pin reviewer-selected checks with zero-based Workflow positions.

    Pass the receipt and candidate to `run.view("diagnostic_recommendations")`
    with the `experiment` and `candidate` options to validate both recordings.
    """
    baseline = _check_at(build_verification_lineage(run)["rows"], position=baseline_check)
    after = _check_at(build_verification_lineage(candidate)["rows"], position=candidate_check)
    return _decode({"type": _KIND, "schema_version": 1, "proposal_id": proposal_id,
                    "baseline_snapshot_sha256": _snapshot(run), "candidate_snapshot_sha256": _snapshot(candidate),
                    "baseline_verification_id": baseline["id"], "candidate_verification_id": after["id"],
                    "candidate_intervention_position": intervention})


def _decode(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        data = copy_json(value, name="recommendation experiment", max_bytes=8192, max_nodes=24, max_depth=3)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise RecommendationExperimentError("invalid_receipt") from None
    _check(isinstance(data, dict) and set(data) == _FIELDS, "invalid_receipt")
    _check(data["type"] == _KIND and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "invalid_receipt")
    identities = {"proposal_id": "recommendation:", "baseline_verification_id": "verification:",
                  "candidate_verification_id": "verification:", "baseline_snapshot_sha256": "",
                  "candidate_snapshot_sha256": ""}
    _check(all(isinstance(data[key], str) and data[key].startswith(prefix)
               and _SHA.fullmatch(data[key][len(prefix):]) is not None for key, prefix in identities.items()),
           "invalid_receipt")
    _check(type(data["candidate_intervention_position"]) is int
           and 0 <= data["candidate_intervention_position"] < 2**53, "invalid_receipt")
    return cast("dict[str, Any]", data)


def _same_recording(run: Trajectory, candidate: Trajectory) -> bool:
    """Recognize identical evidence even when a copy has a different source wrapper."""
    if isinstance(run.sha256, str) and _SHA.fullmatch(run.sha256) and run.sha256 == candidate.sha256:
        return True
    members = _review_source(run)
    if isinstance(members, list) and members == _review_source(candidate):
        return True
    if len(run.steps) != len(candidate.steps):
        return False
    left_native = _use_opencode_review_coordinates(run)
    right_native = _use_opencode_review_coordinates(candidate)
    return all(
        _review_row(left, portable=True, opencode_coordinates=left_native)
        == _review_row(right, portable=True, opencode_coordinates=right_native)
        for left, right in zip(run.steps, candidate.steps, strict=True)
    )


def _unavailable(record: Mapping[str, Any]) -> bool:
    metadata = record.get("metadata")
    for owner in (record, metadata) if isinstance(metadata, Mapping) else (record,):
        state = owner.get("observability")
        if (isinstance(state, str) and state in _UNAVAILABLE
                or any(owner.get(key) is True for key in ("blocked", "hidden", "redacted", "encrypted"))):
            return True
    return False


def _check_source_reference(
    run: Trajectory, reference: Mapping[str, Any], location: tuple[Any, Any, Any], fields: tuple[str, ...],
) -> tuple[str, str, str] | None:
    position, slot, part_index = location
    _check(type(position) is int and 0 <= position < len(run.steps)
           and position == reference.get("step_position") and slot == reference.get("tool_call_index"),
           "check_source_mismatch")
    step = run.steps[position]
    _check(not (_unavailable(step) or is_copied_context(step) or is_deterministic_step(step)), "check_outcome_unavailable")
    session_id = step.get("session_id")
    # A portable legacy step can record the tool only in parts. Use AWE's
    # original normalized part coordinate, not the native raw part index that
    # the public source reference may carry.
    records, ordinal = (step.get("parts"), part_index) if slot is None else (step.get("tool_calls"), slot)
    if not isinstance(records, list) or type(ordinal) is not int or not 0 <= ordinal < len(records):
        raise RecommendationExperimentError("check_source_mismatch")
    tool = records[ordinal]
    _check(isinstance(tool, dict) and (tool.get("type") in {"tool", "tool_call"} or bool(tool.get("tool_name"))),
           "check_source_mismatch")
    _check(not _unavailable(tool), "check_outcome_unavailable")
    call_id = tool.get("tool_id") or tool.get("id")
    references = [reference, *(ref for field in fields for ref in get_field_evidence(tool, field, tool=True)["source_refs"])]
    for ref in references:
        _check(not (session_id and ref.get("session_id") and session_id != ref["session_id"])
               and not (call_id and ref.get("call_id") and call_id != ref["call_id"]), "check_source_mismatch")
    if isinstance(session_id, str) and session_id and isinstance(call_id, str) and call_id:
        thread = step.get("thread_id") or (step.get("agent") if step.get("is_sub_agent") else "")
        return session_id, thread if isinstance(thread, str) else "", call_id
    return None


def _observed_check(run: Trajectory, identifier: str) -> tuple[dict[str, Any], set[tuple[str, str, str]]]:
    lineage = build_verification_lineage(run, include_tool_locations=True)
    matches: list[dict[str, Any]] = [row for row in lineage["rows"] if row["id"] == identifier]
    _check(len(matches) == 1, "check_missing_or_ambiguous")
    check = matches[0]
    _check(check["source_ref"] is not None and check["result_source_ref"] is not None
           and check["linkage"] not in {"missing_exact_native_result", "missing_result", "ambiguous_call_id",
                                        "unobserved_result", "running_session"}
           and (check["process"]["status"] != "unknown" or check["summary"]["counts"] is not None
                or check["typed_tests"]["status"] == "recorded"), "check_outcome_unavailable")
    call = check["source_ref"]["step_position"]
    result = check["result_source_ref"]["step_position"]
    _check(type(call) is int and type(result) is int and 0 <= call <= result < len(run.steps),
           "check_outcome_unavailable")
    call_location, result_location = check.pop("_tool_locations")
    _check(call_location is not None and result_location is not None, "check_source_mismatch")
    call_identity = _check_source_reference(run, check["source_ref"], call_location, ("tool_inputs",))
    result_identity = _check_source_reference(run, check["result_source_ref"], result_location, ("tool_outcomes", "tool_outputs"))
    return check, {identity for identity in (call_identity, result_identity) if identity is not None}


def _repository_identity(check: Mapping[str, Any]) -> str | None:
    state = check["verification_state"]
    _check(state["status"] not in {"invalid", "conflicting"}, "check_context_mismatch")
    return next((record["fields"]["repository_id"] for record in state["records"] if "repository_id" in record["fields"]), None)


def _request(run: Trajectory, positions: set[int]) -> tuple[str, ...]:
    owners = [task for task in build_task_usage_ledger(run)["tasks"] if positions.issubset(task["step_positions"])]
    _check(len(owners) == 1, "request_ownership_unavailable")
    anchor = owners[0]["prompt_ref"]
    position = anchor.get("step_position") if isinstance(anchor, Mapping) else None
    if type(position) is not int or not 0 <= position < len(run.steps):
        raise RecommendationExperimentError("request_ownership_unavailable")
    prompt = run.steps[position]
    parts = prompt.get("parts") or []
    fragments = tuple(part["text"] for part in parts if isinstance(part, Mapping)
                      and part.get("type") == "text" and isinstance(part.get("text"), str)
                      and not _unavailable(part) and not part.get("synthetic")
                      and not (isinstance(part.get("metadata"), Mapping) and part["metadata"].get("derived_from_text_preview")))
    _check(not _unavailable(prompt) and not is_copied_context(prompt) and len(fragments) == len(parts)
           and sum(map(len, fragments)) <= 65_536 and any(fragment.strip() for fragment in fragments)
           and get_field_evidence(cast("dict[str, Any]", prompt), "text")["status"] == "observed",
           "request_text_unavailable")
    return fragments


def resolve_recommendation_experiment(
    run: Trajectory, candidate: Trajectory, value: Mapping[str, Any], *, diagnostic: Mapping[str, Any],
) -> dict[str, Any]:
    """Return source-bound observed checks without inferring that a proposal caused a result."""
    from .recommendations import _RULES, _proposal

    receipt = _decode(value)
    snapshot = diagnostic["scope"]["snapshot_sha256"]
    _check(receipt["baseline_snapshot_sha256"] != receipt["candidate_snapshot_sha256"]
           and receipt["baseline_snapshot_sha256"] == snapshot
           and receipt["candidate_snapshot_sha256"] == _snapshot(candidate), "snapshot_mismatch")
    _check(not _same_recording(run, candidate), "snapshot_mismatch")
    matches = [finding for finding in diagnostic["rows"]
               if finding["kind"] in _RULES and _proposal(finding, snapshot)["id"] == receipt["proposal_id"]]
    _check(len(matches) == 1, "proposal_missing_or_changed")
    finding = matches[0]
    before, before_calls = _observed_check(run, receipt["baseline_verification_id"])
    after, after_calls = _observed_check(candidate, receipt["candidate_verification_id"])
    _check(before_calls.isdisjoint(after_calls), "snapshot_mismatch")
    _check(0 < len(before["command"]) < 8192 and before["command"] == after["command"], "check_command_mismatch")
    before_repo, after_repo = _repository_identity(before), _repository_identity(after)
    _check(not (before_repo and after_repo and before_repo != after_repo), "check_context_mismatch")

    intervention = receipt["candidate_intervention_position"]
    before_position = before["source_ref"]["step_position"]
    after_position = after["source_ref"]["step_position"]
    _check(finding["last_position"] < before_position and intervention < after_position < len(candidate.steps),
           "recorded_order_mismatch")
    step = cast("dict[str, Any]", candidate.steps[intervention])
    observed_text = (bool(step.get("text_preview")) and get_field_evidence(step, "text")["status"] == "observed"
                     and not any(isinstance(part, Mapping) and _unavailable(part) for part in step.get("parts") or ()))
    observed_tool = any(isinstance(tool, dict) and not _unavailable(tool)
                        and get_field_evidence(tool, "tool_inputs", tool=True)["status"] == "observed"
                        for tool in step.get("tool_calls") or ())
    _check(step.get("role") == "assistant" and not is_copied_context(step) and not is_deterministic_step(step)
           and not _unavailable(step) and (observed_text or observed_tool), "intervention_step_unavailable")
    before_request = _request(run, {finding["first_position"], finding["last_position"], before_position,
                                    before["result_source_ref"]["step_position"]})
    after_request = _request(candidate, {intervention, after_position, after["result_source_ref"]["step_position"]})
    _check(before_request == after_request, "request_text_mismatch")

    return {"receipt": receipt, "basis": "reviewer_pinned_recorded_pair",
            "intervention_source_ref": _reference(evidence_context(candidate), intervention),
            "baseline": before, "candidate": after}
