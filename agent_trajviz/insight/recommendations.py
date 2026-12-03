"""Inert, versioned next-check proposals for recorded workflow observations.

This projection never executes an invocation, reads a referenced artifact or
calls a provider. A reviewed association can retain an existing verification
attempt; it does not establish that a proposed change was applied or helped.
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..api import Trajectory


_RULES: dict[str, dict[str, Any]] = {
    "repeated_empty_search": {
        "id": "empty_search_next_check", "version": 1, "action_code": "review_search_scope",
        "proposal_text": "Review the recorded query, target paths and search flags before deciding on another search.",
        "hypothesis_code": "more_informative_search",
        "hypothesis": "A revised search scope may provide relevant results. Its effect has not been measured.",
        "observations": (
            ("recorded_request_scope", "Record the next search input, target paths, flags and workspace state."),
            ("recorded_search_output", "Record whether the search returned relevant results, empty results or an error."),
            ("task_specific_verification", "Record a task-specific verification outcome and the tested revision when available."),
        ),
    },
    "repeated_failed_invocation": {
        "id": "failed_invocation_next_check", "version": 1, "action_code": "inspect_failure_prerequisites",
        "proposal_text": "Review the recorded failure and the required workspace or environment state before deciding whether to retry.",
        "hypothesis_code": "informed_retry_decision",
        "hypothesis": "Checking the recorded failure may inform the next invocation. Its effect has not been measured.",
        "observations": (
            ("recorded_request_scope", "Record the next invocation input and its workspace or environment state."),
            ("recorded_failure_outcome", "Record the matched return, including process exit and error details when supplied."),
            ("task_specific_verification", "Record a task-specific verification outcome and the tested revision when available."),
        ),
    },
}


class RecommendationError(ValueError):
    """A fixed-message invalid projection request."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid diagnostic recommendation request.")


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _proposal(finding: Mapping[str, Any], snapshot: str) -> dict[str, Any]:
    rule = _RULES[finding["kind"]]
    references = [dict(ref) for ref in finding["source_refs"]]
    row: dict[str, Any] = {
        "finding_ids": [finding["id"]], "finding_kind": finding["kind"], "origin": "rule_proposal",
        "rule": {"id": rule["id"], "version": rule["version"]}, "action_code": rule["action_code"],
        "target_kind": "tool_request", "proposal_text": rule["proposal_text"],
        "expected_effect_hypothesis": {"status": "untested", "code": rule["hypothesis_code"], "text": rule["hypothesis"]},
        "acceptance_plan": {"status": "not_run", "basis": "proposed_observations", "observations": [
            {"id": f"{rule['id']}:{kind}", "kind": kind, "expected": expected,
             "status": "not_run", "source_ref_basis": "finding_source", "source_refs": [dict(ref) for ref in references]}
            for kind, expected in rule["observations"]
        ]},
        "context_id": finding["context_id"], "task_id": finding["task_id"],
        "source_ref": dict(finding["source_ref"]), "source_refs": references,
        "source_ref_count": finding["source_ref_count"], "source_refs_truncated": finding["source_refs_truncated"],
        "operation_ids": list(finding["operation_ids"]), "operation_ids_truncated": finding["operation_ids_truncated"],
        "operation_count": finding["operation_count"], "recorded_preview": finding["preview"],
    }
    proposal_sha256 = _digest({"schema_version": 1, "snapshot_sha256": snapshot, "proposal": row})
    row.update(id="recommendation:" + proposal_sha256, proposal_sha256=proposal_sha256)
    row["validation"] = {"execution": "not_run", "status": "not_run", "association": "not_supplied",
                         "observations": [], "linked_attempts": 0, "reason_codes": ["validation_link_not_supplied"]}
    row["effect"] = {"status": "not_established", "basis": "no_bound_experiment_receipt",
                     "reason_codes": ["comparative_efficacy_not_measured"]}
    return row


def build_diagnostic_recommendations(
    run: Trajectory, *, offset: int = 0, limit: int = 100,
    validation_links: Mapping[str, Any] | None = None,
    candidate: Trajectory | None = None, experiment: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Propose source-linked checks, preserving unknown cause and untested effect.

    Windows select proposals only; source scope, coverage and reviewed-link
    counts cover the full retained diagnostic index. Optional validation links
    are explicitly supplied, snapshot-bound reviewer associations, validated
    against the same recording. They do not execute the acceptance plan.
    """
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise RecommendationError("invalid_window")
    from .workflow_diagnostics import _build_workflow_diagnostics_index

    diagnostic = _build_workflow_diagnostics_index(run)
    findings = [finding for finding in diagnostic["rows"] if finding["kind"] in _RULES]
    comparison = None
    if candidate is not None or experiment is not None:
        from ..api import Trajectory
        from .recommendation_experiments import resolve_recommendation_experiment

        if not isinstance(candidate, Trajectory) or not isinstance(experiment, Mapping):
            raise RecommendationError("incomplete_experiment_pair")
        comparison = resolve_recommendation_experiment(run, candidate, experiment, diagnostic=diagnostic)
    reviewed = None
    if validation_links is not None:
        from .recommendation_validation import validate_recommendation_links
        reviewed = validate_recommendation_links(run, validation_links, findings=findings)
    associations: dict[str, list[dict[str, Any]]] = {}
    review_links = reviewed["links"] if reviewed else ()
    for link in review_links:
        associations.setdefault(link["finding_id"], []).append(link)
    selected = findings[offset:offset + limit]
    rows = [_proposal(finding, diagnostic["scope"]["snapshot_sha256"]) for finding in selected]
    for row in rows:
        if comparison is not None and row["id"] == comparison["receipt"]["proposal_id"]:
            row["experiment"] = comparison
            row["effect"] = {"status": "not_established", "basis": "reviewer_linked_observed_checks",
                             "reason_codes": ["paired_checks_do_not_establish_causality"]}
        links = associations.get(row["finding_ids"][0], [])
        if links:
            row["validation"] = {
                "execution": "not_run",
                "status": "recorded_check_observed" if any(link["status"] == "recorded_check_observed" for link in links)
                    else "recorded_attempt_linked",
                "association": "reviewer_supplied", "observations": links,
                "linked_attempts": len(links), "reason_codes": ["reviewed_association_is_not_application_evidence"],
            }
    next_offset = offset + len(rows) if offset + len(rows) < len(findings) else None
    return {
        "schema_version": 1, "scope": dict(diagnostic["scope"]),
        "rules": {"profile": "workflow_observations_v1", "version": 1, "rule_count": len(_RULES)},
        "coverage": {"diagnostic_findings": len(diagnostic["rows"]), "proposals": len(findings),
                     "findings_truncated": diagnostic["scope"]["findings_truncated"],
                     "linked_findings": len(associations), "linked_attempts": len({link["verification_id"] for link in review_links}),
                     "unlinked_proposals": len(findings) - len(associations),
                     "executed_proposals": 0, "efficacy_established": 0},
        "rows": rows,
        "window": {"offset": offset, "limit": limit, "returned": len(rows), "total": len(findings),
                   "has_more": next_offset is not None, "next_offset": next_offset},
        "limitations": [
            "Rule proposals do not identify a cause or establish that a change will help.",
            "Acceptance observations describe evidence to collect. This tool executes no commands.",
            "Review links associate recorded attempts with findings. They do not establish that a proposal was applied.",
            "Causal efficacy remains unmeasured for the recorded check pair." if comparison is not None
            else "Comparative efficacy requires a separately bound experiment receipt, which is not supplied here.",
        ],
    }
