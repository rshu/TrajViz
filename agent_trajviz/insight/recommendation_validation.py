"""Reviewed associations between recorded findings and existing check facts.

These links neither execute a proposal nor establish its application, relevance,
correctness or efficacy. All verification facts come from the pinned recording.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from importlib import resources
import json
import re
from typing import TYPE_CHECKING, Any, cast

from .._json_contracts import copy_json
from ..errors import TrajVizError

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_LINKS = 100
MAX_INPUT_BYTES = 256 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class RecommendationValidationError(TrajVizError, ValueError):
    """Fixed-safe public failure; the code contains no recorded content."""

    def __init__(self, code: str = "invalid_validation_links") -> None:
        self.code = code
        super().__init__("Invalid reviewed validation links.")


def recommendation_validation_links_schema() -> dict[str, Any]:
    """Return the packaged v1 reviewed-link input schema as independent JSON."""
    source = resources.files("agent_trajviz.schemas").joinpath("recommendations/validation_links.schema.json")
    return cast("dict[str, Any]", json.loads(source.read_text(encoding="utf-8")))


def _check(condition: bool, code: str = "invalid_validation_links") -> None:
    if not condition:
        raise RecommendationValidationError(code)


def _identifier(value: object) -> bool:
    return (isinstance(value, str) and 1 <= len(value) <= 256 and value == value.strip()
            and not any(ord(char) < 32 or ord(char) == 127 or 0xD800 <= ord(char) <= 0xDFFF for char in value))


def _decode(value: Mapping[str, Any], snapshot: str, count: int) -> dict[str, Any]:
    try:
        data = copy_json(value, name="reviewed validation links", max_bytes=MAX_INPUT_BYTES,
                         max_nodes=10_000, max_depth=8)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise RecommendationValidationError() from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "links"})
    _check(data["type"] == "agent-trajviz-recommendation-validation-links"
           and type(data["schema_version"]) is int and data["schema_version"] == 1,
           "unsupported_validation_links")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(isinstance(source["snapshot_sha256"], str) and _SHA256.fullmatch(source["snapshot_sha256"]) is not None)
    _check(type(source["step_count"]) is int and 0 <= source["step_count"] <= 2**53 - 1)
    _check(source["snapshot_sha256"] == snapshot and source["step_count"] == count, "validation_snapshot_mismatch")
    links = data["links"]
    _check(isinstance(links, list) and len(links) <= MAX_LINKS)
    seen = set()
    for link in links:
        _check(isinstance(link, dict) and set(link) == {"finding_id", "verification_id"})
        _check(_identifier(link["finding_id"]) and _identifier(link["verification_id"]))
        pair = link["finding_id"], link["verification_id"]
        _check(pair not in seen, "duplicate_validation_link")
        seen.add(pair)
    return cast("dict[str, Any]", data)


def _has_reference(value: object, count: int) -> bool:
    position = value.get("step_position") if isinstance(value, Mapping) else None
    return type(position) is int and 0 <= position < count


def validate_recommendation_links(
    run: Trajectory, value: Mapping[str, Any], *, findings: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve an explicit receipt against exact same-recording evidence IDs.

    ``findings`` is a private composition seam for a full index that the caller
    has just built from this run. It is never an input-document or view option;
    callers must not populate it with browser-supplied rows. When absent, the
    same internal diagnostics builder supplies it. No verification rows are
    accepted from the caller.
    """
    from .verification_lineage import build_verification_lineage
    from .workflow_diagnostics import WorkflowDiagnosticsError, _build_workflow_diagnostics_index, _snapshot

    try:
        snapshot = _snapshot(run)
    except WorkflowDiagnosticsError:
        raise RecommendationValidationError("validation_snapshot_unavailable") from None
    data = _decode(value, snapshot, len(run.steps))
    source = dict(data["source"])
    if not data["links"]:
        return {"schema_version": 1, "source": source, "links": []}
    if findings is None:
        findings = _build_workflow_diagnostics_index(run)["rows"]
    _check(isinstance(findings, Sequence) and not isinstance(findings, (str, bytes)) and len(findings) <= 10_000,
           "validation_finding_index_unavailable")
    finding_ids = set()
    for finding in findings:
        _check(isinstance(finding, Mapping) and _identifier(finding.get("id")), "validation_finding_index_unavailable")
        _check(finding["id"] not in finding_ids, "validation_finding_index_unavailable")
        finding_ids.add(finding["id"])
    for link in data["links"]:
        _check(link["finding_id"] in finding_ids, "unknown_validation_finding")
    report = build_verification_lineage(run)
    verifications = {}
    for row in report["rows"]:
        _check(row["id"] not in verifications, "ambiguous_verification_id")
        verifications[row["id"]] = row
    output = []
    for link in data["links"]:
        _check(link["verification_id"] in verifications, "unknown_validation_verification")
        row = verifications[link["verification_id"]]
        _check(_has_reference(row.get("source_ref"), len(run.steps)), "invalid_verification_reference")
        result = row.get("result_source_ref")
        _check(result is None or _has_reference(result, len(run.steps)), "invalid_verification_reference")
        observed = result is not None and row.get("linkage") not in {
            "missing_exact_native_result", "missing_result", "ambiguous_call_id", "unobserved_result", "running_session",
        }
        output.append({"finding_id": link["finding_id"], "verification_id": link["verification_id"],
            "association": "reviewer_supplied",
            "status": "recorded_check_observed" if observed else "recorded_attempt_linked", "verification": row})
    try:
        return cast("dict[str, Any]", copy_json({"schema_version": 1, "source": source, "links": output},
                    name="reviewed check facts", max_bytes=MAX_OUTPUT_BYTES, max_nodes=500_000, max_depth=24))
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise RecommendationValidationError("validation_evidence_limit") from None
