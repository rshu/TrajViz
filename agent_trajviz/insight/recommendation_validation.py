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
from .execution_capture import matching_codex_result_fields
from .native_evidence import get_field_evidence

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_LINKS = 100
MAX_INPUT_BYTES = 256 * 1024
MAX_OUTPUT_BYTES = 16 * 1024 * 1024
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_OPERATION_ID = re.compile(r"call:(\d+):(\d+)\Z")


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


def _follows_finding(run: Trajectory, reference: Mapping[str, Any], finding: Mapping[str, Any]) -> bool:
    """Whether a check call was recorded after the finding's last operation.

    Within a step, input list order alone cannot establish that results arrived
    before the check started. Use exact Codex result receipts in the same member
    and session; a missing result or a truncated operation list stays unknown.
    """
    position: int = reference["step_position"]
    last: int = finding["last_position"]
    if position != last:
        return position > last
    if run.format != "codex":
        return False
    index, operations = reference.get("tool_call_index"), finding.get("operation_ids")
    if type(index) is not int or finding.get("operation_ids_truncated") or not isinstance(operations, list) or not operations:
        return False
    raw_index, member, session = (reference.get(key) for key in ("raw_index", "member_id", "session_id"))
    calls = run.steps[position].get("tool_calls")
    if type(raw_index) is not int or not member or not session or not isinstance(calls, list):
        return False
    observed = False
    for operation in operations:
        match = _OPERATION_ID.fullmatch(operation) if isinstance(operation, str) else None
        if match is None:
            return False
        if int(match[1]) != position:
            continue
        earlier = int(match[2])
        if earlier >= index or earlier >= len(calls) or not isinstance(calls[earlier], dict):
            return False
        tool = calls[earlier]
        if "tool_outcomes" not in matching_codex_result_fields(tool):
            return False
        refs = get_field_evidence(tool, "tool_outcomes", tool=True)["source_refs"]
        if not refs or any(ref.get("member_id") != member or ref.get("session_id") != session
                           or type(ref.get("raw_index")) is not int or ref["raw_index"] >= raw_index
                           for ref in refs):
            return False
        observed = True
    return observed


# Linkages whose paired result is missing, ambiguous, hidden or still running.
_UNOBSERVED_LINKAGES = frozenset({
    "missing_exact_native_result", "missing_result", "ambiguous_call_id", "unobserved_result", "running_session",
})


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _recorded_call(run: Trajectory, reference: Mapping[str, Any]) -> Mapping[str, Any]:
    step = run.steps[reference["step_position"]]
    for key, index in (("tool_calls", reference.get("tool_call_index")), ("parts", reference.get("part_index"))):
        values = step.get(key)
        call = values[index] if type(index) is int and isinstance(values, list) and 0 <= index < len(values) else None
        if isinstance(call, Mapping):
            return call
    return {}


def _background_job(command: str) -> bool:
    """Whether an unquoted ``&`` after a command sends it to the background.

    ``&&``, ``|&``, redirections such as ``2>&1``, ``<&0`` or ``&>``, a leading
    call operator (PowerShell's ``& pytest``) and ``#`` comments do not. The
    scan is conservative: an unterminated quote, or an ``&`` in a heredoc body,
    counts as a launch.
    """
    quote, words, index = "", False, 0
    while index < len(command):
        char, before = command[index], command[index - 1:index]
        if quote:
            if char == "\\" and quote == '"':
                index += 1
            elif char == quote:
                quote = ""
        elif char == "\\":
            index, words = index + 1, True
        elif char in "'\"":
            quote, words = char, True
        elif char == "#" and before in ("", " ", "\t", "\n", ";", "&", "|", "(", ")"):
            index = command.find("\n", index)
            if index < 0:
                break
            continue
        elif command.startswith(("&&", "||"), index):
            index, words = index + 1, False
        elif char == "&":
            if before == "|":
                words = False
            elif words and before not in ("<", ">") and command[index + 1:index + 2] != ">":
                return True
        elif char in ";|(\n":
            words = False
        elif not char.isspace():
            words = True
        index += 1
    return bool(quote)


def _outcome_withheld(run: Trajectory, row: Mapping[str, Any]) -> bool:
    """Whether the paired result only acknowledges a launch, cancellation or interruption.

    Such a result carries no outcome of the check itself. A later poll of a
    background task, such as Claude Code's BashOutput, is not paired with it.
    """
    call = _recorded_call(run, row["source_ref"])
    inputs, metadata = _mapping(call.get("input")), _mapping(call.get("metadata"))
    output, command = call.get("output"), inputs.get("command") or inputs.get("cmd")
    return (inputs.get("run_in_background") is True or bool(metadata.get("backgroundTaskId"))
            or metadata.get("interrupted") is True
            or isinstance(output, str) and output.lstrip().startswith("<tool_use_error>")
            or _background_job(command if isinstance(command, str) else row["command"]))


def validate_recommendation_links(
    run: Trajectory, value: Mapping[str, Any], *, findings: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve an explicit receipt against exact same-recording evidence IDs.

    Each linked check must be recorded after the last operation of its
    finding; an earlier check, or one of the finding's own operations, fails
    with ``verification_precedes_finding``.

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
    indexed: dict[str, Mapping[str, Any]] = {}
    for finding in findings:
        _check(isinstance(finding, Mapping) and _identifier(finding.get("id"))
               and type(finding.get("last_position")) is int, "validation_finding_index_unavailable")
        _check(finding["id"] not in indexed, "validation_finding_index_unavailable")
        indexed[finding["id"]] = finding
    for link in data["links"]:
        _check(link["finding_id"] in indexed, "unknown_validation_finding")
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
        _check(_follows_finding(run, row["source_ref"], indexed[link["finding_id"]]), "verification_precedes_finding")
        observed = (result is not None and row.get("linkage") not in _UNOBSERVED_LINKAGES
                    and not _outcome_withheld(run, row))
        output.append({"finding_id": link["finding_id"], "verification_id": link["verification_id"],
            "association": "reviewer_supplied",
            "status": "recorded_check_observed" if observed else "recorded_attempt_linked", "verification": row})
    try:
        return cast("dict[str, Any]", copy_json({"schema_version": 1, "source": source, "links": output},
                    name="reviewed check facts", max_bytes=MAX_OUTPUT_BYTES, max_nodes=500_000, max_depth=24))
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise RecommendationValidationError("validation_evidence_limit") from None
