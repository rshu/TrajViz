"""Inspect explicitly supplied SWE-bench report bytes without running a scorer."""
from __future__ import annotations

import hashlib
from typing import Any

from .._analysis_bundle_archive import BundleArchiveError, decode_bundle_json
from ..errors import TrajVizError

MAX_EVALUATOR_REPORT_BYTES = 4 * 1024 * 1024
MAX_EVALUATOR_REPORT_DEPTH = 12
MAX_EVALUATOR_REPORT_NODES = 100_000
MAX_EVALUATOR_TEST_IDS = 50_000
MAX_EVALUATOR_TEST_PREVIEW = 200
_KINDS = ("FAIL_TO_PASS", "PASS_TO_PASS")
_FLAGS = ("patch_is_None", "patch_exists", "patch_successfully_applied", "resolved", "infra_failure")
_CODES = frozenset({
    "invalid_evaluator_report_bytes", "evaluator_report_limit", "invalid_evaluator_report_json",
    "unsupported_evaluator_report", "ambiguous_evaluator_report", "invalid_evaluator_instance",
    "invalid_evaluator_report", "contradictory_evaluator_report", "invalid_evaluator_tests",
})


class EvaluatorReportError(TrajVizError, ValueError):
    """Fixed-safe report failure with a closed ``code`` and no source echo.

    Codes distinguish invalid bytes/JSON, limits, unsupported or ambiguous
    case shape, invalid instance/flags/tests, and contradictory report facts.
    No path, instance ID, test name or source payload appears in the message.
    """

    def __init__(self, code: str = "invalid_evaluator_report") -> None:
        self.code = code if code in _CODES else "invalid_evaluator_report"
        super().__init__("Invalid SWE-bench evaluator report.")


def _need(condition: bool, code: str = "invalid_evaluator_report") -> None:
    if not condition:
        raise EvaluatorReportError(code)


def _literal(value: Any, maximum: int, *, empty: bool = False) -> bool:
    return (isinstance(value, str) and len(value) <= maximum and (empty or bool(value.strip()))
            and not any(0xD800 <= ord(char) <= 0xDFFF or ord(char) == 0 for char in value))


def _case(document: Any) -> tuple[str, dict[str, Any]]:
    _need(isinstance(document, dict), "unsupported_evaluator_report")
    if any(key in document for key in (*_FLAGS, "tests_status")):
        identifier, record = document.get("instance_id"), document
    else:
        _need(len(document) == 1, "ambiguous_evaluator_report" if document else "unsupported_evaluator_report")
        identifier, record = next(iter(document.items()))
        _need(isinstance(record, dict), "unsupported_evaluator_report")
    _need(_literal(identifier, 512), "invalid_evaluator_instance")
    if "instance_id" in record:
        _need(record["instance_id"] == identifier and _literal(record["instance_id"], 512),
              "invalid_evaluator_instance")
    return identifier, record


def _tests(record: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "unavailable", "partitions": [], "total_test_ids": 0,
                              "returned_test_ids": 0, "omitted_test_ids": 0,
                              "expected_coverage": "not_supplied"}
    if "tests_status" not in record:
        return result
    source = record["tests_status"]
    _need(isinstance(source, dict), "invalid_evaluator_tests")
    seen: set[str] = set()
    for kind in _KINDS:
        group = source.get(kind)
        _need(isinstance(group, dict) and "success" in group and "failure" in group, "invalid_evaluator_tests")
        row: dict[str, Any] = {"kind": kind}
        for outcome in ("success", "failure"):
            values = group[outcome]
            _need(isinstance(values, list), "invalid_evaluator_tests")
            _need(result["total_test_ids"] + len(values) <= MAX_EVALUATOR_TEST_IDS, "evaluator_report_limit")
            for value in values:
                _need(_literal(value, 4096), "invalid_evaluator_tests")
                _need(value not in seen, "invalid_evaluator_tests")
                seen.add(value)
            preview = values[:MAX_EVALUATOR_TEST_PREVIEW]
            row.update({outcome: preview, outcome + "_count": len(values),
                        "omitted_" + outcome: len(values) - len(preview)})
            result["total_test_ids"] += len(values)
            result["returned_test_ids"] += len(preview)
        result["partitions"].append(row)
    result.update(status="reported", omitted_test_ids=result["total_test_ids"] - result["returned_test_ids"])
    return result


def inspect_swebench_report(data: bytes) -> dict[str, Any]:
    """Return bounded literal grading facts from one explicit report artifact.

    Accept exactly one keyed instance, or a bare record with ``instance_id``.
    JSON is strict finite UTF-8, with duplicate keys rejected, at most 4 MiB,
    depth 12, 100,000 JSON nodes and 50,000 known gating-test IDs. Each known
    success/failure list previews at most 200 IDs, with exact full counts.
    Other report fields and additional grading groups are inert and omitted.

    ``artifact_sha256`` hashes the original bytes, not reserialized JSON.
    ``reported_resolved`` remains the supplied boolean. Summary-only or empty
    resolution gates cannot establish a positive per-test result. Partitions
    retained on ungraded reports are marked ``withheld_ungraded``. A digest or
    recognized format never establishes authenticity, revision/patch identity,
    benchmark coverage, process exit, or association with a trajectory.
    This function performs no file, URL, process, repository or provider I/O.
    """
    _need(type(data) is bytes, "invalid_evaluator_report_bytes")
    _need(len(data) <= MAX_EVALUATOR_REPORT_BYTES, "evaluator_report_limit")
    try:
        document = decode_bundle_json(data, max_bytes=MAX_EVALUATOR_REPORT_BYTES,
                                      max_depth=MAX_EVALUATOR_REPORT_DEPTH, max_nodes=MAX_EVALUATOR_REPORT_NODES)
    except BundleArchiveError:
        raise EvaluatorReportError("invalid_evaluator_report_json") from None
    identifier, record = _case(document)
    for key in ("patch_successfully_applied", "resolved"):
        _need(type(record.get(key)) is bool)
    for key in ("patch_is_None", "patch_exists", "infra_failure"):
        _need(key not in record or type(record[key]) is bool)
    reason = record.get("infra_failure_reason")
    _need("infra_failure_reason" not in record or _literal(reason, 2048, empty=True))
    applied, resolved = record["patch_successfully_applied"], record["resolved"]
    missing = record.get("patch_is_None") is True or record.get("patch_exists") is False
    infra = record.get("infra_failure") is True
    _need(not (record.get("patch_is_None") is True and record.get("patch_exists") is True),
          "contradictory_evaluator_report")
    _need(not (missing and applied), "contradictory_evaluator_report")
    _need(not (resolved and (not applied or missing or infra)), "contradictory_evaluator_report")
    tests = _tests(record)
    failed = sum(row["failure_count"] for row in tests["partitions"])
    _need(not (resolved and failed), "contradictory_evaluator_report")
    codes = []
    if infra or missing or not applied:
        status = "infrastructure_failure" if infra else "missing_prediction" if missing else "patch_not_applied"
        if tests["status"] == "reported":
            tests["status"] = "withheld_ungraded"
            codes.append("reported_partitions_withheld_ungraded")
    elif tests["status"] == "unavailable":
        status = "summary_only"
        codes.append("per_test_results_not_recorded")
    else:
        f2p_count = tests["partitions"][0]["success_count"] + tests["partitions"][0]["failure_count"]
        status = "summary_only" if resolved and not f2p_count else "resolved" if resolved else "unresolved"
        if not tests["total_test_ids"]:
            codes.append("no_gating_tests_reported")
        elif not f2p_count:
            codes.append("no_fail_to_pass_tests_reported")
        if not resolved and not failed:
            codes.append("reported_verdict_not_explained_by_partitions")
    return {
        "artifact_sha256": hashlib.sha256(data).hexdigest(), "instance_id": identifier,
        "status": status, "authenticity": "unverified", "reported_resolved": resolved,
        "patch_is_none": record.get("patch_is_None"), "patch_exists": record.get("patch_exists"),
        "patch_applied": applied, "infrastructure_failure": record.get("infra_failure"),
        "infrastructure_reason": reason, "tests": tests, "reason_codes": codes,
    }
