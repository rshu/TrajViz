"""Strict single-case report facts remain separate from process and authenticity."""
from __future__ import annotations

import builtins
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess

import pytest

from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import evaluator_report as reports


def partitions(success=("test_resolution",), failure=(), p2p_success=("test_maintenance",), p2p_failure=()):
    return {"FAIL_TO_PASS": {"success": list(success), "failure": list(failure)},
            "PASS_TO_PASS": {"success": list(p2p_success), "failure": list(p2p_failure)}}


def record(**changes):
    result = {"patch_is_None": False, "patch_exists": True, "patch_successfully_applied": True,
              "resolved": True, "infra_failure": False, "tests_status": partitions()}
    result.update(changes)
    return result


def raw(value=None, *, instance="controlled__case-1", indent=None):
    return json.dumps({instance: record() if value is None else value}, ensure_ascii=False, indent=indent).encode("utf-8")


def inspect(value=None, **kwargs):
    return reports.inspect_swebench_report(raw(value, **kwargs))


def rejected(data, code):
    with pytest.raises(reports.EvaluatorReportError) as caught:
        reports.inspect_swebench_report(data)
    error = caught.value
    assert isinstance(error, ValueError) and isinstance(error, TrajVizError)
    assert error.code == code and str(error) == "Invalid SWE-bench evaluator report."
    assert "CONTROLLED_PRIVATE" not in str(error) and "CONTROLLED_PRIVATE" not in repr(error)


def test_keyed_report_and_bare_explicit_instance_preserve_literal_facts():
    value = record(tests_status=partitions(success=("test_原文[😀]",), p2p_success=("test_<literal>",)))
    first = raw(value, instance="controlled__中文-1")
    keyed = reports.inspect_swebench_report(first)
    bare = reports.inspect_swebench_report(json.dumps({**value, "instance_id": "controlled__中文-1"}, ensure_ascii=False).encode())
    assert keyed["status"] == bare["status"] == "resolved"
    assert keyed["instance_id"] == bare["instance_id"] == "controlled__中文-1"
    assert keyed["artifact_sha256"] == hashlib.sha256(first).hexdigest()
    assert keyed["tests"] == bare["tests"] and keyed["tests"]["expected_coverage"] == "not_supplied"
    assert keyed["tests"]["partitions"][0]["success"] == ["test_原文[😀]"]
    assert keyed["tests"]["partitions"][1]["success"] == ["test_<literal>"]
    assert keyed["authenticity"] == "unverified"
    assert keyed["reported_resolved"] is True and keyed["patch_applied"] is True


def test_byte_sha_distinguishes_whitespace_even_when_all_facts_agree():
    a, b = reports.inspect_swebench_report(raw()), reports.inspect_swebench_report(raw(indent=2))
    assert a.pop("artifact_sha256") != b.pop("artifact_sha256") and a == b


def test_additional_report_fields_and_grading_groups_do_not_hide_known_gates():
    value = record(extra={"opaque": "CONTROLLED_PRIVATE_NEVER_PROJECTED"},
                   tests_status={**partitions(), "FAIL_TO_FAIL": {"success": [], "failure": ["not_a_gating_failure"]},
                                 "FUTURE_GROUP": {"arbitrary": [True, None]}})
    value["tests_status"]["FAIL_TO_PASS"]["opaque"] = {"ignored": True}
    output = inspect(value)
    assert output["status"] == "resolved"
    assert [row["kind"] for row in output["tests"]["partitions"]] == ["FAIL_TO_PASS", "PASS_TO_PASS"]
    assert "CONTROLLED_PRIVATE" not in json.dumps(output) and "not_a_gating_failure" not in json.dumps(output)


@pytest.mark.parametrize(("value", "status"), [
    (record(resolved=False, tests_status=partitions(success=(), failure=("test_resolution",))), "unresolved"),
    (record(resolved=False, tests_status=partitions(p2p_success=(), p2p_failure=("test_maintenance",))), "unresolved"),
    (record(resolved=False, patch_successfully_applied=False, infra_failure=True,
            infra_failure_reason="容器未启动 <literal>"), "infrastructure_failure"),
    (record(resolved=False, patch_successfully_applied=True, infra_failure=True), "infrastructure_failure"),
    (record(resolved=False, patch_successfully_applied=False, patch_is_None=True, patch_exists=False), "missing_prediction"),
    (record(resolved=False, patch_successfully_applied=False, patch_exists=False), "missing_prediction"),
    (record(resolved=False, patch_successfully_applied=False), "patch_not_applied"),
])
def test_recorded_grading_states_are_not_process_exit_mappings(value, status):
    value.update(exit_code=0, status="passed", stdout="All tests passed")
    result = inspect(value)
    assert result["status"] == status and result["reported_resolved"] is False
    assert "exit_code" not in result and "stdout" not in result
    if status in {"infrastructure_failure", "missing_prediction", "patch_not_applied"}:
        assert result["tests"]["status"] == "withheld_ungraded"
        assert result["tests"]["total_test_ids"] == 2
        assert result["reason_codes"] == ["reported_partitions_withheld_ungraded"]


def test_literal_infrastructure_reason_and_missing_flag_remain_distinct():
    value = record(resolved=False, patch_successfully_applied=False, infra_failure=True,
                   infra_failure_reason="容器未启动 <literal>")
    result = inspect(value)
    assert result["infrastructure_failure"] is True and result["infrastructure_reason"] == "容器未启动 <literal>"
    value.pop("infra_failure")
    value.pop("infra_failure_reason")
    result = inspect(value)
    assert result["infrastructure_failure"] is None and result["infrastructure_reason"] is None
    assert result["status"] == "patch_not_applied"


@pytest.mark.parametrize("resolved", [True, False])
def test_valid_summary_only_is_inspectable_without_fabricated_partitions(resolved):
    value = record(resolved=resolved)
    value.pop("tests_status")
    result = inspect(value)
    assert result["status"] == "summary_only" and result["reported_resolved"] is resolved
    assert result["tests"] == {"status": "unavailable", "partitions": [], "total_test_ids": 0,
                               "returned_test_ids": 0, "omitted_test_ids": 0, "expected_coverage": "not_supplied"}
    assert result["reason_codes"] == ["per_test_results_not_recorded"]


def test_empty_resolution_gates_never_manufacture_positive_test_observations():
    result = inspect(record(tests_status=partitions(success=(), p2p_success=())))
    assert result["reported_resolved"] is True and result["status"] == "summary_only"
    assert result["tests"]["status"] == "reported" and result["tests"]["total_test_ids"] == 0
    assert result["reason_codes"] == ["no_gating_tests_reported"]
    result = inspect(record(tests_status=partitions(success=())))
    assert result["status"] == "summary_only" and result["reason_codes"] == ["no_fail_to_pass_tests_reported"]


def test_unexplained_false_verdict_is_retained_without_regrading_it_true():
    result = inspect(record(resolved=False))
    assert result["status"] == "unresolved" and result["reported_resolved"] is False
    assert result["reason_codes"] == ["reported_verdict_not_explained_by_partitions"]


def test_reported_partition_preview_preserves_exact_full_counts_and_order():
    success = ["test_中文_" + str(i) for i in range(205)]
    failure = ["failure_" + str(i) for i in range(207)]
    result = inspect(record(resolved=False, tests_status=partitions(success, failure)))
    row = result["tests"]["partitions"][0]
    assert row == {"kind": "FAIL_TO_PASS", "success": success[:200], "failure": failure[:200],
                   "success_count": 205, "failure_count": 207, "omitted_success": 5, "omitted_failure": 7}
    assert result["tests"]["total_test_ids"] == 413 and result["tests"]["returned_test_ids"] == 401
    assert result["tests"]["omitted_test_ids"] == 12


@pytest.mark.parametrize("value", [
    record(resolved=True, patch_successfully_applied=False),
    record(resolved=True, infra_failure=True),
    record(patch_is_None=True, patch_exists=True),
    record(resolved=False, patch_exists=False),
    record(tests_status=partitions(success=(), failure=("failed_gate",))),
    record(tests_status=partitions(p2p_success=(), p2p_failure=("failed_gate",))),
])
def test_contradictory_positive_and_patch_flags_are_rejected(value):
    rejected(raw(value), "contradictory_evaluator_report")


@pytest.mark.parametrize("key", ["patch_successfully_applied", "resolved"])
def test_required_boolean_flags_are_not_guessed(key):
    value = record()
    value.pop(key)
    rejected(raw(value), "invalid_evaluator_report")


@pytest.mark.parametrize("key", ["patch_is_None", "patch_exists", "patch_successfully_applied", "resolved", "infra_failure"])
@pytest.mark.parametrize("value", [0, 1, "true", None])
def test_flag_types_are_strict(key, value):
    rejected(raw(record(**{key: value})), "invalid_evaluator_report")


@pytest.mark.parametrize("value", [None, 1, [], "x" * 2049])
def test_infra_reason_is_bounded_literal_text(value):
    rejected(raw(record(infra_failure_reason=value)), "invalid_evaluator_report")


@pytest.mark.parametrize("value", [None, [], {}, {"FAIL_TO_PASS": {"success": [], "failure": []}},
    {"FAIL_TO_PASS": {"success": [], "failure": None}, "PASS_TO_PASS": {"success": [], "failure": []}},
    partitions(success=("duplicate", "duplicate")), partitions(success=("both",), failure=("both",)),
    partitions(success=("cross",), p2p_success=("cross",)), partitions(success=(1,)),
    partitions(success=(" ",)), partitions(success=("x" * 4097,)), partitions(success=("a\x00b",)),
])
def test_malformed_or_ambiguous_test_partitions_are_rejected(value):
    rejected(raw(record(tests_status=value)), "invalid_evaluator_tests")


@pytest.mark.parametrize(("value", "code"), [
    ([], "unsupported_evaluator_report"), ({}, "unsupported_evaluator_report"),
    ({"case-a": record(), "case-b": record()}, "ambiguous_evaluator_report"),
    ({"case-a": "CONTROLLED_PRIVATE_BODY"}, "unsupported_evaluator_report"),
    (record(), "invalid_evaluator_instance"),
    ({"case-a": record(instance_id="case-b")}, "invalid_evaluator_instance"),
    ({"": record()}, "invalid_evaluator_instance"),
    ({"case-a": record(instance_id=123)}, "invalid_evaluator_instance"),
])
def test_exact_case_selection_does_not_guess_from_filename_or_first_key(value, code):
    rejected(json.dumps(value).encode(), code)


@pytest.mark.parametrize("data", [b'', b'not json', b'{', b'{"case":NaN}', b'{"case":Infinity}',
    b'{"case":1e999}', b'{"case":{},"case":{}}', b'{"case":{"resolved":false,"resolved":true}}',
    b'{"case":"\xff"}', b'{"case":"\\ud800"}'])
def test_json_is_finite_unique_utf8_and_errors_echo_no_source(data):
    rejected(data, "invalid_evaluator_report_json")


@pytest.mark.parametrize("data", [None, "CONTROLLED_PRIVATE_PATH.json", bytearray(b'{}'), memoryview(b'{}')])
def test_input_is_explicit_bytes_only(data):
    rejected(data, "invalid_evaluator_report_bytes")


def test_limits_apply_before_unbounded_decoding_or_test_preview(monkeypatch):
    assert reports.MAX_EVALUATOR_REPORT_BYTES == 4 * 1024 * 1024
    data = raw(record())
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_BYTES", len(data) - 1)
    rejected(data, "evaluator_report_limit")
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_BYTES", len(data))
    assert reports.inspect_swebench_report(data)["status"] == "resolved"
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_NODES", 10)
    rejected(data, "invalid_evaluator_report_json")
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_NODES", 100000)
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_DEPTH", 2)
    rejected(data, "invalid_evaluator_report_json")


def test_total_known_test_id_budget_is_not_bypassed_by_preview(monkeypatch):
    monkeypatch.setattr(reports, "MAX_EVALUATOR_TEST_IDS", 3)
    rejected(raw(record(tests_status=partitions(success=("a", "b", "c"), p2p_success=("d",)))), "evaluator_report_limit")


def test_opaque_extra_fields_obey_global_decode_limits(monkeypatch):
    monkeypatch.setattr(reports, "MAX_EVALUATOR_REPORT_DEPTH", 5)
    rejected(raw(record(opaque=[[[[[["CONTROLLED_PRIVATE_BODY"]]]]]])), "invalid_evaluator_report_json")


def test_api_is_inert_does_not_mutate_inputs_and_returns_independent_copies(monkeypatch):
    value = record(report_path="/inert/not/read", url="https://invalid.example/no-fetch")
    before = deepcopy(value)
    data = raw(value)

    def forbidden(*args, **kwargs):
        raise AssertionError("No source, URL, provider or process access")

    for owner, name in ((builtins, "open"), (io, "open"), (Path, "open"), (Path, "read_bytes"), (Path, "read_text"),
                        (socket, "create_connection"), (socket.socket, "connect"), (subprocess, "run"), (subprocess, "Popen")):
        monkeypatch.setattr(owner, name, forbidden)
    result = reports.inspect_swebench_report(data)
    result["tests"]["partitions"][0]["success"].clear()
    assert inspect(value)["tests"]["partitions"][0]["success"] == ["test_resolution"]
    assert value == before


def test_unrecognized_error_codes_never_echo_caller_text():
    error = reports.EvaluatorReportError("CONTROLLED_PRIVATE_UNKNOWN_CODE")
    assert error.code == "invalid_evaluator_report" and "CONTROLLED_PRIVATE" not in str(error)
