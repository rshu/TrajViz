"""Independent reports bind only to an exact native evaluator receipt."""
from __future__ import annotations

import copy
import hashlib
import json

from gradio_client import Client
from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.ui.local_artifact_upload import LocalArtifactUpload
from test_analysis_bundle_ui import _upload
from test_artifact_inspection_ui import mounted_dashboard as mounted_dashboard
from test_evaluator_receipt import native_opencode_document, receipt, tool
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def report_bytes(*, resolved=False, instance="controlled__project-123"):
    passing, failing = (["test_修复"], []) if resolved else ([], ["test_修复 <literal>"])
    return json.dumps({instance: {"patch_successfully_applied": True, "resolved": resolved,
        "tests_status": {"FAIL_TO_PASS": {"success": passing, "failure": failing},
                         "PASS_TO_PASS": {"success": ["test_baseline"], "failure": []}}}}, ensure_ascii=False).encode()


def native_session(path, data, *, instance="controlled__project-123", with_prompt=True, duplicate=False):
    digest = hashlib.sha256(data).hexdigest()
    operation = tool(state={"scorer_receipt": receipt(instance_id=instance, report_sha256=digest)})
    doc = native_opencode_document(operation)
    if with_prompt:
        doc["messages"].insert(0, {"info": {"id": "controlled-user", "role": "user", "sessionID": "controlled-native"},
                                   "parts": [{"type": "text", "text": "Check the recorded patch and tests."}]})
    if duplicate:
        original = copy.deepcopy(doc["messages"][-1])
        original["info"]["id"] = "duplicate-evaluator"
        original["parts"][0]["callID"] = "duplicate-call"
        doc["messages"].append(original)
    path.write_text(json.dumps(doc), encoding="utf-8")
    return tv.load(path)


def test_native_binding_matches_received_bytes_and_stays_independent_of_process(tmp_path):
    data = report_bytes()
    source = tmp_path / "trajectory.json"
    run = native_session(source, data)
    before = run.to_dict(include_raw=True)
    original = run.view("session_tasks").to_dict()
    value = tv.link_swebench_report(run, data)
    binding = value["binding"]
    assert binding["status"] == "linked" and binding["reason"] is None
    assert len(binding["snapshot_sha256"]) == 64
    assert binding["verification"]["call_position"] == binding["verification"]["result_position"] == 1
    assert binding["verification"]["process"]["exit_code"] == 0
    assert binding["task"]["prompt_position"] == 0
    assert binding["evaluated_state"] == {"basis": "recorded_base_revision_and_patch", "repository_id": "controlled/project",
                                          "base_revision": "b" * 40, "patch_sha256": "c" * 64}
    assert value["report"]["status"] == "unresolved" and value["report"]["authenticity"] == "unverified"
    assert value["report"]["artifact_sha256"] != binding["verification"]["receipt_sha256"]
    assert tv.link_swebench_report(run, data + b"\n")["binding"]["reason"] == "no_matching_recorded_receipt"
    assert run.to_dict(include_raw=True) == before
    assert run.view("session_tasks").to_dict() == original
    source.unlink()
    for include_raw in (False, True):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
        assert tv.link_swebench_report(replay, data) == value


@pytest.mark.parametrize("options,reason", [
    ({"instance": "different-instance"}, "recorded_instance_mismatch"),
    ({"with_prompt": False}, "request_ownership_unavailable"),
    ({"duplicate": True}, "ambiguous_recorded_receipt"),
])
def test_workflow_link_requires_a_unique_exact_result_and_task(tmp_path, options, reason):
    data = report_bytes(resolved=True)
    run = native_session(tmp_path / "trajectory.json", data, **options)
    out = tv.link_swebench_report(run, data)
    assert out["report"]["status"] == "resolved"
    assert out["binding"]["status"] == "unbound" and out["binding"]["reason"] == reason
    assert out["binding"]["verification"] is None
    assert out["binding"]["task"] is None


def test_receipt_schema_conforms_to_strict_runtime_contract():
    schema = tv.swebench_result_receipt_schema()
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    assert validator.is_valid(receipt())
    assert not validator.is_valid(receipt(instance_id="trailing\n"))
    assert not validator.is_valid(receipt(report_sha256="f" * 63))
    assert not validator.is_valid(receipt(repository_id="https://example.invalid/repo"))
    assert not validator.is_valid(receipt(undeclared="field"))


def test_served_evaluator_report_links_exact_bytes_and_clears_on_replacement(tasks_dashboard, tmp_path):
    data = report_bytes()
    source = tmp_path / "with-receipt.json"
    native_session(source, data)
    report = tmp_path / "report.json"
    report.write_bytes(data)
    app = tasks_dashboard
    client, other = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    _load(app, client, source)
    _load(app, other, source)
    original = _download(app, client)[2]["data"]

    def inspect(browser, path):
        result = _session_review(app, browser, "inspect_evaluator_report", {"evaluator-report-file": _upload(browser, path)})
        return result["evaluator-report-result"]

    linked = inspect(client, report)
    assert "Evaluator reported unresolved" in linked and "Linked to a recorded evaluator result" in linked
    assert "Recorded process exit code 0" in linked and "Report origin is unverified." in linked
    assert "test_修复 &lt;literal&gt;" in linked and "<literal>" not in linked
    assert "#tv-position-0" in linked and "#tv-position-1" in linked
    assert _download(app, client)[2]["data"] == original

    report.write_bytes(data + b"\n")
    different = inspect(other, report)
    assert "No exact evaluator report receipt was found" in different
    assert "Linked to a recorded evaluator result" not in different
    report.write_bytes(b'{"private <script>":1,"private <script>":2}')
    invalid = inspect(other, report)
    assert "Choose a supported local SWE-bench report" in invalid and "<script>" not in invalid
    assert _load(app, client, source)["evaluator-report-result"] == ""
    assert translate("Linked to a recorded evaluator result", "zh-CN") == "已关联到会话中的评估结果"
    validate_catalog()


def test_mounted_evaluator_accepts_a_selected_local_report(mounted_dashboard, tmp_path):
    app, client = mounted_dashboard
    assert not app.has_launched
    panel_upload = next(block for block in app.blocks.values()
                        if getattr(block, "elem_id", None) == "evaluator-report-file")
    assert isinstance(panel_upload, LocalArtifactUpload)
    data = report_bytes()
    source = tmp_path / "recorded-evaluator.json"
    native_session(source, data)
    report = tmp_path / "review-report.json"
    report.write_bytes(data)
    _load(app, client, source)
    inspected = _session_review(app, client, "inspect_evaluator_report", {"evaluator-report-file": _upload(client, report)})
    assert "Linked to a recorded evaluator result" in inspected["evaluator-report-result"]
