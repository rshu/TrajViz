"""Local reviewer opinions cannot alter or outlive their detector evidence."""
from __future__ import annotations

import copy
import json

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.workflow_finding_reviews import MAX_BYTES
from test_workflow_diagnostics import tool
from test_workflow_diagnostics_ui import _workflow


def test_overlay_round_trip_and_late_pages_keep_original_detector_evidence(tmp_path):
    run = _workflow()
    original = run.view("workflow_diagnostics").data
    first, late = (original["rows"][index]["id"] for index in (0, 23))
    now = "2026-12-02T09:30:00Z"
    reviews = tv.record_workflow_finding_review(
        run, first, decision="confirmed", reviewer="现场审核者", reason="Saw two reruns.", timestamp=now,
    )
    reviews = tv.record_workflow_finding_review(
        run, late, decision="needs_context", reviewer="Operator", reason="Environment history unavailable.", reviews=reviews,
    )
    reviews = tv.record_workflow_finding_review(
        run, first, decision="dismissed", reviewer="现场审核者", reason="Expected on the separate fixture runs.", reviews=reviews,
    )
    document = reviews.to_dict()
    assert len(document["reviews"]) == 2
    assert document["reviews"][0]["decision"] == "dismissed"
    jsonschema.Draft202012Validator(tv.workflow_finding_reviews_schema()).validate(document)
    path = tmp_path / "my-workflow-reviews.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    reopened = tv.read_workflow_finding_reviews_file(path)
    assert tv.validate_workflow_finding_reviews(run, reopened).to_dict() == document
    assert json.loads(path.read_bytes()) == reopened.to_dict()
    reviewed_view = run.view("workflow_diagnostics", reviews=reopened, offset=20, limit=10)
    schema = jsonschema.Draft202012Validator(tv.view_schema("workflow_diagnostics"))
    schema.validate(reviewed_view.to_dict())
    assert reviewed_view.data["rows"][3]["review_status"] == "needs_context"
    assert str(path) in reviewed_view._input_sources
    data = run.view("workflow_diagnostics", reviews=document).data
    assert data["rows"][0]["review"] == document["reviews"][0]
    assert data["rows"][1] == original["rows"][1]
    assert data["scope"] == original["scope"]
    assert data["coverage"] == original["coverage"]
    assert data["phases"] == original["phases"]
    assert data["rows"][0]["cause_status"] == "unknown"
    row = dict(data["rows"][0])
    row.pop("review")
    row["review_status"] = "unreviewed"
    assert row == original["rows"][0]
    assert run.view("workflow_diagnostics").data == original
    data["rows"][0]["review"]["reason"] = "Mutation of independent view copy"
    assert reopened.to_dict() == document


@pytest.mark.parametrize(("field", "value", "code"), [
    ("finding_id", "workflow-finding:" + "0" * 64, "finding_version_mismatch"),
    ("finding_sha256", "0" * 64, "finding_version_mismatch"),
    ("detector_version", 2, "finding_version_mismatch"),
    ("decision", "cause_proven", "invalid_reviews"),
    ("reviewer", "", "invalid_reviews"),
    ("reason", " ", "invalid_reviews"),
    ("reason", "x" * 1001, "invalid_reviews"),
    ("timestamp", "2026-02-30T09:30:00Z", "invalid_reviews"),
    ("tool", {"local_path": "/should-not-be-read"}, "invalid_reviews"),
])
def test_import_requires_the_entire_match(field, value, code):
    run = _workflow()
    ident = run.view("workflow_diagnostics").data["rows"][0]["id"]
    original = tv.record_workflow_finding_review(run, ident, decision="confirmed", reviewer="QA", reason="Observed.").to_dict()
    candidate = copy.deepcopy(original)
    candidate["reviews"][0][field] = value
    with pytest.raises(tv.WorkflowFindingReviewsError) as raised:
        run.view("workflow_diagnostics", reviews=candidate)
    assert raised.value.code == code
    assert original["reviews"][0]["decision"] == "confirmed"
    if field == "tool":
        with pytest.raises(jsonschema.ValidationError):
            jsonschema.Draft202012Validator(tv.workflow_finding_reviews_schema()).validate(candidate)


def test_source_mismatch_duplicates_and_unsafe_files_fail_closed(tmp_path):
    run = _workflow()
    ident = run.view("workflow_diagnostics").data["rows"][0]["id"]
    original = tv.record_workflow_finding_review(run, ident, decision="confirmed", reviewer="QA", reason="Observed.").to_dict()
    edited_steps = copy.deepcopy(run.steps)
    edited_steps[0]["text_preview"] = "Different source on the same number of steps"
    different_run = tv.Trajectory.from_steps(edited_steps, format=run.format)
    with pytest.raises(tv.WorkflowFindingReviewsError) as changed:
        tv.validate_workflow_finding_reviews(different_run, original)
    assert changed.value.code == "snapshot_mismatch"
    duplicate = copy.deepcopy(original)
    duplicate["reviews"].append({**duplicate["reviews"][0], "reason": "Edited"})
    with pytest.raises(tv.WorkflowFindingReviewsError) as collision:
        tv.WorkflowFindingReviews(duplicate)
    assert collision.value.code == "invalid_or_duplicate_finding"
    oversized = tmp_path / "oversized.json"
    oversized.write_bytes(b" " * (MAX_BYTES + 1))
    repeat = tmp_path / "repeat.json"
    repeat.write_text('{"type":1,"type":2}', encoding="utf-8")
    symlink = tmp_path / "link.json"
    symlink.symlink_to(repeat)
    for source in (oversized, repeat, symlink, tmp_path, "https://example.invalid/reviews.json"):
        with pytest.raises(tv.WorkflowFindingReviewsError) as rejected:
            tv.read_workflow_finding_reviews_file(source)
        assert rejected.value.code == "review_file_unavailable"


def test_review_repr_keeps_opinion_and_loaded_path_private(tmp_path):
    run = _workflow()
    ident = run.view("workflow_diagnostics").data["rows"][0]["id"]
    reviews = tv.record_workflow_finding_review(
        run, ident, decision="confirmed", reviewer="Private reviewer", reason="Private explanation.",
    )
    path = tmp_path / "private-review-path.json"
    path.write_text(json.dumps(reviews.to_dict()), encoding="utf-8")
    reopened = tv.read_workflow_finding_reviews_file(path)
    assert repr(reopened) == repr(reviews) == "WorkflowFindingReviews()"
    assert reopened.to_dict() == reviews.to_dict()


@pytest.mark.parametrize(("section", "field"), [("source", "step_count"), ("reviews", "detector_version")])
def test_review_integer_metadata_cannot_escape_typed_errors(section, field):
    run = _workflow()
    ident = run.view("workflow_diagnostics").data["rows"][0]["id"]
    original = tv.record_workflow_finding_review(run, ident, decision="confirmed", reviewer="QA", reason="Reviewed.")
    malformed = original.to_dict()
    target = malformed[section] if section == "source" else malformed[section][0]
    target[field] = 10**10_000
    with pytest.raises(tv.WorkflowFindingReviewsError) as error:
        tv.WorkflowFindingReviews(malformed)
    assert error.value.code == "invalid_reviews"


def test_native_default_parent_keeps_repeated_claude_root_calls_reviewable():
    root = {"session_id": "source-session", "parent_agent_id": ""}
    steps = [{**root, "role": "user", "text_preview": "Inspect."}]
    steps.extend({**root, "role": "assistant", "tool_calls": [tool()]} for _ in range(3))
    steps.append({**root, "role": "assistant", "agent": "child", "is_sub_agent": True,
                  "parent_session_id": "source-session", "tool_calls": [tool()]})
    run = tv.Trajectory.from_steps(steps, format="claude_code")
    row, = run.view("workflow_diagnostics").data["rows"]
    assert row["step_positions"] == [1, 2, 3]
    assert row["operation_ids"] == ["call:1:0", "call:2:0", "call:3:0"]
    review = tv.record_workflow_finding_review(run, row["id"], decision="confirmed", reviewer="QA", reason="Observed.")
    replay = tv.Trajectory.from_dict(run.to_dict())
    assert tv.validate_workflow_finding_reviews(replay, review).to_dict() == review.to_dict()
