"""The installed bookmark schema stays closed and source-coordinate based."""
from __future__ import annotations

import json
from importlib import resources

import pytest
from jsonschema import Draft202012Validator, ValidationError

import agent_trajviz as tv
from agent_trajviz.insight.workflow_bookmarks import (
    WorkflowBookmarksError,
    create_workflow_bookmarks,
    read_workflow_bookmarks,
    save_workflow_bookmark,
    validate_workflow_bookmarks,
    workflow_bookmarks_schema,
)


@pytest.fixture(scope="module")
def schema():
    resource = resources.files("agent_trajviz").joinpath("schemas", "navigation", "workflow_bookmarks.schema.json")
    value = json.loads(resource.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(value)
    return value


def document(*bookmarks, step_count=2105):
    return {"type": "agent-trajviz-workflow-bookmarks", "schema_version": 1,
            "source": {"snapshot_sha256": "a" * 64, "step_count": step_count}, "bookmarks": list(bookmarks)}


def bookmark(**changes):
    return {"id": "bookmark-1", "step_position": 2104, "title": "Inspect the selected step", **changes}


@pytest.mark.parametrize("value", [document(), document(step_count=0), document(bookmark()),
                                  document(bookmark(id="A", title="一")),
                                  document(bookmark(id="0" + "_.-a" * 31 + "abc", title="x" * 120)),
                                  document(bookmark(title="  Literal 中文 <script>inert</script> 😀  ")),
                                  document(bookmark(step_position=99999), step_count=100000),
                                  document(*(bookmark(id=f"bookmark-{i + 1}", step_position=i) for i in range(500)))])
def test_valid_closed_documents_and_limits(schema, value):
    Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["sha256", "source_path", "source_ref", "session_id", "raw", "notes", "revisions",
                                 "reviewer", "timestamp", "request_capture", "wait_capture", "outcome"])
def test_undocumented_top_level_source_or_review_data_is_rejected(schema, key):
    value = document(bookmark())
    value[key] = "not a bookmark field"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["format", "source", "name", "path", "member_id", "trajectory_id", "sha256"])
def test_source_binding_has_only_two_documented_fields(schema, key):
    value = document()
    value["source"][key] = "unselected metadata"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["workflow_index", "session_id", "thread_id", "message_id", "call_id", "member_id",
                                 "json_pointer", "source_ref", "raw_index", "body", "reviewer", "timestamp", "outcome"])
def test_bookmark_does_not_silently_add_native_identity_or_evidence(schema, key):
    value = document(bookmark())
    value["bookmarks"][0][key] = "not a bookmark field"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("bad", ["", "A" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 63 + "\n", 1, None])
def test_snapshot_requires_exact_lowercase_sha256(schema, bad):
    value = document()
    value["source"]["snapshot_sha256"] = bad
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("bad", [-1, 100001, True, "2105", 1.5, None])
def test_source_step_count_has_bounded_integer_type(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(step_count=bad))


@pytest.mark.parametrize("bad", [-1, 100000, True, "2104", 0.25, None])
def test_position_is_a_nonnegative_bounded_coordinate(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(bookmark(step_position=bad)))


@pytest.mark.parametrize("bad", ["", "a" * 129, "-bookmark", "_bookmark", ".bookmark", "bookmark/path", "bookmark:id",
                                 "bookmark id", "bookmark\n", "中文", "<script>", 1, None])
def test_ids_match_the_pure_safe_local_identifier_contract(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(bookmark(id=bad)))


@pytest.mark.parametrize("bad", ["", " ", "\t", "\n", "x" * 121, "bad\x00title", "bad\x1ftitle",
                                 "bad\x7ftitle", "bad\ud800title", "bad\udffftitle", 1, None])
def test_titles_are_short_nonblank_literal_unicode_without_controls(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(bookmark(title=bad)))


@pytest.mark.parametrize("key", ["type", "schema_version", "source", "bookmarks"])
def test_top_level_required_fields(schema, key):
    value = document()
    del value[key]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["snapshot_sha256", "step_count"])
def test_binding_required_fields(schema, key):
    value = document()
    del value["source"][key]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["id", "step_position", "title"])
def test_bookmark_required_fields(schema, key):
    value = bookmark()
    del value[key]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(value))


@pytest.mark.parametrize("value", [document(*[bookmark()] * 501), document(None),
                                  {"type": "agent-trajviz-workflow-bookmarks", "schema_version": 2,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "bookmarks": []},
                                  {"type": "agent-trajviz-workflow-bookmarks", "schema_version": True,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "bookmarks": []},
                                  {"type": "agent-trajviz-review-notes", "schema_version": 1,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "bookmarks": []},
                                  {"type": "agent-trajviz-workflow-bookmarks", "schema_version": 1,
                                   "source": [], "bookmarks": []}])
def test_wrong_document_type_version_container_and_count_fail(schema, value):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


def test_actual_late_position_sidecar_conforms_without_copying_source_text(schema):
    run = tv.Trajectory.from_steps([
        {"role": "assistant", "parts": [{"type": "text", "text": "CONTROLLED_UNSELECTED_BODY"}],
         "session_id": "CONTROLLED_NATIVE_ID"} for _ in range(2105)])
    empty = create_workflow_bookmarks(run)
    saved = save_workflow_bookmark(run, empty, step_position=2104, title="  Inspect 中文 <literal> 😀  ")
    payload = saved.to_json_bytes()
    value = json.loads(payload)
    Draft202012Validator(schema).validate(value)
    assert value["bookmarks"] == [{"id": "bookmark-1", "step_position": 2104, "title": "  Inspect 中文 <literal> 😀  "}]
    assert empty.to_dict()["bookmarks"] == []
    assert b"CONTROLLED_UNSELECTED_BODY" not in payload and b"CONTROLLED_NATIVE_ID" not in payload
    assert read_workflow_bookmarks(run, payload).to_dict() == value


def test_public_schema_accessor_matches_installed_resource_and_is_defensive(schema):
    assert workflow_bookmarks_schema() == schema
    first = workflow_bookmarks_schema()
    first["properties"].clear()
    assert workflow_bookmarks_schema() == schema


@pytest.mark.parametrize("change", ["duplicate_id", "position_outside_declared_count"])
def test_cross_field_conditions_are_enforced_by_pure_validation(schema, change):
    run = tv.Trajectory.from_steps([{"role": "assistant", "parts": []} for _ in range(2)])
    saved = save_workflow_bookmark(run, create_workflow_bookmarks(run), step_position=0, title="Controlled")
    value = saved.to_dict()
    if change == "duplicate_id":
        value["bookmarks"].append({"id": "bookmark-1", "step_position": 1, "title": "Another title"})
    else:
        value["bookmarks"][0]["step_position"] = 2
    # JSON Schema describes the closed local data shape. Exact uniqueness,
    # loaded-source identity and position<count are runtime relationships.
    Draft202012Validator(schema).validate(value)
    with pytest.raises(WorkflowBookmarksError):
        validate_workflow_bookmarks(run, value)
