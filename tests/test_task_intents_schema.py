"""Installed source-sidecar schema for reviewed within-request labels."""
from __future__ import annotations

import json
from importlib import resources

import pytest
from jsonschema import Draft202012Validator, ValidationError


@pytest.fixture(scope="module")
def schema():
    resource = resources.files("agent_trajviz").joinpath("schemas", "review", "task_intents.schema.json")
    value = json.loads(resource.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(value)
    return value


def document(*segments, step_count=2105):
    return {"type": "agent-trajviz-task-intents", "schema_version": 1,
            "source": {"snapshot_sha256": "a" * 64, "step_count": step_count}, "segments": list(segments)}


def segment(**changes):
    return {"id": "segment-1", "title": "Reviewer label", "prompt_position": 0,
            "step_positions": [1, 100, 2104], **changes}


@pytest.mark.parametrize("value", [document(), document(step_count=0), document(segment()),
                                  document(segment(id="A", title="一", step_positions=[0])),
                                  document(segment(id="0" + "_.-a" * 31 + "abc", title="x" * 120)),
                                  document(segment(title="  Literal 中文 <script>inert</script> 😀  ")),
                                  document(segment(prompt_position=99999, step_positions=[99999]), step_count=100000),
                                  document(*(segment(id=f"segment-{i + 1}", step_positions=[i]) for i in range(500)))])
def test_valid_closed_documents_and_boundaries(schema, value):
    Draft202012Validator(schema).validate(value)


def test_schema_allows_the_complete_bounded_position_universe(schema):
    value = document(segment(step_positions=list(range(100000))), step_count=100000)
    Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["sha256", "source_path", "source_ref", "session_id", "raw", "notes", "groups",
                                 "reviewer", "timestamp", "request_capture", "wait_capture", "outcome", "basis"])
def test_top_level_extra_data_and_authority_claims_are_rejected(schema, key):
    value = document(segment())
    value[key] = "not an input field"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["format", "source", "name", "path", "member_id", "trajectory_id", "sha256"])
def test_source_pin_is_exactly_two_fields(schema, key):
    value = document()
    value["source"][key] = "unselected source metadata"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["workflow_index", "task_id", "session_id", "thread_id", "message_id", "call_id",
                                 "source_ref", "raw_index", "body", "reviewer", "worker_policy", "tokens", "usage",
                                 "outcome", "efficacy", "intention_verified"])
def test_segments_cannot_gain_implicit_ownership_or_outcome_fields(schema, key):
    value = document(segment())
    value["segments"][0][key] = "not a source-sidecar field"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("bad", ["", "a" * 63, "a" * 65, "A" * 64, "g" * 64, "a" * 63 + "\n", 1, None])
def test_snapshot_requires_exact_lowercase_sha256(schema, bad):
    value = document()
    value["source"]["snapshot_sha256"] = bad
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("bad", [-1, 100001, True, "2105", 1.5, None])
def test_step_count_is_a_bounded_integer(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(step_count=bad))


@pytest.mark.parametrize("bad", [-1, 100000, True, "2104", 0.25, None])
@pytest.mark.parametrize("field", ["prompt_position", "step_positions"])
def test_parent_and_row_coordinates_have_same_bounded_integer_contract(schema, bad, field):
    changes = {field: [bad] if field == "step_positions" else bad}
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(segment(**changes)))


@pytest.mark.parametrize("bad", [[], [1, 1], "1,2", None, {}, [0] * 100001])
def test_explicit_position_list_is_nonempty_unique_and_bounded(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(segment(step_positions=bad)))


@pytest.mark.parametrize("bad", ["", "a" * 129, "-segment", "_segment", ".segment", "segment/path", "segment:id",
                                 "segment id", "segment\n", "中文", "<script>", 1, None])
def test_ids_match_safe_local_identifier_contract(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(segment(id=bad)))


@pytest.mark.parametrize("bad", ["", " ", "\t", "\n", "x" * 121, "bad\x00title", "bad\x1ftitle",
                                 "bad\x7ftitle", "bad\ud800title", "bad\udffftitle", 1, None])
def test_titles_are_nonblank_literal_unicode_without_controls(schema, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(segment(title=bad)))


@pytest.mark.parametrize("key", ["type", "schema_version", "source", "segments"])
def test_envelope_required_fields(schema, key):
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


@pytest.mark.parametrize("key", ["id", "title", "prompt_position", "step_positions"])
def test_segment_required_fields(schema, key):
    value = segment()
    del value[key]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(value))


@pytest.mark.parametrize("value", [document(*[segment()] * 501), document(None),
                                  {"type": "agent-trajviz-task-intents", "schema_version": 2,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "segments": []},
                                  {"type": "agent-trajviz-task-intents", "schema_version": True,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "segments": []},
                                  {"type": "agent-trajviz-task-definitions", "schema_version": 1,
                                   "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "segments": []},
                                  {"type": "agent-trajviz-task-intents", "schema_version": 1,
                                   "source": [], "segments": []}])
def test_document_type_version_container_and_segment_limit(schema, value):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)
