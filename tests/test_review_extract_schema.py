"""The shipped share document is closed and distinct from source recordings."""
from __future__ import annotations

import copy
import json
from importlib import resources
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

import agent_trajviz as tv
from agent_trajviz._redact import redact
from agent_trajviz.review_extract import prepare_review_extract


@pytest.fixture(scope="module")
def schema():
    # Package resources also work for an installed wheel; do not rely on the
    # tests directory or an editable checkout's filesystem layout.
    resource = resources.files("agent_trajviz").joinpath("schemas", "review", "review_extract.schema.json")
    result = json.loads(resource.read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(result)
    return result


def document(*rows):
    return {"type": "agent-trajviz-review-extract", "schema_version": 1, "excerpts": list(rows)}


def excerpt(**changes):
    return {"step_position": 2104, "part_index": 2, "role": "assistant", "text": "Controlled visible 中文 text", **changes}


@pytest.mark.parametrize("value", [document(), document(excerpt()), document(excerpt(role="user", text="")),
                                  document(excerpt(role="task")),
                                  document(excerpt(text='Literal <script>not executed</script>\n中文 😀')),
                                  document(excerpt(step_position=2**53 - 1, part_index=2**53 - 1)),
                                  document(excerpt(text="x" * 100_000)),
                                  document(*(excerpt(step_position=position) for position in range(250)))])
def test_valid_closed_documents_and_explicit_boundaries(schema, value):
    Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["source", "sha256", "snapshot_sha256", "source_path", "source_ref", "session_id",
                                 "metadata", "raw", "notes", "request_capture", "wait_capture", "privacy"])
def test_top_level_unselected_source_and_status_fields_are_rejected(schema, key):
    value = document(excerpt())
    value[key] = "not part of the shared contract"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key", ["id", "session_id", "thread_id", "message_id", "call_id", "member_id", "json_pointer",
                                 "source_ref", "source_path", "sha256", "digest", "role_label", "metadata", "tool_calls"])
def test_excerpt_cannot_gain_implicit_provenance_or_extra_data(schema, key):
    value = document(excerpt())
    value["excerpts"][0][key] = "not selected"
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


@pytest.mark.parametrize("key,bad", [("step_position", -1), ("part_index", -1),
                                     ("step_position", True), ("part_index", False),
                                     ("step_position", 0.5), ("part_index", "2"),
                                     ("step_position", 2**53), ("part_index", 2**53),
                                     ("role", "system"), ("role", "tool"), ("role", "developer"),
                                     ("role", None), ("text", None), ("text", {"nested": "value"}),
                                     ("text", ["text"]), ("text", "x" * 100_001)])
def test_invalid_row_types_roles_and_bounds_are_rejected(schema, key, bad):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(excerpt(**{key: bad})))


@pytest.mark.parametrize("key", ["step_position", "part_index", "role", "text"])
def test_every_named_excerpt_field_is_required(schema, key):
    value = excerpt()
    del value[key]
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(document(value))


@pytest.mark.parametrize("value", [{"schema_version": 1, "excerpts": []},
                                  {"type": "agent-trajviz-review-extract", "excerpts": []},
                                  {"type": "agent-trajviz-review-extract", "schema_version": 1},
                                  {"type": "agent-trajviz-trajectory", "schema_version": 1, "excerpts": []},
                                  {"type": "agent-trajviz-review-extract", "schema_version": True, "excerpts": []},
                                  {"type": "agent-trajviz-review-extract", "schema_version": 2, "excerpts": []},
                                  document(*[excerpt()] * 251),
                                  {"type": "agent-trajviz-review-extract", "schema_version": 1, "excerpts": {}},
                                  document(None)])
def test_missing_layout_or_unsupported_version_is_rejected(schema, value):
    with pytest.raises(ValidationError):
        Draft202012Validator(schema).validate(value)


def test_masking_expansion_above_source_field_limit_still_fits_output_schema(schema):
    chunk = "Authorization: Bearer a1b2c3d4\n"
    source = chunk * (50_000 // len(chunk))
    masked, matches = redact(source)
    assert len(source) <= 50_000 < len(masked) <= 100_000
    assert matches and "a1b2c3d4" not in masked
    Draft202012Validator(schema).validate(document(excerpt(text=masked)))


def test_actual_prepared_extract_uses_only_the_documented_four_fields(schema):
    run = tv.Trajectory.from_steps([
        {"role": "user", "session_id": "UNSELECTED_SOURCE_ID", "text_preview": "UNSELECTED_PREVIEW",
         "parts": [{"type": "text", "text": "Selected visible 简体中文"}],
         "extension": {"value": "UNSELECTED_EXTENSION"}},
        {"role": "assistant", "parts": [{"type": "text", "text": "Authorization: Bearer a1b2c3d4"}]}])
    before = copy.deepcopy(run.to_dict(include_raw=True))
    plan = prepare_review_extract(run, fields=[(0, 0), (1, 0)])
    payload = plan.to_json_bytes()
    value = json.loads(payload)
    Draft202012Validator(schema).validate(value)
    assert set(value) == {"type", "schema_version", "excerpts"}
    assert all(set(row) == {"step_position", "part_index", "role", "text"} for row in value["excerpts"])
    assert all(marker.encode() not in payload for marker in
               ("UNSELECTED_SOURCE_ID", "UNSELECTED_PREVIEW", "UNSELECTED_EXTENSION", "a1b2c3d4"))
    assert "Selected visible 简体中文" in payload.decode()
    assert run.to_dict(include_raw=True) == before


def test_prepared_sub_agent_prompt_validates_with_the_task_role(schema):
    path = Path(__file__).parent / "fixtures" / "claude_current" / "session-current.jsonl"
    value = json.loads(prepare_review_extract(tv.load(path), fields=[(0, 0), (2, 0)]).to_json_bytes())
    Draft202012Validator(schema).validate(value)
    assert [row["role"] for row in value["excerpts"]] == ["user", "task"]


def test_review_extract_does_not_masquerade_as_a_reloadable_trajectory(schema):
    value = document(excerpt())
    Draft202012Validator(schema).validate(value)
    with pytest.raises(ValueError, match="no steps"):
        tv.Trajectory.from_dict(value)
