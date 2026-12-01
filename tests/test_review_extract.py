"""Explicit masked derivatives omit every unselected source field."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError
import hashlib
import itertools
import json
from pathlib import Path
import socket
import subprocess

import pytest

import agent_trajviz as tv
from agent_trajviz._redact import redact
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight.review_notes import review_snapshot_sha256
from agent_trajviz import review_extract as extract


def recording(count=4):
    run = tv.Trajectory.from_steps([
        {"role": "user" if position in (0, 1001) else "assistant",
         "parts": [{"type": "text", "text": f"Explicit source text {position}"},
                   {"type": "reasoning", "text": "PRIVATE_REASONING_CANARY"}],
         "tokens": {"total": 0 if position in (0, 1001) else 10}}
        for position in range(count)
    ])
    for step in run.steps:
        step["index"] = 7
        step["session_id"] = "PRIVATE_SESSION_CANARY"
        step["source_path"] = "/private/PRIVATE_SOURCE_PATH_CANARY"
        step["text_preview"] = "PRIVATE_PREVIEW_CANARY"
    return run


def document(plan):
    return json.loads(plan.to_json_bytes())


def test_long_exact_positions_closed_derivative_and_conserved_source():
    run = recording(2105)
    original = copy.deepcopy(run.to_dict(include_raw=True))
    tasks = run.view("session_tasks").data
    plan = extract.prepare_review_extract(run, fields=[(2104, 0), (99, 0), (100, 0)])
    assert plan.selection == ((99, 0), (100, 0), (2104, 0))
    data = document(plan)
    assert set(data) == {"type", "schema_version", "excerpts"}
    assert data["type"] == "agent-trajviz-review-extract" and data["schema_version"] == 1
    assert [row["step_position"] for row in data["excerpts"]] == [99, 100, 2104]
    assert [row["text"] for row in data["excerpts"]] == [
        "Explicit source text 99", "Explicit source text 100", "Explicit source text 2104"]
    assert all(set(row) == {"step_position", "part_index", "role", "text"} for row in data["excerpts"])
    assert b"PRIVATE_" not in plan.to_json_bytes()
    assert run.to_dict(include_raw=True) == original and run.view("session_tasks").data == tasks
    assert plan.source_snapshot_sha256 == review_snapshot_sha256(run)
    assert tasks["usage"]["tokens"] == 21030


def test_redaction_precedes_any_shareable_bytes_without_clipping():
    secrets = ["sk-proj-" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4", "abc123def456ghi789",
               "hunter2pass99", "abcDEF123456ghiJKL789"]
    text = (f"简体中文 😀\nkey={secrets[0]}\nAPI_KEY={secrets[1]}\n"
            f"https://alice:{secrets[2]}@example.invalid/project\nAuthorization: Bearer {secrets[3]}")
    run = recording()
    run.steps[1]["parts"][0]["text"] = text
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    masked, count = redact(text)
    assert document(plan)["excerpts"][0]["text"] == masked
    assert all(secret.encode() not in plan.to_json_bytes() for secret in secrets)
    assert run.steps[1]["parts"][0]["text"] == text
    assert plan.preview()["redaction_count"] == count == 4
    assert plan.preview()["credential_masking"] == "deterministic_heuristics"
    assert plan.preview()["review_required"] is True


def test_selector_lists_only_coordinates_roles_lengths_and_has_bounded_pages():
    run = recording()
    run.steps[1]["parts"] = [{"type": "text", "text": f"PRIVATE_BODY_{index}"} for index in range(35)]
    report = extract.review_extract_fields(run, 1, offset=20, limit=10)
    assert set(report) == {"schema_version", "step_position", "fields", "window"}
    assert [row["part_index"] for row in report["fields"]] == list(range(20, 30))
    assert report["window"] == {"offset": 20, "limit": 10, "returned": 10, "total": 35, "has_more": True}
    assert all(set(row) == {"step_position", "part_index", "role", "text_characters"} for row in report["fields"])
    assert "PRIVATE_" not in json.dumps(report)
    assert extract.review_extract_fields(run, 1, offset=100)["fields"] == []


@pytest.mark.parametrize("owner", ["step", "step_metadata", "part", "part_metadata", "atif"])
@pytest.mark.parametrize(("flag", "value"), [
    ("hidden", True), ("redacted", True), ("encrypted", True), ("inherited", True),
    ("is_copied_context", True), ("synthetic", True), ("observability", "hidden"),
    ("observability", "redacted"), ("observability", "unknown"), ("visibility", "private"),
    ("hidden", "false"), ("derived_from_text_preview", True), ("observability", []),
    ("visibility", {"unexpected": "PRIVATE_VISIBILITY"}), ("observability", "unsupported"),
])
def test_explicit_restricted_or_malformed_visibility_is_never_selectable(owner, flag, value):
    run = recording()
    step = run.steps[1]
    target = {"step": step, "step_metadata": step.setdefault("metadata", {}),
              "part": step["parts"][0], "part_metadata": step["parts"][0].setdefault("metadata", {}),
              "atif": step.setdefault("_atif", {})}[owner]
    target[flag] = value
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(1, 0)])
    assert caught.value.code == "review_extract_field_not_eligible"


@pytest.mark.parametrize("role", ["system", "tool", "developer", "unknown"])
def test_only_recorded_user_and_assistant_roles_are_selectable(role):
    run = recording()
    run.steps[1]["role"] = role
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(1, 0)])


@pytest.mark.parametrize("kind", ["reasoning", "compaction", "tool", "tool_call", "tool_result", "image", "file", "document"])
def test_no_reasoning_tool_media_or_nontext_fallback(kind):
    run = recording()
    run.steps[1]["parts"] = [{"type": kind, "text": "PRIVATE_NOT_TEXT", "output": "PRIVATE_OUTPUT"}]
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(1, 0)])


def test_no_fallback_from_text_preview_when_parts_missing_or_empty():
    for parts in (None, []):
        run = tv.Trajectory(format="custom", steps=[
            {"role": "assistant", "text_preview": "PRIVATE_PREVIEW_ONLY", **({"parts": parts} if parts is not None else {})}])
        assert extract.review_extract_fields(run, 0)["fields"] == []
        with pytest.raises(extract.ReviewExtractError):
            extract.prepare_review_extract(run, fields=[(0, 0)])


def test_compaction_step_and_synthetic_assistant_text_are_excluded():
    run = recording()
    run.steps[1]["is_compaction_checkpoint"] = True
    assert extract.review_extract_fields(run, 1)["fields"] == []
    run.steps[1].pop("is_compaction_checkpoint")
    run.steps[1]["parts"][0]["synthetic"] = True
    assert extract.review_extract_fields(run, 1)["fields"] == []


@pytest.mark.parametrize("fields", [
    None, "0:0", b"0:0", {}, [0], [(0,)], [(0, 0, 0)], [[0, 0]], [(True, 0)],
    [(0, False)], [(-1, 0)], [(0, -1)], [(1.0, 0)], [(0, "0")], [(2**53, 0)],
    [(0, 2**53)], [(99, 0)], [(0, 99)], [(0, 0), (0, 0)],
])
def test_invalid_duplicate_coordinates_have_fixed_safe_errors(fields):
    with pytest.raises(extract.ReviewExtractError, match="^The selected text could not be prepared as a review extract\\.$") as caught:
        extract.prepare_review_extract(recording(), fields=fields)
    assert isinstance(caught.value, TrajVizError)


@pytest.mark.parametrize(("offset", "limit"), [
    (-1, 20), (True, 20), (2**53, 20), (0, True), (0, 0), (0, 101), (0, 1.0)])
def test_selector_validates_closed_paging_options(offset, limit):
    with pytest.raises(extract.ReviewExtractError):
        extract.review_extract_fields(recording(), 0, offset=offset, limit=limit)


def test_iterable_consumption_is_bounded_and_iterator_errors_are_safe():
    run = recording()
    consumed = []

    def excessive():
        for value in itertools.count():
            consumed.append(value)
            yield (value, 0)

    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=excessive())
    assert caught.value.code == "review_extract_limit" and len(consumed) == extract.MAX_FIELDS + 1

    def broken():
        raise RuntimeError("PRIVATE_ITERATOR_CANARY")
        yield

    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=broken())
    assert "PRIVATE_" not in str(caught.value) and caught.value.__suppress_context__ is True


def test_whole_field_and_total_limits_reject_instead_of_truncating():
    run = recording(7)
    for step in run.steps:
        step["parts"] = [{"type": "text", "text": "x" * extract.MAX_FIELD_CHARACTERS}]
    plan = extract.prepare_review_extract(run, fields=[(position, 0) for position in range(5)])
    assert plan.preview()["text_characters"] == 250_000
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(position, 0) for position in range(6)])
    assert caught.value.code == "review_extract_limit"
    run.steps[1]["parts"][0]["text"] += "x"
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(1, 0)])


def test_mask_expansion_preserves_complete_field_and_checks_output_budget():
    run = recording(5)
    text = "https://a:b@h " * 3500
    assert len(text) <= extract.MAX_FIELD_CHARACTERS
    for step in run.steps:
        step["parts"] = [{"type": "text", "text": text}]
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    masked = redact(text)[0]
    assert len(masked) > extract.MAX_FIELD_CHARACTERS
    assert document(plan)["excerpts"][0]["text"] == masked
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(position, 0) for position in range(4)])
    assert caught.value.code == "review_extract_limit"


def test_selection_count_and_parts_scan_budget():
    run = recording()
    run.steps[0]["parts"] = [{"type": "text", "text": ""} for _ in range(251)]
    plan = extract.prepare_review_extract(run, fields=[(0, index) for index in range(250)])
    assert plan.preview()["excerpt_count"] == 250
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(0, index) for index in range(251)])
    run.steps[0]["parts"] = [{"type": "text", "text": ""}] * (extract.MAX_PARTS_PER_STEP + 1)
    with pytest.raises(extract.ReviewExtractError):
        extract.review_extract_fields(run, 0)


def test_empty_selection_and_recorded_empty_text_are_distinct():
    run = recording()
    empty = extract.prepare_review_extract(run, fields=[])
    assert document(empty)["excerpts"] == [] and empty.preview()["excerpt_count"] == 0
    run.steps[1]["parts"][0]["text"] = ""
    selected = extract.prepare_review_extract(run, fields=[(1, 0)])
    assert document(selected)["excerpts"][0]["text"] == "" and selected.preview()["excerpt_count"] == 1


def test_unpaired_unicode_is_not_exported_but_valid_unicode_stays_exact():
    run = recording()
    run.steps[1]["parts"][0]["text"] = "PRIVATE_SURROGATE\ud800"
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(1, 0)])
    run.steps[1]["parts"][0]["text"] = "中文 😀\n\t\u0000"
    assert document(extract.prepare_review_extract(run, fields=[(1, 0)]))["excerpts"][0]["text"] == "中文 😀\n\t\u0000"


def test_plan_is_immutable_body_free_in_repr_and_independent_after_source_mutation():
    run = recording()
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    original = plan.to_json_bytes()
    preview = plan.preview()
    assert "Explicit source" not in repr(plan) and plan.source_snapshot_sha256 not in repr(plan)
    assert "text" not in preview and "selection" not in preview and "source_snapshot_sha256" not in preview
    assert preview["byte_size"] == len(original) and preview["sha256"] == hashlib.sha256(original).hexdigest()
    preview["excerpt_count"] = 999
    assert plan.preview()["excerpt_count"] == 1
    assert copy.deepcopy(plan).to_json_bytes() == original
    with pytest.raises(FrozenInstanceError):
        plan.selection = ()
    with pytest.raises(extract.ReviewExtractError):
        extract.ReviewExtract()
    run.steps[1]["parts"][0]["text"] = "changed selected text"
    assert plan.to_json_bytes() == original
    assert extract.prepare_review_extract(run, fields=[(1, 0)]).source_snapshot_sha256 != plan.source_snapshot_sha256


def test_selection_order_and_repeated_preparation_are_deterministic():
    run = recording()
    first = extract.prepare_review_extract(run, fields=iter([(2, 0), (0, 0)]))
    second = extract.prepare_review_extract(run, fields=[(0, 0), (2, 0)])
    assert first.selection == second.selection == ((0, 0), (2, 0))
    assert first.to_json_bytes() == second.to_json_bytes() and first.preview() == second.preview()


def test_prepare_and_list_never_open_source_locators_or_execute_actions(monkeypatch):
    run = recording()
    run.steps[1]["parts"][0]["text"] = "https://example.invalid/recorded /private/recorded"

    def forbidden(*args, **kwargs):
        raise AssertionError("external I/O is forbidden")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    assert extract.review_extract_fields(run, 1)["fields"][0]["part_index"] == 0
    assert extract.prepare_review_extract(run, fields=[(1, 0)]).preview()["excerpt_count"] == 1


def test_snapshot_failure_does_not_echo_unselected_source(monkeypatch):
    run = recording()
    from agent_trajviz.insight.review_notes import ReviewNotesError

    def failed_snapshot(run):
        raise ReviewNotesError("PRIVATE_SNAPSHOT_CANARY")

    monkeypatch.setattr(extract, "review_snapshot_sha256", failed_snapshot)
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(1, 0)])
    assert caught.value.code == "invalid_review_extract_snapshot" and "PRIVATE_" not in str(caught.value)


@pytest.mark.parametrize("owner", ["part", "message", "info"])
@pytest.mark.parametrize(("flag", "value"), [
    ("hidden", True), ("redacted", True), ("encrypted", True), ("observability", "hidden"),
    ("observability", []), ("observability", "unsupported"), ("visibility", {}),
])
def test_native_visibility_survives_normalization_before_selection(tmp_path, owner, flag, value):
    source = tmp_path / "native.json"
    part = {"type": "text", "text": "PRIVATE_NATIVE_HIDDEN"}
    message = {"info": {"id": "m1", "role": "assistant"}, "parts": [part]}
    target = {"part": part, "message": message, "info": message["info"]}[owner]
    target[flag] = value
    source.write_text(json.dumps({"info": {"id": "controlled-native"}, "messages": [message]}))
    run = tv.load(source)
    assert extract.review_extract_fields(run, 0)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(0, 0)])


@pytest.mark.parametrize("flag", ["observability", "visibility"])
@pytest.mark.parametrize("value", [None, "recorded", "visible", "public"])
def test_known_ordinary_visibility_remains_selectable(flag, value):
    run = recording()
    run.steps[1]["parts"][0][flag] = value
    assert len(extract.review_extract_fields(run, 1)["fields"]) == 1
    assert extract.prepare_review_extract(run, fields=[(1, 0)]).preview()["excerpt_count"] == 1


@pytest.mark.parametrize("owner", ["message", "info"])
def test_native_message_metadata_restriction_is_not_dropped(tmp_path, owner):
    message = {"info": {"id": "m1", "role": "assistant"},
               "parts": [{"type": "text", "text": "PRIVATE_MESSAGE_METADATA"}]}
    target = message if owner == "message" else message["info"]
    target["metadata"] = {"hidden": True}
    source = tmp_path / "native.json"
    source.write_text(json.dumps({"info": {"id": "controlled-native"}, "messages": [message]}))
    run = tv.load(source)
    assert extract.review_extract_fields(run, 0)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(0, 0)])


def test_normalized_preview_fallback_is_not_a_recorded_text_part():
    run = tv.Trajectory.from_steps([{"role": "assistant", "text_preview": "PRIVATE_PREVIEW_FALLBACK"}])
    assert extract.review_extract_fields(run, 0)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(0, 0)])


def test_bundled_schema_getter_returns_independent_closed_schema():
    from jsonschema import Draft202012Validator

    schema = extract.review_extract_schema()
    Draft202012Validator.check_schema(schema)
    plan = extract.prepare_review_extract(recording(), fields=[(1, 0)])
    Draft202012Validator(schema).validate(document(plan))
    assert schema["additionalProperties"] is False
    schema["additionalProperties"] = True
    assert extract.review_extract_schema()["additionalProperties"] is False


@pytest.mark.parametrize("marker", [[], {}, "", 0])
def test_falsey_malformed_compaction_markers_are_withheld(marker):
    run = tv.Trajectory.from_steps([{
        "role": "assistant", "is_compaction_checkpoint": marker,
        "parts": [{"type": "text", "text": "Withheld checkpoint text"}],
    }])
    assert tv.review_extract_fields(run, 0)["fields"] == []
    with pytest.raises(tv.ReviewExtractError) as err:
        tv.prepare_review_extract(run, fields=[(0, 0)])
    assert err.value.code == "review_extract_field_not_eligible"
