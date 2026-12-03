"""Explicit masked derivatives omit every unselected source field."""
from __future__ import annotations

import builtins
import copy
import dataclasses
from dataclasses import FrozenInstanceError
import doctest
import hashlib
import itertools
import json
from pathlib import Path
import pickle
import socket
import subprocess
import traceback

import pytest

import agent_trajviz as tv
from agent_trajviz._redact import redact
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight.review_notes import MAX_STEPS, ReviewNotesError, review_snapshot_sha256
from agent_trajviz import plugins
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
    assert set(report) == {"schema_version", "step_position", "fields", "window", "over_limit"}
    assert [row["part_index"] for row in report["fields"]] == list(range(20, 30))
    assert report["window"] == {"offset": 20, "limit": 10, "returned": 10, "total": 35, "has_more": True}
    assert report["over_limit"] == 0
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


@pytest.mark.parametrize("role", ["system", "tool", "developer", "unknown", "task"])
def test_only_recorded_user_and_assistant_roles_are_selectable(role):
    run = recording()
    run.steps[1]["role"] = role
    assert extract.review_extract_fields(run, 1)["fields"] == []
    with pytest.raises(extract.ReviewExtractError):
        extract.prepare_review_extract(run, fields=[(1, 0)])


@pytest.mark.parametrize("name", ["claude_current/session-current.jsonl", "codex_current/root.jsonl"])
def test_sub_agent_prompts_keep_the_workflow_task_role(name):
    run = tv.load(Path(__file__).parent / "fixtures" / name)
    workflow = run.view("workflow").data["steps"]
    # Position 2 is the prompt a parent agent wrote into its sub-agent thread.
    assert run.steps[2]["role"] == "user" and [workflow[0]["role"], workflow[2]["role"]] == ["user", "task"]
    assert [row["role"] for row in extract.review_extract_fields(run, 0)["fields"]] == ["user"]
    assert [row["role"] for row in extract.review_extract_fields(run, 2)["fields"]] == ["task"]
    plan = extract.prepare_review_extract(run, fields=[(0, 0), (2, 0)])
    assert [(row["step_position"], row["role"]) for row in document(plan)["excerpts"]] == [(0, "user"), (2, "task")]


def test_user_message_roles_follow_the_workflow_classification():
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "Human request"}]},
        {"role": "user", "is_sub_agent": True, "agent": "child", "parts": [{"type": "text", "text": "Parent prompt"}]},
        {"role": "assistant", "is_sub_agent": True, "agent": "child", "parts": [{"type": "text", "text": "Child reply"}]},
        {"role": "user", "agent": "child", "parts": [{"type": "text", "text": "Agent label alone"}]},
        {"role": "user", "parts": [{"type": "compaction"}, {"type": "text", "text": "PRIVATE_COMPACTION_REQUEST"}]},
    ])
    workflow = [row["role"] for row in run.view("workflow").data["steps"]]
    assert workflow == ["user", "task", "assistant", "user", "compaction"]
    listed = [[row["role"] for row in extract.review_extract_fields(run, position)["fields"]] for position in range(5)]
    assert listed == [["user"], ["task"], ["assistant"], ["user"], []]
    plan = extract.prepare_review_extract(run, fields=[(position, 0) for position in range(4)])
    assert [row["role"] for row in document(plan)["excerpts"]] == workflow[:4]
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(4, 1)])
    assert caught.value.code == "review_extract_field_not_eligible"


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


def test_selector_counts_visible_text_over_the_field_limit_instead_of_listing_it():
    long = "x" * (extract.MAX_FIELD_CHARACTERS + 1)
    run = recording()
    run.steps[1]["parts"] = [
        {"type": "text", "text": "Short before"}, {"type": "text", "text": long}, {"type": "text", "text": "Short after"},
        {"type": "text", "text": long, "hidden": True}, {"type": "reasoning", "text": long},
    ]
    report = extract.review_extract_fields(run, 1)
    # The count lets the dashboard name the limit, so long text is not mistaken
    # for hidden text. Hidden and nontext parts never reveal that long text exists.
    assert [row["part_index"] for row in report["fields"]] == [0, 2]
    assert report["over_limit"] == 1 and report["window"]["total"] == 2
    assert "x" * 100 not in json.dumps(report)
    # The count covers the whole step, not only the page.
    assert extract.review_extract_fields(run, 1, offset=1, limit=1)["over_limit"] == 1
    run.steps[1]["parts"][1]["text"] = long[1:]
    report = extract.review_extract_fields(run, 1)
    assert [row["part_index"] for row in report["fields"]] == [0, 1, 2] and report["over_limit"] == 0
    for withheld, counted in (({}, 1), ({"role": "system"}, 0), ({"hidden": True}, 0),
                              ({"is_compaction_checkpoint": True}, 0)):
        step = {"role": "assistant", "parts": [{"type": "text", "text": long}], **withheld}
        assert extract.review_extract_fields(tv.Trajectory.from_steps([step]), 0)["over_limit"] == counted


def test_staging_total_counts_the_recorded_text_prepare_checks_first():
    run = recording()
    secret = "Authorization: Bearer abcDEF123456ghiJKL789"
    run.steps[1]["parts"][0]["text"] = secret
    assert len(redact(secret)[0]) != len(secret)
    # Masking happens later, so Stage counts recorded characters, as prepare's first check does.
    assert extract._selected_characters(run, [(2, 0), (1, 0)]) == len(secret) + len("Explicit source text 2")
    assert extract._selected_characters(run, []) == 0
    for invalid in ([(1, 1)], [(99, 0)], [(1, 0), (1, 0)], "1:0", [(0, 0), (0, 1)], [(0, part) for part in range(251)]):
        with pytest.raises(extract.ReviewExtractError) as staged:
            extract._selected_characters(run, invalid)
        with pytest.raises(extract.ReviewExtractError) as prepared:
            extract.prepare_review_extract(run, fields=invalid)
        assert staged.value.code == prepared.value.code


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
    pin = plan.source_snapshot_sha256
    original = plan.to_json_bytes()
    preview = plan.preview()
    assert "Explicit source" not in repr(plan) and pin not in repr(plan)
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
    assert plan.to_json_bytes() == original and plan.source_snapshot_sha256 == pin
    assert extract.prepare_review_extract(run, fields=[(1, 0)]).source_snapshot_sha256 != pin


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
    calls = []

    def failed_snapshot(run):
        calls.append(run)
        raise ReviewNotesError("PRIVATE_SNAPSHOT_CANARY")

    monkeypatch.setattr(extract, "review_snapshot_sha256", failed_snapshot)
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(1, 0)])
    assert caught.value.code == "invalid_review_extract_snapshot"
    assert "PRIVATE_" not in "".join(traceback.format_exception(caught.value))
    assert calls == [run]


def test_preview_matches_the_prepared_public_extract():
    run = recording()
    fields = [(1, 0), (0, 0)]
    plan = extract.prepare_review_extract(run, fields=fields)
    assert extract._prepare_review_extract_preview(run, fields=fields) == (plan.to_json_bytes(), plan.preview())


def test_public_extract_pin_describes_the_snapshot_at_preparation_time():
    run = recording()
    as_prepared = review_snapshot_sha256(run)
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    original = plan.to_json_bytes()
    run.steps[1]["parts"][0]["text"] = "changed before the first read"
    assert plan.source_snapshot_sha256 == as_prepared != review_snapshot_sha256(run)
    assert plan.to_json_bytes() == original


def test_recording_over_the_snapshot_budget_still_previews_its_selected_text():
    filler = {"role": "assistant", "parts": [{"type": "text", "text": "PRIVATE_UNSELECTED_CANARY"}]}
    run = tv.Trajectory(format="custom", steps=[
        {"role": "user", "parts": [{"type": "text", "text": "One selected sentence."}]}, *[filler] * MAX_STEPS])
    body, metadata = extract._prepare_review_extract_preview(run, fields=[(0, 0)])
    assert metadata["excerpt_count"] == 1
    assert json.loads(body)["excerpts"] == [
        {"step_position": 0, "part_index": 0, "role": "user", "text": "One selected sentence."}]
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(0, 0)])
    assert caught.value.code == "invalid_review_extract_snapshot"


def test_pickled_plan_keeps_its_pin_but_never_the_source_run():
    run = recording()
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    # Round-trips only bytes this test just produced; nothing untrusted is unpickled.
    data = pickle.dumps(plan)
    assert b"PRIVATE_" not in data
    restored = pickle.loads(data)
    assert restored.to_json_bytes() == plan.to_json_bytes() and restored.selection == plan.selection
    assert restored.source_snapshot_sha256 == plan.source_snapshot_sha256 == review_snapshot_sha256(run)


def test_dataclass_helpers_never_copy_the_source_run():
    run = recording()
    plan = extract.prepare_review_extract(run, fields=[(1, 0)])
    for converted in (dataclasses.asdict(plan), dataclasses.astuple(plan)):
        assert "PRIVATE_" not in repr(converted)
        assert not any(f"Explicit source text {position}" in repr(converted) for position in (0, 2, 3))
    names = ("selection", "source_snapshot_sha256", "_payload", "_text_characters", "_redaction_count")
    assert tuple(item.name for item in dataclasses.fields(plan)) == extract.ReviewExtract.__match_args__ == names
    assert plan.source_snapshot_sha256 == review_snapshot_sha256(run)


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


@pytest.fixture
def isolated_format_registry():
    saved = dict(plugins._CUSTOM), dict(plugins._LABELS)
    yield
    for current, previous in zip((plugins._CUSTOM, plugins._LABELS), saved, strict=True):
        current.clear()
        current.update(previous)


def test_documented_plugin_example_offers_its_turn_text_for_review(isolated_format_registry, tmp_path, monkeypatch):
    turns = [{"role": "user", "text": "Documented request"}, {"role": "assistant", "text": "Documented reply"}]
    (tmp_path / "run.json").write_text(json.dumps({"agent": "myagent", "turns": turns}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    example = doctest.DocTestParser().get_doctest(plugins.__doc__, {}, plugins.__name__, plugins.__file__, 0)
    runner = doctest.DocTestRunner()
    assert runner.run(example, clear_globs=False).failed == 0
    run = example.globs["tv"].load("run.json")
    fields = [row for position in (0, 1) for row in extract.review_extract_fields(run, position)["fields"]]
    assert [(row["step_position"], row["part_index"], row["role"]) for row in fields] == [
        (0, 0, "user"), (1, 0, "assistant")]
    plan = extract.prepare_review_extract(run, fields=[(0, 0), (1, 0)])
    assert [row["text"] for row in document(plan)["excerpts"]] == ["Documented request", "Documented reply"]


def test_plugin_text_given_only_as_text_preview_is_shown_but_not_selectable(isolated_format_registry, tmp_path):
    tv.register_format(tv.Format(
        key="previewonly", label="Preview only",
        detect=lambda doc: isinstance(doc, dict) and doc.get("agent") == "previewonly",
        parse=lambda doc: [{"role": t["role"], "text_preview": t["text"]} for t in doc["turns"]],
    ))
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"agent": "previewonly", "turns": [{"role": "user", "text": "Preview only"}]}),
                    encoding="utf-8")
    run = tv.load(path)
    assert run.format == "previewonly" and run.steps[0]["text_preview"] == "Preview only"
    assert extract.review_extract_fields(run, 0)["fields"] == []
    with pytest.raises(extract.ReviewExtractError) as caught:
        extract.prepare_review_extract(run, fields=[(0, 0)])
    assert caught.value.code == "review_extract_field_not_eligible"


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
