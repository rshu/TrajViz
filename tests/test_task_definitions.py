"""Reviewed definitions regroup complete recorded requests without changing evidence."""

from __future__ import annotations

from collections import Counter
import copy
from dataclasses import replace
import json
from pathlib import Path
from types import MappingProxyType
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import task_definitions as definitions_module, task_evidence, tasks as tasks_module
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.task_definitions import (
    MAX_BYTES,
    TaskDefinitionsError,
    project_task_groups,
    read_task_definitions_file,
    task_definitions_schema,
    task_definitions_snapshot_sha256,
    validate_task_definitions,
)
from agent_trajviz.insight.tasks import analyze_session_tasks
from tests.test_task_evidence_e2e import build_mixed_codex_session


def _run():
    return tv.Trajectory.from_steps([
        {"role": "assistant", "text_preview": "An earlier unowned response", "tokens": {"total": 5}},
        {"role": "user", "text_preview": "Inspect the parser", "id": "prompt-1"},
        {"role": "assistant", "text_preview": "Parser checked", "tokens": {"total": 10, "cache_read": 4}},
        {"role": "user", "parts": [{"type": "text", "text": "Prepared context", "synthetic": True}]},
        {"role": "user", "text_preview": "Inspect the tests", "id": "prompt-2"},
        {"role": "assistant", "text_preview": "Tests checked", "tokens": {"total": 20, "cache_read": 7}},
        {"role": "user", "parts": [{"type": "image"}], "id": "prompt-3"},
        {"role": "assistant", "text_preview": "Recorded zero usage", "tokens": {"total": 0, "cache_read": 0}},
    ], format="opencode", source="/saved/session.json", sha256="a" * 64)


def _document(run, groups=None):
    return {"type": "agent-trajviz-task-definitions", "schema_version": 1,
            "source": {"snapshot_sha256": task_definitions_snapshot_sha256(run), "step_count": len(run.steps)},
            "groups": groups if groups is not None else [{"id": "parser-tests", "title": "Parser and tests",
                                                          "prompt_positions": [1, 4]}]}


def _validate(document, run=None):
    run = run if run is not None else _run()
    ledger = analyze_session_tasks(run)
    return validate_task_definitions(
        document, snapshot_sha256=task_definitions_snapshot_sha256(run), step_count=len(run.steps),
        prompt_positions={unit["prompt_ref"]["step_position"] for unit in ledger["tasks"]},
    )


def _count_builds(monkeypatch):
    """Count the expensive task analyses while keeping their results."""
    calls = Counter()

    def counted(name, function):
        def wrapper(*args, **kwargs):
            calls[name] += 1
            return function(*args, **kwargs)
        return wrapper

    for module, name in ((task_evidence, "build_task_evidence"), (tasks_module, "build_task_usage_ledger"),
                         (definitions_module, "task_definitions_snapshot_sha256")):
        monkeypatch.setattr(module, name, counted(name, getattr(module, name)))
    return calls


def _conservation(ledger, projected):
    units = {unit["stable_id"]: unit for unit in ledger["tasks"]}
    effective = [group["usage"] for group in projected["groups"]]
    effective += [units[identity]["usage"] for identity in projected["automatic_unit_ids"]]
    for field, expected in ledger["usage"].items():
        assert sum(usage[field] for usage in effective) + ledger["unassigned_usage"][field] == expected


def test_standalone_schema_is_installed_defensive_and_structurally_strict():
    schema = task_definitions_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    run = _run()
    jsonschema.validate(_document(run), schema)
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["source"]["additionalProperties"] is False
    assert schema["$defs"]["group"]["additionalProperties"] is False
    schema["properties"]["groups"]["maxItems"] = 1
    assert task_definitions_schema()["properties"]["groups"]["maxItems"] == 500


def test_empty_review_is_an_identity_partition_including_unassigned_usage():
    run = _run()
    ledger = analyze_session_tasks(run)
    projected = project_task_groups(run, ledger, _document(run, []))
    assert projected["groups"] == []
    assert projected["reviewed_units"] == 0 and projected["automatic_units"] == 3
    assert projected["automatic_unit_ids"] == [unit["stable_id"] for unit in ledger["tasks"]]
    assert ledger["unassigned_usage"]["tokens"] == 5
    _conservation(ledger, projected)


def test_reviewed_union_keeps_complete_members_and_uncovered_singletons():
    run = _run()
    ledger = analyze_session_tasks(run)
    before_run, before_ledger = copy.deepcopy(run.to_dict(include_raw=True)), copy.deepcopy(ledger)
    projected = project_task_groups(run, ledger, _document(run))
    group = projected["groups"][0]
    assert projected["basis"] == "reviewed_request_groups"
    assert group["basis"] == "user_reviewed_group"
    assert group["prompt_positions"] == [1, 4]
    assert group["member_ids"] == [unit["stable_id"] for unit in ledger["tasks"][:2]]
    assert group["step_positions"] == [1, 2, 3, 4, 5]
    assert group["usage"]["tokens"] == 30 and group["usage"]["cached_input"] == 11
    assert projected["automatic_unit_ids"] == [ledger["tasks"][2]["stable_id"]]
    assert group["usage"]["observed"] == 2
    assert "evidence" not in group and "outcome" not in group and "handoff" not in group
    assert run.to_dict(include_raw=True) == before_run and ledger == before_ledger
    _conservation(ledger, projected)


def test_member_order_follows_source_even_when_review_lists_reversed_positions():
    run = _run()
    ledger = analyze_session_tasks(run)
    document = _document(run)
    document["groups"][0]["prompt_positions"] = [4, 1]
    projected = project_task_groups(run, ledger, document)
    assert projected["groups"][0]["prompt_positions"] == [1, 4]
    assert projected["groups"][0]["member_ids"] == [unit["stable_id"] for unit in ledger["tasks"][:2]]
    assert document["groups"][0]["prompt_positions"] == [4, 1]


def test_public_view_adds_review_without_changing_the_recorded_unit_contract():
    run = _run()
    original = copy.deepcopy(run.to_dict(include_raw=True))
    baseline = run.view("session_tasks").data
    document = _document(run)

    viewed = run.view("session_tasks", definitions=document)

    assert run.task_definitions_snapshot_sha256 == document["source"]["snapshot_sha256"]
    assert {key: value for key, value in viewed.data.items() if key != "reviewed"} == baseline
    assert viewed.data["reviewed"] == project_task_groups(run, baseline, document)
    jsonschema.validate(viewed.to_dict(), tv.view_schema("session_tasks"))
    assert run.view("session_tasks").data == baseline and "reviewed" not in baseline
    assert run.to_dict(include_raw=True) == original
    assert tv.task_definitions_schema() == task_definitions_schema()


def test_session_tasks_reuses_the_ledger_for_validation_and_returns_independent_copies(monkeypatch):
    run = _run()
    document = _document(run)
    calls = _count_builds(monkeypatch)
    first = analyze_session_tasks(run)
    assert run.task_definitions_snapshot_sha256 == document["source"]["snapshot_sha256"]
    viewed = run.view("session_tasks", definitions=document).data
    direct = analyze_session_tasks(run, definitions=document)
    baseline, reviewed = copy.deepcopy(first), copy.deepcopy(viewed)
    assert direct == reviewed and {key: value for key, value in reviewed.items() if key != "reviewed"} == baseline
    # Each result is a separate copy, so a caller's edit cannot reach a later result.
    first["tasks"][0]["evidence"]["summary"]["files"] = -1
    first["usage"]["tokens"] = -1
    viewed["tasks"][0]["step_positions"].append(-1)
    viewed["reviewed"]["groups"][0]["member_ids"].clear()
    direct["tasks"][1]["evidence"]["files"].append({"path": "changed"})
    assert analyze_session_tasks(run) == baseline
    assert run.view("session_tasks", definitions=document).data == reviewed
    # Three reviewed calls check their own ledgers. Only the explicit identity
    # read and five analysis calls build a ledger.
    assert calls["task_definitions_snapshot_sha256"] == 4
    assert calls["build_task_usage_ledger"] == 6


def test_snapshot_limit_is_checked_for_public_identity_and_review(monkeypatch):
    run = _run()
    document = _document(run)
    monkeypatch.setattr(definitions_module, "MAX_STEPS", len(run.steps) - 1)
    calls = _count_builds(monkeypatch)
    for _ in range(2):
        for read in (lambda: run.task_definitions_snapshot_sha256,
                     lambda: run.view("session_tasks", definitions=document)):
            with pytest.raises(TaskDefinitionsError) as error:
                read()
            assert error.value.code == "snapshot_limit"
    assert calls["task_definitions_snapshot_sha256"] == 4


@pytest.mark.parametrize("include_raw", [False, True])
def test_explicit_definitions_replay_on_source_free_full_and_light_exports(include_raw):
    run = _run()
    document = _document(run)
    original = run.view("session_tasks", definitions=document).data
    exported = run.to_dict(include_raw=include_raw)
    exported["source"] = "/removed/session.json"
    restored = tv.Trajectory.from_dict(exported)
    with (patch("builtins.open", side_effect=AssertionError("source read")),
          patch("subprocess.Popen", side_effect=AssertionError("process")),
          patch("socket.create_connection", side_effect=AssertionError("network"))):
        replayed = restored.view("session_tasks", definitions=document).data
    assert replayed == original


def test_grouping_conserves_zero_partial_missing_and_overlapping_cache_counters():
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "First recorded request"},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {"output": 4, "reasoning": 2}},
        {"role": "user", "text_preview": "Second recorded request"},
        {"role": "assistant", "tokens": {"total": 10, "cache_read": 3}},
        {"role": "assistant"},
    ])
    ledger = analyze_session_tasks(run)
    projected = project_task_groups(run, ledger, _document(run, [{
        "id": "combined", "title": "Recorded requests", "prompt_positions": [0, 3],
    }]))
    usage = projected["groups"][0]["usage"]
    assert usage == {"tokens": 14, "observed": 2, "partial": 1, "missing": 1,
                     "cached_input": 3, "cached_input_observed": 1}
    assert projected["groups"][0]["usage_breakdown"]["components_additive"] is False
    _conservation(ledger, projected)


def test_grouping_does_not_promote_estimates_into_reported_usage():
    estimated = field_evidence("estimated", basis="controlled_estimate")
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "First recorded request"},
        {"role": "assistant", "tokens": {"total": 150}, "field_evidence": {"tokens.total": estimated}},
        {"role": "user", "text_preview": "Second recorded request"},
        {"role": "assistant", "tokens": {"total": 150, "input": 100, "output": 8, "cache_read": 40},
         "field_evidence": dict.fromkeys(("tokens.total", "tokens.input", "tokens.cache_read"), estimated)},
    ])
    ledger = analyze_session_tasks(run)
    projected = project_task_groups(run, ledger, _document(run, [{
        "id": "combined", "title": "Recorded requests", "prompt_positions": [0, 2],
    }]))
    group = projected["groups"][0]
    assert group["usage"] == {"tokens": 8, "observed": 0, "partial": 1, "missing": 1,
                              "cached_input": 0, "cached_input_observed": 0}
    assert group["usage_breakdown"]["output"]["tokens"] == 8
    assert group["usage_breakdown"]["input"]["tokens"] is None
    assert group["usage_breakdown"]["cached_input"]["tokens"] is None
    _conservation(ledger, projected)


def test_long195_noncontiguous_merge_and_split_preserve_exact_independent_oracle(tmp_path):
    source, _ = build_mixed_codex_session(tmp_path / "mixed")
    run = tv.load(source)
    ledger = analyze_session_tasks(run)
    assert len(run.steps) == 195 and len(ledger["tasks"]) == 5
    assert [unit["usage"]["tokens"] for unit in ledger["tasks"]] == [4147, 5698, 7067, 8436, 9805]
    assert [unit["usage"]["cached_input"] for unit in ledger["tasks"]] == [1886, 2655, 3339, 4024, 4708]
    positions = [unit["prompt_ref"]["step_position"] for unit in ledger["tasks"]]
    original = copy.deepcopy(ledger)
    merged = project_task_groups(run, ledger, _document(run, [
        {"id": "one-and-three", "title": "Cache and parser review", "prompt_positions": [positions[2], positions[0]]},
    ]))
    assert merged["reviewed_units"] == 2 and merged["automatic_units"] == 3
    assert merged["groups"][0]["usage"]["tokens"] == 11214
    assert merged["groups"][0]["usage"]["cached_input"] == 5225
    assert merged["groups"][0]["usage"]["observed"] == 73
    delayed = {position for position, step in enumerate(run.steps) if step.get("is_sub_agent")}
    assert delayed and delayed <= set(merged["groups"][0]["step_positions"])
    assert delayed <= set(ledger["tasks"][0]["step_positions"])
    _conservation(ledger, merged)

    split = project_task_groups(run, ledger, _document(run, [
        {"id": "one", "title": "Cache review", "prompt_positions": [positions[0]]},
        {"id": "three", "title": "Parser review", "prompt_positions": [positions[2]]},
    ]))
    assert [group["usage"]["tokens"] for group in split["groups"]] == [4147, 7067]
    assert [group["usage"]["cached_input"] for group in split["groups"]] == [1886, 3339]
    _conservation(ledger, split)
    assert ledger == original
    assert ledger["usage"]["tokens"] == 35153 and ledger["usage"]["cached_input"] == 16612


def test_unassigned_child_and_copied_context_cannot_gain_reviewed_ownership():
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Copied request", "_atif": {"is_copied_context": True}},
        {"role": "user", "text_preview": "Inspect the parser", "session_id": "root"},
        {"role": "assistant", "tokens": {"total": 10}, "session_id": "root"},
        {"role": "user", "text_preview": "Unlinked child prompt", "session_id": "child",
         "parent_session_id": "root", "is_sub_agent": True},
        {"role": "assistant", "tokens": {"total": 7}, "session_id": "child",
         "parent_session_id": "root", "is_sub_agent": True},
    ])
    ledger = analyze_session_tasks(run)
    assert [unit["prompt_ref"]["step_position"] for unit in ledger["tasks"]] == [1]
    assert ledger["unassigned_usage"]["tokens"] == 7
    projected = project_task_groups(run, ledger, _document(run, [{"id": "one", "title": "Parser", "prompt_positions": [1]}]))
    assert projected["groups"][0]["step_positions"] == [1, 2]
    _conservation(ledger, projected)
    for invalid in (0, 3, 4):
        with pytest.raises(TaskDefinitionsError) as error:
            project_task_groups(run, ledger, _document(run, [{"id": "one", "title": "Parser", "prompt_positions": [invalid]}]))
        assert error.value.code == "invalid_task_group_prompt"


def test_review_rejects_a_lightweight_export_that_lost_raw_launch_ownership():
    recording = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Review a parser", "session_id": "root"},
        {"role": "assistant", "session_id": "root", "tool_calls": [{"tool_name": "spawn_agent", "tool_id": "launch"}],
         "tokens": {"total": 10}},
        {"role": "assistant", "session_id": "child", "parent_session_id": "root", "is_sub_agent": True,
         "tokens": {"total": 7}},
    ], format="codex")
    run = replace(recording, raw={"_codex_sub_agents": [{"agent_id": "child", "spawned_by": "launch"}]})
    definitions = _document(run, [{"id": "parser", "title": "Parser", "prompt_positions": [0]}])
    full = tv.Trajectory.from_dict(run.to_dict(include_raw=True))
    light = tv.Trajectory.from_dict(run.to_dict())
    assert full.steps == light.steps
    assert full.view("session_tasks", definitions=definitions).data["reviewed"]["groups"][0]["usage"]["tokens"] == 17
    assert light.view("session_tasks").data["unassigned_usage"]["tokens"] == 7
    with pytest.raises(TaskDefinitionsError) as error:
        light.view("session_tasks", definitions=definitions)
    assert error.value.code == "task_definitions_snapshot_mismatch"


def test_review_rejects_a_previously_pinned_run_after_native_ownership_changes():
    recording = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Review a parser", "session_id": "root"},
        {"role": "assistant", "session_id": "root", "tool_calls": [{"tool_name": "spawn_agent", "tool_id": "launch"}],
         "tokens": {"total": 10}},
        {"role": "assistant", "session_id": "child", "parent_session_id": "root", "is_sub_agent": True,
         "tokens": {"total": 7}},
    ], format="codex")
    run = replace(recording, raw={"_codex_sub_agents": [{"agent_id": "child", "spawned_by": "launch"}]})
    groups = [{"id": "parser", "title": "Parser", "prompt_positions": [0]}]
    definitions = _document(run, groups)
    original_pin = run.task_definitions_snapshot_sha256
    original = run.view("session_tasks", definitions=definitions).data
    assert original["reviewed"]["groups"][0]["usage"]["tokens"] == 17

    run.raw["_codex_sub_agents"].clear()
    assert run.task_definitions_snapshot_sha256 != original_pin
    with pytest.raises(TaskDefinitionsError) as error:
        run.view("session_tasks", definitions=definitions)
    assert error.value.code == "task_definitions_snapshot_mismatch"
    revised = run.view("session_tasks", definitions=_document(run, groups)).data
    assert revised["reviewed"]["groups"][0]["usage"]["tokens"] == 10
    assert revised["unassigned_usage"]["tokens"] == 7


def test_duplicate_legacy_indices_do_not_replace_exact_prompt_positions():
    original = _run()
    exported = original.to_dict(include_raw=True)
    for step in exported["steps"]:
        step["index"] = 7
    run = tv.Trajectory.from_dict(exported)
    ledger = analyze_session_tasks(run)
    assert all(unit["prompt_ref"]["workflow_index"] is None for unit in ledger["tasks"])
    reviewed = project_task_groups(run, ledger, _document(run))
    assert reviewed["groups"][0]["prompt_positions"] == [1, 4]
    assert reviewed["groups"][0]["member_ids"] == [unit["stable_id"] for unit in ledger["tasks"][:2]]
    _conservation(ledger, reviewed)


def test_snapshot_pin_ignores_only_physical_source_labels_and_survives_reload():
    run = _run()
    original = task_definitions_snapshot_sha256(run)
    exported = run.to_dict(include_raw=True)
    exported["source"] = "/relocated/recording.json"
    for step in exported["steps"]:
        step["source_path"] = "/relocated/recording.json"
    restored = tv.Trajectory.from_dict(exported)
    assert task_definitions_snapshot_sha256(restored) == original
    restored.steps[-1]["text_preview"] = "Changed canonical response"
    assert task_definitions_snapshot_sha256(restored) != original


@pytest.mark.parametrize("field,value", [("snapshot_sha256", "b" * 64), ("step_count", 7)])
def test_old_source_pin_is_rejected_before_membership_resolution(field, value):
    run = _run()
    document = _document(run)
    document["source"][field] = value
    with pytest.raises(TaskDefinitionsError) as error:
        _validate(document, run)
    assert error.value.code == "task_definitions_snapshot_mismatch"


@pytest.mark.parametrize("positions", [[True], [1.0], [-1], [8], [0], [2], [3], [5], [7]])
def test_only_genuine_prompt_positions_can_be_reviewed(positions):
    run = _run()
    document = _document(run)
    document["groups"][0]["prompt_positions"] = positions
    with pytest.raises(TaskDefinitionsError) as error:
        _validate(document, run)
    assert error.value.code == "invalid_task_group_prompt"


@pytest.mark.parametrize("groups,code", [
    ([{"id": "one", "title": "One", "prompt_positions": [1, 1]}], "overlapping_task_groups"),
    ([{"id": "one", "title": "One", "prompt_positions": [1]},
      {"id": "two", "title": "Two", "prompt_positions": [1]}], "overlapping_task_groups"),
    ([{"id": "one", "title": "One", "prompt_positions": [1]},
      {"id": "one", "title": "Two", "prompt_positions": [4]}], "duplicate_task_group"),
])
def test_overlaps_and_duplicate_ids_reject_the_entire_document(groups, code):
    run = _run()
    original = _document(run, groups)
    before = copy.deepcopy(original)
    with pytest.raises(TaskDefinitionsError) as error:
        _validate(original, run)
    assert error.value.code == code and original == before


@pytest.mark.parametrize("title", ["", "  \t", "x" * 513, "line\nline", "x\x00y", "x\x7fy", "x\ud800y", "x\udfffy", True, 17, None])
def test_invalid_titles_fail_runtime_and_schema(title):
    run = _run()
    document = _document(run)
    document["groups"][0]["title"] = title
    with pytest.raises(TaskDefinitionsError):
        _validate(document, run)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(document, task_definitions_schema())


@pytest.mark.parametrize("identifier", ["", " space", "has space", "/path", "x\ny", "x\n", "中", "-start", "x" * 129, True, None])
def test_invalid_ids_fail_runtime_and_schema(identifier):
    run = _run()
    document = _document(run)
    document["groups"][0]["id"] = identifier
    with pytest.raises(TaskDefinitionsError):
        _validate(document, run)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(document, task_definitions_schema())


@pytest.mark.parametrize("location", ["root", "source", "group"])
def test_unknown_keys_are_closed_in_runtime_and_standalone_schema(location):
    run = _run()
    document = _document(run)
    target = document if location == "root" else document["source"] if location == "source" else document["groups"][0]
    target["unexpected"] = "inert but not supported"
    with pytest.raises(TaskDefinitionsError):
        _validate(document, run)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(document, task_definitions_schema())


@pytest.mark.parametrize("field,value", [("type", "other"), ("schema_version", 2), ("schema_version", True)])
def test_unsupported_profiles_and_versions_have_fixed_errors(field, value):
    run = _run()
    document = _document(run)
    document[field] = value
    with pytest.raises(TaskDefinitionsError) as error:
        _validate(document, run)
    assert error.value.code == "unsupported_task_definitions"
    assert isinstance(error.value, TrajVizError)
    assert str(error.value) == "Invalid reviewed task definitions."


def test_valid_unicode_titles_stay_literal_and_returned_json_is_defensive():
    run = _run()
    document = _document(run)
    title = "  检查解析器🧭 <script>inert()</script>  "
    document["groups"][0]["title"] = title
    validated = _validate(MappingProxyType(document), run)
    jsonschema.validate(validated, task_definitions_schema())
    assert validated["groups"][0]["title"] == title
    document["groups"][0]["prompt_positions"].append(6)
    document["groups"][0]["title"] = "Changed after validation"
    assert validated["groups"][0]["prompt_positions"] == [1, 4]
    assert validated["groups"][0]["title"] == title
    validated["source"]["step_count"] = 99
    assert document["source"]["step_count"] == 8


def test_group_limit_and_input_byte_limit_fail_before_projection():
    run = _run()
    too_many = _document(run, [{"id": f"group-{number}", "title": "Group", "prompt_positions": [1]}
                              for number in range(501)])
    with pytest.raises(TaskDefinitionsError):
        _validate(too_many, run)
    oversized = _document(run)
    oversized["groups"][0]["title"] = "x" * (MAX_BYTES + 1)
    with pytest.raises(TaskDefinitionsError) as error:
        _validate(oversized, run)
    assert str(error.value) == "Invalid reviewed task definitions."
    assert error.value.__cause__ is None


def test_pure_validation_and_projection_never_read_or_execute_references():
    run = _run()
    ledger = analyze_session_tasks(run)
    document = _document(run)
    document["groups"][0]["title"] = "https://example.invalid/terms; do not execute recorded content"
    with (patch("builtins.open", side_effect=AssertionError("source read")),
          patch.object(Path, "read_text", side_effect=AssertionError("path read")),
          patch("subprocess.Popen", side_effect=AssertionError("process")),
          patch("socket.create_connection", side_effect=AssertionError("network"))):
        validated = _validate(document, run)
        projected = project_task_groups(run, ledger, validated)
    assert projected["groups"][0]["title"] == document["groups"][0]["title"]


def test_explicit_local_reader_copies_json_and_rejects_duplicate_keys_safely(tmp_path):
    run = _run()
    source = tmp_path / "definitions.json"
    document = _document(run)
    source.write_text(json.dumps(document), encoding="utf-8")
    loaded = read_task_definitions_file(source)
    assert _validate(loaded, run) == document
    source.write_text('{"type":"first","type":"SYNTHETIC-PRIVATE-SECOND"}', encoding="utf-8")
    with pytest.raises(TaskDefinitionsError) as error:
        read_task_definitions_file(source)
    assert "SYNTHETIC-PRIVATE-SECOND" not in str(error.value)
    assert str(source) not in str(error.value)


def test_zero_step_input_contract_accepts_only_empty_definitions():
    document = {"type": "agent-trajviz-task-definitions", "schema_version": 1,
                "source": {"snapshot_sha256": "a" * 64, "step_count": 0}, "groups": []}
    assert validate_task_definitions(document, snapshot_sha256="a" * 64, step_count=0, prompt_positions=set()) == document
    jsonschema.validate(document, task_definitions_schema())
    document["groups"] = [{"id": "one", "title": "Not recorded", "prompt_positions": [0]}]
    with pytest.raises(TaskDefinitionsError) as error:
        validate_task_definitions(document, snapshot_sha256="a" * 64, step_count=0, prompt_positions=set())
    assert error.value.code == "invalid_task_group_prompt"
