"""Reviewed intent labels preserve canonical request ownership and accounting."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import socket
import subprocess

import pytest

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import task_intents as intents
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.task_definitions import project_task_groups, task_definitions_snapshot_sha256
from agent_trajviz.insight.tasks import build_task_usage_ledger


def mixed_recording(count=145):
    rows = [{"role": "assistant", "session_id": "root", "id": f"row-{position}",
             "parts": [{"type": "text", "text": f"PRIVATE_SOURCE_BODY_{position}"}],
             "tokens": {"total": 10, "cache_read": 4}} for position in range(count)]
    rows[0]["tokens"] = {"total": 5, "cache_read": 1}
    for prompt in (1, 70):
        if prompt < count:
            rows[prompt].update(role="user", tokens={"total": 0}, id=f"prompt-{prompt}")
    if count > 100:
        for position in (99, 100, 120):
            if position < count:
                rows[position].update(session_id="worker", is_sub_agent=True,
                                      parent_session_id="root", parent_id="row-2")
    run = tv.Trajectory.from_steps(rows, format="opencode")
    for step in run.steps:
        step["index"] = 7
        step["source_path"] = "/private/PRIVATE_SOURCE_PATH"
    return run


def sidecar(run=None, positions=(2, 100, 120), prompt=1):
    run = mixed_recording() if run is None else run
    return intents.save_task_intent_segment(run, intents.create_task_intents(run),
        prompt_position=prompt, step_positions=positions, title="Reviewer intent 中文 😀")


def assert_reconciled(report):
    assert report["reconciliation"]["status"] == "reconciled"
    for row in report["reconciliation"]["fields"]:
        assert row["difference"] == 0
        assert row["session"] == row["reviewed"] + row["unreviewed"] + row["unassigned"]


def test_long_noncontiguous_worker_membership_uses_original_owner_and_conserves_totals():
    run = mixed_recording()
    original = copy.deepcopy(run.to_dict(include_raw=True))
    ledger = build_task_usage_ledger(run)
    assert [task["prompt_ref"]["step_position"] for task in ledger["tasks"]] == [1, 70]
    assert all(position in ledger["tasks"][0]["step_positions"] for position in (2, 99, 100, 120))
    doc = sidecar(run)
    doc = intents.save_task_intent_segment(run, doc, prompt_position=1,
        step_positions=[3, 4], title="Separate concern in same request")
    doc = intents.save_task_intent_segment(run, doc, prompt_position=70,
        step_positions=[71, 144], title="Second recorded request concern")
    report = intents.build_task_intent_review(run, doc)
    assert report["basis"] == "reviewed_within_request_intents" and report["labels_basis"] == "reviewer_assertion"
    assert [row["step_positions"] for row in report["segments"]] == [[2, 100, 120], [3, 4], [71, 144]]
    assert [row["usage"]["tokens"] for row in report["segments"]] == [30, 20, 20]
    assert [row["usage"]["cached_input"] for row in report["segments"]] == [12, 8, 8]
    assert report["usage"] == ledger["usage"]
    assert report["unassigned"]["usage"] == ledger["unassigned_usage"]
    assert report["coverage"]["reviewed_steps"] == 7 and report["coverage"]["total_units"] == 2
    assert report["units"][0]["usage"] == ledger["tasks"][0]["usage"]
    assert report["units"][0]["unit_id"] == ledger["tasks"][0]["stable_id"]
    assert len(report["units"][0]["segment_ids"]) == 2
    assert 99 in report["units"][0]["unreviewed"]["step_positions"]
    assert_reconciled(report)
    assert run.to_dict(include_raw=True) == original and build_task_usage_ledger(run) == ledger
    assert b"PRIVATE_" not in doc.to_json_bytes() and "PRIVATE_" not in json.dumps(report)
    assert not any(key in report for key in ("work", "outcomes", "overnight", "evidence"))


def test_empty_overlay_keeps_all_assigned_positions_explicitly_unreviewed():
    run = mixed_recording()
    doc = intents.create_task_intents(run)
    report = intents.build_task_intent_review(run, doc)
    assert report["segments"] == report["units"] == []
    assert report["reviewed"]["step_count"] == 0 and report["reviewed"]["usage"]["tokens"] == 0
    assert report["unreviewed"]["step_count"] == 144 and report["unassigned"]["step_count"] == 1
    assert report["coverage"]["untouched_units"] == 2
    assert_reconciled(report)


@pytest.mark.parametrize(("prompt", "positions", "code"), [
    (70, [100], "task_intent_position_not_owned"), (1, [71], "task_intent_position_not_owned"),
    (1, [0], "task_intent_position_not_owned"), (2, [2], "invalid_task_intent_prompt"),
])
def test_foreign_unassigned_and_nonprompt_positions_cannot_gain_reviewed_ownership(prompt, positions, code):
    run = mixed_recording()
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                         prompt_position=prompt, step_positions=positions, title="not authority")
    assert caught.value.code == code


def test_child_without_a_resolved_owner_and_copied_context_are_unassigned_not_reviewable():
    run = mixed_recording()
    run.steps[100]["parent_id"] = "missing"
    run.steps[100]["agent"] = "unowned-worker"
    run.steps[101]["_atif"] = {"is_copied_context": True}
    ledger = build_task_usage_ledger(run)
    assert 100 in ledger["unassigned_step_positions"] and 101 in ledger["unassigned_step_positions"]
    for position in (100, 101):
        with pytest.raises(intents.TaskIntentsError) as caught:
            intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                             prompt_position=1, step_positions=[position], title="not newly owned")
        assert caught.value.code == "task_intent_position_not_owned"


def test_segments_are_sorted_disjoint_exact_positions_not_source_spans():
    run = mixed_recording()
    original = sidecar(run)
    for positions in ([100, 2], [2, 2], [], [True], [2.0], [-1], [145], "2,100", {2, 100}):
        with pytest.raises(intents.TaskIntentsError) as caught:
            intents.save_task_intent_segment(run, original, prompt_position=1, step_positions=positions, title="bad")
        assert caught.value.code == "invalid_task_intent_positions"
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.save_task_intent_segment(run, original, prompt_position=1, step_positions=[100], title="overlap")
    assert caught.value.code == "overlapping_task_intent_positions"
    assert original.to_dict()["segments"][0]["step_positions"] == [2, 100, 120]


def test_copy_on_write_update_releases_old_membership_remove_and_deterministic_ids():
    run = mixed_recording()
    first = sidecar(run)
    moved = intents.save_task_intent_segment(run, first, prompt_position=70, step_positions=[71],
                                            title="Explicit reassignment to another recorded unit", segment_id="intent-1")
    assert first.to_dict()["segments"][0]["step_positions"] == [2, 100, 120]
    assert moved.to_dict()["segments"] == [{"id": "intent-1", "title": "Explicit reassignment to another recorded unit",
                                           "prompt_position": 70, "step_positions": [71]}]
    second = intents.save_task_intent_segment(run, moved, prompt_position=1, step_positions=[2], title="new")
    assert [row["id"] for row in second.to_dict()["segments"]] == ["intent-1", "intent-2"]
    removed = intents.remove_task_intent_segment(run, second, segment_id="intent-1")
    assert [row["id"] for row in removed.to_dict()["segments"]] == ["intent-2"]
    assert b"Explicit reassignment" not in removed.to_json_bytes()
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.remove_task_intent_segment(run, removed, segment_id="missing")
    assert caught.value.code == "task_intent_not_found"


def test_known_zero_missing_partial_and_estimated_totals_stay_distinct_and_reconciled():
    def known():
        return field_evidence("observed", basis="controlled_source")

    def absent():
        return field_evidence("unavailable", basis="controlled_absence")

    def estimated():
        return field_evidence("estimated", basis="controlled_estimate")

    def fields(**overrides):
        return {f"tokens.{name}": overrides.get(name, absent())
                for name in ("total", "input", "output", "cache_read", "cache_write", "reasoning")}
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "request"}]},
        {"role": "assistant", "tokens": {"total": 0, "cache_read": 0},
         "field_evidence": fields(total=known(), cache_read=known())},
        {"role": "assistant", "tokens": {}, "field_evidence": fields()},
        {"role": "assistant", "tokens": {"input": 40}, "field_evidence": fields(input=known())},
        {"role": "assistant", "tokens": {"total": 150}, "field_evidence": fields(total=estimated())},
    ], format="atif")
    for row in run.steps:
        row["_atif"] = {"llm_call_count": 1}
    doc = intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                          prompt_position=0, step_positions=[1, 2, 3, 4], title="reviewed counters")
    report = intents.build_task_intent_review(run, doc)
    usage = report["segments"][0]["usage"]
    assert usage["tokens"] == 40 and usage["observed"] == 1 and usage["partial"] == 1 and usage["missing"] == 2
    assert usage["cached_input"] == 0 and usage["cached_input_observed"] == 1
    assert report["segments"][0]["estimates"] == {
        "tokens": 150, "rows": 1, "missing_total_rows": 0, "included_in_usage": False, "basis": "recorded_total_estimates"}
    assert report["segments"][0]["usage_breakdown"]["components_additive"] is False
    assert_reconciled(report)


def test_whole_recording_estimates_preserve_observed_zero_and_missing_estimate_quantity():
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "request"}]},
        {"role": "assistant", "tokens": {"total": 100}},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {}},
    ], tokens_estimated=True)
    doc = intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                          prompt_position=0, step_positions=[1, 2, 3], title="estimates")
    report = intents.build_task_intent_review(run, doc)
    assert report["usage"]["tokens"] == 0 and report["usage"]["missing"] == 3
    assert report["reviewed"]["estimates"] == {
        "tokens": 100, "rows": 3, "missing_total_rows": 1, "included_in_usage": False, "basis": "recorded_total_estimates"}
    assert_reconciled(report)


def test_whole_unit_review_grouping_remains_independent_of_within_unit_intents():
    run = mixed_recording()
    ledger = build_task_usage_ledger(run)
    definitions = {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": task_definitions_snapshot_sha256(run), "step_count": len(run.steps)},
        "groups": [{"id": "merged", "title": "Two reviewed request units", "prompt_positions": [1, 70]}]}
    grouped = project_task_groups(run, ledger, definitions)
    report = intents.build_task_intent_review(run, sidecar(run))
    assert project_task_groups(run, build_task_usage_ledger(run), definitions) == grouped
    assert report["usage"] == ledger["usage"] and report["units"][0]["usage"] == ledger["tasks"][0]["usage"]
    assert report["source"]["snapshot_sha256"] != definitions["source"]["snapshot_sha256"]


def test_ownership_only_raw_launch_change_rejects_old_pin_even_when_source_rows_match():
    base = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": "request"}], "session_id": "root"},
        {"role": "assistant", "session_id": "root", "tokens": {"total": 10},
         "tool_calls": [{"tool_name": "spawn_agent", "tool_id": "launch"}]},
        {"role": "assistant", "session_id": "child", "parent_session_id": "root",
         "is_sub_agent": True, "tokens": {"total": 7}},
    ], format="codex")
    run = replace(base, raw={"_codex_sub_agents": [{"agent_id": "child", "spawned_by": "launch"}]})
    doc = intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                          prompt_position=0, step_positions=[2], title="owned worker")
    full = tv.Trajectory.from_dict(run.to_dict(include_raw=True))
    light = tv.Trajectory.from_dict(run.to_dict())
    assert full.steps == light.steps
    assert intents.build_task_intent_review(full, doc)["reviewed"]["usage"]["tokens"] == 7
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.validate_task_intents(light, doc)
    assert caught.value.code == "task_intents_snapshot_mismatch"


def test_immutable_defensive_sidecar_and_projection_copies():
    run = mixed_recording()
    doc = sidecar(run)
    data = doc.to_dict()
    data["segments"][0]["title"] = "caller mutation"
    assert doc.document["segments"][0]["title"] != "caller mutation"
    with pytest.raises(TypeError):
        doc.document["segments"][0]["step_positions"][0] = 99
    with pytest.raises(FrozenInstanceError):
        doc.document = {}
    assert copy.deepcopy(doc) is doc and "Reviewer intent" not in repr(doc)
    report = intents.build_task_intent_review(run, doc)
    report["segments"][0]["usage"]["tokens"] = 999999
    report["units"][0]["unreviewed"]["step_positions"].clear()
    assert intents.build_task_intent_review(run, doc)["segments"][0]["usage"]["tokens"] == 30


@pytest.mark.parametrize("title", ["", " ", "x" * 121, "\x00", "\n", "\x7f", "\ud800", None, 1, True])
def test_invalid_titles_are_rejected_with_fixed_safe_errors(title):
    run = mixed_recording()
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                         prompt_position=1, step_positions=[2], title=title)
    assert caught.value.code == "invalid_task_intent_title"
    assert str(caught.value) == "Invalid source-bound task intent segments."


@pytest.mark.parametrize("identifier", ["", "_bad", "-bad", "../private", "with space", "x" * 129, "中文", 1, True, []])
def test_invalid_ids_are_not_native_references_or_paths(identifier):
    run = mixed_recording()
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.save_task_intent_segment(run, intents.create_task_intents(run),
                                         prompt_position=1, step_positions=[2], title="valid", segment_id=identifier)
    assert caught.value.code == "invalid_task_intent_id"


@pytest.mark.parametrize("where", ["root", "source", "segment"])
def test_closed_sidecar_rejects_unknown_fields(where):
    run = mixed_recording()
    data = sidecar(run).to_dict()
    target = data if where == "root" else data["source"] if where == "source" else data["segments"][0]
    target["url"] = "https://example.invalid/PRIVATE_UNKNOWN"
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.validate_task_intents(run, data)
    assert "PRIVATE_" not in str(caught.value)


def test_duplicate_ids_unsorted_positions_and_overlapping_direct_imports_are_rejected():
    run = mixed_recording()
    original = sidecar(run).to_dict()
    duplicate = copy.deepcopy(original)
    duplicate["segments"].append({**duplicate["segments"][0], "step_positions": [3]})
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.validate_task_intents(run, duplicate)
    assert caught.value.code == "duplicate_task_intent_id"
    duplicate["segments"][1]["id"] = "another"
    duplicate["segments"][1]["step_positions"] = [100]
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.validate_task_intents(run, duplicate)
    assert caught.value.code == "overlapping_task_intent_positions"
    original["segments"][0]["step_positions"] = [100, 2]
    with pytest.raises(intents.TaskIntentsError):
        intents.validate_task_intents(run, original)


@pytest.mark.parametrize("data", [b"", b"[]", b"null", b"{", b'{"x":1,"x":2}', b'{"x":NaN}', b'{"x":1e999}',
                                   b'{"x":"\\ud800"}', b"[" * 20 + b"0" + b"]" * 20, b"\xff", "{}", Path("not-read")])
def test_reader_is_strict_bounded_bytes_only_and_never_echoes_payload(data):
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.read_task_intents(mixed_recording(), data)
    assert isinstance(caught.value, TrajVizError) and caught.value.code == "invalid_task_intents_json"


def test_size_segment_and_total_position_limits():
    run = mixed_recording(600)
    data = intents.create_task_intents(run).to_dict()
    # Exact500 rows structurally valid; direct semantic ownership is still checked.
    data["segments"] = [{"id": f"part-{position}", "title": "reviewed", "prompt_position": 1, "step_positions": [position]}
                        for position in range(500)]
    structural = intents.TaskIntents(data)
    assert len(structural.document["segments"]) == 500
    data["segments"].append({"id": "extra", "title": "reviewed", "prompt_position": 1, "step_positions": [500]})
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.TaskIntents(data)
    assert caught.value.code == "task_intents_limit"
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.read_task_intents(run, b" " * (intents.MAX_BYTES + 1))
    assert caught.value.code == "task_intents_limit"


def test_same_length_changed_recording_or_foreign_source_cannot_accept_old_overlay():
    run = mixed_recording()
    doc = sidecar(run)
    changed = mixed_recording()
    changed.steps[3]["parts"][0]["text"] = "changed unselected source"
    for other in (changed, replace(run, format="different"), replace(run, tokens_estimated=True)):
        with pytest.raises(intents.TaskIntentsError) as caught:
            intents.validate_task_intents(other, doc)
        assert caught.value.code == "task_intents_snapshot_mismatch"


def test_pure_create_edit_validate_build_and_read_do_not_open_or_execute_source(monkeypatch):
    run = mixed_recording()
    doc = sidecar(run)

    def forbidden(*args, **kwargs):
        raise AssertionError("source must remain inert")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    restored = intents.read_task_intents(run, doc.to_json_bytes())
    assert restored.sha256 == doc.sha256
    assert_reconciled(intents.build_task_intent_review(run, restored))
    assert intents.remove_task_intent_segment(run, restored, segment_id="intent-1").to_dict()["segments"] == []


def test_portable_full_light_replay_without_source_reads_when_ownership_is_retained(monkeypatch):
    run = mixed_recording()
    doc = sidecar(run)
    expected = intents.build_task_intent_review(run, doc)
    snapshots = [run.to_dict(include_raw=raw) for raw in (False, True)]

    def forbidden(*args, **kwargs):
        raise AssertionError("portable source must remain inert")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for value in snapshots:
        restored = tv.Trajectory.from_dict(value)
        replayed = intents.read_task_intents(restored, doc.to_json_bytes())
        assert intents.build_task_intent_review(restored, replayed) == expected


def test_standalone_schema_accessor_and_exact_canonical_bytes():
    from jsonschema import Draft202012Validator

    run = mixed_recording()
    doc = sidecar(run)
    schema = intents.task_intents_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(doc.to_dict())
    assert doc.sha256 == hashlib.sha256(doc.to_json_bytes()).hexdigest()
    assert intents.read_task_intents(run, json.dumps(doc.to_dict(), indent=2).encode()).to_json_bytes() == doc.to_json_bytes()
    schema["additionalProperties"] = True
    assert intents.task_intents_schema()["additionalProperties"] is False


def test_native195_five_unit_replay_preserves_delayed_worker_and_independent_token_oracle(tmp_path, monkeypatch):
    from tests.test_task_evidence_e2e import build_mixed_codex_session

    source, expected = build_mixed_codex_session(tmp_path / "mixed", marker="INTENT")
    run = tv.load(source)
    ledger = build_task_usage_ledger(run)
    assert len(run.steps) == 195 and len(ledger["tasks"]) == 5
    assert ledger["usage"]["tokens"] == 35153 and ledger["usage"]["cached_input"] == 16612
    assert [unit["usage"]["tokens"] for unit in ledger["tasks"]] == [4147, 5698, 7067, 8436, 9805]
    child = [position for position, row in enumerate(run.steps) if row.get("is_sub_agent")]
    assert len(child) == 2 and min(child) > ledger["tasks"][1]["prompt_ref"]["step_position"]
    first_call = next(position for position in ledger["tasks"][0]["step_positions"]
                      if run.steps[position].get("tokens", {}).get("total") == 101)
    next_call = next(position for position in ledger["tasks"][1]["step_positions"]
                     if run.steps[position].get("tokens", {}).get("total") == 136)
    doc = intents.save_task_intent_segment(run, intents.create_task_intents(run),
        prompt_position=ledger["tasks"][0]["prompt_ref"]["step_position"],
        step_positions=sorted([first_call, *child]), title="Recorded root operation and owned delayed worker")
    doc = intents.save_task_intent_segment(run, doc,
        prompt_position=ledger["tasks"][1]["prompt_ref"]["step_position"],
        step_positions=[next_call], title="Separate reviewed request")
    report = intents.build_task_intent_review(run, doc)
    assert [segment["usage"]["tokens"] for segment in report["segments"]] == [118, 136]
    assert [segment["usage"]["cached_input"] for segment in report["segments"]] == [50, 63]
    assert report["reviewed"]["usage"]["tokens"] == 254 and report["reviewed"]["usage"]["cached_input"] == 113
    assert report["unreviewed"]["usage"]["tokens"] == 34899 and report["unreviewed"]["usage"]["cached_input"] == 16499
    assert report["units"][0]["unreviewed"]["usage"]["tokens"] == 4029
    assert report["units"][0]["unreviewed"]["usage"]["cached_input"] == 1836
    assert_reconciled(report)
    snapshots = [run.to_dict(include_raw=raw) for raw in (False, True)]
    source.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("no original source read or recorded command execution")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for value in snapshots:
        restored = tv.Trajectory.from_dict(value)
        restored_doc = intents.read_task_intents(restored, doc.to_json_bytes())
        assert intents.build_task_intent_review(restored, restored_doc) == report
    assert not expected["marker"].exists()


def test_structural_maximum_positions_is_accepted_without_truncation():
    data = {"type": intents.TYPE, "schema_version": 1,
            "source": {"snapshot_sha256": "0" * 64, "step_count": 100000},
            "segments": [{"id": "one", "title": "Literal reviewer label", "prompt_position": 0,
                          "step_positions": list(range(100000))}]}
    doc = intents.TaskIntents(data)
    assert len(doc.document["segments"][0]["step_positions"]) == 100000
    assert doc.document["segments"][0]["step_positions"][-1] == 99999
    assert len(doc.to_json_bytes()) < intents.MAX_BYTES


def test_no_recorded_request_does_not_create_a_reviewable_unit():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"total": 7},
                                    "parts": [{"type": "text", "text": "preamble"}]}])
    doc = intents.create_task_intents(run)
    report = intents.build_task_intent_review(run, doc)
    assert report["coverage"]["total_units"] == 0 and report["unassigned"]["usage"]["tokens"] == 7
    assert report["reviewed"]["step_count"] == report["unreviewed"]["step_count"] == 0
    assert_reconciled(report)
    with pytest.raises(intents.TaskIntentsError) as caught:
        intents.save_task_intent_segment(run, doc, prompt_position=0, step_positions=[0], title="not a request")
    assert caught.value.code == "invalid_task_intent_prompt"
