"""Recorded playback follows exact source positions with qualified clock fallback."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError, replace
import gc
import json
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import review_notes, workflow_playback as playback
from agent_trajviz.insight.tasks import build_task_usage_ledger


def long_recording(count=2105):
    run = tv.Trajectory.from_steps([
        {"role": "user" if position in (3, 1001) else "assistant",
         "parts": [{"type": "text", "text": f"PRIVATE_SOURCE_BODY_{position}"}],
         "tokens": {"total": 0 if position in (3, 1001) else 10}}
        for position in range(count)
    ])
    for step in run.steps:
        step["index"] = 7
        step["source_path"] = "/private/PRIVATE_SOURCE_PATH"
    return run


def native_recording(tmp_path, timestamps=(3000, 1000, 1000, 2000)):
    source = tmp_path / "native.json"
    source.write_text(json.dumps({"info": {"id": "controlled-native"},
        "messages": [{"info": {"id": f"m{position}", "role": "user" if position == 0 else "assistant",
                                "time": {"created": timestamp}},
                      "parts": [{"type": "text", "text": "PRIVATE_NATIVE_SOURCE"}]}
                     for position, timestamp in enumerate(timestamps)]}))
    return tv.load(source)


def test_full_run_cursor_uses_exact_positions_with_duplicate_native_indices():
    run = long_recording()
    original = copy.deepcopy(run.to_dict(include_raw=True))
    ledger = build_task_usage_ledger(run)
    index = playback.build_workflow_playback_index(run)
    sequence = playback.build_workflow_playback_sequence(index)
    report = playback.build_workflow_playback(run, ordinal=2104, sequence=sequence)
    assert sequence.positions == tuple(range(2105))
    assert playback.playback_position_at(sequence, 2104) == 2104
    assert playback.playback_ordinal_for_position(sequence, 2104) == 2104
    assert report["cursor"] == {"ordinal": 2104, "step_position": 2104, "previous_ordinal": 2103,
        "next_ordinal": None, "previous_position": 2103, "next_position": None,
        "recorded_timestamp_ms": None, "at_start": False, "at_end": True}
    assert report["source"] == {"step_count": 2105, "identity_basis": "loaded_run"}
    assert report["order"]["basis"] == "recorded_source_position"
    assert run.to_dict(include_raw=True) == original and build_task_usage_ledger(run) == ledger
    assert "PRIVATE_" not in json.dumps(report)
    assert not any(key in index.__dict__ for key in ("steps", "parts", "raw", "tasks", "prompt"))
    assert len(repr(index)) < 500 and len(repr(sequence)) < 500


def small_snapshot_digest(monkeypatch, max_nodes=50):
    """Shrink the review snapshot budget so a short run models a long one."""
    built = []
    digest = review_notes.SnapshotDigest

    def bounded(**options):
        built.append(options)
        return digest(**{**options, "max_nodes": max_nodes})

    monkeypatch.setattr(review_notes, "SnapshotDigest", bounded)
    return built


def test_index_build_does_not_depend_on_snapshot_digest_budget(monkeypatch):
    # Review notes pin a recording with a fixed digest budget far below
    # MAX_STEPS. Playback shows no hash, so it must neither hash the run nor
    # fail when that hash would exceed its budget.
    run = long_recording(50)
    built = small_snapshot_digest(monkeypatch)
    with pytest.raises(review_notes.ReviewNotesError):
        review_notes.review_snapshot_sha256(run)
    built.clear()
    index = playback.build_workflow_playback_index(run)
    report = playback.build_workflow_playback(run, ordinal=49, index=index)
    assert built == []
    assert report["cursor"]["step_position"] == 49
    assert report["source"] == {"step_count": 50, "identity_basis": "loaded_run"}


def test_chapters_reuse_genuine_root_turn_boundaries_without_work_or_grouping_claims():
    run = long_recording(145)
    run.steps[2]["parts"] = [{"type": "text", "text": "synthetic continue", "synthetic": True}]
    run.steps[2]["role"] = "user"
    run.steps[7]["role"] = "user"
    run.steps[7]["is_sub_agent"] = True
    run.steps[10]["role"] = "user"
    run.steps[10]["_atif"] = {"is_copied_context": True}
    run.steps[11]["role"] = "user"
    run.steps[11]["is_compaction_checkpoint"] = True
    run.steps[100]["role"] = "user"
    run.steps[100]["parts"] = [{"type": "image"}]
    report = playback.build_workflow_playback(run)
    boundaries = [task["prompt_ref"]["step_position"] for task in build_task_usage_ledger(run)["tasks"]]
    assert boundaries == [3, 100]
    assert [(row["start_position"], row["stop_position"]) for row in report["chapters"]] == [(3, 100), (100, 145)]
    assert [row["prompt_ref"] for row in report["chapters"]] == [{"step_position": 3}, {"step_position": 100}]
    assert report["scope"]["chapter_basis"] == "recorded_user_turn"
    assert report["scope"]["chapter_span_basis"] == "source_position"
    assert sum(row["matching_steps"] for row in report["chapters"]) == 142


def test_filtered_sequence_source_order_and_hidden_chapter_boundaries_are_exact():
    run = long_recording()
    index = playback.build_workflow_playback_index(run)
    selected = [0, 99, 100, 1001, 2104]
    sequence = playback.build_workflow_playback_sequence(index, filter_positions=selected)
    selected.append(2105)  # Input mutation cannot alter the owned sequence.
    assert sequence.positions == (0, 99, 100, 1001, 2104)
    assert playback.playback_position_at(sequence, 4) == 2104
    assert playback.playback_ordinal_for_position(sequence, 3) is None
    report = playback.build_workflow_playback(run, ordinal=4, sequence=sequence)
    assert report["scope"]["matching_steps"] == 5 and report["scope"]["filtered_out"] == 2100
    assert report["chapters"][0]["start_ordinal"] is None
    assert report["chapters"][0]["matching_steps"] == 2
    assert report["chapters"][1]["start_ordinal"] == 3
    assert report["chapters"][1]["matching_steps"] == 2


def test_bounded_chapter_paging_does_not_send_full_positions_or_raw_text():
    run = long_recording(310)
    for step in run.steps:
        step["role"] = "user"
    report = playback.build_workflow_playback(run, offset=200, limit=100)
    assert len(report["chapters"]) == 100
    assert report["window"] == {"offset": 200, "limit": 100, "total": 310, "returned": 100, "has_more": True}
    assert report["chapters"][0]["start_position"] == 200
    assert "positions" not in report and "PRIVATE_" not in json.dumps(report)
    tail = playback.build_workflow_playback(run, offset=300, limit=100)
    assert tail["window"]["returned"] == 10 and not tail["window"]["has_more"]


def test_native_single_member_timestamp_mode_sorts_stable_ties_without_changing_source(tmp_path):
    run = native_recording(tmp_path)
    original = copy.deepcopy(run.steps)
    index = playback.build_workflow_playback_index(run)
    sequence = playback.build_workflow_playback_sequence(index, order="timestamp")
    assert sequence.positions == (1, 2, 3, 0)
    report = playback.build_workflow_playback(run, order="timestamp", ordinal=1, sequence=sequence)
    assert report["cursor"]["step_position"] == 2 and report["cursor"]["recorded_timestamp_ms"] == 1000
    assert report["order"] == {"requested": "timestamp", "applied": "timestamp", "status": "available",
        "basis": "opencode_single_member_epoch_ms_v1", "clock_comparability": "native_single_source",
        "reason_codes": []}
    assert report["coverage"]["timestamps"] == {"known": 4, "missing": 0, "invalid": 0, "total": 4}
    assert report["chapters"][0]["start_position"] == 0 and report["chapters"][0]["start_ordinal"] == 3
    assert run.steps == original


def test_native_timing_coverage_is_for_selected_population_and_never_fills_gaps(tmp_path):
    run = native_recording(tmp_path, timestamps=(3000, None, 1000, 2000))
    index = playback.build_workflow_playback_index(run)
    full = playback.build_workflow_playback(run, order="timestamp", index=index)
    assert full["order"]["applied"] == "recorded" and full["order"]["status"] == "fallback"
    assert "missing_recorded_timestamps" in full["order"]["reason_codes"]
    assert full["coverage"]["timestamps"]["missing"] == 1
    sequence = playback.build_workflow_playback_sequence(index, order="timestamp", filter_positions=[0, 2, 3])
    assert sequence.positions == (2, 3, 0)
    filtered = playback.build_workflow_playback(run, order="timestamp", sequence=sequence)
    assert filtered["coverage"]["timestamp_order_available"] is True


@pytest.mark.parametrize("value", [False, True, "1000", -1, 0, float("nan"), float("inf"), 2**1024, 253402300800000])
def test_invalid_normalized_timestamps_refuse_mode_without_inventing_time(tmp_path, value):
    run = native_recording(tmp_path)
    run.steps[1]["time_created_ms"] = value
    report = playback.build_workflow_playback(run, order="timestamp")
    assert report["order"]["applied"] == "recorded"
    assert report["coverage"]["timestamps"]["invalid"] == 1
    assert "invalid_recorded_timestamps" in report["order"]["reason_codes"]
    assert report["cursor"]["step_position"] == 0


@pytest.mark.parametrize("fmt", ["custom", "codex", "claude_code", "pi", "atif", "otlp"])
def test_foreign_format_and_native_looking_clock_extensions_cannot_qualify(fmt):
    run = long_recording(4)
    run = replace(run, format=fmt)
    for position, step in enumerate(run.steps):
        step["time_created_ms"] = 4000 - position * 1000
        step["clock_domain"] = "same-domain-declaration"
    report = playback.build_workflow_playback(run, order="timestamp")
    assert report["order"]["applied"] == "recorded"
    assert report["coverage"]["timestamps"]["known"] == 4
    assert report["coverage"]["timestamp_order_available"] is False
    assert "unsupported_native_clock_profile" in report["order"]["reason_codes"]
    assert "unsupported_clock_declaration" in report["order"]["reason_codes"]


def test_memory_opencode_format_name_and_plugin_declarations_do_not_qualify(tmp_path):
    run = replace(long_recording(4), format="opencode")
    for position, step in enumerate(run.steps):
        step["time_created_ms"] = (4 - position) * 1000
    assert "native_source_provenance_unavailable" in playback.build_workflow_playback(run, order="timestamp")["order"]["reason_codes"]
    native = native_recording(tmp_path)
    native.raw["_adapter_declarations"] = {"adapter": {"id": "opencode", "version": "1", "api_version": 1, "dialect": None},
                                         "basis": "adapter_declared", "capabilities": [], "metadata": {}, "provenance": {}}
    assert not playback.build_workflow_playback(native, order="timestamp")["coverage"]["timestamp_order_available"]


def test_multiple_native_members_and_archive_provenance_are_not_one_clock(tmp_path):
    run = native_recording(tmp_path)
    manifest = run.raw["_import_manifest"]
    manifest["members"].append({**manifest["members"][0], "id": "child:second", "name": "second.json", "role": "child"})
    report = playback.build_workflow_playback(run, order="timestamp")
    assert "multiple_or_missing_source_members" in report["order"]["reason_codes"]
    manifest["members"].pop()
    manifest["container"] = "archive"
    assert not playback.build_workflow_playback(run, order="timestamp")["coverage"]["timestamp_order_available"]


def test_conflicting_partial_or_uniform_foreign_clock_claims_all_refuse(tmp_path):
    run = native_recording(tmp_path)
    run.steps[0]["clock_domain"] = "clock-A"
    run.steps[1]["metadata"] = {"clock_domain": "clock-B"}
    report = playback.build_workflow_playback(run, order="timestamp")
    assert {"unsupported_clock_declaration", "incomplete_clock_declaration", "conflicting_clock_declarations"} <= set(report["order"]["reason_codes"])
    for step in run.steps:
        step["clock_domain"] = "clock-A"
        step.pop("metadata", None)
    assert not playback.build_workflow_playback(run, order="timestamp")["coverage"]["timestamp_order_available"]


def test_inherited_rows_remain_inspectable_without_current_runtime_timing_claim(tmp_path):
    run = native_recording(tmp_path)
    run.steps[2]["inherited"] = True
    report = playback.build_workflow_playback(run, order="timestamp", ordinal=2)
    assert report["cursor"]["step_position"] == 2
    assert report["scope"]["matching_steps"] == 4
    assert "inherited_timestamp_semantics" in report["order"]["reason_codes"]


def test_no_genuine_requests_and_empty_population_are_explicit():
    run = long_recording(3)
    report = playback.build_workflow_playback(run)
    assert report["chapters"] == [] and report["window"]["total"] == 0
    empty = playback.build_workflow_playback(run, filter_positions=[], order="timestamp")
    assert empty["cursor"]["step_position"] is None and empty["cursor"]["ordinal"] is None
    assert empty["cursor"]["previous_position"] is None and empty["cursor"]["next_position"] is None
    assert "empty_playback_population" in empty["order"]["reason_codes"]
    no_rows = playback.build_workflow_playback(tv.Trajectory(format="custom", steps=[]))
    assert no_rows["source"]["step_count"] == 0 and no_rows["chapters"] == []


@pytest.mark.parametrize("positions", [[True], [1.0], [-1], [4], [1, 1], [2, 1], "0,1", {1, 2}])
def test_filter_positions_are_strict_canonical_source_order(positions):
    index = playback.build_workflow_playback_index(long_recording(4))
    with pytest.raises(playback.WorkflowPlaybackError) as caught:
        playback.build_workflow_playback_sequence(index, filter_positions=positions)
    assert isinstance(caught.value, TrajVizError) and caught.value.code == "invalid_playback_filter"


@pytest.mark.parametrize("ordinal", [True, -1, 4, 1.0, "1", None])
def test_ordinal_resolver_never_coerces_or_substitutes(ordinal):
    sequence = playback.build_workflow_playback_sequence(playback.build_workflow_playback_index(long_recording(4)))
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.playback_position_at(sequence, ordinal)


@pytest.mark.parametrize(("offset", "limit"), [(-1, 100), (True, 100), (0, True), (0, 0), (0, 201), (100001, 1)])
def test_projection_validates_bounded_chapter_windows(offset, limit):
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(long_recording(4), offset=offset, limit=limit)


def test_index_owner_and_sequence_contract_reject_mixed_sources_and_filters():
    first, second = long_recording(4), long_recording(4)
    index = playback.build_workflow_playback_index(first)
    sequence = playback.build_workflow_playback_sequence(index)
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(second, sequence=sequence)
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(first, sequence=sequence, order="timestamp")
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(first, sequence=sequence, filter_positions=[0])
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(first, sequence=sequence, index=playback.build_workflow_playback_index(first))


def test_owned_index_sequence_and_returned_projection_do_not_share_mutable_containers():
    run = long_recording(4)
    index = playback.build_workflow_playback_index(run)
    sequence = playback.build_workflow_playback_sequence(index)
    with pytest.raises(FrozenInstanceError):
        index.step_count = 99
    with pytest.raises(TypeError):
        sequence._ordinals[0] = 99
    assert copy.deepcopy(index) is index and copy.deepcopy(sequence) is sequence
    report = playback.build_workflow_playback(run, sequence=sequence)
    report["chapters"][0]["start_position"] = 99
    assert playback.build_workflow_playback(run, sequence=sequence)["chapters"][0]["start_position"] == 3
    run.steps[0]["time_created_ms"] = 5000
    assert index.timestamps_ms[0] is None


def test_prepared_sequence_frames_do_not_rehash_rebuild_scan_source_or_enumerate_views(monkeypatch):
    run = long_recording()
    index = playback.build_workflow_playback_index(run)
    sequence = playback.build_workflow_playback_sequence(index, filter_positions=[99, 100, 2104])

    def forbidden(*args, **kwargs):
        raise AssertionError("no source scan or external action during cursor projection")

    for name in ("build_task_usage_ledger", "build_workflow_playback_index", "build_workflow_playback_sequence"):
        monkeypatch.setattr(playback, name, forbidden)
    monkeypatch.setattr(review_notes, "SnapshotDigest", forbidden)
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    with patch.object(tv.Trajectory, "views", forbidden):
        for ordinal, expected in enumerate((99, 100, 2104)):
            report = playback.build_workflow_playback(run, ordinal=ordinal, sequence=sequence, limit=1)
            assert report["cursor"]["step_position"] == expected


def test_source_free_portable_replay_preserves_native_timestamp_profile(tmp_path):
    run = native_recording(tmp_path)
    original = playback.build_workflow_playback(run, order="timestamp")
    payloads = [run.to_dict(include_raw=raw) for raw in (False, True)]
    Path(run.source).unlink()
    for payload in payloads:
        restored = tv.Trajectory.from_dict(payload)
        assert playback.build_workflow_playback(restored, order="timestamp") == original


def test_index_build_uses_only_loaded_source_and_never_enumerates_views(tmp_path, monkeypatch):
    run = native_recording(tmp_path)
    Path(run.source).unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("recorded source must remain inert")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    with patch.object(tv.Trajectory, "views", forbidden):
        index = playback.build_workflow_playback_index(run)
        assert playback.build_workflow_playback_sequence(index, order="timestamp").positions == (1, 2, 3, 0)


@pytest.mark.parametrize("boundaries", [[True], [-1], [4], [2, 1], [1, 1]])
def test_unusable_ledger_boundary_coordinates_are_not_accepted_as_chapters(boundaries):
    run = long_recording(4)
    ledger = {"boundary_basis": "recorded_user_turn",
              "tasks": [{"prompt_ref": {"step_position": value}} for value in boundaries]}
    with patch.object(playback, "build_task_usage_ledger", return_value=ledger), pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback_index(run)


def test_index_weak_owner_does_not_retain_recording_bodies_or_match_replacement():
    run = long_recording(4)
    index = playback.build_workflow_playback_index(run)
    owner = index._owner
    del run
    gc.collect()
    assert owner() is None
    with pytest.raises(playback.WorkflowPlaybackError):
        playback.build_workflow_playback(long_recording(4), index=index)


def test_invalid_projection_options_reject_before_building_any_index():
    run = long_recording(4)
    with patch.object(playback, "build_workflow_playback_index", side_effect=AssertionError):
        for options in ({"order": "other"}, {"ordinal": True}, {"ordinal": -1}):
            with pytest.raises(playback.WorkflowPlaybackError):
                playback.build_workflow_playback(run, **options)
