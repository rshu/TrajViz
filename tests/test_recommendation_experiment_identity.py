"""A recorded experiment must link independent, source-qualified observations."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.recommendation_experiments import _same_recording
from test_recommendation_experiments import _pair, _receipt


def _compare(baseline, candidate):
    return baseline.view("diagnostic_recommendations", candidate=candidate, experiment=_receipt(baseline, candidate))


def _reject(baseline, candidate, reason):
    with pytest.raises(tv.RecommendationExperimentError) as error:
        _compare(baseline, candidate)
    assert error.value.code == reason


def test_source_hash_only_change_does_not_make_a_replay_independent():
    baseline, _ = _pair()
    value = baseline.to_dict()
    value["sha256"] = "a" * 64
    value["steps"][71]["source_path"] = "/alternate/archive.json"
    value["steps"][71]["field_evidence"]["text"]["basis"] = "replay-generated"
    candidate = tv.Trajectory.from_dict(value)
    _reject(baseline, candidate, "snapshot_mismatch")


def test_known_matching_native_digest_cannot_be_claimed_as_two_runs():
    baseline, candidate = _pair()
    _reject(replace(baseline, sha256="b" * 64), replace(candidate, sha256="b" * 64), "snapshot_mismatch")


def test_same_claude_family_is_one_recording_across_native_archive_packaging(tmp_path):
    source = Path(__file__).parent / "fixtures/claude_current/session-current.jsonl"
    archive = tmp_path / "transport.zip"
    with ZipFile(archive, "w") as zipped:
        zipped.write(source, f"alternate/{source.name}")
        for child in sorted((source.parent / source.stem / "subagents").glob("*.jsonl")):
            zipped.write(child, f"alternate/{source.stem}/subagents/{child.name}")
    baseline = tv.load(source)
    candidate = tv.load(archive, format="claude_code")
    assert baseline.sha256 != candidate.sha256
    assert _same_recording(baseline, candidate)


def test_different_snapshots_cannot_reuse_the_same_native_check():
    baseline, candidate = _pair()
    for run in (baseline, candidate):
        run.steps[71]["tool_calls"][0]["tool_id"] = "same-recorded-call"
    _reject(baseline, candidate, "snapshot_mismatch")


@pytest.mark.parametrize("visibility", [
    {"redacted": True}, {"metadata": {"hidden": True}}, {"observability": "blocked"}, {"text": ""},
])
def test_hidden_or_empty_request_text_cannot_qualify_a_pair(visibility):
    baseline, candidate = _pair()
    for run in (baseline, candidate):
        run.steps[0]["parts"][0].update(visibility)
    _reject(baseline, candidate, "request_text_unavailable")


@pytest.mark.parametrize(("field", "claim"), [
    ("tool_inputs", {"call_id": "foreign-call"}),
    ("tool_outputs", {"session_id": "foreign-session"}),
    ("tool_outcomes", {"call_id": "foreign-call"}),
])
def test_check_refs_cannot_name_a_foreign_tool_or_session(field, claim):
    baseline, candidate = _pair()
    call = candidate.steps[71]["tool_calls"][0]
    call["tool_id"] = "candidate-check"
    call["metadata"]["field_evidence"][field]["source_refs"] = [claim]
    _reject(baseline, candidate, "check_source_mismatch")


def test_known_different_repositories_cannot_match_the_same_relative_command():
    baseline, candidate = _pair()
    for run, repository in ((baseline, "repository-A"), (candidate, "repository-B")):
        run.steps[71]["tool_calls"][0]["input"]["verification_state"] = {"repository_id": repository}
    _reject(baseline, candidate, "check_context_mismatch")


def test_distinct_checks_in_the_same_repository_keep_their_recorded_outcomes():
    baseline, candidate = _pair()
    for run, revision, call_id in ((baseline, "a" * 40, "before-check"), (candidate, "b" * 40, "after-check")):
        call = run.steps[71]["tool_calls"][0]
        call["tool_id"] = call_id
        call["input"]["verification_state"] = {"repository_id": "repository", "revision": revision, "worktree_clean": True}
    row = next(item for item in _compare(baseline, candidate).data["rows"] if "experiment" in item)
    assert row["experiment"]["baseline"]["summary"]["counts"]["failed"] == 1
    assert row["experiment"]["candidate"]["summary"]["counts"]["passed"] == 1
    assert row["effect"]["status"] == "not_established"


def _part_only_check(run, native_id):
    step = run.steps[71]
    part = next(item for item in step["parts"] if item.get("type") == "tool_call")
    part.update(tool_id=native_id, output=step["tool_calls"][0]["output"])
    step["tool_calls"] = []
    return part


def test_distinct_part_only_checks_keep_native_result_provenance_after_json_replay():
    baseline, candidate = _pair()
    _part_only_check(baseline, "before-part")
    candidate_part = _part_only_check(candidate, "after-part")
    candidate_part["metadata"]["field_evidence"]["tool_outputs"]["source_refs"] = [
        {"call_id": "after-part", "part_index": 30},
    ]
    replay = tv.Trajectory.from_dict(candidate.to_dict())
    row = next(item for item in _compare(baseline, replay).data["rows"] if "experiment" in item)
    before, after = row["experiment"]["baseline"], row["experiment"]["candidate"]
    assert before["summary"]["counts"]["failed"] == 1 and after["summary"]["counts"]["passed"] == 1
    assert after["result_source_ref"]["part_index"] == 30 and after["result_source_ref"]["tool_call_index"] is None
    assert "_tool_locations" not in before and "_tool_locations" not in after


@pytest.mark.parametrize(("case", "reason"), [
    ("same-native-call", "snapshot_mismatch"),
    ("hidden-part", "check_outcome_unavailable"),
    ("foreign-proof", "check_source_mismatch"),
])
def test_part_only_checks_apply_the_same_provenance_and_visibility_guards(case, reason):
    baseline, candidate = _pair()
    _part_only_check(baseline, "before-part")
    part = _part_only_check(candidate, "before-part" if case == "same-native-call" else "after-part")
    if case == "hidden-part":
        part["hidden"] = True
    elif case == "foreign-proof":
        part["metadata"]["field_evidence"]["tool_outputs"]["source_refs"] = [{"call_id": "different-call"}]
    _reject(baseline, tv.Trajectory.from_dict(candidate.to_dict()), reason)


def test_position_cannot_guess_between_two_legacy_tool_parts():
    baseline, candidate = _pair()
    part = _part_only_check(candidate, "one-check")
    candidate.steps[71]["parts"].append({**part, "tool_id": "another-check"})
    _reject(baseline, candidate, "ambiguous_check_position")
