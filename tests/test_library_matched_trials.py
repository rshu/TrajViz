"""Matched trials use pinned bytes and explicit per-metric populations."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, SessionLibrary, library_schema


def _source(path, *, value, text, incomplete=False, use_timestamps=True):
    start = 1_700_000_000_000
    steps = [{"role": "user", "parts": [{"type": "text", "text": text}],
              "time_created_ms": start if use_timestamps else None}]
    for index in range(2):
        known = not incomplete or index == 0
        steps.append({"role": "assistant", "parts": [{"type": "text", "text": text}],
                      "tokens": {"total": value, "cache_read": value // 2} if known else {},
                      "_token_total_observed": known, "_cache_read_observed": known,
                      "time_created_ms": start + index * value if use_timestamps else None,
                      "time_completed_ms": start + (index + 1) * value if use_timestamps else None,
                      "duration": value / 1000})
    path.write_text(json.dumps(tv.Trajectory.from_steps(steps, format="opencode").to_dict(include_raw=False)), encoding="utf-8")


def _catalog(tmp_path, rows):
    root = tmp_path / "sources"
    root.mkdir()
    for slot, variant, options in rows:
        filename = f"{slot}-{variant}.json"
        _source(root / filename, text=filename, **options)
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(root)
    library.refresh()
    entries = {item["entry"]["relative_source"]: item["entry"] for item in library.search()["items"]}
    for slot, variant, _ in rows:
        entry = entries[f"{slot}-{variant}.json"]
        library.set_match_metadata(entry["id"], dataset="controlled", task_id="same task", repo_revision="declared revision",
                                   experiment_id="experiment", trial_id=slot, variant_id=variant)
    return library, root, entries


def _save(library, entries, **options):
    return library.save_cohort("Pinned controlled trials", entry_revisions={entry["id"]: entry["revision"]
                                                                              for entry in entries.values()}, **options)


def _compare(library, cohort, **options):
    return library.compare_trials(cohort["id"], baseline="baseline", candidate="candidate", **options)


@pytest.fixture
def trials(tmp_path):
    return _catalog(tmp_path, [
        ("a", "baseline", {"value": 50}), ("a", "candidate", {"value": 40}),
        ("b", "baseline", {"value": 55}), ("b", "candidate", {"value": 23, "incomplete": True}),
        ("c", "baseline", {"value": 12}), ("c", "candidate", {"value": 32, "use_timestamps": False}),
        ("d", "baseline", {"value": 123}), ("a", "other", {"value": 999}),
    ])


def test_complete_recorded_deltas_and_partial_subtotals_are_separate(trials):
    library, root, entries = trials
    cohort = _save(library, entries)
    report = _compare(library, cohort)
    schema = library_schema("library_trial_comparison")
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(report, schema)
    installed = Path(tv.__file__).parent / "library/schemas/library_trial_comparison.schema.json"
    assert json.loads(installed.read_text(encoding="utf-8")) == schema
    assert str(root) not in json.dumps(report)
    assert [row["keys"]["trial_id"] for row in report["rows"]] == ["a", "b", "c"]
    eligible, partial, weak_timing = report["rows"]
    assert eligible["deltas"]["tokens"] == {"value": -20, "known_subtotal_delta": None, "status": "complete_recorded_pair"}
    assert eligible["deltas"]["cached_input"]["value"] == -10
    requests = eligible["request_comparison"]
    assert requests["rows"] == [{"baseline_position": 0, "candidate_position": 0, "status": "changed_text"}]
    assert requests["counts"]["changed_text"] == 1
    assert eligible["recorded_work_changes"]["verification"]["test_runs"] == 0
    assert eligible["deltas"]["session_duration_ns"]["value"] == -20_000_000
    assert partial["candidate"]["recorded"]["measurements"]["tokens"]["known"] == 1
    assert partial["deltas"]["tokens"] == {"value": None, "known_subtotal_delta": -87, "status": "incomplete_coverage"}
    assert weak_timing["deltas"]["session_duration_ns"]["status"] == "mismatched_timing_basis"
    assert report["distributions"]["tokens"] == {
        "eligible": 3, "included": 2, "excluded": 1, "minimum": -20, "median": 10, "maximum": 40,
        "direction_counts": {"lower": 1, "same": 0, "higher": 1},
        "median_without_one_pair": {"minimum": -20, "maximum": 40},
    }
    legacy = json.loads(json.dumps(report))
    for distribution in legacy["distributions"].values():
        del distribution["direction_counts"], distribution["median_without_one_pair"]
    jsonschema.validate(legacy, schema)
    assert {row["reason"] for row in report["coverage"]["excluded_members"]} == {"other_variant", "missing_peer"}
    assert set(report["limits"].values()) == {"not_established"}


def test_single_pair_and_ties_keep_median_range_honest():
    from agent_trajviz.library._matched_trials import _distribution

    single = _distribution([7], eligible=3)
    assert single["direction_counts"] == {"lower": 0, "same": 0, "higher": 1}
    assert single["median_without_one_pair"] is None
    empty = _distribution([], eligible=3)
    assert empty["median_without_one_pair"] is None and empty["excluded"] == 3
    repeated = _distribution([0, 3, 3], eligible=4)
    assert repeated["direction_counts"] == {"lower": 0, "same": 1, "higher": 2}
    assert repeated["median_without_one_pair"] == {"minimum": 1.5, "maximum": 3}


def test_whole_group_measures_beyond_one_page_and_removes_task_trials_together(tmp_path):
    rows = [
        (f"a{i}", variant, {"value": value})
        for i in range(10) for variant, value in (("baseline", 50), ("candidate", 40))
    ] + [
        ("b", "baseline", {"value": 10}), ("b", "candidate", {"value": 40}),
        ("c", "baseline", {"value": 10}), ("c", "candidate", {"value": 40, "incomplete": True}),
        ("d", "baseline", {"value": 15}), ("d", "candidate", {"value": 32}),
        ("e", "baseline", {"value": 20}),
    ]
    library, root, entries = _catalog(tmp_path, rows)
    for variant in ("baseline", "candidate"):
        library.set_match_metadata(entries[f"b-{variant}.json"]["id"], task_id="another task")
    cohort = _save(library, entries)
    (root / "d-candidate.json").unlink()
    page = _compare(library, cohort)
    assert page["window"]["next_offset"] == 10
    assert page["distributions"]["tokens"]["included"] == 10
    report = library.measure_trial_group(cohort["id"], baseline="baseline", candidate="candidate")
    schema = library_schema("library_trial_group_measurement")
    jsonschema.Draft202012Validator(schema).validate(report)
    installed = Path(tv.__file__).parent / "library/schemas/library_trial_group_measurement.schema.json"
    assert json.loads(installed.read_text(encoding="utf-8")) == schema
    assert str(root) not in json.dumps(report)
    assert report["coverage"] == {"pinned_members": 27, "eligible_pairs": 13, "recorded_pairs": 12,
                                  "excluded_members_by_reason": {"missing_peer": 1}}
    tokens = report["distributions"]["tokens"]
    assert (tokens["eligible"], tokens["included"], tokens["median"]) == (13, 11, -20)
    assert tokens["pair_status_counts"] == {"complete_recorded_pair": 11, "incomplete_coverage": 1,
                                           "source_unavailable": 1}
    assert tokens["contributing_tasks"] == 2
    assert tokens["median_without_one_pair"] == {"minimum": -20, "maximum": -20}
    assert tokens["median_without_one_task"] == {"minimum": -20, "maximum": 60}

    assert "task_resampling" not in report
    measured = library.measure_trial_group(cohort["id"], baseline="baseline", candidate="candidate", resample_tasks=True)
    jsonschema.Draft202012Validator(schema).validate(measured)
    assert measured["distributions"] == report["distributions"]
    resampling = measured["task_resampling"]
    assert resampling["method"] == "paired_task_cluster_percentile_v1"
    assert resampling["seed"] == 0 and resampling["replicates"] == 1000
    assert resampling["metrics"]["tokens"] == {
        "status": "available", "task_count": 2, "interval": {"lower": -20, "upper": 60},
    }
    cli = subprocess.run([
        sys.executable, "-m", "agent_trajviz.library", "--db", str(library.path),
        "cohort", "measure", cohort["id"], "--baseline", "baseline", "--candidate", "candidate",
        "--resample-tasks",
    ], capture_output=True, text=True, timeout=30, check=True)
    assert json.loads(cli.stdout)["data"] == measured


def test_repeated_trials_from_one_task_cannot_produce_a_task_interval(trials):
    library, _root, entries = trials
    cohort = _save(library, entries)
    measured = library.measure_trial_group(cohort["id"], baseline="baseline", candidate="candidate", resample_tasks=True)
    assert measured["distributions"]["tokens"]["included"] == 2
    assert measured["task_resampling"]["metrics"]["tokens"] == {
        "status": "insufficient_task_groups", "task_count": 1, "interval": None,
    }


def test_request_comparison_is_bounded_and_does_not_reveal_literal_text():
    from agent_trajviz.library._matched_trials import _compare_requests, _requests

    text = "input should remain in local recording"
    steps = [{"role": "user", "parts": [{"type": "text", "text": text}]} for _ in range(66)]
    baseline = tv.Trajectory.from_steps(steps, format="opencode")
    candidate = tv.Trajectory.from_steps(steps[:2], format="opencode")
    candidate.steps[1]["field_evidence"]["text"] = {"status": "unknown"}
    comparison = _compare_requests(_requests(baseline), _requests(candidate))
    assert comparison["baseline_count"] == 66
    assert comparison["candidate_count"] == 2
    assert comparison["omitted_rows"] == 2
    assert comparison["counts"] == {"same_text": 1, "changed_text": 0, "text_unavailable": 1,
                                     "baseline_only": 62, "candidate_only": 0}
    assert text not in json.dumps(comparison)


def test_paging_opens_only_pins_in_window_and_reads_saved_matching_metadata(trials):
    library, root, entries = trials
    cohort = _save(library, entries)
    target = entries["b-candidate.json"]
    library.set_match_metadata(target["id"], trial_id="changed metadata")
    (root / "a-baseline.json").unlink()
    with patch.object(library, "open", wraps=library.open) as opened:
        page = _compare(library, cohort, offset=1, limit=1)
    assert page["window"] == {"offset": 1, "limit": 1, "total_pairs": 3, "returned": 1, "next_offset": 2}
    assert [(call.args[0], call.kwargs["expected_revision"]) for call in opened.call_args_list] == [
        (entries[name]["id"], entries[name]["revision"]) for name in ("b-baseline.json", "b-candidate.json")]
    assert page["rows"][0]["keys"]["trial_id"] == "b"
    first, = _compare(library, cohort, limit=1)["rows"]
    assert first["baseline"]["recorded"] is None
    assert first["request_comparison"] is first["recorded_work_changes"] is None
    assert first["candidate"]["recorded"]["steps"] == 3
    assert first["deltas"]["tokens"]["status"] == "source_unavailable"
    assert _compare(library, cohort, offset=999)["window"]["next_offset"] is None


def test_duplicate_and_incomplete_slots_are_excluded_without_loading_sources(trials):
    library, root, entries = trials
    (root / "a-candidate.json").write_bytes((root / "a-baseline.json").read_bytes())
    library.refresh()
    entries["a-candidate.json"] = library.get(entries["a-candidate.json"]["id"])
    library.set_match_metadata(entries["b-baseline.json"]["id"], repo_revision=None)
    library.set_match_metadata(entries["c-candidate.json"]["id"], task_id="different task")
    cohort = _save(library, entries)
    with patch.object(library, "open", side_effect=AssertionError("Unmatched sources must stay closed")):
        report = _compare(library, cohort)
    assert report["rows"] == []
    reasons = {row["pin"]["locator"]: row["reason"] for row in report["coverage"]["excluded_members"]}
    assert reasons["a-baseline.json"] == reasons["a-candidate.json"] == "possible_duplicate"
    assert reasons["b-baseline.json"] == "missing_metadata" and reasons["b-candidate.json"] == "missing_peer"
    assert reasons["c-baseline.json"] == reasons["c-candidate.json"] == "missing_peer"


def test_changed_source_status_remains_visible_across_comparison_attempts(trials):
    library, root, entries = trials
    cohort = _save(library, entries)
    path = root / "a-baseline.json"
    path.write_text(path.read_text(encoding="utf-8").replace("a-baseline.json", "amended source"), encoding="utf-8")
    first, = _compare(library, cohort, limit=1)["rows"]
    assert first["baseline"]["status"] == "stale_revision"
    second, = _compare(library, cohort, limit=1)["rows"]
    assert second["baseline"]["status"] == "changed_since_index"
    assert second["baseline"]["recorded"] is None


def test_cohort_cli_compares_the_same_pinned_window_as_python(trials):
    library, _root, entries = trials
    cohort = _save(library, entries)
    result = subprocess.run([sys.executable, "-m", "agent_trajviz.library", "--db", str(library.path), "cohort", "compare",
                             cohort["id"], "--baseline", "baseline", "--candidate", "candidate", "--limit", "1"],
                            check=True, capture_output=True, text=True)
    assert json.loads(result.stdout)["data"] == _compare(library, cohort, limit=1)
    with pytest.raises(LibraryError) as error:
        _compare(library, cohort, limit=True)
    assert error.value.code == "invalid_window"


def test_matching_uses_complete_trial_identity_even_for_cohorts_with_custom_match_fields(trials):
    library, _root, entries = trials
    library.set_match_metadata(entries["d-baseline.json"]["id"], trial_id="a")
    cohort = _save(library, entries, match_fields=("task_id",))
    report = _compare(library, cohort)
    assert [row["keys"]["trial_id"] for row in report["rows"]] == ["b", "c"]
    reasons = {row["pin"]["locator"]: row["reason"] for row in report["coverage"]["excluded_members"]}
    assert reasons["a-baseline.json"] == reasons["a-candidate.json"] == reasons["d-baseline.json"] == "ambiguous_slot"
