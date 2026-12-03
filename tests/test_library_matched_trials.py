"""Matched trials use pinned bytes and explicit per-metric populations."""
from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, SessionLibrary, library_schema


def _source(path, *, value, text, incomplete=False, partial=False, use_timestamps=True):
    start = 1_700_000_000_000
    steps = [{"role": "user", "parts": [{"type": "text", "text": text}],
              "time_created_ms": start if use_timestamps else None}]
    for index in range(2):
        known = not (incomplete or partial) or index == 0
        steps.append({"role": "assistant", "parts": [{"type": "text", "text": text}],
                      "tokens": {"total": value, "cache_read": value // 2} if known else {"output": value // 4} if partial else {},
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
        _declare(library, entries[f"{slot}-{variant}.json"], trial=slot, variant=variant)
    return library, root, entries


def _declare(library, entry, *, trial, variant):
    library.set_match_metadata(entry["id"], dataset="controlled", task_id="same task", repo_revision="declared revision",
                               experiment_id="experiment", trial_id=trial, variant_id=variant)


def _save(library, entries, **options):
    return library.save_cohort("Pinned controlled trials", entry_revisions={entry["id"]: entry["revision"]
                                                                              for entry in entries.values()}, **options)


def _compare(library, cohort, **options):
    return library.compare_trials(cohort["id"], baseline="baseline", candidate="candidate", **options)


def _statuses(report):
    return [(row["keys"]["trial_id"], row["baseline"]["status"], row["candidate"]["status"]) for row in report["rows"]]


def _side_states(html):
    """Each rendered pair's visible 'Baseline: … · Candidate: …' line."""
    return [re.sub(r"<[^>]+>", "", article.split("</h4><p>", 1)[1].split("</p>", 1)[0])
            for article in html.split("<article>")[1:]]


_REINDEX_NOTE = ("These pins were saved under a different TrajViz version or index settings. "
                 "Save a new trial group from the refreshed library to compare the same recordings.")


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


def test_token_coverage_counts_partial_rows_as_pairwise_comparison_does(tmp_path):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials
    from agent_trajviz.library._matched_trials import _measure

    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the saved work"},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {"total": 10}},
        {"role": "assistant", "tokens": {"output": 4, "reasoning": 2}},
        {"role": "assistant"},
        {"role": "assistant", "tokens": {"total": -3}},
    ], format="opencode")
    coverage = tv.compare(run, run)["headline_usage_coverage"]["reference"]
    measurements = _measure(run)["measurements"]
    tokens = measurements["tokens"]
    assert tokens["known"] == coverage["known"] == 2
    assert tokens["partial"] == coverage["partial"] == 1
    assert tokens["eligible"] - tokens["known"] - tokens["partial"] == coverage["missing"] == 2
    assert tokens["value"] == 14 and tokens["complete"] is False
    assert measurements["cached_input"]["partial"] == measurements["session_duration_ns"]["partial"] == 0

    library, _root, entries = _catalog(tmp_path, [("a", "baseline", {"value": 50}),
                                                   ("a", "candidate", {"value": 40, "partial": True})])
    report = _compare(library, _save(library, entries))
    jsonschema.validate(report, library_schema("library_trial_comparison"))
    row, = report["rows"]
    candidate = row["candidate"]["recorded"]["measurements"]["tokens"]
    assert (candidate["eligible"], candidate["known"], candidate["partial"], candidate["value"]) == (2, 1, 1, 50)
    assert row["deltas"]["tokens"] == {"value": None, "known_subtotal_delta": -50, "status": "incomplete_coverage"}
    html = render_matched_trials(report)
    assert "1 of 2 eligible observations" in html and "1 partial observations" in html
    assert html.count('data-tv-i18n="{partial} partial observations"') == 1
    assert translate("{partial} partial observations", "zh-CN", partial=1) == "1 条部分已知的观测"


def test_shared_non_elapsed_timing_basis_is_withheld_without_claiming_different_bases(tmp_path):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    library, _root, entries = _catalog(tmp_path, [
        ("a", "baseline", {"value": 50, "use_timestamps": False}),
        ("a", "candidate", {"value": 40, "use_timestamps": False}),
    ])
    report = _compare(library, _save(library, entries))
    jsonschema.validate(report, library_schema("library_trial_comparison"))
    row, = report["rows"]
    assert {row[side]["recorded"]["measurements"]["session_duration_ns"]["basis"]
            for side in ("baseline", "candidate")} == {"reported_step_duration_sum"}
    assert row["deltas"]["session_duration_ns"] == {"value": None, "known_subtotal_delta": None,
                                                    "status": "non_elapsed_timing_basis"}
    assert report["distributions"]["session_duration_ns"]["included"] == 0
    html = render_matched_trials(report)
    assert "Timing basis is not elapsed time" in html and "Different timing bases" not in html
    assert translate("Timing basis is not elapsed time", "zh-CN") == "计时依据不是实际经过时间"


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


def test_pins_indexed_by_another_trajviz_version_name_the_index_not_a_changed_recording(trials):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    library, root, entries = trials
    cohort = _save(library, entries)
    note = _REINDEX_NOTE

    assert note not in render_matched_trials(_compare(library, cohort))
    with patch.object(tv, "__version__", "999.0.0"):
        outdated = _compare(library, cohort)
        library.refresh()
        rebuilt = _compare(library, cohort)
    assert _statuses(outdated) == [(trial, "index_outdated", "index_outdated") for trial in "abc"]
    assert _statuses(rebuilt) == [(trial, "index_rebuilt", "index_rebuilt") for trial in "abc"]
    for report in (outdated, rebuilt):
        jsonschema.validate(report, library_schema("library_trial_comparison"))
        assert {row["deltas"]["tokens"]["status"] for row in report["rows"]} == {"source_unavailable"}
        assert report["distributions"]["tokens"]["included"] == 0
    outdated_html, rebuilt_html = render_matched_trials(outdated), render_matched_trials(rebuilt)
    assert "Library index needs refresh" in outdated_html and note in outdated_html
    assert "Re-indexed; recording unchanged" in rebuilt_html and note in rebuilt_html
    assert "Source changed" not in outdated_html + rebuilt_html
    assert translate("Re-indexed; recording unchanged", "zh-CN") == "已重新索引；记录未变化"
    assert translate("Library index needs refresh", "zh-CN") == "会话库索引需要刷新"
    assert translate(note, "zh-CN") == ("这些固定记录是在不同的 TrajViz 版本或索引设置下保存的。"
                                        "请从刷新后的会话库保存新的试验组，以比较相同的记录。")

    path = root / "a-baseline.json"
    path.write_text(path.read_text(encoding="utf-8").replace("a-baseline.json", "amended source"), encoding="utf-8")
    with patch.object(tv, "__version__", "999.0.0"):
        library.refresh()
        changed = _compare(library, cohort)
    assert _statuses(changed)[0] == ("a", "stale_revision", "index_rebuilt")
    changed_html = render_matched_trials(changed)
    assert "Source changed" in changed_html and "Re-indexed; recording unchanged" in changed_html


@pytest.mark.parametrize(("change", "first", "second", "label"), [
    ("edit", "stale_revision", "changed_since_index", "Source changed"),
    ("delete", "source_missing", "source_missing", "Source missing"),
])
def test_re_indexed_pins_reread_the_recording_before_calling_it_unchanged(trials, change, first, second, label):
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    library, root, entries = trials
    cohort = _save(library, entries)
    path = root / "a-baseline.json"
    with patch.object(tv, "__version__", "999.0.0"):
        library.refresh()
        if change == "edit":
            path.write_text(path.read_text(encoding="utf-8").replace("a-baseline.json", "amended source"), encoding="utf-8")
        else:
            path.unlink()
        reports = [_compare(library, cohort) for _attempt in range(2)]
    untouched = [(trial, "index_rebuilt", "index_rebuilt") for trial in "bc"]
    assert [_statuses(report) for report in reports] == [[("a", first, "index_rebuilt"), *untouched],
                                                         [("a", second, "index_rebuilt"), *untouched]]
    for report in reports:
        jsonschema.validate(report, library_schema("library_trial_comparison"))
        assert _side_states(render_matched_trials(report))[0] == (
            f"Baseline: {label} · Candidate: Re-indexed; recording unchanged")


def test_an_upgrade_after_re_indexing_asks_for_another_refresh(trials):
    library, _root, entries = trials
    cohort = _save(library, entries)
    with patch.object(tv, "__version__", "999.0.0"):
        library.refresh()
    with patch.object(tv, "__version__", "1000.0.0"):
        outdated = _compare(library, cohort)
        library.refresh()
        rebuilt = _compare(library, cohort)
    assert _statuses(outdated) == [(trial, "index_outdated", "index_outdated") for trial in "abc"]
    assert _statuses(rebuilt) == [(trial, "index_rebuilt", "index_rebuilt") for trial in "abc"]


def test_a_session_family_setting_change_is_named_instead_of_a_changed_recording(tmp_path):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    root = tmp_path / "sources"
    shutil.copytree(Path(__file__).parent / "fixtures/claude_current", root)
    _source(root / "other.json", value=40, text="other.json")
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(root)
    library.refresh()
    entries = {item["entry"]["relative_source"]: item["entry"] for item in library.search()["items"]}
    assert set(entries) == {"session-current.jsonl", "other.json"}
    _declare(library, entries["session-current.jsonl"], trial="a", variant="baseline")
    _declare(library, entries["other.json"], trial="a", variant="candidate")
    cohort = _save(library, entries)
    family = next(member for member in cohort["members"] if member["locator"] == "session-current.jsonl")
    assert family["include_family"] and len(family["source_receipt"]["consumed"]) > 1

    library.add_root(root, include_family=False)
    library.refresh()
    reports = [_compare(library, cohort) for _attempt in range(2)]
    for report in reports:
        jsonschema.validate(report, library_schema("library_trial_comparison"))
        assert _statuses(report) == [("a", "family_scope_changed", "index_rebuilt")]
        html = render_matched_trials(report)
        assert _side_states(html) == ["Baseline: Session-family setting changed · Candidate: Re-indexed; recording unchanged"]
        assert _REINDEX_NOTE in html and "Source changed" not in html
    assert translate("Session-family setting changed", "zh-CN") == "会话族设置已变化"

    session = root / "session-current.jsonl"
    session.write_text(session.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    assert _statuses(_compare(library, cohort)) == [("a", "stale_revision", "index_rebuilt")]
    library.refresh()
    assert library.get(family["entry_id"])["status"] == "ready"
    assert _statuses(_compare(library, cohort)) == [("a", "stale_revision", "index_rebuilt")]


_FAMILY_SOURCES = {"claude_current": "session-current.jsonl", "codex_current": "root.jsonl"}


def _family_trials(directory, fixture, scopes):
    """Pin two copies of one session family; a root reads its sub-agent files by default, a selected file does not."""
    library = SessionLibrary(directory / "catalog.sqlite", create=True)
    variants = {}
    for variant, scope in zip(("baseline", "candidate"), scopes, strict=True):
        folder = directory / variant
        shutil.copytree(Path(__file__).parent / "fixtures" / fixture, folder)
        selected = folder / _FAMILY_SOURCES[fixture]
        if variant == "candidate":
            # One more byte keeps the copies from being flagged as possible duplicates.
            selected.write_text(selected.read_text(encoding="utf-8") + "\n", encoding="utf-8")
        root = library.add_root(folder) if scope == "root" else library.add_files([selected])[0]
        variants[root["id"]] = variant
    library.refresh()
    entries = {variants[item["entry"]["root_id"]]: item["entry"] for item in library.search()["items"]}
    for variant, entry in entries.items():
        _declare(library, entry, trial="a", variant=variant)
    return library, _save(library, entries)


def test_pins_with_different_session_family_settings_are_not_paired(tmp_path):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    library, cohort = _family_trials(tmp_path, "claude_current", ("root", "files"))
    report = _compare(library, cohort)
    jsonschema.validate(report, library_schema("library_trial_comparison"))
    # The pin read without its sub-agent files has 3 steps; its peer has 6.
    assert report["rows"] == [] and report["coverage"]["eligible_pairs"] == 0
    assert sorted((row["pin"]["include_family"], row["reason"]) for row in report["coverage"]["excluded_members"]) == [
        (False, "mismatched_family_scope"), (True, "mismatched_family_scope")]
    with patch.object(library, "open", side_effect=AssertionError("Unpaired sources must stay closed")):
        assert _compare(library, cohort) == report
    html = render_matched_trials(report)
    assert html.count('data-tv-i18n="Different session-family settings"') == 2
    assert translate("Different session-family settings", "zh-CN") == "会话族设置不同"


@pytest.mark.parametrize("fixture", sorted(_FAMILY_SOURCES))
def test_a_missing_sub_agent_transcript_leaves_recorded_coverage_incomplete(tmp_path, fixture):
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.presenters.library_trials import render_matched_trials

    reports = {}
    for scope in ("files", "root"):
        (tmp_path / scope).mkdir()
        library, cohort = _family_trials(tmp_path / scope, fixture, (scope, scope))
        reports[scope] = _compare(library, cohort)
        jsonschema.validate(reports[scope], library_schema("library_trial_comparison"))
    parent_only, = reports["files"]["rows"]
    family, = reports["root"]["rows"]
    for side in ("baseline", "candidate"):
        recorded = parent_only[side]["recorded"]
        tokens = recorded["measurements"]["tokens"]
        # Every loaded row is known, but the launched sub-agent's transcript was not read.
        assert (tokens["known"], tokens["partial"]) == (tokens["eligible"], 0)
        assert {measurement["complete"] for measurement in recorded["measurements"].values()} == {False}
        assert recorded["missing_child_captures"] == 1
        assert family[side]["recorded"]["missing_child_captures"] == 0
        assert {measurement["complete"] for measurement in family[side]["recorded"]["measurements"].values()} == {True}
        assert family[side]["recorded"]["steps"] > recorded["steps"]
    assert parent_only["deltas"]["tokens"] == {"value": None, "known_subtotal_delta": 0,
                                               "status": "incomplete_coverage"}
    assert parent_only["deltas"]["session_duration_ns"] == {"value": None, "known_subtotal_delta": None,
                                                            "status": "incomplete_coverage"}
    assert {distribution["included"] for distribution in reports["files"]["distributions"].values()} == {0}
    assert family["deltas"]["tokens"] == {"value": 0, "known_subtotal_delta": None, "status": "complete_recorded_pair"}
    html = render_matched_trials(reports["files"])
    assert "Complete recorded coverage" not in html and "1 sub-agent transcripts missing" in html
    assert html.count('data-tv-i18n="{count} sub-agent transcripts missing"') == 6
    family_html = render_matched_trials(reports["root"])
    assert "Complete recorded coverage" in family_html and "sub-agent transcripts missing" not in family_html
    assert translate("{count} sub-agent transcripts missing", "zh-CN", count=1) == (
        "缺少 1 个子智能体对话记录")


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
