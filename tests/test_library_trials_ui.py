"""Matched trial controls open exact pins through the served dashboard."""
from __future__ import annotations

import copy
from datetime import UTC, datetime, timedelta
import json
import os
from pathlib import Path
import random
import socket
from types import SimpleNamespace
import urllib.request
from unittest.mock import patch
import uuid

from gradio_client import Client
import gradio as gr
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.presenters.library_trials import render_matched_trials
from agent_trajviz.library import SessionLibrary
from test_tasks_workflow_http import _download, _function, _key

BASELINE = "baseline"
CANDIDATE = 'candidate <img src="https://example.invalid/pixel" onerror="steal()">'


def _call(app, client, name, values=None):
    """Use actual session HTTP, retaining control updates omitted by Client."""
    callback, values = _function(app, name), values or {}
    data = [None if isinstance(component, gr.State) else values.get(_key(component, index), component.value)
            for index, component in enumerate(callback.inputs)]
    endpoint = app.local_url.rstrip("/") + "/gradio_api/call/" + callback.api_name
    payload = json.dumps({"data": data, "session_hash": client.session_hash}).encode()
    with urllib.request.urlopen(urllib.request.Request(endpoint, payload, {"Content-Type": "application/json"}), timeout=30) as response:
        assert json.load(response)["event_id"]
    with urllib.request.urlopen(endpoint + "/" + client.session_hash, timeout=60) as response:
        lines = response.read().decode().splitlines()
    assert "event: complete" in lines, lines
    output = json.loads(next(line[6:] for line in lines if line.startswith("data: ")))
    return {_key(component, index): value for index, (component, value) in enumerate(zip(callback.outputs, output, strict=True))}


def make_trial_catalog(directory: Path, pairs: int = 12):
    source_root = directory / "selected"
    source_root.mkdir(parents=True)
    paths = {}
    for number in range(pairs):
        for variant, label in ((BASELINE, "baseline"), (CANDIDATE, "candidate")):
            run = tv.Trajectory.from_steps([
                {"role": "user" if position == 0 else "assistant", "session_id": f"trial-{number}-{label}",
                 "text_preview": f"TRIAL-{number}-{label}" if position == 0 else f"Recorded operation {position}",
                 "time_created_ms": 1_700_000_000_000 + position * 100,
                 **({"tokens": {"total": 10 if label == "baseline" else 12, "input": 8 if label == "baseline" else 10,
                    "output": 2, "cache_read": 2 if label == "baseline" else 4, "cache_write": 0, "reasoning": 0},
                    "time_completed_ms": 1_700_000_000_000 + position * 100 + 50} if position else {})}
                for position in range(145)], format="opencode")
            path = source_root / f"trial-{number:02d}-{label}.json"
            path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
            paths[path.name] = (path, str(number), variant)
    orphan = source_root / "orphan.json"
    orphan.write_text(json.dumps(tv.Trajectory.from_steps([{"role": "user", "text_preview": "Unmatched trial"}]).to_dict()))
    library = SessionLibrary(directory / "catalog.sqlite", create=True)
    library.add_root(source_root, label="Controlled trial sources")
    assert library.refresh()["counts"]["ready"] == pairs * 2 + 1
    entries = [item["entry"] for item in library.search(limit=100)["items"]]
    for entry in entries:
        if entry["relative_source"] in paths:
            _path, trial, variant = paths[entry["relative_source"]]
            library.set_match_metadata(entry["id"], dataset="controlled", task_id="controlled-task",
                repo_revision="a" * 40, experiment_id="explicit-experiment", trial_id=trial, variant_id=variant)
    cohort = library.save_cohort('Reviewed <script>inert</script> trials', entry_revisions={entry["id"]: entry["revision"] for entry in entries})
    return SimpleNamespace(library=library, cohort=cohort, paths=paths, db=library.path)


@pytest.fixture(scope="module")
def trials_dashboard(tmp_path_factory):
    from agent_trajviz.insight import insight
    setup = make_trial_catalog(tmp_path_factory.mktemp("library-trials-dashboard"))
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}), \
         patch.object(insight, "load_env_files"):
        app = insight.build_ui(library_path=str(setup.db))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True, inbrowser=False, share=False)
        setup.app = app
        try:
            yield setup
        finally:
            app.close()


def choose_group(setup, client):
    _call(setup.app, client, "list_trial_groups")
    return _call(setup.app, client, "select_trial_group", {"library-trials-cohort": setup.cohort["id"]})


def compare(setup, client):
    return _call(setup.app, client, "analyze_matched_trials", {
        "library-trials-cohort": setup.cohort["id"], "library-trials-baseline": BASELINE, "library-trials-candidate": CANDIDATE})


def selected(setup, *, pair=None):
    """Pass the pair value a served page returned; Open never guesses one."""
    return {"library-trials-cohort": setup.cohort["id"], "library-trials-baseline": BASELINE,
            "library-trials-candidate": CANDIDATE, "library-trials-pair": pair}


def test_presenter_escapes_declared_names_and_keeps_statistics_scoped_to_current_page(tmp_path):
    setup = make_trial_catalog(tmp_path, pairs=1)
    report = setup.library.compare_trials(setup.cohort["id"], baseline=BASELINE, candidate=CANDIDATE)
    before = copy.deepcopy(report)
    html = render_matched_trials(report)
    assert "&lt;script&gt;inert&lt;/script&gt;" in html and "&lt;img" in html
    assert '<img src="https://example.invalid' not in html and "<script>inert" not in html
    assert "this measured page" in html and "Independence, causal effect and official outcomes are not established" in html
    assert "Missing matching metadata" in html and "144" in html
    assert "1 matched pair" in html and "1 matched pairs" not in html
    assert "1 excluded recording" in html and "1 excluded recordings" not in html
    assert report == before
    validate_catalog()
    assert translate("Matched trials", "zh-CN") == "匹配试验"


def test_saved_metadata_discovery_never_opens_source_files(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    with patch.object(SessionLibrary, "open", side_effect=AssertionError("Metadata discovery must not open sources")):
        result = choose_group(setup, client)
    assert [choice[1] for choice in result["library-trials-baseline"]["choices"]] == [BASELINE, CANDIDATE]
    assert result["library-trials-baseline"]["value"] is None and result["library-trials-candidate"]["value"] is None
    assert result["library-trials-analyze"]["interactive"] is False
    assert result["library-trials-report"] == ""


def test_saved_group_list_keeps_the_newest_groups_selectable(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    start = datetime(2026, 1, 1, tzinfo=UTC)
    # Random UUID4 order is unrelated to saving order; here the newest sorts last.
    ranks = list(range(200))
    random.Random(44).shuffle(ranks)
    groups = [{"id": str(uuid.UUID(int=rank, version=4)), "name": f"Saved group {number:03d}",
               "created_at": (start + timedelta(minutes=number)).isoformat()}
              for number, rank in enumerate([*ranks, 200])]
    with patch.object(SessionLibrary, "list_cohorts", return_value=sorted(groups, key=lambda group: group["id"])):
        result = _call(setup.app, client, "list_trial_groups")
    choices = [choice[1] for choice in result["library-trials-cohort"]["choices"]]
    assert choices == [group["id"] for group in reversed(groups[1:])]
    assert "newest 200 saved groups" in result["library-trials-status"]
    assert translate("Showing the newest 200 saved groups.", "zh-CN") == "显示最新的 200 个已保存的组。"
    tied = [{"id": "b", "name": "Beta", "created_at": "2026-02-01T00:00:00+00:00"},
            {"id": "a", "name": "Alpha", "created_at": "not recorded"},
            {"id": "d", "name": "Alpha", "created_at": "2026-02-01T00:00:00"},
            {"id": "c", "name": "Alpha", "created_at": "2026-02-01T01:00:00+01:00"}]
    with patch.object(SessionLibrary, "list_cohorts", return_value=tied):
        result = _call(setup.app, client, "list_trial_groups")
    assert [choice[1] for choice in result["library-trials-cohort"]["choices"]] == ["c", "b", "a", "d"]
    assert "Choose a saved group" in result["library-trials-status"]


def test_partial_measurements_keep_unknowns_and_do_not_enter_distribution(tmp_path):
    setup = make_trial_catalog(tmp_path, pairs=1)
    report = setup.library.compare_trials(setup.cohort["id"], baseline=BASELINE, candidate=CANDIDATE)
    row = report["rows"][0]
    row["baseline"]["recorded"]["measurements"]["tokens"].update(value=0, complete=False, known=1)
    row["deltas"]["tokens"].update(value=None, known_subtotal_delta=0, status="incomplete_coverage")
    report["distributions"]["tokens"].update(included=0, excluded=1, minimum=None, median=None, maximum=None)
    row["deltas"]["session_duration_ns"].update(value=None, known_subtotal_delta=None, status="mismatched_timing_basis")
    html = render_matched_trials(report)
    assert "Known subtotal change: 0" in html and "Incomplete coverage" in html
    assert "Different timing bases" in html and "0 of 1" in html
    assert "Complete recorded coverage" in html


def test_recorded_work_counts_and_exact_seconds_are_visible_without_changing_api_units(tmp_path):
    setup = make_trial_catalog(tmp_path, pairs=1)
    report = setup.library.compare_trials(setup.cohort["id"], baseline=BASELINE, candidate=CANDIDATE)
    row = report["rows"][0]
    row["baseline"]["recorded"]["verification"]["test_runs"] = 21
    row["candidate"]["recorded"]["verification"]["test_runs"] = 28
    row["baseline"]["recorded"]["repository"].update(change_attempts=5, fragment_pairs=3, hunks=2)
    before = copy.deepcopy(report)
    html = render_matched_trials(report)
    assert "Recorded verification attempts" in html and "</th><td>21</td><td>28</td>" in html
    assert "Recorded change attempts" in html and "Recorded fragment pairs" in html and "Recorded patch hunks" in html
    assert "Matched verification returns" in html and "Recorded clean-revision test links" in html
    assert "Session duration (s)" in html and "14.45" in html
    assert row["baseline"]["recorded"]["measurements"]["session_duration_ns"]["value"] == 14_450_000_000
    assert report == before


def test_compare_button_requires_two_distinct_declared_variants(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    choose_group(setup, client)
    same = _call(setup.app, client, "change_trial_variants", {
        **selected(setup), "library-trials-candidate": BASELINE})
    assert same["library-trials-analyze"]["interactive"] is False
    distinct = _call(setup.app, client, "change_trial_variants", selected(setup))
    assert distinct["library-trials-analyze"]["interactive"] is True


def test_served_comparison_pages_exact_pairs_and_opens_both_pins(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    choose_group(setup, client)
    first = compare(setup, client)
    assert "12 matched pairs" in first["library-trials-report"]
    assert "Recorded requests" in first["library-trials-report"]
    assert "Baseline position" in first["library-trials-report"]
    assert "Median range without one pair" in first["library-trials-report"]
    assert "Lower / same / higher" in first["library-trials-report"]
    assert "1 excluded recording" in first["library-trials-report"] and "Measured page: 1–10 of 12" in first["library-trials-report"]
    assert first["library-trials-next"]["interactive"] is True
    second = _call(setup.app, client, "next_matched_trials", selected(setup))
    assert "Measured page: 11–12 of 12" in second["library-trials-report"]
    assert second["library-trials-next"]["interactive"] is False
    assert len(second["library-trials-pair"]["choices"]) == 2
    back = _call(setup.app, client, "previous_matched_trials", selected(setup))
    pair = back["library-trials-pair"]["value"]
    baseline = _call(setup.app, client, "open_trial_baseline", selected(setup, pair=pair))
    assert "Opened the exact pinned trial recording" in baseline["library-trials-status"]
    assert "1,440" in baseline["session-tasks-report"]
    assert _download(setup.app, client)[2]["data"]["usage"]["tokens"] == 1440
    candidate = _call(setup.app, client, "open_trial_candidate", selected(setup, pair=pair))
    assert "1,728" in candidate["session-tasks-report"]
    assert _download(setup.app, client)[2]["data"]["usage"]["tokens"] == 1728


def test_open_queued_behind_a_page_change_never_opens_the_pair_at_the_same_position(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    choose_group(setup, client)
    first = compare(setup, client)
    # Trial ids sort as text: page 1 holds trials 0, 1, 10, 11 and 2-7; page 2 holds 8 and 9.
    label, stale = first["library-trials-pair"]["choices"][1]
    assert label == "2 · controlled-task · 1"
    second = _call(setup.app, client, "next_matched_trials", selected(setup))
    # Open sends the pair the browser showed when clicked; queued behind Next, it runs on page 2.
    refused = _call(setup.app, client, "open_trial_baseline", selected(setup, pair=stale))
    loaded = _download(setup.app, client)[2]
    assert loaded is None, loaded["data"]["tasks"][0]["prompt"]
    assert "The selected pair is not on this page" in refused["library-trials-status"]
    assert "Opened the exact pinned trial recording" not in refused["library-trials-status"]
    refused = _call(setup.app, client, "open_trial_candidate", selected(setup, pair=stale))
    assert "The selected pair is not on this page" in refused["library-trials-status"]
    assert _download(setup.app, client)[2] is None
    with patch.object(SessionLibrary, "inspect_trial_evidence", side_effect=AssertionError("stale evidence")) as evidence:
        stale_evidence = _call(setup.app, client, "inspect_trial_edits", selected(setup, pair=stale))
    evidence.assert_not_called()
    assert stale_evidence["library-trials-evidence"] == ""
    late = _call(setup.app, client, "choose_trial_pair", {"library-trials-pair": stale})
    assert late["library-trials-open-baseline"]["interactive"] is False
    assert late["library-trials-open-candidate"]["interactive"] is False
    assert (translate("The selected pair is not on this page. Choose a matched pair again.", "zh-CN")
            == "所选匹配对不在本页。请重新选择匹配对。")
    label, current = second["library-trials-pair"]["choices"][1]
    assert label == "12 · controlled-task · 9"
    opened = _call(setup.app, client, "open_trial_baseline", selected(setup, pair=current))
    assert "Opened the exact pinned trial recording" in opened["library-trials-status"]
    assert _download(setup.app, client)[2]["data"]["tasks"][0]["prompt"] == "TRIAL-9-baseline"


def test_changed_variant_controls_clear_report_and_do_not_reuse_old_pins(trials_dashboard):
    setup, client = trials_dashboard, Client(trials_dashboard.app.local_url, verbose=False)
    choose_group(setup, client)
    compare(setup, client)
    changed = _call(setup.app, client, "change_trial_variants", {
        **selected(setup), "library-trials-baseline": CANDIDATE, "library-trials-candidate": BASELINE})
    assert changed["library-trials-report"] == "" and changed["library-trials-open-baseline"]["interactive"] is False
    stale = _call(setup.app, client, "next_matched_trials", selected(setup))
    assert stale["library-trials-report"] == "" and "Compare again" in stale["library-trials-status"]


def test_changed_source_is_visible_and_failed_pinned_open_clears_only_that_browser(trials_dashboard):
    setup = trials_dashboard
    a, b = Client(setup.app.local_url, verbose=False), Client(setup.app.local_url, verbose=False)
    for client in (a, b):
        choose_group(setup, client)
        # Both browsers compared the same saved group, so their first pair is the same.
        pair = compare(setup, client)["library-trials-pair"]["value"]
        _call(setup.app, client, "open_trial_candidate", selected(setup, pair=pair))
    path = setup.paths["trial-00-candidate.json"][0]
    old = path.read_bytes()
    try:
        path.write_bytes(old + b"\n")
        failed = _call(setup.app, a, "open_trial_candidate", selected(setup, pair=pair))
        assert "pinned source changed" in failed["library-trials-status"]
        assert _download(setup.app, a)[2] is None
        assert _download(setup.app, b)[2]["data"]["usage"]["tokens"] == 1728
        measured = compare(setup, a)
        assert "Source changed" in measured["library-trials-report"]
        assert "Source unavailable" in measured["library-trials-report"]
        assert measured["library-trials-open-candidate"]["interactive"] is False
    finally:
        path.write_bytes(old)


def test_served_trial_evidence_lazy_escaped_paged_and_bound_to_browser(tmp_path):
    from test_library_trial_evidence import make_evidence_catalog
    from agent_trajviz.insight import insight

    setup = make_evidence_catalog(tmp_path)
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}), \
         patch.object(insight, "load_env_files"):
        app = insight.build_ui(library_path=str(setup.db))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True, inbrowser=False, share=False)
        setup.app = app
        try:
            client = Client(app.local_url, verbose=False)
            choose_group(setup, client)
            values = {**selected(setup), "library-trials-candidate": "candidate"}
            with patch.object(SessionLibrary, "inspect_trial_evidence", side_effect=AssertionError("eager evidence")):
                initial = _call(app, client, "analyze_matched_trials", values)
                assert initial["library-trials-evidence"] == ""
                assert initial["library-trials-inspect-edits"]["interactive"]
            values["library-trials-pair"] = initial["library-trials-pair"]["value"]
            edits = _call(app, client, "inspect_trial_edits", values)
            html = edits["library-trials-evidence"]
            assert "Call at Workflow position" in html and "Different recorded replacement" in html
            assert "&lt;before&gt; 0" in html and "<before>" not in html
            assert edits["library-trials-evidence-next"]["interactive"]
            later = _call(app, client, "next_trial_evidence", values)
            assert not later["library-trials-evidence-next"]["interactive"]
            assert "Edit text unavailable." in later["library-trials-evidence"]
            first = _call(app, client, "previous_trial_evidence", values)
            assert first["library-trials-evidence"] == html
            tests = _call(app, client, "inspect_trial_tests", values)["library-trials-evidence"]
            assert "Recorded test evidence" in tests and "Same exact command" in tests
            assert "Tests passed" in tests and "Tests failed" in tests and "Process exit unavailable." in tests
            assert translate("Inspect recorded edits", "zh-CN") == "查看已记录的编辑"
            second = Client(app.local_url, verbose=False)
            assert _call(app, second, "inspect_trial_tests", {})["library-trials-evidence"] == ""
            setup.paths[0, "candidate"].unlink()
            stale = _call(app, client, "inspect_trial_tests", values)["library-trials-evidence"]
            assert "Refresh the trial comparison" in stale and "pytest tests" not in stale
        finally:
            app.close()


def test_served_pinned_strategy_pages_keep_sources_and_evidence_aligned(tmp_path):
    from agent_trajviz.insight import insight
    from test_library_trial_evidence import make_evidence_catalog

    setup = make_evidence_catalog(tmp_path, count=2)
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}), \
         patch.object(insight, "load_env_files"):
        app = insight.build_ui(library_path=str(setup.db))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True, inbrowser=False, share=False)
        setup.app = app
        try:
            client = Client(app.local_url, verbose=False)
            choose_group(setup, client)
            values = {**selected(setup), "library-trials-candidate": "candidate"}
            with patch.object(SessionLibrary, "inspect_trial_strategy", side_effect=AssertionError("eager strategy")):
                initial = _call(app, client, "analyze_matched_trials", values)
                assert initial["library-trials-inspect-strategy"]["interactive"]
                assert initial["library-trials-evidence"] == ""
            values["library-trials-pair"] = initial["library-trials-pair"]["choices"][1][1]
            page = _call(app, client, "inspect_trial_strategy", values)
            html = page["library-trials-evidence"]
            assert "Pinned trial strategy" in html and "Ordered canonical actions" in html
            assert "Recorded trial totals" in html and "Recorded requests" in html
            assert "Edit evidence preview" in html and "Test evidence preview" in html
            assert "Canonical match" in html and "Workflow position" in html
            assert "&lt;before&gt; 0" in html and "<before>" not in html
            assert "Tests passed" in html and "Tests failed" in html and "Runner summary unavailable" in html
            assert page["library-trials-evidence-next"]["interactive"]
            result = _call(app, client, "next_trial_evidence", values)
            assert "Action rows 11" in result["library-trials-evidence"]
            assert "Edit evidence preview" in result["library-trials-evidence"]
            assert not result["library-trials-evidence-next"]["interactive"]
            assert translate("Inspect trial strategy", "zh-CN") == "查看试验策略"
            independent = Client(app.local_url, verbose=False)
            assert _call(app, independent, "inspect_trial_strategy", {})["library-trials-evidence"] == ""
            setup.paths[1, "candidate"].unlink()
            stale = _call(app, client, "inspect_trial_strategy", values)["library-trials-evidence"]
            assert "Refresh the trial comparison" in stale and "&lt;before&gt;" not in stale
        finally:
            app.close()
