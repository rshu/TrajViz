"""Legacy headline counters share runtime usage accounting and disclose gaps."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
import os

import pytest
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz.converge.alignment import build_comparison_report_from_steps
from agent_trajviz.converge.rendering import build_comparison_report_html
from agent_trajviz.i18n import catalog, translate
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.tasks import build_task_usage_ledger


def compare(run, **kwargs):
    return build_comparison_report_from_steps(run.raw, run.raw, run.steps, run.steps, **kwargs)


class Surface(HTMLParser):
    def __init__(self):
        super().__init__()
        self.keys = []
        self.arguments = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "data-tv-i18n" in attrs:
            self.keys.append(attrs["data-tv-i18n"])
            self.arguments.append(json.loads(attrs.get("data-tv-i18n-args", "{}")))

    def handle_data(self, data):
        self.text.append(data)


def test_existing_145_step_atif_has_the_same_runtime_headline_as_overview_and_tasks(tmp_path):
    from test_atif_long_workflow import build_long_atif

    run = tv.load(build_long_atif(tmp_path))
    before = copy.deepcopy(run.to_dict(include_raw=True))
    report = tv.compare(run, run)
    for side in ("reference", "compared"):
        assert report["outcome"][side + "_tokens"] == run.metrics["tokens"]["total"] == 308570
        assert report["outcome"][side + "_tool_calls"] == run.metrics["tool_call_count"] == 134
        assert report["outcome"][side + "_steps"] == 145
    assert "3 copied source rows excluded" in " ".join(report["notes"])
    assert "134 known, 0 partial, 0 missing" in " ".join(report["notes"])
    assert report["headline_usage_coverage"]["reference"] == {
        "known": 134, "partial": 0, "missing": 0, "copied_source_rows": 3}
    for view in tv.comparison_views(report).values():
        Draft202012Validator(tv.view_schema(view.id)).validate(view.to_dict())
    assert run.to_dict(include_raw=True) == before
    rendered = build_comparison_report_html(report)
    assert "308,570" in rendered and "326,346" not in rendered
    assert "Copied context is excluded" in rendered


def test_partial_missing_invalid_and_recorded_zero_match_existing_usage_ledger():
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the saved work"},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {"total": 10}},
        {"role": "assistant", "tokens": {"output": 4, "reasoning": 2}},
        {"role": "assistant"},
        {"role": "assistant", "tokens": {"total": -3}},
    ])
    report = compare(run)
    assert report["outcome"]["reference_tokens"] == build_task_usage_ledger(run)["usage"]["tokens"] == 14
    assert "2 known, 1 partial, 2 missing" in " ".join(report["notes"])
    assert "≥ 14" in build_comparison_report_html(report)


def test_field_estimates_are_excluded_without_adding_reasoning_or_cache_twice():
    estimated = field_evidence("estimated", basis="fixture_estimate")
    run = tv.Trajectory.from_steps([
        {"role": "assistant", "tokens": {"total": 150}, "field_evidence": {"tokens.total": estimated}},
        {"role": "assistant", "tokens": {"total": 150, "input": 100, "output": 8, "cache_read": 40},
         "field_evidence": dict.fromkeys(("tokens.total", "tokens.input", "tokens.cache_read"), estimated)},
    ])
    report = compare(run)
    assert report["outcome"]["reference_tokens"] == build_task_usage_ledger(run)["usage"]["tokens"] == 8
    assert "0 known, 1 partial, 1 missing" in " ".join(report["notes"])


def test_explicit_estimated_loaded_snapshot_uses_the_keyword_contract():
    run = tv.Trajectory.from_steps([
        {"role": "assistant", "tokens": {"total": 97, "cache_read": 40}},
    ], tokens_estimated=True)
    report = compare(run, ref_tokens_estimated=True, cmp_tokens_estimated=True)
    assert report["outcome"]["reference_tokens"] == build_task_usage_ledger(run)["usage"]["tokens"] == 0
    assert tv.compare(run, run)["outcome"]["reference_tokens"] == 0
    assert "0 known, 0 partial, 1 missing" in " ".join(report["notes"])
    assert "N/A" in build_comparison_report_html(report)


def test_raw_format_estimate_capability_also_excludes_estimates():
    run = tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"total": 97}}])
    run.raw["_capabilities"] = {"has_runtime_token_usage": False}
    assert compare(run)["outcome"]["reference_tokens"] == 0


def test_deterministic_atif_usage_is_excluded_but_recorded_tool_activity_remains():
    run = tv.Trajectory.from_steps([
        {"role": "assistant", "tokens": {"total": 999}, "_atif": {"llm_call_count": 0},
         "tool_calls": [{"tool_name": "read", "input": {"path": "source.py"}, "output": "recorded"}]},
        {"role": "assistant", "tokens": {"total": 20}, "_atif": {"llm_call_count": 1}},
    ], format="atif")
    report = compare(run)
    assert report["outcome"]["reference_tokens"] == build_task_usage_ledger(run)["usage"]["tokens"] == 20
    assert report["outcome"]["reference_tool_calls"] == 1
    assert report["outcome"]["reference_steps"] == 2


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_replay_preserves_headline_accounting(include_raw):
    run = tv.Trajectory.from_steps([
        {"role": "assistant", "tokens": {"total": 999}, "_atif": {"is_copied_context": True},
         "tool_calls": [{"tool_name": "read", "input": {"path": "old.py"}, "output": "recorded"}]},
        {"role": "assistant", "tokens": {"total": 20}, "_atif": {"llm_call_count": 1}},
    ], format="atif")
    expected = compare(run)
    replay = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
    restored = compare(replay)
    assert restored["outcome"]["reference_tokens"] == expected["outcome"]["reference_tokens"] == 20
    assert restored["outcome"]["reference_tool_calls"] == expected["outcome"]["reference_tool_calls"] == 0
    assert restored["notes"] == expected["notes"]


@pytest.mark.parametrize("known,missing,expected", [(1, 0, "<td>0</td>"), (0, 1, "N/A")])
def test_renderer_keeps_recorded_zero_and_unknown_separate_and_localized(known, missing, expected):
    report = {"outcome": {"reference_tokens": 0, "compared_tokens": 0}, "headline_usage_coverage": {
        side: {"known": known, "partial": 0, "missing": missing, "copied_source_rows": 0}
        for side in ("reference", "compared")}}
    original = copy.deepcopy(report)
    rendered = build_comparison_report_html(report)
    assert expected in rendered
    assert report == original
    surface = Surface()
    surface.feed(rendered)
    assert "Known token subtotal" in surface.keys
    assert set(surface.keys) <= catalog().keys()
    for key, args in zip(surface.keys, surface.arguments, strict=True):
        if "token coverage:" in key or key == "Known token subtotal":
            assert translate(key, "zh-CN", **args) != translate(key, "en", **args)


def test_legacy_saved_reports_keep_old_cells_and_never_render_arbitrary_notes():
    report = {"outcome": {"reference_tokens": 7, "compared_tokens": 9},
              "notes": ["/private/hidden.txt secret <script>untrusted()</script>"]}
    rendered = build_comparison_report_html(report)
    assert "<td>7</td>" in rendered and "<td>9</td>" in rendered
    assert "Known token subtotal" not in rendered
    assert "hidden.txt" not in rendered and "untrusted()" not in rendered
    assert "Total Tokens" in rendered


@pytest.mark.parametrize("change", ["extra_key", "unbounded", "arbitrary", "one_side", "bool", "negative", "float"])
def test_machine_coverage_refuses_garbage_and_retains_legacy_fallback(change):
    coverage = {side: {"known": 1, "partial": 0, "missing": 0, "copied_source_rows": 0}
                for side in ("reference", "compared")}
    if change == "extra_key":
        coverage["reference"]["untrusted"] = "not evidence"
    elif change == "unbounded":
        coverage["reference"]["known"] = 2**53
    elif change == "arbitrary":
        coverage["reference"] = {"source_path": "/not-read"}
    elif change == "one_side":
        coverage.pop("compared")
    else:
        coverage["reference"]["known"] = {"bool": True, "negative": -1, "float": 1.0}[change]
    assert "Known token subtotal" not in build_comparison_report_html({"headline_usage_coverage": coverage})


FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def _partial_run():
    return tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the saved work"},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {"total": 10}},
        {"role": "assistant", "tokens": {"output": 4, "reasoning": 2}},
        {"role": "assistant"},
        {"role": "assistant", "tokens": {"total": -3}},
    ])


def _summary(report, capsys):
    from agent_trajviz.converge.cli import _print_summary

    _print_summary(report)
    return capsys.readouterr().out


def test_cli_summary_never_prints_unknown_usage_as_a_recorded_total(capsys):
    from agent_trajviz.converge.alignment import build_comparison_report

    path = os.path.join(FIXTURES, "cursor_minimal.json")
    report = build_comparison_report(path, path)
    assert report["headline_usage_coverage"]["reference"] == {
        "known": 0, "partial": 0, "missing": 3, "copied_source_rows": 0}
    summary = _summary(report, capsys)
    assert "0 tokens" not in summary
    assert summary.count("(4 steps, token usage not recorded; 0 known, 0 partial, 3 missing usage rows)") == 2
    partial = _summary(compare(_partial_run()), capsys)
    assert partial.count("(6 steps, at least 14 tokens; 2 known, 1 partial, 2 missing usage rows)") == 2
    complete = _summary(compare(tv.Trajectory.from_steps([{"role": "assistant", "tokens": {"total": 1234}}])), capsys)
    assert complete.count("(1 steps, 1,234 tokens)") == 2


@pytest.mark.parametrize("coverage", ["absent", "garbage"])
def test_cli_summary_keeps_legacy_totals_without_valid_machine_coverage(coverage, capsys):
    report = {"outcome": {"reference_steps": 4, "compared_steps": 5, "reference_tokens": 31, "compared_tokens": 0}}
    if coverage == "garbage":
        report["headline_usage_coverage"] = {side: {"known": "all"} for side in ("reference", "compared")}
    summary = _summary(report, capsys)
    assert "(4 steps, 31 tokens)" in summary and "(5 steps, 0 tokens)" in summary
    assert "usage rows" not in summary and "at least" not in summary


def test_comparison_summary_view_carries_only_validated_headline_coverage():
    from test_view_schemas import _strict

    strict = Draft202012Validator(_strict(tv.view_schema("comparison_summary")))
    report = compare(_partial_run())
    view = tv.comparison_views(report)["comparison_summary"]
    assert view.data["headline_usage_coverage"] == report["headline_usage_coverage"] == {
        side: {"known": 2, "partial": 1, "missing": 2, "copied_source_rows": 0} for side in ("reference", "compared")}
    strict.validate(view.to_dict())
    for legacy in ({key: value for key, value in report.items() if key != "headline_usage_coverage"},
                   {**report, "headline_usage_coverage": {"reference": {"source_path": "/not-read"}}}):
        view = tv.comparison_views(legacy)["comparison_summary"]
        assert view.data["headline_usage_coverage"] is None
        strict.validate(view.to_dict())


def _legacy_claude_lightweight_export():
    """A lightweight Claude Code export from before usage presence was retained."""
    data = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the saved work"},
        {"role": "assistant", "tokens": {"total": 0}},
        {"role": "assistant", "tokens": {"total": 12}},
    ], format="claude_code").to_dict(include_raw=False)
    for step in data["steps"]:
        del step["_token_total_observed"]
    assert "raw" not in data
    return data


def test_lightweight_export_counts_usage_by_the_run_format_like_the_shared_ledger():
    legacy = tv.Trajectory.from_dict(_legacy_claude_lightweight_export())
    assert legacy.format == "claude_code"
    ledger = build_task_usage_ledger(legacy)["usage"]
    assert (ledger["observed"], ledger["partial"], ledger["missing"], ledger["tokens"]) == (1, 0, 1, 12)
    report = tv.compare(legacy, legacy)
    for side in ("reference", "compared"):
        assert report["headline_usage_coverage"][side] == {
            "known": 1, "partial": 0, "missing": 1, "copied_source_rows": 0}
        assert report["outcome"][side + "_tokens"] == ledger["tokens"]


def test_dashboard_comparison_counts_lightweight_exports_by_their_run_format(tmp_path):
    from agent_trajviz.insight.insight import build_ui

    data = _legacy_claude_lightweight_export()
    reference = tmp_path / "legacy-reference.json"
    reference.write_text(json.dumps(data), encoding="utf-8")
    app = build_ui()
    try:
        callback = next(fn.fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "on_run_comparison")
        result = callback(str(reference), None, "", None, None, tv.Trajectory.from_dict(data), False)
    finally:
        app.close()
    for side in ("Reference", "Compared"):
        assert f"{side} token coverage: 1 known, 0 partial, 1 missing" in result[0]


@pytest.fixture(scope="module")
def dashboard_comparison():
    from agent_trajviz.insight.insight import build_ui

    app = build_ui()
    yield next(fn.fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "on_run_comparison")
    app.close()


class _Rows(HTMLParser):
    """Each table row's displayed cell text."""

    def __init__(self):
        super().__init__()
        self.rows, self.cell = [], None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.rows.append([])
        elif tag == "td":
            self.cell = ""

    def handle_endtag(self, tag):
        if tag == "td" and self.cell is not None:
            self.rows[-1].append(self.cell.strip())
            self.cell = None

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data


def _table_row(report_html, title):
    rows = _Rows()
    rows.feed(report_html)
    return next(cells[1:] for cells in rows.rows if cells[:1] == [title])


@pytest.mark.parametrize("estimated", [{"reference", "compared"}, {"reference"}, {"compared"}],
                         ids=["both", "reference", "compared"])
def test_dashboard_comparison_excludes_each_runs_own_token_estimates(tmp_path, dashboard_comparison, estimated):
    from agent_trajviz.insight.loaders import tokens_are_estimates
    from agent_trajviz.insight.run_group import load_run, loaded_run

    runs = {side: tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Inspect the saved work"},
        {"role": "assistant", "tokens": {"total": 97}},
        {"role": "assistant", "tokens": {"total": 50}},
    ], format="cursor", tokens_estimated=side in estimated) for side in ("reference", "compared")}
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(runs["reference"].to_dict()), encoding="utf-8")
    # Only the runs themselves say their counts are estimates; no raw marker does.
    assert not tokens_are_estimates(tv.load(reference).raw) and not tokens_are_estimates(runs["compared"].raw)
    report_html = dashboard_comparison(str(reference), None, "", None, None, runs["compared"], False)[0]
    assert _table_row(report_html, "Known token subtotal") == [
        "N/A" if side in estimated else "147" for side in ("reference", "compared")]
    for side in ("Reference", "Compared"):
        coverage = "0 known, 0 partial, 2 missing" if side.lower() in estimated else "2 known, 0 partial, 0 missing"
        assert f"{side} token coverage: {coverage}" in report_html
    assert load_run(str(reference)).tokens_estimated is ("reference" in estimated)
    assert loaded_run(runs["compared"]).tokens_estimated is ("compared" in estimated)
    assert load_run(str(tmp_path / "absent.json")).tokens_estimated is None


def test_accounting_prose_never_changes_old_report_meaning():
    report = {"notes": [f"{side} token coverage: 1 known, 0 partial, 0 missing; 0 copied source rows excluded."
                        for side in ("Reference", "Compared")]}
    assert "Known token subtotal" not in build_comparison_report_html(report)


def test_authorized_real_pair_retains_exact_known_counters_and_missing_coverage():
    paths = [os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}") for number in (1, 2)]
    if not all(paths):
        pytest.skip("Authorized local OpenCode replay is opt-in")
    from agent_trajviz.library._sources import load_source

    runs = [load_source(path, include_family=False)[0] for path in paths]
    report = tv.compare(*runs)
    assert report["outcome"]["reference_tokens"] == 13286804
    assert report["outcome"]["compared_tokens"] == 7084932
    assert report["outcome"]["reference_tool_calls"] == 207
    assert report["outcome"]["compared_tool_calls"] == 160
    assert "Reference token coverage: 201 known, 0 partial, 1 missing" in " ".join(report["notes"])
    assert "Compared token coverage: 102 known, 0 partial, 0 missing" in " ".join(report["notes"])
    assert "≥ 13,286,804" in build_comparison_report_html(report)
