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
