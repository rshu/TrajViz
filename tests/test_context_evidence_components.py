"""Context totals never supply an unrecorded same-request cache split."""
from __future__ import annotations

import copy
import json

import pytest
import jsonschema

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.charts.activity import build_context_pressure_chart
from agent_trajviz.insight.context_usage import (
    context_pressure_series,
    context_usage_breakdown,
    format_context_usage_html,
    step_context_occupancy,
)
from agent_trajviz.insight.native_evidence import field_evidence


def row(index=0, **tokens):
    return {"index": index, "role": "assistant", "tokens": tokens, "parts": [], "tool_calls": []}


@pytest.mark.parametrize("status", ["observed", "derived", "partial", "estimated", "unknown"])
def test_context_snapshot_is_independent_of_cache_and_billing_usage(status):
    step = row(context_window=100, total=500, input=300, cache_read=200)
    step["field_evidence"] = {
        "context": field_evidence(status, basis="controlled_context"),
        "tokens.cache_read": field_evidence("observed", basis="different_billing_scope"),
    }
    before = copy.deepcopy(step)
    assert step_context_occupancy(step) == {"occupancy": 100, "fresh": None, "cache_read": None}
    assert step == before


def test_known_zero_snapshot_is_preserved_without_claiming_zero_cache():
    assert step_context_occupancy(row(context_window=0)) == {"occupancy": 0, "fresh": None, "cache_read": None}


@pytest.mark.parametrize("extra", [{}, {"prompt_peak_cache_read": None}, {"prompt_peak_cache_read": True},
                                   {"prompt_peak_cache_read": -1}, {"prompt_peak_cache_read": 101}])
def test_merged_peak_does_not_use_aggregate_cache_or_missing_zero(extra):
    assert step_context_occupancy(row(total=700, input=500, cache_read=400, prompt_peak=100, **extra)) == {
        "occupancy": 100, "fresh": None, "cache_read": None,
    }


@pytest.mark.parametrize(("cache", "fresh"), [(0, 100), (40, 60), (100, 0)])
def test_explicit_same_peak_cache_split_including_zero(cache, fresh):
    assert step_context_occupancy(row(prompt_peak=100, prompt_peak_cache_read=cache)) == {
        "occupancy": 100, "fresh": fresh, "cache_read": cache,
    }


def test_exact_peak_cache_pair_survives_incomplete_other_attempts():
    step = row(total=700, input=500, cache_read=40, prompt_peak=100, prompt_peak_cache_read=40)
    step["field_evidence"] = {"tokens.cache_read": field_evidence("partial", basis="summed_attempts")}
    assert step_context_occupancy(step) == {"occupancy": 100, "fresh": 60, "cache_read": 40}


@pytest.mark.parametrize("status", ["unavailable", "estimated", "partial", "unknown"])
def test_stamped_missing_cache_does_not_become_known_zero(status):
    step = row(total=120, input=100, output=20, cache_read=0)
    step["field_evidence"] = {"tokens.cache_read": field_evidence(status, basis="source_counter")}
    assert step_context_occupancy(step) == {"occupancy": 100, "fresh": None, "cache_read": None}


def test_absent_legacy_cache_stays_unknown_and_explicit_zero_remains_zero():
    assert step_context_occupancy(row(total=120, input=100, output=20)) == {
        "occupancy": 100, "fresh": None, "cache_read": None,
    }
    assert step_context_occupancy(row(total=120, input=100, output=20, cache_read=0)) == {
        "occupancy": 100, "fresh": 100, "cache_read": 0,
    }


def test_legacy_missing_cache_marker_overrides_a_padded_zero():
    step = row(total=120, input=100, output=20, cache_read=0)
    step["_cache_read_observed"] = False
    assert step_context_occupancy(step) == {"occupancy": 100, "fresh": None, "cache_read": None}


@pytest.mark.parametrize(("tokens", "expected"), [
    ({"total": 120, "input": 100, "output": 20, "cache_read": 40}, (60, 40, 100)),
    ({"total": 120, "input": 60, "output": 20, "cache_read": 40}, (60, 40, 100)),
    ({"total": 120, "input": 10, "output": 20, "cache_read": 40, "cache_write": 50}, (60, 40, 100)),
])
def test_legacy_supported_billing_conventions_preserve_occupancy(tokens, expected):
    result = step_context_occupancy(row(**tokens))
    assert tuple(result[key] for key in ("fresh", "cache_read", "occupancy")) == expected


def test_chart_keeps_total_and_gaps_unknown_components_without_zero_stack_fill():
    steps = [row(context_window=100), row(1, context_window=120)]
    figure = build_context_pressure_chart(steps)
    traces = {trace.name: trace for trace in figure.data}
    assert tuple(traces["Occupancy"].y) == (100, 120)
    for name in ("Fresh input", "Cache read"):
        assert tuple(traces[name].y) == (None, None)
        assert traces[name].stackgroup is None
        assert traces[name].connectgaps is False
        assert traces[name].showlegend is False
    occupancy = traces["Occupancy"]
    assert "Fresh: %{text}<br>Cache read: %{hovertext}" in occupancy.hovertemplate
    assert tuple(occupancy.text) == tuple(occupancy.hovertext) == ("Not recorded", "Not recorded")


def test_mixed_unknown_and_known_components_do_not_interpolate_missing_as_zero():
    steps = [row(total=100, input=100, cache_read=40),
             row(1, total=100, input=100), row(2, total=100, input=100, cache_read=0)]
    figure = build_context_pressure_chart(steps)
    traces = {trace.name: trace for trace in figure.data}
    assert tuple(traces["Cache read"].y) == (40, None, 0)
    assert tuple(traces["Fresh input"].y) == (60, None, 100)
    assert traces["Cache read"].stackgroup is None
    assert traces["Cache read"].showlegend is True
    assert tuple(traces["Occupancy"].y) == (100, 100, 100)


def test_overlay_hover_handles_unknown_components_and_localizes_owned_words():
    a, b = row(context_window=100), row(1, context_window=80)
    b["session_id"] = "child<literal>"
    fig = build_context_pressure_chart([a, b])
    for trace in fig.data[:2]:
        assert tuple(trace.text) == tuple(trace.hovertext) == ("Not recorded",)
    assert "&lt;" in fig.data[1].meta[0] and "<literal>" not in fig.data[1].meta[0]
    meta = fig.layout.meta["tv_i18n"]["trace_labels"]
    assert meta["0"]["text"] == meta["0"]["hovertext"] == ["Not recorded"]
    assert translate(meta["0"]["text"][0], "zh-CN") != "Not recorded"
    assert "缓存读取：%{hovertext}" in translate(meta["0"]["hovertemplate"], "zh-CN")
    validate_catalog()


def test_residual_does_not_identify_hidden_content():
    step = row(context_window=100)
    html = format_context_usage_html(context_usage_breakdown([step]))
    assert "Unattributed context" in html
    assert "Harness system definitions" not in html
    assert translate("Unattributed context", "zh-CN") == "未归属的上下文"


def test_public_projection_and_full_light_replay_keep_null_components_and_counters():
    run = tv.Trajectory.from_steps([row(context_window=100, input=7, cache_read=0, total=7)])
    original = run.to_dict(include_raw=True)
    for saved in (run.to_dict(include_raw=True), run.to_dict(include_raw=False)):
        replay = tv.Trajectory.from_dict(saved)
        view = replay.view("context_pressure")
        jsonschema.validate(json.loads(view.to_json()), tv.view_schema("context_pressure"))
        data = view.data
        point = data["series"]["agents"][0]["points"][0]
        assert (point["occupancy"], point["fresh"], point["cache_read"]) == (100, None, None)
        assert replay.steps[0]["tokens"]["input"] == 7
        assert replay.steps[0]["tokens"]["cache_read"] == 0
    assert run.to_dict(include_raw=True) == original


def test_unknown_cache_cannot_crash_occupancy_drop_detection():
    series = context_pressure_series([row(total=1000, input=1000), row(1, total=100, input=100)])
    assert not series["compactions"]


@pytest.mark.parametrize(("field", "extra", "expected"), [
    # An unusable explicit window or peak falls back to the step's counters.
    ("context_window", {}, (5, None, None)),
    ("prompt_peak", {}, (5, None, None)),
    # An unusable peak cache count leaves the peak's split unknown.
    ("prompt_peak_cache_read", {"prompt_peak": 100}, (100, None, None)),
])
def test_out_of_range_token_extras_are_ignored_not_fatal(field, extra, expected):
    saved = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "hi"},
        {"role": "assistant", "tokens": {"total": 10, "input": 5, "output": 5}},
    ]).to_dict()
    tokens = saved["steps"][1]["tokens"]
    tokens.update(extra)
    # A JSON integer beyond float range loads as an unbounded Python int.
    tokens[field] = 10 ** 400
    run = tv.Trajectory.from_dict(json.loads(json.dumps(saved)))
    assert run.steps[1]["tokens"][field] == 10 ** 400

    occupancy = step_context_occupancy(run.steps[1])
    assert tuple(occupancy[key] for key in ("occupancy", "fresh", "cache_read")) == expected
    for view_id in ("summary", "issues", "context_usage"):
        run.view(view_id)
    point = run.view("context_pressure").data["series"]["agents"][0]["points"][0]
    assert point["occupancy"] == expected[0]
    run.views()


def test_native_parser_does_not_insert_missing_peak_cache_counter():
    from agent_trajviz.insight.parser import parse_steps

    [step] = parse_steps({"messages": [{"info": {"role": "assistant", "tokens": {
        "prompt_peak": 100, "input": 100, "total": 100,
    }}, "parts": []}]})
    assert "prompt_peak_cache_read" not in step["tokens"]
    assert step_context_occupancy(step) == {"occupancy": 100, "fresh": None, "cache_read": None}


@pytest.mark.parametrize(("attempts", "expected"), [
    ([(100, 40), (200, None)], (200, None, None)),
    ([(200, 40), (100, None)], (200, 160, 40)),
    ([(100, 40), (200, 0)], (200, 200, 0)),
])
def test_native_codex_peak_cache_belongs_to_largest_request(tmp_path, attempts, expected):
    def event(kind, payload):
        return {"timestamp": "2026-01-01T00:00:00Z", "type": kind, "payload": payload}

    rows = [event("session_meta", {"id": "controlled-context", "cwd": "/controlled"}),
            event("response_item", {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Inspect context"}]})]
    for index, (prompt, cached) in enumerate(attempts):
        rows.append(event("response_item", {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": f"Part {index}"}]}))
        usage = {"input_tokens": prompt, "output_tokens": 10, "total_tokens": prompt + 10}
        if cached is not None:
            usage["cached_input_tokens"] = cached
        rows.append(event("event_msg", {"type": "token_count", "info": {"last_token_usage": usage}}))
    path = tmp_path / "controlled.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in rows))
    run = tv.load(path)
    step = next(step for step in run.steps if step["role"] == "assistant")
    occupancy = step_context_occupancy(step)
    assert tuple(occupancy[key] for key in ("occupancy", "fresh", "cache_read")) == expected
    assert step["tokens"]["input"] == sum(prompt for prompt, _cached in attempts)
