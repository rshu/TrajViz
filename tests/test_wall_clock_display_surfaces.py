"""Every wall-clock display reads the recorded clock; the metric keeps its 0.7.2 value.

``run.metrics["wall_clock"]`` is a released compatibility value: the recorded
session range when one exists, otherwise the summed step durations (``0``
without timing). Overview, the ``summary`` view, the Comparison scorecard, the
Overview run summary and both analysis briefs show only a recorded clock range
(the loader total or the step timestamp span), or unavailable, and agree.
"""
from __future__ import annotations

import json

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.assistant import build_analysis_brief, build_analysis_brief_from_session
from agent_trajviz.insight.metrics import compute_metrics
from agent_trajviz.insight.presenters.issues import build_run_summary_html
from agent_trajviz.insight.presenters.overview import build_overview_kpi_html
from agent_trajviz.insight.run_group import build_run_scorecard_row
from agent_trajviz.insight.session import session_from_run
from tests.overview_session_stub import overview_session

_TASK = {"role": "user", "text_preview": "Inspect recorded work"}
_DURATIONS_ONLY = ({"role": "assistant", "duration": 4.0}, {"role": "assistant", "duration": 6.0})


def _run(*steps: dict) -> tv.Trajectory:
    return tv.Trajectory.from_steps([_TASK, *steps])


def _brief_clock(brief: str) -> list[str]:
    return [line for line in brief.splitlines() if line.startswith("wall_clock:")]


def _check(run: tv.Trajectory, legacy: float, seconds: float | None, shown: str) -> None:
    session = session_from_run(run)
    scorecard = build_run_scorecard_row(run.raw, steps=run.steps)
    # The released compatibility metric keeps its value ...
    assert run.metrics["wall_clock"] == legacy
    # ... while every display shows the recorded clock range or unavailable.
    assert run.view("summary").data["wall_clock_s"] == seconds
    assert (scorecard["wall_clock_s"], scorecard["wall_clock_fmt"]) == (seconds, shown)
    assert session.wall_clock == shown  # the Overview Wall-Clock card
    kpis = build_overview_kpi_html(session.metrics, session.wall_clock)
    assert ('data-tv-i18n="Unavailable"' in kpis) is (seconds is None)
    assert _brief_clock(build_analysis_brief(run.steps, run.raw)) == [f"wall_clock: {shown}"]
    assert _brief_clock(build_analysis_brief_from_session(session)) == [f"wall_clock: {shown}"]
    # The Overview run-summary Metrics row shows the clock only when one was recorded.
    summary = build_run_summary_html(session)
    assert "10s" not in summary
    assert (shown in summary) is (seconds is not None)


@pytest.mark.parametrize(("steps", "legacy", "seconds", "shown"), [
    pytest.param(_DURATIONS_ONLY, 10.0, None, "n/a", id="durations-without-clock"),
    pytest.param(({"role": "assistant"},), 0, None, "n/a", id="no-timing"),
    pytest.param(({"role": "assistant", "time_created_ms": 1000},
                  {"role": "assistant", "time_created_ms": 2000, "time_completed_ms": 6000}),
                 5.0, 5.0, "5s", id="recorded-clock-range"),
])
def test_displays_share_the_recorded_clock_while_metrics_keep_the_legacy_value(steps, legacy, seconds, shown):
    _check(_run(*steps), legacy, seconds, shown)


def test_loader_total_from_a_lightweight_export_reaches_every_display():
    document = json.loads(json.dumps(_run(*_DURATIONS_ONLY).to_dict()))
    document["recorded_session_duration_s"] = 7
    _check(tv.Trajectory.from_dict(document), 7.0, 7.0, "7s")


def test_legacy_metric_keeps_its_released_type_and_json():
    step = {"role": "assistant", "tokens": {}, "duration": None, "tool_call_count": 0, "tool_calls": [], "parts": []}
    assert json.dumps(compute_metrics([step], {})["wall_clock"]) == "0"
    timed = [{**step, "duration": 4}, {**step, "duration": 6}]
    assert json.dumps(compute_metrics(timed, {})["wall_clock"]) == "10"


def test_session_stand_in_without_a_clock_keeps_the_metric_headline():
    user = {"index": 0, "role": "user", "tokens": {}, "parts": [{"type": "text", "text": "Inspect recorded work"}],
            "tool_calls": []}
    session = overview_session(steps=[user], metrics={"wall_clock": 125, "tokens": {}})
    assert "2m 5s" in build_run_summary_html(session)


def test_step_duration_sum_without_a_clock_stays_an_explicit_estimate():
    run = _run(*_DURATIONS_ONLY)
    assert run.metrics["total_duration"] == 10 and run.metrics["wall_clock"] == 10
    envelope = run.view("usage_latency").data["latency"]["session_duration"]
    assert (envelope["value"], envelope["status"], envelope["basis"]) == (
        10_000_000_000, "estimated", "reported_step_duration_sum")
