"""Session headline timing distinguishes missing clocks from recorded zero."""
from __future__ import annotations

import json
import math

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.metrics import (
    compute_metrics, session_wall_clock_evidence, session_wall_clock_seconds, wall_clock_fmt,
)
from agent_trajviz.insight.native_evidence import field_evidence


def _step(**extra):
    return {"index": 0, "role": "assistant", "duration": None, "tokens": {}, "parts": [],
            "tool_calls": [], "tool_call_count": 0, **extra}


def _duration(seconds, status="observed"):
    return _step(duration=seconds, field_evidence={"duration": field_evidence(status, basis="native.duration")})


def test_atif_without_clock_stays_unavailable_in_shared_helper_and_formatter(tmp_path):
    path = tmp_path / "capture.json"
    path.write_text(json.dumps({
        "schema_version": "ATIF-v1.8", "session_id": "no-clock", "agent": {"name": "recorded", "version": "1"},
        "steps": [{"step_id": 1, "source": "user", "message": "Inspect recorded work"},
                  {"step_id": 2, "source": "agent", "message": "Recorded reply"}],
    }), encoding="utf-8")
    run = tv.load(path)
    result = session_wall_clock_evidence(run.steps, run.raw.get("timing"))
    assert result == {"seconds": None, "evidence": "unavailable", "basis": "timing_unavailable", "clock_comparability": "unknown"}
    assert run.metrics["wall_clock"] is None
    assert wall_clock_fmt(run.metrics) == (0, "n/a")
    # Even an older compatibility total0 cannot override explicit absence.
    assert wall_clock_fmt({"wall_clock": None, "total_duration": 0}) == (0, "n/a")


@pytest.mark.parametrize("timestamp", [0, 1000, 1_792_963_200_000])
def test_equal_recorded_endpoints_keep_source_backed_zero(timestamp):
    steps = [_step(time_created_ms=timestamp, time_completed_ms=timestamp)]
    result = session_wall_clock_evidence(steps)
    assert result["seconds"] == 0 and result["basis"] == "recorded_timestamp_range"
    assert result["evidence"] == "derived" and result["clock_comparability"] == "unknown"
    assert session_wall_clock_seconds(steps) == 0
    assert compute_metrics(steps, {})["wall_clock"] == 0
    assert wall_clock_fmt(compute_metrics(steps, {})) == (0, "0s")


def test_recorded_zero_duration_is_a_cumulative_estimate_without_a_clock_range():
    steps = [_duration(0)]
    result = session_wall_clock_evidence(steps)
    assert result["seconds"] == 0 and result["basis"] == "reported_step_duration_sum"
    assert result["evidence"] == "estimated" and result["clock_comparability"] == "unknown"
    assert session_wall_clock_seconds(steps) is None
    assert wall_clock_fmt(compute_metrics(steps, {})) == (0, "0s")


def test_empty_sums_and_unstamped_zero_are_not_new_observations():
    for steps in ([], [_step()], [_step(duration=0)]):
        result = session_wall_clock_evidence(steps, {"total_duration": 0})
        assert result["seconds"] is None and result["basis"] == "timing_unavailable"
    # Preserve the established numeric compatibility API; the new headline
    # helper carries the absence which that older placeholder could not express.
    assert compute_metrics([_step()], {})["wall_clock"] == 0


def test_dashboard_headline_preserves_zero_and_localizes_unavailable():
    from agent_trajviz.insight.presenters.overview import build_overview_kpi_html
    from agent_trajviz.insight.session import session_from_run

    missing = session_from_run(tv.Trajectory.from_steps([{"role": "assistant"}]))
    zero = session_from_run(tv.Trajectory.from_steps([
        {"role": "assistant", "time_created_ms": 1000, "time_completed_ms": 1000},
    ]))
    assert missing.wall_clock == "n/a" and zero.wall_clock == "0s"
    missing_html = build_overview_kpi_html(missing.metrics, missing.wall_clock)
    zero_html = build_overview_kpi_html(zero.metrics, zero.wall_clock)
    assert 'data-tv-i18n="Unavailable"' in missing_html
    assert "ov-kpi-value'>0s</div>" in zero_html


@pytest.mark.parametrize("status", ["unavailable", "unknown", "partial", "estimated"])
def test_zero_without_usable_source_timing_evidence_is_unavailable(status):
    assert session_wall_clock_evidence([_duration(0, status)])["seconds"] is None


def test_source_timestamp_range_does_not_assume_same_trace_means_comparable_clocks():
    steps = [_step(time_created_ms=1000, _otel={"trace_id": "same-trace"}),
             _step(time_created_ms=11000, _otel={"trace_id": "same-trace"})]
    result = session_wall_clock_evidence(steps)
    assert result == {"seconds": 10.0, "evidence": "derived", "basis": "recorded_timestamp_range", "clock_comparability": "unknown"}
    assert session_wall_clock_seconds(steps) == 10


def test_valid_loader_total_keeps_existing_precedence_without_claiming_clock_qualification():
    steps = [_step(time_created_ms=1000, time_completed_ms=2000)]
    result = session_wall_clock_evidence(steps, {"total_duration": 25})
    assert result["seconds"] == 25 and result["basis"] == "loader_total_duration"
    assert result["evidence"] == "derived" and result["clock_comparability"] == "unknown"
    assert compute_metrics(steps, {"timing": {"total_duration": 25}})["wall_clock"] == 25


def test_copied_timestamps_and_unqualified_loader_summary_do_not_enlarge_current_range():
    copied = _step(time_created_ms=1000, time_completed_ms=999_999_000,
                   duration=999998, _atif={"is_copied_context": True})
    active = _step(time_created_ms=2_000_000_000, time_completed_ms=2_000_010_000)
    result = session_wall_clock_evidence([copied, active], {"total_duration": 999998})
    assert result["seconds"] == 10 and result["basis"] == "recorded_timestamp_range"
    assert session_wall_clock_seconds([copied, active], {"total_duration": 999998}) == 10
    assert session_wall_clock_evidence([copied], {"total_duration": 999998})["seconds"] is None


def test_legacy_duration_only_sum_remains_a_labelled_non_wall_compatibility_quantity():
    steps = [_step(duration=3), _step(duration=7)]
    result = session_wall_clock_evidence(steps)
    assert result == {"seconds": 10.0, "evidence": "estimated", "basis": "reported_step_duration_sum", "clock_comparability": "unknown"}
    assert session_wall_clock_seconds(steps) is None
    assert compute_metrics(steps, {})["wall_clock"] == 10


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), float("-inf"), -1, 10**400])
def test_invalid_or_overflowing_source_values_never_become_wall_observations(value):
    steps = [_step(duration=value, time_created_ms=value, time_completed_ms=value)]
    result = session_wall_clock_evidence(steps, {"total_duration": value})
    assert result["seconds"] is None and result["evidence"] == "unavailable"
    assert session_wall_clock_seconds(steps, {"total_duration": value}) is None
    assert wall_clock_fmt({"wall_clock": value, "total_duration": 0}) == (0, "n/a")
    json.dumps(result, allow_nan=False)


def test_bad_loader_total_can_fall_back_to_valid_current_row_range():
    steps = [_step(time_created_ms=1000, time_completed_ms=11000)]
    assert session_wall_clock_evidence(steps, {"total_duration": float("inf")})["seconds"] == 10


def test_duration_sum_overflow_is_unavailable_and_subsecond_ranges_are_not_rounded_early():
    assert session_wall_clock_evidence([_duration(1e308), _duration(1e308)])["seconds"] is None
    result = session_wall_clock_evidence([_step(time_created_ms=1000, time_completed_ms=1000.5)])
    assert math.isclose(result["seconds"], 0.0005)
    assert wall_clock_fmt({"total_duration": 5400}) == (5400, "1h 30m")


def test_deterministic_and_copied_duration_rows_do_not_enter_new_sum():
    deterministic = _duration(99)
    deterministic["_atif"] = {"llm_call_count": 0}
    copied = _duration(999)
    copied["_atif"] = {"is_copied_context": True}
    assert session_wall_clock_evidence([deterministic, copied, _duration(3)])["seconds"] == 3
