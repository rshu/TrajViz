"""ATIF Overview uses one current-work population and inclusive input basis."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.charts.gantt import (
    GANTT_AXIS_SKIP_IDLE, GANTT_AXIS_WALLCLOCK, build_execution_gantt_chart,
)
from agent_trajviz.insight.presenters.issues import _run_numbers_html
from agent_trajviz.insight.presenters.overview import build_overview_kpi_html, build_token_summary_html
from test_atif_long_workflow import build_long_atif


@pytest.fixture
def long_run(tmp_path):
    return tv.load(build_long_atif(tmp_path))


def test_atif_overview_cache_hit_uses_cached_subset_of_inclusive_prompt(long_run):
    metrics = long_run.metrics
    assert metrics["tokens"]["input"] == 305920
    assert metrics["tokens"]["cache_read"] == 290820
    numbers = " ".join(_run_numbers_html(long_run.steps, metrics))
    assert "95.1% prompt cache hit" in numbers and "输入缓存命中 95.1%" in numbers
    assert "49% cache hit" not in numbers
    summary = build_token_summary_html(SimpleNamespace(steps=long_run.steps, metrics=metrics))
    assert "95.1% cache hit" in summary and "缓存命中 95.1%" in summary
    assert "290.8k" in summary and "15.1k" in summary
    assert "Largest recorded single-call prompt" in summary
    assert "已记录的单次调用输入峰值" in summary
    assert "Peak context:" not in summary


def test_atif_partial_cache_population_is_not_published_as_a_complete_hit_rate(long_run):
    metrics = copy.deepcopy(long_run.metrics)
    metrics["data_quality"]["fields"]["tokens.cache_read"]["observed"] -= 1
    metrics["data_quality"]["fields"]["tokens.cache_read"]["unavailable"] += 1
    numbers = " ".join(_run_numbers_html(long_run.steps, metrics))
    assert "cache hit" not in numbers


def test_legacy_summary_cache_basis_remains_unchanged():
    numbers = " ".join(_run_numbers_html([], {"tokens": {"input": 100, "cache_read": 100, "total": 200}}))
    assert "50% cache hit" in numbers


def test_atif_header_source_count_and_active_role_breakdown_reconcile(long_run):
    metrics = long_run.metrics
    assert metrics["total_steps"] == len(long_run.steps) == 145
    assert metrics["assistant_steps"] == 136 and metrics["user_steps"] == 5
    assert metrics["messages_breakdown"] == {"user": 5, "assistant": 136, "system": 1}
    assert sum(metrics["messages_breakdown"].values()) == 142
    agents = long_run.view("agents").data
    assert sorted(row["step_count"] for row in agents) == [7, 7, 122]
    assert sum(row["step_count"] for row in agents) == metrics["assistant_steps"]
    html = build_overview_kpi_html(metrics, "2m 5s", agent_summaries=agents)
    assert "142 current" in html and "3 copied context excluded" in html
    assert "当前 142 步" in html and "已排除 3 步历史上下文" in html
    assert "136 assistant, 5 user, 1 system" in html
    assert len(long_run.steps) == 145
    assert sum(step["role"] == "assistant" for step in long_run.steps) == 138


def test_atif_unavailable_kpi_details_have_chinese_labels_without_changing_evidence(long_run):
    verdicts = long_run.health
    html = build_overview_kpi_html(long_run.metrics, "2m 5s", verdicts)
    assert 'data-tv-i18n-zh="已捕获证据不足：工具结果"' in html
    assert 'data-tv-i18n-zh="已捕获证据不足：耗时"' in html
    assert 'data-tv-i18n-en="Insufficient captured evidence: tool_outcomes"' in html
    assert verdicts == long_run.health
    assert long_run.metrics["tool_success_rate"] is None


@pytest.mark.parametrize("mode", [GANTT_AXIS_SKIP_IDLE, GANTT_AXIS_WALLCLOCK])
def test_atif_execution_timeline_excludes_copied_history_before_selecting_origin(long_run, mode):
    figure = build_execution_gantt_chart(long_run.steps, axis_mode=mode)
    assert figure is not None
    axis_values = []
    for trace in figure.data:
        axis_values.extend(float(value) for value in trace.x if isinstance(value, (int, float)))
        base = getattr(trace, "base", None)
        if base is not None:
            bases = base if isinstance(base, (list, tuple)) else [base]
            axis_values.extend(float(value) for value in bases if isinstance(value, (int, float)))
        assert "old-command" not in str(trace.hovertext)
        assert "old-child-read" not in str(trace.hovertext)
    assert axis_values and 125 <= max(axis_values) <= 130
    if figure.layout.xaxis.range:
        assert max(figure.layout.xaxis.range) <= 130
    recorded = next(trace for trace in figure.data if trace.name == "Recorded step (duration unavailable)")
    assert len(recorded.x) == 137
    assert not any(trace.type == "bar" for trace in figure.data)
    assert len(set(recorded.y)) == 3
    assert all(reference["json_pointer"] == long_run.steps[reference["workflow_index"]]["_atif"]["step_pointer"]
               for reference in recorded.customdata)
    assert all(reference["native_step_id"] == long_run.steps[reference["workflow_index"]]["_atif"]["native_step_id"]
               for reference in recorded.customdata)
    copied = {step["index"] for step in long_run.steps if step["_atif"]["is_copied_context"]}
    dispatch_and_system = {step["index"] for step in long_run.steps
                           if step["role"] == "system" or step["_atif"]["llm_call_count"] == 0}
    assert len(copied) == len(dispatch_and_system) == 3
    assert not (copied & {reference["workflow_index"] for reference in recorded.customdata})
    assert dispatch_and_system <= {reference["workflow_index"] for reference in recorded.customdata}
    assert all(step["duration"] is None for step in long_run.steps)
    assert long_run.metrics["wall_clock"] == 125
    assert long_run.steps[0]["time_created_ms"] < 1767225600000


def test_atif_single_call_peak_does_not_promote_untracked_or_aggregate_requests():
    def recorded(count, tokens):
        return {"role": "assistant", "tokens": {"input": tokens, "cache_read": 0, "output": 0, "total": tokens},
                "_atif": {"llm_call_count": count}, "field_evidence": {
                    field: {"status": "observed", "basis": "saved_fixture", "reason": None, "source_refs": []}
                    for field in ("tokens.input", "tokens.cache_read", "tokens.total")}}
    summary = build_token_summary_html(SimpleNamespace(steps=[recorded(None, 999999), recorded(3, 888888)], metrics={}))
    assert "prompt:" not in summary and "Peak context:" not in summary
    summary = build_token_summary_html(SimpleNamespace(steps=[recorded(1, 120), recorded(3, 888888)], metrics={}))
    assert "Largest recorded single-call prompt: 120 tokens" in summary
    assert "Peak context:" not in summary


def test_atif_system_rows_reconcile_in_header_without_copied_context(tmp_path):
    document = {"schema_version": "ATIF-v1.8", "agent": {"name": "header-fixture", "version": "1"},
                "steps": [{"step_id": 1, "source": "system", "message": "Recorded system instruction"},
                          {"step_id": 2, "source": "user", "message": "Recorded request"},
                          {"step_id": 3, "source": "agent", "message": "Recorded reply"}]}
    path = tmp_path / "system.json"
    path.write_text(json.dumps(document))
    run = tv.load(path)
    assert run.metrics["total_steps"] == 3
    html = build_overview_kpi_html(run.metrics, "N/A")
    assert "1 assistant, 1 user, 1 system" in html
    assert "copied context excluded" not in html


def test_recorded_timeline_chrome_translates_without_rewriting_native_references(long_run):
    from agent_trajviz.i18n import translate, validate_catalog

    figure = build_execution_gantt_chart(long_run.steps)
    index = next(i for i, trace in enumerate(figure.data) if trace.name == "Recorded step (duration unavailable)")
    labels = figure.layout.meta["tv_i18n"]["trace_labels"][str(index)]
    assert translate(labels["name"], "zh-CN") == "已记录步骤（耗时未知）"
    hover = labels["hovertext"][0]
    translated = translate(hover["template"], "zh-CN", **hover["params"])
    assert "耗时未知；不推断执行区间" in translated
    assert "已记录步骤" in translated
    assert figure.data[index].customdata[0]["trajectory_id"] == "root-workflow"
    assert figure.data[index].customdata[0]["json_pointer"].startswith("/steps/")
    validate_catalog()
