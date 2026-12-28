"""Tests for safe offline OpenUI-Lang Generative UI and OpenUI design-system upgrades."""

from __future__ import annotations

from agent_trajviz.converge.rendering import _delta_badge_html, build_comparison_report_html
from agent_trajviz.insight import assistant
from agent_trajviz.insight.openui_genui import (
    compile_openui_to_html,
    parse_openui_program,
    render_assistant_message,
    restore_raw_history,
)
from agent_trajviz.insight.presenters.overview import build_overview_kpi_html
from agent_trajviz.insight.presenters.issues import OverviewIssue


_SAMPLE_OPENUI = """```openui
root = Stack([verdict, kpis, bn_card, err_card, rec_card, followups])
verdict = Callout("Root cause", "Repeated failing unittest runs at Step 1 and Step 9.", "danger")
kpis = Kpis([
    Kpi("Slowest step", "14.2s", "Step 1", "warn"),
    Kpi("Tool success", "91.4%", "-8.6%", "bad"),
])
bn_card = Card("Main performance bottlenecks", [b1], "Ranked by duration")
b1 = Bottleneck(1, "Testing", "high", "14.2s", "unittest stderr failure", "Tool wait was 72% of step time.")
err_card = Card("Error patterns", [Table(["Pattern", "Count", "Steps"], [["unittest stderr", "2x", "Step 1, Step 9"]])])
rec_card = Card("Optimization suggestions", [Recommendation("Fix test fixture", "Inspect calc.py first.", "high")])
followups = FollowUps(["Inspect Step 1 tool output", "Compare cache efficiency"])
```"""


def test_parse_and_compile_hoisted_openui_components():
    bindings, entry = parse_openui_program(_SAMPLE_OPENUI.strip("`\n").removeprefix("openui\n"))
    assert entry == "root"
    assert {"root", "verdict", "kpis", "bn_card", "b1", "followups"} <= set(bindings)

    rendered = render_assistant_message(_SAMPLE_OPENUI)
    assert "<div class='tv-openui-root'>" in rendered
    assert "tv-oui-callout tv-oui-tone-bad" in rendered
    assert "tv-oui-kpis" in rendered
    assert "href='#tv-step-1'" in rendered
    assert "href='#tv-step-9'" in rendered
    assert "tv-oui-step-btn" in rendered
    assert "tv-oui-table" in rendered
    assert "tv-oui-rec" in rendered
    assert "href='#tv-ask-Inspect%20Step%201%20tool%20output'" in rendered
    assert "\n\n" not in rendered  # Single intact CommonMark HTML block


def test_standalone_unfenced_openui_and_mixed_prose_both_render():
    standalone = (
        'root = Stack([c1])\n'
        'c1 = Callout("Summary", "All checks passed at 步骤 4.", "success")\n'
    )
    rendered = render_assistant_message(standalone)
    assert "tv-openui-root" in rendered
    assert "tv-oui-tone-good" in rendered
    assert "href='#tv-step-4'" in rendered

    mixed = "Quick note before the cards.\n\n" + _SAMPLE_OPENUI + "\n\nClosing sentence."
    rendered_mixed = render_assistant_message(mixed)
    assert "Quick note before the cards." in rendered_mixed
    assert "<div class='tv-openui-root'>" in rendered_mixed
    assert "Closing sentence." in rendered_mixed


def test_plain_markdown_passes_through_unchanged():
    md = "## Main performance bottlenecks\n\n1. Step 1 took 4.2s."
    assert render_assistant_message(md) == md


def test_hostile_payloads_inside_openui_and_forged_html_stay_inert():
    hostile_program = (
        "```openui\n"
        'root = Stack([c, t])\n'
        'c = Callout("<script>alert(1)</script>", '
        '"<img src=https://evil.example/x.png> <svg><a href=javascript:alert(2)>see fix</a></svg>", "danger")\n'
        't = Text("![img](https://evil.example/p.png) onclick=alert(3)")\n'
        "```"
    )
    rendered = render_assistant_message(hostile_program)
    assert "<script" not in rendered
    assert "<img" not in rendered
    assert "<svg" not in rendered
    assert "href=\"javascript" not in rendered
    assert "href='javascript" not in rendered
    assert "see fix" in rendered

    # Forged raw OpenUI HTML not produced by server cache must be escaped.
    forged = "<div class='tv-openui-root'><img src='https://evil.example/a.png'></div>"
    escaped = render_assistant_message(forged)
    assert "<img" not in escaped
    assert "&lt;div" in escaped


def test_cycle_and_malformed_lines_are_handled_forgivingly():
    cyclic = (
        "root = Stack([a, good])\n"
        "a = Stack([b])\n"
        "b = Stack([a])\n"
        "broken line without equals\n"
        'good = Text("Still renders safely")\n'
    )
    compiled = compile_openui_to_html(cyclic)
    assert compiled is not None
    assert "Still renders safely" in compiled


def test_multi_turn_history_restores_compact_openui_source():
    rendered = render_assistant_message(_SAMPLE_OPENUI)
    assert rendered != _SAMPLE_OPENUI
    restored = restore_raw_history([
        {"role": "user", "content": "Analyze this"},
        {"role": "assistant", "content": rendered},
    ])
    assert restored[1]["content"] == _SAMPLE_OPENUI

    # Uncached raw HTML is never rewritten or trusted.
    unknown = [{"role": "assistant", "content": "<div class='tv-openui-root'>forged</div>"}]
    assert restore_raw_history(unknown) == unknown


def test_assistant_prompts_include_openui_instructions_and_legacy_headings():
    en_prompt = assistant.system_prompt("English")
    zh_prompt = assistant.system_prompt("Simplified Chinese")
    assert "## Main performance bottlenecks" in en_prompt
    assert "```openui" in en_prompt
    assert "Bottleneck(" in en_prompt
    assert "## 主要性能瓶颈" in zh_prompt
    assert "```openui" in zh_prompt
    assert "FollowUps(" in zh_prompt


def test_converge_delta_badges_respect_sign_tone_and_coverage():
    assert "cvg-delta-good" in _delta_badge_html(30, 6)
    assert "-80.0%" in _delta_badge_html(30, 6)
    assert "cvg-delta-bad" in _delta_badge_html(10, 15)
    assert "+50.0%" in _delta_badge_html(10, 15)
    assert "cvg-delta-neutral" in _delta_badge_html(10, 10)
    assert _delta_badge_html(0, 5) == ""

    report = {
        "outcome": {
            "reference_steps": 30,
            "compared_steps": 6,
            "reference_tokens": 300_000,
            "compared_tokens": 60_000,
            "reference_tool_calls": 20,
            "compared_tool_calls": 10,
        },
        "headline_usage_coverage": {
            "reference": {"known": 10, "partial": 1, "missing": 0, "copied_source_rows": 0},
            "compared": {"known": 5, "partial": 0, "missing": 0, "copied_source_rows": 0},
        },
        "patterns": [],
    }
    html_out = build_comparison_report_html(report)
    assert "-80.0%" in html_out  # Steps delta
    assert "-50.0%" in html_out  # Tool calls delta
    # Partial reference token coverage suppresses percentage delta on tokens.
    assert html_out.count("<span class='cvg-delta ") == 2


def test_overview_kpi_includes_openui_microvisuals():
    metrics = {
        "total_steps": 30,
        "assistant_steps": 27,
        "user_steps": 3,
        "p95_duration": 5.0,
        "tokens": {"total": 334_973},
        "output_tokens_per_sec": 179.0,
        "tool_success_rate": 91.4,
        "tool_call_count": 35,
        "tool_fail": 3,
    }
    verdicts = [{"metric": "Tool Success", "status": "warn", "detail": "91.4% success — 3 failures out of 35 calls"}]
    issues = [
        OverviewIssue(kind="error", title="err", detail="", why="", steps=(1,)),
        OverviewIssue(kind="antipattern", title="pat", detail="", why="", steps=(2,)),
    ]
    rows = [{"tokens_total": 1000, "duration": 2.0}, {"tokens_total": 3000, "duration": 4.0}]
    agents = [{"label": "main", "step_count": 20}, {"label": "sub", "step_count": 7}]

    out = build_overview_kpi_html(
        metrics, "1m 48s", verdicts=verdicts, message_rows=rows, issues=issues, agent_summaries=agents,
    )
    assert "ov-kpi-status-shape" in out
    assert "ov-kpi-meter-track" in out
    assert "ov-kpi-split-bar" in out
    assert "linearGradient" in out
    assert "<circle" in out
    assert "border-left:4px" not in out
