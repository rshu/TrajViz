"""The truncation banner names every view that still reads only the shown steps."""

from __future__ import annotations

import html
import re

import agent_trajviz as tv
from agent_trajviz.insight.presenters.overview import load_warnings_html
from agent_trajviz.insight.session import MAX_STEPS, session_from_run


def _session(count):
    return session_from_run(tv.Trajectory.from_steps([
        {"index": position, "role": "user" if position == 0 else "assistant",
         "parts": [{"type": "text", "text": f"Recorded content {position}"}],
         "tokens": {"total": 10}, "session_id": "main"}
        for position in range(count)
    ], format="opencode"))


def _scope_note(banner):
    match = re.search(r'data-tv-i18n-en="([^"]*)" data-tv-i18n-zh="([^"]*)"', banner)
    assert match is not None, banner
    return html.unescape(match.group(1)), html.unescape(match.group(2))


def test_scope_note_names_every_view_limited_to_the_shown_steps():
    session = _session(MAX_STEPS + 105)
    # Overview charts, issues and diagnostics, Patterns, and the AI analysis
    # brief are all computed from these shown steps, not the complete run.
    assert session.truncated and len(session.steps) == MAX_STEPS < len(session.run.steps)
    english, chinese = _scope_note(load_warnings_html(session))
    assert english.startswith("Session totals, task usage, and Workflow navigation cover the complete recording.")
    views = ("overview charts", "issues", "diagnostics", "patterns", "ai trajectory analysis")
    assert [view for view in views if view not in english.lower()] == []
    assert chinese.startswith("会话总量、任务用量和工作流导航涵盖完整记录。")
    assert [view for view in ("概览图表", "问题", "诊断", "模式", "AI 轨迹分析") if view not in chinese] == []
    assert "仅" not in chinese


def test_complete_recording_has_no_scope_note():
    assert "data-tv-i18n-zh" not in load_warnings_html(_session(3))
