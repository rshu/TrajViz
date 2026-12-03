"""Changes after the step scan limit are flagged as a limit, not silently dropped."""
from __future__ import annotations

import re

import agent_trajviz as tv
from agent_trajviz.insight import repository_evolution, verification_lineage
from agent_trajviz.insight.presenters.repository_evidence import render_repository_evidence


def test_caps_have_the_planned_values():
    # Every scanned change is pageable, as in verification lineage, but the
    # scan itself still stops at step 10,000.
    assert repository_evolution.MAX_ROWS == verification_lineage.MAX_ROWS == 10_000
    assert repository_evolution.MAX_SCAN_STEPS == 10_000


# The remaining partial fix: edits after the scan limit are not counted, so the
# view must say that it reached a limit instead of looking complete.
def test_changes_past_the_scan_limit_are_reported_as_a_limit(monkeypatch):
    monkeypatch.setattr(repository_evolution, "MAX_SCAN_STEPS", 4)
    steps = [{"role": "user", "text_preview": "Change it", "cwd": "/workspace"}]
    steps.extend({"role": "assistant", "cwd": "/workspace", "tokens": {"total": 1}, "tool_calls": [
        {"tool_name": "edit", "tool_id": f"e{i}", "status": "completed", "output": "ok",
         "input": {"filePath": f"src/f{i}.py", "oldString": "a", "newString": "b"}}]} for i in range(6))
    run = tv.Trajectory.from_steps(steps, format="opencode")
    document = run.view("repository_evidence").to_dict()
    data = document["data"]
    coverage = data["changes"]["coverage"]
    assert coverage["change_attempts"] == 3
    assert "source_steps_truncated" in coverage["unavailable"]
    assert document["availability"]["status"] == "partial"
    visible = re.sub(r"<[^>]+>", "", render_repository_evidence(data))
    assert "3 recorded changes" in visible
    assert "This view reached its recorded evidence limit." in visible
