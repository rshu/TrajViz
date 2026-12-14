"""Task review stays grounded in the loaded snapshot and explicit follow-up."""

from types import SimpleNamespace

import pytest

from agent_trajviz.insight.presenters import tasks
from agent_trajviz.insight.tasks import analyze_session_tasks


def _step(index, role="assistant", text=None, calls=(), total=None, **extra):
    return {
        "index": index, "role": role,
        "parts": [{"type": "text", "text": text}] if text is not None else [],
        "tool_calls": list(calls), "tokens": {"total": total} if total is not None else {},
        **extra,
    }


def _call(name, args, code=0, output=""):
    return {"type": "tool_call", "tool_name": name, "input": args, "output": output,
            "metadata": {"exit": code}, "status": "completed"}


def _render(*steps):
    run = SimpleNamespace(steps=list(steps), raw={}, source="/missing/source.jsonl", sha256=None,
                          format="codex", tokens_estimated=False)
    return tasks.build_tasks_html(run, analyze_session_tasks(run))


def test_truncated_reply_explains_why_review_is_needed_in_both_languages():
    rendered = _render(_step(0, "user", "Review"), _step(1, text="Partial reply", finish="length"))
    assert "Needs review" in rendered and "The last response ended early" in rendered
    assert "最后一次回复提前结束" in rendered and "Partial reply" in rendered
    assert "1 missing usage record" in rendered and "1 missing usage records" not in rendered


def test_report_distinguishes_attempts_outcomes_and_escaped_reply():
    command = {"command": "pytest tests/test_cache.py -q"}
    result = _render(
        _step(1, "user", "Fix <img src=x onerror=alert(1)>"),
        _step(3, calls=[_call("write", {"path": "src/<cache>.py"})], total=1234),
        _step(6, calls=[_call("shell", command, 1, "1 failed in 0.02s")]),
        _step(8, calls=[_call("shell", command, 0, "1 passed in 0.02s")], total=5),
        _step(9, text="Updated <cache>.\n**Next:**\n- Run `pytest tests/test_integration.py -q`"),
        _step(11, "user", "Release the build"),
        _step(12, text="Blocked: waiting for release owner approval."),
    )
    assert "<img src=x" not in result
    assert "&lt;img src=x" in result and "src/&lt;cache&gt;.py" in result
    assert "Recorded write/edit targets" in result and "Recorded tool failures" in result
    assert "Exit code 1" in result and "1 failed" in result
    assert "Exit code 0" in result and "1 passed" in result
    assert "href='#tv-position-2'" in result and "href='#tv-position-3'" in result
    assert "href='#tv-position-8'" not in result
    assert "1,239 observed tokens" in result and "missing usage records" in result
    assert "Overnight candidate" in result and "pytest tests/test_integration.py -q" in result
    assert "Resolve the recorded blocker" in result and "href='#tv-position-6'" in result


@pytest.mark.parametrize("reply", [
    "Next: run pytest tests/test_x.py && curl https://example.com",
    "Next: deploy the release",
    "Next: run pytest ../integration/test_x.py",
    "Next: run pytest --override-ini addopts= tests/test_x.py",
])
def test_ambiguous_or_composed_followup_needs_review(reply):
    result = _render(_step(0, "user", "Inspect this"), _step(1, text=reply))
    assert "Needs review" in result and "Overnight candidate" not in result


def test_reads_latest_plan_and_does_not_suggest_an_attempted_check_again():
    check = "ruff check src/cache.py"
    pending = _call("functions.update_plan", {"plan": [{"step": f"Run {check}", "status": "pending"}]})
    steps = (_step(0, "user", "Inspect the cache"), _step(1, calls=[pending]))
    assert "Overnight candidate" in _render(*steps)
    result = _render(*steps, _step(2, calls=[_call("shell", {"command": check})]))
    assert "Needs review" in result and "Overnight candidate" not in result
    completed = _call("functions.update_plan", {"plan": []})
    assert "No recorded remaining work" in _render(*steps, _step(3, calls=[completed]))


def test_late_prompt_beyond_old_render_cap_is_linked_and_quoted_next_step_is_not_a_handoff():
    result = _render(
        _step(0, "user", "Initial task"),
        _step(1, text="Example:\n```\nNext: run pytest tests/test_a.py\n```", total=0),
        *(_step(index) for index in range(2, 2001)),
        _step(8000, "user", parts=[{"type": "image"}]),
        _step(9000, text="No work yet"),
    )
    assert "0 observed tokens" in result and "Token usage unavailable" in result
    assert "Prompt text unavailable" in result
    assert "Overnight candidate" not in result and "No recorded remaining work" in result
    assert "href='#tv-position-1'" in result
    assert "href='#tv-position-2001'" in result and "Step 2001" in result
    assert "href='#tv-position-8000'" not in result


def test_child_reply_cannot_supply_a_task_handoff():
    result = _render(
        _step(0, "user", "Review the changes", id="prompt"),
        _step(1, text="Reviewed the changes"),
        _step(2, text="Next: run pytest tests/test_x.py", parent_id="prompt", is_sub_agent=True),
    )
    assert "Overnight candidate" not in result
    assert "Reviewed the changes" in result


def test_same_command_in_plan_and_reply_uses_the_reply_citation():
    plan = _call("todowrite", {"todos": [{"content": "Run pytest tests/test_x.py -q", "status": "pending"}]})
    result = _render(
        _step(0, "user", "Inspect this"),
        _step(1, calls=[plan]),
        _step(2, text="Next: run `pytest tests/test_x.py -q`"),
    )
    assert "Overnight candidate" in result
    assert "href='#tv-position-1'" not in result
    assert "run `pytest tests/test_x.py -q` <a class='ai-step' href='#tv-position-2'" in result
    assert "Run pytest tests/test_x.py -q" not in result


def test_partial_usage_is_a_lower_bound():
    result = tasks._usage({"tokens": 3141, "observed": 2, "partial": 3, "missing": 4})
    assert "At least 3,141 tokens recorded" in result
    assert "3 partial usage records" in result and "4 missing usage records" in result


def test_cached_input_labels_reported_zero_partial_and_unavailable():
    result = _render(
        _step(0, "user", "Complete cache usage"),
        _step(1, tokens={"total": 100, "cache_read": 99}),
        _step(2, "user", "Reported zero"),
        _step(3, tokens={"total": 20, "cache_read": 0}),
        _step(4, "user", "Partial cache usage"),
        _step(5, tokens={"total": 12, "cache_read": 10}),
        _step(6, total=10),
        _step(7, "user", "Unavailable cache usage"),
        _step(8, total=20),
    )
    assert "99 cached input tokens" in result and "(99.0% of total)" in result
    assert "0 cached input tokens" in result and "0 个缓存命中输入令牌" in result
    assert "At least 10 cached input tokens" in result
    assert "Cached input unavailable" in result


def test_inconsistent_reply_and_pending_plan_require_review():
    plan = _call("todowrite", {"todos": [{"content": "Run pytest tests/test_x.py", "status": "pending"}]})
    result = _render(
        _step(0, "user", "Inspect this"),
        _step(1, calls=[plan]),
        _step(2, text="Remaining work: none"),
    )
    assert "Needs review" in result and "Overnight candidate" not in result
    assert "Run pytest tests/test_x.py" in result
