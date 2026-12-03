"""ATIF document scope, task accounting and honest prompt boundaries."""

from __future__ import annotations

import json

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.prompt_construction import _observed_prompt


def row(role, *, doc="", tokens=None, text="", **changes):
    metadata = {"document_pointer": doc, "parent_document_pointer": "" if doc else None,
                "trajectory_id": doc or "root", "session_id": "shared",
                "step_pointer": doc + "/steps/0", "llm_call_count": 1 if role == "assistant" else None}
    result = {"role": role, "session_id": "shared", "thread_id": "atif:" + doc,
              "text_preview": text, "tokens": tokens or {}, "_atif": metadata,
              "agent": "child:" + doc if doc else "", "is_sub_agent": bool(doc)}
    if doc:
        result.update(parent_agent_id="", parent_session_id="shared")
    result.update(changes)
    return result


def test_same_session_children_have_causal_task_owners_and_exact_totals():
    first = row("assistant", tokens={"total": 100, "input": 80, "output": 20},
                tool_calls=[{"tool_name": "delegate", "tool_id": "launch-a", "input": {}}])
    second = row("assistant", tokens={"total": 200, "input": 150, "output": 50},
                 tool_calls=[{"tool_name": "delegate", "tool_id": "launch-b", "input": {}}])
    child_a = row("assistant", doc="/subagent_trajectories/0", tokens={"total": 10}, _spawn_call_id="launch-a")
    child_b = row("assistant", doc="/subagent_trajectories/1", tokens={"total": 20}, _spawn_call_id="launch-b")
    copied = row("user", text="Earlier copied request")
    copied["_atif"]["is_copied_context"] = True
    dispatch = row("assistant", text="Deterministic dispatch")
    dispatch["_atif"]["llm_call_count"] = 0
    run = tv.Trajectory.from_steps([
        row("user", text="Implement first change"), first, copied, dispatch,
        row("user", text="Implement second change"), second, child_a, child_b,
    ], format="atif")
    result = run.view("session_tasks").data
    assert len(result["tasks"]) == 2
    assert [task["usage"]["tokens"] for task in result["tasks"]] == [110, 220]
    assert [task["usage"]["observed"] for task in result["tasks"]] == [2, 2]
    assert all(task["usage"]["missing"] == 0 for task in result["tasks"])
    for task in result["tasks"]:
        assert task["prompt_ref"]["trajectory_id"] == "root"
        assert task["prompt_ref"]["json_pointer"] == "/steps/0"
    jsonschema.validate(run.view("session_tasks").to_dict(), tv.view_schema("session_tasks"))
    prompt = run.view("prompt_construction").data
    candidates = prompt["requests"]
    assert len(candidates) == 4
    assert {candidate["step_index"] for candidate in candidates} == {1, 5, 6, 7}


@pytest.mark.parametrize("count,expected", [(None, None), (0, None), (1, 100), (2, None)])
def test_aggregated_step_usage_is_not_claimed_as_single_prompt_occupancy(count, expected):
    step = row("assistant", tokens={"total": 140, "input": 100, "output": 40, "cache_read": 60})
    step["_atif"]["llm_call_count"] = count
    run = tv.Trajectory.from_steps([step], format="atif")
    value, basis = _observed_prompt(run.steps[0])
    assert value == expected
    assert basis == ("recorded_atif_single_call_input" if count == 1 else None)


@pytest.mark.parametrize("pointer", [None, "external/file.json", "/bad~", "/bad~2"])
def test_invalid_json_pointers_cannot_be_promoted_to_source_coordinates(pointer):
    with pytest.raises(ValueError):
        field_evidence("observed", basis="saved_record", source_refs=[{"json_pointer": pointer}])


@pytest.mark.parametrize("pointer", ["", "/steps/0", "/nested~1key/value~0"])
def test_valid_json_pointers_are_inert_strings(pointer):
    entry = field_evidence("observed", basis="saved_record", source_refs=[{"json_pointer": pointer, "trajectory_id": "doc"}])
    assert entry["source_refs"] == [{"json_pointer": pointer, "trajectory_id": "doc"}]


@pytest.mark.parametrize("summary", ["POST_BOUNDARY_SUMMARY", None])
def test_recorded_context_replacement_resets_candidates_to_observations_and_later_turns(tmp_path, summary):
    boundary = {"step_id": 4, "source": "system", "message": "BOUNDARY_MESSAGE_IS_NOT_THE_SUMMARY",
                "extra": {"context_management": {"type": "compaction", "boundary": "replace"}},
                "observation": {"results": [{"content": summary}] if summary is not None else []}}
    document = {
        "schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "shared",
        "agent": {"name": "Recorded agent", "version": "1"},
        "steps": [
            {"step_id": 1, "source": "system", "message": "PRE_SYSTEM_CANARY"},
            {"step_id": 2, "source": "user", "message": "PRE_BOUNDARY_CANARY"},
            {"step_id": 3, "source": "agent", "message": "Earlier response", "llm_call_count": 1},
            boundary,
            {"step_id": 5, "source": "user", "message": "POST_REQUEST"},
            {"step_id": 6, "source": "agent", "message": "Latest response", "llm_call_count": 1},
        ],
    }
    path = tmp_path / "context.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    run = tv.load(path)
    view = run.view("prompt_construction")
    detail = view.data["selected_request"]
    candidate_text = json.dumps({key: detail[key] for key in ("system", "messages")})
    assert "PRE_BOUNDARY_CANARY" not in candidate_text
    assert "PRE_SYSTEM_CANARY" not in candidate_text
    assert "BOUNDARY_MESSAGE_IS_NOT_THE_SUMMARY" not in candidate_text
    assert "POST_REQUEST" in candidate_text
    if summary:
        assert summary in candidate_text
        assert detail["message_refs"][0]["origin"] == "atif_context_replacement"
    assert any("replacement boundary" in note for note in detail["limitations"])
    assert any(event["label"] == "Context replacement recorded in transcript"
               for event in view.data["evolution"][-1]["prompt_events"])
    assert detail["evidence"] == "estimated"
    jsonschema.validate(view.to_dict(), tv.view_schema(view.id))


def test_workflow_marks_retained_history_and_renders_observations_as_literal_text():
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.rendering import format_step_detail, render_workflow_html

    attack = '<img src="https://example.invalid/asset" onerror="steal()"><script>steal()</script>'
    copied = row("assistant", tokens={"total": 140}, parts=[{"type": "observation", "content": attack}])
    copied["_atif"]["is_copied_context"] = True
    run = tv.Trajectory.from_steps([copied], format="atif")
    detail = format_step_detail(run.steps[0])
    cards = render_workflow_html(run.steps)
    assert "Copied context" in detail and "Copied context" in cards
    assert 'data-tv-i18n="Copied context"' in detail and 'data-tv-i18n="Copied context"' in cards
    assert translate("Copied context", "zh-CN") == "历史上下文"
    assert "Recorded observation" in detail
    assert "&lt;img" in detail and "&lt;script&gt;" in detail
    assert "<img" not in detail and "<script>" not in detail
    assert run.steps[0]["tokens"]["total"] == 140


@pytest.mark.parametrize("source", ["user", "agent"])
def test_non_system_extra_metadata_does_not_replace_visible_prompt_context(tmp_path, source):
    document = {
        "schema_version": "ATIF-v1.8", "agent": {"name": "Recorded agent", "version": "1"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "KEEP_PRIOR_CONTEXT"},
            {"step_id": 2, "source": "agent", "message": "Prior response", "llm_call_count": 1},
            {"step_id": 3, "source": source, "message": "KEEP_CURRENT_REQUEST",
             "extra": {"context_management": {"type": "compaction", "boundary": "replace"}},
             "observation": {"results": [{"content": "NON_SYSTEM_REPLACEMENT"}]}},
            {"step_id": 4, "source": "agent", "message": "Latest response", "llm_call_count": 1},
        ],
    }
    path = tmp_path / "non-system.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    view = tv.load(path).view("prompt_construction").data
    messages = json.dumps(view["selected_request"]["messages"])
    assert "KEEP_PRIOR_CONTEXT" in messages and "KEEP_CURRENT_REQUEST" in messages
    assert not any(event["label"] == "Context replacement recorded in transcript"
                   for point in view["evolution"] for event in point["prompt_events"])


@pytest.mark.parametrize("link", ["one_call", "no_call_id", "two_calls"])
def test_dashboard_window_keeps_early_delegated_child(tmp_path, monkeypatch, link):
    from agent_trajviz.insight import session as dashboard

    monkeypatch.setattr(dashboard, "MAX_STEPS", 10)
    steps = [{"step_id": 1, "source": "user", "message": "Delegate early, then keep working"}]
    calls = ["launch", "retry"] if link == "two_calls" else ["launch"]
    for number in range(2, 13):
        step = {"step_id": number, "source": "agent", "message": f"Root work {number}", "llm_call_count": 1,
                "metrics": {"prompt_tokens": 10, "completion_tokens": 1}}
        if number == 2:
            # Only one call-linked launch establishes ownership; any recorded
            # reference still places the child after this row.
            step.update(tool_calls=[{"tool_call_id": call, "function_name": "Task", "arguments": {}} for call in calls],
                        observation={"results": [
                            {"content": "Delegated", "subagent_trajectory_ref": [{"trajectory_id": "worker"}],
                             **({} if link == "no_call_id" else {"source_call_id": call})} for call in calls]})
        steps.append(step)
    child = {"schema_version": "ATIF-v1.8", "trajectory_id": "worker", "session_id": "shared",
             "agent": {"name": "Worker", "version": "1"}, "steps": [
                 {"step_id": 1, "source": "user", "message": "Early delegated request"},
                 {"step_id": 2, "source": "agent", "message": "Early delegated work", "llm_call_count": 1,
                  "metrics": {"prompt_tokens": 5000, "completion_tokens": 500}}]}
    document = {"schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "shared",
                "agent": {"name": "Recorded agent", "version": "1"}, "steps": steps, "subagent_trajectories": [child]}
    path = tmp_path / "early-child.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    loaded = dashboard.load_session(str(path))
    assert loaded.steps_total == 14 and loaded.truncated and len(loaded.steps) == 10
    assert [step["_atif"]["trajectory_id"] for step in loaded.steps[2:4]] == ["worker", "worker"]
    assert sum(step["tokens"]["total"] for step in loaded.steps if step["is_sub_agent"]) == 5500
    assert len(loaded.shown._analysis.agent_summaries) == 2


def test_redundant_re_reads_are_judged_within_each_atif_document(tmp_path):
    def call(number, call_id, name, arguments, **result):
        return {"step_id": number, "source": "agent", "message": f"Recorded row {number}",
                "tool_calls": [{"tool_call_id": call_id, "function_name": name, "arguments": arguments}],
                "observation": {"results": [{"source_call_id": call_id, "content": "Recorded result", **result}]}}

    read = {"file_path": "src/a.py"}
    reviewer = {"schema_version": "ATIF-v1.8", "trajectory_id": "reviewer", "session_id": "shared",
                "agent": {"name": "Reviewer", "version": "1"}, "steps": [
                    {"step_id": 1, "source": "user", "message": "Review src/a.py"},
                    call(2, "first", "Read", read), call(3, "again", "Read", read)]}
    document = {"schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "shared",
                "agent": {"name": "Recorded agent", "version": "1"}, "subagent_trajectories": [reviewer], "steps": [
                    {"step_id": 1, "source": "user", "message": "Change src/a.py and have it reviewed"},
                    call(2, "read", "Read", read),
                    call(3, "edit", "Edit", {**read, "old_string": "old", "new_string": "new"}),
                    call(4, "review", "Task", {"prompt": "Review src/a.py"},
                         subagent_trajectory_ref=[{"trajectory_id": "reviewer"}]),
                    call(5, "reread", "Read", read)]}
    path = tmp_path / "review.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    run = tv.load(path)
    # The reviewer's rows follow its launch and share the session id, but the
    # root's last read follows the root's own edit, so only the reviewer's
    # second read repeats a read in its own context.
    [issue] = [issue for issue in run.view("issues").data if "redundant_reread" in issue["source_id"]]
    assert [(run.steps[index]["_atif"]["trajectory_id"], run.steps[index]["_atif"]["native_step_id"])
            for index in issue["steps"]] == [("reviewer", 3)]


def test_repeated_delegated_text_is_scoped_to_its_atif_document():
    from agent_trajviz.insight.patterns import detect_user_repeats

    first = row("user", doc="/subagent_trajectories/0", text="Review the change", index=10)
    sibling = row("user", doc="/subagent_trajectories/1", text="Review the change", index=20)
    assert detect_user_repeats([first, sibling]) == []
    assert detect_user_repeats([first, sibling, {**first, "index": 30}]) == [
        {"message": "Review the change", "count": 2, "steps": [10, 30]}]
