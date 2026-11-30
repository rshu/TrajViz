"""Inspect mixed native sessions end to end without executing their contents.

The long Codex family is a hermetic regression fixture, not a real agent run.
Optional OpenCode checks replay the user's unchanged public scratch-task exports.
"""

from __future__ import annotations

import copy
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.tasks import analyze_session_tasks


def build_mixed_codex_session(
    folder: Path, *, marker: str = "MIXED", execution_output: str = "header",
) -> tuple[Path, dict]:
    """Create 195 normalized steps, five genuine requests and a delayed child."""
    folder.mkdir(parents=True, exist_ok=True)
    origin = datetime(2026, 11, 30, tzinfo=UTC)
    records = []
    root_id, child_id = f"{marker}-root", f"{marker}-child"

    def event(kind, payload):
        ordinal = len(records)
        records.append({"ordinal": ordinal, "timestamp": (origin + timedelta(seconds=ordinal)).isoformat(),
                        "type": kind, "payload": payload})

    def message(role, text, *, kind=None, turn=None):
        payload = {"type": "message", "role": role,
                   "content": [{"type": "output_text" if role == "assistant" else "input_text", "text": text}]}
        if kind:
            payload["internal_chat_message_metadata_passthrough"] = {
                "turn_id": turn, "content_item_kinds": [kind],
            }
        event("response_item", payload)

    def call(name, args, output, *, custom=False):
        call_id = f"{marker}-call-{len(records)}"
        payload = {"type": "custom_tool_call" if custom else "function_call", "name": name, "call_id": call_id}
        payload["input" if custom else "arguments"] = args if custom else json.dumps(args)
        event("response_item", payload)
        recorded = json.dumps(output)
        if name == "exec_command" and execution_output == "header":
            code = output.get("metadata", {}).get("exit_code")
            recorded = ((f"Process exited with code {code}\nOutput:\n" if code is not None else "")
                        + output.get("output", ""))
        event("response_item", {"type": "custom_tool_call_output" if custom else "function_call_output",
                                "call_id": call_id, "output": recorded})

    event("session_meta", {"id": root_id, "cwd": "/workspace", "cli_version": "fixture",
                           "source": "exec", "model_provider": "openai"})
    event("turn_context", {"model": "fixture-model"})
    goals = ["Repair request coalescing", "Update documentation", "Check the parser",
             "Prepare the release", "Review the refactor"]
    replies = ["Recorded coalescing changes and local checks.",
               "Documentation reviewed.\nNext: run `pytest tests/test_docs_integration.py -q`.",
               "All tests pass. Done.", "Blocked: waiting for release owner approval.",
               "Refactor reviewed.\nRemaining work: none"]
    expected_usage, expected_cached = [], []
    total_usage = total_cached = serial = 0
    delayed_at = None
    marker_file = folder / "recorded-command-must-not-run"
    patch = ("*** Begin Patch\n*** Update File: src/cache.py\n*** Move to: src/cache_v2.py\n"
             "@@\n-old\n+new\n*** Add File: tests/test_cache.py\n+assert True\n*** End Patch\n")
    for task, goal in enumerate(goals):
        turn = f"{marker}-turn-{task}"
        message("user", "<environment_context><cwd>/workspace</cwd></environment_context>",
                kind="environments.environment_context", turn=turn)
        message("user", f"{marker}-REQUEST-{task + 1}: {goal}", kind="user.text", turn=turn)
        event("event_msg", {"type": "item_completed", "turn_id": turn,
                            "item": {"type": "UserMessage", "content": [{"type": "text", "text": goal}]}})
        if task == 1:
            delayed_at = origin + timedelta(seconds=len(records) + 2, milliseconds=100)
        subtotal = cached = 0
        turns = 35 if task == 0 else 37
        for offset in range(turns):
            serial += 1
            message("assistant", replies[task] if offset == turns - 1 else
                    f"Inspecting {goal.lower()}, recorded chunk {offset + 1}.")
            if task == 0 and offset == 0:
                call("spawn_agent", {"task_name": "review", "message": "Review the cache tests."},
                     {"agent_id": child_id})
            elif task == 0 and offset == 2:
                call("apply_patch", patch, {"output": "Success.", "metadata": {"exit_code": 0}}, custom=True)
            elif task == 0 and offset == 3:
                call("apply_patch", "*** Begin Patch\n*** Update File: src/rejected.py\n@@\n-x\n+y\n*** End Patch\n",
                     {"output": "Patch was not applied.", "metadata": {"exit_code": 1}}, custom=True)
            elif task == 0 and offset in (4, 5):
                code, output = (1, "1 failed in 0.02s") if offset == 4 else (0, "3 passed in 0.02s")
                call("exec_command", {"cmd": "pytest tests/test_cache.py -q"},
                     {"output": output, "metadata": {"exit_code": code}})
            elif task in (1, 2, 3) and offset == 2:
                output = {1: {"output": "Still running; no result was retained."},
                          2: {"output": "1 failed in 0.02s", "metadata": {"exit_code": 0}},
                          3: {"output": "2 passed in 0.02s", "metadata": {"exit_code": 1}}}[task]
                call("exec_command", {"cmd": f"pytest tests/test_case_{task}.py -q"}, output)
            elif task == 4 and offset == 2:
                call("exec_command", {"cmd": f"touch {marker_file}"},
                     {"output": "Recorded command only.", "metadata": {"exit_code": 0}})
            elif offset < turns - 1:
                call("exec_command", {"cmd": f"cat src/module_{task}_{offset % 3}.py"},
                     {"output": "def transform(value):\n    return value\n", "metadata": {"exit_code": 0}})
            amount, input_tokens = 100 + serial, 90 + serial
            cache = input_tokens // 2
            subtotal += amount
            cached += cache
            total_usage += amount
            total_cached += cache
            event("event_msg", {"type": "token_count", "info": {
                "last_token_usage": {"total_tokens": amount, "input_tokens": input_tokens,
                                     "output_tokens": 10, "cached_input_tokens": cache, "reasoning_output_tokens": 0},
                "total_token_usage": {"total_tokens": total_usage, "input_tokens": total_usage - serial * 10,
                                      "output_tokens": serial * 10, "cached_input_tokens": total_cached,
                                      "reasoning_output_tokens": 0},
            }})
            event("event_msg", {"type": "task_complete"})
        expected_usage.append(subtotal)
        expected_cached.append(cached)
    root = folder / "mixed.jsonl"
    root.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    assert delayed_at is not None
    child_header = {"id": child_id, "parent_thread_id": root_id, "cwd": "/workspace",
                    "subagent_history_start_ordinal": 6, "agent_path": "/root/review",
                    "source": {"subagent": {"thread_spawn": {"parent_thread_id": root_id, "depth": 1}}}}
    child = [
        ("session_meta", child_header),
        ("session_meta", {"id": root_id, "cwd": "/workspace"}),
        ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "INHERITED-IGNORE"}]}),
        ("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Copied history"}]}),
        ("event_msg", {"type": "token_count", "info": {"last_token_usage": {"total_tokens": 99999}}}),
        ("event_msg", {"type": "task_complete"}),
        ("turn_context", {"model": "review-model"}),
        ("response_item", {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Review task one."}]}),
        ("response_item", {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Review complete. Next: deploy the change."}]}),
        ("response_item", {"type": "function_call", "name": "exec_command", "call_id": "child-check",
                           "arguments": json.dumps({"cmd": "pytest tests/test_review.py -q"})}),
        ("response_item", {"type": "function_call_output", "call_id": "child-check",
                           "output": ("Process exited with code 0\nOutput:\n2 passed in 0.01s"
                                      if execution_output == "header" else json.dumps({
                                          "output": "2 passed in 0.01s", "metadata": {"exit_code": 0}}))}),
        ("event_msg", {"type": "token_count", "info": {"last_token_usage": {
            "total_tokens": 17, "input_tokens": 12, "output_tokens": 5, "cached_input_tokens": 5}}}),
        ("event_msg", {"type": "task_complete"}),
    ]
    child_path = folder / "mixed" / "subagents" / f"agent-{child_id}.jsonl"
    child_path.parent.mkdir(parents=True)
    child_path.write_text("".join(json.dumps({"ordinal": i, "type": kind, "payload": payload,
        "timestamp": (delayed_at + timedelta(milliseconds=i)).isoformat()}) + "\n"
        for i, (kind, payload) in enumerate(child)), encoding="utf-8")
    expected_usage[0] += 17
    expected_cached[0] += 5
    return root, {"tokens": expected_usage, "cached_input": expected_cached, "marker": marker_file}


@pytest.fixture(params=["header", "wrapper"])
def mixed_codex_family(tmp_path, request):
    return build_mixed_codex_session(tmp_path / "mixed", execution_output=request.param)


def test_long_native_family_preserves_five_tasks_and_exact_usage(mixed_codex_family):
    path, expected = mixed_codex_family
    run = tv.load(path)
    report = analyze_session_tasks(run)
    assert len(run.steps) == 195
    assert len(report["tasks"]) == 5
    assert [task["usage"]["tokens"] for task in report["tasks"]] == expected["tokens"]
    assert [task["usage"]["cached_input"] for task in report["tasks"]] == expected["cached_input"]
    assert report["usage"]["tokens"] == sum(expected["tokens"])
    assert report["unassigned_usage"]["tokens"] == 0
    for task in report["tasks"]:
        breakdown = task["usage_breakdown"]
        assert breakdown["input"]["tokens"] + breakdown["output"]["tokens"] == task["usage"]["tokens"]
        assert breakdown["cached_input"]["tokens"] == task["usage"]["cached_input"]
        assert breakdown["fresh_input"]["tokens"] + breakdown["cached_input"]["tokens"] == breakdown["input"]["tokens"]
    assert not expected["marker"].exists()
    second = report["tasks"][1]
    child_positions = [i for i, step in enumerate(run.steps) if step.get("is_sub_agent")]
    assert len(child_positions) == 2 and min(child_positions) > second["prompt_step"]
    assert set(child_positions) <= set(report["tasks"][0]["step_positions"])
    assert not set(child_positions) & set(second["step_positions"])
    assert "INHERITED-IGNORE" not in json.dumps(report)


def test_task_evidence_connects_edits_tests_claims_and_followups(mixed_codex_family):
    run = tv.load(mixed_codex_family[0])
    tasks = analyze_session_tasks(run)["tasks"]
    first, second, third, fourth, fifth = [task["evidence"] for task in tasks]
    files = {row["path"]: row for row in first["files"]}
    assert {"src/cache.py", "src/cache_v2.py", "tests/test_cache.py", "src/rejected.py"} <= files.keys()
    assert files["src/rejected.py"]["failed"] == 1
    assert files["src/cache_v2.py"]["succeeded"] == 1
    assert any(link["relation"] == "named_test_target" for link in files["tests/test_cache.py"]["related_tests"])
    for test in first["tests"]:
        assert test["revision_status"] == "not_recorded"
        writes = {row["path"]: row for row in test["preceding_writes"]}
        assert writes["src/cache_v2.py"]["recorded_outcome"] == "succeeded"
        assert writes["src/rejected.py"]["recorded_outcome"] == "failed"
    assert first["outcome"]["tests"] == {
        "status": "mixed", "runs": 3, "reported_summaries": 3,
        "passed_summaries": 2, "failed_summaries": 1,
        "unknown_summaries": 0, "contradictory_runs": 0,
    }
    assert second["outcome"]["tests"]["status"] == "unknown"
    assert second["outcome"]["tests"]["unknown_summaries"] == 1
    assert {row["exit_code"] for row in first["tests"]} == {0, 1}
    assert any(row["command"] == "pytest tests/test_review.py -q" for row in first["tests"])
    assert all("test_review" not in row["command"] for row in second["tests"])
    assert third["outcome"]["tests"]["status"] == "contradictory"
    assert fourth["outcome"]["tests"]["status"] == "contradictory"
    assert third["outcome"]["tests"]["contradictory_runs"] == 1
    assert fourth["outcome"]["tests"]["contradictory_runs"] == 1
    assert third["outcome"]["agent_statement"]["text"] == "All tests pass. Done."
    for task in tasks:
        evidence = task["evidence"]
        assert evidence["outcome"]["status"] == "not_established"
        assert evidence["outcome"]["official_result"]["status"] == "not_recorded"
        for row in evidence["tests"]:
            assert row["source_ref"]["step_position"] in task["step_positions"]
        for row in evidence["files"]:
            assert all(event["source_ref"]["step_position"] in task["step_positions"] for event in row["events"])
    assert first["advisory"]["status"] == "none"
    assert second["advisory"]["status"] == "candidate"
    assert fourth["advisory"]["status"] == "blocked"
    assert fifth["advisory"]["status"] == "none"
    assert second["advisory"]["execution"] == "not_run"
    assert all("deploy" not in item["text"] for item in first["followup"])


def test_public_tasks_view_and_export_roundtrip_keep_the_loaded_snapshot(mixed_codex_family, tmp_path):
    import jsonschema

    run = tv.load(mixed_codex_family[0])
    original = copy.deepcopy(run.to_dict(include_raw=True))
    view = run.view("session_tasks")
    jsonschema.validate(view.to_dict(), tv.view_schema("session_tasks"))
    assert view.data == analyze_session_tasks(run)
    tv.export_json(run, tmp_path / "export", only=["session_tasks"])
    restored = tv.load(tmp_path / "export" / "trajectory.json")
    assert restored.view("session_tasks").data == view.data
    assert run.to_dict(include_raw=True) == original
    assert not mixed_codex_family[1]["marker"].exists()


@pytest.mark.parametrize("flag", ["isMeta", "isCompactSummary"])
@pytest.mark.parametrize("context_text", [False, True])
def test_claude_generated_attachment_context_does_not_create_a_task(tmp_path, flag, context_text):
    """Explicit protocol provenance applies to attachments as well as text."""
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "fixture"}}
    context = ([{"type": "text", "text": "Runtime supplied context"}] if context_text else []) + [image]
    messages = [
        ("user", "Repair the image viewer", {}),
        ("user", context, {flag: True}),
        ("assistant", "First recorded response", {"usage": {"input_tokens": 10, "output_tokens": 2,
                                                            "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}),
        ("user", [image], {}),
        ("assistant", "Second recorded response", {"usage": {"input_tokens": 20, "output_tokens": 3,
                                                             "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}),
    ]
    records = []
    for position, (role, content, fields) in enumerate(messages):
        usage = fields.pop("usage", None)
        message = {"role": role, "content": content}
        if usage is not None:
            message["usage"] = usage
        records.append({"type": role, "sessionId": "image-session", "uuid": f"message-{position}",
                        "timestamp": f"2026-11-30T00:00:0{position}Z", "message": message, **fields})
    path = tmp_path / "claude-images.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    report = tv.load(path).view("session_tasks").data
    assert [task["prompt"] for task in report["tasks"]] == ["Repair the image viewer", ""]
    assert [task["usage"]["tokens"] for task in report["tasks"]] == [12, 23]
    assert report["usage"]["tokens"] == 35 and report["unassigned_usage"]["tokens"] == 0


@pytest.mark.parametrize("number,steps,boundary,tokens,cached", [
    (1, 204, 182, [11397018, 1889786], [11287168, 1878144]),
    (2, 104, 100, [6759368, 325564], [6644608, 323968]),
])
def test_real_opencode_tasks_keep_the_original_reported_totals(number, steps, boundary, tokens, cached):
    value = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not value:
        pytest.skip(f"Set TRAJVIZ_TASKS_OPENCODE_RUN_{number} to replay the real OpenCode export")
    run = tv.load(value)
    report = analyze_session_tasks(run)
    assert run.format == "opencode" and len(run.steps) == steps
    assert [task["prompt_step"] for task in report["tasks"]] == [0, boundary]
    assert [task["usage"]["tokens"] for task in report["tasks"]] == tokens
    assert [task["usage"]["cached_input"] for task in report["tasks"]] == cached
    assert report["usage"]["tokens"] == sum(tokens)
    assert report["usage"]["cached_input"] == sum(cached)
    assert report["unassigned_usage"]["tokens"] == 0
    split = report["usage_breakdown"]
    # These native OpenCode exports report uncached input separately from cache
    # reads. Fresh input is therefore the input field, rather than input-cache.
    assert split["fresh_input"]["tokens"] == split["input"]["tokens"]
    assert (split["input"]["tokens"] + split["cached_input"]["tokens"]
            + split["cache_write"]["tokens"] + split["output"]["tokens"]) == sum(tokens)
    assert all(task["evidence"]["outcome"]["official_result"]["status"] == "not_recorded" for task in report["tasks"])
