"""A Codex ``apply_patch`` that touches several files writes each of them.

Codex records one call for a whole patch. The converter kept only the first
``*** Update File:`` path (and, for the JSON function tool, the patch text
itself), so file views, pattern detectors, Converge and AWE all saw one file.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import patterns

PATCH = (
    "*** Begin Patch\n"
    "*** Update File: src/a.py\n@@\n-x = 1\n+x = 2\n"
    "*** Update File: src/b.py\n@@\n-y = 1\n+y = 2\n"
    "*** Add File: tests/test_b.py\n+def test_b():\n+    assert True\n"
    "*** End Patch\n"
)
FILES = ["src/a.py", "src/b.py", "tests/test_b.py"]


def _forms(patch: str) -> dict[str, dict]:
    return {
        "custom tool": {"type": "custom_tool_call", "name": "apply_patch", "input": patch},
        "function tool": {"type": "function_call", "name": "apply_patch", "arguments": json.dumps({"input": patch})},
        "shell argv": {"type": "function_call", "name": "shell",
                       "arguments": json.dumps({"command": ["apply_patch", patch]})},
        "shell heredoc": {"type": "function_call", "name": "shell",
                          "arguments": json.dumps({"command": ["bash", "-lc", f"apply_patch <<'EOF'\n{patch}EOF"]})},
    }


FORMS = _forms(PATCH)
_USAGE = {"input_tokens": 100, "cached_input_tokens": 40, "output_tokens": 30,
          "reasoning_output_tokens": 0, "total_tokens": 130}


def _call(call_id: str, call: dict, output: str = "Success.") -> list[dict]:
    kind = "custom_tool_call_output" if call["type"] == "custom_tool_call" else "function_call_output"
    return [{**call, "call_id": call_id},
            {"type": kind, "call_id": call_id, "output": json.dumps({"output": output, "metadata": {"exit_code": 0}})}]


def _read(call_id: str, path: str) -> list[dict]:
    return _call(call_id, {"type": "function_call", "name": "exec_command",
                           "arguments": json.dumps({"cmd": f"cat {path}"})}, output="y = 1")


def _rollout(tmp_path: Path, *items: dict) -> tv.Trajectory:
    records = [
        ("session_meta", {"id": "root", "session_id": "root", "cwd": "/repo", "cli_version": "0.164.0",
                          "source": "exec", "model_provider": "openai"}),
        ("turn_context", {"model": "gpt-x"}),
        ("response_item", {"type": "message", "role": "user",
                           "content": [{"type": "input_text", "text": "Fix a and b."}]}),
        *(("response_item", item) for item in items),
        ("event_msg", {"type": "token_count", "info": {"last_token_usage": _USAGE, "total_token_usage": _USAGE}}),
        ("response_item", {"type": "message", "role": "assistant",
                           "content": [{"type": "output_text", "text": "Done."}]}),
        ("event_msg", {"type": "task_complete"}),
    ]
    path = tmp_path / "rollout.jsonl"
    path.write_text("".join(
        json.dumps({"timestamp": f"2026-10-26T10:00:{second:02d}Z", "type": kind, "payload": payload}) + "\n"
        for second, (kind, payload) in enumerate(records)))
    return tv.load(path)


def _writes(run: tv.Trajectory) -> list[dict]:
    return [tc for step in run.steps for tc in step["tool_calls"] if tc["tool_name"] == "Write"]


@pytest.mark.parametrize("form", FORMS)
def test_every_patched_file_is_on_the_converted_call(tmp_path, form):
    [call] = _writes(_rollout(tmp_path, *_call("c1", FORMS[form])))
    assert call["input"]["file_path"] == "src/a.py"
    assert call["input"]["file_paths"] == FILES


def test_a_single_file_patch_keeps_its_one_path(tmp_path):
    patch = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-x = 1\n+x = 2\n*** End Patch\n"
    [call] = _writes(_rollout(tmp_path, *_call("c1", {"type": "custom_tool_call", "name": "apply_patch",
                                                       "input": patch})))
    assert call["input"]["file_path"] == "src/a.py"
    assert "file_paths" not in call["input"]


@pytest.mark.parametrize("form", FORMS)
def test_file_views_show_a_write_to_every_patched_file(tmp_path, form):
    data = _rollout(tmp_path, *_call("c1", FORMS[form])).view("file_interactions").data
    assert [row["path"] for row in data["interactions"] if row["type"] == "write"] == FILES


@pytest.mark.parametrize("form", FORMS)
def test_converge_credits_every_patched_file(tmp_path, form):
    run = _rollout(tmp_path, *_call("c1", FORMS[form]))
    anchor = tmp_path / "anchor.diff"
    anchor.write_text("--- a/src/a.py\n+++ b/src/a.py\n@@\n-x\n+y\n--- a/src/b.py\n+++ b/src/b.py\n@@\n-x\n+y\n"
                      "--- /dev/null\n+++ b/tests/test_b.py\n@@\n+x\n")
    compared = tv.compare(run, run, anchor_patch=str(anchor))["anchor_analysis"]["compared"]
    assert (compared["files_written"], compared["anchor_files_written"], compared["write_recall"]) == (3, 3, 1.0)


@pytest.mark.parametrize("form", FORMS)
def test_awe_projection_lists_every_patched_file(tmp_path, form):
    from agent_trajviz.awe.native import project_native

    projected = project_native(_rollout(tmp_path, *_call("c1", FORMS[form])), "codex", "case", verify_source=False)
    [call] = [step for step in projected.steps if step.type == "tool_call"]
    assert call.files == FILES


@pytest.mark.parametrize("form", FORMS)
def test_a_moved_file_keeps_both_paths_and_the_other_patch_targets(tmp_path, form):
    from agent_trajviz.awe.native import project_native
    from agent_trajviz.converge.canonical import canonicalize_steps

    patch = (
        "*** Begin Patch\n"
        "*** Update File: src/old.py\n*** Move to: src/new.py\n@@\n-x = 1\n+x = 2\n"
        "*** Update File: src/other.py\n@@\n-y = 1\n+y = 2\n"
        "*** End Patch\n"
    )
    paths = ["src/old.py", "src/new.py", "src/other.py"]
    run = _rollout(tmp_path, *_call("rename", _forms(patch)[form]))
    [call] = _writes(run)
    assert call["input"]["file_path"] == paths[0]
    assert call["input"]["file_paths"] == paths
    assert [row["path"] for row in run.view("file_interactions").data["interactions"]
            if row["type"] == "write"] == paths
    projected = project_native(run, "codex", "case", verify_source=False)
    [projected_call] = [step for step in projected.steps if step.type == "tool_call"]
    assert projected_call.files == paths

    patch_step = next(step for step in run.steps if step["tool_calls"])
    # The export fixture omits tool timing; also exercise cost conservation
    # with a measured latency on the converted call.
    timed_step = {**patch_step, "tool_calls": [{**call, "duration_ms": 901}]}
    actions = canonicalize_steps([timed_step])
    writes = [action for action in actions if action.action_type == "FILE_WRITE"]
    assert [action.target for action in writes] == paths
    assert sum(action.cost.token_share for action in writes) == patch_step["tokens"]["total"]
    assert sum(action.cost.latency_ms for action in writes) == 901


def test_rereading_a_file_the_patch_rewrote_is_not_redundant(tmp_path):
    run = _rollout(tmp_path, *_read("r1", "src/b.py"), *_call("c1", FORMS["custom tool"]), *_read("r2", "src/b.py"))
    assert patterns.detect_redundant_re_reads(run.steps) == []


def test_unvalidated_writes_count_every_patched_code_file(tmp_path):
    [row] = patterns.detect_unvalidated_writes(_rollout(tmp_path, *_call("c1", FORMS["custom tool"])).steps)
    assert row["files"] == 3


def test_edit_thrash_sees_each_file_a_retried_patch_rewrites():
    def attempt(index: int, failed: bool) -> dict:
        return {"index": index, "tool_calls": [{
            "tool_name": "Write", "status": "error" if failed else "success", "output": "",
            "input": {"file_path": "src/a.py", "file_paths": ["src/a.py", "src/b.py"]}}]}

    rows = patterns.detect_edit_thrash([attempt(1, False), attempt(2, True), attempt(3, False)])
    assert {row["path"] for row in rows} == {"src/a.py", "src/b.py"}


def _patch_step(*calls: dict, tokens: int = 1001) -> dict:
    return {"index": 1, "tokens": {"total": tokens}, "parts": [], "tool_calls": list(calls)}


def test_per_file_writes_share_their_call_cost_instead_of_copying_it():
    from agent_trajviz.converge.canonical import canonicalize_steps

    actions = canonicalize_steps([_patch_step(
        {"tool_name": "Write", "tool_id": "p", "status": "success", "duration_ms": 900,
         "input": {"file_path": "src/a.py", "file_paths": FILES}},
        {"tool_name": "Bash", "tool_id": "b", "status": "success", "input": {"command": "pytest -q"}},
    )])
    writes = [action for action in actions if action.action_type == "FILE_WRITE"]
    assert [action.target for action in writes] == FILES
    assert sum(action.cost.token_share for action in actions) == 1001
    # Two calls split the step; the patch's half is split across its files.
    assert [action.cost.token_share for action in writes] == [167, 167, 167]
    assert sum(action.cost.latency_ms for action in writes) == 900


def test_a_patch_without_call_ids_keeps_failures_on_their_own_call():
    from agent_trajviz.converge.canonical import assign_effect_labels, canonicalize_steps

    step = _patch_step(
        {"tool_name": "Write", "status": "completed", "output": "ok",
         "input": {"file_path": "src/a.py", "file_paths": FILES}},
        {"tool_name": "Write", "status": "completed", "output": "denied", "metadata": {"exit": 1},
         "input": {"file_path": "src/c.py"}},
    )
    actions = canonicalize_steps([step])
    assign_effect_labels(actions, [step])
    assert {action.target: action.effect_label for action in actions} == {
        "src/a.py": "survived", "src/b.py": "survived", "tests/test_b.py": "survived", "src/c.py": "failed"}
