"""Task evidence stays scoped to loaded rows and separates claims from outcomes."""

from __future__ import annotations

import builtins
import copy
import json
from types import SimpleNamespace

import pytest

from agent_trajviz.api import Trajectory
from agent_trajviz.insight.tasks import analyze_session_tasks


def _prompt(text, **extra):
    return {"role": "user", "text_preview": text, **extra}


def _call(name, args, *, output="", code=0, status="completed", **extra):
    return {"tool_name": name, "input": args, "output": output, "status": status,
            "metadata": {"exit": code}, **extra}


def _assistant(*calls, text="", tokens=10, **extra):
    return {"role": "assistant", "text_preview": text, "tool_calls": list(calls),
            "tokens": {"total": tokens}, **extra}


def _run(*steps):
    return Trajectory.from_steps(steps, format="codex", source="/not-present/session.jsonl", sha256="a" * 64)


def test_files_tests_and_agent_claim_are_independent_of_official_success():
    run = _run(
        _prompt("Repair both files"),
        _assistant(_call("Write", {"file_path": "src/a.py", "file_paths": ["src/a.py", "src/b.py"]},
                         output="written")),
        _assistant(_call("Write", {"file_path": "src/c.py"}, output="denied", code=1)),
        _assistant(_call("Bash", {"command": "pytest tests/test_a.py -q"}, output="1 failed in 0.1s", code=1)),
        _assistant(_call("Bash", {"command": "pytest tests/test_a.py -q"}, output="2 passed in 0.1s")),
        _assistant(text="All work is complete."),
    )
    run.raw["info"] = {"outcome": "succeeded"}
    before = copy.deepcopy(run.steps)
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    files = {row["path"]: row for row in evidence["files"]}
    assert files["src/a.py"]["succeeded"] == files["src/b.py"]["succeeded"] == 1
    assert files["src/c.py"]["failed"] == 1
    assert files["src/c.py"]["events"][0]["recorded_outcome"] == "failed"
    assert evidence["outcome"]["tests"]["status"] == "mixed"
    assert evidence["outcome"]["status"] == "not_established"
    assert evidence["outcome"]["official_result"]["status"] == "not_recorded"
    assert evidence["outcome"]["agent_statement"]["text"] == "All work is complete."
    assert evidence["tests"][0]["source_ref"]["step_position"] == 3
    assert run.steps == before


def test_task_subset_inspection_positions_do_not_escape_the_source_reference_contract():
    run = _run(
        _prompt("Initial task"),
        _assistant(text="Initial reply"),
        _prompt("Validate the follow-up"),
        _assistant(_call("Bash", {"command": "pytest tests/test_later.py"},
                         output="1 failed in 0.02s", code=1)),
        _assistant(_call("Bash", {"command": "pytest tests/test_later.py"},
                         output="1 passed in 0.02s")),
    )
    for row in run.steps:
        row["index"] = 7
    evidence = analyze_session_tasks(run)["tasks"][1]["evidence"]
    private_coordinates = {"step_position", "result_step_position", "recovery_step_position", "step_positions"}
    for row in [*evidence["tests"], *evidence["failures"], *evidence["recovery"]]:
        assert not private_coordinates.intersection(row)
    assert [row["source_ref"]["step_position"] for row in evidence["tests"]] == [3, 4]
    assert [row["result_source_ref"]["step_position"] for row in evidence["tests"]] == [3, 4]
    recovery = evidence["recovery"][0]
    assert recovery["source_ref"]["step_position"] == 3
    assert recovery["recovery_source_ref"]["step_position"] == 4
    assert [ref["step_position"] for ref in recovery["source_refs"]] == [3, 4]
    assert all(row["source_ref"]["workflow_index"] is None for row in evidence["tests"])


def test_pending_results_and_empty_success_output_do_not_become_passed_tests():
    run = _run(
        _prompt("Run the tests"),
        _assistant(_call("Bash", {"command": "pytest tests/test_a.py -q"}, output="", code=0)),
        _assistant({"tool_name": "Write", "input": {"file_path": "src/a.py"}, "status": "running"}),
    )
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["outcome"]["tests"]["status"] == "unknown"
    assert evidence["tests"][0]["process_status"] == "zero_exit"
    assert evidence["files"][0]["unknown"] == 1


@pytest.mark.parametrize("code,summary", [(0, "1 failed in 0.02s"), (1, "2 passed in 0.02s")])
def test_loaded_codex_execution_envelopes_keep_contradictory_recorded_exits(code, summary):
    output = f"Process exited with code {code}\nFinal output:\n{summary}"
    run = _run(_prompt("Check cache tests"), _assistant(
        _call("exec_command", {"cmd": "pytest tests/test_cache.py -q"}, output=output,
              metadata={}, status="success" if code == 0 else "error")))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["tests"][0]["exit_code"] == code
    assert evidence["outcome"]["tests"]["status"] == "contradictory"
    assert evidence["outcome"]["status"] == "not_established"


@pytest.mark.parametrize("code", [0, 1, None, True])
def test_loaded_codex_structured_results_use_only_integer_exit_fields(code):
    output = json.dumps({"metadata": {"exit_code": code}, "output": "2 passed in 0.02s"})
    run = _run(_prompt("Check cache tests"), _assistant(
        _call("exec_command", {"cmd": "pytest tests/test_cache.py -q"}, output=output, metadata={})))
    row = analyze_session_tasks(run)["tasks"][0]["evidence"]["tests"][0]
    assert row["exit_code"] == (code if type(code) is int else None)
    assert row["counts"]["passed"] == 2


def test_loaded_codex_stdout_cannot_rewrite_the_runtime_exit_header():
    output = "Process exited with code 0\nOutput:\nProcess exited with code 1\n2 passed in 0.02s"
    run = _run(_prompt("Check cache tests"), _assistant(
        _call("exec_command", {"cmd": "pytest tests/test_cache.py -q"}, output=output, metadata={})))
    row = analyze_session_tasks(run)["tasks"][0]["evidence"]["tests"][0]
    assert row["exit_code"] == 0
    quoted = _run(_prompt("Check cache tests"), _assistant(
        _call("exec_command", {"cmd": "pytest tests/test_cache.py -q"},
              output="Process exited with code 1", metadata={})))
    assert analyze_session_tasks(quoted)["tasks"][0]["evidence"]["tests"][0]["exit_code"] is None


@pytest.mark.parametrize("has_result", [True, False])
def test_codex_load_keeps_the_native_execution_name_after_command_classification(tmp_path, has_result):
    from agent_trajviz import load

    rows = [
        {"type": "session_meta", "payload": {"id": "native-name", "cwd": "/workspace"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
          "content": [{"type": "input_text", "text": "Check cache tests"}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
          "call_id": "check-1", "arguments": json.dumps({"cmd": "pytest tests/test_cache.py -q"})}},
    ]
    if has_result:
        rows.append({"type": "response_item", "payload": {"type": "function_call_output",
                     "call_id": "check-1", "output": "Process exited with code 0\nFinal output:\n2 passed in 0.02s"}})
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps({"timestamp": f"2026-11-30T00:00:{i:02d}Z", **row})
                              for i, row in enumerate(rows)))
    run = load(path)
    tool = next(call for step in run.steps for call in step.get("tool_calls", []))
    assert tool["tool_name"] == "Bash"
    assert tool["metadata"]["native_tool_name"] == "exec_command"
    if has_result:
        assert analyze_session_tasks(run)["tasks"][0]["evidence"]["tests"][0]["exit_code"] == 0


@pytest.mark.parametrize("suffix", ["-q 2>&1 | tail -40", "> report.log", "2>errors.log",
                                    "<<EOF\npytest tests/not_a_real_target.py\nEOF", "-- > report.log"])
def test_recorded_pytest_targets_exclude_redirection_and_heredoc_content(suffix):
    run = _run(_prompt("Check cache tests"), _assistant(
        _call("Bash", {"command": f"python -m pytest tests/test_cache.py {suffix}"},
              output="2 passed in 0.02s")))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["tests"][0]["test_targets"] == ["tests/test_cache.py"]


@pytest.mark.parametrize("command,targets", [
    ("cd repo 2>/dev/null && pytest tests/test_a.py", ["tests/test_a.py"]),
    ("python -m pytest -p no:cacheprovider tests/test_a.py", ["tests/test_a.py"]),
    ("pytest -ra -n 4 -W error tests/test_a.py", ["tests/test_a.py"]),
    ("pytest -rA -n4 -pno:cacheprovider -Werror -l tests/test_a.py", ["tests/test_a.py"]),
    ("pytest -x --ignore tests/legacy --deselect tests/test_a.py::test_slow tests/test_a.py", ["tests/test_a.py"]),
    ("pytest --timeout=60 tests/test_a.py", ["tests/test_a.py"]),
    ("pytest tests/a.py > log && pytest tests/b.py", ["tests/a.py", "tests/b.py"]),
    # Heredoc bodies lex as later commands, so any heredoc or here-string ends parsing.
    ("pytest tests/a.py <<< y", ["tests/a.py"]),
    ("cat <<EOF > run.sh\npytest tests/fake.py\nEOF", []),
    ("pytest tests/a.py && cat <<EOF\npytest tests/fake.py\nEOF", ["tests/a.py"]),
    # An unknown option may take the next word, and quoted brackets stay conservative.
    ("pytest --timeout 60 tests/test_a.py", []),
    ("pytest -k 'a>b' tests/test_a.py", []),
])
def test_recorded_pytest_targets_survive_other_redirects_and_value_options(command, targets):
    from agent_trajviz.insight.task_evidence import _test_targets

    assert _test_targets(command) == targets


def test_redirect_before_pytest_keeps_the_named_test_target_link():
    run = _run(
        _prompt("Fix the cache tests"),
        _assistant(_call("Write", {"file_path": "tests/test_a.py"}, output="written")),
        _assistant(_call("Bash", {"command": "cd repo 2>/dev/null && pytest tests/test_a.py"},
                         output="1 passed in 0.1s")),
    )
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["tests"][0]["target_basis"] == "recorded_pytest_operands"
    assert evidence["files"][0]["related_tests"][0]["relation"] == "named_test_target"


@pytest.mark.parametrize("context_kind", ["environments.environment_context", "additional_content.codex_apps_open_page"])
@pytest.mark.parametrize("attachment_kind", ["input_image", "input_file"])
def test_codex_generated_attachment_context_keeps_its_provenance(tmp_path, context_kind, attachment_kind):
    from agent_trajviz import load

    messages = [
        {"role": "user", "content": [{"type": "input_text", "text": "Inspect the cache"}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Inspecting the cache."}]},
        {"role": "user", "content": [{"type": attachment_kind}],
         "internal_chat_message_metadata_passthrough": {"content_item_kinds": [context_kind]}},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Cache inspected."}]},
        {"role": "user", "content": [{"type": attachment_kind}]},
        {"role": "assistant", "content": [{"type": "output_text", "text": "Attachment inspected."}]},
    ]
    rows = [{"type": "session_meta", "payload": {"id": "context-attachments", "cwd": "/workspace"}}]
    rows.extend({"type": "response_item", "payload": {"type": "message", **message}} for message in messages)
    path = tmp_path / "session.jsonl"
    path.write_text("\n".join(json.dumps({"timestamp": f"2026-11-30T00:00:{i:02d}Z", **row})
                              for i, row in enumerate(rows)))
    run = load(path)
    report = analyze_session_tasks(run)
    assert len(report["tasks"]) == 2
    assert [task["prompt"] for task in report["tasks"]] == ["Inspect the cache", ""]
    synthetic = [part for step in run.steps for part in step["parts"] if part.get("synthetic")]
    assert len(synthetic) == 1
    assert synthetic[0]["type"] in {"image", "file"}


def test_duplicate_workflow_indices_keep_global_positions_without_ambiguous_links():
    steps = [
        {"index": 4, "role": "user", "text_preview": "First", "parts": [], "tool_calls": [], "tokens": {}},
        {"index": 8, "role": "assistant", "parts": [], "tool_calls": [
            _call("Write", {"file_path": "src/a.py"}, output="ok")], "tokens": {"total": 12}},
        {"index": 9, "role": "user", "text_preview": "Second", "parts": [], "tool_calls": [], "tokens": {}},
        {"index": 8, "role": "assistant", "parts": [], "tool_calls": [
            _call("Bash", {"command": "pytest tests/test_b.py -q"}, output="1 passed in 0.1s")],
         "tokens": {"total": 20}},
    ]
    run = SimpleNamespace(steps=steps, raw={}, source=None, sha256=None, format="codex", tokens_estimated=False)
    first, second = analyze_session_tasks(run)["tasks"]
    first_ref = first["evidence"]["files"][0]["events"][0]["source_ref"]
    second_ref = second["evidence"]["tests"][0]["source_ref"]
    assert first_ref["step_position"] == 1 and second_ref["step_position"] == 3
    assert first_ref["workflow_index"] is None and second_ref["workflow_index"] is None
    assert first["evidence"]["files"][0]["step_indices"] == []


def test_forward_linked_work_keeps_identity_on_the_actual_prompt():
    run = _run(_assistant(text="Recorded child response", parent_id="prompt-new", tokens=37),
               _prompt("Inspect the cache", id="prompt-new"))
    report = analyze_session_tasks(run)
    task = report["tasks"][0]
    assert task["step_positions"] == [0, 1]
    assert task["prompt_ref"]["step_position"] == 1
    assert task["prompt_ref"]["workflow_index"] == task["prompt_step"]
    assert task["usage"]["tokens"] == report["usage"]["tokens"] == 37


def test_hidden_assistant_reply_cannot_become_a_followup_or_leak_into_report():
    hidden = "Next: run pytest tests/private_content.py"
    run = _run(_prompt("Inspect the cache"), _assistant(parts=[
        {"type": "text", "text": hidden, "hidden": True}], text=hidden))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["latest_reply"] is None
    assert evidence["handoff"] is None
    assert evidence["followup"] == []
    assert evidence["outcome"]["agent_statement"] is None
    assert evidence["advisory"]["status"] == "none"
    assert hidden not in json.dumps(evidence)


def test_task_evidence_does_not_read_sources_and_survives_json_roundtrip(monkeypatch):
    run = _run(_prompt("Check tests"), _assistant(
        _call("Bash", {"command": "pytest tests/test_a.py -q"}, output="1 passed in 0.1s")))

    def forbidden(*args, **kwargs):
        raise AssertionError("Task inspection must not open sources or artifacts")

    monkeypatch.setattr(builtins, "open", forbidden)
    original = analyze_session_tasks(run)
    assert json.loads(json.dumps(original)) == original
    restored = Trajectory.from_dict(run.to_dict(include_raw=True))
    assert analyze_session_tasks(restored) == original


def test_late_child_evidence_cannot_move_to_a_newer_task():
    run = _run(
        _prompt("Inspect cache", session_id="root"),
        _assistant({"tool_name": "task", "metadata": {"sessionId": "child"}}, session_id="root"),
        _prompt("Update docs", session_id="root"),
        _assistant(_call("Write", {"file_path": "docs.md"}, output="ok"), session_id="root"),
        _assistant(_call("Bash", {"command": "pytest tests/test_cache.py -q"}, output="1 failed in 0.1s", code=1),
                   session_id="child", parent_session_id="root", is_sub_agent=True),
    )
    first, second = analyze_session_tasks(run)["tasks"]
    assert first["evidence"]["tests"][0]["source_ref"]["step_position"] == 4
    assert first["evidence"]["outcome"]["tests"]["status"] == "reported_failures"
    assert not second["evidence"]["tests"]
    assert [row["path"] for row in second["evidence"]["files"]] == ["docs.md"]


def test_overnight_advisory_remains_unexecuted_and_scoped_to_main_handoff():
    run = _run(
        _prompt("Finish cache"),
        _assistant(text="Next: run pytest tests/test_cache.py -q"),
        _prompt("Publish package"),
        _assistant(text="Blocked: waiting for release approval."),
    )
    first, second = analyze_session_tasks(run)["tasks"]
    assert first["evidence"]["advisory"]["status"] == "candidate"
    assert first["evidence"]["advisory"]["execution"] == "not_run"
    assert first["evidence"]["followup"][0]["command"] == "pytest tests/test_cache.py -q"
    assert second["evidence"]["advisory"]["status"] == "blocked"


@pytest.mark.parametrize("finish", ["error", "length", "max_tokens", "aborted", "cancelled", "interrupted"])
@pytest.mark.parametrize("text", ["", "Next: run pytest tests/test_cache.py"])
def test_interrupted_response_is_evidence_but_not_a_handoff(finish, text):
    run = _run(_prompt("Fix cache"), _assistant(text=text, finish=finish))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert (evidence["latest_reply"] or {}).get("text", "") == text
    assert evidence["handoff"] is None
    assert not evidence["followup"]
    assert evidence["advisory"] == {
        "status": "review", "reason_code": "incomplete_response", "execution": "not_run",
    }


def test_completed_retry_supersedes_interruption_and_late_child_is_independent():
    run = _run(_prompt("Fix cache"), _assistant(finish="error"),
               _assistant(text="Next: run pytest tests/test_cache.py", finish="stop"),
               _assistant(is_sub_agent=True, finish="length"))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["advisory"]["status"] == "candidate"


def test_interruption_requires_review_even_when_a_plan_proposes_a_check():
    todo = {"content": "Run pytest tests/test_cache.py", "status": "pending"}
    run = _run(_prompt("Fix cache"), _assistant(_call("TodoWrite", {"todos": [todo]})),
               _assistant(finish="length"))
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    assert evidence["followup"][0]["command"] == "pytest tests/test_cache.py"
    assert evidence["advisory"]["status"] == "review"


def _handoff_evidence(*steps, reply):
    run = _run(_prompt("Fix"), _assistant(_call("Write", {"file_path": "src/a.py"}, output="ok")),
               *steps, _assistant(text=reply))
    return analyze_session_tasks(run)["tasks"][0]["evidence"]


@pytest.mark.parametrize("reply", [
    "Done.\nBlocked: none",
    "Done.\n**Blocked:** None.",
    "完成。\n受阻：无",
    "完成。\n受阻：无。\n下一步：\n- 无。",
    "Done.\nNext steps:\n- None",
    "Done.\n**Next steps:**\n1. n/a",
    "Done.\nBlocked: none\nNext steps:\n- None",
    "Done.\nNext steps:\n- None\nRemaining work: nothing",
])
def test_explicit_no_blocker_or_no_next_step_records_no_followup(reply):
    evidence = _handoff_evidence(reply=reply)
    assert evidence["followup"] == []
    assert evidence["advisory"]["status"] == "none"


@pytest.mark.parametrize("reply,status", [
    ("Blocked: none\nNext: run `pytest tests/test_x.py -q`", "candidate"),
    ("Next steps:\n- None\n- Run `pytest tests/test_x.py -q`", "review"),
    ("Blocked: waiting for release approval.", "blocked"),
    ("Blocked: None of the fixtures load.", "blocked"),
])
def test_explicit_none_statements_keep_real_followup_and_blockers(reply, status):
    evidence = _handoff_evidence(reply=reply)
    assert evidence["advisory"]["status"] == status
    if status == "candidate":
        assert [row["command"] for row in evidence["followup"]] == ["pytest tests/test_x.py -q"]


@pytest.mark.parametrize("todo,status", [
    ({"content": "Blocked: none", "status": "pending"}, "review"),
    ({"content": "Publish the package", "status": "blocked"}, "blocked"),
])
def test_open_plan_items_use_the_same_explicit_blocker_rule(todo, status):
    evidence = _handoff_evidence(_assistant(_call("TodoWrite", {"todos": [todo]}, output="ok")), reply="Done.")
    assert evidence["advisory"]["status"] == status


def test_breakdown_reports_raw_overlaps_and_never_turns_total_only_into_fresh_input():
    run = _run(
        _prompt("Fix tests"),
        _assistant(tokens=100),
        {"role": "assistant", "tokens": {"total": 100, "input": 90, "cache_read": 80,
                                            "cache_write": 0, "output": 10, "reasoning": 0}},
    )
    report = analyze_session_tasks(run)
    breakdown = report["tasks"][0]["usage_breakdown"]
    assert breakdown["input"]["tokens"] == 90
    assert breakdown["cached_input"]["tokens"] == 80
    assert breakdown["fresh_input"]["tokens"] == 10
    assert breakdown["fresh_input"]["basis"] == "derived"
    assert breakdown["fresh_input"]["derived"] == 1 and breakdown["fresh_input"]["missing"] == 1
    assert breakdown["unclassified"]["tokens"] == 100
    assert breakdown["components_additive"] is False
    assert report["usage"]["tokens"] == 200


def test_breakdown_does_not_turn_a_dropped_cache_write_counter_into_a_complete_split():
    run = _run(_prompt("Fix tests"), {"role": "assistant", "tokens": {
        "total": 100, "input": 90, "cache_read": 80, "cache_write": 50, "output": 10, "reasoning": 0}})
    breakdown = analyze_session_tasks(run)["tasks"][0]["usage_breakdown"]
    assert breakdown["cache_write"]["tokens"] == 50
    assert breakdown["fresh_input"]["tokens"] is None
    assert breakdown["unclassified"]["tokens"] == 100
    assert breakdown["components_additive"] is False


def test_missing_components_are_null_and_do_not_gain_reported_zeros_on_reload():
    run = _run(_prompt("Inspect"), _assistant(tokens=0))
    report = analyze_session_tasks(run)
    breakdown = report["tasks"][0]["usage_breakdown"]
    assert breakdown["input"]["tokens"] is None
    assert breakdown["cached_input"]["tokens"] is None
    assert breakdown["fresh_input"]["tokens"] is None
    assert breakdown["unclassified"]["tokens"] == 0
    assert analyze_session_tasks(Trajectory.from_dict(run.to_dict())) == report


def test_file_test_links_are_recorded_associations_not_revision_claims():
    run = _run(
        _prompt("Fix the cache"),
        _assistant(_call("Write", {"file_path": "src/cache.py"}, output="written")),
        _assistant(_call("Write", {"file_path": "tests/test_cache.py"}, output="denied", code=1)),
        _assistant(_call("Bash", {"command": "cd /repo && python -m pytest -k hit tests/test_cache.py --junitxml report.xml -q"},
                         output="2 passed in 0.1s")),
        _assistant(_call("Write", {"file_path": "src/later.py"}, output="written")),
    )
    evidence = analyze_session_tasks(run)["tasks"][0]["evidence"]
    test = evidence["tests"][0]
    assert test["test_targets"] == ["tests/test_cache.py"]
    assert [item["path"] for item in test["preceding_writes"]] == ["src/cache.py", "tests/test_cache.py"]
    assert test["preceding_writes"][1]["recorded_outcome"] == "failed"
    assert test["revision_status"] == "not_recorded"
    files = {row["path"]: row for row in evidence["files"]}
    assert files["src/cache.py"]["related_tests"][0]["relation"] == "later_recorded_task_test"
    assert files["tests/test_cache.py"]["related_tests"][0]["relation"] == "named_test_target"
    assert files["src/later.py"]["related_tests"] == []


def test_missing_child_ownership_keeps_its_evidence_outside_all_tasks():
    run = _run(
        _prompt("Review the cache", session_id="root"),
        _assistant(_call("Write", {"file_path": "src/orphan.py"}, output="ok"),
                   session_id="orphan", parent_session_id="root", is_sub_agent=True),
    )
    report = analyze_session_tasks(run)
    assert report["unassigned_step_positions"] == [1]
    assert report["tasks"][0]["evidence"]["files"] == []
    assert report["unassigned_usage"]["tokens"] == 10


def test_each_task_projects_its_steps_once(monkeypatch):
    from agent_trajviz.awe import inspection
    from agent_trajviz.insight import task_evidence

    sizes = []
    original = inspection._projection

    def counting(run, steps, allowed):
        sizes.append(len(steps))
        return original(run, steps, allowed)

    # Both module bindings are spied, so a second projection on either path counts.
    monkeypatch.setattr(inspection, "_projection", counting)
    monkeypatch.setattr(task_evidence, "_projection", counting)
    run = _run(
        _prompt("Fix the module"),
        _assistant(_call("Write", {"file_path": "src/a.py"}, output="written")),
        _assistant(_call("Bash", {"command": "pytest tests/test_a.py -q"}, output="1 passed in 0.1s")),
        _prompt("Update docs"),
        _assistant(_call("Write", {"file_path": "docs.md"}, output="written")),
    )
    first, second = analyze_session_tasks(run)["tasks"]
    assert sizes == [3, 2]
    files = {row["path"]: row for row in first["evidence"]["files"]}
    assert files["src/a.py"]["succeeded"] == 1
    assert first["evidence"]["tests"][0]["test_targets"] == ["tests/test_a.py"]
    assert first["evidence"]["outcome"]["tests"]["status"] == "reported_passes"
    assert [row["path"] for row in second["evidence"]["files"]] == ["docs.md"]
