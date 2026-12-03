"""Current Codex code-mode outcomes survive native public loading."""
from __future__ import annotations

import json

import pytest

import agent_trajviz as tv


def _block(text):
    return {"type": "input_text", "text": text}


def _result(code, output="quiet"):
    return _block(json.dumps({"chunk_id": "test", "exit_code": code, "output": output}))


def _settled(**entry):
    status = "fulfilled" if "value" in entry else "rejected"
    return _block(json.dumps({"status": status, **entry}))


_RS_HEADER = "Exit code: {code}\nWall time: 0.4 seconds\nOutput:\n"


@pytest.mark.parametrize(("output", "expected"), [
    ([_block("Script completed\nOutput:\n"), _result(7)], "error"),
    ([_block("Error: warning text"), _result(0)], "success"),
    ([_result(0), _result(9)], "error"),
    ([_result(-9)], "error"),
    ([_result(0, '{"exit_code": 8, "error": "fixture"}')], "success"),
    ([_block("Script failed\nError executing code: unavailable")], "error"),
    ([_block("Script failed\nError executing code: boom"), _result(0)], "error"),
    ("failed to spawn code-mode host /scratch/host: No such file or directory (os error 2)", "error"),
    ([_block("All checks passed: Found 0 errors, error-free.")], "success"),
    ([_block("x" * 300 + "\nProcess exited with code 10")], "error"),
    ([_block("Process exited with code 0\nProcess exited with code 2")], "error"),
    ([_block(json.dumps({"metadata": {"exit_code": 0}, "output": "Error: fixture"}))], "success"),
    ([_block(json.dumps({"metadata": {"exit_code": 2}, "output": "quiet"}))], "error"),
    ("Process exited with code 0\nOutput:\nDocumentation example: Process exited with code 1", "success"),
    ("Process exited with code 0\nFinal output:\nProcess exited with code 1\nError: quoted example", "success"),
    ("Process exited with code 0\r\nOutput:\r\nScript failed\r\nError executing code: quoted example", "success"),
    ("Output:\nProcess exited with code 1\nError: quoted example", "success"),
    ("Process exited with code 2\nFinal output:\nProcess exited with code 0", "error"),
    ([_block("Process exited with code 0\nOutput:\nError executing code: quoted example")], "success"),
    ([_block("Error: quoted example") | {"isError": False}], "success"),
    ([{"type": "input_image", "text": "Error: not a text result"}], "success"),
    ([{"type": "text", "text": "quiet", "isError": True}], "error"),
    # codex-rs shell results record their exit in an "Exit code: N" header.
    (_RS_HEADER.format(code=1) + "Traceback (most recent call last):\n  File \"check.py\"\nValueError: fixture", "error"),
    (_RS_HEADER.format(code=1) + "1 failed", "error"),
    ("Exit code: -9\r\nWall time: 0.4 seconds\r\nTotal output lines: 2\r\nOutput:\r\nKilled", "error"),
    ([_block(_RS_HEADER.format(code=2))], "error"),
    (_RS_HEADER.format(code=0) + "Error: quoted example", "success"),
    (_RS_HEADER.format(code=0) + "Exit code: 1\nTraceback (most recent call last):", "success"),
    ("Output:\nExit code: 1", "success"),
    # Code-mode Promise.allSettled entries carry each result under value or reason.
    ([_settled(value={"exit_code": 1, "output": "1 failed"})], "error"),
    ([_block(json.dumps([{"status": "fulfilled", "value": {"exit_code": 0, "output": ""}},
                         {"status": "fulfilled", "value": {"exit_code": 2, "output": ""}}]))], "error"),
    ([_settled(value={"metadata": {"exit_code": 3}, "output": "quiet"})], "error"),
    ([_settled(value="Process exited with code 1\nOutput:\nfailed")], "error"),
    ([_settled(value=[_block("quiet") | {"isError": True}])], "error"),
    ([_settled(reason="spawn failed")], "error"),
    ([_block(json.dumps([{"status": "fulfilled", "value": {"exit_code": 0}}, {"status": "rejected", "reason": {}}]))],
     "error"),
    ([_settled(value={"exit_code": 0, "output": "Error: quoted example"})], "success"),
    ([_settled(value={"exit_code": 0, "output": "Process exited with code 1"})], "success"),
    ([_block(json.dumps({"status": "rejected", "detail": "x", "id": 1}))], "success"),
])
def test_native_code_mode_outcomes(tmp_path, output, expected):
    events = [
        {"type": "session_meta", "payload": {"id": "test", "cli_version": "0.164.0"}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "exec",
            "call_id": "cmd", "input": 'text(await tools.exec_command({cmd: "test-command"}));'}},
        {"type": "response_item", "payload": {"type": "custom_tool_call_output", "call_id": "cmd", "output": output}},
        {"type": "event_msg", "payload": {"type": "task_complete"}},
    ]
    source = tmp_path / "rollout.jsonl"
    source.write_text("\n".join(json.dumps(event) for event in events))
    run = tv.load(source)
    calls = [call for step in run.steps for call in step["tool_calls"]]
    assert len(calls) == 1
    assert calls[0]["status"] == expected
    assert sum(step["error_count"] for step in run.steps) == (expected == "error")
    if isinstance(output, list):
        assert calls[0]["output"] == output
    assert tv.Trajectory.from_dict(run.to_dict(include_raw=True)).metrics == run.metrics


@pytest.mark.parametrize("output", [
    "Output:\nProcess exited with code 1",
    "Final output:\nProcess exited with code 1",
    "Output:\nExit code: 1",
    json.dumps({"status": "rejected", "detail": "x", "id": 1}),
    json.dumps({"output": "Process exited with code 1", "metadata": {}}),
    json.dumps({"output": "Process exited with code 1", "metadata": {"exit_code": None}}),
])
def test_stdout_exit_quotes_do_not_become_recorded_outcome_metadata(tmp_path, output):
    source = tmp_path / "quoted-result.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in [
        {"type": "session_meta", "payload": {"id": "quoted-result"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command",
         "call_id": "read-doc", "arguments": json.dumps({"cmd": "cat controlled.md"})}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "read-doc", "output": output}},
    ]))
    run = tv.load(source)
    call, = [call for step in run.steps for call in step["tool_calls"]]
    assert call["status"] == "success"
    assert call["metadata"]["field_evidence"]["tool_outcomes"]["status"] == "estimated"


def test_recorded_workdir_is_kept_as_tool_call_cwd(tmp_path):
    calls = [("exec_command", {"cmd": "pytest -q", "workdir": "/w/packages/a"}),
             ("shell", {"command": ["bash", "-lc", "pytest -q"], "workdir": "/w/packages/b"}),
             ("exec_command", {"cmd": "pytest -q"}),
             ("exec_command", {"cmd": "pytest -q", "workdir": ""}),
             ("exec_command", {"cmd": "pytest -q", "workdir": "/w/packages/c"})]
    rows = [{"type": "session_meta", "payload": {"id": "workdirs", "cwd": "/w"}}]
    for index, (name, arguments) in enumerate(calls):
        rows.append({"type": "response_item", "payload": {"type": "function_call", "name": name,
                     "call_id": f"call-{index}", "arguments": json.dumps(arguments)}})
        if index < len(calls) - 1:  # The last call is interrupted before its output.
            rows.append({"type": "response_item", "payload": {"type": "function_call_output",
                         "call_id": f"call-{index}", "output": "Process exited with code 0\nOutput:\n"}})
    source = tmp_path / "workdirs.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    run = tv.load(source)
    for replay in (run, *(tv.Trajectory.from_dict(run.to_dict(include_raw=raw)) for raw in (True, False))):
        found = [call for step in replay.steps for call in step["tool_calls"]]
        assert [call["metadata"].get("cwd") for call in found] == [
            "/w/packages/a", "/w/packages/b", None, None, "/w/packages/c"]
        # The normalized input is unchanged; only the metadata gains the directory.
        assert [call["input"]["command"] for call in found] == ["pytest -q", "bash -lc 'pytest -q'"] + ["pytest -q"] * 3
        assert all(set(call["input"]) == {"command"} for call in found)
        assert found[-1]["status"] == "error"


@pytest.mark.parametrize(("output", "status", "basis"), [
    (_RS_HEADER.format(code=1) + "1 failed\n", "error", "codex.recorded_exit_code"),
    ("Exit code: 0\r\nWall time: 0.4 seconds\r\nOutput:\r\nError: quoted example", "success", "codex.recorded_exit_code"),
    ([_settled(value={"exit_code": 1, "output": "1 failed"})], "error", "codex.recorded_exit_or_error"),
    ([_settled(value={"exit_code": 0, "output": "Error: quoted example"})], "success", "codex.recorded_exit_or_error"),
    ([_settled(reason="spawn failed")], "error", "codex.recorded_exit_or_error"),
])
def test_recorded_header_and_settled_exits_are_derived_outcomes(tmp_path, output, status, basis):
    source = tmp_path / "recorded-exit.jsonl"
    source.write_text("\n".join(json.dumps(row) for row in [
        {"type": "session_meta", "payload": {"id": "recorded-exit"}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "call_id": "run-tests",
         "arguments": json.dumps({"command": ["bash", "-lc", "pytest -q"]})}},
        {"type": "response_item", "payload": {"type": "function_call_output", "call_id": "run-tests", "output": output}},
        {"type": "event_msg", "payload": {"type": "task_complete"}},
    ]), encoding="utf-8")
    run = tv.load(source)
    call, = [call for step in run.steps for call in step["tool_calls"]]
    assert call["status"] == status
    assert sum(step["error_count"] for step in run.steps) == (status == "error")
    outcome = call["metadata"]["field_evidence"]["tool_outcomes"]
    assert (outcome["status"], outcome["basis"]) == ("derived", basis)
