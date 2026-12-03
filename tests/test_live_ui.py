"""Manual refresh and opt-in polling adopt a changed snapshot exactly once."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import asyncio
import contextlib
import html
import json
import logging
import re
from threading import Event
from unittest.mock import patch

import gradio as gr
from gradio.context import LocalContext
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight import insight
from agent_trajviz.insight.assistant import build_analysis_brief_from_session
from agent_trajviz.insight.issues import collect_overview_issues
from agent_trajviz.insight.live_source import LiveSource
from agent_trajviz.insight.session import session_from_run
from agent_trajviz.insight.ui import live
from agent_trajviz.insight.ui.shared import is_latest_run, record_latest_run

WAITING = "Tool calls still waiting for a result at the end of this snapshot: {count}."
# The waiting note goes on to say how the cards count those calls, as the log grades them.
WAITING_UNRECORDED = WAITING + (" Until their results arrive, the Tool Success and Issues cards count them "
                                "as calls with no recorded outcome.")
WAITING_FAILED = WAITING + " Until their results arrive, the Tool Success and Issues cards count them as failed."
WAITING_MIXED = WAITING + (" Until their results arrive, the Tool Success and Issues cards count {failed} of them "
                           "as failed and the others as calls with no recorded outcome.")
UNRECOVERED = ("The last failed tool call has no successful tool call in a later step of this snapshot, "
               "so no recovery is recorded yet and Issues may report that the agent did not recover.")
#: Loaders that grade a call with no recorded result as failed rather than unknown.
GRADED_AS_FAILED = frozenset({"codex", "dsh"})


def records(text="First reply"):
    return [
        {"type": "session_meta", "payload": {"id": "controlled-live", "cwd": "/controlled"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
            {"type": "input_text", "text": "Inspect this session"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": [
            {"type": "output_text", "text": text}]}},
    ]


def write(path, text="First reply"):
    path.write_text("".join(json.dumps(row) + "\n" for row in records(text)))


def function(app, name):
    return next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == name)


@pytest.fixture
def configured(tmp_path):
    path = tmp_path / "source.jsonl"
    write(path)
    source = LiveSource(path)
    with patch.object(insight, "load_env_files"):
        app = insight.build_ui(live_source=source)
    try:
        yield app, source, path
    finally:
        app.close()


def request(name):
    record_latest_run(name, None)
    return gr.Request(session_hash=name)


def adopt(app, state, ticket, base, req):
    callback = function(app, "adopt_live_snapshot")
    result = callback.fn(state, ticket, base, False, req)
    return result, result[callback.inputs[2]]


def is_skip(value):
    return value == gr.skip()


def test_first_refresh_is_staged_then_adopted_with_full_load_and_new_epoch(configured):
    app, _source, _path = configured
    req = request("live-first")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    assert "Snapshot ready" in staged[0]
    assert is_latest_run(req.session_hash, None)
    result, run = adopt(app, staged[2], staged[3], None, req)
    assert len(run.steps) == 2
    assert is_latest_run(req.session_hash, run)
    keys = {getattr(component, "elem_id", None): value for component, value in result.items()}
    assert "data-wf-navigation" in keys["wf-detail-store"]
    assert "First reply" in keys["session-tasks-report"]
    assert "Snapshot loaded" in keys["live-source-status"]
    assert staged[2].revision.run is run and staged[2].pending is None


def test_no_change_and_pending_tail_do_not_emit_ticket_or_reset_snapshot(configured):
    app, _source, path = configured
    req = request("live-unchanged")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    _result, run = adopt(app, first[2], first[3], None, req)
    unchanged = refresh(run, first[2], req)
    assert "No new complete records" in unchanged[0] and is_skip(unchanged[3])
    assert unchanged[2].revision.run is run
    with path.open("ab") as handle:
        handle.write(b'{"type":"response_item","payload":')
    pending = refresh(run, first[2], req)
    assert "still being written" in pending[0] and is_skip(pending[3])
    assert is_latest_run(req.session_hash, run)
    assert pending[2].revision.run is run


def test_append_and_replacement_confirmation_have_separate_explicit_gestures(configured):
    app, _source, path = configured
    req = request("live-replacement")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    _result, run = adopt(app, first[2], first[3], None, req)
    with path.open("a") as handle:
        handle.write(json.dumps({"type": "response_item", "payload": {"type": "message", "role": "user",
            "content": [{"type": "input_text", "text": "New task"}]}}) + "\n")
    appended = refresh(run, first[2], req)
    appended_result, updated = adopt(app, appended[2], appended[3], run, req)
    assert updated is not run and len(updated.steps) == 3
    assert any("Snapshot updated" in value for value in appended_result.values() if isinstance(value, str))
    write(path, "Replacement reply")
    confirmed = refresh(updated, appended[2], req)
    assert "Accept the replacement" in confirmed[0]
    assert confirmed[1]["interactive"] is True and is_skip(confirmed[3])
    assert is_latest_run(req.session_hash, updated)
    accepted = function(app, "accept_live_replacement").fn(updated, appended[2], req)
    _result, replacement = adopt(app, accepted[2], accepted[3], updated, req)
    assert replacement is not updated and "Replacement reply" in str(replacement.steps)


def test_reopening_same_live_revision_after_an_upload_has_new_run_identity(configured):
    app, _source, _path = configured
    req = request("live-reopen")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    _result, run = adopt(app, first[2], first[3], None, req)
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Other upload"}])
    record_latest_run(req.session_hash, other)
    reopened = refresh(other, first[2], req)
    _result, shown = adopt(app, reopened[2], reopened[3], other, req)
    assert shown is not run and shown is not other
    assert shown.steps == run.steps


def test_opening_a_bundle_marks_the_live_panel_as_another_trajectory(configured, tmp_path, monkeypatch):
    app, _source, live_path = configured
    opened = function(app, "open_verified_analysis_bundle")
    hooks = {fn._id: fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "live_other_source_loaded"}
    after_open = [item for item in app.config["dependencies"]
                  if item["id"] in hooks and item["trigger_after"] == opened._id]
    assert [item["trigger_only_on_success"] for item in after_open] == [True]
    req = request("live-bundle")
    first = function(app, "refresh_live_source").fn(None, None, req)
    _result, live_run = adopt(app, first[2], first[3], None, req)
    with live_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(records("Another live reply")[-1]) + "\n")
    pending = function(app, "refresh_live_source").fn(live_run, first[2], req)
    assert pending[2].pending is not None
    # The bundle panel only opens uploads that are inside Gradio's upload folder.
    monkeypatch.setenv("GRADIO_TEMP_DIR", str(tmp_path))
    bundle = tmp_path / "other-recording.zip"
    bundle.write_bytes(tv.prepare_analysis_bundle(tv.Trajectory.from_steps(
        [{"role": "user", "text_preview": "Bundled recording"}])).to_zip_bytes())
    app.upload_file_set.add(str(bundle))
    token = LocalContext.blocks.set(app)
    try:
        staged = function(app, "inspect_bundle_upload").fn(str(bundle), live_run, req)
        bundle_state = app.state_holder[req.session_hash][opened.inputs[5]._id]
        shown = opened.fn(str(bundle), staged[3], live_run, False, "en", bundle_state, req)[opened.inputs[2]]
    finally:
        LocalContext.blocks.reset(token)
    assert shown is not live_run and is_latest_run(req.session_hash, shown)
    status, accept, timer, automatic = hooks[after_open[0]["id"]].fn(shown, first[2], req)
    assert status == live.status_html(live._OTHER) and accept["interactive"] is False
    assert timer["active"] is False and automatic["interactive"] is False
    assert first[2].pending is None and first[2].revision.run is live_run
    with pytest.raises(gr.Error):
        adopt(app, pending[2], pending[3], shown, req)
    assert is_latest_run(req.session_hash, shown)


def test_invalid_or_superseded_adoption_cannot_become_a_successful_load(configured):
    app, _source, _path = configured
    req = request("live-superseded")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "New upload"}])
    record_latest_run(req.session_hash, other)
    with pytest.raises(gr.Error, match="displayed trajectory changed") as superseded:
        adopt(app, staged[2], staged[3], other, req)
    assert superseded.value.visible is True
    assert is_latest_run(req.session_hash, other)
    adopted = function(app, "adopt_live_snapshot")
    loaded = function(app, "live_snapshot_loaded")
    dependency = next(item for item in app.config["dependencies"] if item["id"] == loaded._id)
    [(trigger, event)] = dependency["targets"]
    assert event == "change" and dependency["trigger_after"] is None
    # The load hooks follow a state that only a committed adoption writes.
    writers = [fn for fn in app.fns.values() if trigger in {block._id for block in fn.outputs}]
    assert writers == [adopted]


def test_second_refresh_quietly_supersedes_the_first_adoption(configured):
    app, _source, _path = configured
    req = request("live-double-refresh")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    second = refresh(None, first[2], req)
    assert "Snapshot ready" in second[0] and second[3] != first[3]
    # No error: an error would leave the browser's deferred newer adoption unrun.
    assert is_skip(function(app, "adopt_live_snapshot").fn(first[2], first[3], None, False, req))
    assert is_latest_run(req.session_hash, None)
    _result, run = adopt(app, second[2], second[3], None, req)
    assert len(run.steps) == 2 and is_latest_run(req.session_hash, run)


def test_refresh_during_adoption_quietly_supersedes_it(configured):
    app, _source, _path = configured
    req = request("live-refresh-while-adopting")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    newer = []
    original = live.pack_load_outputs

    def refresh_while_packing(*args, **kwargs):
        newer.append(refresh(None, first[2], req))
        return original(*args, **kwargs)

    with patch.object(live, "pack_load_outputs", refresh_while_packing):
        assert is_skip(function(app, "adopt_live_snapshot").fn(first[2], first[3], None, False, req))
    assert is_latest_run(req.session_hash, None)
    _result, run = adopt(app, newer[0][2], newer[0][3], None, req)
    assert is_latest_run(req.session_hash, run)


def test_superseded_adoption_completes_without_running_load_hooks(configured):
    app, _source, _path = configured
    req = request("live-superseded-hooks")
    state = app.state_holder[req.session_hash]
    refresh, adoption = function(app, "refresh_live_source"), function(app, "adopt_live_snapshot")
    loaded = function(app, "live_snapshot_loaded")
    dependency = next(item for item in app.config["dependencies"] if item["id"] == loaded._id)
    [(committed_id, _event)] = dependency["targets"]
    ticket_id = adoption.inputs[1]._id

    def call(fn):
        return asyncio.run(app.process_api(fn, [None] * len(fn.inputs), state=state,
                          request=req, session_hash=req.session_hash))

    call(refresh)
    first_ticket = state[ticket_id]
    call(refresh)
    second_ticket = state[ticket_id]
    # The first adoption read its ticket before the newer refresh replaced it.
    state[ticket_id] = first_ticket
    superseded = call(adoption)
    assert superseded["changed_state_ids"] == []
    assert state[adoption.inputs[2]._id] is None and is_latest_run(req.session_hash, None)
    state[ticket_id] = second_ticket
    adopted = call(adoption)
    assert committed_id in adopted["changed_state_ids"]
    run = state[adoption.inputs[2]._id]
    assert run is not None and is_latest_run(req.session_hash, run)


def test_adoption_displaced_by_another_load_still_reports_it(configured):
    app, _source, _path = configured
    req = request("live-displaced")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Uploaded meanwhile"}])
    record_latest_run(req.session_hash, other)
    status, *_controls = function(app, "live_other_source_loaded").fn(other, staged[2], req)
    assert "Another trajectory is displayed" in status
    with pytest.raises(gr.Error, match="displayed trajectory changed") as superseded:
        adopt(app, staged[2], staged[3], other, req)
    assert superseded.value.visible is True
    assert is_latest_run(req.session_hash, other)


def test_failed_adoption_logs_its_cause_under_fixed_text(configured, caplog):
    app, _source, path = configured
    req = request("live-failed-log")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    failure = RuntimeError(str(path) + " <script>")
    # Whatever the browser is shown, the server log keeps the cause.
    with (patch.object(live, "pack_load_outputs", side_effect=failure),
          caplog.at_level(logging.ERROR, logger=live.__name__), contextlib.suppress(gr.Error)):
        function(app, "adopt_live_snapshot").fn(staged[2], staged[3], None, False, req)
    records = [record for record in caplog.records if record.name == live.__name__]
    assert len(records) == 1 and records[0].levelno == logging.ERROR
    assert records[0].exc_info is not None and records[0].exc_info[1] is failure
    assert str(path) not in records[0].getMessage()


def test_failed_adoption_completes_without_running_load_hooks(configured):
    app, _source, _path = configured
    req = request("live-failed-hooks")
    state = app.state_holder[req.session_hash]
    refresh, adoption = function(app, "refresh_live_source"), function(app, "adopt_live_snapshot")
    loaded = function(app, "live_snapshot_loaded")
    [(committed_id, _event)] = next(item for item in app.config["dependencies"] if item["id"] == loaded._id)["targets"]
    status_index = next(index for index, block in enumerate(adoption.outputs)
                        if getattr(block, "elem_id", None) == "live-source-status")

    def call(fn):
        return asyncio.run(app.process_api(fn, [None] * len(fn.inputs), state=state,
                          request=req, session_hash=req.session_hash))

    call(refresh)
    # Raising would mark every dashboard panel with an error and strand an
    # adoption the browser deferred behind this one.
    with patch.object(live, "pack_load_outputs", side_effect=RuntimeError("analysis failed")):
        failed = call(adoption)
    assert committed_id not in failed["changed_state_ids"]
    assert shown(failed["data"][status_index]).startswith(live._FAILED)
    assert state[adoption.inputs[2]._id] is None and is_latest_run(req.session_hash, None)


def test_refresh_during_a_failed_adoption_quietly_supersedes_it(configured):
    app, _source, _path = configured
    req = request("live-refresh-while-failing")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    newer = []

    def refresh_then_fail(*args, **kwargs):
        newer.append(refresh(None, first[2], req))
        raise RuntimeError("analysis failed")

    with patch.object(live, "pack_load_outputs", refresh_then_fail):
        # The newer refresh reports its own status, and the browser runs its adoption next.
        assert is_skip(function(app, "adopt_live_snapshot").fn(first[2], first[3], None, False, req))
    assert "Snapshot ready" in newer[0][0]
    _result, run = adopt(app, newer[0][2], newer[0][3], None, req)
    assert len(run.steps) == 2 and is_latest_run(req.session_hash, run)


def test_failed_adoption_displaced_by_another_load_reports_the_displacement(configured):
    app, _source, _path = configured
    req = request("live-failed-displaced")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Uploaded meanwhile"}])

    def load_other_then_fail(*args, **kwargs):
        record_latest_run(req.session_hash, other)
        function(app, "live_other_source_loaded").fn(other, staged[2], req)
        raise RuntimeError("analysis failed")

    # As when its snapshot was ready: the other load's status stays on screen.
    with (patch.object(live, "pack_load_outputs", load_other_then_fail),
          pytest.raises(gr.Error, match="displayed trajectory changed")):
        function(app, "adopt_live_snapshot").fn(staged[2], staged[3], None, False, req)
    assert is_latest_run(req.session_hash, other)


def test_slow_refresh_cannot_overwrite_another_loaded_run(configured):
    app, source, _path = configured
    req = request("live-slow")
    started, released = Event(), Event()
    original = source.refresh

    def delayed(*args, **kwargs):
        started.set()
        assert released.wait(5)
        return original(*args, **kwargs)

    with patch.object(source, "refresh", delayed), ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(function(app, "refresh_live_source").fn, None, None, req)
        assert started.wait(5)
        other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Newer upload"}])
        record_latest_run(req.session_hash, other)
        released.set()
        assert all(is_skip(value) for value in future.result())
    assert is_latest_run(req.session_hash, other)


def test_two_browser_states_remain_independent_and_errors_are_fixed(configured):
    app, source, path = configured
    a, b = request("live-a"), request("live-b")
    refresh = function(app, "refresh_live_source").fn
    first, second = refresh(None, None, a), refresh(None, None, b)
    _result, run_a = adopt(app, first[2], first[3], None, a)
    _result, run_b = adopt(app, second[2], second[3], None, b)
    assert run_a is not run_b and first[2] is not second[2]
    with patch.object(source, "refresh", side_effect=RuntimeError(str(path) + " <script>")):
        failed = refresh(run_a, first[2], a)
    assert str(path) not in failed[0] and "<script>" not in failed[0]
    assert is_skip(failed[3]) and is_latest_run(b.session_hash, run_b)


def test_config_does_not_expose_paths_and_remote_ui_never_touches_capability(tmp_path):
    path = tmp_path / "operator-private-name.jsonl"
    source = LiveSource(path)
    with patch.object(insight, "load_env_files"), patch.object(source, "refresh", side_effect=AssertionError("no reads")):
        app = insight.build_ui(live_source=source)
        try:
            assert str(path) not in json.dumps(app.config, default=str)
            assert path.name not in json.dumps(app.config, default=str)
            assert all(isinstance(component, gr.State) for component in function(app, "refresh_live_source").inputs)
        finally:
            app.close()
        remote = insight.build_ui(live_source=source, allow_server_paths=False)
        try:
            assert not any(getattr(component, "elem_id", None) == "live-source-panel" for component in remote.blocks.values())
            assert not any("live_source" in getattr(fn.fn, "__name__", "") for fn in remote.fns.values())
        finally:
            remote.close()


def test_live_panel_states_that_only_the_selected_file_is_read(configured):
    app, _source, _path = configured
    descriptions = [block.value for block in app.blocks.values()
                    if isinstance(block, gr.Markdown) and "selected at launch" in str(block.value)]
    assert len(descriptions) == 1
    assert "Only that file is read" in descriptions[0]
    assert translate(descriptions[0], "zh-CN") != descriptions[0]


def test_authored_statuses_are_bilingual_and_revision_counts_are_inert(configured):
    _app, source, _path = configured
    revision = source.refresh().revision
    rendered = live.status_html(live._STATUS["opened"], revision)
    assert 'role=\'status\'' in rendered and "2 steps" in rendered
    for message in {*live._STATUS.values(), live._EMPTY, live._OTHER, live._FAILED, live._SUPERSEDED,
                    WAITING_UNRECORDED, WAITING_FAILED, WAITING_MIXED, UNRECOVERED,
                    live._AUTO_PAUSED, live._AUTO_RUNNING}:
        assert translate(message, "zh-CN") != message
    assert "3" in translate(WAITING_FAILED, "zh-CN", count=3)
    assert "3" in translate(WAITING_UNRECORDED, "zh-CN", count=3)
    assert all(count in translate(WAITING_MIXED, "zh-CN", count=3, failed=2) for count in "32")
    validate_catalog()


def test_real_gradio_state_change_fires_only_for_an_accepted_snapshot(configured):
    app, _source, path = configured
    req = request("live-state-bridge")
    state = app.state_holder[req.session_hash]
    refresh, adoption = function(app, "refresh_live_source"), function(app, "adopt_live_snapshot")

    def call(fn):
        return asyncio.run(app.process_api(fn, [None] * len(fn.inputs), state=state,
                          request=req, session_hash=req.session_hash))

    first = call(refresh)
    ticket_id = refresh.outputs[3]._id
    assert first["changed_state_ids"] == [ticket_id]
    call(adoption)
    run = state[adoption.inputs[2]._id]
    assert run is not None and is_latest_run(req.session_hash, run)
    original_ticket = state[ticket_id]
    unchanged = call(refresh)
    assert unchanged["changed_state_ids"] == []
    assert state[ticket_id] == original_ticket and state[adoption.inputs[2]._id] is run
    with path.open("ab") as handle:
        handle.write(b'{"type":')
    pending = call(refresh)
    assert pending["changed_state_ids"] == []
    assert "still being written" in pending["data"][0]
    assert state[adoption.inputs[2]._id] is run


def claude_row(role, content, second, *, mid=""):
    message = {"role": role, "content": content}
    if role == "assistant":
        message.update(id=mid or f"msg-{second}", model="claude-test", usage={"input_tokens": 10, "output_tokens": 5})
    return {"type": role, "sessionId": "live-claude", "uuid": f"uuid-{role}-{second}", "parentUuid": None,
            "timestamp": f"2026-01-01T00:00:{second:02d}Z", "cwd": "/workspace", "message": message}


def claude_call(call_id, second, name="Bash", *, mid=""):
    return claude_row("assistant", [{"type": "tool_use", "id": call_id, "name": name,
                                     "input": {"command": "pytest -q"}}], second, mid=mid)


def claude_result(call_id, second, *, error=False, content=None):
    return claude_row("user", [{"type": "tool_result", "tool_use_id": call_id,
                                "content": content or ("1 failed" if error else "1 passed"), "is_error": error}], second)


def codex_row(second, kind, payload):
    return {"type": kind, "timestamp": f"2026-01-01T00:00:{second:02d}Z", "payload": payload}


def codex_message(second, role, text):
    kind = "input_text" if role == "user" else "output_text"
    return codex_row(second, "response_item", {"type": "message", "role": role,
                                               "content": [{"type": kind, "text": text}]})


def codex_start():
    return [codex_row(0, "session_meta", {"id": "live-codex", "cwd": "/workspace", "model": "test-model"}),
            codex_message(1, "user", "Run the tests")]


def codex_call(call_id, second):
    return codex_row(second, "response_item", {"type": "function_call", "name": "shell", "call_id": call_id,
                                               "arguments": json.dumps({"command": ["pytest", "-q"]})})


def codex_output(call_id, second, exit_code):
    return codex_row(second, "response_item", {"type": "function_call_output", "call_id": call_id, "output": json.dumps(
        {"output": "1 failed" if exit_code else "1 passed", "metadata": {"exit_code": exit_code}})})


def pi_row(second, row_id, parent, message):
    row = {"type": "message", "id": row_id, "timestamp": f"2026-01-01T00:00:{second:02d}Z", "message": message}
    return row if parent is None else {**row, "parentId": parent}


def pi_text(second, row_id, parent, role, text):
    message = {"role": role, "content": [{"type": "text", "text": text}]}
    return pi_row(second, row_id, parent, {**message, "stopReason": "stop"} if role == "assistant" else message)


def pi_start():
    return [{"type": "session", "version": 3, "id": "live-pi", "cwd": "/workspace", "timestamp": "2026-01-01T00:00:00Z"},
            pi_text(1, "user-1", None, "user", "Run the tests")]


def pi_call(second, row_id, parent, call_id):
    return pi_row(second, row_id, parent, {"role": "assistant", "stopReason": "toolUse", "content": [
        {"type": "toolCall", "id": call_id, "name": "bash", "arguments": {"command": "pytest -q"}}]})


def pi_result(second, row_id, parent, call_id, *, error=False):
    return pi_row(second, row_id, parent, {"role": "toolResult", "toolCallId": call_id, "toolName": "bash",
                                           "content": [{"type": "text", "text": "1 failed" if error else "1 passed"}],
                                           "isError": error})


def cursor_row(kind, **fields):
    return {"type": kind, "session_id": "live-cursor", **fields}


def cursor_start():
    return [cursor_row("system", subtype="init", cwd="/workspace", model="test-model"),
            cursor_row("user", message={"role": "user", "content": [{"type": "text", "text": "Run the tests"}]})]


def cursor_text(text, model, stamp):
    return cursor_row("assistant", model_call_id=model, timestamp_ms=stamp,
                      message={"role": "assistant", "content": [{"type": "text", "text": text}]})


def cursor_tool(call_id, model, stamp, *, exit_code=None):
    payload = {"args": {"command": "pytest -q"}}
    wrapper = {"shellToolCall": payload, "toolCallId": call_id, "startedAtMs": stamp}
    if exit_code is not None:
        payload["result"] = {"success": {"exitCode": exit_code, "stdout": "1 failed" if exit_code else "1 passed"}}
        wrapper["completedAtMs"] = stamp + 100
    return cursor_row("tool_call", subtype="started" if exit_code is None else "completed", call_id=call_id,
                      model_call_id=model, timestamp_ms=stamp if exit_code is None else stamp + 100, tool_call=wrapper)


DSH_START = 1_787_623_647_000


def dsh_row(kind, seq, data):
    return {"type": kind, "seq": seq, "time": DSH_START + 100 * seq, "data": data}


def dsh_assistant(seq, content, message_id):
    return dsh_row("assistant/message", seq, {"turn": 1, "step": 1, "usage": {"inputTokens": 100, "outputTokens": 20},
                                              "message": {"role": "assistant", "id": message_id, "content": content,
                                                          "source": {"kind": "model", "provider": "test-provider",
                                                                     "model": "test-model"}}})


def dsh_text(seq, role, text, message_id):
    if role == "assistant":
        return dsh_assistant(seq, [{"type": "text", "text": text}], message_id)
    return dsh_row("user/message", seq, {"content": [{"type": "text", "text": text}], "source": {"kind": "user"},
                                         "role": "user", "id": message_id})


def dsh_start():
    return [{"type": "session", "version": 0, "id": "live-dsh", "createdAt": DSH_START, "cwd": "/workspace",
             "delegationDepth": 0, "agentPreset": "standard"}, dsh_text(1, "user", "Run the tests", "u1")]


def dsh_call(seq, call_id, message_id):
    arguments = json.dumps({"command": "pytest -q"})
    return [dsh_assistant(seq, [{"type": "tool-call", "id": call_id, "name": "bash", "arguments": arguments}], message_id),
            dsh_row("tool/call", seq + 1, {"turn": 1, "step": 1, "callId": call_id, "name": "bash", "arguments": arguments})]


def dsh_result(seq, call_id, *, error=False):
    message = {"role": "user", "id": f"result-{call_id}", "source": {"kind": "tool", "callId": call_id},
               "content": [{"type": "tool-result", "toolCallId": call_id, "isError": error,
                            "content": [{"type": "text", "text": "1 failed" if error else "1 passed"}]}]}
    return dsh_row("tool/result", seq, {"turn": 1, "step": 1, "message": message,
                                        **({"error": {"name": "ToolError", "code": "ERR"}} if error else {})})


def save(path, rows, mode="w"):
    with path.open(mode, encoding="utf-8") as handle:
        handle.write("".join(json.dumps(row) + "\n" for row in rows))


def shown(status):
    """Visible status text, without markup or localization attributes."""
    return html.unescape(re.sub(r"<[^>]*>", "", status))


def status_of(result):
    return next(value for component, value in result.items()
                if getattr(component, "elem_id", None) == "live-source-status")


def observe(source, previous=None):
    observed = source.refresh(previous)
    assert observed.status in {"opened", "appended"}, observed.status
    return observed.revision, shown(live.status_html(live._STATUS[observed.status], observed.revision))


def reports_no_recovery(run):
    """Whether Issues says the agent did not recover after an error cluster."""
    return any(issue.why == "No recovery path found after this error cluster."
               for issue in collect_overview_issues(session_from_run(run)))


RUNNING = {
    "claude_code": [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2)],
    "codex": [*codex_start(), codex_call("call-1", 2)],
    "pi": [*pi_start(), pi_call(2, "assistant-1", "user-1", "call-1")],
    "cursor": [*cursor_start(), cursor_text("I will run the tests.", "model-1", 1100),
               cursor_tool("sh-1", "model-1", 1200)],
    "dsh": [*dsh_start(), *dsh_call(2, "call-1", "a1")],
}


@pytest.mark.parametrize("native_format", sorted(RUNNING))
def test_snapshot_ending_with_a_running_call_names_it_as_waiting(tmp_path, native_format):
    path = tmp_path / "session.jsonl"
    save(path, RUNNING[native_format])
    revision, status = observe(LiveSource(path))
    assert revision.run.format == native_format
    # The note says how the cards on screen count the running call.
    tool_success = next(verdict for verdict in session_from_run(revision.run).verdicts
                        if verdict["metric"] == "Tool Success")
    if native_format in GRADED_AS_FAILED:
        assert WAITING_FAILED.format(count=1) in status
        assert tool_success["label"] == "0.0%" and reports_no_recovery(revision.run)
    else:
        assert WAITING_UNRECORDED.format(count=1) in status
        assert tool_success["label"] == "N/A" and not reports_no_recovery(revision.run)
    # Codex and DSH grade an unanswered call as an error; it is still not a recorded failure.
    assert UNRECOVERED not in status


def test_waiting_note_names_both_grades_when_running_calls_differ():
    # A log that grades one running call as failed and another as unknown.
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Run both checks"},
        {"role": "assistant", "tool_calls": [
            {"tool_name": "Bash", "tool_id": "drained", "status": "error", "metadata": {"_outcome_observed": False}},
            {"tool_name": "Read", "tool_id": "running", "status": "unknown"}]},
    ])
    notes = shown(" ".join(live._snapshot_notes(run)))
    assert WAITING_MIXED.format(count=2, failed=1) in notes and UNRECOVERED not in notes
    brief = live._live_brief("# Trajectory analysis brief\n", run)
    assert "\n- step 1 Bash: failed\n- step 1 Read: not recorded\n" in brief


ANSWERED = {
    "claude_code": [claude_result("bash-1", 3)],
    "codex": [codex_output("call-1", 3, 0)],
    "pi": [pi_result(3, "result-1", "assistant-1", "call-1")],
    "cursor": [cursor_tool("sh-1", "model-1", 1200, exit_code=0)],
    "dsh": [dsh_result(4, "call-1")],
}


def brief_of(app, result):
    """The analysis brief an adoption hands to Analyze and to follow-up questions."""
    return result[function(app, "on_analyze_trajectory").inputs[2]]


def direct_brief(path):
    return build_analysis_brief_from_session(session_from_run(tv.load(str(path))))


def adopt_source(app, name):
    req = request(name)
    first = function(app, "refresh_live_source").fn(None, None, req)
    result, run = adopt(app, first[2], first[3], None, req)
    return req, first[2], result, run


def adopt_appended(app, req, state, run, rows, path):
    save(path, rows, mode="a")
    appended = function(app, "refresh_live_source").fn(run, state, req)
    return adopt(app, appended[2], appended[3], run, req)


@pytest.mark.parametrize("native_format", sorted(RUNNING))
def test_adopted_brief_names_running_calls_until_their_results_land(configured, native_format):
    app, _source, path = configured
    save(path, RUNNING[native_format])
    req, state, result, run = adopt_source(app, f"live-brief-{native_format}")
    brief, direct = brief_of(app, result), direct_brief(path)
    # The sections of a direct import stay as they are; a final section says what is still running.
    assert brief.startswith(direct) and brief[len(direct):].lstrip("\n").startswith("## LIVE_SNAPSHOT\n")
    grade = "failed" if native_format in GRADED_AS_FAILED else "not recorded"
    assert "calls_waiting_for_result: 1." in brief and f"\n- step 1 Bash: {grade}\n" in brief
    assert "last_failure_without_later_success" not in brief
    result, _updated = adopt_appended(app, req, state, run, ANSWERED[native_format], path)
    assert brief_of(app, result) == direct_brief(path)


def test_adopted_brief_lists_a_bounded_number_of_running_calls(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Run every check", 1),
                *(claude_call(f"check-{number}", 2 + number, mid="msg-checks") for number in range(14))])
    _req, _state, result, _run = adopt_source(app, "live-brief-many-calls")
    brief = brief_of(app, result)
    assert WAITING_UNRECORDED.format(count=14) in shown(status_of(result))
    assert "calls_waiting_for_result: 14." in brief
    assert brief.splitlines().count("- step 1 Bash: not recorded") == 12 and brief.endswith("\n- … 2 more\n")


def test_adopted_brief_names_running_delegated_calls_with_their_agent(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Investigate the parser", 1), claude_call("spawn-a", 2, name="Agent"),
                claude_progress("spawn-a", "a", claude_call("child-1", 3))])
    _req, _state, result, _run = adopt_source(app, "live-brief-delegation")
    brief = brief_of(app, result)
    assert "calls_waiting_for_result: 2." in brief
    assert "\n- step 1 Agent: not recorded\n" in brief and "\n- step 2 Bash (sub-agent a): not recorded\n" in brief


def test_adopted_brief_names_a_failure_with_no_later_success_until_one_lands(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2),
                claude_result("bash-1", 3, error=True)])
    req, state, result, run = adopt_source(app, "live-brief-failure")
    brief = brief_of(app, result)
    assert UNRECOVERED in shown(status_of(result)) and reports_no_recovery(run)
    assert brief.startswith(direct_brief(path))
    assert "\nlast_failure_without_later_success: step 1 Bash." in brief
    assert "calls_waiting_for_result" not in brief
    result, _updated = adopt_appended(app, req, state, run, [claude_call("bash-2", 4), claude_result("bash-2", 5)],
                                      path)
    assert brief_of(app, result) == direct_brief(path)


def test_running_call_is_named_in_the_adopted_status_until_its_result_lands(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2)])
    req = request("live-running-call")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    result, run = adopt(app, first[2], first[3], None, req)
    assert WAITING.format(count=1) in shown(status_of(result))
    # A status-only refresh still describes the displayed snapshot.
    unchanged = shown(refresh(run, first[2], req)[0])
    assert "No new complete records" in unchanged and WAITING.format(count=1) in unchanged
    save(path, [claude_result("bash-1", 3)], mode="a")
    appended = refresh(run, first[2], req)
    result, updated = adopt(app, appended[2], appended[3], run, req)
    status = shown(status_of(result))
    assert "Snapshot updated" in status and "still waiting" not in status and UNRECOVERED not in status


def test_status_names_no_snapshot_notes_while_another_trajectory_is_displayed(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2)])
    req = request("live-notes-hidden")
    refresh = function(app, "refresh_live_source").fn
    first = refresh(None, None, req)
    result, _run = adopt(app, first[2], first[3], None, req)
    assert WAITING.format(count=1) in shown(status_of(result))
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Other upload"}])
    record_latest_run(req.session_hash, other)
    with path.open("ab") as handle:
        handle.write(b'{"type":"user","message":')
    pending = shown(refresh(other, first[2], req)[0])
    # The live revision is named, but its notes would read as describing the upload.
    assert "still being written" in pending and "Last accepted live revision 1" in pending
    assert "still waiting" not in pending


def test_ready_status_names_no_snapshot_notes_while_another_trajectory_is_displayed(configured):
    app, _source, path = configured
    save(path, [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2)])
    req, state, result, _run = adopt_source(app, "live-ready-notes-hidden")
    assert WAITING.format(count=1) in shown(status_of(result))
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Other upload"}])
    record_latest_run(req.session_hash, other)
    save(path, [claude_result("bash-1", 3)], mode="a")
    ready = shown(function(app, "refresh_live_source").fn(other, state, req)[0])
    # The staged snapshot is not shown yet, and the upload on screen is not the live revision.
    assert "Snapshot ready" in ready and "Last accepted live revision 1" in ready
    assert "still waiting" not in ready


@pytest.mark.parametrize("upload_shown", [False, True], ids=["snapshot-shown", "upload-shown"])
def test_failed_adoption_reports_the_kept_snapshot_in_the_status(configured, upload_shown):
    app, _source, path = configured
    save(path, [claude_row("user", "Run the tests", 1), claude_call("bash-1", 2)])
    req, state, _result, run = adopt_source(app, f"live-failed-status-{upload_shown}")
    if upload_shown:
        run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Other upload"}])
        record_latest_run(req.session_hash, run)
    save(path, [claude_result("bash-1", 3)], mode="a")
    refresh, adoption = function(app, "refresh_live_source").fn, function(app, "adopt_live_snapshot")
    staged = refresh(run, state, req)
    assert "Snapshot ready" in staged[0]
    with patch.object(live, "pack_load_outputs", side_effect=RuntimeError(str(path) + " <script>")):
        result = adoption.fn(state, staged[3], run, False, req)
    # A presentation failure pauses refresh and retains the trajectory on screen.
    live_state, status, accept, _committed, timer, automatic = adoption.outputs[-6:]
    assert set(result) == {live_state, status, accept, timer, automatic}
    assert result[accept]["interactive"] is False
    assert result[timer]["active"] is False and result[automatic]["interactive"] is False
    reported = shown(result[status])
    assert reported.startswith(live._FAILED) and "Last accepted live revision 1 · 2 steps." in reported
    assert str(path) not in reported and "<script>" not in reported
    # As in every status, notes describe the live revision only while it is on screen.
    assert (WAITING.format(count=1) in reported) is not upload_shown
    assert state.pending is None and is_latest_run(req.session_hash, run)
    # The next refresh stages the same records again.
    retried = refresh(run, state, req)
    assert "Snapshot ready" in retried[0]
    adopted, updated = adopt(app, retried[2], retried[3], run, req)
    assert "Snapshot updated" in shown(status_of(adopted)) and is_latest_run(req.session_hash, updated)


FAILURE_THEN_RETRY = {
    # Each refresh appends rows, then expects the waiting count and whether
    # the failed-call note is shown.
    "claude_code": [
        ([claude_row("user", "Run the tests", 1), claude_call("bash-1", 2), claude_result("bash-1", 3, error=True)],
         0, True),
        # The next response is partly written: its reasoning, then a retry that is still running.
        ([claude_row("assistant", [{"type": "thinking", "thinking": "Fix the import", "signature": "sig"}], 4,
                     mid="msg-retry")], 0, True),
        ([claude_call("bash-2", 5, mid="msg-retry")], 1, True),
        ([claude_result("bash-2", 6)], 0, False),
    ],
    "codex": [
        ([*codex_start(), codex_call("call-1", 2)], 1, False),
        ([codex_output("call-1", 3, 1)], 0, True),
        ([codex_row(4, "response_item", {"type": "reasoning", "summary": [
            {"type": "summary_text", "text": "Fix the import"}]})], 0, True),
        ([codex_call("call-2", 5)], 1, True),
        ([codex_output("call-2", 6, 0)], 0, False),
    ],
    "pi": [
        ([*pi_start(), pi_call(2, "assistant-1", "user-1", "call-1")], 1, False),
        ([pi_result(3, "result-1", "assistant-1", "call-1", error=True)], 0, True),
        ([pi_call(4, "assistant-2", "result-1", "call-2")], 1, True),
        ([pi_result(5, "result-2", "assistant-2", "call-2")], 0, False),
    ],
    "cursor": [
        ([*cursor_start(), cursor_text("I will run the tests.", "model-1", 1100),
          cursor_tool("sh-1", "model-1", 1200)], 1, False),
        ([cursor_tool("sh-1", "model-1", 1200, exit_code=1)], 0, True),
        ([cursor_tool("sh-2", "model-2", 1400)], 1, True),
        ([cursor_tool("sh-2", "model-2", 1400, exit_code=0)], 0, False),
    ],
    "dsh": [
        ([*dsh_start(), *dsh_call(2, "call-1", "a1")], 1, False),
        ([dsh_result(4, "call-1", error=True)], 0, True),
        (dsh_call(5, "call-2", "a2"), 1, True),
        ([dsh_result(7, "call-2")], 0, False),
    ],
}


@pytest.mark.parametrize("native_format", sorted(FAILURE_THEN_RETRY))
def test_failed_call_note_lasts_until_a_later_call_succeeds(tmp_path, native_format):
    path = tmp_path / "session.jsonl"
    source, revision = LiveSource(path), None
    for rows, waiting, unrecovered in FAILURE_THEN_RETRY[native_format]:
        save(path, rows, mode="a")
        revision, status = observe(source, revision)
        assert revision.run.format == native_format
        assert (WAITING.format(count=waiting) in status) if waiting else "still waiting" not in status
        assert (UNRECOVERED in status) is unrecovered


@pytest.mark.parametrize("failed_first", [True, False])
def test_failed_call_note_ignores_the_order_of_calls_within_one_step(tmp_path, failed_first):
    path = tmp_path / "session.jsonl"
    calls = [("bad", True), ("good", False)] if failed_first else [("good", False), ("bad", True)]
    save(path, [claude_row("user", "Run both checks", 1),
                *(claude_call(call_id, 2 + offset, mid="msg-both") for offset, (call_id, _error) in enumerate(calls)),
                *(claude_result(call_id, 4 + offset, error=error) for offset, (call_id, error) in enumerate(calls))])
    source = LiveSource(path)
    revision, status = observe(source)
    assert [call["tool_id"] for call in revision.run.steps[-1]["tool_calls"]] == [call_id for call_id, _ in calls]
    # As in Issues, a success in the failure's own step is no recovery from it.
    assert reports_no_recovery(revision.run) and UNRECOVERED in status
    save(path, [claude_call("retry", 6), claude_result("retry", 7)], mode="a")
    revision, status = observe(source, revision)
    assert not reports_no_recovery(revision.run) and UNRECOVERED not in status


def test_running_delegation_counts_the_parent_call_while_child_records_arrive(tmp_path):
    path = tmp_path / "session-1.jsonl"
    child = claude_call("child-1", 3)
    child.update(agentId="a", isSidechain=True, uuid="child-uuid-3")
    save(path, [claude_row("user", "Investigate the parser", 1), claude_call("spawn-a", 2, name="Agent"),
                {"type": "progress", "sessionId": "live-claude", "parentToolUseID": "spawn-a",
                 "timestamp": "2026-01-01T00:00:03Z", "data": {"type": "agent_progress", "agentId": "a",
                                                               "message": child}}])
    revision, status = observe(LiveSource(path))
    # The snapshot ends with the child's step, while the parent's Agent call
    # and the child's own call both still await their results.
    assert revision.run.steps[-1]["agent"] == "a"
    assert WAITING.format(count=2) in status


def claude_progress(spawn_id, agent, row):
    row.update(agentId=agent, isSidechain=True, uuid=f"{agent}-{row['uuid']}")
    return {"type": "progress", "sessionId": "live-claude", "parentToolUseID": spawn_id, "timestamp": row["timestamp"],
            "data": {"type": "agent_progress", "agentId": agent, "message": row}}


def test_sub_agent_calls_stop_waiting_once_the_call_that_spawned_it_ends(tmp_path):
    path = tmp_path / "session-1.jsonl"
    source, revision = LiveSource(path), None
    for rows, waiting in [
        # The main agent starts a, which starts b; each call awaits its result.
        ([claude_row("user", "Investigate the parser", 1), claude_call("spawn-a", 2, name="Agent"),
          claude_progress("spawn-a", "a", claude_call("spawn-b", 3, name="Agent")),
          claude_progress("spawn-b", "b", claude_call("child-1", 4))], 3),
        # The first Agent call is interrupted; the calls under it never get results.
        ([claude_result("spawn-a", 5, error=True, content="[Request interrupted by user for tool use]")], 0),
        ([claude_row("user", "List the files instead", 6), claude_call("ls-1", 7), claude_result("ls-1", 8)], 0),
    ]:
        save(path, rows, mode="a")
        revision, status = observe(source, revision)
        assert (WAITING.format(count=waiting) in status) if waiting else "still waiting" not in status
    assert [step["agent"] for step in revision.run.steps if step["tool_calls"]] == ["", "a", "b", ""]
    assert UNRECOVERED not in status


def test_sub_agent_log_opened_on_its_own_still_names_its_running_call(tmp_path):
    path = tmp_path / "session.jsonl"
    meta = codex_row(0, "session_meta", {"id": "live-child", "cwd": "/workspace", "model": "test-model",
                                         "parent_thread_id": "live-parent", "agent_path": "worker"})
    save(path, [meta, codex_message(1, "user", "Run the tests"), codex_call("call-1", 2)])
    revision, status = observe(LiveSource(path))
    # The call that spawned this agent is in another file, so it may still run.
    assert revision.run.steps[-1]["is_sub_agent"] is True
    assert WAITING.format(count=1) in status


PASSED_OVER = {
    # Each refresh appends rows after an unanswered call: the agent moves on,
    # then writes another step.
    "claude_code": [[claude_row("user", "Run the tests", 1), claude_call("bash-1", 2),
                     claude_row("user", "Skip that and summarize", 3)],
                    [claude_row("assistant", [{"type": "text", "text": "Summary"}], 4)]],
    # Codex attaches an unanswered call to its final message, whenever it was made.
    "codex": [[*codex_start(), codex_call("call-1", 2), codex_message(3, "user", "Skip that and summarize")],
              [codex_message(4, "assistant", "Summary")]],
    "pi": [[*pi_start(), pi_call(2, "assistant-1", "user-1", "call-1"),
            pi_text(3, "user-2", "assistant-1", "user", "Skip that and summarize")],
           [pi_text(4, "assistant-2", "user-2", "assistant", "Summary")]],
    "cursor": [[*cursor_start(), cursor_text("I will run the tests.", "model-1", 1100),
                cursor_tool("sh-1", "model-1", 1200), cursor_text("Skipping the tests.", "model-2", 1300)],
               [cursor_text("Summary", "model-3", 1400)]],
    "dsh": [[*dsh_start(), *dsh_call(2, "call-1", "a1"), dsh_text(4, "user", "Skip that and summarize", "u2")],
            [dsh_text(5, "assistant", "Summary", "a2")]],
}


@pytest.mark.parametrize("native_format", sorted(PASSED_OVER))
def test_unanswered_call_followed_by_later_steps_is_not_called_waiting(tmp_path, native_format):
    path = tmp_path / "session.jsonl"
    source, revision = LiveSource(path), None
    for rows in PASSED_OVER[native_format]:
        save(path, rows, mode="a")
        revision, status = observe(source, revision)
        assert revision.run.format == native_format
        assert "still waiting" not in status and UNRECOVERED not in status


def test_automatic_checks_are_explicit_rate_limited_and_browser_local(configured, monkeypatch):
    app, source, path = configured
    moment = [0.]
    monkeypatch.setattr(live, "monotonic", lambda: moment[0])
    refresh = function(app, "refresh_live_source").fn
    configure = function(app, "set_live_auto_refresh").fn
    poll = function(app, "poll_live_source").fn
    a, b = request("auto-local-a"), request("auto-local-b")
    timer = function(app, "poll_live_source").outputs[4]
    assert isinstance(timer, gr.Timer) and timer.active is False and timer.value == live.AUTO_REFRESH_SECONDS
    with patch.object(source, "refresh", wraps=source.refresh) as checked:
        assert all(is_skip(value) for value in poll(None, None, a))
        assert checked.call_count == 0
        first = refresh(None, None, a)
        second = refresh(None, None, b)
        result, run_a = adopt(app, first[2], first[3], None, a)
        _other, run_b = adopt(app, second[2], second[3], None, b)
        assert result[function(app, "set_live_auto_refresh").inputs[0]]["interactive"] is True
        state_a, state_b = first[2], second[2]
        status, timer_update, checkbox_update = configure(True, run_a, state_a, a)
        assert "checks about every 10 seconds" in status
        assert timer_update["active"] is True and checkbox_update["value"] is True
        moment[0] = live._MIN_CHECK_SECONDS - 0.01
        assert all(is_skip(value) for value in poll(run_a, state_a, a))
        moment[0] = live.AUTO_REFRESH_SECONDS
        assert all(is_skip(value) for value in poll(run_b, state_b, b))
        unchanged = poll(run_a, state_a, a)
        assert "No new complete records" in unchanged[0] and is_skip(unchanged[3])
        assert all(is_skip(value) for value in poll(run_a, state_a, a))
        assert checked.call_count == 3
        with path.open("ab") as handle:
            handle.write(b'{"type":"response_item","payload":')
        moment[0] += live.AUTO_REFRESH_SECONDS
        pending = poll(run_a, state_a, a)
        assert "still being written" in pending[0] and "checks about every 10 seconds" in pending[0]
        assert all(is_skip(pending[index]) for index in (3, 4, 5)) and state_a.automatic
        assert is_latest_run(a.session_hash, run_a) and is_latest_run(b.session_hash, run_b)


def test_poll_pauses_on_invalid_record_and_waits_for_manual_recovery(configured, monkeypatch):
    app, source, path = configured
    moment = [0.]
    monkeypatch.setattr(live, "monotonic", lambda: moment[0])
    refresh = function(app, "refresh_live_source").fn
    toggle = function(app, "set_live_auto_refresh").fn
    poll = function(app, "poll_live_source").fn
    req = request("auto-invalid")
    first = refresh(None, None, req)
    _, run = adopt(app, first[2], first[3], None, req)
    state = first[2]
    toggle(True, run, state, req)
    original = path.read_bytes()
    with path.open("ab") as handle:
        handle.write(b'invalid recorded line\n')
    moment[0] += live.AUTO_REFRESH_SECONDS
    invalid = poll(run, state, req)
    assert "invalid complete record" in invalid[0] and "Auto-refresh is paused." in invalid[0]
    assert invalid[4]["active"] is False and invalid[5]["interactive"] is False and is_skip(invalid[3])
    assert is_latest_run(req.session_hash, run)
    assert toggle(True, run, state, req)[1]["active"] is False
    path.write_bytes(original)
    moment[0] += live.AUTO_REFRESH_SECONDS
    with patch.object(source, "refresh", side_effect=AssertionError("timer stayed paused")):
        assert all(is_skip(value) for value in poll(run, state, req))
    recovered = refresh(run, state, req)
    assert is_skip(recovered[3]) and recovered[5]["interactive"] and recovered[4]["active"] is False
    assert toggle(True, run, state, req)[1]["active"] is True


def test_pause_discards_inflight_poll_and_prevents_parallel_source_reads(configured, monkeypatch):
    app, source, path = configured
    moment = [0.]
    monkeypatch.setattr(live, "monotonic", lambda: moment[0])
    refresh = function(app, "refresh_live_source").fn
    toggle = function(app, "set_live_auto_refresh").fn
    poll = function(app, "poll_live_source").fn
    a, b = request("auto-pause-inflight"), request("auto-parallel")
    first, second = refresh(None, None, a), refresh(None, None, b)
    _, run_a = adopt(app, first[2], first[3], None, a)
    _, run_b = adopt(app, second[2], second[3], None, b)
    state_a, state_b = first[2], second[2]
    toggle(True, run_a, state_a, a)
    toggle(True, run_b, state_b, b)
    with path.open("a") as handle:
        handle.write(json.dumps(records("Deferred reply")[-1]) + "\n")
    moment[0] += live.AUTO_REFRESH_SECONDS
    started, released = Event(), Event()
    original = source.refresh

    def delayed(*args, **kwargs):
        started.set()
        assert released.wait(5)
        return original(*args, **kwargs)

    with patch.object(source, "refresh", delayed), ThreadPoolExecutor(max_workers=1) as executor:
        inflight = executor.submit(poll, run_a, state_a, a)
        try:
            assert started.wait(5)
            assert all(is_skip(value) for value in poll(run_b, state_b, b))
            assert toggle(False, run_a, state_a, a)[1]["active"] is False
            assert toggle(True, run_a, state_a, a)[1]["active"] is True
        finally:
            released.set()
        assert all(is_skip(value) for value in inflight.result())
    assert is_latest_run(a.session_hash, run_a) and is_latest_run(b.session_hash, run_b)
    assert state_a.pending is None
    published = poll(run_b, state_b, b)
    assert not is_skip(published[3]) and state_b.pending.automatic
    assert toggle(False, run_b, state_b, b)[1]["active"] is False
    with pytest.raises(gr.Error, match="displayed trajectory changed"):
        adopt(app, state_b, published[3], run_b, b)
    assert is_latest_run(b.session_hash, run_b)


def test_newly_recorded_upload_cannot_be_overwritten_during_final_live_adopt(configured, monkeypatch):
    app, _source, _path = configured
    req = request("live-final-adopt-race")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    replacement = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Concurrent upload"}])
    compare_and_record = live.record_latest_run_if_current

    def concurrently_loaded(session, expected, run):
        record_latest_run(session, replacement)
        return compare_and_record(session, expected, run)

    monkeypatch.setattr(live, "record_latest_run_if_current", concurrently_loaded)
    with pytest.raises(gr.Error, match="displayed trajectory changed"):
        adopt(app, staged[2], staged[3], None, req)
    assert is_latest_run(req.session_hash, replacement)
