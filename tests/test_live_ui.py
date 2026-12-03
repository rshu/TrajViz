"""Manual local refresh adopts a changed snapshot exactly once."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
from threading import Event
from unittest.mock import patch

import gradio as gr
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight import insight
from agent_trajviz.insight.live_source import LiveSource
from agent_trajviz.insight.ui import live
from agent_trajviz.insight.ui.shared import is_latest_run, record_latest_run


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
    assert confirmed[1]["visible"] is True and is_skip(confirmed[3])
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


def test_invalid_or_superseded_adoption_cannot_become_a_successful_load(configured):
    app, _source, _path = configured
    req = request("live-superseded")
    staged = function(app, "refresh_live_source").fn(None, None, req)
    other = tv.Trajectory.from_steps([{"role": "user", "text_preview": "New upload"}])
    record_latest_run(req.session_hash, other)
    with pytest.raises(gr.Error, match="displayed trajectory changed"):
        adopt(app, staged[2], staged[3], other, req)
    assert is_latest_run(req.session_hash, other)
    adopted = function(app, "adopt_live_snapshot")
    loaded = function(app, "live_snapshot_loaded")
    dependency = next(item for item in app.config["dependencies"] if item["id"] == loaded._id)
    assert dependency["trigger_after"] == adopted._id
    assert dependency["trigger_only_on_success"] is True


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


def test_authored_statuses_are_bilingual_and_revision_counts_are_inert(configured):
    _app, source, _path = configured
    revision = source.refresh().revision
    rendered = live.status_html(live._STATUS["opened"], revision)
    assert 'role=\'status\'' in rendered and "2 steps" in rendered
    for message in {*live._STATUS.values(), live._EMPTY, live._OTHER, live._FAILED, live._SUPERSEDED}:
        assert translate(message, "zh-CN") != message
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
    ticket_id = refresh.outputs[-1]._id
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
