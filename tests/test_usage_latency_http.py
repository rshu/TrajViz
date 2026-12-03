"""The usage/latency ledger is lazy, paged and isolated in dashboard sessions."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
from gradio_client import Client
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.ui import usage_latency_panel
from agent_trajviz.insight.ui.shared import SharedState, record_latest_run
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


def _run(count=205, *, marker="USAGE"):
    return tv.Trajectory.from_steps([
        {"index": 7, "session_id": "main", "role": "user" if position % 70 == 0 else "assistant",
         "parts": [{"type": "text", "text": f"{marker}-{position}"}],
         "tokens": {"total": 0 if position % 70 == 0 else 10}}
        for position in range(count)
    ], format="opencode")


@pytest.fixture(scope="module")
def controls():
    with gr.Blocks() as app:
        shared = SharedState(*[gr.State(None) for _ in range(7)])
        refs = usage_latency_panel.layout()
        navigation = gr.State(None)
        usage_latency_panel.bind(refs, shared, navigation, [])
    functions = {fn.api_name: fn.fn for fn in app.fns.values() if fn.api_name}
    try:
        yield SimpleNamespace(app=app, refs=refs, functions=functions)
    finally:
        app.close()


def _invoke(controls, action, run, *, group="task", state=None, epoch="current", session=None):
    return controls.functions["usage_latency_" + action](run, {"epoch": epoch},
        state if state is not None else usage_latency_panel.pack_load()["usage_latency_navigation_state"],
        group, SimpleNamespace(session_hash=session))


def _server_state(app, client):
    fn = next(fn for fn in app.fns.values() if fn.api_name == "usage_latency_inspect")
    return [app.state_holder[client.session_hash][component._id]
            for component in fn.inputs if isinstance(component, gr.State)]


def _inspect(client, group="task", action="inspect"):
    value = client.predict(group, api_name="/usage_latency_" + action)
    assert isinstance(value, str)
    return value


def test_layout_and_pack_are_lazy_and_reset_every_namespaced_slot(controls):
    assert controls.refs.accordion.open is False
    with patch.object(usage_latency_panel, "build_usage_latency_outputs", side_effect=AssertionError("must be lazy")):
        packed = usage_latency_panel.pack_load(SimpleNamespace(run=_run()))
    assert set(packed) == set(usage_latency_panel.load_slots(controls.refs))
    assert all(key.startswith("usage_latency_") for key in packed)
    assert not packed["usage_latency_navigation_state"]["loaded"]
    assert packed["usage_latency_group_by"] == "task"
    assert not packed["usage_latency_previous_window"]["interactive"]
    assert not packed["usage_latency_next_window"]["interactive"]
    assert "USAGE-" not in packed["usage_latency_html"]


def test_grouping_is_on_demand_then_restarts_paging(controls):
    run = _run()
    cold = _invoke(controls, "group", run, group="operation")
    assert all(value == gr.skip() for value in cold)
    first = _invoke(controls, "inspect", run, group="operation")
    assert first[1]["group_by"] == "operation" and first[1]["next_offset"] == 100
    second = _invoke(controls, "next", run, group="operation", state=first[1])
    assert second[1]["offset"] == 100 and second[1]["previous_offset"] == 0
    previous = _invoke(controls, "previous", run, group="operation", state=second[1])
    assert previous[1]["offset"] == 0
    grouped = _invoke(controls, "group", run, group="task", state=second[1])
    assert grouped[1]["offset"] == 0 and grouped[1]["group_by"] == "task"
    assert grouped[1]["next_offset"] is None


def test_stale_epoch_group_and_replaced_run_cannot_restore_old_ledger(controls):
    run = _run()
    first = _invoke(controls, "inspect", run, group="operation")
    for action in ("previous", "next", "group"):
        stale = _invoke(controls, action, run, group="operation", state=first[1], epoch="replacement")
        assert all(value == gr.skip() for value in stale)
    wrong_group = _invoke(controls, "next", run, group="context", state=first[1])
    assert all(value == gr.skip() for value in wrong_group)
    record_latest_run("usage-panel-test", run)
    original = usage_latency_panel.build_usage_latency_outputs
    def replace_during_render(*args, **kwargs):
        packed = original(*args, **kwargs)
        record_latest_run("usage-panel-test", None)
        return packed
    with patch.object(usage_latency_panel, "build_usage_latency_outputs", side_effect=replace_during_render):
        replaced = _invoke(controls, "inspect", run, session="usage-panel-test")
    assert all(value == gr.skip() for value in replaced)
    assert all(value == gr.skip() for value in _invoke(controls, "inspect", run, session="usage-panel-test"))


@pytest.mark.parametrize("group", [None, True, 1, {}, [], "unsupported", '<img onerror="bad()">'])
def test_invalid_group_clears_evidence_without_echoing_source(controls, group):
    output = _invoke(controls, "inspect", _run(5), group=group)
    assert not output[1]["loaded"] and "Choose a supported usage grouping." in output[0]
    assert '<img onerror="bad()">' not in output[0]


def test_failure_clears_old_html_and_reports_only_safe_fixed_status(controls):
    first = _invoke(controls, "inspect", _run(5))
    with patch.object(usage_latency_panel, "build_usage_latency_outputs", side_effect=ValueError("PRIVATE-PATH")):
        failed = _invoke(controls, "inspect", _run(5), state=first[1])
    assert not failed[1]["loaded"]
    assert "Usage and latency are unavailable" in failed[0] and "PRIVATE-PATH" not in failed[0]
    assert not failed[2]["interactive"] and not failed[3]["interactive"]


def test_served_group_page_and_exact_late_workflow_jump(tasks_dashboard, tmp_path):
    run = _run()
    source = tmp_path / "ledger.json"
    source.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, source)
    assert "<table" not in loaded["usage-latency-result"]
    loaded_run = _server_state(tasks_dashboard, client)[0]
    assert "_usage_latency_index" not in loaded_run.__dict__
    first = _inspect(client)
    assert "Recorded usage" in first and "<table" in first
    index = loaded_run._usage_latency_index
    context = _inspect(client, "context", "group")
    assert "<table" in context and _server_state(tasks_dashboard, client)[2]["group_by"] == "context"
    assert loaded_run._usage_latency_index is index
    _inspect(client, "operation", "group")
    _inspect(client, "operation", "next")
    last = _inspect(client, "operation", "next")
    assert 'href="#tv-position-204"' in last
    server_run, navigation, state = _server_state(tasks_dashboard, client)
    assert len(server_run.steps) == 205 and state["offset"] == 200
    intent = {"epoch": navigation["epoch"], "kind": "position", "value": 204, "request_id": 1}
    moved = _call(tasks_dashboard, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert "USAGE-204" in moved["wf-detail-panel"]
    assert 'data-step-position="204"' in moved["wf-window"]
    assert 'data-usage-latency-epoch="' + navigation["epoch"] + '"' in last


def test_served_clients_languages_and_replacement_clear_are_isolated(tasks_dashboard, tmp_path):
    paths = []
    for count in (205, 5):
        source = tmp_path / f"ledger-{count}.json"
        source.write_text(json.dumps(_run(count).to_dict()), encoding="utf-8")
        paths.append(source)
    first, second = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    _load(tasks_dashboard, first, paths[0])
    _load(tasks_dashboard, second, paths[1])
    shown = _inspect(first)
    other = _inspect(second)
    run = _server_state(tasks_dashboard, first)[0]
    before = run.view("usage_latency").to_dict()
    changes = [fn for fn in tasks_dashboard.fns.values() if getattr(fn.fn, "__name__", "") == "change"
        and any(getattr(component, "elem_id", None) == "tv-language-selector" for component in fn.inputs)]
    assert len(changes) == 1
    for language in ("zh-CN", "en"):
        asyncio.run(tasks_dashboard.process_api(changes[0], [language],
            state=tasks_dashboard.state_holder[first.session_hash], request=gr.Request(session_hash=first.session_hash),
            session_hash=first.session_hash))
        assert _inspect(first) == shown
        assert run.view("usage_latency").to_dict() == before
    for source in (paths[1], None):
        reset = _load(tasks_dashboard, first, source)
        assert "<table" not in reset["usage-latency-result"]
        assert not _server_state(tasks_dashboard, first)[2]["loaded"]
        assert _inspect(second) == other
    invalid = tmp_path / "invalid.json"
    invalid.write_text("{not JSON", encoding="utf-8")
    failed = _load(tasks_dashboard, second, invalid)
    assert "<table" not in failed["usage-latency-result"]
    assert not _server_state(tasks_dashboard, second)[2]["loaded"]
