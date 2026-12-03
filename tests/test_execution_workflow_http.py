"""Execution inspection is bounded, lazy and isolated in served Workflow state."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import pytest
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.insight.ui import execution_panel, workflow_tab
from agent_trajviz.insight.ui.shared import SharedState, record_latest_run
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


def _run(count=205, marker="RECORDED"):
    return tv.Trajectory.from_steps([
        {"index": 7, "role": "user" if position == 0 else "assistant", "session_id": "main",
         "parts": [{"type": "text", "text": f"{marker}-{position}"}], "tokens": {"total": 10}}
        for position in range(count)
    ], format="opencode")


@pytest.fixture(scope="module")
def controls():
    with gr.Blocks() as app:
        shared = SharedState(*[gr.State(None) for _ in range(7)])
        refs = execution_panel.layout()
        navigation = gr.State(None)
        execution_panel.bind(refs, shared, navigation, [])
    functions = {fn.api_name: fn.fn for fn in app.fns.values() if fn.api_name}
    selected = next(fn.fn for fn in app.fns.values() if fn.fn.__name__ == "selected")
    try:
        yield SimpleNamespace(app=app, shared=shared, refs=refs, functions=functions, selected=selected)
    finally:
        app.close()


def _invoke(controls, name, run, *, navigation=None, state=None, follow=False, session=None):
    function = controls.selected if name == "selected" else controls.functions["execution_evidence_" + name]
    return function(run, navigation if navigation is not None else {"epoch": "current", "selected_position": 0},
                    state if state is not None else execution_panel.pack_load()["execution_navigation_state"],
                    follow, SimpleNamespace(session_hash=session))


def _server_state(app, client, api_name):
    function = next(fn for fn in app.fns.values() if fn.api_name == api_name)
    return [app.state_holder[client.session_hash][component._id]
            for component in function.inputs if isinstance(component, gr.State)]


def _http_inspect(app, client, *, name="execution_evidence_inspect", follow=False):
    del app
    result = client.predict(follow, api_name="/" + name)
    # gradio_client exposes the HTML; State and layout-only button updates are
    # private. No caller-supplied trajectory is transported into this callback.
    assert isinstance(result, str)
    return result


def test_layout_and_atomic_load_clear_without_eager_execution_index(controls):
    assert controls.refs.accordion.open is False
    with patch.object(execution_panel, "build_execution_outputs", side_effect=AssertionError("must be lazy")):
        packed = workflow_tab.pack_load(SimpleNamespace(run=_run(), steps=[]))
        cleared = execution_panel.pack_load()
    slots = execution_panel.load_slots(controls.refs)
    assert set(slots) == set(cleared)
    assert all(key.startswith("execution_") for key in slots)
    assert packed["execution_navigation_state"]["loaded"] is False
    assert packed["execution_focus_selected"] is False
    assert not packed["execution_previous_window"]["interactive"]
    assert not packed["execution_next_window"]["interactive"]
    assert "RECORDED" not in packed["execution_html"]


def test_focus_checkbox_triggers_only_on_user_input(controls):
    # Each load resets the box. That programmatic update must not build the
    # whole execution index while the panel may be collapsed. Gradio's
    # Checkbox fires select for a click, Space and Enter, and never for a
    # programmatic update; input misses Enter, and change also fires on loads.
    focus = controls.refs.focus_selected._id
    bound = [(fn.api_name, event) for fn in controls.app.fns.values()
             for target, event in fn.targets if target == focus]
    assert bound == [("execution_evidence_focus", "select")]


def test_explicit_inspection_pages_global_nodes_and_focuses_position_zero(controls):
    run = _run()
    first = _invoke(controls, "inspect", run)
    assert first[1]["loaded"] and first[1]["next_offset"] == 100
    assert first[1]["previous_offset"] is None
    assert 'href="#tv-position-0"' in first[0]
    second = _invoke(controls, "next", run, state=first[1])
    assert second[1]["offset"] == 100 and second[1]["previous_offset"] == 0
    assert second[1]["next_offset"] == 200
    last = _invoke(controls, "next", run, state=second[1])
    assert last[1]["offset"] == 200 and last[1]["next_offset"] is None
    assert 'href="#tv-position-204"' in last[0]
    back = _invoke(controls, "previous", run, state=last[1])
    assert back[1]["offset"] == 100
    focused = _invoke(controls, "focus", run, state=first[1], follow=True)
    assert focused[1]["focus_position"] == 0
    assert focused[1]["next_offset"] is focused[1]["previous_offset"] is None
    assert 'href="#tv-position-0"' in focused[0]


def test_follow_selection_uses_exact_source_position_and_leaves_global_mode_alone(controls):
    run = _run()
    first = _invoke(controls, "inspect", run)
    navigation = {"epoch": "current", "selected_position": 204}
    ignored = _invoke(controls, "selected", run, navigation=navigation, state=first[1])
    assert all(value == gr.skip() for value in ignored)
    followed = _invoke(controls, "selected", run, navigation=navigation, state=first[1], follow=True)
    assert followed[1]["focus_position"] == 204
    assert 'href="#tv-position-204"' in followed[0]
    repeated = _invoke(controls, "selected", run, navigation=navigation, state=followed[1], follow=True)
    assert all(value == gr.skip() for value in repeated)


def test_stale_epoch_or_replaced_run_cannot_restore_old_graph(controls):
    run = _run(5)
    first = _invoke(controls, "inspect", run)
    for name in ("previous", "next", "selected"):
        result = _invoke(controls, name, run, state=first[1],
                         navigation={"epoch": "replacement", "selected_position": 1}, follow=True)
        assert all(value == gr.skip() for value in result)
    record_latest_run("execution-test", run)
    original = execution_panel.build_execution_outputs
    def replace_during_render(*args, **kwargs):
        packed = original(*args, **kwargs)
        record_latest_run("execution-test", None)
        return packed
    with patch.object(execution_panel, "build_execution_outputs", side_effect=replace_during_render):
        result = _invoke(controls, "inspect", run, session="execution-test")
    assert all(value == gr.skip() for value in result)
    assert all(value == gr.skip() for value in _invoke(controls, "inspect", run, session="execution-test"))


@pytest.mark.parametrize("position", [None, True, 1.0, -1, 5, "0"])
def test_invalid_focus_never_substitutes_position_zero(controls, position):
    result = _invoke(controls, "focus", _run(5), follow=True,
                     navigation={"epoch": "current", "selected_position": position})
    assert result[1]["loaded"] is False and result[1]["focus_position"] is None
    assert 'href="#tv-position-0"' not in result[0]
    assert "Select a Workflow step" in result[0]


def test_failed_inspection_clears_old_evidence_and_returns_no_exception_prose(controls):
    first = _invoke(controls, "inspect", _run(5))
    with patch.object(execution_panel, "build_execution_outputs", side_effect=ValueError("PRIVATE-SOURCE-DETAIL")):
        result = _invoke(controls, "inspect", _run(5), state=first[1])
    assert "Execution evidence is unavailable" in result[0]
    assert "PRIVATE-SOURCE-DETAIL" not in result[0] and "<svg" not in result[0]
    assert result[1]["loaded"] is False
    assert not result[2]["interactive"] and not result[3]["interactive"]


def test_served_inspection_pages_and_exact_late_workflow_link(tasks_dashboard, tmp_path):
    run = _run(marker="HTTP")
    path = tmp_path / "portable.json"
    path.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, path)
    assert "<svg" not in loaded["execution-evidence-result"]
    initial = _http_inspect(tasks_dashboard, client)
    assert 'href="#tv-position-0"' in initial and "Critical path unavailable" in initial
    _http_inspect(tasks_dashboard, client, name="execution_evidence_next")
    last = _http_inspect(tasks_dashboard, client, name="execution_evidence_next")
    assert 'href="#tv-position-204"' in last
    server_run, navigation, execution = _server_state(tasks_dashboard, client, "execution_evidence_inspect")
    assert len(server_run.steps) == 205 and execution["offset"] == 200
    intent = {"epoch": navigation["epoch"], "kind": "position", "value": 204, "request_id": 1}
    navigated = _call(tasks_dashboard, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert "HTTP-204" in navigated["wf-detail-panel"]
    assert 'data-step-position="204"' in navigated["wf-window"]
    focused = _http_inspect(tasks_dashboard, client, name="execution_evidence_focus", follow=True)
    assert 'href="#tv-position-204"' in focused
    assert _server_state(tasks_dashboard, client, "execution_evidence_inspect")[2]["focus_position"] == 204


def test_served_two_clients_replace_clear_failure_and_language_are_isolated(tasks_dashboard, tmp_path):
    paths = []
    for count, marker in ((205, "FIRST"), (3, "SECOND")):
        path = tmp_path / (marker + ".json")
        path.write_text(json.dumps(_run(count, marker).to_dict()), encoding="utf-8")
        paths.append(path)
    first, second = (Client(tasks_dashboard.local_url, verbose=False) for _ in range(2))
    _load(tasks_dashboard, first, paths[0])
    original = _http_inspect(tasks_dashboard, first)
    _load(tasks_dashboard, second, paths[1])
    other = _http_inspect(tasks_dashboard, second)
    assert "205" in original and "3" in other
    assert _server_state(tasks_dashboard, first, "execution_evidence_inspect")[2]["loaded"]
    cleared = _load(tasks_dashboard, first, None)
    assert "<svg" not in cleared["execution-evidence-result"]
    assert not _server_state(tasks_dashboard, first, "execution_evidence_inspect")[2]["loaded"]
    assert _http_inspect(tasks_dashboard, second) == other
    # Runtime language changes update labels/DOM translations, not the source
    # graph or its exact coordinates. No second parse or model call is needed.
    changes = [fn for fn in tasks_dashboard.fns.values()
               if getattr(fn.fn, "__name__", "") == "change"
               and any(getattr(component, "elem_id", None) == "tv-language-selector" for component in fn.inputs)]
    assert len(changes) == 1
    state = tasks_dashboard.state_holder[second.session_hash]
    server_run = _server_state(tasks_dashboard, second, "execution_evidence_inspect")[0]
    before = server_run.view("execution_evidence").to_dict()
    for language in ("zh-CN", "en"):
        asyncio.run(tasks_dashboard.process_api(changes[0], [language], state=state,
                    request=gr.Request(session_hash=second.session_hash), session_hash=second.session_hash))
        assert _http_inspect(tasks_dashboard, second) == other
        assert server_run.view("execution_evidence").to_dict() == before
    replaced = _load(tasks_dashboard, first, paths[1])
    assert "<svg" not in replaced["execution-evidence-result"]
    assert _server_state(tasks_dashboard, first, "execution_evidence_inspect")[2]["loaded"] is False
    broken = tmp_path / "broken.json"
    broken.write_text("{not json", encoding="utf-8")
    failed = _load(tasks_dashboard, second, broken)
    assert "<svg" not in failed["execution-evidence-result"]
    assert not _server_state(tasks_dashboard, second, "execution_evidence_inspect")[2]["loaded"]
