"""Full-snapshot Tasks/AWE citations navigate a real, session-scoped dashboard."""
from __future__ import annotations

import json
import os
import re
import socket
from types import SimpleNamespace
from unittest.mock import patch

from gradio_client import Client
import pytest

from agent_trajviz.library import SessionLibrary
from test_awe_trajectory_inspection import call
from test_cross_view_position_links import _positions
from test_library_ui import _open, _search, _workflow_state, make_sources
from test_tasks_workflow_http import _call, _load


@pytest.fixture(scope="module")
def cross_view_dashboard(tmp_path_factory):
    from agent_trajviz.insight import insight

    directory = tmp_path_factory.mktemp("cross-view-position")
    sources = make_sources(directory / "selected")
    document = json.loads(sources[0].read_text(encoding="utf-8"))
    for row in document["steps"]:
        row["index"] = 7  # Native labels cannot identify a unique Workflow row.
    document["steps"][-2]["tool_calls"] = [
        call("pytest tests/test_late.py", code=1, output="1 failed in 0.02s", identity="failed"),
    ]
    read = call("cat src/late.py", name="Read", identity="read")
    read["input"]["file_path"] = "src/late.py"
    document["steps"][-1]["tool_calls"] = [call("pytest tests/test_late.py", identity="passed"), read]
    sources[0].write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    db = directory / "catalog.sqlite"
    library = SessionLibrary(db, create=True)
    library.add_root(directory / "selected", index_text=True)
    assert library.refresh()["counts"]["ready"] == 2
    with patch.dict(os.environ, {"GRADIO_ANALYTICS_ENABLED": "False", "ANALYZE_API_KEY": "", "LABEL_API_KEY": ""}), patch.object(insight, "load_env_files"):
        app = insight.build_ui(library_path=str(db))
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True,
                   quiet=True, inbrowser=False, share=False)
        try:
            yield SimpleNamespace(app=app, sources=sources)
        finally:
            app.close()


def _navigate(app, client, state, position, request_id):
    return _call(app, client, "navigate", {
        "wf-navigation-request": json.dumps({
            "epoch": state["epoch"], "kind": "position", "value": position, "request_id": request_id,
        }),
    })


def _assert_unchanged(response):
    # Gradio releases wrap HTML updates in ``props`` while ordinary controls
    # return the same update at the top level. Neither form carries new data.
    assert all(isinstance(value, dict) and value.get("__type__") == "update"
               and "value" not in value and "value" not in value.get("props", {})
               for value in response.values()), response


@pytest.mark.parametrize("entrypoint", ["upload", "library"])
def test_tasks_and_awe_late_citations_open_exact_duplicate_index_row(cross_view_dashboard, entrypoint):
    setup = cross_view_dashboard
    client = Client(setup.app.local_url, verbose=False)
    opened = (_load(setup.app, client, setup.sources[0]) if entrypoint == "upload"
              else _open(setup.app, client, _search(setup.app, client, "LATE-HIT")))
    tasks = opened["session-tasks-report"]
    assert {2103, 2104} <= _positions(tasks)
    assert "21,030" in tasks and "src/late.py" in tasks
    inspected = _call(setup.app, client, "on_inspect_trajectory")
    report = inspected["awe-inspection-result"]
    assert {2103, 2104} <= _positions(report)
    assert "src/late.py" in report and "tests/test_late.py" in report
    assert "tvGotoWorkflowStep(" not in tasks + report
    state = _workflow_state(opened)
    for sequence, evidence in enumerate((tasks, report), start=1):
        destination = max(_positions(evidence))
        assert destination == 2104
        jumped = _navigate(setup.app, client, state, destination, sequence)
        assert _workflow_state(jumped)["selected_position"] == 2104
        assert "LATE-HIT" in jumped["wf-detail-panel"]
        assert "data-selected-position='2104'" in jumped["wf-detail-panel"]
        assert 0 < jumped["wf-window"].count("data-step-position=") <= 100
        assert "data-b64" not in json.dumps(jumped)


def test_cross_view_links_cannot_reuse_another_client_or_cleared_snapshot(cross_view_dashboard):
    setup = cross_view_dashboard
    first, second = Client(setup.app.local_url, verbose=False), Client(setup.app.local_url, verbose=False)
    first_opened = _load(setup.app, first, setup.sources[0])
    second_opened = _load(setup.app, second, setup.sources[1])
    first_state, second_state = _workflow_state(first_opened), _workflow_state(second_opened)
    assert first_state["epoch"] != second_state["epoch"]
    second_report = _call(setup.app, second, "on_inspect_trajectory")["awe-inspection-result"]
    assert 2104 not in _positions(second_report)
    wrong = _navigate(setup.app, second, first_state, 2104, 1)
    _assert_unchanged(wrong)
    correct = _navigate(setup.app, first, first_state, 2104, 1)
    assert _workflow_state(correct)["selected_position"] == 2104
    cleared = _load(setup.app, first, None)
    assert not _positions(cleared["session-tasks-report"])
    assert not _positions(_call(setup.app, first, "on_inspect_trajectory")["awe-inspection-result"])
    stale = _navigate(setup.app, first, first_state, 2104, 2)
    _assert_unchanged(stale)
    assert re.search("SECOND-ONLY", second_opened["session-tasks-report"])
