"""Exercise Tasks repository lineage over the dashboard's actual queue."""
from __future__ import annotations

from html import escape, unescape
import json
from pathlib import Path
import re

from gradio_client import Client
import httpx
import jsonschema

import agent_trajviz as tv
from test_tasks_workflow_http import _call, tasks_dashboard as tasks_dashboard

_CLAUDE = Path(__file__).parent / "fixtures" / "native_claude_code" / "astropy__astropy-13033.jsonl"
_RESULT = "repository-lineage-result"
_PREVIOUS = "repository-lineage-prev"
_NEXT = "repository-lineage-next"
_INSPECT = "repository-lineage-inspect"
_RECORDED = '<img src="x" onerror="invalid()"> 原文'


def _queued(dashboard, client, *, elem_id=None, api_name=None, upload=None):
    """Read layout outputs through the same queue events the browser sends."""
    with httpx.Client(base_url=dashboard.local_url, timeout=30) as http:
        config = http.get("/config").raise_for_status().json()
        components = {item["id"]: item for item in config["components"]}
        if elem_id is not None:
            target = next(item["id"] for item in components.values() if item["props"].get("elem_id") == elem_id)
            dependency = next(item for item in config["dependencies"] if [target, "click"] in item["targets"])
            assert all(components[index]["type"] == "state" for index in dependency["inputs"])
        else:
            dependency = next(item for item in config["dependencies"] if item["api_name"] == api_name)
            target = dependency["targets"][0][0]
        data = [components[index]["props"].get("value") for index in dependency["inputs"]]
        if upload is not None:
            with upload.open("rb") as source:
                posted = http.post("/gradio_api/upload", files={"files": (upload.name, source)}).raise_for_status()
            [uploaded] = posted.json()
            data[0] = {"path": uploaded, "orig_name": upload.name, "meta": {"_type": "gradio.FileData"}}
        assert dependency["queue"]
        joined = http.post("/gradio_api/queue/join", json={
            "fn_index": dependency["id"], "trigger_id": target, "session_hash": client.session_hash, "data": data,
        }).raise_for_status()
        event = joined.json()["event_id"]
        with http.stream("GET", "/gradio_api/queue/data", params={"session_hash": client.session_hash}) as stream:
            stream.raise_for_status()
            assert stream.headers["content-type"].startswith("text/event-stream")
            for line in stream.iter_lines():
                if not line.startswith("data: "):
                    continue
                message = json.loads(line.removeprefix("data: "))
                if message.get("event_id") == event and message["msg"] == "process_completed":
                    assert message["success"], message
                    return {
                        ident: value
                        for index, value in zip(dependency["outputs"], message["output"]["data"], strict=True)
                        if (ident := components[index]["props"].get("elem_id"))
                    }
    raise AssertionError("Button did not complete through the Gradio queue")


def _click(dashboard, client, elem_id):
    return _queued(dashboard, client, elem_id=elem_id)


def _load(dashboard, client, path):
    return _queued(dashboard, client, api_name="_do_load", upload=path)


def _skipped(value):
    return (isinstance(value, dict) and value.get("__type__") == "update"
            and set(value) <= {"__type__", "props"} and set(value.get("props", {})) <= {"__type__"})


def _rows(markup):
    return re.findall(r"<tr>(.*?)</tr>", markup.split("<tbody>", 1)[1], flags=re.DOTALL)


def _position(row, label):
    anchors = re.findall(r'<a href="#tv-position-(\d+)"[^>]*>(.*?)</a>', row, flags=re.DOTALL)
    positions = [int(position) for position, body in anchors if label in body]
    assert len(positions) == 1
    return positions[0]


def _epoch(loaded):
    [navigation] = re.findall(r"data-wf-navigation='([^']+)'", loaded["wf-detail-store"])
    return json.loads(unescape(navigation))["epoch"]


def _assert_link_epochs(markup, loaded):
    epochs = re.findall(r"""data-repository-lineage-epoch=["']([^"']+)["']""", markup)
    assert set(epochs) == {_epoch(loaded)}
    assert len(epochs) == markup.count('href="#tv-position-')


def _navigate(dashboard, client, loaded, position, request_id=1):
    intent = {"epoch": _epoch(loaded), "request_id": request_id, "kind": "position", "value": position}
    return _call(dashboard, client, "navigate", {"wf-navigation-request": json.dumps(intent)})


def _tool_step(name, identifier, arguments, *, position):
    return {"index": 7, "role": "assistant", "cwd": "/recorded-worktree", "text_preview": f"recorded step {position}",
            "tool_calls": [{"tool_name": name, "tool_id": identifier, "input": arguments,
                            "output": "Completed", "status": "completed"}]}


def _save_opencode(path):
    steps = [{"index": 7, "role": "user", "text_preview": "Record the first request."}]
    for index in range(31):
        if index == 25:
            steps.append({"index": 7, "role": "user", "text_preview": "Continue under a separate request."})
        steps.append(_tool_step("edit", f"edit-{index}", {
            "filePath": f"src/part-{index:02d}.py" if index else "src/<file>.py",
            "oldString": _RECORDED if index in {0, 25} else "from recording",
            "newString": f"Recorded replacement {index:02d}",
        }, position=len(steps)))
    patch = ("*** Begin Patch\n*** Update File: src/unused.py\n*** Move to: src/renamed.py\n@@\n"
             "-old\n+new\n*** End Patch\n")
    steps.append(_tool_step("apply_patch", "recorded-patch", {"patchText": patch}, position=len(steps)))
    run = tv.Trajectory.from_steps(steps, format="opencode")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")


def test_native_claude_lineage_links_to_exact_call_task_and_hunk(tasks_dashboard):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    run = tv.load(_CLAUDE)
    public_view = run.view("repository_lineage", limit=25).to_dict()
    jsonschema.Draft202012Validator(tv.view_schema("repository_lineage")).validate(public_view)
    assert public_view["availability"]["status"] == "partial"
    loaded = _load(app, client, _CLAUDE)
    assert loaded[_RESULT] == "" and loaded[_INSPECT]["interactive"]
    first = _click(app, client, _INSPECT)
    assert not first[_PREVIOUS]["interactive"] and not first[_NEXT]["interactive"]
    markup = first[_RESULT]
    _assert_link_epochs(markup, loaded)
    assert "Showing observations 1–6 of 6." in markup
    assert "Complete recorded read" in markup and "Recorded file before edit" in markup
    assert "Starts at line 76 · 6 lines" in markup and "Starts at line 76 · 13 lines" in markup
    assert "The old range matches the recorded file before the edit." in markup
    rows = _rows(markup)
    assert len(rows) == 6
    for row, raw in zip(rows, public_view["data"]["rows"], strict=True):
        assert _position(row, "Call at position") == raw["source_ref"]["step_position"]
        assert _position(row, "Result at position") == raw["result_source_ref"]["step_position"]
        assert _position(row, "Task request at position") == raw["task"]["prompt_ref"]["step_position"] == 0
    first_hunk = public_view["data"]["rows"][2]["hunk"]
    for fragment in (first_hunk["old_text"], first_hunk["new_text"]):
        assert fragment.startswith("\n")
        assert f"<pre><code>{escape(fragment)}</code></pre>" in rows[2]
    edit_position = _position(rows[2], "Call at position")
    jumped = _navigate(app, client, loaded, edit_position)
    assert f'data-step-position="{edit_position}"' in jumped["wf-window"]
    assert "astropy/timeseries/core.py" in jumped["wf-detail-panel"]


def test_paged_lineage_escapes_text_and_resets_for_replacement_and_removal(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    path = tmp_path / "recorded-opencode.json"
    _save_opencode(path)
    primary, other = (Client(app.local_url, verbose=False) for _ in range(2))
    assert _skipped(_click(app, other, _INSPECT)[_RESULT])
    loaded = _load(app, primary, path)
    assert loaded[_RESULT] == ""
    first = _click(app, primary, _INSPECT)
    _assert_link_epochs(first[_RESULT], loaded)
    assert "Showing observations 1–25 of 33." in first[_RESULT]
    assert "src/&lt;file&gt;.py" in first[_RESULT] and _RECORDED not in first[_RESULT]
    assert '&lt;img src=&quot;x&quot; onerror=&quot;invalid()&quot;&gt; 原文' in first[_RESULT]
    assert len(_rows(first[_RESULT])) == 25
    assert not first[_PREVIOUS]["interactive"] and first[_NEXT]["interactive"]
    following = _click(app, primary, _NEXT)
    _assert_link_epochs(following[_RESULT], loaded)
    assert "Showing observations 26–33 of 33." in following[_RESULT]
    assert "Move in patch input" in following[_RESULT] and "src/renamed.py" in following[_RESULT]
    assert following[_PREVIOUS]["interactive"] and not following[_NEXT]["interactive"]
    rows = _rows(following[_RESULT])
    assert len(rows) == 8
    assert _position(rows[0], "Call at position") == 27
    task = _position(rows[0], "Task request at position")
    assert task == 26
    jumped = _navigate(app, primary, loaded, task)
    assert f'data-step-position="{task}"' in jumped["wf-window"]
    assert "Continue under a separate request." in jumped["wf-detail-panel"]
    assert _skipped(_click(app, primary, _NEXT)[_RESULT])
    assert _click(app, primary, _PREVIOUS)[_RESULT] == first[_RESULT]
    _load(app, other, path)
    assert _click(app, other, _INSPECT)[_RESULT]
    replaced = _load(app, primary, _CLAUDE)
    assert replaced[_RESULT] == "" and not replaced[_NEXT]["interactive"]
    assert _skipped(_click(app, primary, _NEXT)[_RESULT])
    current = _click(app, primary, _INSPECT)[_RESULT]
    assert "astropy/timeseries/core.py" in current and "src/part-" not in current
    _assert_link_epochs(current, replaced)
    assert _epoch(replaced) != _epoch(loaded)
    stale = _navigate(app, primary, loaded, task, request_id=2)
    assert _skipped(stale["wf-detail-panel"])
    assert "Showing observations 26–33 of 33." in _click(app, other, _NEXT)[_RESULT]
    cleared = _load(app, primary, None)
    assert cleared[_RESULT] == "" and not cleared[_INSPECT]["interactive"]
    assert _skipped(_click(app, primary, _INSPECT)[_RESULT])


def test_empty_and_invalid_recordings_clear_lineage(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    path = tmp_path / "empty-of-lineage.json"
    run = tv.Trajectory.from_steps([
        {"role": "user", "text_preview": "Answer without using tools."},
        {"role": "assistant", "text_preview": "A recorded answer."},
    ])
    path.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    _load(app, client, path)
    empty = _click(app, client, _INSPECT)
    assert "No recorded repository lineage is available." in empty[_RESULT]
    assert not empty[_PREVIOUS]["interactive"] and not empty[_NEXT]["interactive"]
    broken = tmp_path / "bad.json"
    broken.write_text("{bad json", encoding="utf-8")
    failed = _load(app, client, broken)
    assert failed[_RESULT] == "" and not failed[_INSPECT]["interactive"]
    assert _skipped(_click(app, client, _INSPECT)[_RESULT])
