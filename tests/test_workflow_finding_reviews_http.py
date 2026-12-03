"""Open, edit, archive and reopen workflow reviews using actual Gradio HTTP."""
from __future__ import annotations

import json
import re

from gradio_client import Client
import httpx

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard
from test_workflow_diagnostics_ui import _workflow

_RESULT = "workflow-observations-result"
_INSPECT = "workflow-observations-inspect"
_NEXT = "workflow-observations-next"
_PREVIOUS = "workflow-observations-previous"
_PREFIX = "workflow-finding-review-"
_PAYLOAD = _PREFIX + "payload"
_STATUS = _PREFIX + "status"
_EPOCH = _PREFIX + "epoch"
_REASON = '<img src="x" onerror="alert(1)"> 审核理由'
_REVIEWER = "Review alias <local>"


def _queue(app, client, target_id, *, event="click", values=None, path=None):
    values = dict(values or {})
    with httpx.Client(base_url=app.local_url, timeout=40) as http:
        config = http.get("/config").raise_for_status().json()
        elements = {item["id"]: item["props"] for item in config["components"]}
        target = next(key for key, props in elements.items() if props.get("elem_id") == target_id)
        dep = next(row for row in config["dependencies"] if [target, event] in row["targets"])
        if path is not None:
            with path.open("rb") as handle:
                response = http.post("/gradio_api/upload", files={"files": (path.name, handle)})
            [uploaded] = response.raise_for_status().json()
            values[target_id] = {"path": uploaded, "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}
        data = [values.get(elements[key].get("elem_id"), elements[key].get("value")) for key in dep["inputs"]]
        joined = http.post("/gradio_api/queue/join", json={
            "fn_index": dep["id"], "trigger_id": target, "session_hash": client.session_hash, "data": data,
        }).raise_for_status()
        ident = joined.json()["event_id"]
        with http.stream("GET", "/gradio_api/queue/data", params={"session_hash": client.session_hash}) as response:
            assert response.raise_for_status().headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                message = json.loads(line.removeprefix("data: "))
                if message.get("msg") == "process_completed" and message.get("event_id") == ident:
                    assert message["success"], message
                    return {
                        key: value for index, value in zip(dep["outputs"], message["output"]["data"], strict=True)
                        if (key := elements[index].get("elem_id"))
                    }
    raise AssertionError("No completed browser queue event")


def _draft(page, finding, *, decision="confirmed"):
    return {_EPOCH: page[_EPOCH], _PREFIX + "finding": finding, _PREFIX + "decision": decision,
            _PREFIX + "reason": _REASON, _PREFIX + "reviewer": _REVIEWER}


def _skipped(value):
    return isinstance(value, dict) and value.get("__type__") == "update" and "value" not in value


def _finding(page, index=0):
    return page[_PREFIX + "finding"]["choices"][index][1]


def test_save_reopen_reject_stale_and_preserve_paged_evidence(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    run = _workflow()
    portable = tmp_path / "review-source.json"
    portable.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    a, b = (Client(app.local_url, verbose=False) for _ in range(2))
    assert _load(app, a, portable)[_PAYLOAD] == ""
    _load(app, b, portable)
    first = _queue(app, a, _INSPECT)
    assert re.fullmatch(r"[a-f0-9]{32}", first[_EPOCH])
    assert "data-workflow-observations-epoch='" + first[_EPOCH] + "'" in first[_RESULT]
    assert "href='#tv-position-1'" in first[_RESULT]
    assert "Cause unavailable in the recording." in first[_RESULT]
    assert len(first[_PREFIX + "finding"]["choices"]) == 20
    ident = _finding(first)
    saved = _queue(app, a, _PREFIX + "save", values=_draft(first, ident))
    assert "Saved the local finding review." in saved[_STATUS]
    assert "Reviewer confirmed" in saved[_RESULT] and "Cause unavailable in the recording." in saved[_RESULT]
    assert "Review alias &lt;local&gt;" in saved[_RESULT] and "&lt;img" in saved[_RESULT]
    assert _REASON not in saved[_RESULT]
    assert saved[_PREFIX + "download"]["interactive"]
    selected = _queue(app, a, _PREFIX + "finding", event="input", values=_draft(first, ident))
    assert selected[_PREFIX + "reason"] == _REASON
    assert selected[_PREFIX + "decision"]["value"] == "confirmed"
    assert _skipped(selected[_PREFIX + "reviewer"])
    next_page = _queue(app, a, _NEXT)
    assert len(next_page[_PREFIX + "finding"]["choices"]) == 7
    unreachable = _queue(app, a, _PREFIX + "save", values=_draft(first, ident))
    assert "Review unavailable." in unreachable[_STATUS]
    late = _queue(app, a, _PREFIX + "save", values=_draft(next_page, _finding(next_page), decision="needs_context"))
    archive = tmp_path / "workflow-finding-reviews.json"
    archive.write_text(late[_PAYLOAD], encoding="utf-8")
    reviews = tv.read_workflow_finding_reviews_file(archive).to_dict()["reviews"]
    assert [item["decision"] for item in reviews] == ["confirmed", "needs_context"]
    assert [item["finding_id"] for item in reviews] == [ident, _finding(next_page)]
    assert late[_EPOCH] == next_page[_EPOCH]
    assert "Reviewer needs context" in late[_RESULT]
    assert "Reviewer confirmed" not in late[_RESULT]
    other = _queue(app, b, _INSPECT)
    assert other[_PAYLOAD] == "" and other[_EPOCH] != first[_EPOCH]
    assert _skipped(_queue(app, b, _PREFIX + "save", values=_draft(first, ident))[_RESULT])
    reopened = _queue(app, b, _PREFIX + "upload", event="upload", values={_EPOCH: other[_EPOCH]}, path=archive)
    assert "Opened local finding reviews." in reopened[_STATUS]
    assert "Reviewer confirmed" in reopened[_RESULT]
    assert json.loads(reopened[_PAYLOAD]) == json.loads(late[_PAYLOAD])
    reopened_review = _queue(app, b, _PREFIX + "finding", event="input", values=_draft(other, ident))
    assert reopened_review[_PREFIX + "reason"] == _REASON
    assert _skipped(reopened_review[_PREFIX + "reviewer"])
    mismatched = tmp_path / "wrong-version.json"
    broken = json.loads(late[_PAYLOAD])
    broken["reviews"][-1]["detector_version"] += 1
    mismatched.write_text(json.dumps(broken), encoding="utf-8")
    failed = _queue(app, b, _PREFIX + "upload", event="upload", values={_EPOCH: other[_EPOCH]}, path=mismatched)
    assert "Review unavailable." in failed[_STATUS]
    assert _queue(app, b, _NEXT)[_PAYLOAD] == reopened[_PAYLOAD]
    assert "Reviewer confirmed" in _queue(app, b, _PREVIOUS)[_RESULT]
    cleared = _load(app, a, portable)
    assert cleared[_PAYLOAD] == "" and cleared[_EPOCH] == ""
    reset = _queue(app, a, _INSPECT)
    assert reset[_EPOCH] != first[_EPOCH] and reset[_PAYLOAD] == ""
    assert _skipped(_queue(app, a, _PREFIX + "save", values=_draft(first, ident))[_RESULT])
    assert "Reviewer confirmed" not in _queue(app, a, _INSPECT)[_RESULT]
    assert "Reviewer confirmed" in _queue(app, b, _INSPECT)[_RESULT]
    assert translate("Reviewer confirmed", "zh-CN") == "审核者已确认"
    assert translate("Needs context", "zh-CN") == "需要更多背景"
