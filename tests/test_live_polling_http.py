"""Opt-in checks and changed live snapshot adoption over the served dashboard."""

from __future__ import annotations

import json
import socket
from unittest.mock import patch

import gradio as gr
from gradio_client import Client
import httpx

import agent_trajviz as tv
from agent_trajviz.insight.ui import live
from test_analysis_bundle_ui import _upload
from test_live_ui import configured as configured
from test_live_ui import function, records, write
from test_tasks_workflow_http import _key


def _outputs(callback, data):
    return {_key(component, i): value for i, (component, value) in enumerate(zip(callback.outputs, data, strict=True))}


def _queue_event(app, client, name, values=None):
    callback = function(app, name)
    values = values or {}
    inputs = [None if isinstance(component, gr.State) else values.get(_key(component, i), component.value)
              for i, component in enumerate(callback.inputs)]
    base = app.local_url.rstrip("/") + "/gradio_api/queue/"
    joined = httpx.post(base + "join", json={
        "data": inputs, "fn_index": callback._id, "session_hash": client.session_hash,
    }, timeout=30)
    joined.raise_for_status()
    event = joined.json()["event_id"]
    with httpx.stream("GET", base + "data", params={"session_hash": client.session_hash}, timeout=30) as response:
        response.raise_for_status()
        for line in response.iter_lines():
            if line.startswith("data: "):
                message = json.loads(line[6:])
                if message.get("event_id") == event and message.get("msg") == "process_completed":
                    assert message["success"], message.get("output")
                    return _outputs(callback, message["output"]["data"])
    raise AssertionError(f"The live callback did not complete: {name}")


def _set_automatic(app, client, enabled):
    callback = function(app, "set_live_auto_refresh")
    response = httpx.post(app.local_url.rstrip("/") + "/gradio_api/run/live-auto", json={
        "data": [enabled, None, None], "fn_index": callback._id, "session_hash": client.session_hash,
    }, timeout=30)
    response.raise_for_status()
    return _outputs(callback, response.json()["data"])


def _adopt(app, client):
    return _queue_event(app, client, "adopt_live_snapshot")


def _displayed_run(app, client):
    return app.state_holder[client.session_hash][function(app, "poll_live_source").inputs[0]._id]


def _is_skipped_html(value):
    return isinstance(value, dict) and value["__type__"] == "update" and "value" not in value


def test_served_opt_in_poll_pause_replacement_and_other_sources(configured, tmp_path, monkeypatch):
    app, source, path = configured
    moment = [0.]
    monkeypatch.setattr(live, "monotonic", lambda: moment[0])
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port = bound.getsockname()[1]
    app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
               inbrowser=False, share=False)
    a, b = [Client(app.local_url, verbose=False) for _ in range(2)]
    timer = function(app, "poll_live_source").outputs[4]
    staged = function(app, "poll_live_source").outputs[3]
    assert isinstance(timer, gr.Timer)
    timer_props = next(item["props"] for item in a.config["components"] if item["id"] == timer._id)
    assert timer_props["active"] is False
    checkbox = next(item for item in a.config["components"] if item["props"].get("elem_id") == "live-source-auto")
    assert checkbox["props"]["value"] is False and checkbox["props"]["interactive"] is False
    timer_key = _key(timer, 4)
    toggle_timer_key = _key(timer, 1)

    def advance():
        moment[0] += live.AUTO_REFRESH_SECONDS

    def poll(client):
        return _queue_event(app, client, "poll_live_source")

    with patch.object(source, "refresh", wraps=source.refresh) as checked:
        assert _is_skipped_html(poll(a)["live-source-status"])
        assert checked.call_count == 0
        for client in (a, b):
            _queue_event(app, client, "refresh_live_source")
            shown = _adopt(app, client)
            assert shown["live-source-auto"]["interactive"]
        assert _set_automatic(app, a, True)[toggle_timer_key]["active"] is True
        assert _is_skipped_html(poll(a)["live-source-status"])
        assert checked.call_count == 2
        advance()
        assert _is_skipped_html(poll(b)["live-source-status"])
        old_run = _displayed_run(app, a)
        old_ticket = app.state_holder[a.session_hash][staged._id]
        assert "No new complete records" in poll(a)["live-source-status"]
        assert app.state_holder[a.session_hash][staged._id] == old_ticket
        assert _displayed_run(app, a) is old_run and checked.call_count == 3

        suffix = json.dumps(records("Appended reply")[-1]).encode()
        with path.open("ab") as stream:
            stream.write(suffix[:20])
        advance()
        holding = poll(a)
        assert "still being written" in holding["live-source-status"]
        assert "checks about every 10 seconds" in holding["live-source-status"]
        assert _displayed_run(app, a) is old_run
        with path.open("ab") as stream:
            stream.write(suffix[20:] + b"\n")
        advance()
        assert "Snapshot ready" in poll(a)["live-source-status"]
        assert "Snapshot updated" in _adopt(app, a)["live-source-status"]
        updated = _displayed_run(app, a)
        assert updated is not old_run and "Appended reply" in str(updated.steps)
        assert "Appended reply" not in str(_displayed_run(app, b).steps)

        replacement = tmp_path / "next.jsonl"
        write(replacement, "Explicit replacement")
        replacement.replace(path)
        advance()
        replaced = poll(a)
        assert replaced[timer_key]["active"] is False
        assert replaced["live-source-auto"]["value"] is False
        assert replaced["live-source-accept"]["interactive"] is True
        assert "Accept the replacement" in replaced["live-source-status"]
        assert _displayed_run(app, a) is updated
        assert _set_automatic(app, a, True)[toggle_timer_key]["active"] is False
        _queue_event(app, a, "accept_live_replacement")
        restored = _adopt(app, a)
        assert "replacement source was loaded" in restored["live-source-status"]
        assert restored["live-source-auto"]["interactive"]
        assert "Explicit replacement" in str(_displayed_run(app, a).steps)

        imported = tv.Trajectory.from_steps([
            {"role": "user", "parts": [{"type": "text", "text": "Offline recording"}]},
        ], format="opencode")
        upload_path = tmp_path / "upload.json"
        upload_path.write_text(json.dumps(imported.to_dict()), encoding="utf-8")
        bundle_path = tmp_path / "bundle.zip"
        bundle_path.write_bytes(tv.prepare_analysis_bundle(imported).to_zip_bytes())

        for callback_name in ("_do_load", "open_verified_analysis_bundle"):
            assert _set_automatic(app, a, True)[toggle_timer_key]["active"] is True
            reads = checked.call_count
            advance()
            if callback_name == "_do_load":
                _queue_event(app, a, callback_name, {
                    "Trajectory (.json / .jsonl / .zstd / .zip)": _upload(a, upload_path),
                })
            else:
                values = {"analysis-bundle-upload": _upload(a, bundle_path)}
                preview = _queue_event(app, a, "inspect_bundle_upload", values)
                assert preview["analysis-bundle-open"]["interactive"]
                _queue_event(app, a, callback_name, values)
            imported_run = _displayed_run(app, a)
            assert "Offline recording" in str(imported_run.steps)
            # A tick already queued before the original source's load-success
            # hook runs must decline the read even against the new state.
            declined = poll(a)
            assert "Another trajectory" in declined["live-source-status"]
            assert declined[timer_key]["active"] is False and checked.call_count == reads
            assert _displayed_run(app, a) is imported_run
            load_fn = function(app, callback_name)
            hooks = [dep for dep in app.config["dependencies"] if dep["trigger_after"] == load_fn._id]
            assert any(app.fns[dep["id"]].fn.__name__ == "live_other_source_loaded"
                       and dep["trigger_only_on_success"] for dep in hooks)
            _queue_event(app, a, "refresh_live_source")
            manual = _adopt(app, a)
            assert manual["live-source-auto"]["interactive"]
