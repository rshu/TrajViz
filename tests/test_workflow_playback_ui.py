"""Exact playback intents enter the same served Workflow as manual navigation."""
from __future__ import annotations

from html import unescape
import json

from gradio_client import Client

from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard
from test_workflow_playback import long_recording, native_recording, small_snapshot_digest


def _intent(app, client, kind, value=0, *, epoch=None, **options):
    callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "navigate")
    state = app.state_holder[client.session_hash][callback.inputs[1]._id]
    raw = json.dumps(dict(epoch=epoch or state["epoch"], request_id=state["request_id"] + 1, kind=kind, value=value, **options))
    updated = _session_review(app, client, "navigate", {"wf-navigation-request": raw})
    node = updated["wf-detail-store"]
    if isinstance(node, dict):
        return None, updated
    meta = json.loads(unescape(node.split("data-wf-navigation='", 1)[1].split("'", 1)[0]))
    return meta, updated


def test_served_playback_seeks_exact_late_record_and_retains_accounting(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    viewer = Client(app.local_url, verbose=False)
    recording = long_recording()
    path = tmp_path / "long-recording.json"
    path.write_text(json.dumps(recording.to_dict()), encoding="utf-8")
    _load(app, viewer, path)
    original = _download(app, viewer)[2]
    configured, _ = _intent(app, viewer, "playback_config", playback_order="recorded")
    assert configured["playback"]["scope"]["matching_steps"] == 2105
    assert [c["start_position"] for c in configured["playback"]["chapters"]] == [3, 1001]
    assert "snapshot_sha256" not in json.dumps(configured["playback"])
    epoch = configured["epoch"]

    tick, result = _intent(app, viewer, "playback_seek", 2104, playback_tick=True)
    assert tick["selected_position"] == 2104 and tick["action"] == "playback_tick"
    assert tick["playback"]["cursor"]["at_end"] is True
    assert "PRIVATE_SOURCE_BODY_2104" in result["wf-detail-panel"]
    assert "aria-live='off'" in result["wf-window-count"]
    assert result["wf-window"].count('class="wf-card"') == 100
    assert _download(app, viewer)[2] == original

    invalid, _ = _intent(app, viewer, "playback_seek", 2105)
    assert invalid["error"] and invalid["selected_position"] == 2104
    assert invalid["playback"]["cursor"]["step_position"] == 2104
    manual, result = _intent(app, viewer, "position", 3)
    assert manual["playback"]["cursor"]["ordinal"] == 3
    assert "aria-live='polite'" in result["wf-window-count"]

    _load(app, viewer, path)
    stale, _ = _intent(app, viewer, "playback_seek", 0, epoch=epoch, playback_tick=True)
    assert stale is None
    fresh, _ = _intent(app, viewer, "position", 7)
    assert "playback" not in fresh and fresh["selected_position"] == 7


def test_served_playback_opens_past_the_review_snapshot_budget(tasks_dashboard, tmp_path, monkeypatch):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    path = tmp_path / "budgeted-recording.json"
    path.write_text(json.dumps(long_recording(50).to_dict()), encoding="utf-8")
    _load(app, client, path)
    # Shrink the digest only after loading, so other panels keep their budget.
    built = small_snapshot_digest(monkeypatch)
    configured, result = _intent(app, client, "playback_config", playback_order="recorded")
    assert configured["error"] is False and built == []
    assert configured["playback"]["scope"]["matching_steps"] == 50
    assert "role='alert'" not in result["wf-window-count"]


def test_navigation_failure_settles_playback_transport(tasks_dashboard):
    # Gradio 6's frontend runs .then dependents only after a run succeeds. After
    # a run raises it runs only .failure dependents, so one must settle playback.
    dependencies = tasks_dashboard.get_config_file()["dependencies"]
    navigate = next(item for item in dependencies if item.get("api_name") == "workflow_navigate")
    failure = [item for item in dependencies
               if item.get("trigger_after") == navigate["id"] and item["trigger_only_on_failure"]]
    assert len(failure) == 1
    assert navigate["inputs"][-1] == navigate["targets"][0][0]
    assert "window.tvPlaybackNavigationDispatched?.(inputs.at(-1))" in navigate["js"]
    assert failure[0]["inputs"] == [] and failure[0]["backend_fn"] is False
    assert "window.tvPlaybackNavigationFinished?.({failed: true})" in failure[0]["js"]


def test_native_timestamp_playback_uses_stable_ties_and_source_order_cards(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    source = native_recording(tmp_path)
    _load(app, client, source.source)
    configured, _ = _intent(app, client, "playback_config", playback_order="timestamp")
    assert configured["playback"]["order"]["applied"] == "timestamp"
    assert configured["playback"]["chapters"][0]["start_ordinal"] == 3
    sought, result = _intent(app, client, "playback_seek", 1)
    assert sought["playback"]["cursor"]["step_position"] == 2
    assert sought["playback"]["cursor"]["previous_position"] == 1
    assert sought["playback"]["cursor"]["next_position"] == 3
    markup = result["wf-window"]
    assert markup.index('data-step-position="1"') < markup.index('data-step-position="2"')
