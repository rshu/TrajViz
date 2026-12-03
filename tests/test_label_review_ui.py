"""Label review callbacks and the real browser HTTP transport preserve originals."""
from __future__ import annotations

import asyncio
import copy
import json
from types import SimpleNamespace
from urllib.parse import urljoin
import uuid
from unittest.mock import patch

import gradio as gr
import httpx
import pytest

from agent_trajviz.insight.ui import label_review_panel as panel
from agent_trajviz.insight.ui.shared import record_latest_run
from test_label_review import fixture as source_fixture
from test_tasks_workflow_http import _download, tasks_dashboard as tasks_dashboard

_CHART_KEYS = ("badge_html", "status_html", "phase_count_fig", "action_count_fig", "phase_duration_fig",
               "action_duration_fig", "timeline_fig")


@pytest.fixture
def editor():
    with gr.Blocks(analytics_enabled=False) as app:
        run_state, dark, locale = gr.State(None), gr.State(False), gr.State("en")
        refs = panel.layout()
        charts = [gr.HTML(elem_id="review-test-" + key) if key.endswith("html")
                  else gr.Plot(elem_id="review-test-" + key) for key in _CHART_KEYS]
        panel.bind(refs, SimpleNamespace(state_run=run_state, state_dark=dark), charts, _CHART_KEYS, (), language=locale)
    functions = {fn.fn.__name__: fn for fn in app.fns.values() if fn.fn}
    try:
        yield functions, refs
    finally:
        app.close()


def start(run, labels):
    session = "label-review-unit-" + uuid.uuid4().hex
    record_latest_run(session, run)
    return panel.pack_load(run, labels)["state"], gr.Request(session_hash=session)


def call(editor, name, *args):
    callback = editor[0][name]
    values = callback.fn(*args)
    if len(callback.outputs) == 1:
        values = (values,)
    keys = {getattr(editor[1], key)._id: key for key in panel.LabelReviewRefs.__dataclass_fields__}
    return {keys.get(component._id, component.elem_id): value
            for component, value in zip(callback.outputs, values, strict=True)}


def inspect(editor, run, state, request, position=100):
    return call(editor, "inspect_original_label", run, state, position, "en", request)


def save(editor, run, state, request, *, position=100, reason="Visible check <script>literal</script> 中文"):
    return call(editor, "save_label_revision", run, state, position,
                json.dumps(["validate", "validation_run"]), "Local reviewer 中文", reason, "en", request)


def phase_counts(value):
    if isinstance(value, dict) and value.get("type") == "plotly":
        value = json.loads(value["plot"])
    elif hasattr(value, "to_plotly_json"):
        value = value.to_plotly_json()
    result = {}
    for trace in value["data"]:
        for key, count in zip(trace.get("x", []), trace.get("y", []), strict=True):
            result[key] = count
    return result


def test_inspect_save_history_and_original_reviewed_charts_keep_source_and_baseline(editor):
    run, labels = source_fixture()
    original, originals = copy.deepcopy(run.to_dict(include_raw=True)), copy.deepcopy(labels)
    state, request = start(run, labels)
    selected = inspect(editor, run, state, request)
    assert "#tv-position-100" in selected["history"]
    assert selected["save"]["interactive"] is True
    saved = save(editor, run, selected["state"], request)
    assert saved["state"]["doc"].to_dict()["corrections"][0]["step_position"] == 100
    assert "&lt;script&gt;literal&lt;/script&gt; 中文" in saved["history"] and "<script>" not in saved["history"]
    reviewed = call(editor, "show_label_charts", run, saved["state"], "reviewed", False, request)
    baseline = call(editor, "show_label_charts", run, saved["state"], "original", False, request)
    assert len(reviewed) == len(baseline) == 7
    assert sorted(phase_counts(reviewed["review-test-phase_count_fig"]).values()) == [1, 142]
    assert list(phase_counts(baseline["review-test-phase_count_fig"]).values()) == [143]
    assert "Charts include reviewed" in reviewed["review-test-status_html"]
    assert run.to_dict(include_raw=True) == original and labels == originals


def test_withdrawal_keeps_history_and_restores_original_chart(editor):
    run, labels = source_fixture()
    state, request = start(run, labels)
    saved = save(editor, run, inspect(editor, run, state, request)["state"], request)
    revised = save(editor, run, saved["state"], request, reason="Second local reason")
    withdrawn = call(editor, "withdraw_label_revision", run, revised["state"], 100, "Reviewer B", "en", request)
    revisions = withdrawn["state"]["doc"].to_dict()["corrections"][0]["revisions"]
    assert len(revisions) == 3 and revisions[-1]["state"] == "withdrawn"
    assert "rationale" not in revisions[-1]
    assert "Second local reason" in withdrawn["history"] and "Local reviewer 中文" in withdrawn["history"]
    chart = call(editor, "show_label_charts", run, withdrawn["state"], "reviewed", False, request)
    assert list(phase_counts(chart["review-test-phase_count_fig"]).values()) == [143]


def test_editing_a_changed_position_requires_fresh_inspection(editor):
    run, labels = source_fixture()
    state, request = start(run, labels)
    inspected = inspect(editor, run, state, request)
    denied = save(editor, run, inspected["state"], request, position=101)
    assert "Inspect the displayed Workflow position" in denied["status"]
    assert denied["state"] == gr.skip()


def test_invalid_review_upload_preserves_applied_and_populated_editor(editor):
    run, labels = source_fixture()
    state, request = start(run, labels)
    saved = save(editor, run, inspect(editor, run, state, request)["state"], request)
    with patch.object(panel, "_file_bytes", side_effect=ValueError("controlled invalid upload")):
        denied = call(editor, "preview_label_review_file", run, saved["state"], "inert", request)
    assert denied["state"]["doc"].sha256 == saved["state"]["doc"].sha256
    assert denied["reviewer"] == denied["rationale"] == denied["history"] == gr.skip()
    assert denied["apply_file"]["interactive"] is False


def test_import_is_staged_and_rejects_rollback(editor):
    run, labels = source_fixture()
    state, request = start(run, labels)
    initial = inspect(editor, run, state, request)
    first = save(editor, run, initial["state"], request)
    second = save(editor, run, first["state"], request, reason="Retained revision two")
    with patch.object(panel, "_file_bytes", return_value=first["state"]["doc"].to_json_bytes()):
        denied = call(editor, "preview_label_review_file", run, second["state"], "inert", request)
        staged = call(editor, "preview_label_review_file", run, initial["state"], "inert", request)
    assert denied["apply_file"]["interactive"] is False
    assert denied["state"]["doc"].sha256 == second["state"]["doc"].sha256
    assert staged["state"]["doc"] is None and staged["apply_file"]["interactive"] is True
    late = call(editor, "label_review_file_changed", run, staged["state"], "inert", request)
    assert late["state"] == late["apply_file"] == gr.skip()
    assert late["preview_file"]["interactive"]
    wrong = call(editor, "apply_label_review_file", run, staged["state"], "another", "en", request)
    assert wrong["state"]["doc"] is None and not wrong["apply_file"]["interactive"]
    imported = call(editor, "apply_label_review_file", run, staged["state"], "inert", "en", request)
    assert imported["state"]["doc"].sha256 == first["state"]["doc"].sha256


def test_label_locale_uses_valid_selection_before_gradio_choices_update():
    from gradio.state_holder import SessionState

    run, labels = source_fixture()
    state, request = start(run, labels)
    try:
        with gr.Blocks(analytics_enabled=False) as app:
            source = gr.State()
            language = gr.Radio(["en", "zh-CN"], value="en")
            refs = panel.layout()
            panel.bind(refs, SimpleNamespace(state_run=source, state_dark=gr.State(False)), [], [], (), language=language)
        snapshot = SessionState(app)
        snapshot[source._id] = run
        snapshot[refs.state._id] = {**state, "position": 100}
        _index, callback = _function(app, "localize_label_choices")
        value = '["validate","validation_run"]'
        assert not refs.label.choices
        data = [None, None, value, "zh-CN"]
        result = asyncio.run(app.process_api(callback, data, state=snapshot, request=request,
                                             session_hash=request.session_hash))["data"][0]
        assert result["value"] == value
        assert any(label == "验证 · 执行验证" for label, identity in result["choices"] if identity == value)
    finally:
        record_latest_run(request.session_hash, None)


def test_late_edit_result_cannot_replace_a_new_trajectory(editor):
    run, labels = source_fixture()
    replacement, _ = source_fixture()
    state, request = start(run, labels)
    selected = inspect(editor, run, state, request)
    original = panel.revise_label_review

    def replaced(*args, **kwargs):
        value = original(*args, **kwargs)
        record_latest_run(request.session_hash, replacement)
        return value

    with patch.object(panel, "revise_label_review", replaced):
        stale = save(editor, run, selected["state"], request)
    assert all(value == gr.skip() for value in stale.values())


def test_late_chart_render_cannot_replace_new_source_charts(editor):
    run, labels = source_fixture()
    replacement, _ = source_fixture()
    state, request = start(run, labels)
    original = panel.build_label_ui_payload_from_data

    def replaced(*args, **kwargs):
        value = original(*args, **kwargs)
        record_latest_run(request.session_hash, replacement)
        return value

    with patch.object(panel, "build_label_ui_payload_from_data", replaced):
        stale = call(editor, "show_label_charts", run, state, "original", False, request)
    assert all(value == gr.skip() for value in stale.values())


def _function(app, name):
    return next((index, fn) for index, fn in app.fns.items() if getattr(fn.fn, "__name__", "") == name)


def _key(component, index):
    return getattr(component, "elem_id", None) or getattr(component, "label", None) or f"slot-{index}"


def _http_event(app, client, name, values=None):
    """Execute the same queue/join and SSE protocol used by the browser."""
    index, callback = _function(app, name)
    values = values or {}
    data = [None if isinstance(component, gr.State) else values.get(_key(component, i), component.value)
            for i, component in enumerate(callback.inputs)]
    base = app.local_url.rstrip("/")
    response = httpx.post(base + "/gradio_api/queue/join", json={
        "data": data, "event_data": None, "fn_index": index, "trigger_id": None, "session_hash": client.session_hash}, timeout=60)
    response.raise_for_status()
    event_id = response.json()["event_id"]
    with httpx.stream("GET", base + "/gradio_api/queue/data", params={"session_hash": client.session_hash}, timeout=60) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data: "):
                continue
            message = json.loads(line[6:])
            if message.get("event_id") == event_id and message.get("msg") == "process_completed":
                assert message["success"], message.get("output")
                result = message["output"]["data"]
                assert len(result) == len(callback.outputs)
                return {_key(component, i): value for i, (component, value) in enumerate(zip(callback.outputs, result, strict=True))}
    raise AssertionError("The served callback did not acknowledge completion")


def _upload(client, path):
    with path.open("rb") as source:
        response = httpx.post(client.upload_url, files=[("files", (path.name, source))], timeout=30)
    response.raise_for_status()
    return {"path": response.json()[0], "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}


def _fetch_download(app, update):
    assert update["interactive"] is True
    value = update["value"]
    response = httpx.get(urljoin(app.local_url, value["url"]), timeout=30)
    response.raise_for_status()
    return response.content


def test_actual_http_upload_charts_review_download_import_history_and_isolation(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    run, labels = source_fixture()
    source_path, labels_path = tmp_path / "controlled-source.json", tmp_path / "controlled-labels.json"
    source_path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    original_labels = labels_path.read_bytes()
    a, b = [SimpleNamespace(session_hash="label-http-" + uuid.uuid4().hex,
                             upload_url=app.local_url.rstrip("/") + "/gradio_api/upload") for _ in range(2)]

    def event(name, values=None, *, client=a):
        return _http_event(app, client, name, values)

    for client in (a, b):
        loaded = event("_do_load", {"Trajectory (.json / .jsonl / .zstd / .zip)": _upload(client, source_path),
                                   "Format": "", "Captured session": None}, client=client)
        assert "session-tasks-report" in loaded
        event("do_load_labels", {"Labels (optional)": _upload(client, labels_path)}, client=client)
    before = _download(app, a)[2]["data"]
    inspected = event("inspect_original_label", {"label-review-position": 100})
    assert "#tv-position-100" in inspected["label-review-history"]
    selected_value = next(value for _label, value in inspected["label-review-label"]["choices"]
                          if json.loads(value) == ["validate", "validation_run"])
    edits = {"label-review-position": 100, "label-review-label": selected_value,
             "label-review-reviewer": "Local A 中文", "label-review-reason": "Visible check <script>literal</script>"}
    first = event("save_label_revision", edits)
    assert "&lt;script&gt;literal&lt;/script&gt;" in first["label-review-history"]
    assert "Revision 1" in first["label-review-history"]
    original = event("show_label_charts", {"label-review-view": "original"})
    reviewed = event("show_label_charts", {"label-review-view": "reviewed"})
    assert len(original) == len(reviewed) == 7
    assert list(phase_counts(original["Phase Count Distribution"]).values()) == [143]
    assert sorted(phase_counts(reviewed["Phase Count Distribution"]).values()) == [1, 142]
    prepared = event("prepare_label_review_download")["label-review-download"]
    first_bytes = _fetch_download(app, prepared)
    first_doc = json.loads(first_bytes)
    assert first_doc["corrections"][0]["step_position"] == 100
    assert "_labeled_path" not in first_doc
    review_file = tmp_path / "downloaded-review.json"
    review_file.write_bytes(first_bytes)
    uploaded = {"label-review-upload": _upload(b, review_file)}
    staged = event("preview_label_review_file", uploaded, client=b)
    assert staged["label-review-apply-file"]["interactive"] is True
    event("apply_label_review_file", uploaded, client=b)
    b_history = event("inspect_original_label", {"label-review-position": 100}, client=b)
    assert "Revision 1" in b_history["label-review-history"]
    b_bytes = _fetch_download(app, event("prepare_label_review_download", client=b)["label-review-download"])
    assert b_bytes == first_bytes
    second = event("save_label_revision", {**edits, "label-review-reason": "Second reason"})
    assert "Revision 2" in second["label-review-history"]
    rejected = event("preview_label_review_file", {"label-review-upload": _upload(a, review_file)})
    assert rejected["label-review-apply-file"]["interactive"] is False
    assert "could not be verified" in rejected["label-review-file-status"]
    preserved = json.loads(_fetch_download(app, event("prepare_label_review_download")["label-review-download"]))
    assert len(preserved["corrections"][0]["revisions"]) == 2
    withdrawn = event("withdraw_label_revision", {"label-review-position": 100, "label-review-reviewer": "Local A"})
    assert "Withdrawn" in withdrawn["label-review-history"]
    restored = event("show_label_charts", {"label-review-view": "reviewed"})
    assert list(phase_counts(restored["Phase Count Distribution"]).values()) == [143]
    assert _download(app, a)[2]["data"] == before == _download(app, b)[2]["data"]
    assert labels_path.read_bytes() == original_labels
    assert _fetch_download(app, event("prepare_label_review_download", client=b)["label-review-download"]) == first_bytes


def test_actual_http_replacement_resets_editor_and_old_review_cannot_attach(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    run, labels = source_fixture()
    source_path, labels_path = tmp_path / "source.json", tmp_path / "labels.json"
    source_path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    labels_path.write_text(json.dumps(labels), encoding="utf-8")
    client = SimpleNamespace(session_hash="label-replace-" + uuid.uuid4().hex,
                             upload_url=app.local_url.rstrip("/") + "/gradio_api/upload")

    def event(name, values=None):
        return _http_event(app, client, name, values)

    def load():
        event("_do_load", {"Trajectory (.json / .jsonl / .zstd / .zip)": _upload(client, source_path),
                           "Format": "", "Captured session": None})
        # The browser dispatches this existing post-load dependency. Exercise
        # it through the same HTTP transport rather than calling the function.
        return event("_reset_labels")

    load()
    event("do_load_labels", {"Labels (optional)": _upload(client, labels_path)})
    inspected = event("inspect_original_label", {"label-review-position": 100})
    chosen = next(value for _label, value in inspected["label-review-label"]["choices"]
                  if json.loads(value) == ["validate", "validation_run"])
    event("save_label_revision", {"label-review-position": 100, "label-review-label": chosen,
                                 "label-review-reviewer": "Local", "label-review-reason": "Controlled review"})
    payload = _fetch_download(app, event("prepare_label_review_download")["label-review-download"])
    old_review = tmp_path / "old-review.json"
    old_review.write_bytes(payload)
    changed = run.to_dict(include_raw=True)
    changed["steps"][10]["parts"][0]["text"] = "Replacement source with the same native identities"
    source_path.write_text(json.dumps(changed), encoding="utf-8")
    reset = load()
    assert reset["label-review-history"] == "" and reset["label-review-inspect"]["interactive"] is False
    assert reset["label-review-download"]["interactive"] is False
    event("do_load_labels", {"Labels (optional)": _upload(client, labels_path)})
    rejected = event("preview_label_review_file", {"label-review-upload": _upload(client, old_review)})
    assert rejected["label-review-apply-file"]["interactive"] is False
    assert "could not be verified" in rejected["label-review-file-status"]
    inspected = event("inspect_original_label", {"label-review-position": 100})
    assert "Revision 1" not in inspected["label-review-history"]
