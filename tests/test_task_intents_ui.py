"""Reviewed intent segments preserve the served Tasks ledger and source scope."""
from __future__ import annotations

import json

import gradio as gr
import httpx
import pytest
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.insight.task_review_history import create_task_review_history, read_task_review_history, replay_task_review_revision
from agent_trajviz.insight.ui.task_intents_panel import _positions
from test_analysis_bundle_ui import _upload
from test_label_review_ui import _fetch_download, _http_event
from test_task_evidence_e2e import build_mixed_codex_session
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def _attribution(reason):
    return {"task-intents-history-reviewer": "Local reviewer", "task-intents-history-reason": reason}


def test_position_ranges_allow_disjoint_work_and_reject_overlaps():
    assert _positions("8, 1–3, 5-6", 10) == [1, 2, 3, 5, 6, 8]
    for invalid in ("", "1, 1", "1-3, 2", "4-2", "2, 10", "1.5", "1,,2"):
        with pytest.raises(ValueError):
            _positions(invalid, 10)


def test_served_review_roundtrip_reconciles_full_mixed_session(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    native, expected = build_mixed_codex_session(tmp_path / "mixed", marker="INTENT_REVIEW")
    run = tv.load(native)
    assert len(run.steps) == 195
    snapshot = tmp_path / "whole-session.json"
    snapshot.write_text(json.dumps(run.to_dict(include_raw=True)))
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    _load(app, a, snapshot)
    _load(app, b, snapshot)
    baseline = _download(app, a)[2]["data"]
    assert len(baseline["tasks"]) == 5
    assert baseline["usage"]["tokens"] == 35_153
    assert baseline["usage"]["cached_input"] == 16_612
    first, second = baseline["tasks"][:2]
    prompt = first["prompt_ref"]["step_position"]
    main = next(p for p in first["step_positions"] if run.steps[p]["role"] == "assistant" and not run.steps[p].get("is_sub_agent"))
    child = next(p for p in first["step_positions"] if run.steps[p].get("is_sub_agent"))
    assert child > second["prompt_ref"]["step_position"] > main
    title = "检查延迟任务 <script> literal"

    def call(name, values=None, *, client=a):
        return _session_review(app, client, name, values)

    start = call("start_intent_review")
    assert len(start["task-intents-unit"]["choices"]) == 5
    saved = call("save_intent_segment", {"task-intents-selected": "", "task-intents-unit": str(prompt),
                                         "task-intents-title": title, "task-intents-positions": f"{child}, {main}",
                                         **_attribution("Record main and delegated work.")})
    result = saved["task-intents-result"]
    assert "检查延迟任务 &lt;script&gt; literal" in result and "<script>" not in result
    assert f'#tv-position-{main}' in result and f'#tv-position-{child}' in result
    assert 'data-task-intent-epoch="' in result
    denied = call("save_intent_segment", {"task-intents-selected": "", "task-intents-unit": str(prompt),
                                          "task-intents-title": "Foreign work", "task-intents-positions": str(second["step_positions"][-1]),
                                          **_attribution("Try selecting another task.")})
    assert "belonging to the selected task" in denied["task-intents-status"]
    assert title not in call("start_intent_review", client=b)["task-intents-result"]

    prepared = call("prepare_intent_download")["task-intents-download"]
    assert prepared["interactive"] and prepared["value"]["orig_name"] == "task-intents.json"
    url = prepared["value"]["url"]
    response = httpx.get(app.local_url.rstrip("/") + url if url.startswith("/") else url, timeout=30)
    response.raise_for_status()
    doc = tv.read_task_intents(run, response.content)
    assert doc.to_json_bytes() == response.content
    [segment] = doc.to_dict()["segments"]
    assert segment["title"] == title and segment["step_positions"] == [main, child]
    review = tv.build_task_intent_review(run, doc)
    for key in ("tokens", "cached_input"):
        assert review["reviewed"]["usage"][key] + review["unreviewed"]["usage"][key] == baseline["usage"][key]
    assert _download(app, a)[2]["data"] == baseline

    intent_file = tmp_path / "task-intents.json"
    intent_file.write_bytes(response.content)
    legacy_upload = {"task-intents-upload": _upload(a, intent_file)}
    mismatched = doc.to_dict()
    mismatched["source"]["snapshot_sha256"] = "0" * 64
    other_file = tmp_path / "not-this-intent.json"
    other_file.write_text(json.dumps(mismatched), encoding="utf-8")
    other_upload = {"task-intents-upload": _upload(a, other_file)}

    removed = call("delete_intent_segment", {"task-intents-selected": segment["id"],
                                            **_attribution("Withdraw the initial selection.")})
    assert title not in removed["task-intents-result"]
    assert "2 saved task revisions" in removed["task-intents-history-history"]
    preview = _http_event(app, a, "inspect_intent_file", legacy_upload)
    assert "Verified 1 intent segments" in preview["task-intents-import-status"]
    assert preview["task-intents-apply-file"]["interactive"]
    delayed = _http_event(app, a, "intent_file_changed", legacy_upload)
    assert delayed["task-intents-apply-file"] == gr.skip()
    assert delayed["task-intents-inspect-file"]["interactive"]
    author = _attribution("Reapply the saved legacy intent JSON.")
    # The browser may send Apply before it has dispatched the upload change.
    refused = _http_event(app, a, "apply_intent_file", {**other_upload, **author})
    assert "Preview a matching intent review first" in refused["task-intents-import-status"]
    assert not refused["task-intents-apply-file"]["interactive"]
    assert title not in call("start_intent_review")["task-intents-result"]
    _http_event(app, a, "inspect_intent_file", legacy_upload)
    applied = _http_event(app, a, "apply_intent_file", {**legacy_upload, **author})
    assert applied["task-intents-result"] == result
    assert "3 saved task revisions" in applied["task-intents-history-history"]

    preview = _http_event(app, a, "inspect_intent_file", other_upload)
    assert "could not be verified" in preview["task-intents-import-status"]
    assert not preview["task-intents-apply-file"]["interactive"]
    assert call("start_intent_review")["task-intents-result"] == result
    assert _load(app, a, snapshot)["task-intents-result"] == ""
    assert _download(app, a)[2]["data"] == baseline
    assert not expected["marker"].exists()


def test_intent_history_roundtrip_uses_served_revision_callbacks(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    native, expected = build_mixed_codex_session(tmp_path / "mixed-history", marker="INTENT_HISTORY")
    run = tv.load(native)
    snapshot = tmp_path / "mixed-history.json"
    snapshot.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    a, b = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    for client in (a, b):
        _load(app, client, snapshot)
    baseline = _download(app, a)[2]["data"]
    task = baseline["tasks"][0]
    prompt = task["prompt_ref"]["step_position"]
    late_child = next(p for p in task["step_positions"] if run.steps[p].get("is_sub_agent"))
    main = next(p for p in task["step_positions"] if run.steps[p]["role"] == "assistant" and not run.steps[p].get("is_sub_agent"))
    assert len(run.steps) == 195 and len(baseline["tasks"]) == 5 and main < late_child

    def call(event, values=None, *, client=a):
        return _http_event(app, client, event, values)

    def download(client=a):
        prepared = call("prepare_intent_history_download", client=client)
        assert "Task history download ready." in prepared["task-intents-status"]
        update = prepared["task-intents-history-download"]
        assert update["value"]["orig_name"] == "task-intents-history.json"
        return _fetch_download(app, update)

    def stage_revision(number):
        return call("inspect_intent_revision", {"task-intents-history-revision": number})

    def restore(number):
        return call("restore_intent_revision", {"task-intents-history-revision": number, **_attribution("Restore the audited intent.")})

    call("start_intent_review")
    inputs = {"task-intents-selected": "", "task-intents-unit": str(prompt), "task-intents-title": "审核 <literal>",
              "task-intents-positions": f"{main}, {late_child}"}
    unauthored = call("save_intent_segment", inputs)
    assert "Enter a reviewer name and reason" in unauthored["task-intents-status"]
    saved = call("save_intent_segment", {**inputs, **_attribution("Retain <literal> reasons.")})
    assert "Retain &lt;literal&gt; reasons." in saved["task-intents-history-history"]
    first_file = tmp_path / "first-history.json"
    first_file.write_bytes(download())
    first = read_task_review_history(run, first_file.read_bytes())
    [segment] = replay_task_review_revision(run, first)["segments"]
    assert segment["step_positions"] == [main, late_child]
    first_revision = first.to_dict()["revisions"][0]
    assert first_revision["reviewer"] == "Local reviewer"
    assert first_revision["reason"] == "Retain <literal> reasons."

    revised = call("save_intent_segment", {**inputs, "task-intents-selected": segment["id"],
                                          "task-intents-title": "Revised label",
                                          **_attribution("Clarify this segment.")})
    assert "2 saved task revisions" in revised["task-intents-history-history"]
    inspected = stage_revision(1)
    assert "审核 &lt;literal&gt;" in inspected["task-intents-history-revision-preview"]
    assert f"#tv-position-{late_child}" in inspected["task-intents-history-revision-preview"]
    assert inspected["task-intents-history-restore"]["interactive"]
    assert "Inspect the revision" in restore(0)["task-intents-history-revision-preview"]
    stage_revision(1)
    restored = restore(1)
    assert "3 saved task revisions" in restored["task-intents-history-history"]
    assert "审核 &lt;literal&gt;" in restored["task-intents-result"]
    latest_file = tmp_path / "latest-history.json"
    latest_file.write_bytes(download())
    latest = read_task_review_history(run, latest_file.read_bytes())
    assert latest.to_dict()["revisions"][0] == first_revision
    assert replay_task_review_revision(run, latest) == replay_task_review_revision(run, first)

    def uploaded(path, client):
        return {"task-intents-history-upload": _upload(client, path)}

    rejected = call("preview_intent_history_file", uploaded(first_file, a))
    assert "could not be verified" in rejected["task-intents-history-file-status"]
    assert not rejected["task-intents-history-apply-file"]["interactive"]
    first_upload = uploaded(first_file, b)
    latest_upload = uploaded(latest_file, b)
    assert not call("apply_intent_history_file", first_upload, client=b)["task-intents-history-apply-file"]["interactive"]
    assert call("preview_intent_history_file", first_upload, client=b)["task-intents-history-apply-file"]["interactive"]
    assert "审核" not in call("start_intent_review", client=b)["task-intents-result"]
    assert not call("apply_intent_history_file", latest_upload, client=b)["task-intents-history-apply-file"]["interactive"]
    assert call("preview_intent_history_file", first_upload, client=b)["task-intents-history-apply-file"]["interactive"]
    assert "审核 &lt;literal&gt;" in call("apply_intent_history_file", first_upload, client=b)["task-intents-result"]
    assert call("preview_intent_history_file", latest_upload, client=b)["task-intents-history-apply-file"]["interactive"]
    delayed = call("intent_history_file_changed", latest_upload, client=b)
    assert delayed["task-intents-history-apply-file"] == gr.skip()
    assert delayed["task-intents-history-preview-file"]["interactive"]
    assert download(b) == first_file.read_bytes()
    applied = call("apply_intent_history_file", latest_upload, client=b)
    assert "审核 &lt;literal&gt;" in applied["task-intents-result"]
    assert download(b) == latest_file.read_bytes() == download(a)
    assert _download(app, a)[2]["data"] == _download(app, b)[2]["data"] == baseline

    alternate, _ = build_mixed_codex_session(tmp_path / "other-history", marker="OTHER_INTENT_HISTORY")
    other = tmp_path / "other-history.json"
    other.write_text(json.dumps(tv.load(alternate).to_dict(include_raw=True)), encoding="utf-8")
    reloaded = _load(app, a, other)
    assert reloaded["task-intents-history-history"] == ""
    assert not reloaded["task-intents-history-download"]["interactive"]
    assert not call("preview_intent_history_file", uploaded(latest_file, a))["task-intents-history-apply-file"]["interactive"]
    assert download(b) == latest_file.read_bytes()

    _load(app, a, snapshot)
    original = create_task_review_history(run, kind="intents", baseline=replay_task_review_revision(run, first))
    original_file = tmp_path / "original-history.json"
    original_file.write_bytes(original.to_json_bytes())
    original_upload = uploaded(original_file, a)
    assert call("preview_intent_history_file", original_upload)["task-intents-history-apply-file"]["interactive"]
    applied_original = call("apply_intent_history_file", original_upload)
    assert "审核 &lt;literal&gt;" in applied_original["task-intents-result"]
    assert "0 saved task revisions" in applied_original["task-intents-history-history"]
    assert applied_original["task-intents-history-prepare"]["interactive"]
    assert "审核 &lt;literal&gt;" in stage_revision(0)["task-intents-history-revision-preview"]
    assert download() == original.to_json_bytes()
    assert _download(app, a)[2]["data"] == baseline
    assert not expected["marker"].exists()
