"""Reviewed intent segments preserve the served Tasks ledger and source scope."""
from __future__ import annotations

import json

import httpx
import pytest
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.insight.ui.task_intents_panel import _positions
from test_analysis_bundle_ui import _upload
from test_task_evidence_e2e import build_mixed_codex_session
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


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
                                         "task-intents-title": title, "task-intents-positions": f"{child}, {main}"})
    result = saved["task-intents-result"]
    assert "检查延迟任务 &lt;script&gt; literal" in result and "<script>" not in result
    assert f'#tv-position-{main}' in result and f'#tv-position-{child}' in result
    assert 'data-task-intent-epoch="' in result
    denied = call("save_intent_segment", {"task-intents-selected": "", "task-intents-unit": str(prompt),
                                          "task-intents-title": "Foreign work", "task-intents-positions": str(second["step_positions"][-1])})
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
    removed = call("delete_intent_segment", {"task-intents-selected": segment["id"]})
    assert title not in removed["task-intents-result"]
    preview = call("inspect_intent_file", {"task-intents-upload": _upload(a, intent_file)})
    assert "Verified 1 intent segments" in preview["task-intents-import-status"]
    assert preview["task-intents-apply-file"]["interactive"]
    applied = call("apply_intent_file")
    assert applied["task-intents-result"] == result

    mismatched = doc.to_dict()
    mismatched["source"]["snapshot_sha256"] = "0" * 64
    intent_file.write_text(json.dumps(mismatched))
    preview = call("inspect_intent_file", {"task-intents-upload": _upload(a, intent_file)})
    assert "could not be verified" in preview["task-intents-import-status"]
    assert not preview["task-intents-apply-file"]["interactive"]
    assert call("start_intent_review")["task-intents-result"] == result
    assert _load(app, a, snapshot)["task-intents-result"] == ""
    assert _download(app, a)[2]["data"] == baseline
    assert not expected["marker"].exists()
