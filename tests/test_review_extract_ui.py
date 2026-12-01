"""The served Workflow only downloads explicitly staged and previewed message text."""
from __future__ import annotations

from html import unescape
import json
from urllib.parse import urljoin

from gradio_client import Client
import httpx

import agent_trajviz as tv
from agent_trajviz.i18n import validate_catalog
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def _controlled_source(tmp_path):
    steps = [
        {"role": "user" if position == 0 else "assistant", "message_id": "INTERNAL_MESSAGE_ID",
         "text_preview": "AUTOMATIC_PREVIEW_OMITTED", "source_path": "/controlled/INTERNAL_SOURCE",
         "tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}}
        for position in range(2105)
    ]
    steps[1]["parts"] = [
        {"type": "text", "text": "Selected <script>literal</script> 原文"},
        {"type": "text", "text": "NEVER_STAGE_THIS_FIELD"},
        {"type": "reasoning", "text": "REASONING_OMITTED"},
        {"type": "text", "text": "HIDDEN_OMITTED", "hidden": True},
    ]
    steps[-1]["parts"] = [{"type": "text", "text": "Review Authorization: Bearer testPRIVATECredential123"}]
    path = tmp_path / "controlled.json"
    run = tv.Trajectory.from_steps(steps, source="/controlled/INTERNAL_ORIGIN")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    return path


def _navigate(app, client, position):
    callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "navigate")
    nav = app.state_holder[client.session_hash][callback.inputs[1]._id]
    request = json.dumps({"epoch": nav["epoch"], "request_id": nav["request_id"] + 1,
                          "kind": "position", "value": position})
    _session_review(app, client, "navigate", {"wf-navigation-request": request})


def test_stage_cross_step_text_review_exact_bytes_and_replacement(tasks_dashboard, tmp_path):
    validate_catalog()
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    other = Client(app.local_url, verbose=False)
    path = _controlled_source(tmp_path)
    _load(app, client, path)
    _load(app, other, path)
    original = _download(app, client)[2]

    first = _session_review(app, client, "browse_extract_fields")
    assert [choice[1] for choice in first["review-extract-fields"]["choices"]] == ["0", "1"]
    assert "Browsing Workflow position 1" in first["review-extract-status"]
    assert "Selected <script>" not in str(first)
    staged = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["0"]})
    assert staged["review-extract-preview"]["interactive"] is True
    assert staged["review-extract-download"]["interactive"] is False
    _navigate(app, client, 2104)
    stale = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["0"]})
    assert "Browse the current step" in stale["review-extract-status"]
    last = _session_review(app, client, "browse_extract_fields")
    assert "Browsing Workflow position 2104" in last["review-extract-status"]
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["0"]})

    result = _session_review(app, client, "preview_review_extract")
    preview = result["review-extract-result"]
    assert "&lt;script&gt;literal&lt;/script&gt;" in preview and "<script>" not in preview
    assert "[REDACTED]" in preview and "credential-shaped matches masked" in preview
    download = result["review-extract-download"]
    assert download["interactive"] is True
    address = urljoin(app.local_url, download["value"]["url"])
    response = httpx.get(address, timeout=30)
    response.raise_for_status()
    body = response.content
    assert body == unescape(preview.split("<pre>", 1)[1].split("</pre>", 1)[0]).encode("utf-8")
    extract = response.json()
    assert {key for key in extract} == {"type", "schema_version", "excerpts"}
    assert [(x["step_position"], x["part_index"]) for x in extract["excerpts"]] == [(1, 0), (2104, 0)]
    assert not any(value in body for value in (
        b"testPRIVATECredential123", b"INTERNAL", b"OMITTED", b"NEVER_STAGE", b"snapshot_sha256", b"total_tokens",
    ))
    unrelated = _session_review(app, other, "preview_review_extract")["review-extract-download"]
    assert unrelated["__type__"] == "update" and "value" not in unrelated

    edited = _session_review(app, client, "edit_extract_fields")
    assert edited["review-extract-download"]["interactive"] is False
    assert edited["review-extract-result"] == ""
    assert httpx.get(address, timeout=30).status_code in (403, 404)
    disarmed = _session_review(app, client, "preview_review_extract")["review-extract-download"]
    assert disarmed["__type__"] == "update" and "value" not in disarmed
    assert _download(app, client)[2] == original

    _load(app, client, path)
    reset = _session_review(app, client, "preview_review_extract")["review-extract-download"]
    assert reset["__type__"] == "update" and "value" not in reset
