"""Completed single-file Codex prefixes replay exactly after a verified append."""

from __future__ import annotations

from codecs import BOM_UTF16_BE, BOM_UTF16_LE
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
import socket
from unittest.mock import patch

from gradio_client import Client
import pytest

from agent_trajviz import dashboard, plugins
from agent_trajviz.insight import insight, live_codex_append, live_source, loaders
from agent_trajviz.insight.__main__ import main
from agent_trajviz.insight.formats import codex
from agent_trajviz.insight.live_source import LiveSource
from test_live_polling_http import _adopt, _displayed_run, _queue_event


ARCHIVE = Path(__file__).parent / "fixtures/codex_current/root.jsonl"


def _read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _encode(*rows):
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()


def _row(ordinal, kind, **payload):
    timestamp = datetime(2026, 10, 26, 10, 2, tzinfo=UTC) + timedelta(seconds=ordinal)
    return {"ordinal": ordinal, "timestamp": timestamp.isoformat(), "type": kind, "payload": payload}


def _text(ordinal, role, value):
    return _row(ordinal, "response_item", type="message", role=role,
                content=[{"type": "input_text" if role == "user" else "output_text", "text": value}])


def _append(path, *rows):
    with path.open("ab") as stream:
        stream.write(_encode(*rows))


def _opened(path):
    path.write_bytes(ARCHIVE.read_bytes())
    source = LiveSource(path)
    first = source.refresh().revision
    assert first is not None and first._codex_append_checkpoint is not None
    return source, first


def _replay(value, path):
    fresh = LiveSource(path).refresh().revision
    assert fresh is not None
    assert value.to_dict(include_raw=True) == fresh.run.to_dict(include_raw=True)
    assert value.import_report == fresh.run.import_report and value.sha256 == fresh.run.sha256
    assert {key: view.to_dict() for key, view in value.views().items()} == {
        key: view.to_dict() for key, view in fresh.run.views().items()}
    assert "_codex_append_checkpoint" not in value.to_dict(include_raw=True)


@pytest.fixture
def small_checkpoint(monkeypatch):
    # Replay the short recorded-format fixture through the exact production path.
    monkeypatch.setattr(live_codex_append, "_MIN_EVENTS", 1)


def test_small_source_stays_on_ordinary_loader_by_default(tmp_path):
    path = tmp_path / "selected.jsonl"
    path.write_bytes(ARCHIVE.read_bytes())
    source = LiveSource(path)
    first = source.refresh().revision
    assert first is not None and first._codex_append_checkpoint is None
    _append(path, _text(10, "user", "A short continuation"), _row(11, "event_msg", type="task_complete"))
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        next_run = source.refresh(first).revision
    assert next_run is not None and next_run._codex_append_checkpoint is None and cold.call_count == 1
    _replay(next_run.run, path)


@pytest.mark.usefixtures("small_checkpoint")
@pytest.mark.parametrize(("encoding", "bom"), [("utf-16-le", BOM_UTF16_LE), ("utf-16-be", BOM_UTF16_BE)])
def test_utf16_source_reloads_without_a_byte_suffix_checkpoint(tmp_path, encoding, bom):
    path = tmp_path / "selected.jsonl"
    path.write_bytes(bom + ARCHIVE.read_text(encoding="utf-8").encode(encoding))
    source = LiveSource(path)
    initial = source.refresh().revision
    assert initial is not None and initial._codex_append_checkpoint is None
    appended = _encode(_text(10, "user", "Follow up 原文🙂")).decode("utf-8").encode(encoding)
    with path.open("ab") as stream:
        stream.write(appended[:1])
    held = source.refresh(initial)
    assert held.status == "pending_tail" and held.revision is initial
    with path.open("ab") as stream:
        stream.write(appended[1:])
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        refreshed = source.refresh(initial)
    assert refreshed.status == "appended" and refreshed.revision is not None
    assert refreshed.revision._codex_append_checkpoint is None and cold.call_count == 1
    _replay(refreshed.revision.run, path)


@pytest.mark.usefixtures("small_checkpoint")
def test_completed_prefix_json_decode_and_native_reducer_visit_only_new_records(tmp_path):
    path = tmp_path / "selected.jsonl"
    source, first = _opened(path)
    saved = first._codex_append_checkpoint
    assert saved is not None and len(saved.events) == 10
    with pytest.raises(TypeError):
        saved.events[0]["type"] = "other"
    old = first.run.to_dict(include_raw=True)
    cumulative = {"input_tokens": 12, "output_tokens": 8, "total_tokens": 20,
                  "cached_input_tokens": 4, "reasoning_output_tokens": 0}
    count = _row(12, "event_msg", type="token_count", info={"total_token_usage": cumulative})
    suffix = [_text(10, "user", "Source fixture follow-up 原文"), _text(11, "assistant", "Handled fixture"),
              count, {**count, "ordinal": 13}, _row(14, "event_msg", type="task_complete")]
    _append(path, *suffix)
    # The editable displayed object is never a source of checkpoint state.
    first.run.raw["messages"][0]["info"]["modelID"] = "local mutation"
    with (patch.object(loaders, "_parse_trajectory_text", side_effect=AssertionError("prefix was decoded again")),
          patch.object(live_source, "_record_issue", wraps=live_source._record_issue) as validated,
          patch.object(codex, "_iso_to_epoch_ms", wraps=codex._iso_to_epoch_ms) as converted):
        update = source.refresh(first)
    assert update.status == "appended" and update.revision is not None
    new = update.revision
    assert validated.call_args.args[1] == first.byte_size
    assert validated.call_args.kwargs["collected"] == suffix
    timestamps = [call.args[0] for call in converted.call_args_list]
    assert timestamps[:len(suffix)] == [row["timestamp"] for row in suffix]
    assert len(timestamps) == len(suffix) + 2  # Session start/end metadata is recomputed.
    assert new._codex_append_checkpoint is not None and len(new._codex_append_checkpoint.events) == 15
    assert new._codex_append_checkpoint.events[0] is saved.events[0]
    assert new._codex_append_checkpoint.messages[0] is saved.messages[0]
    assert "local mutation" not in json.dumps(new.run.to_dict(include_raw=True))
    assert old["sha256"] == first.run.sha256 and new.run.sha256 != first.run.sha256
    _replay(new.run, path)


@pytest.mark.usefixtures("small_checkpoint")
def test_late_completion_updates_cached_row_and_remains_resumable(tmp_path):
    path = tmp_path / "selected.jsonl"
    source, first = _opened(path)
    _append(path, _row(10, "event_msg", type="task_complete"))
    amended = source.refresh(first).revision
    assert amended is not None and amended._codex_append_checkpoint is not None
    assert first._codex_append_checkpoint.messages[-1] != amended._codex_append_checkpoint.messages[-1]
    _replay(amended.run, path)

    _append(path, _text(11, "user", "Another continuation"), _text(12, "assistant", "Finished control"),
            _row(13, "event_msg", type="task_complete"))
    with patch.object(loaders, "_parse_trajectory_text", side_effect=AssertionError("the next prefix was decoded")):
        second = source.refresh(amended).revision
    assert second is not None and second._codex_append_checkpoint is not None
    _replay(second.run, path)


@pytest.mark.usefixtures("small_checkpoint")
def test_partial_tail_and_late_receipt_keep_canonical_cold_fallback(tmp_path):
    path = tmp_path / "selected.jsonl"
    source, first = _opened(path)
    user = _encode(_text(10, "user", "Control 原文"))
    split = user.index("原".encode()) + 1
    with path.open("ab") as stream:
        stream.write(user[:split])
    with patch.object(loaders, "_parse_trajectory_text", side_effect=AssertionError("partial was decoded")):
        waiting = source.refresh(first)
    assert waiting.status == "pending_tail" and waiting.revision is first
    with path.open("ab") as stream:
        stream.write(user[split:])
    human = source.refresh(first).revision
    assert human is not None and human._codex_append_checkpoint is None
    _append(path, _row(11, "event_msg", type="item_completed",
                       item={"type": "UserMessage", "content": [{"type": "input_image"}]}))
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        ready = source.refresh(human)
    assert cold.call_count == 1
    assert ready.revision is not None and [part["type"] for part in ready.revision.run.steps[-1]["parts"]] == ["text", "image"]
    assert [part["type"] for part in human.run.steps[-1]["parts"]] == ["text"]
    _replay(ready.revision.run, path)


@pytest.mark.parametrize("literal", [b"NaN", b"Infinity", b"-Infinity", b"1e1000"])
@pytest.mark.parametrize("checkpoint", [False, True])
def test_nonfinite_record_keeps_the_last_complete_snapshot(tmp_path, monkeypatch, literal, checkpoint):
    path = tmp_path / "selected.jsonl"
    path.write_bytes(ARCHIVE.read_bytes())
    if checkpoint:
        monkeypatch.setattr(live_codex_append, "_MIN_EVENTS", 1)
    source = LiveSource(path)
    first = source.refresh().revision
    assert first is not None and (first._codex_append_checkpoint is not None) is checkpoint
    event = _encode(_row(10, "event_msg", type="task_complete")).removesuffix(b"}\n")
    with path.open("ab") as stream:
        stream.write(event + b', "duration": ' + literal)
    pending = source.refresh(first)
    assert pending.status == "pending_tail" and pending.revision is first

    with path.open("ab") as stream:
        stream.write(b"}\n")
    rejected = source.refresh(first)
    assert rejected.status == "invalid_record" and rejected.revision is first

    _append(path, _text(11, "user", "A valid continuation"))
    rejected = source.refresh(first)
    assert rejected.status == "invalid_record" and rejected.revision is first


@pytest.mark.usefixtures("small_checkpoint")
def test_late_result_amendment_is_cold_when_checkpoint_has_unresolved_tool(tmp_path):
    path = tmp_path / "selected.jsonl"
    source, first = _opened(path)
    _append(path, _row(10, "response_item", type="function_call", call_id="pending", name="read_file",
                       arguments='{"path":"control.txt"}'), _row(11, "event_msg", type="task_complete"))
    unfinished = source.refresh(first).revision
    assert unfinished is not None and unfinished._codex_append_checkpoint is None
    prior = next(call for step in unfinished.run.steps for call in step["tool_calls"] if call["tool_id"] == "pending")
    assert prior["status"] == "error"
    _append(path, _row(12, "response_item", type="function_call_output", call_id="pending", output="actual content"),
            _row(13, "event_msg", type="task_complete"))
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        finished = source.refresh(unfinished).revision
    assert cold.call_count == 1 and finished is not None and finished._codex_append_checkpoint is not None
    assert prior["status"] == "error"
    assert any(call["tool_id"] == "pending" and call["output"] == "actual content"
               for step in finished.run.steps for call in step["tool_calls"])
    _replay(finished.run, path)


@pytest.mark.parametrize("case", ["late-window", "late-model", "new-header", "input-budget", "record-budget",
                                 "large-suffix", "many-suffix-records"])
@pytest.mark.usefixtures("small_checkpoint")
def test_new_seed_unrecognized_shape_and_budget_use_the_complete_loader(tmp_path, monkeypatch, case):
    path = tmp_path / "selected.jsonl"
    if case in {"late-window", "late-model"}:
        records = _read(ARCHIVE)
        for event in records:
            payload = event["payload"]
            if case == "late-model" and event["type"] in {"session_meta", "turn_context"}:
                payload.pop("model", None)
            if case == "late-window":
                payload.pop("model_context_window", None)
                if isinstance(payload.get("info"), dict):
                    payload["info"].pop("model_context_window", None)
        path.write_bytes(_encode(*records))
        source = LiveSource(path)
        first = source.refresh().revision
        assert first is not None and first._codex_append_checkpoint is None
        extra = (_row(10, "turn_context", model="recorded-model") if case == "late-model"
                 else _row(10, "event_msg", type="task_started", model_context_window=65536))
    elif case in {"large-suffix", "many-suffix-records"}:
        source, first = _opened(path)
        if case == "many-suffix-records":
            with path.open("ab") as stream:
                stream.write(b"{}\n" * live_codex_append._MAX_RESUME_EVENTS)
            extra = _row(10, "event_msg", type="task_complete")
        else:
            extra = _text(10, "user", "a" * 5000)
    else:
        source, first = _opened(path)
        if case == "new-header":
            extra = _row(10, "session_meta", id="earlier-header-stays-authoritative")
        else:
            module_limit, limit = ("_MAX_INPUT_BYTES", first.byte_size) if case == "input-budget" else ("_MAX_EVENTS", 10)
            monkeypatch.setattr(live_codex_append, module_limit, limit)
            extra = _text(10, "user", "Capped fixture")
    _append(path, extra)
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        update = source.refresh(first)
    assert update.status == "appended" and cold.call_count == 1 and update.revision is not None
    _replay(update.revision.run, path)


@pytest.mark.usefixtures("small_checkpoint")
def test_replacement_and_changed_during_read_keep_previous_checkpoint_immutable(tmp_path):
    path = tmp_path / "selected.jsonl"
    source, first = _opened(path)
    other = tmp_path / "replacement.jsonl"
    other.write_bytes(path.read_bytes())
    other.replace(path)
    rejected = source.refresh(first)
    assert rejected.status == "replaced_needs_confirmation" and rejected.revision is first
    with patch.object(loaders, "_parse_trajectory_text", wraps=loaders._parse_trajectory_text) as cold:
        accepted = source.refresh(first, accept_replacement=True)
    assert accepted.status == "replaced" and accepted.revision is not None and cold.call_count == 1
    _append(path, _text(10, "user", "New append"))
    from agent_trajviz import api

    native_load = api._load

    def race(*args, **kwargs):
        run = native_load(*args, **kwargs)
        _append(path, _text(11, "assistant", "Late race"), _row(12, "event_msg", type="task_complete"))
        return run

    before = accepted.revision.run.to_dict(include_raw=True)
    with patch.object(api, "_load", side_effect=race):
        changed = source.refresh(accepted.revision)
    assert changed.status == "changed_during_read" and changed.revision is accepted.revision
    assert accepted.revision.run.to_dict(include_raw=True) == before
    verified = source.refresh(accepted.revision)
    assert verified.revision is not None and verified.status == "appended"
    _replay(verified.revision.run, path)


def test_source_refresh_through_real_cli_launch_and_served_queue(tmp_path, monkeypatch):
    path = tmp_path / "selected.jsonl"
    path.write_bytes(ARCHIVE.read_bytes())
    last = live_codex_append._MIN_EVENTS - 1
    _append(path, *(_row(index, "event_msg", type="heartbeat") for index in range(10, last)),
            _row(last, "event_msg", type="task_complete"))
    monkeypatch.setenv("GRADIO_ANALYTICS_ENABLED", "False")
    monkeypatch.delenv("TRAJVIZ_AUTH", raising=False)
    monkeypatch.setattr(plugins, "load_plugins", lambda: [])
    monkeypatch.setattr(insight, "load_env_files", lambda: None)
    create_app, launch = dashboard.insight_app, dashboard.launch_insight
    apps = []

    def remember_app(**options):
        app = create_app(**options)
        apps.append(app)
        return app

    def run_server(**options):
        return launch(**options, prevent_thread_lock=True, quiet=True, inbrowser=False)

    monkeypatch.setattr(dashboard, "insight_app", remember_app)
    monkeypatch.setattr(dashboard, "launch_insight", run_server)
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port = bound.getsockname()[1]
    assert main(["--live-session", str(path), "--port", str(port)]) == 0
    app, = apps
    try:
        client = Client(app.local_url, verbose=False)
        _queue_event(app, client, "refresh_live_source")
        _adopt(app, client)
        before = _displayed_run(app, client)
        assert before.metrics["tokens"]["total"] == 13
        _append(path, _text(last + 1, "user", "Check a real prefix"), _text(last + 2, "assistant", "Replay retained"),
                _row(last + 3, "event_msg", type="task_complete"))
        with patch.object(loaders, "_parse_trajectory_text", side_effect=AssertionError("the served refresh parsed the prefix")):
            assert "Snapshot ready" in _queue_event(app, client, "refresh_live_source")["live-source-status"]
            assert "Snapshot updated" in _adopt(app, client)["live-source-status"]
        assert "Replay retained" in str(_displayed_run(app, client).steps)
        assert "Replay retained" not in str(before.steps)
        _replay(_displayed_run(app, client), path)
    finally:
        app.close()
