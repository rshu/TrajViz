"""The local status command only emits a small, source-safe JSON projection."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

from agent_trajviz import _fileio, _serve, api, plugins
from agent_trajviz.insight import __main__, live_codex_members, live_status, loaders


FIXTURES = Path(__file__).parent / "fixtures"


def _status(capsys, source, *options, code=0):
    assert __main__.main(["--live-status", str(source), *options]) == code
    captured = capsys.readouterr()
    assert captured.err == "" and len(captured.out.encode()) <= live_status.MAX_STATUS_OUTPUT_BYTES
    assert len(captured.out.splitlines()) == 1 and str(source) not in captured.out
    return json.loads(captured.out)


@pytest.mark.parametrize(("fixture", "format_id", "options", "expected"), [
    ("codex_current/root.jsonl", "codex", (), (2, 1, 1, 13, 4)),
    ("codex_current/root.jsonl", "codex", ("--live-family",), (4, 2, 2, 22, 4)),
    ("claude_current/session-current.jsonl", "claude_code", (), (3, 1, 1, 240, 210)),
    ("claude_current/session-current.jsonl", "claude_code", ("--live-family",), (6, 2, 2, 323, 260)),
])
def test_native_status_projection_bypasses_app_plugins_and_network(capsys, monkeypatch, fixture, format_id, options,
                                                                  expected):
    def forbidden(*args, **kwargs):
        raise AssertionError("status invoked unrelated runtime setup")

    monkeypatch.setattr(plugins, "load_plugins", forbidden)
    monkeypatch.setattr(plugins, "registered_format", forbidden)
    monkeypatch.setattr(plugins, "registered_formats", forbidden)
    monkeypatch.setattr(__main__, "require_or_exit", forbidden)
    monkeypatch.setattr(__main__, "configure_logging", forbidden)
    monkeypatch.setattr(_serve, "auth_from_env", forbidden)
    monkeypatch.setattr("socket.socket", forbidden)
    monkeypatch.setattr("subprocess.Popen", forbidden)
    monkeypatch.setattr(live_codex_members, "_encode", forbidden)
    steps, agents, sources, total, cache = expected
    assert _status(capsys, FIXTURES / fixture, *options) == {
        "schema_version": 1, "status": "ready", "scope": "family" if options else "file", "format": format_id,
        "counts": {"steps": steps, "agents": agents, "included_sources": sources},
        "usage": {"total_tokens": total, "cached_input_tokens": cache, "estimated": False},
    }


@pytest.mark.parametrize(("data", "status", "code"), [
    (None, "source_missing", 1),
    (b"", "waiting_for_records", 0),
    (b'{"type":"user","private":"private marker"', "pending_tail", 0),
    (b'{"type":"long unknown source","private":"private marker"}\n', "unsupported_source", 1),
    (b"private marker\n", "invalid_record", 1),
])
def test_status_failures_and_waiting_are_safe_fixed_envelopes(tmp_path, capsys, data, status, code):
    path = tmp_path / "private-user-source.jsonl"
    if data is not None:
        path.write_bytes(data)
    assert _status(capsys, path, code=code) == {"schema_version": 1, "status": status, "scope": "file"}


def test_child_partial_and_unselected_sibling_cannot_publish_a_family(tmp_path, capsys):
    folder = tmp_path / "family"
    shutil.copytree(FIXTURES / "codex_current", folder)
    parent = folder / "root.jsonl"
    child = folder / "root" / "subagents" / "agent-child.jsonl"
    original = child.read_bytes()
    foreign = folder / "agent-other.jsonl"
    foreign.write_text("private sibling contents", encoding="utf-8")
    assert _status(capsys, parent, "--live-family")["usage"]["total_tokens"] == 22
    child.write_bytes(original[:-1])
    assert _status(capsys, parent, "--live-family") == {
        "schema_version": 1, "status": "pending_tail", "scope": "family",
    }
    assert _status(capsys, parent)["usage"]["total_tokens"] == 13


def test_status_rejects_private_name_and_pins_symlink_targets(tmp_path, capsys):
    private = tmp_path / "credentials.jsonl"
    private.write_bytes((FIXTURES / "codex_current/root.jsonl").read_bytes())
    safe = tmp_path / "otherwise-readable.jsonl"
    safe.write_bytes(private.read_bytes())
    link = tmp_path / "alias.jsonl"
    link.symlink_to(safe)
    for source in (private, link):
        assert _status(capsys, source, code=1) == {
            "schema_version": 1, "status": "scope_unavailable", "scope": "file",
        }


def test_native_loader_diagnostic_cannot_reveal_selected_path_or_error(tmp_path, capsys, caplog, monkeypatch):
    parent = tmp_path / "private-debug-path.jsonl"
    parent.write_bytes((FIXTURES / "codex_current/root.jsonl").read_bytes())

    def broken(*args):
        raise RuntimeError("private serialized transcript")

    monkeypatch.setattr(loaders, "_load_trajectory_unguarded", broken)
    caplog.set_level(logging.ERROR)
    assert _status(capsys, parent, code=1) == {
        "schema_version": 1, "status": "unsupported_source", "scope": "file",
    }
    assert not caplog.records


def test_status_does_not_publish_a_source_changed_during_read(tmp_path, capsys, monkeypatch):
    parent = tmp_path / "racing-source.jsonl"
    parent.write_bytes((FIXTURES / "codex_current/root.jsonl").read_bytes())
    actual_load = api._load

    def mutate(*args, **kwargs):
        run = actual_load(*args, **kwargs)
        with parent.open("ab") as stream:
            stream.write(b"\n")
        return run

    monkeypatch.setattr(api, "_load", mutate)
    assert _status(capsys, parent, code=1) == {
        "schema_version": 1, "status": "changed_during_read", "scope": "file",
    }


def test_root_status_limit_is_enforced_before_the_file_is_read(tmp_path, capsys, monkeypatch):
    path = tmp_path / "large.jsonl"
    data = (FIXTURES / "codex_current/root.jsonl").read_bytes()
    path.write_bytes(data)
    monkeypatch.setattr(live_status, "MAX_STATUS_SOURCE_BYTES", len(data) - 1)
    with patch.object(_fileio.os, "read", side_effect=AssertionError("oversized source read")) as read:
        assert _status(capsys, path, code=1)["status"] == "size_limit"
        read.assert_not_called()
    monkeypatch.setattr(live_status, "MAX_STATUS_SOURCE_BYTES", len(data))
    assert _status(capsys, path)["counts"]["steps"] == 2


def test_parent_and_children_share_the_status_read_budget(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "family"
    shutil.copytree(FIXTURES / "codex_current", folder)
    parent = folder / "root.jsonl"
    child = folder / "root" / "subagents" / "agent-child.jsonl"
    child_identity = child.stat()
    previous_read = _fileio.os.read
    paths_read = []

    def inspect(descriptor, size):
        information = _fileio.os.fstat(descriptor)
        paths_read.append(information.st_ino)
        assert (information.st_dev, information.st_ino) != (child_identity.st_dev, child_identity.st_ino)
        return previous_read(descriptor, size)

    aggregate = parent.stat().st_size + child.stat().st_size
    monkeypatch.setattr(live_status, "MAX_STATUS_SOURCE_BYTES", aggregate - 1)
    with patch.object(_fileio.os, "read", side_effect=inspect):
        assert _status(capsys, parent, "--live-family", code=1)["status"] == "size_limit"
    assert paths_read and set(paths_read) == {parent.stat().st_ino}
    monkeypatch.setattr(live_status, "MAX_STATUS_SOURCE_BYTES", aggregate)
    assert _status(capsys, parent, "--live-family")["usage"]["total_tokens"] == 22


@pytest.mark.parametrize("option", [
    ["--host", "127.0.0.1"], ["--port=7860"], ["--share"], ["--max-file-size", "500mb"],
    ["--library", "disabled.db"], ["--format", "codex"], ["--session-id", "other"],
    ["--view", "summary"], ["-o", "somewhere"], ["--dark"], ["--inline-plotly"],
])
def test_status_rejects_unrelated_options_before_reading_source(option, capsys, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("read attempted for conflicting arguments")

    monkeypatch.setattr(live_status, "print_live_status", forbidden)
    with pytest.raises(SystemExit) as exit_status:
        __main__.main(["--live-status", "private-source-path.jsonl", *option])
    assert exit_status.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "cannot be combined" in captured.err and "private-source-path" not in captured.err


@pytest.mark.parametrize("mode", [
    ["--live-session", "elsewhere.jsonl"], ["--json", "elsewhere.jsonl"], ["--report", "elsewhere.jsonl"],
    ["--list-sessions", "elsewhere.jsonl"], ["--list-views"], ["--schemas", "elsewhere"],
])
def test_status_cannot_enter_another_primary_mode(mode, capsys):
    with pytest.raises(SystemExit) as exit_status:
        __main__.main(["--live-status", "private-source-path.jsonl", *mode])
    assert exit_status.value.code == 2
    captured = capsys.readouterr()
    assert captured.out == "" and "not allowed" in captured.err and "private-source-path" not in captured.err


@pytest.mark.parametrize(("record_cache", "expected"), [(False, None), (True, 0)])
def test_status_preserves_an_observed_zero_and_null_for_missing_cache(tmp_path, capsys, record_cache, expected):
    path = tmp_path / "cache.jsonl"
    usage = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}
    if record_cache:
        usage["cached_input_tokens"] = 0
    events = [
        {"type": "session_meta", "payload": {"id": "controlled"}},
        {"type": "response_item", "payload": {
            "type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "private text"}],
        }},
        {"type": "event_msg", "payload": {"type": "token_count", "info": {"last_token_usage": usage}}},
        {"type": "event_msg", "payload": {"type": "task_complete"}},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in events), encoding="utf-8")
    assert _status(capsys, path)["usage"] == {
        "total_tokens": 7, "cached_input_tokens": expected, "estimated": False,
    }


def test_status_excludes_unrepresentable_json_token_counts():
    for value in (2**53, float("inf"), float("nan"), -1, True, "7"):
        assert live_status._token_count(value, [], "tokens.total") is None
