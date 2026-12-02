"""Live updates follow only the explicitly selected native family."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import socket
from unittest.mock import Mock, patch

from gradio_client import Client
import pytest

import agent_trajviz as tv
from agent_trajviz import _fileio, api
from agent_trajviz.i18n import translate
from agent_trajviz.insight import insight
from agent_trajviz.insight.formats import codex
from agent_trajviz.insight.live_source import LiveSource
from agent_trajviz.insight.ui import live
from test_live_polling_http import _adopt, _displayed_run, _is_skipped_html, _queue_event, _set_automatic


FIXTURES = Path(__file__).parent / "fixtures"
FAMILIES = {
    "claude_code": ("claude_current", "session-current", "reviewer-current", 240, 323),
    "codex": ("codex_current", "root", "child", 13, 22),
}


def _copy_family(tmp_path, kind):
    fixture, name, child_id, _, _ = FAMILIES[kind]
    folder = tmp_path / "private-demo"
    shutil.copytree(FIXTURES / fixture, folder)
    return folder / f"{name}.jsonl", folder / name / "subagents" / f"agent-{child_id}.jsonl"


def _encode(record):
    return json.dumps(record, ensure_ascii=False).encode() + b"\n"


def _user_record(kind, child):
    message = "Recorded follow-up from child 原文"
    if kind == "claude_code":
        row = json.loads(child.read_bytes().splitlines()[0])
        row.update(uuid="synthetic-live-follow-up", timestamp="2026-11-01T11:00:00.000Z",
                   message={"role": "user", "content": message})
        return row
    return {"ordinal": 15, "timestamp": "2026-10-26T10:01:30Z", "type": "response_item",
            "payload": {"type": "message", "role": "user",
                        "content": [{"type": "input_text", "text": message}]}}


@pytest.mark.parametrize("kind", FAMILIES)
def test_explicit_live_family_matches_native_steps_identity_and_usage(tmp_path, kind):
    parent, child = _copy_family(tmp_path, kind)
    _, _, _, single_tokens, family_tokens = FAMILIES[kind]
    exact = LiveSource(parent)
    family = LiveSource(parent, include_family=True)
    original = tv.load(parent)
    single = exact.refresh().revision
    first = family.refresh().revision
    assert single is not None and first is not None
    assert first.run.steps == original.steps and first.run.sha256 == original.sha256
    assert first.run.import_report == original.import_report
    assert first.run.metrics["tokens"]["total"] == family_tokens
    assert single.run.metrics["tokens"]["total"] == single_tokens
    assert len(first.run.agents) == 2 and len(single.run.agents) == 1
    assert "private-demo" not in repr(first)
    assert set(first._included_children) == {child}
    assert [m["role"] for m in first.run.import_report["members"]] == ["parent", "child"]

    with patch("agent_trajviz.api._load", side_effect=AssertionError("unchanged family must not normalize")):
        assert family.refresh(first).revision is first
    original_bytes = child.read_bytes()
    late = _encode(_user_record(kind, child))
    # Split in the middle of a UTF-8 code point.
    split = late.index("原".encode()) + 1
    child.write_bytes(original_bytes + late[:split])
    partial = family.refresh(first)
    assert partial.status == "pending_tail" and partial.revision is first
    child.write_bytes(original_bytes + late)
    update = family.refresh(first)
    assert update.status == "appended" and update.revision is not None
    revised = update.revision
    assert revised.sha256 == first.sha256 and revised.run.sha256 != first.run.sha256
    canonical = tv.load(parent)
    assert revised.run.steps == canonical.steps and revised.run.import_report == canonical.import_report
    assert revised.run.metrics["tokens"]["total"] == family_tokens
    assert "Recorded follow-up from child 原文" in str(revised.run.steps)
    assert "Recorded follow-up from child" not in str(first.run.steps)


@pytest.mark.parametrize("change", ["replace", "rewritten", "rewrite_and_append", "truncated", "removed"])
def test_change_to_an_accepted_child_requires_a_separate_acknowledgement(tmp_path, change):
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None
    native = child.read_bytes()
    if change == "replace":
        replacement = child.with_suffix(".tmp")
        replacement.write_bytes(native)
        replacement.replace(child)
    elif change in {"rewritten", "rewrite_and_append"}:
        stat = child.stat()
        rewritten = native.replace(b'"review-model"', b'"changed-mode"')
        assert rewritten != native and len(rewritten) == len(native)
        child.write_bytes(rewritten + b"\n" if change == "rewrite_and_append" else rewritten)
        os.utime(child, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    elif change == "truncated":
        child.write_bytes(b"\n".join(native.splitlines()[:-1]) + b"\n")
    else:
        child.unlink()
    confirmation = source.refresh(first)
    assert confirmation.status == "replaced_needs_confirmation"
    assert confirmation.revision is first
    verified = source.refresh(first, accept_replacement=True)
    assert verified.status == "replaced" and verified.revision is not None
    assert verified.revision.number == 2
    assert verified.revision.run.steps == tv.load(parent).steps
    assert verified.revision.run.import_report == tv.load(parent).import_report
    assert verified.revision.run.metrics["tokens"]["total"] == (13 if change == "removed" else 22)


def test_new_late_child_and_descendant_preserve_verified_codex_topology(tmp_path):
    parent, child = _copy_family(tmp_path, "codex")
    child_data = child.read_bytes()
    child.unlink()
    child.parent.rmdir()
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and first.run.metrics["tokens"]["total"] == 13
    child.parent.mkdir()
    child.write_bytes(child_data[:-1])
    partial = source.refresh(first)
    assert partial.status == "pending_tail" and partial.revision is first
    child.write_bytes(child_data)
    family = source.refresh(first)
    assert family.status == "appended" and family.revision is not None
    assert family.revision.run.metrics["tokens"]["total"] == 22

    folder = child.parent / "agent-child" / "subagents"
    folder.mkdir(parents=True)
    known = [json.loads(row) for row in child_data.splitlines()]
    owner = known[0]["payload"]
    owner.update(id="grandchild", parent_thread_id="child")
    owner["source"]["subagent"]["thread_spawn"].update(
        parent_thread_id="child", agent_path="/root/child/grandchild", depth=2,
    )
    path = folder / "agent-grandchild.jsonl"
    path.write_bytes(b"".join(_encode(row) for row in known))
    expanded = source.refresh(family.revision)
    assert expanded.status == "appended" and expanded.revision is not None
    run = expanded.revision.run
    assert run.steps == tv.load(parent).steps
    assert run.metrics["tokens"]["total"] == 13 + 9 + 9
    assert {step["session_depth"] for step in run.steps if step["session_id"] == "grandchild"} == {2}
    assert {member["session_id"]: member["parent_id"] for member in run.import_report["members"]
            if member["role"] == "child"} == {"child": "root", "grandchild": "child"}


def test_new_ambiguous_codex_child_cannot_silently_remove_an_accepted_thread(tmp_path):
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and first.run.metrics["tokens"]["total"] == 22
    duplicate = child.parent / "duplicate" / child.name
    duplicate.parent.mkdir()
    duplicate.write_bytes(child.read_bytes())
    changed = source.refresh(first)
    assert changed.status == "replaced_needs_confirmation" and changed.revision is first
    accepted = source.refresh(first, accept_replacement=True)
    assert accepted.status == "replaced" and accepted.revision is not None
    assert accepted.revision.run.metrics["tokens"]["total"] == 13
    assert accepted.revision.run.import_report == tv.load(parent).import_report


@pytest.mark.parametrize("kind", FAMILIES)
def test_family_never_opens_siblings_or_symlinked_children(tmp_path, kind, monkeypatch):
    parent, child = _copy_family(tmp_path, kind)
    other = parent.parent / "agent-unselected.jsonl"
    other.write_bytes(child.read_bytes())
    (child.parent / "agent-shortcut.jsonl").symlink_to(other)
    (child.parent / "symlink-directory").symlink_to(parent.parent, target_is_directory=True)
    expected = {(item.stat().st_dev, item.stat().st_ino) for item in (parent, child)}
    original = _fileio.os.read
    identities = set()

    def observed_read(descriptor, size):
        stat = _fileio.os.fstat(descriptor)
        identity = stat.st_dev, stat.st_ino
        assert identity in expected
        identities.add(identity)
        return original(descriptor, size)

    monkeypatch.setattr(_fileio.os, "read", observed_read)
    result = LiveSource(parent, include_family=True).refresh()
    assert result.status == "opened" and result.revision is not None
    assert identities == expected
    assert result.revision._included_children == {child}


def test_unsupported_family_parent_is_rejected_before_children_are_opened(tmp_path, monkeypatch):
    parent, _ = _copy_family(tmp_path, "codex")
    parent.write_bytes(_encode({"type": "session", "id": "pi-not-a-family"}))
    opened = _fileio.SourceReadScope.open

    def watch(scope, path, **kwargs):
        assert Path(path) == parent
        return opened(scope, path, **kwargs)

    monkeypatch.setattr(_fileio.SourceReadScope, "open", watch)
    result = LiveSource(parent, include_family=True).refresh()
    assert result.status == "unsupported_source" and result.revision is None


def test_invalid_and_mid_read_child_changes_keep_the_previous_snapshot(tmp_path):
    parent, child = _copy_family(tmp_path, "claude_code")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None
    initial = child.read_bytes()
    child.write_bytes(initial + b"bad complete record\n")
    malformed = source.refresh(first)
    assert malformed.status == "invalid_record" and malformed.revision is first
    complete = _encode(_user_record("claude_code", child))
    child.write_bytes(initial + complete)
    original_load = api._load

    def append_after_conversion(*args, **kwargs):
        run = original_load(*args, **kwargs)
        child.write_bytes(initial + complete + b"\n")
        return run

    with patch.object(api, "_load", append_after_conversion):
        raced = source.refresh(first)
    assert raced.status == "changed_during_read" and raced.revision is first


def test_tree_opt_in_and_source_paths_stay_server_side_over_http(tmp_path, monkeypatch):
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    moment = [0.0]
    monkeypatch.setattr(live, "monotonic", lambda: moment[0])
    with patch.object(insight, "load_env_files"):
        app = insight.build_ui(live_source=source)
    with socket.socket() as bound:
        bound.bind(("127.0.0.1", 0))
        port = bound.getsockname()[1]
    app.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True,
               inbrowser=False, share=False)
    try:
        normalize = Mock(wraps=codex._convert_codex_member)
        monkeypatch.setattr(codex, "_convert_codex_member", normalize)
        a, b = [Client(app.local_url, verbose=False) for _ in range(2)]
        assert str(parent) not in json.dumps(a.config)
        assert "includes the selected Claude Code or Codex subagent tree" in json.dumps(a.config)
        for client in (a, b):
            assert _is_skipped_html(_queue_event(app, client, "poll_live_source")["live-source-status"])
            _queue_event(app, client, "refresh_live_source")
            _adopt(app, client)
        assert [call.args[1] for call in normalize.call_args_list] == [str(parent), str(child)] * 2
        normalize.reset_mock()
        assert _displayed_run(app, a).metrics["tokens"]["total"] == 22
        assert _set_automatic(app, a, True)["Timer_1"]["active"] is True
        native = child.read_bytes()
        late = _encode(_user_record("codex", child))
        child.write_bytes(native + late[:-1])
        moment[0] += live.AUTO_REFRESH_SECONDS
        waiting = _queue_event(app, a, "poll_live_source")
        assert "still being written" in waiting["live-source-status"]
        normalize.assert_not_called()
        child.write_bytes(native + late)
        moment[0] += live.AUTO_REFRESH_SECONDS
        assert "Snapshot ready" in _queue_event(app, a, "poll_live_source")["live-source-status"]
        assert [call.args[1] for call in normalize.call_args_list] == [str(child)]
        normalize.reset_mock()
        assert "Snapshot updated" in _adopt(app, a)["live-source-status"]
        assert "Recorded follow-up from child" in str(_displayed_run(app, a).steps)
        assert "Recorded follow-up from child" not in str(_displayed_run(app, b).steps)
        child.unlink()
        moment[0] += live.AUTO_REFRESH_SECONDS
        paused = _queue_event(app, a, "poll_live_source")
        assert "file in the live family was removed or changed" in paused["live-source-status"]
        assert "Auto-refresh is paused" in paused["live-source-status"]
        assert paused["live-source-accept"]["interactive"] is True
        assert paused["Timer_4"]["active"] is False
        assert _displayed_run(app, a).metrics["tokens"]["total"] == 22
        normalize.assert_not_called()
        _queue_event(app, a, "accept_live_replacement")
        assert [call.args[1] for call in normalize.call_args_list] == [str(parent)]
        accepted = _adopt(app, a)
        assert "source family was loaded as a new snapshot" in accepted["live-source-status"]
        assert "Auto-refresh is paused" in accepted["live-source-status"]
        assert _displayed_run(app, a).metrics["tokens"]["total"] == 13
        assert _displayed_run(app, b).metrics["tokens"]["total"] == 22
        for message in live._FAMILY_STATUS.values():
            assert translate(message, "zh-CN") != message
    finally:
        app.close()
