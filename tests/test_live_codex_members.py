"""Reusing a verified Codex member keeps live output identical to native replay."""
from __future__ import annotations

import json
import os
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import live_codex_members
from agent_trajviz.insight.formats import codex
from agent_trajviz.insight.live_source import LiveSource
from test_live_family import _copy_family, _encode, _user_record


def _replay(run, parent):
    canonical = tv.load(parent)
    assert run.to_dict(include_raw=True) == canonical.to_dict(include_raw=True)
    assert {key: view.to_dict() for key, view in run.views().items()} == {
        key: view.to_dict() for key, view in canonical.views().items()
    }
    return canonical


def _observed_calls(spy):
    return [call.args[1] for call in spy.call_args_list]


def _append(path, *rows):
    with path.open("ab") as sink:
        sink.write(b"".join(_encode(row) for row in rows))


def _row(ordinal, event, payload):
    return {"ordinal": ordinal, "timestamp": f"2026-10-26T10:01:{ordinal:02}Z",
            "type": event, "payload": payload}


def test_child_append_reuses_only_the_root_and_late_receipt_amends_prior_output(tmp_path):
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and len(first._codex_checkpoints) == 2
    initial = child.read_bytes()
    new_request = _user_record("codex", child)
    new_request["timestamp"] = "2026-10-26T10:01:15Z"
    suffix = _encode(new_request)
    split = suffix.index("原".encode()) + 1
    child.write_bytes(initial + suffix[:split])
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        held = source.refresh(first)
        assert held.status == "pending_tail" and held.revision is first
        spy.assert_not_called()
    child.write_bytes(initial + suffix)
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        appended = source.refresh(first)
        assert _observed_calls(spy) == [str(child)]
    assert appended.status == "appended" and appended.revision is not None
    second = appended.revision
    assert first.sha256 == second.sha256 and first.run.sha256 != second.run.sha256
    _replay(second.run, parent)
    accepted_export = json.dumps(second.run.to_dict(include_raw=True))
    assert [part["type"] for part in second.run.steps[-1]["parts"]] == ["text"]

    _append(child, _row(16, "event_msg", {
        "type": "item_completed", "item": {"type": "UserMessage", "content": [{"type": "input_image"}]},
    }))
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        amended = source.refresh(second)
        assert _observed_calls(spy) == [str(child)]
    assert amended.status == "appended" and amended.revision is not None
    assert json.dumps(second.run.to_dict(include_raw=True)) == accepted_export
    modified = amended.revision.run
    assert [part["type"] for part in modified.steps[-1]["parts"]] == ["text", "image"]
    _replay(modified, parent)


def test_root_append_reuses_child_and_replays_late_tool_result_and_usage(tmp_path):
    parent, child = _copy_family(tmp_path, "codex")
    _append(parent, _row(11, "response_item", {
        "type": "function_call", "name": "read_file", "call_id": "late-read",
        "arguments": '{"path":"controlled.txt"}',
    }))
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None
    old = next(call for step in first.run.steps for call in step["tool_calls"] if call["tool_id"] == "late-read")
    assert old["status"] == "error"

    _append(parent, _row(12, "response_item", {
        "type": "function_call_output", "call_id": "late-read", "output": "Output:\nControlled text 原文",
    }), _row(13, "event_msg", {"type": "token_count", "info": {"last_token_usage": {
        "input_tokens": 5, "output_tokens": 2, "total_tokens": 7,
        "cached_input_tokens": 1, "reasoning_output_tokens": 0,
    }}}), _row(14, "event_msg", {"type": "task_complete"}))
    # Mutating a caller-owned displayed raw object cannot poison a checkpoint.
    original_child = next(message for message in first.run.raw["messages"] if message["info"]["sessionID"] == "child")
    original_child["info"]["role"] = "test-mutation"
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        amended = source.refresh(first)
        assert _observed_calls(spy) == [str(parent)]
    assert amended.status == "appended" and amended.revision is not None
    run = amended.revision.run
    expected = _replay(run, parent)
    current = next(call for step in run.steps for call in step["tool_calls"] if call["tool_id"] == "late-read")
    assert "Controlled text 原文" in current["output"] and old["status"] == "error"
    assert run.metrics["tokens"]["total"] == expected.metrics["tokens"]["total"] == 29
    assert "test-mutation" not in str(run.raw)
    assert "_codex_checkpoints" not in run.to_dict(include_raw=True)


@pytest.mark.parametrize("method", ["atomic", "mtime_preserved", "duplicate"])
def test_cold_replacement_and_topology_changes_do_not_adopt_old_checkpoints(tmp_path, method):
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and len(first._codex_checkpoints) == 2
    old_bytes = child.read_bytes()
    if method == "atomic":
        swapped = child.with_suffix(".tmp")
        swapped.write_bytes(old_bytes)
        swapped.replace(child)
    elif method == "mtime_preserved":
        info = child.stat()
        rewritten = old_bytes.replace(b'"review-model"', b'"amended-mode"')
        assert len(rewritten) == len(old_bytes) and rewritten != old_bytes
        child.write_bytes(rewritten)
        os.utime(child, ns=(info.st_atime_ns, info.st_mtime_ns))
    else:
        duplicate = child.parent / "duplicates" / child.name
        duplicate.parent.mkdir()
        duplicate.write_bytes(old_bytes)

    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        blocked = source.refresh(first)
        assert blocked.status == "replaced_needs_confirmation" and blocked.revision is first
        # Duplicate identity is found during canonical discovery. It can cause
        # the root to be converted, but cannot reuse the old staging context.
        assert _observed_calls(spy) == ([str(parent)] if method == "duplicate" else [])
        spy.reset_mock()
        accepted = source.refresh(first, accept_replacement=True)
        assert _observed_calls(spy) == ([str(parent)] if method == "duplicate" else [str(parent), str(child)])
    assert accepted.status == "replaced" and accepted.revision is not None
    _replay(accepted.revision.run, parent)


@pytest.mark.parametrize(("limit", "value"), [
    ("_MAX_CHECKPOINT_BYTES", 12), ("_MAX_MEMBER_INPUT_BYTES", 0), ("_MAX_MEMBERS", 0),
])
def test_checkpoint_budget_falls_back_to_fresh_normalization(tmp_path, monkeypatch, limit, value):
    monkeypatch.setattr(live_codex_members, limit, value)
    parent, child = _copy_family(tmp_path, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and not first._codex_checkpoints
    _append(child, _user_record("codex", child))
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        update = source.refresh(first)
        assert _observed_calls(spy) == [str(parent), str(child)]
    assert update.status == "appended" and update.revision is not None
    assert not update.revision._codex_checkpoints
    _replay(update.revision.run, parent)


def test_checkpoint_encoding_rejects_semantically_changed_json_and_respects_exact_bound():
    assert live_codex_members._encode({"x": ("text",)}, 1_000) is None
    assert live_codex_members._encode({"x": float("nan")}, 1_000) is None
    assert live_codex_members._encode({"x": "\ud83d\ude00"}, 1_000) is None
    object_value = {"x": ["原文", {"k": -1.2}]}
    blob = live_codex_members._encode(object_value, 1_000)
    assert blob is not None and json.loads(blob) == object_value
    assert live_codex_members._encode(object_value, len(blob)) == blob
    assert live_codex_members._encode(object_value, len(blob) - 1) is None


def test_only_accepted_codex_family_state_can_seed_reuse(tmp_path):
    container = tmp_path / "codex"
    container.mkdir()
    parent, child = _copy_family(container, "codex")
    source = LiveSource(parent, include_family=True)
    first = source.refresh().revision
    assert first is not None and len(first._codex_checkpoints) == 2
    other_source = LiveSource(parent, include_family=True)
    with pytest.raises(ValueError, match="different live source"):
        other_source.refresh(first)

    _append(child, _user_record("codex", child))
    with patch.object(codex, "_convert_codex_member", wraps=codex._convert_codex_member) as spy:
        # The same source can be selected by another browser. It must first
        # establish its own accepted snapshot.
        other = source.refresh().revision
        assert other is not None
        assert _observed_calls(spy) == [str(parent), str(child)]
        spy.reset_mock()
        update = source.refresh(first)
        assert update.revision is not None and _observed_calls(spy) == [str(child)]
        spy.reset_mock()
        assert tv.load(parent).sha256 == update.revision.run.sha256
        assert _observed_calls(spy) == [str(parent), str(child)]

    with patch.object(live_codex_members, "_encode", side_effect=AssertionError("wrong adapter tried to checkpoint")):
        single = LiveSource(parent).refresh().revision
        assert single is not None and not single._codex_checkpoints
        alternate = tmp_path / "claude"
        alternate.mkdir()
        claude, _ = _copy_family(alternate, "claude_code")
        family = LiveSource(claude, include_family=True).refresh().revision
        assert family is not None and not family._codex_checkpoints
        assert family.run.metrics["tokens"]["total"] == 323
