"""Following a selected saved file publishes verified, immutable observations."""

from __future__ import annotations

import codecs
import hashlib
import json
import os
from pathlib import Path
import shutil
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz import _fileio, plugins
from agent_trajviz._fileio import SourceReadError
from agent_trajviz.insight import loaders
from agent_trajviz.insight.live_source import LiveSource
from tests.test_claude_native import make_tree, record


FIXTURES = Path(__file__).parent / "fixtures"


def _jsonl(events: list[dict], *, separator: str = "\n") -> bytes:
    return (separator.join(json.dumps(event, ensure_ascii=False) for event in events) + separator).encode("utf-8")


_UTF16 = {"le": (codecs.BOM_UTF16_LE, "utf-16-le"), "be": (codecs.BOM_UTF16_BE, "utf-16-be")}


def _utf16(records: bytes, order: str, *, bom: bool = True) -> bytes:
    """UTF-8 *records* as UTF-16 in *order*; only the start of a file carries the BOM."""
    mark, codec = _UTF16[order]
    return (mark if bom else b"") + records.decode("utf-8").encode(codec)


def _codex_event(second: int, kind: str, payload: dict) -> dict:
    return {"type": kind, "timestamp": f"2026-01-01T00:00:{second:02d}Z", "payload": payload}


def _codex_events() -> list[dict]:
    return [
        _codex_event(0, "session_meta", {"id": "live-session", "cwd": "/workspace", "model": "test-model"}),
        _codex_event(1, "response_item", {"type": "message", "role": "user",
                                         "content": [{"type": "input_text", "text": "Inspect parsing"}]}),
        _codex_event(2, "response_item", {"type": "message", "role": "assistant",
                                         "content": [{"type": "output_text", "text": "Working on parsing"}]}),
    ]


def _pi_events() -> list[dict]:
    return [
        {"type": "session", "version": 3, "id": "live-pi", "cwd": "/workspace",
         "timestamp": "2026-01-01T00:00:00Z"},
        {"type": "message", "id": "user-1", "timestamp": "2026-01-01T00:00:01Z",
         "message": {"role": "user", "content": [{"type": "text", "text": "Inspect parsing"}]}},
        {"type": "message", "id": "assistant-1", "parentId": "user-1",
         "timestamp": "2026-01-01T00:00:02Z", "message": {
             "role": "assistant", "content": [{"type": "toolCall", "id": "call-1", "name": "read",
                                                  "arguments": {"path": "/workspace/parser.py"}}],
             "stopReason": "toolUse", "usage": {"input": 10, "output": 2, "totalTokens": 12}}},
    ]


def _native_events(native_format: str) -> list[dict]:
    return {
        "codex": _codex_events(),
        "claude_code": [record("user", "Inspect parsing", 1),
                        record("assistant", [{"type": "text", "text": "Inspecting"}], 2)],
        "pi": _pi_events(),
    }[native_format]


@pytest.mark.parametrize("native_format", ["codex", "claude_code", "pi"])
def test_open_native_stream_records_actual_source_identity(tmp_path, native_format):
    source = tmp_path / "session.jsonl"
    data = _jsonl(_native_events(native_format))
    source.write_bytes(data)

    observed = LiveSource(source).refresh()

    assert observed.status == "opened"
    revision = observed.revision
    assert revision is not None
    assert revision.number == 1
    assert revision.byte_size == len(data)
    assert revision.sha256 == hashlib.sha256(data).hexdigest() == revision.run.sha256
    info = source.stat()
    assert revision.file_id == (info.st_dev, info.st_ino)
    assert revision.run.format == native_format
    assert len(revision.run.steps) == 2
    assert revision.run.steps == tv.load(source).steps


def test_existing_native_fixture_opens_without_collecting_a_child(tmp_path):
    source = tmp_path / "root.jsonl"
    shutil.copyfile(FIXTURES / "codex_current/root.jsonl", source)

    observed = LiveSource(source).refresh()

    assert observed.status == "opened"
    assert observed.revision is not None
    assert observed.revision.run.format == "codex"
    assert len(observed.revision.run.steps) == 2
    assert sum(step["tokens"]["total"] for step in observed.revision.run.steps) == 13


def test_unchanged_observation_reuses_revision_without_normalizing_again(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    os.utime(source, None)

    with patch("agent_trajviz.api._load", side_effect=AssertionError("unchanged bytes must not reparse")):
        second = follower.refresh(first)

    assert second.status == "unchanged"
    assert second.revision is first
    assert second.revision.number == 1


def test_appended_completion_and_usage_amend_an_existing_codex_step(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    frozen_steps = json.dumps(first.run.steps, sort_keys=True)
    assert first.run.steps[-1]["finish"] == ""
    assert first.run.steps[-1]["tokens"]["total"] == 0
    appended = [
        _codex_event(4, "event_msg", {"type": "token_count", "info": {
            "last_token_usage": {"input_tokens": 10, "cached_input_tokens": 4, "output_tokens": 3,
                                 "reasoning_output_tokens": 0, "total_tokens": 13}}}),
        _codex_event(5, "event_msg", {"type": "task_complete"}),
    ]
    with source.open("ab") as handle:
        handle.write(_jsonl(appended))

    observed = follower.refresh(first)

    assert observed.status == "appended"
    revision = observed.revision
    assert revision is not None and revision is not first
    assert revision.number == 2 and revision.file_id == first.file_id
    assert len(revision.run.steps) == len(first.run.steps) == 2
    assert revision.run.steps[-1]["finish"] == "stop"
    assert revision.run.steps[-1]["duration"] == 3.0
    assert revision.run.steps[-1]["tokens"]["total"] == 13
    assert revision.run.steps == tv.load(source).steps
    assert json.dumps(first.run.steps, sort_keys=True) == frozen_steps


def test_appended_claude_block_updates_cumulative_usage_without_duplicate_response(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl([
        record("user", "Inspect parsing", 1),
        record("assistant", [{"type": "text", "text": "First block"}], 2, mid="response-1"),
    ]))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    assert first.run.steps[-1]["tokens"]["total"] == 37
    final = record("assistant", [{"type": "text", "text": "Final block"}], 3, mid="response-1")
    final["message"]["usage"]["output_tokens"] = 9
    with source.open("ab") as handle:
        handle.write(_jsonl([final]))

    observed = follower.refresh(first)

    assert observed.status == "appended"
    assert observed.revision is not None
    assert len(observed.revision.run.steps) == 2
    assert observed.revision.run.steps[-1]["tokens"]["total"] == 41
    assert [part["text"] for part in observed.revision.run.steps[-1]["parts"] if part["type"] == "text"] == [
        "First block", "Final block",
    ]
    assert observed.revision.run.steps == tv.load(source).steps
    assert first.run.steps[-1]["tokens"]["total"] == 37


def test_appended_pi_result_amends_the_earlier_tool_call(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_pi_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    first_call = first.run.steps[-1]["tool_calls"][0]
    assert first_call["status"] == "unknown"
    with source.open("ab") as handle:
        handle.write(_jsonl([{
            "type": "message", "id": "result-1", "parentId": "assistant-1",
            "timestamp": "2026-01-01T00:00:03Z", "message": {
                "role": "toolResult", "toolCallId": "call-1", "toolName": "read", "isError": False,
                "content": [{"type": "text", "text": "def parse(): pass"}]},
        }]))

    observed = follower.refresh(first)

    assert observed.status == "appended" and observed.revision is not None
    assert len(observed.revision.run.steps) == 2
    updated = observed.revision.run.steps[-1]["tool_calls"][0]
    assert updated["status"] == "success" and updated["output"] == "def parse(): pass"
    assert updated["tool_id"] == first_call["tool_id"] == "call-1"
    assert first_call["status"] == "unknown"
    assert observed.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("tail", [b'{"type":', b'{"type":"event_msg","payload":{"type":"task_complete"}}'])
def test_incomplete_or_unterminated_tail_keeps_the_last_accepted_snapshot(tmp_path, tail):
    source = tmp_path / "session.jsonl"
    baseline = _jsonl(_codex_events())
    source.write_bytes(baseline)
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(tail)

    observed = follower.refresh(first)

    assert observed.status == "pending_tail" and observed.revision is first
    assert first.byte_size == len(baseline)
    assert first.sha256 == hashlib.sha256(baseline).hexdigest()
    assert first.run.steps[-1]["finish"] == ""


def test_tail_completion_publishes_once_after_the_record_terminator(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    complete = _jsonl([_codex_event(5, "event_msg", {"type": "task_complete"})])
    with source.open("ab") as handle:
        handle.write(complete[:-1])
    assert follower.refresh(first).revision is first
    with source.open("ab") as handle:
        handle.write(b"\n")

    accepted = follower.refresh(first)

    assert accepted.status == "appended" and accepted.revision is not None
    assert accepted.revision.number == 2
    assert accepted.revision.run.steps[-1]["finish"] == "stop"
    assert follower.refresh(accepted.revision).status == "unchanged"


def test_split_utf8_tail_is_not_repaired_or_published_prematurely(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    appended = _jsonl([_codex_event(5, "response_item", {"type": "message", "role": "user",
                       "content": [{"type": "input_text", "text": "检查中文与🧭"}]})])
    split = appended.index("中".encode()) + 1
    with source.open("ab") as handle:
        handle.write(appended[:split])
    pending = follower.refresh(first)
    assert pending.status == "pending_tail" and pending.revision is first
    with source.open("ab") as handle:
        handle.write(appended[split:])

    complete = follower.refresh(first)

    assert complete.status == "appended" and complete.revision is not None
    assert complete.revision.run.steps[-1]["text_preview"] == "检查中文与🧭"
    assert complete.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("order", ["le", "be"])
@pytest.mark.parametrize("native_format", ["codex", "claude_code", "pi"])
def test_bom_marked_utf16_session_opens_like_a_direct_load(tmp_path, native_format, order):
    source = tmp_path / "session.jsonl"
    data = _utf16(_jsonl(_native_events(native_format)), order)
    source.write_bytes(data)

    observed = LiveSource(source).refresh()

    assert observed.status == "opened" and observed.revision is not None
    assert observed.revision.byte_size == len(data)
    assert observed.revision.sha256 == hashlib.sha256(data).hexdigest() == observed.revision.run.sha256
    assert observed.revision.run.format == native_format
    assert len(observed.revision.run.steps) == 2
    assert observed.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("order", ["le", "be"])
def test_utf16_append_without_a_second_bom_matches_saved_replay(tmp_path, order):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_utf16(_jsonl(_codex_events()), order))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None and first.run.steps[-1]["finish"] == ""
    with source.open("ab") as handle:
        handle.write(_utf16(_jsonl([_codex_event(5, "event_msg", {"type": "task_complete"})]), order, bom=False))

    observed = follower.refresh(first)

    assert observed.status == "appended" and observed.revision is not None
    assert observed.revision.number == 2 and observed.revision.file_id == first.file_id
    assert observed.revision.run.steps[-1]["finish"] == "stop"
    assert observed.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("order", ["le", "be"])
@pytest.mark.parametrize("cut", ["code unit", "surrogate pair", "terminator"])
def test_incomplete_utf16_tail_keeps_the_last_accepted_snapshot(tmp_path, order, cut):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_utf16(_jsonl(_codex_events()), order))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    line = _jsonl([_codex_event(5, "response_item", {"type": "message", "role": "user",
                   "content": [{"type": "input_text", "text": "检查中文与🧭"}]})])
    appended = _utf16(line, order, bom=False)
    # Every character before the emoji is one two-byte code unit; the emoji is a surrogate pair.
    text = line.decode("utf-8")
    split = {"code unit": 2 * text.index("中") + 1, "surrogate pair": 2 * text.index("🧭") + 2,
             "terminator": len(appended) - 2}[cut]
    with source.open("ab") as handle:
        handle.write(appended[:split])

    pending = follower.refresh(first)

    assert pending.status == "pending_tail" and pending.revision is first
    with source.open("ab") as handle:
        handle.write(appended[split:])
    complete = follower.refresh(first)
    assert complete.status == "appended" and complete.revision is not None
    assert complete.revision.run.steps[-1]["text_preview"] == "检查中文与🧭"
    assert complete.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("order", ["le", "be"])
@pytest.mark.parametrize("malformed", ['{"type": broken}\n', "\udc00\n"], ids=["json", "unpaired surrogate"])
def test_terminated_invalid_utf16_record_never_publishes(tmp_path, order, malformed):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_utf16(_jsonl(_codex_events()), order))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(malformed.encode(_UTF16[order][1], "surrogatepass"))

    observed = follower.refresh(first)

    assert observed.status == "invalid_record" and observed.revision is first


@pytest.mark.parametrize("order", ["le", "be"])
def test_utf16_bom_without_records_waits_then_opens(tmp_path, order):
    source = tmp_path / "session.jsonl"
    mark, codec = _UTF16[order]
    source.write_bytes(mark)
    follower = LiveSource(source)
    assert follower.refresh().status == "waiting_for_records"
    with source.open("ab") as handle:
        handle.write("\n\r\n  \n".encode(codec))
    assert follower.refresh().status == "waiting_for_records"
    with source.open("ab") as handle:
        handle.write(_utf16(_jsonl(_codex_events()), order, bom=False))

    opened = follower.refresh()

    assert opened.status == "opened" and opened.revision is not None
    assert opened.revision.run.steps == tv.load(source).steps


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r"])
def test_unicode_separators_in_strings_are_not_record_boundaries(tmp_path, separator):
    source = tmp_path / "session.jsonl"
    events = _codex_events()
    events[-1]["payload"]["content"][0]["text"] = "before\u0085middle\u2028more\u2029after"
    source.write_bytes(_jsonl(events, separator=separator))

    observed = LiveSource(source).refresh()

    assert observed.status == "opened" and observed.revision is not None
    assert observed.revision.run.steps[-1]["text_preview"] == "before\u0085middle\u2028more\u2029after"


@pytest.mark.parametrize("initial", [b"", b"\n\r\n  \n"])
def test_empty_source_waits_without_fabricating_a_revision(tmp_path, initial):
    source = tmp_path / "session.jsonl"
    source.write_bytes(initial)
    observed = LiveSource(source).refresh()
    assert observed.status == "waiting_for_records" and observed.revision is None


def test_header_only_source_waits_then_opens_when_steps_arrive(tmp_path):
    source = tmp_path / "session.jsonl"
    events = _codex_events()
    source.write_bytes(_jsonl(events[:1]))
    follower = LiveSource(source)
    assert follower.refresh().status == "waiting_for_records"
    with source.open("ab") as handle:
        handle.write(_jsonl(events[1:]))
    opened = follower.refresh()
    assert opened.status == "opened" and opened.revision is not None
    assert len(opened.revision.run.steps) == 2


def test_same_size_rewrite_with_restored_mtime_requires_confirmation(tmp_path):
    source = tmp_path / "session.jsonl"
    baseline = _jsonl(_codex_events())
    source.write_bytes(baseline)
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    info = source.stat()
    modified = baseline.replace(b"Working on parsing", b"Changed in parsing")
    assert len(modified) == len(baseline)
    source.write_bytes(modified)
    os.utime(source, ns=(info.st_atime_ns, info.st_mtime_ns))

    blocked = follower.refresh(first)
    assert blocked.status == "rewritten_needs_confirmation" and blocked.revision is first
    accepted = follower.refresh(first, accept_replacement=True)
    assert accepted.status == "rewritten" and accepted.revision is not None
    assert accepted.revision.number == 2 and accepted.revision.file_id == first.file_id
    assert accepted.revision.run.steps[-1]["text_preview"] == "Changed in parsing"


def test_larger_file_with_modified_prefix_is_a_rewrite_not_an_append(tmp_path):
    source = tmp_path / "session.jsonl"
    baseline = _jsonl(_codex_events())
    source.write_bytes(baseline)
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    modified = baseline.replace(b"Working on parsing", b"Changed in parsing")
    modified += _jsonl([_codex_event(5, "event_msg", {"type": "task_complete"})])
    source.write_bytes(modified)

    observed = follower.refresh(first)

    assert len(modified) > first.byte_size
    assert observed.status == "rewritten_needs_confirmation" and observed.revision is first
    accepted = follower.refresh(first, accept_replacement=True)
    assert accepted.status == "rewritten" and accepted.revision is not None
    assert accepted.revision.run.steps[-1]["finish"] == "stop"
    assert accepted.revision.run.steps[-1]["text_preview"] == "Changed in parsing"


@pytest.mark.parametrize("separator", ["\n", "\r\n", "\r"])
def test_append_after_each_supported_record_terminator_matches_saved_replay(tmp_path, separator):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events(), separator=separator))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(_jsonl([_codex_event(5, "event_msg", {"type": "task_complete"})], separator=separator))

    observed = follower.refresh(first)

    assert observed.status == "appended" and observed.revision is not None
    assert observed.revision.run.steps[-1]["finish"] == "stop"
    assert observed.revision.run.steps == tv.load(source).steps


def test_truncation_requires_confirmation_and_does_not_reuse_old_rows(tmp_path):
    source = tmp_path / "session.jsonl"
    events = _codex_events()
    source.write_bytes(_jsonl(events))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    source.write_bytes(_jsonl(events[:2]))

    blocked = follower.refresh(first)
    assert blocked.status == "truncated_needs_confirmation" and blocked.revision is first
    accepted = follower.refresh(first, accept_replacement=True)
    assert accepted.status == "truncated" and accepted.revision is not None
    assert accepted.revision.number == 2
    assert len(accepted.revision.run.steps) == 1 and accepted.revision.run.steps[0]["role"] == "user"
    assert len(first.run.steps) == 2


@pytest.mark.parametrize("same_content", [False, True])
def test_atomic_replacement_requires_confirmation_even_for_identical_bytes(tmp_path, same_content):
    source = tmp_path / "session.jsonl"
    data = _jsonl(_codex_events())
    source.write_bytes(data)
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(data if same_content else data.replace(b"Working", b"Changed"))
    replacement.replace(source)

    blocked = follower.refresh(first)
    assert blocked.status == "replaced_needs_confirmation" and blocked.revision is first
    accepted = follower.refresh(first, accept_replacement=True)
    assert accepted.status == "replaced" and accepted.revision is not None
    assert accepted.revision.file_id != first.file_id
    assert accepted.revision.number == 2
    assert (accepted.revision.sha256 == first.sha256) is same_content


@pytest.mark.parametrize("malformed", [b'{"type": broken}\n', b'[]\n', b'null\n', b'17\n', b'"not an event"\n'])
def test_malformed_terminated_append_never_publishes_or_leaks_record_content(tmp_path, malformed):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(malformed)

    observed = follower.refresh(first)

    assert observed.status == "invalid_record" and observed.revision is first
    assert str(source) not in repr(observed)
    assert "Working on parsing" not in repr(observed)


def test_corrupt_interior_record_is_not_skipped_even_after_confirmation(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    source.write_bytes(_jsonl(_codex_events()[:1]) + b'{"type":broken}\n' + _jsonl(_codex_events()[1:]))
    assert follower.refresh(first).status == "rewritten_needs_confirmation"
    observed = follower.refresh(first, accept_replacement=True)
    assert observed.status == "invalid_record" and observed.revision is first


def test_portable_export_is_not_promoted_to_native_live_stream(tmp_path):
    source = tmp_path / "session.jsonl"
    exported = tv.Trajectory.from_steps(
        [{"role": "user", "text_preview": "Saved request"}, {"role": "assistant", "text_preview": "Saved answer"}],
        format="codex", sha256="a" * 64,
    ).to_dict()
    source.write_bytes(_jsonl([exported]))
    observed = LiveSource(source).refresh()
    assert observed.status in {"invalid_record", "unsupported_source"}
    assert observed.revision is None


def test_object_dump_with_jsonl_suffix_is_not_a_native_follow_source(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl([{"info": {"id": "saved"}, "messages": [{"info": {"role": "user"},
                              "parts": [{"type": "text", "text": "Saved dump"}]}]}]))
    observed = LiveSource(source).refresh()
    assert observed.status == "unsupported_source" and observed.revision is None


def test_private_names_are_rejected_before_source_bytes_are_read(tmp_path):
    for name in (".env.jsonl", "auth.jsonl", ".hidden.jsonl"):
        source = tmp_path / name
        source.write_bytes(_jsonl(_codex_events()))
        with (patch.object(_fileio.os, "read", side_effect=AssertionError("private bytes read")),
              pytest.raises(SourceReadError) as error):
            LiveSource(source)
        assert error.value.code == "scope_unavailable"
        assert str(source) not in str(error.value)


@pytest.mark.parametrize("name", ["session.json", "session.zip", "session.jsonl.zstd"])
def test_non_jsonl_sources_are_not_implicitly_followed(tmp_path, name):
    source = tmp_path / name
    source.write_bytes(_jsonl(_codex_events()))
    with pytest.raises(SourceReadError) as error:
        LiveSource(source)
    assert error.value.code == "scope_unavailable"


@pytest.mark.parametrize("ancestor", [False, True])
def test_symbolic_links_never_grant_source_access(tmp_path, ancestor):
    actual = tmp_path / "actual"
    actual.mkdir()
    source = actual / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    linked = tmp_path / ("linked" if ancestor else "linked.jsonl")
    try:
        linked.symlink_to(actual if ancestor else source, target_is_directory=ancestor)
    except OSError:
        pytest.skip("Creating symbolic links is unavailable on this platform")
    selected = linked / source.name if ancestor else linked
    with patch.object(_fileio.os, "read", side_effect=AssertionError("linked target bytes read")):
        observed = LiveSource(selected).refresh()
    assert observed.status == "scope_unavailable" and observed.revision is None


def test_exact_file_scope_does_not_read_available_claude_child_files(tmp_path, monkeypatch):
    source, child = make_tree(tmp_path)
    assert {step["agent"] for step in tv.load(source).steps} == {"", "a"}
    child_info = child.stat()
    child_id = child_info.st_dev, child_info.st_ino
    original_read = os.read
    identities = []

    def read(descriptor, size):
        info = os.fstat(descriptor)
        identity = info.st_dev, info.st_ino
        assert identity != child_id, "unselected child bytes were read"
        identities.append(identity)
        return original_read(descriptor, size)

    monkeypatch.setattr(_fileio.os, "read", read)
    observed = LiveSource(source).refresh()
    assert observed.status == "opened" and observed.revision is not None
    assert {step["agent"] for step in observed.revision.run.steps} == {""}
    info = source.stat()
    assert identities and set(identities) == {(info.st_dev, info.st_ino)}


def test_file_only_claude_snapshot_does_not_call_unread_child_files_unavailable(tmp_path):
    source, child = make_tree(tmp_path)
    assert not tv.load(source).warnings

    observed = LiveSource(source).refresh()

    assert observed.status == "opened" and observed.revision is not None
    assert list(observed.revision.run.warnings) == [
        "Sub-agent a was referenced; transcripts outside the selected file were not read.",
    ]
    # A direct load that looked for the child and found nothing keeps saying so.
    child.unlink()
    assert list(tv.load(source).warnings) == ["Sub-agent a was referenced but its transcript is unavailable."]


def test_file_only_claude_inline_progress_does_not_claim_the_child_log_is_absent(tmp_path):
    source = tmp_path / "session-1.jsonl"
    snapshot = record("assistant", [{"type": "text", "text": "Child answer"}], 3, agent="a")
    source.write_bytes(_jsonl([
        record("user", "Investigate the parser", 0),
        record("assistant", [{"type": "tool_use", "id": "spawn-a", "name": "Agent",
                              "input": {"prompt": "Inspect parsing"}}], 1),
        {"type": "progress", "sessionId": "session-1", "parentToolUseID": "spawn-a",
         "timestamp": "2026-01-01T00:00:04Z", "data": {"type": "agent_progress", "agentId": "a", "message": snapshot}},
    ]))

    observed = LiveSource(source).refresh()

    assert observed.status == "opened" and observed.revision is not None
    assert {step["agent"] for step in observed.revision.run.steps} == {"", "a"}
    assert list(observed.revision.run.warnings) == [
        "Sub-agent a was loaded from inline progress snapshots only; "
        "transcripts outside the selected file were not read.",
    ]
    assert list(tv.load(source).warnings) == [
        "Sub-agent a has no complete child log; loaded inline progress snapshots only.",
    ]


def test_file_only_codex_snapshot_reports_unread_child_rollouts(tmp_path):
    folder = tmp_path / "capture"
    shutil.copytree(FIXTURES / "codex_current", folder)
    source = folder / "root.jsonl"
    direct = tv.load(source)
    assert len(direct.steps) == 4 and not direct.warnings

    observed = LiveSource(source).refresh()

    assert observed.status == "opened" and observed.revision is not None
    assert len(observed.revision.run.steps) == 2
    assert list(observed.revision.run.warnings) == [
        "Codex delegation was recorded; child rollouts outside the selected file were not read.",
    ]
    plain = tmp_path / "plain.jsonl"
    plain.write_bytes(_jsonl(_codex_events()))
    without_delegation = LiveSource(plain).refresh().revision
    assert without_delegation is not None and not without_delegation.run.warnings


def test_follow_does_not_execute_registered_format_callbacks_or_processes(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    with (patch.object(plugins, "registered_format", side_effect=AssertionError("plugin callback")),
          patch.object(plugins, "registered_formats", side_effect=AssertionError("entrypoints")),
          patch("subprocess.Popen", side_effect=AssertionError("process launch")),
          patch("socket.create_connection", side_effect=AssertionError("network connection"))):
        observed = LiveSource(source).refresh()
    assert observed.status == "opened" and observed.revision is not None


def test_status_does_not_serialize_raw_native_text_or_source_paths(tmp_path, caplog):
    source = tmp_path / "recording.jsonl"
    sentinel = "SYNTHETIC-SENSITIVE-MESSAGE-DO-NOT-LOG"
    events = _codex_events()
    events[-1]["payload"]["content"][0]["text"] = sentinel
    source.write_bytes(_jsonl(events))
    follower = LiveSource(source)
    opened = follower.refresh()
    assert opened.revision is not None
    assert opened.revision.run.steps[-1]["text_preview"] == sentinel
    unchanged = follower.refresh(opened.revision)
    with source.open("ab") as handle:
        handle.write(b'{"message":"' + sentinel.encode() + b'",bad}\n')
    invalid = follower.refresh(opened.revision)

    for status in (opened, unchanged, invalid):
        assert sentinel not in repr(status)
        assert str(source) not in repr(status)
    assert sentinel not in caplog.text and str(source) not in caplog.text
    assert invalid.status == "invalid_record" and invalid.revision is opened.revision


def test_identical_recordings_and_separate_observers_have_distinct_capabilities(tmp_path):
    source = tmp_path / "session.jsonl"
    duplicate = tmp_path / "duplicate.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    shutil.copyfile(source, duplicate)
    first_source, same_path, other_path = LiveSource(source), LiveSource(source), LiveSource(duplicate)
    first, second, third = first_source.refresh().revision, same_path.refresh().revision, other_path.refresh().revision
    assert first is not None and second is not None and third is not None
    assert first.sha256 == second.sha256 == third.sha256
    assert first.file_id == second.file_id != third.file_id
    assert len({first.source_id, second.source_id, third.source_id}) == 3
    for observer in (same_path, other_path):
        with pytest.raises(ValueError, match="different live source"):
            observer.refresh(first)
    assert first_source.refresh(first).status == "unchanged"


def test_disappearing_source_keeps_its_last_accepted_revision(tmp_path):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    source.unlink()
    missing = follower.refresh(first)
    assert missing.status == "source_missing" and missing.revision is first


@pytest.mark.parametrize("stage", ["normalization", "native loader"])
def test_append_during_normalization_publishes_the_verified_snapshot(tmp_path, monkeypatch, stage):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(_jsonl([_codex_event(4, "event_msg", {"type": "task_complete"})]))
    verified = source.read_bytes()
    expected_steps = tv.load(source).steps
    late = _jsonl([_codex_event(5, "response_item", {"type": "message", "role": "user",
                                                     "content": [{"type": "input_text", "text": "Late request"}]})])
    owner, name = (tv.api, "_load") if stage == "normalization" else (loaders, "load_trajectory")
    original = getattr(owner, name)

    def append_then_load(*args, **kwargs):
        with source.open("ab") as handle:
            handle.write(late)
        return original(*args, **kwargs)

    monkeypatch.setattr(owner, name, append_then_load)
    observed = follower.refresh(first)
    monkeypatch.setattr(owner, name, original)

    assert observed.status == "appended" and observed.revision is not None
    assert observed.revision.byte_size == len(verified)
    assert observed.revision.sha256 == hashlib.sha256(verified).hexdigest()
    assert observed.revision.run.steps == expected_steps
    following = follower.refresh(observed.revision)
    assert following.status == "appended" and following.revision is not None
    assert following.revision.byte_size == len(verified) + len(late)
    assert following.revision.run.steps[-1]["text_preview"] == "Late request"
    assert following.revision.run.steps == tv.load(source).steps


def test_replacement_during_normalization_is_reported_by_the_next_refresh(tmp_path, monkeypatch):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(_jsonl([_codex_event(4, "event_msg", {"type": "task_complete"})]))
    verified = source.read_bytes()
    original_load = tv.api._load

    def replace_then_load(*args, **kwargs):
        replacement = tmp_path / "replacement.jsonl"
        replacement.write_bytes(_jsonl(_codex_events()[:2]))
        replacement.replace(source)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(tv.api, "_load", replace_then_load)
    observed = follower.refresh(first)
    monkeypatch.setattr(tv.api, "_load", original_load)

    assert observed.status == "appended" and observed.revision is not None
    assert observed.revision.sha256 == hashlib.sha256(verified).hexdigest()
    assert observed.revision.file_id == first.file_id
    blocked = follower.refresh(observed.revision)
    assert blocked.status == "replaced_needs_confirmation" and blocked.revision is observed.revision


def test_live_refresh_verifies_the_disk_only_during_its_initial_read(tmp_path, monkeypatch):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(_jsonl([_codex_event(4, "event_msg", {"type": "task_complete"})]))
    original = _fileio.SourceReadScope._verify
    calls = []

    def verify(self, path, entry):
        calls.append("descriptor" in entry)
        return original(self, path, entry)

    monkeypatch.setattr(_fileio.SourceReadScope, "_verify", verify)
    observed = follower.refresh(first)

    assert observed.status == "appended"
    # The single check holds the descriptor the bytes were read from.
    assert calls == [True]


def test_change_during_the_initial_read_is_still_rejected(tmp_path, monkeypatch):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    follower = LiveSource(source)
    first = follower.refresh().revision
    assert first is not None
    with source.open("ab") as handle:
        handle.write(_jsonl([_codex_event(4, "event_msg", {"type": "task_complete"})]))
    original_read = os.read
    appended = []

    def read(descriptor, size):
        chunk = original_read(descriptor, size)
        if chunk and not appended:
            appended.append(True)
            with source.open("ab") as handle:
                handle.write(_jsonl([_codex_event(5, "event_msg", {"type": "task_complete"})]))
        return chunk

    monkeypatch.setattr(_fileio.os, "read", read)
    observed = follower.refresh(first)

    assert appended
    assert observed.status == "changed_during_read" and observed.revision is first


def test_read_failure_inside_the_loader_is_not_reported_as_an_unsupported_source(tmp_path, monkeypatch):
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(_codex_events()))
    outside = tmp_path / "outside.jsonl"
    outside.write_bytes(_jsonl(_codex_events()))

    def load_outside_scope(*_args, **_kwargs):
        # Format loaders turn read errors into an error result, as they do for
        # a scope violation raised while they read.
        try:
            _fileio.open_source(outside)
        except SourceReadError:
            pass
        return {"_error": "Could not read this file as a trajectory."}

    monkeypatch.setattr(loaders, "load_trajectory", load_outside_scope)
    observed = LiveSource(source).refresh()

    assert observed.status == "scope_unavailable" and observed.revision is None


def test_selected_source_limit_is_checked_before_reading_bytes(tmp_path, monkeypatch):
    source = tmp_path / "session.jsonl"
    data = _jsonl(_codex_events())
    source.write_bytes(data)
    monkeypatch.setattr("agent_trajviz.insight.loaders.MAX_SELECTED_SOURCE_BYTES", len(data) - 1)
    with patch.object(_fileio.os, "read", side_effect=AssertionError("oversized source read")):
        observed = LiveSource(source).refresh()
    assert observed.status == "size_limit" and observed.revision is None
