"""Claude Code's native session JSONL records → internal trajectory.

Session files contain transcript messages alongside bookkeeping records. Child
transcripts are supplied by the loader; inline ``agent_progress`` messages are a
fallback when the corresponding child file is unavailable. No session-export
package or nonstandard envelope is required.
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter

from ..native_evidence import capture_step_fields, capture_tool_fields, field_evidence
from .common import _iso_to_epoch_ms, as_text
from .sniff import _looks_like_claude_code_events


_USAGE_FIELDS = {
    "input_tokens": "Input Tokens",
    "output_tokens": "Output Tokens",
    "cache_read_input_tokens": "Cache Read",
    "cache_creation_input_tokens": "Cache Write",
}
_USAGE_ALIASES = {
    "input_tokens": "input", "output_tokens": "output", "cache_read_input_tokens": "cache_read",
    "cache_creation_input_tokens": "cache_write",
}


def _cc_source_ref(record: dict, *, call_id: str = "") -> dict:
    ref = {"raw_index": record.get("_source_index"),
           "session_id": as_text(record.get("sessionId")) or None,
           "message_id": as_text(_message(record).get("id")) or as_text(record.get("uuid")) or None}
    if call_id:
        ref["call_id"] = call_id
    return {key: value for key, value in ref.items() if value is not None
            and (type(value) is int and 0 <= value <= 2**53 - 1
                 or isinstance(value, str) and len(value) <= 4096)}


def _cc_step_evidence(entry: dict, parts: list[dict]) -> dict:
    """Capture presence before Anthropic's missing counters become numeric zero."""
    usage = entry.get("usage")
    usage = usage if isinstance(usage, dict) else {}
    tokens = {target: usage[source] for source, target in _USAGE_ALIASES.items() if source in usage}
    given = {"tokens": tokens, "parts": parts}
    if entry.get("first_ms") is not None:
        given["time_created_ms"] = entry["first_ms"]
    evidence = capture_step_fields(given, format_id="claude-code")
    visible = any(isinstance(item.get("text") if item.get("type") == "text" else item.get("thinking"), str)
                  for item in entry.get("content", []) if item.get("type") in {"text", "thinking"})
    if entry.get("compaction"):
        visible = isinstance(entry["record"].get("content"), str)
    content_refs = entry.get("content_source_refs", []) if visible else []
    evidence["text"] = field_evidence(
        "partial" if len(content_refs) > 256 else "observed" if visible else "unavailable",
        basis="claude-code.message_content",
        reason=("Source references are limited to the first 256 native records." if len(content_refs) > 256
                else None if visible else "No visible text was recorded; redacted thinking is not an observed empty string."),
        source_refs=content_refs[:256],
    )
    refs = [entry.get("usage_source_ref") or _cc_source_ref(entry["record"])]
    available = [key for key in tokens if type(tokens[key]) in (int, float)
                 and math.isfinite(tokens[key]) and tokens[key] >= 0]
    if available:
        complete = len(available) == len(_USAGE_ALIASES)
        evidence["tokens.total"] = field_evidence(
            "derived" if complete else "partial", basis="claude-code.usage_component_sum",
            reason=None if complete else "The total sums available disjoint counters; other components were not reported.",
            source_refs=refs,
        )
    evidence["tokens.reasoning"] = field_evidence(
        "unavailable", basis="claude-code.usage",
        reason="Thinking tokens are included in output; a separate reasoning counter was not recorded.",
    )
    for key, fact in evidence.items():
        if key.startswith("tokens.") and fact["status"] != "unavailable" and not fact["source_refs"]:
            fact["source_refs"] = refs
    return evidence


def _cc_token_value(value: object) -> int | float:
    """Accept finite reported token counts without coercing malformed values."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return value if math.isfinite(value) else 0


def _cc_extract_usage(usage: dict | None) -> dict:
    """Anthropic input, cache reads and cache creation are disjoint counts.

    Thinking tokens are included in output, but their count is not separately
    reported. Omit ``reasoning`` instead of inventing a measured zero.
    """
    usage = usage if isinstance(usage, dict) else {}
    inp = _cc_token_value(usage.get("input_tokens"))
    out = _cc_token_value(usage.get("output_tokens"))
    read = _cc_token_value(usage.get("cache_read_input_tokens"))
    write = _cc_token_value(usage.get("cache_creation_input_tokens"))
    return {"total": inp + out + read + write, "input": inp, "output": out,
            "cache": {"read": read, "write": write}}


def _cc_build_step(parts: list, *, role: str, usage: dict | None = None,
                   timestamp_ms: int | None = None, model: str = "",
                   finish: str = "", agent: str = "", message_id: str = "",
                   step_id: str = "", parent_id: str = "", cwd: str = "",
                   tool_calls: list | None = None,
                   error_count: int | None = None,
                   has_reasoning: bool | None = None,
                   text_preview: str = "", session_id: str = "",
                   source_path: str = "") -> dict:
    """Build a normalized step; explicit flags distinguish main and child."""
    calls = tool_calls if tool_calls is not None else [
        p for p in parts if p.get("type") == "tool_call"]
    usage = usage if usage is not None else _cc_extract_usage(None)
    return {
        "role": role,
        "tokens": {"total": usage["total"], "input": usage["input"],
                   "output": usage["output"], "cache_read": usage["cache"]["read"],
                   "cache_write": usage["cache"]["write"]},
        "duration": None, "parts": parts, "tool_calls": calls,
        "tool_call_count": len(calls),
        "error_count": (sum(c.get("status") == "error" for c in calls)
                        if error_count is None else error_count),
        "has_reasoning": (any(p.get("type") == "reasoning" for p in parts)
                          if has_reasoning is None else has_reasoning),
        "text_preview": text_preview, "finish": finish or "", "model_id": model,
        "provider_id": "anthropic", "time_created_ms": timestamp_ms,
        "time_completed_ms": None, "agent": agent, "is_sub_agent": bool(agent),
        "mode": "", "message_id": message_id, "id": step_id,
        "parent_id": parent_id, "session_id": session_id, "cwd": cwd, "root": "",
        "source_path": source_path,
        "parent_session_id": "", "parent_agent_id": "", "session_depth": 0,
        "session_title": "", "message_type": "", "is_compaction_checkpoint": False,
        "compaction_reason": "", "summary": False, "_metrics_unavailable_fields": [],
    }


def _content_list(content: object) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return [item for item in content if isinstance(item, dict)] if isinstance(content, list) else []


def _signature(value: object) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, default=str)


def _message(record: dict) -> dict:
    message = record.get("message")
    return message if isinstance(message, dict) else {}


def _is_interruption_marker(record: dict) -> bool:
    """Claude's interruption control message is not a new user request."""
    if record.get("type") != "user":
        return False
    content = _content_list(_message(record).get("content"))
    return (len(content) == 1 and content[0].get("type") == "text"
            and content[0].get("text") in {
                "[Request interrupted by user]", "[Request interrupted by user for tool use]",
            })


def _output_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            as_text(item.get("text")) if isinstance(item, dict) and item.get("type") == "text"
            else _signature(item) for item in content)
    return "" if content is None else _signature(content)


def _timestamp(record: dict) -> int | None:
    return _iso_to_epoch_ms(record.get("timestamp"))


def _ordered(records: list[dict]) -> list[dict]:
    """Sort timestamped records stably; untimed records retain nearby order."""
    carried = None
    ordered = []
    for index, record in enumerate(records):
        ts = _timestamp(record)
        if ts is not None:
            carried = ts
        ordered.append((carried if carried is not None else float("-inf"), index, record))
    return [record for _, _, record in sorted(ordered, key=lambda item: item[:2])]


def _merge_messages(records: list[dict]) -> list[dict]:
    """Merge split assistant blocks and discard repeated transcript records.

    The usage on each block describes the same response, often cumulatively.
    Only the last usage snapshot is counted, and repeated blocks are not added
    twice when a transcript contains snapshots of the same message.
    """
    groups: dict[tuple, dict] = {}
    uuid_groups: dict[str, tuple] = {}
    seen_records: set[str] = set()
    merged = []
    latest_ms = None
    pending_requests: dict[str, list[dict] | None] = {}

    def captured_request_start(record: dict, msg: dict) -> int | None:
        """Pair a capture only with an unambiguous response in this stream.

        Request ids and parent UUIDs, when present, constrain the match. With
        neither, one pending request is sufficient; concurrent captures are
        ambiguous and must not be paired simply by taking the newest stamp.
        """
        sid = as_text(record.get("sessionId"))
        pending = pending_requests.get(sid)
        if pending is None:
            return None
        ids = {as_text(source.get("requestId")) for source in (record, msg)} - {""}
        if len(ids) > 1:
            return None  # Conflicting response identities cannot prove a pair.
        parent = as_text(record.get("parentUuid"))
        matches = []
        for capture in pending:
            identity = as_text(capture.get("id")) or as_text(capture.get("requestId"))
            captured_parent = as_text(capture.get("parentUuid"))
            if ids and identity not in ids:
                continue
            if (parent and captured_parent and parent != captured_parent
                    and parent not in {identity, as_text(capture.get("uuid"))}):
                continue
            matches.append(capture)
        if len(matches) != 1:
            # Without a response identity, an ambiguous set cannot safely be
            # carried over and reassigned to a later response either.
            if not ids:
                pending_requests.pop(sid, None)
            return None
        chosen = matches[0]
        pending.remove(chosen)
        return _timestamp(chosen)

    for raw_index, record in enumerate(_ordered(records)):
        kind = record.get("type")
        sid = as_text(record.get("sessionId"))
        stamp = _timestamp(record)
        if kind == "api-request":
            if stamp is not None:
                pending = pending_requests.setdefault(sid, [])
                if pending is None:
                    continue
                # Pairing is optional timing evidence. Bound ambiguous pending
                # captures rather than scanning an arbitrarily large set for
                # each response in an imported file; a turn boundary resets it.
                if len(pending) >= 128:
                    pending_requests[sid] = None
                    continue
                identity = (as_text(record.get("id")) or as_text(record.get("requestId")),
                            stamp, as_text(record.get("parentUuid")))
                if not any((as_text(item.get("id")) or as_text(item.get("requestId")),
                            _timestamp(item), as_text(item.get("parentUuid"))) == identity for item in pending):
                    pending.append(record)
            continue  # Timing evidence only, never a conversation turn.
        # A preceding transcript stamp is a fallback when no captured request
        # can be paired. Capture stamps never replace this fallback implicitly.
        prior_ms, stamp = latest_ms, _timestamp(record)
        if stamp is not None:
            latest_ms = stamp
        if kind == "user" or (kind == "system" and record.get("subtype") == "compact_boundary"):
            pending_requests.pop(sid, None)
        if kind == "system" and record.get("subtype") == "compact_boundary":
            key = as_text(record.get("uuid")) or _signature(record)
            if key not in seen_records:
                seen_records.add(key)
                merged.append({"record": record, "content": [],
                               "raw_index": record.get("_source_index", raw_index),
                               "first_ms": _timestamp(record), "last_ms": _timestamp(record),
                               "block_times": {}, "compaction": True})
            continue
        if kind not in ("user", "assistant") or not isinstance(record.get("message"), dict):
            continue
        msg = _message(record)
        role = as_text(msg.get("role")) or kind
        if role not in ("user", "assistant"):
            continue
        # UUIDs identify transcript entries; message.id identifies a whole API
        # response that Claude Code may persist one content block at a time.
        mid = as_text(msg.get("id"))
        uuid = as_text(record.get("uuid"))
        key = (role, mid or uuid or ("line", raw_index))
        if uuid:
            # Replayed UUIDs identify the same native entry, even if a damaged
            # replay changes its message ID. Do not turn it into a second step.
            key = uuid_groups.setdefault(uuid, key)
        if key not in groups:
            captured_ms = captured_request_start(record, msg) if role == "assistant" else None
            entry = {"record": dict(record), "content": [],
                     "raw_index": record.get("_source_index", raw_index),
                     "first_ms": _timestamp(record), "last_ms": _timestamp(record),
                     "request_ms": captured_ms if captured_ms is not None else prior_ms,
                     "block_times": {}, "block_refs": {}, "pieces": {}, "role": role,
                     "content_source_refs": [],
                     "usage": None, "finish": "", "model": ""}
            groups[key] = entry
            merged.append(entry)
        entry = groups[key]
        ts = _timestamp(record)
        if ts is not None:
            entry["first_ms"] = min(entry["first_ms"], ts) if entry["first_ms"] is not None else ts
            entry["last_ms"] = max(entry["last_ms"], ts) if entry["last_ms"] is not None else ts
        content = _content_list(msg.get("content"))
        piece_id = uuid or (("inline", mid, _signature(content))
                           if record.get("_inline_progress") and mid else ("line", raw_index))
        entry["pieces"][piece_id] = content
        ref = _cc_source_ref(record)
        if ref not in entry["content_source_refs"]:
            entry["content_source_refs"].append(ref)
        for block in entry["pieces"][piece_id]:
            tid = as_text(block.get("id"))
            if tid and tid not in entry["block_times"]:
                entry["block_times"][tid] = ts
            if tid:
                entry["block_refs"][tid] = {**ref, **({"call_id": tid} if len(tid) <= 4096 else {})}
        if isinstance(msg.get("usage"), dict):
            entry["usage"] = msg["usage"]
            entry["usage_source_ref"] = _cc_source_ref(record)
        entry["finish"] = as_text(msg.get("stop_reason")) or entry["finish"]
        entry["model"] = as_text(msg.get("model")) or entry["model"]
    for entry in merged:
        if entry.get("compaction"):
            entry["uuids"] = [as_text(entry["record"].get("uuid"))]
            continue
        content = []
        tool_positions = {}
        pieces = entry.pop("pieces")
        # Native records merged into this entry can each be a later record's parent.
        entry["uuids"] = [piece for piece in pieces if isinstance(piece, str)]
        for blocks in pieces.values():
            # A full-message snapshot can follow earlier single-block records.
            # A matching prefix is a replay, while identical text blocks from
            # distinct UUIDs remain distinct legitimate content blocks.
            if (len(blocks) > 1 and content and len(blocks) >= len(content)
                    and blocks[:len(content)] == content):
                content = []
                tool_positions = {}
            for block in blocks:
                tool_id = as_text(block.get("id")) if block.get("type") == "tool_use" else ""
                if tool_id and tool_id in tool_positions:
                    content[tool_positions[tool_id]] = block
                else:
                    if tool_id:
                        tool_positions[tool_id] = len(content)
                    content.append(block)
        entry["content"] = content
    return merged


# Claude Code writes these user messages itself: background-task notifications
# and the caveat and output of a slash or `!` shell command. Older transcripts
# identify them only by the tag that opens the message.
_HARNESS_ENVELOPES = (
    "<task-notification>", "<local-command-caveat>", "<local-command-stdout>",
    "<local-command-stderr>", "<bash-stdout>", "<bash-stderr>",
)
_COMMAND_CAVEAT = ("<local-command-caveat>",)
_LOCAL_COMMAND_OUTPUT = ("<local-command-stdout>", "<local-command-stderr>")
_COMMAND_OUTPUT = (*_LOCAL_COMMAND_OUTPUT, "<bash-stdout>", "<bash-stderr>")
_COMMAND_INVOCATIONS = ("<command-name>", "<command-message>")
_SHELL_INPUT = ("<bash-input>",)
# Newer transcripts name the origin of a background-task notification or of a
# CI-monitor continuation. A tuple, because a malformed kind can be unhashable.
_HARNESS_ORIGINS = ("task-notification", "ci-monitor-event", "ci-monitor")
# An app hosting Claude Code continues the session with these messages,
# whatever prompt source it records for them.
_HOST_CONTINUATIONS = ("<ci-monitor-event>",)
# Claude Code records these prompt sources only for text that a person entered.
# A queued prompt can come from the host app instead.
_PERSON_PROMPT_SOURCES = ("typed", "suggestion_accepted")


def _generated_user_entries(entries: list[dict], records: list[dict]) -> set[int]:
    """Positions of merged user entries that Claude Code wrote, not a person.

    Newer transcripts record that in a metadata flag, a system prompt source or
    a harness origin. Older ones lack these fields and mark the entries only
    with an opening tag. A slash or ``!`` shell command that a person runs
    starts a task only when it prompts the model, and Claude Code writes a
    caveat just before one that does not. Without a caveat, a command is local
    when the model does not answer it. A slash command must also show output,
    because an interrupted prompt command has neither output nor a reply.
    """
    # Local command output can be a system row, which is not a merged entry.
    # Its parent is the command that printed it.
    echoed = {as_text(record.get("parentUuid")) for record in records
              if record.get("type") == "system" and record.get("subtype") == "local_command"} - {""}
    # Compaction checkpoints do not separate a command from its caveat, output or reply.
    turns = [(position, entry) for position, entry in enumerate(entries) if not entry.get("compaction")]
    texts = [next((as_text(block.get("text")).lstrip() for block in entry["content"]
                   if block.get("type") == "text"), "") if entry["role"] == "user" else ""
             for _, entry in turns]

    def tagged(index: int, tags: tuple[str, ...]) -> bool:
        return (texts[index].startswith(tags)
                and turns[index][1]["record"].get("promptSource") not in _PERSON_PROMPT_SOURCES)

    def flagged(index: int) -> bool:
        """Context Claude Code adds around a turn: a caveat, a command's prompt or a compaction summary."""
        entry = turns[index][1]
        return entry["role"] == "user" and any(entry["record"].get(key) is True
                                               for key in ("isMeta", "isCompactSummary"))

    def recorded(index: int) -> bool:
        """A user turn whose fields, not only its opening tag, show that Claude Code wrote it."""
        entry = turns[index][1]
        origin = entry["record"].get("origin")
        return flagged(index) or (entry["role"] == "user" and (
            entry["record"].get("promptSource") == "system"
            or (isinstance(origin, dict) and origin.get("kind") in _HARNESS_ORIGINS)))

    def output_turn(index: int) -> int:
        """Where a command's output belongs: the next turn past recorded context.

        A notification can arrive between a command and its output. A turn marked
        only by its tag ends the search, and so does the model's reply.
        """
        index += 1
        while index < len(turns) and recorded(index):
            index += 1
        return index

    def answered(index: int) -> bool:
        """Whether the model replies next, past only the command's own context and output.

        A notification in between prompts the model itself, so the reply answers it instead.
        """
        index += 1
        while index < len(turns) and (flagged(index) or tagged(index, _COMMAND_OUTPUT)):
            index += 1
        return index < len(turns) and turns[index][1]["role"] == "assistant"

    generated = set()
    for index, (position, entry) in enumerate(turns):
        if entry["role"] != "user":
            continue
        if recorded(index) or texts[index].startswith(_HOST_CONTINUATIONS) or tagged(index, _HARNESS_ENVELOPES):
            generated.add(position)
            continue
        after_caveat = index > 0 and tagged(index - 1, _COMMAND_CAVEAT)
        if tagged(index, _SHELL_INPUT):
            local = after_caveat or not answered(index)
        elif tagged(index, _COMMAND_INVOCATIONS):
            output = output_turn(index)
            printed = (as_text(entry["record"].get("uuid")) in echoed
                       or (output < len(turns) and tagged(output, _LOCAL_COMMAND_OUTPUT)))
            local = after_caveat or (printed and not answered(index))
        else:
            local = False
        if local:
            generated.add(position)
    return generated


def _parent_uuid(record: dict) -> str | None:
    """A record's native parent: ``""`` for a root, ``None`` when malformed."""
    parent = record.get("parentUuid")
    return "" if parent in (None, "") else as_text(parent) or None


def _stamp_parent_steps(steps: list[dict], links: dict[str, str | None], owners: dict[str, str]) -> None:
    """Stamp ``_parent_step_id``, the nearest step above each step's native parent.

    ``parentUuid`` usually names a tool-result, attachment, progress or system
    record that never becomes a step. The stamp is ``""`` when the recorded
    chain reaches a root first. It stays unset when the parent is itself a
    step's ID, or the chain names an absent record, conflicts or cycles.
    ``links`` (UUID -> parent) and ``owners`` (UUID -> step ID) cover one stream.
    """
    found: dict[str, str | None] = {}

    def first_owned(uuid: str) -> str | None:
        """The first step-owned UUID at or above ``uuid``; ``""`` at a root, else ``None``."""
        trail: dict[str, None] = {}
        while uuid not in owners and uuid not in found:
            parent = links.get(uuid)
            if parent is None or uuid in trail:
                result = None
                break
            trail[uuid] = None
            if not parent:
                result = ""
                break
            uuid = parent
        else:
            result = uuid if uuid in owners else found[uuid]
        found.update(dict.fromkeys(trail, result))
        return result

    for step in steps:
        own, parent = step["id"], step["parent_id"]
        if not parent:
            continue
        hit, blocks = first_owned(parent), set()
        while hit and own and owners[hit] == own and hit not in blocks:
            # A replay can order a later block of this step before its first.
            blocks.add(hit)
            above = links.get(hit)
            hit = first_owned(above) if above else above
        if hit is None or hit in blocks or hit and not owners[hit]:
            continue  # Incomplete or cyclic, or a step without a native ID.
        nearest = owners[hit] if hit else ""
        if nearest != parent:
            step["_parent_step_id"] = nearest


def _tool_results(records: list[dict]) -> dict[str, dict]:
    results = {}
    for record in _ordered(records):
        if record.get("type") != "user":
            continue
        metadata = record.get("toolUseResult")
        metadata = dict(metadata) if isinstance(metadata, dict) else {}
        for item in _content_list(_message(record).get("content")):
            if item.get("type") != "tool_result":
                continue
            tool_id = as_text(item.get("tool_use_id"))
            if not tool_id:
                continue
            output = item.get("content", "")
            results[tool_id] = {"output": output,
                                "output_present": "content" in item,
                                "status": "error" if item.get("is_error") else "success",
                                "error": _output_text(output) if item.get("is_error") else None,
                                "time_end": _timestamp(record), "metadata": metadata,
                                "source_ref": _cc_source_ref(record, call_id=tool_id)}
    return results


def _parts(entry: dict, results: dict[str, dict]) -> list[dict]:
    parts = []
    for item in entry["content"]:
        kind = item.get("type")
        if kind == "tool_result":
            continue
        if kind == "text":
            part = {"type": "text", "text": as_text(item.get("text"))}
            parts.append(part)
        elif kind == "thinking":
            parts.append({"type": "reasoning", "text": as_text(item.get("thinking"))})
        elif kind == "redacted_thinking":
            parts.append({"type": "reasoning", "text": "", "redacted": True, "raw": item})
        elif kind == "tool_use":
            tool_id = as_text(item.get("id"))
            result = results.get(tool_id, {})
            metadata = dict(result.get("metadata", {}))
            start = entry["block_times"].get(tool_id)
            end = result.get("time_end")
            valid_interval = start is not None and end is not None and end >= start
            reported_duration = next((value for key in ("totalDurationMs", "durationMs")
                                      if isinstance(value := metadata.get(key), (int, float))
                                      and not isinstance(value, bool) and math.isfinite(value) and value >= 0), None)
            if reported_duration is not None:
                metadata["timing_source"] = "tool_result"
            elif valid_interval:
                metadata["timing_source"] = "transcript"
            captured = {}
            if "input" in item:
                captured["input"] = item["input"]
            if result:
                captured["status"] = result["status"]
                if result.get("output_present"):
                    captured["output"] = result["output"]
            if reported_duration is not None:
                captured["duration_ms"] = reported_duration
            facts = capture_tool_fields(captured, format_id="claude-code")
            call_ref = entry["block_refs"].get(tool_id, _cc_source_ref(entry["record"], call_id=tool_id))
            for field, fact in facts.items():
                if fact["status"] != "unavailable":
                    fact["source_refs"] = [call_ref if field == "tool_inputs" else result.get("source_ref", call_ref)]
            if reported_duration is None and valid_interval:
                facts["duration"] = field_evidence(
                    "derived", basis="claude-code.transcript_tool_interval",
                    reason="Elapsed transcript timestamps include delivery overhead; no tool runtime was reported.",
                    source_refs=[call_ref, result["source_ref"]],
                )
            if result:
                facts["tool_outcomes"] = field_evidence(
                    "derived", basis="claude-code.tool_result_status", source_refs=[result["source_ref"]],
                    reason="The completed tool-result record and its error flag determine the normalized status.",
                )
            metadata["field_evidence"] = facts
            if not result:
                metadata["_outcome_observed"] = False
            if "input" not in item:
                metadata["_input_observed"] = False
            if not result.get("output_present"):
                metadata["_output_observed"] = False
            parts.append({
                "type": "tool_call", "tool_name": as_text(item.get("name")) or "?",
                "tool_id": tool_id, "status": result.get("status", "unknown"),
                "title": "", "input": item.get("input", {}),
                "output": result.get("output", ""), "error": result.get("error"),
                "time_start": start, "time_end": end,
                "duration_ms": (reported_duration if reported_duration is not None
                                else end - start if valid_interval else None),
                "metadata": metadata,
            })
        else:
            parts.append({"type": as_text(kind), "raw": item})
    if entry.get("generated"):
        # Claude Code wrote the whole message, including image or document
        # context. Its attachments are not a new user submission.
        for part in parts:
            part["synthetic"] = True
    return parts


def convert_claude_code_events(events: list[dict], *, source_path: str | None = None,
                               child_event_lists: dict | None = None,
                               child_warnings: list[str] | None = None,
                               selected_file_only: bool = False) -> dict:
    """Convert a native parent transcript and its optional child transcripts.

    ``child_event_lists`` maps an agent ID to records, or to a bundle containing
    ``events``, ``source_path``, ``parent_agent_id`` and ``spawned_by``. The loader
    owns filesystem discovery; conversion never opens paths or scans sessions.
    ``selected_file_only`` means the loader did not look for child logs in other
    files, so a referenced child is reported as not read rather than unavailable.
    """
    if not isinstance(events, list) or not _looks_like_claude_code_events(events):
        return {"_error": "Claude Code expects native session JSONL records with nested message objects.",
                "_error_code": "unknown_format"}

    main_records = [record for record in events if isinstance(record, dict)]
    root_sid = next((as_text(r.get("sessionId")) for r in main_records if r.get("sessionId")), "")
    source_name = os.path.basename(source_path or "")
    root_agent = source_name[6:-6] if source_name.startswith("agent-") and source_name.endswith(".jsonl") else ""
    actual: dict[str, list[dict]] = {"": []}
    inline: dict[str, list[dict]] = {}
    # Native parent links of every record, per stream and agent, for ancestry.
    actual_links: dict[str, dict[str, str | None]] = {}
    inline_links: dict[str, dict[str, str | None]] = {}
    info: dict[str, dict] = {"": {"source_path": source_path or ""}}
    control_events: list[dict] = []
    prompt_records: list[dict] = []

    def note_agent(agent_id: str, *, parent: str = "", spawned_by: str = "", **fields):
        if not agent_id:
            return
        agent_info = info.setdefault(agent_id, {})
        if parent or "parent_agent_id" not in agent_info:
            agent_info["parent_agent_id"] = parent
        if spawned_by:
            agent_info.setdefault("spawned_by", spawned_by)
        for name, value in fields.items():
            if value not in (None, ""):
                agent_info.setdefault(name, value)

    def scan(records: list, owner: str, target: dict[str, list[dict]],
             links: dict[str, dict[str, str | None]], depth: int = 0,
             stream_path: str = "", source_index: int | None = None):
        if depth > 32:
            return
        for record_index, original in enumerate(records):
            if not isinstance(original, dict):
                continue
            record = dict(original)
            record["_source_index"] = record_index if source_index is None else source_index
            record["_source_path"] = stream_path
            own_agent = as_text(record.get("agentId")) or owner
            if own_agent:
                note_agent(own_agent, parent=owner if own_agent != owner else "")
            uuid = as_text(record.get("uuid"))
            if uuid:
                # Records that never become steps still link a step to its parent.
                known = links.setdefault(own_agent, {})
                parent_uuid = _parent_uuid(record)
                if known.setdefault(uuid, parent_uuid) != parent_uuid:
                    known[uuid] = None  # Conflicting copies leave the link unknown.
            if _is_interruption_marker(record):
                control_events.append({"kind": "request_interrupted", "agent_id": own_agent,
                                       "timestamp": record.get("timestamp"),
                                       "uuid": record.get("uuid"), "source_path": stream_path,
                                       "source_index": record["_source_index"]})
                continue
            kind = record.get("type")
            if kind in ("api-request-shape", "api-request-blob", "api-request"):
                # These describe requests, not additional conversation turns.
                # Keep their native ordering and owner, independently of the
                # timestamp-sorted transcript used for charts and accounting.
                from ..prompt_claude import preserve_prompt_record

                prompt_records.append(preserve_prompt_record(
                    original, source_path=stream_path, raw_index=record["_source_index"],
                    session_id=as_text(record.get("sessionId")) or root_sid, agent_id=own_agent,
                ))
            if kind in ("user", "assistant", "system", "api-request"):
                target.setdefault(own_agent, []).append(record)
            # Parent tool-result records often carry the child's native ID even
            # when no progress events were retained.
            result = record.get("toolUseResult")
            if isinstance(result, dict) and result.get("agentId"):
                child = as_text(result.get("agentId"))
                result_blocks = [b for b in _content_list(_message(record).get("content"))
                                 if b.get("type") == "tool_result"]
                spawned = as_text(result_blocks[0].get("tool_use_id")) if len(result_blocks) == 1 else ""
                note_agent(child, parent=own_agent, spawned_by=spawned,
                           description=result.get("description"), native_summary=result)
            if kind != "progress":
                continue
            data = record.get("data")
            if not isinstance(data, dict):
                continue
            child = as_text(data.get("agentId"))
            nested = data.get("message")
            if not child:
                continue
            note_agent(child, parent=own_agent,
                       spawned_by=as_text(record.get("parentToolUseID")) or as_text(data.get("parentToolUseID")),
                       description=data.get("description"))
            if not isinstance(nested, dict):
                continue
            if nested.get("role") in ("user", "assistant") and "message" not in nested:
                nested = {"type": nested["role"], "message": nested}
            nested = dict(nested)
            nested.setdefault("timestamp", record.get("timestamp"))
            nested.setdefault("sessionId", record.get("sessionId") or root_sid)
            nested.setdefault("cwd", record.get("cwd"))
            nested.setdefault("agentId", child)
            nested["_inline_progress"] = True
            scan([nested], child, inline, inline_links, depth + 1, stream_path, record["_source_index"])

    scan(events, root_agent, actual, actual_links, stream_path=source_path or "")
    for child, bundle in (child_event_lists or {}).items():
        child = as_text(child)
        if not child:
            continue
        fields = bundle if isinstance(bundle, dict) else {}
        records = fields.get("events", []) if fields else bundle
        if not isinstance(records, list):
            continue
        note_agent(child, parent=as_text(fields.get("parent_agent_id")),
                   spawned_by=as_text(fields.get("spawned_by")),
                   source_path=fields.get("source_path"),
                   parent_session_id=fields.get("parent_session_id"))
        scan(records, child, actual, actual_links, stream_path=as_text(fields.get("source_path")))

    streams = dict(actual)
    stream_links = dict(actual_links)
    warnings = list(child_warnings or [])
    for control in control_events:
        owner = f"sub-agent {control['agent_id']}" if control["agent_id"] else "the main agent"
        warnings.append(f"Claude Code recorded a request interruption for {owner}; its transcript may be incomplete.")
    unread = "transcripts outside the selected file were not read."
    for child, records in inline.items():
        # An actual transcript is authoritative. The same response can appear
        # there and in several progress snapshots with different wrapper UUIDs.
        if not any(r.get("type") in ("user", "assistant") for r in actual.get(child, [])):
            streams[child] = records
            stream_links[child] = inline_links.get(child, {})
            warnings.append(f"Sub-agent {child} was loaded from inline progress snapshots only; {unread}"
                            if selected_file_only else
                            f"Sub-agent {child} has no complete child log; loaded inline progress snapshots only.")
    for child in info:
        if child and not any(r.get("type") in ("user", "assistant") for r in streams.get(child, [])):
            warnings.append(f"Sub-agent {child} was referenced; {unread}" if selected_file_only
                            else f"Sub-agent {child} was referenced but its transcript is unavailable.")

    steps = []
    turn_durations = []
    for agent, records in streams.items():
        results = _tool_results(records)
        first_step = len(steps)
        step_owners: dict[str, str] = {}  # Native UUID merged into a step -> its ID.
        for record in records:
            if record.get("type") == "system" and record.get("subtype") == "turn_duration":
                duration = record.get("durationMs")
                if isinstance(duration, (int, float)) and not isinstance(duration, bool) and math.isfinite(duration) and duration >= 0:
                    turn_durations.append({"agent_id": agent, "duration_ms": duration,
                                           "timestamp": record.get("timestamp"),
                                           "parent_uuid": record.get("parentUuid")})
        entries = _merge_messages(records)
        for position in _generated_user_entries(entries, records):
            entries[position]["generated"] = True
        for entry in entries:
            record = entry["record"]
            if entry.get("compaction"):
                compact = record.get("compactMetadata")
                compact = compact if isinstance(compact, dict) else {}
                text = as_text(record.get("content"))
                step = _cc_build_step([{"type": "text", "text": text}] if text else [],
                                      role="compaction", timestamp_ms=entry["first_ms"],
                                      agent=agent, step_id=as_text(record.get("uuid")),
                                      parent_id=as_text(record.get("parentUuid")),
                                      session_id=as_text(record.get("sessionId")) or root_sid,
                                      cwd=as_text(record.get("cwd")), text_preview=text or "Context compacted",
                                      source_path=as_text(record.get("_source_path")))
                step.update(message_type="compaction", is_compaction_checkpoint=True,
                            compaction_reason=as_text(compact.get("trigger")),
                            compaction_metadata=compact)
            else:
                parts = _parts(entry, results)
                if entry["role"] == "user" and not parts:
                    continue  # Tool results are attached to their invoking call.
                if not parts and not isinstance(entry.get("usage"), dict):
                    continue
                preview = next((p.get("text", "") for p in parts
                                if p.get("type") == "text" and p.get("text")), "")
                if not preview:
                    preview = next((p.get("text", "") for p in parts
                                    if p.get("type") == "reasoning" and p.get("text")), "")
                if not preview:
                    preview = next((f"[Tool: {p['tool_name']}]" for p in parts
                                    if p.get("type") == "tool_call"), "")
                step = _cc_build_step(parts, role=entry["role"], usage=_cc_extract_usage(entry["usage"]),
                                      timestamp_ms=entry["first_ms"], model=entry["model"],
                                      finish=entry["finish"], agent=agent,
                                      message_id=as_text(_message(record).get("id")) or as_text(record.get("uuid")),
                                      step_id=as_text(record.get("uuid")),
                                      parent_id=as_text(record.get("parentUuid")),
                                      cwd=as_text(record.get("cwd")), text_preview=preview,
                                      session_id=as_text(record.get("sessionId")) or root_sid,
                                      source_path=as_text(record.get("_source_path")))
                if entry["role"] == "assistant":
                    usage = entry["usage"] or {}
                    missing = [label for key, label in _USAGE_FIELDS.items()
                               if type(usage.get(key)) not in (int, float)
                               or not math.isfinite(usage[key]) or usage[key] < 0]
                    total_observed = "Input Tokens" not in missing and "Output Tokens" not in missing
                    step["_token_total_observed"] = total_observed
                    if "Cache Read" in missing:
                        # Keep the normalized count separate from evidence that
                        # the source reported it.
                        step["_cache_read_observed"] = False
                    if not total_observed:
                        step["_metrics_unavailable_fields"] = ["Total Tokens", *missing]
                boundaries = [entry["last_ms"]] + [p.get("time_end") for p in step["tool_calls"]]
                finish_ms = max((ts for ts in boundaries if ts is not None), default=None)
                if finish_ms is not None and entry["first_ms"] is not None and finish_ms > entry["first_ms"]:
                    step["time_completed_ms"] = finish_ms
                    step["duration"] = (finish_ms - entry["first_ms"]) / 1000
                    step["timing_source"] = "transcript"
                request_ms = entry.get("request_ms")
                if entry["role"] == "assistant" and request_ms is not None and entry["first_ms"] is not None \
                        and request_ms <= entry["first_ms"]:
                    # Claude Code writes a block once it is generated, so the
                    # first one appears after the model has already been busy.
                    step["request_started_ms"] = request_ms
            step["raw_index"] = entry["raw_index"]
            step["field_evidence"] = _cc_step_evidence(entry, step["parts"])
            if step["duration"] is not None:
                step["field_evidence"]["duration"] = field_evidence(
                    "derived", basis="claude-code.transcript_message_interval",
                    reason="Elapsed transcript message and tool-result timestamps are not a separately recorded model runtime.",
                    source_refs=[_cc_source_ref(record)],
                )
            if agent:
                agent_info = info.get(agent, {})
                step["parent_agent_id"] = as_text(agent_info.get("parent_agent_id"))
                step["parent_session_id"] = as_text(agent_info.get("parent_session_id")) or root_sid
                step["session_title"] = as_text(agent_info.get("description"))
                if agent_info.get("spawned_by"):
                    step["_spawn_call_id"] = agent_info["spawned_by"]
            for uuid in entry["uuids"]:
                if uuid:
                    step_owners.setdefault(uuid, step["id"])
            steps.append(step)
        # Task boundaries and launch ownership still read the raw parent_id.
        _stamp_parent_steps(steps[first_step:], stream_links.get(agent, {}), step_owners)

    def agent_depth(agent: str) -> int:
        seen = set()
        while agent and agent not in seen:
            seen.add(agent)
            agent = as_text(info.get(agent, {}).get("parent_agent_id"))
        return len(seen)

    # Agent timelines were converted independently. Stable global ordering is
    # for presentation only and never changes a step's measured interval.
    carried = {}
    for step in steps:
        agent = step["agent"]
        if step["time_created_ms"] is not None:
            carried[agent] = step["time_created_ms"]
        step["_sort_timestamp"] = carried.get(agent, float("-inf"))
        step["session_depth"] = agent_depth(agent)
    steps.sort(key=lambda step: step["_sort_timestamp"])
    for index, step in enumerate(steps):
        step.pop("_sort_timestamp", None)
        step["index"] = index

    all_records = [r for records in streams.values() for r in records]
    timed_records = [(ts, r) for r in all_records if (ts := _timestamp(r)) is not None]
    started = min(timed_records, key=lambda pair: pair[0]) if timed_records else None
    ended = max(timed_records, key=lambda pair: pair[0]) if timed_records else None
    cwd = next((as_text(r.get("cwd")) for r in main_records if r.get("cwd")), "")
    model = next((s["model_id"] for s in steps if s["model_id"]), None)
    main_prompt = next((s["text_preview"] for s in steps if s["role"] == "user" and not s["agent"]), "")
    assistant = [s for s in steps if s["role"] == "assistant"]
    tool_counts = Counter(c["tool_name"] for s in steps for c in s["tool_calls"])
    sub_agents = []
    for agent in dict.fromkeys(s["agent"] for s in steps if s["agent"]):
        own = [s for s in steps if s["agent"] == agent]
        own_records = streams.get(agent, [])
        timed = [(ts, r) for r in own_records if (ts := _timestamp(r)) is not None]
        start = min(timed, key=lambda pair: pair[0]) if timed else None
        end = max(timed, key=lambda pair: pair[0]) if timed else None
        sub_agents.append({
            **info.get(agent, {}), "agent_id": agent,
            "session_id": next((s["session_id"] for s in own if s["session_id"]), root_sid),
            "parent_session_id": as_text(info.get(agent, {}).get("parent_session_id")) or root_sid,
            "session_depth": agent_depth(agent),
            "started_at": start[1].get("timestamp", "") if start else "",
            "ended_at": end[1].get("timestamp", "") if end else "",
            "duration_seconds": (end[0] - start[0]) / 1000 if start and end else None,
            "spawned_by": as_text(info.get(agent, {}).get("spawned_by")),
            "turns": len(own), "tool_calls": sum(s["tool_call_count"] for s in own),
            "tool_calls_by_name": dict(Counter(c["tool_name"] for s in own for c in s["tool_calls"])),
            "tokens": {out: sum(s["tokens"][field] for s in own if s["role"] == "assistant")
                       for out, field in (("input", "input"), ("output", "output"),
                                          ("cache_read", "cache_read"), ("cache_creation", "cache_write"))},
            "source": "file" if any(r.get("type") in ("user", "assistant") for r in actual.get(agent, [])) else "inline",
        })
    return {
        "metadata": {
            "session_id": root_sid, "slug": next((as_text(r.get("slug")) for r in main_records if r.get("slug")), ""),
            "directory": cwd, "directory_name": os.path.basename(cwd),
            "agent": "claude-code", "model": model, "hostname": "", "platform": "",
            "python_version": "", "timestamp_utc": started[1].get("timestamp", "") if started else "",
            "branch": next((as_text(r.get("gitBranch")) for r in main_records if r.get("gitBranch")), ""),
            "ground_truth_patch": "", "baseline_commit": "", "sanitized": False,
            "server_url": "", "server_version": next((as_text(r.get("version")) for r in main_records if r.get("version")), ""),
            "sub_agent_count": len(sub_agents), "event_count": len(all_records),
        },
        "input": {"prompt": main_prompt, "prompt_length": len(main_prompt)},
        "output": {"patch": "", "patch_length": 0, "patch_lines": 0, "has_patch": False, "error": None},
        "timing": {"total_duration": (ended[0] - started[0]) / 1000 if started and ended else 0,
                   "started_at": started[1].get("timestamp", "") if started else "",
                   "finished_at": ended[1].get("timestamp", "") if ended else ""},
        "token_usage": {"total_tokens": sum(s["tokens"]["total"] for s in assistant),
                        "prompt_tokens": sum(s["tokens"]["input"] for s in assistant),
                        "completion_tokens": sum(s["tokens"]["output"] for s in assistant)},
        "stats": {"total_messages": len(steps), "user_messages": sum(s["role"] == "user" for s in steps),
                  "assistant_messages": len(assistant), "total_tool_calls": sum(tool_counts.values()),
                  "tool_call_breakdown": dict(tool_counts), "failed_tool_calls": sum(s["error_count"] for s in steps),
                  "reasoning_steps": sum(s["has_reasoning"] for s in steps)},
        "trajectory": [], "_claude_code_format": True, "_claude_code_parsed_steps": steps,
        "_claude_code_sub_agents": sub_agents, "_claude_code_turn_durations": turn_durations,
        "_claude_code_control_events": control_events,
        # Compaction records that no step represents. Without a zero here,
        # a missing checkpoint cannot show that no compaction occurred.
        "_claude_code_unmapped_compactions": sum(
            record.get("type") == "system" and record.get("subtype") == "microcompact_boundary"
            for record in all_records
        ),
        "_claude_prompt_records": prompt_records,
        "_load_warnings": list(dict.fromkeys(warnings)),
    }
