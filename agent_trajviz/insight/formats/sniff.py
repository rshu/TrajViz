"""Object and event-stream format sniffing shared by parse and detect."""

from __future__ import annotations

_OBJECT_FORMATS = frozenset({"atif", "codeagent", "codearts", "cursor", "icode", "opencode", "otlp"})
_EVENT_FORMATS = frozenset({"claude_code", "cursor", "codex", "pi", "dsh"})
_FORMAT_STAMPS = {
    "atif": "_atif_format",
    "otlp": "_otlp_format",
    "claude_code": "_claude_code_format",
    "codeagent": "_codeagent_format",
    "codearts": "_codearts_format",
    "cursor": "_cursor_format",
    "icode": "_icode_format",
    "codex": "_codex_format",
    "pi": "_pi_format",
    "dsh": "_dsh_format",
}
_CHRYS_EXPANDED_FORMAT = "chrys-expanded-session-v1"


def _looks_like_atif_object(raw: dict) -> bool:
    """Recognize the explicit ATIF namespace, including versions to reject.

    The converter validates layout and supported versions. Marked malformed
    documents must produce an ATIF diagnostic rather than silently falling
    through to an unrelated object format.
    """
    version = raw.get("schema_version")
    return isinstance(version, str) and version.startswith("ATIF-v")


def _looks_like_claude_code_events(events: list) -> bool:
    """Recognize saved Claude transcripts, including logs led by metadata.

    The camelCase session envelope distinguishes native transcripts from
    generic message JSONL and the CLI's different ``stream-json`` protocol.
    """
    for event in events:
        if not isinstance(event, dict):
            continue
        if event.get("type") not in ("user", "assistant", "system", "progress"):
            continue
        sid = event.get("sessionId")
        if isinstance(sid, str) and sid:
            return True
        if (event.get("type") in ("user", "assistant")
                and isinstance(event.get("message"), dict)
                and isinstance(event.get("uuid"), str) and event["uuid"]
                and "parentUuid" in event):
            return True
    return False


def _looks_like_codex_jsonl(events: list) -> bool:
    """True when an event stream starts with Codex ``session_meta``."""
    return bool(events) and isinstance(events[0], dict) and events[0].get("type") == "session_meta"


_DSH_HEADLESS_TYPES = frozenset({"status", "thinking", "tool_call", "tool_result", "text", "final"})
_DSH_HEADLESS_PHASES = frozenset({"turn_start", "step_start", "step_end", "turn_end"})


def _looks_like_dsh_headless_jsonl(events: list) -> bool:
    """True when an event stream is ``dsh headless --json`` NDJSON output.

    Headless DSH leads with ``{"type": "session", "sessionId": "..."}`` (without
    an ``id`` key) followed by ``status`` / ``thinking`` / ``tool_call`` /
    ``tool_result`` / ``text`` / ``final`` records.
    """
    if not events or not isinstance(events[0], dict):
        return False
    first = events[0]
    if first.get("type") != "session" or "id" in first:
        return False
    sid = first.get("sessionId")
    if not isinstance(sid, str) or not sid:
        return False
    for event in events[1:12]:
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if etype == "status" and event.get("phase") in _DSH_HEADLESS_PHASES:
            return True
        if etype == "tool_call" and isinstance(event.get("callId"), str) and isinstance(event.get("tool"), str):
            return True
        if etype == "tool_result" and isinstance(event.get("callId"), str):
            return True
        if etype in ("thinking", "final") and isinstance(event.get("text"), str):
            return True
    return False


def _looks_like_dsh_jsonl(events: list) -> bool:
    """True when an event stream is a DeepSeek Harness session log.

    DSH and Pi both lead with ``type: session`` plus a string ``id``. DSH
    headers carry ``createdAt`` (epoch ms) and/or ``delegationDepth`` /
    ``agentPreset`` / ``origin: subagent``; body events use slash-separated
    types (``user/message``, ``tool/call``). Also matches ``dsh headless --json``.
    """
    if _looks_like_dsh_headless_jsonl(events):
        return True
    if not events or not isinstance(events[0], dict):
        return False
    first = events[0]
    if first.get("type") != "session":
        return False
    ident = first.get("id")
    if not isinstance(ident, str) or not ident:
        return False
    created = first.get("createdAt")
    if isinstance(created, (int, float)) and not isinstance(created, bool):
        return True
    if "delegationDepth" in first or "agentPreset" in first:
        return True
    if first.get("origin") == "subagent":
        return True
    for event in events[1:12]:
        if not isinstance(event, dict):
            continue
        etype = event.get("type")
        if isinstance(etype, str) and "/" in etype:
            return True
    return False


def _looks_like_pi_jsonl(events: list) -> bool:
    """True when an event stream starts with a Pi ``session`` header.

    Distinct from Codex ``session_meta`` and DeepSeek Harness (checked first).
    Requires a non-empty string ``id`` so a generic ``{"type": "session"}``
    log line is not treated as Pi.
    """
    if not events or not isinstance(events[0], dict):
        return False
    first = events[0]
    if first.get("type") != "session":
        return False
    ident = first.get("id")
    return isinstance(ident, str) and bool(ident)


def _detect_event_stream_format(events: list) -> str:
    """Detect Claude Code / Codex / DSH / Pi from a parsed event array."""
    if not events:
        return "unknown"
    from .otlp import looks_like_otlp_payload

    if looks_like_otlp_payload(events):
        return "otlp"
    if _looks_like_claude_code_events(events):
        return "claude_code"
    if _looks_like_codex_jsonl(events):
        return "codex"
    from .cursor_stream import looks_like_cursor_stream

    if looks_like_cursor_stream(events):
        return "cursor"
    # DSH before Pi: both lead with ``type: session`` + string ``id``.
    if _looks_like_dsh_jsonl(events):
        return "dsh"
    if _looks_like_pi_jsonl(events):
        return "pi"
    return "unknown"


def _looks_like_icode_object(raw: dict) -> bool:
    """True when a JSON object is an ICode / Chrys expanded session.

    Distinct from OpenCode ``info + messages``: ICode uses ``meta`` +
    ``state.messages`` with ``contents`` arrays, and stamps
    ``_chrys_export.format = chrys-expanded-session-v1``.
    """
    export = raw.get("_chrys_export")
    state = raw.get("state")
    if isinstance(export, dict) and export.get("format") == _CHRYS_EXPANDED_FORMAT:
        # The marker vouches for the dialect, not for the shape: a file that
        # carries it without ICode's `state.messages` list used to be claimed
        # anyway and handed to a converter that could only produce nothing.
        return isinstance(state, dict) and isinstance(state.get("messages"), list)
    meta = raw.get("meta")
    if not isinstance(meta, dict) or not isinstance(state, dict):
        return False
    session_id = meta.get("session_id")
    messages = state.get("messages")
    if not (isinstance(session_id, str) and session_id and isinstance(messages, list)):
        return False
    for message in messages[:8]:
        if not isinstance(message, dict):
            continue
        contents = message.get("contents")
        if not isinstance(contents, list):
            continue
        if message.get("type") == "message":
            return True
        if message.get("role") in ("user", "assistant", "tool"):
            return True
    return False


def _detect_object_format(raw: dict) -> str:
    """Detect format of a parsed JSON object (raw export or already-converted)."""
    from .otlp import looks_like_otlp_payload

    if _looks_like_atif_object(raw) or raw.get("_atif_format") is True:
        return "atif"
    if raw.get("_otlp_format") is True or looks_like_otlp_payload(raw):
        return "otlp"
    # Post-conversion markers: converters build/stamp a dict so a second pass
    # (UI gate, attribution, run-group) still reports the originating product.
    if raw.get("_claude_code_format") is True:
        return "claude_code"
    if raw.get("_codex_format") is True:
        return "codex"
    if raw.get("_pi_format") is True:
        return "pi"
    if raw.get("_dsh_format") is True:
        return "dsh"
    if raw.get("_icode_format") is True:
        return "icode"
    if raw.get("_codeagent_format") is True:
        return "codeagent"
    if raw.get("_cursor_format") is True:
        return "cursor"
    # CodeAgent session exports keep parent/child under ``session`` /
    # ``child_sessions`` with ``data``-wrapped messages.  Detect before the
    # OpenCode ``info + messages`` shape so the UI keeps the product label.
    from .codeagent import looks_like_codeagent

    if looks_like_codeagent(raw):
        return "codeagent"
    # CodeArts exports use an OpenCode-compatible ``info + messages``
    # envelope.  Check their explicit export marker before the generic
    # OpenCode shape so the UI does not mislabel the originating product.
    export_metadata = raw.get("export_metadata")
    # Cursor consolidator exports also use info+messages; their marker must
    # win before the generic OpenCode shape (and before CodeArts, which has
    # its own source_format).
    if (
        isinstance(export_metadata, dict)
        and export_metadata.get("source_format") == "cursor_composer"
        and isinstance(raw.get("info"), dict)
        and isinstance(raw.get("messages"), list)
    ):
        return "cursor"
    if raw.get("_codearts_format") is True or (
        isinstance(export_metadata, dict)
        and export_metadata.get("schema_version") == 2
        and export_metadata.get("source_format") == "codearts_opencode_sqlite"
        and isinstance(raw.get("info"), dict)
        and isinstance(raw.get("messages"), list)
    ):
        return "codearts"
    # CodeArts legacy-JSON exports (codearts_consolidator.py emits
    # source_format "codearts_legacy_json") lack the OpenCode "info" dict but
    # are still CodeArts files — detect them so the UI's format-mismatch gate
    # and labeling work instead of falling through to "unknown".
    if (
        isinstance(export_metadata, dict)
        and export_metadata.get("schema_version") == 2
        and export_metadata.get("source_format") == "codearts_legacy_json"
        and isinstance(raw.get("messages"), list)
    ):
        return "codearts"
    # ICode before OpenCode: converted ICode files keep ``info + messages``
    # plus ``_chrys_export``, and must not be mislabeled as OpenCode.
    if _looks_like_icode_object(raw):
        return "icode"
    if isinstance(raw.get("info"), dict) and isinstance(raw.get("messages"), list):
        return "opencode"
    return "unknown"
