"""Native and ATIF trajectory format detection and conversion.

Converters live in ``agent_trajviz.insight.formats``. This module is the public
facade: ``detect_format``, ``load_trajectory``, and the names callers already
import.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from .._fileio import open_source, source_read_scope

from .import_report import builtin_adapter, manifest_member, portable_name, record_count, stamp_file_import

from .formats.claude_code import convert_claude_code_events
from .formats.claude_files import (
    ClaudeSessionFiles,
    claude_tree_sha256,
    discover_claude_children,
    parse_claude_zip,
    resolve_session_path,
)
from .formats.codeagent import _convert_codeagent_to_internal
from .formats.codearts import _convert_codearts_metadata
from .formats.codex import _convert_codex_to_internal
from .formats.cursor import _convert_cursor_to_internal
from .formats.icode import _convert_icode_to_internal
from .formats.common import (  # noqa: F401  (re-exported public / test API)
    _classify_tool_error,
    _iso_to_epoch_ms,
    decode_session_text,
    replace_lone_surrogates,
    safe_get,
)
from .formats.dsh import (
    DshZipContents,
    _convert_dsh_to_internal,
    _dsh_drop_seed_prefix,  # noqa: F401
    _zip_dsh_members,  # noqa: F401
    parse_dsh_zip,
)
from .formats.opencode import _convert_opencode_metadata
from .formats.parse import _normalize_payload, _parse_trajectory_text, _path_ext
from .formats.pi import _convert_pi_to_internal
from .formats.sniff import (
    _EVENT_FORMATS,
    _FORMAT_STAMPS,
    _OBJECT_FORMATS,
    _detect_event_stream_format,
    _detect_object_format,
    _looks_like_atif_object,
)

logger = logging.getLogger(__name__)

SOURCE_LIMIT_ENV = "TRAJVIZ_MAX_SOURCE_BYTES"
DEFAULT_SELECTED_SOURCE_BYTES = 256 * 1024 * 1024


def _configured_source_limit(environ: Mapping[str, str]) -> int:
    value = environ.get(SOURCE_LIMIT_ENV, "").strip()
    if not value:
        return DEFAULT_SELECTED_SOURCE_BYTES
    try:
        limit = int(value) if value.isascii() and value.isdigit() else 0
    except ValueError:
        limit = 0
    if limit > 0:
        return limit
    logger.warning("Ignoring invalid %s. Using the default byte limit of %s.",
                   SOURCE_LIMIT_ENV, f"{DEFAULT_SELECTED_SOURCE_BYTES:,}")
    return DEFAULT_SELECTED_SOURCE_BYTES


# Cap the selected native/export container before decoding or hashing it.
# Individual archive members and adapter data structures keep stricter limits.
MAX_SELECTED_SOURCE_BYTES = _configured_source_limit(os.environ)


def _selected_source_size_error(limit: int | None = None) -> str:
    limit = MAX_SELECTED_SOURCE_BYTES if limit is None else limit
    return (f"Selected trajectory source exceeds the {limit:,}-byte limit. "
            f"To raise it, set {SOURCE_LIMIT_ENV} before starting TrajViz.")


def read_selected_bytes(handle: Any, *, limit: int | None = None) -> bytes:
    """Read one selected binary stream with bounded allocation and lookahead.

    Read at most *limit* + 1 bytes, so callers can reject oversized inputs.
    Small chunks avoid allocating a full-sized buffer for a tiny selected file.
    The default is resolved at call time to share the selected-source limit.
    """
    limit = MAX_SELECTED_SOURCE_BYTES if limit is None else limit
    if type(limit) is not int or limit < 0:
        raise ValueError("selected-source byte limit must be a nonnegative integer")
    remaining = limit + 1
    chunks = []
    while remaining:
        chunk = handle.read(min(64 * 1024, remaining))
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)

# Canonical display names for the detected trajectory formats.  Defined here,
# next to detect_format, as the single source of truth — UI/report modules
# import this mapping instead of maintaining their own drifting copies.
FORMAT_LABELS = {
    "atif": "ATIF",
    "otlp": "OpenTelemetry",
    "claude_code": "Claude Code",
    "cursor": "Cursor",
    "codeagent": "CodeAgent",
    "codearts": "CodeArts",
    "icode": "ICode",
    "opencode": "OpenCode",
    "codex": "Codex CLI",
    "pi": "Pi",
    "dsh": "DeepSeek Harness",
}

# Dropdown choices for the Insight UI. Auto-detect is first so it is the
# default; an explicit format is still available as an override / mismatch gate.
FORMAT_DROPDOWN_CHOICES: list[tuple[str, str]] = [
    ("Auto-detect", ""),
    *((label, key) for key, label in FORMAT_LABELS.items()),
]


def _convert_codex_events(payload: list, *, source_path: str | None = None) -> dict:
    from .formats.codex_files import CodexSessionFiles, discover_codex_children
    from .live_codex_append import _LiveCodexAppendReadScope
    from .live_codex_members import _LiveFamilyReadScope

    bundle = discover_codex_children(payload, source_path) if source_path else CodexSessionFiles(payload)
    children = [child["source_path"] for child in bundle.children.values()
                if isinstance(child, dict) and child.get("source_path")]
    scope = source_read_scope()
    normalize = (scope.codex_normalizer(source_path, children)
                 if source_path and isinstance(scope, (_LiveFamilyReadScope, _LiveCodexAppendReadScope)) else None)
    result = _convert_codex_to_internal(
        payload, source_path=source_path or "", child_event_lists=bundle.children, child_warnings=bundle.warnings,
        normalize_member=normalize,
    )
    result["_codex_child_hashes"] = bundle.child_hashes
    result["_import_members"] = bundle.members
    result["_input_files"] = [source_path, *children]
    return result


def _convert_cursor_events(payload: list, *, source_path: str | None = None) -> dict:
    from .formats.cursor_stream import convert_cursor_stream

    return convert_cursor_stream(payload, source_path=source_path)


def _convert_dsh_events(payload: list, *, source_path: str | None = None) -> dict:
    return _convert_dsh_to_internal(payload, source_path=source_path)


def _convert_pi_events(payload: list, *, source_path: str | None = None) -> dict:
    from .formats.pi_files import normalize_pi_stream, pi_session_usage, select_pi_branch
    from .pricing_capture import pi_all_branches_charges

    events, streamed, warnings = normalize_pi_stream(payload)
    charge_summary = None
    if streamed:
        if not any(event.get("type") == "message" for event in events):
            return {"_error": "Pi JSON stream has no completed messages; load the native session JSONL or wait for message_end."}
        selected = events
        context = {"history_scope": "event_stream", "pi_session_usage": pi_session_usage(events)}
    else:
        charge_summary = pi_all_branches_charges(events)
        selected, context, warnings = select_pi_branch(events)
    result = _convert_pi_to_internal(selected)
    if charge_summary and (charge_summary["facts"] or charge_summary["truncated_facts"]):
        result["_charge_evidence"] = charge_summary
    result["_pi_entries"] = payload
    if source_path:
        result["_input_files"] = [source_path]
        result["_pi_prompt_source"] = source_path
    result.setdefault("metadata", {}).update(context)
    if warnings:
        result.setdefault("_load_warnings", []).extend(warnings)
    return result


def _convert_claude_events(payload: list, *, source_path: str | None = None) -> dict:
    bundle = discover_claude_children(payload, source_path) if source_path else ClaudeSessionFiles(payload)
    result = convert_claude_code_events(
        payload, source_path=source_path, child_event_lists=bundle.children, child_warnings=bundle.warnings,
        selected_file_only=bundle.selected_file_only,
    )
    result["_claude_code_child_hashes"] = bundle.child_hashes
    result["_import_members"] = bundle.members
    result["_input_files"] = [source_path, *(child["source_path"] for child in bundle.children.values()
                                            if isinstance(child, dict) and child.get("source_path"))]
    return result


_EVENT_CONVERTERS = {
    "claude_code": _convert_claude_events,
    "cursor": _convert_cursor_events,
    "codex": _convert_codex_events,
    "dsh": _convert_dsh_events,
    "pi": _convert_pi_events,
}
if set(_EVENT_CONVERTERS) != _EVENT_FORMATS:
    raise RuntimeError(
        "Event converters must match sniff._EVENT_FORMATS: "
        f"converters={sorted(_EVENT_CONVERTERS)} sniff={sorted(_EVENT_FORMATS)}"
    )
if set(FORMAT_LABELS) != _OBJECT_FORMATS | _EVENT_FORMATS:
    raise RuntimeError(
        "FORMAT_LABELS must match sniff object+event formats: "
        f"labels={sorted(FORMAT_LABELS)} sniff={sorted(_OBJECT_FORMATS | _EVENT_FORMATS)}"
    )


def detect_format(raw: Any) -> str:
    """Detect trajectory format from parsed content.

    Accepts a JSON object or an event array. Returns ``claude_code``,
    ``opencode``, ``codeagent``, ``codearts``, ``cursor``, ``icode``, ``codex``,
    ``pi``, ``dsh``, ``atif``, or ``unknown``.
    """
    if isinstance(raw, list):
        return _detect_event_stream_format(raw)
    if isinstance(raw, dict):
        if _looks_like_atif_object(raw):
            return "atif"
        resolved = raw.get("_source_format")
        if isinstance(resolved, str) and resolved in FORMAT_LABELS:
            return resolved
        return _detect_object_format(raw)
    return "unknown"


def _resolve_format(detected: str, hint: str | None) -> tuple[str, str | None]:
    """Apply ``format_hint`` to a detected format.

    Returns ``(fmt, reason)`` where ``reason`` is ``None`` (proceed),
    ``"unknown"`` (auto-detect found nothing), or ``"mismatch"``.

    Empty hint is auto-detect. A recognized hint on ``unknown`` *forces*
    that converter. A recognized hint on a different detected format is
    a mismatch (including Codex/Pi).
    """
    selected = hint if hint in FORMAT_LABELS else ""
    if not selected:
        if detected in ("", "unknown"):
            return "unknown", "unknown"
        return detected, None
    if detected in ("", "unknown"):
        return selected, None
    if detected != selected:
        return detected, "mismatch"
    return detected, None


def check_format_selection(detected: str, selected: str | None) -> str | None:
    """Return an error reason if the dropdown selection cannot load this file.

    ``None`` means proceed. Empty ``selected`` is auto-detect: any recognized
    format is accepted, and ``unknown`` is rejected so we do not render an
    empty dashboard. An explicit selection forces conversion when detection
    is ``unknown``, and rejects a different recognized format (including
    Codex/Pi).
    """
    _, reason = _resolve_format(detected, selected or None)
    return reason


_UNSUPPORTED_EVENT_STREAM = (
    "Unsupported event-array input; expected native Claude Code JSONL "
    "(user/assistant messages with sessionId), Codex JSONL "
    "(leading session_meta event), Cursor CLI stream-json, Pi JSONL "
    "(leading session event), or DeepSeek Harness JSONL "
    "(leading session event with createdAt / slash-typed body events)."
)


def _already_converted(raw: dict, fmt: str) -> bool:
    stamp = _FORMAT_STAMPS.get(fmt)
    return bool(stamp and raw.get(stamp) is True)


def _format_mismatch_error(selected: str, detected: str) -> dict:
    return {
        "_error": (
            f"Format mismatch: selected {FORMAT_LABELS.get(selected, selected)} "
            f"but file detected as {FORMAT_LABELS.get(detected, detected)}."
        ),
        "_error_code": "mismatch",
        "_selected": selected,
        "_detected": detected,
    }


def _kind_mismatch_error(fmt: str) -> dict:
    label = FORMAT_LABELS.get(fmt, fmt)
    if fmt in _EVENT_FORMATS:
        shape = "native sessionId message records" if fmt == "claude_code" else (
            "leading session_meta event" if fmt == "codex" else "leading session event")
        return {"_error": f"{label} expects a JSONL event array ({shape})."}
    return {"_error": f"{label} expects a JSON object, not an event array."}


def _apply_format(payload: Any, fmt: str, *, source_path: str | None = None) -> dict:
    """Convert parsed content to the internal step-model dict."""
    if fmt == "unknown":
        if isinstance(payload, dict):
            return payload
        return {"_error": _UNSUPPORTED_EVENT_STREAM, "_error_code": "unknown_format"}

    if fmt == "atif":
        from .formats.atif import convert_atif

        # Unlike legacy recorder-specific collector envelopes, an ATIF file
        # never bypasses validation by supplying private converter markers.
        if not isinstance(payload, dict):
            return {"_error": "ATIF requires one complete JSON object, not an event stream or array.",
                    "_error_code": "invalid_atif", "_detected": "atif"}
        return convert_atif(payload, source_path=source_path or "")

    if isinstance(payload, dict) and _already_converted(payload, fmt):
        return payload

    if fmt == "otlp":
        if source_path is None:
            return {"_error": "Saved OTLP input requires a source file or bundle.", "_error_code": "invalid_otlp"}
        from .formats.otlp_claude import convert_otlp_claude
        from .formats.otlp_files import read_otlp_capture

        result = convert_otlp_claude(read_otlp_capture(source_path))
        _stamp_otlp_identity(result)
        return result

    if fmt in _EVENT_FORMATS and (fmt != "cursor" or isinstance(payload, list)):
        if not isinstance(payload, list):
            return _kind_mismatch_error(fmt)
        convert = _EVENT_CONVERTERS.get(fmt)
        if convert is None:
            return {"_error": f"Unknown event format: {fmt}"}
        return convert(payload, source_path=source_path)

    if not isinstance(payload, dict):
        return _kind_mismatch_error(fmt)
    if fmt == "codeagent":
        return _convert_codeagent_to_internal(payload)
    if fmt == "codearts":
        # Legacy-JSON exports are detected as CodeArts (so the UI labels them
        # correctly) but have no parser yet: their 'sender'/'content' messages
        # are not OpenCode-shaped and would silently produce empty steps.
        if safe_get(payload, "export_metadata", "source_format") == "codearts_legacy_json":
            return {
                "_error": "CodeArts legacy-JSON export detected "
                "(source_format=codearts_legacy_json): this legacy "
                "message schema is not yet supported. Re-export the "
                "session from the CodeArts SQLite database instead."
            }
        return _convert_codearts_metadata(payload)
    if fmt == "icode":
        return _convert_icode_to_internal(payload)
    if fmt == "cursor":
        return _convert_cursor_to_internal(payload)
    if fmt == "opencode":
        return _convert_opencode_metadata(payload, capture_charges=True, source_coordinates=True)
    return {"_error": f"Unknown trajectory format: {fmt}"}


def _discard_native_evidence_claims(payload: object) -> None:
    """Keep source-authored sidecars from replacing adapter-owned observations.

    Only reserved provenance slots in native message records are affected.
    Tool arguments, outputs, text and arbitrary user metadata remain inert
    source content. Portable TrajViz exports bypass this native boundary.
    """
    if not isinstance(payload, dict):
        return
    for key in ("messages", "trajectory"):
        messages = payload.get(key)
        for message in messages if isinstance(messages, list) else []:
            if not isinstance(message, dict):
                continue
            message.pop("_execution_evidence", None)
            message.pop("_charge_evidence", None)
            message.pop("_pricing_identity", None)
            info = message.get("info")
            if isinstance(info, dict):
                info.pop("field_evidence", None)
                info.pop("_opencode_native_record", None)
                info.pop("_opencode_content_positions", None)
                info.pop("_opencode_legacy_raw_index", None)
                info.pop("_execution_evidence", None)
                info.pop("_charge_evidence", None)
                info.pop("_pricing_identity", None)
            for part_key in ("parts", "content"):
                parts = message.get(part_key)
                for part in parts if isinstance(parts, list) else []:
                    if not isinstance(part, dict) or part.get("type") not in {"tool", "tool_call"}:
                        continue
                    state = part.get("state")
                    if isinstance(state, dict) and isinstance(state.get("metadata"), dict):
                        state["metadata"].pop("field_evidence", None)
                        state["metadata"].pop("_execution_evidence", None)


def _load_zip_trajectory(file_path: str, format_hint: str | None, source_sha: str,
                         source_data: bytes | None = None) -> dict:
    """Load a supported native or explicit ATIF archive from its selected bytes."""
    from .formats.atif_files import parse_atif_archive

    atif = parse_atif_archive(source_data, source_path=file_path, source_sha=source_sha,
                             explicit=format_hint == "atif")
    if atif is not None:
        if "_error" not in atif and format_hint in FORMAT_LABELS and format_hint != "atif":
            return _format_mismatch_error(format_hint, "atif")
        return atif
    # Preserve DSH's established selection rules: unrelated debug JSONL files
    # are not additional parent sessions in a DSH export.
    parsed = parse_dsh_zip(file_path, data=source_data)
    is_dsh = isinstance(parsed, DshZipContents) and detect_format(parsed.parent_events) == "dsh"
    claude = None if is_dsh else parse_claude_zip(file_path, data=source_data)
    if isinstance(claude, dict):
        return claude
    if isinstance(claude, ClaudeSessionFiles):
        if format_hint in FORMAT_LABELS and format_hint != "claude_code":
            return _format_mismatch_error(format_hint, "claude_code")
        result = convert_claude_code_events(
            claude.events, source_path=f"{file_path}!/{claude.parent_member}",
            child_event_lists=claude.children, child_warnings=claude.warnings,
        )
        result["_source_path"] = file_path
        result["_input_files"] = [str(Path(file_path).resolve())]
        result["_source_sha256"] = source_sha
        stamp_file_import(result, format_id="claude_code", source_path=file_path, source_sha=source_sha,
                          adapter=builtin_adapter("claude_code"), container="archive", members=[
                              manifest_member(portable_name(file_path), "container", sha256=source_sha,
                                              byte_size=len(source_data) if source_data is not None else None),
                              *claude.members,
                          ])
        return result
    if not is_dsh:
        from .formats.codex_files import parse_codex_zip

        codex = parse_codex_zip(file_path, data=source_data)
        if isinstance(codex, dict):
            return codex
        if codex is not None:
            if format_hint in FORMAT_LABELS and format_hint != "codex":
                return _format_mismatch_error(format_hint, "codex")
            result = _convert_codex_to_internal(
                codex.events, source_path=f"{file_path}!/{codex.parent_member}",
                child_event_lists=codex.children, child_warnings=codex.warnings,
            )
            result["_source_path"] = file_path
            result["_input_files"] = [str(Path(file_path).resolve())]
            result["_source_sha256"] = source_sha
            stamp_file_import(result, format_id="codex", source_path=file_path, source_sha=source_sha,
                              adapter=builtin_adapter("codex"), container="archive", members=[
                                  manifest_member(portable_name(file_path), "container", sha256=source_sha,
                                                  byte_size=len(source_data) if source_data is not None else None),
                                  *codex.members,
                              ])
            return result
        from .formats.pi_files import parse_pi_zip

        pi_members = []
        pi = parse_pi_zip(file_path, data=source_data, source_members=pi_members)
        if isinstance(pi, dict):
            return pi
        if isinstance(pi, list):
            if format_hint in FORMAT_LABELS and format_hint != "pi":
                return _format_mismatch_error(format_hint, "pi")
            result = _convert_pi_events(pi)
            result["_source_path"] = file_path
            result["_input_files"] = [str(Path(file_path).resolve())]
            result["_source_sha256"] = source_sha
            stamp_file_import(result, format_id="pi", source_path=file_path, source_sha=source_sha,
                              adapter=builtin_adapter("pi"), container="archive", members=[
                                  manifest_member(portable_name(file_path), "container", sha256=source_sha,
                                                  byte_size=len(source_data) if source_data is not None else None),
                                  *pi_members,
                              ])
            return result
    if not isinstance(parsed, DshZipContents):
        return parsed
    events = parsed.parent_events
    detected = detect_format(events)
    hint = format_hint if format_hint in FORMAT_LABELS else None
    fmt, reason = _resolve_format(detected, hint)
    if reason == "mismatch":
        return _format_mismatch_error(hint or "", detected)
    if fmt != "dsh":
        # An archive's fallback decoder must never discover filesystem siblings
        # using the outer ZIP filename as a native-session path.
        result = _apply_format(events, fmt)
    else:
        result = _convert_dsh_to_internal(
            events,
            source_path=file_path,
            child_event_lists=parsed.child_event_lists or [],
            child_warnings=list(parsed.child_warnings),
        )
    # Zip members carry no path, so this is always empty here; drop it so the
    # internal-only key never reaches the raw dict. The archive's own bytes
    # already cover every merged member.
    result.pop("_dsh_merged_sources", None)
    result.pop("_import_members", None)
    merged_positions = set(result.pop("_import_child_positions", [])) if fmt == "dsh" else set()
    if "_error" in result:
        return result
    result["_source_path"] = file_path
    result["_input_files"] = [str(Path(file_path).resolve())]
    result["_source_sha256"] = source_sha
    member_sources = list(parsed.parent_members)
    for original in parsed.child_members:
        member = dict(original)
        position = member.pop("_child_position", None)
        if member["status"] == "included" and position not in merged_positions:
            member.update(status="skipped", reason="not_merged_by_adapter")
        member_sources.append(member)
    stamp_file_import(result, format_id=fmt, source_path=file_path, source_sha=source_sha,
                      adapter=builtin_adapter(fmt), container="archive", members=[
                          manifest_member(portable_name(file_path), "container", sha256=source_sha,
                                          byte_size=len(source_data) if source_data is not None else None),
                          *member_sources,
                      ])
    return result


def tokens_are_estimates(raw: dict | None) -> bool:
    """True when the export recorded no runtime token usage, so token counts are
    the converter's estimates (Cursor derives them from logged text)."""
    if isinstance(raw, dict) and raw.get("_atif_format") is True:
        # ATIF imports only recorded usage. Missing counters stay unavailable;
        # a missing capability never means the adapter estimated those values.
        return False
    caps = raw.get("_capabilities") if isinstance(raw, dict) else None
    return isinstance(caps, dict) and caps.get("has_runtime_token_usage") is False


def read_payload(file_path: str) -> tuple[Any, str | None, str | None]:
    """``(parsed JSON, sha256 of the bytes, error)`` for a file, without detection or conversion.

    The parsed JSON is the document, or for JSON Lines the list of records:
    what a format registered by an application (``agent_trajviz.Format``)
    parses. On failure the first element is ``None`` and the error is set.
    Selected sources are bounded before decoding, hashing, or parsing.
    """
    try:
        with open_source(file_path, max_bytes=MAX_SELECTED_SOURCE_BYTES) as f:
            data = read_selected_bytes(f)
    except OSError as exc:
        return None, None, str(exc)
    if len(data) > MAX_SELECTED_SOURCE_BYTES:
        return None, None, _selected_source_size_error()
    sha = _sha256_bytes(data)
    try:
        text = decode_session_text(data)
    except UnicodeDecodeError as exc:
        return None, sha, str(exc)
    payload, error = _parse_trajectory_text(text, file_path)
    return replace_lone_surrogates(payload), sha, error


# Keys only the loader may set. Native session-tree converters report the
# sibling logs they merged under the first four, and the loader derives the
# composite identity from them. Object converters (CodeArts, Cursor) return the
# parsed document itself, so these keys must never come from a file's own
# content: `_dsh_merged_sources` would make the loader open, read and hash any
# path the file names, and the others would rewrite its content identity.
_LOADER_STAMPED_KEYS = (
    "_dsh_merged_sources", "_dsh_child_hashes", "_claude_code_child_hashes", "_codex_child_hashes",
    "_source_file_sha256", "_source_merged_count",
    "_import_manifest", "_import_members", "_saved_import_report", "_adapter_declarations",
    "_import_child_positions",
    "_execution_evidence", "_charge_evidence", "_pricing_identity",
)


def _stamp_atif_member_refs(raw: dict, member_id: str) -> None:
    """Link embedded documents to the actual buffer the loader consumed.

    Embedded objects have JSON-pointer coordinates, not independent byte
    streams or files. The selected-file digest covers the complete tree.
    """
    def stamp_charges(record: dict) -> None:
        evidence = record.get("_charge_evidence")
        if isinstance(evidence, dict):
            for fact in evidence["facts"]:
                fact["source_refs"] = [{**ref, "member_id": member_id} for ref in fact["source_refs"]]

    stamp_charges(raw)
    for step in raw.get("_atif_parsed_steps", []):
        if not isinstance(step, dict):
            continue
        stamp_charges(step)
        owners = [step]
        for call in step.get("tool_calls") or []:
            if isinstance(call, dict) and isinstance(call.get("metadata"), dict):
                owners.append(call["metadata"])
        for owner in owners:
            fields = owner.get("field_evidence")
            if not isinstance(fields, dict):
                continue
            for fact in fields.values():
                if not isinstance(fact, dict):
                    continue
                refs = fact.get("source_refs")
                fact["source_refs"] = [{**ref, "member_id": member_id} for ref in refs] if refs else [{"member_id": member_id}]


def load_trajectory(file_path: str, format_hint: str | None = None) -> dict:
    """Load a trajectory file; for any input, a parsed trajectory or ``{"_error": ...}``.

    The never-raise promise is enforced HERE, at the boundary, rather than at
    each site that might fail: converters and normalisers copy values from the
    export as found, and a value of an unexpected type, or JSON nested deeply
    enough to exhaust the recursion limit, used to raise out of whichever line
    touched it first. The traceback goes to the log; the caller
    gets a message. See :func:`_load_trajectory_unguarded` for the dispatch.
    The selected native file or ZIP container is bounded before decoding.
    Adapter-specific and archive-member limits may be stricter.
    """
    from ..errors import LoadError

    try:
        # Every converter's output, children included, passes through here: one
        # pass keeps half-surrogates out of every view, hash, chart and export.
        return replace_lone_surrogates(_load_trajectory_unguarded(file_path, format_hint))
    except LoadError as exc:
        return {"_error": str(exc), "_error_code": exc.code or "load_failed", "_detected": exc.detected}
    except RecursionError:
        return {"_error": "This file nests JSON too deeply to be read safely."}
    except Exception as exc:  # noqa: BLE001 — the contract is "never raise"
        scope = source_read_scope()
        if scope is not None and not scope.log_load_errors:
            return {"_error": "Could not read the selected trajectory."}
        logger.exception("could not load %s", file_path)
        detail = f"{type(exc).__name__}: {exc}"
        return {"_error": f"Could not read this file as a trajectory ({detail[:200]})."}


def _load_trajectory_unguarded(file_path: str, format_hint: str | None = None) -> dict:
    """Load a trajectory file via the content dispatcher.

    Reads the file once (sha256 of those exact bytes), sniffs JSON object vs
    event array vs JSONL, detects format, then converts. ``format_hint``
    forces a converter when detection is ``unknown``
    and *requires* that format when detection already succeeded.

    Native Claude Code and DeepSeek Harness sessions may include sub-agent
    trees beside the parent file, in a session directory, or in a ZIP bundle.
    """
    from .formats.otlp_files import looks_like_otlp_source

    otlp_source = looks_like_otlp_source(file_path)
    if format_hint == "otlp" and not otlp_source:
        detected = _bounded_non_otlp_format(file_path)
        if detected in FORMAT_LABELS and detected != "otlp":
            return _format_mismatch_error("otlp", detected)
    if format_hint == "otlp" or otlp_source:
        if format_hint in FORMAT_LABELS and format_hint != "otlp":
            return _format_mismatch_error(format_hint, "otlp")
        result = _apply_format(None, "otlp", source_path=file_path)
        result["_source_path"] = file_path
        return result

    if _path_ext(file_path) == ".log":
        return {"_error": "Unsupported file type: .log files are no longer supported."}

    file_path, path_error = resolve_session_path(file_path)
    if path_error:
        return {"_error": path_error}

    try:
        with open_source(file_path, max_bytes=MAX_SELECTED_SOURCE_BYTES) as f:
            data = read_selected_bytes(f)
        if len(data) > MAX_SELECTED_SOURCE_BYTES:
            return {"_error": _selected_source_size_error(), "_error_code": "size_limit"}
        source_sha = _sha256_bytes(data)
        file_sha = source_sha
    except OSError as exc:
        return {"_error": str(exc)}

    ext = _path_ext(file_path)
    if ext == ".zip" or (data.startswith(b"PK") and ext not in {".json", ".jsonl"}):
        return _load_zip_trajectory(file_path, format_hint, source_sha, data)

    from .formats.dsh_native import looks_like_native_dsh_source, native_events
    from .live_codex_append import _LiveCodexAppendReadScope

    scope = source_read_scope()
    decoded = scope.decoded_payload(file_path) if isinstance(scope, _LiveCodexAppendReadScope) else None
    if decoded is not None:
        payload, parse_error = decoded, None
    elif looks_like_native_dsh_source(file_path, data):
        payload, parse_error = native_events(data, file_path), None
    else:
        try:
            text = decode_session_text(data)
        except UnicodeDecodeError as exc:
            return {"_error": str(exc)}
        payload, parse_error = _parse_trajectory_text(text, file_path)
    if parse_error:
        return {"_error": parse_error}

    source_records = record_count(payload)
    if isinstance(payload, list) and any(isinstance(item, dict) and _looks_like_atif_object(item) for item in payload):
        return {"_error": "ATIF requires one complete JSON object, not an event stream or array.",
                "_error_code": "invalid_atif", "_detected": "atif"}
    payload = _normalize_payload(payload, file_path)
    if isinstance(payload, dict):
        for key in _LOADER_STAMPED_KEYS:
            payload.pop(key, None)
        if payload.get("type") == "agent-trajviz-trajectory":
            # Sorted snapshots can place the discriminator beyond the API's
            # cheap prefix probe. Return the parsed document for its existing
            # schema validation and explicit-format mismatch gate, instead of
            # treating a selected source format as a native-converter request.
            return payload
    detected = detect_format(payload)
    hint = format_hint if format_hint in FORMAT_LABELS else None
    fmt, reason = _resolve_format(detected, hint)
    if reason == "mismatch":
        return _format_mismatch_error(hint or "", detected)

    if fmt in {"opencode", "codearts", "icode"}:
        _discard_native_evidence_claims(payload)
    result = _apply_format(payload, fmt, source_path=file_path)
    merged_sources = result.pop("_dsh_merged_sources", None)
    dsh_child_hashes = result.pop("_dsh_child_hashes", None)
    claude_children = result.pop("_claude_code_child_hashes", None)
    codex_children = result.pop("_codex_child_hashes", None)
    import_members = result.pop("_import_members", [])
    result.pop("_import_child_positions", None)
    if "_error" in result:
        return result
    # The resolved selection is authoritative even when the input lacked the
    # normal identifying markers and the caller selected its converter.
    result["_source_format"] = fmt
    result["_source_path"] = file_path
    if not (isinstance(payload, list) and fmt in {"claude_code", "codex"}) and fmt != "otlp":
        result["_input_files"] = [str(Path(file_path).resolve())]
    if merged_sources:
        result["_input_files"].extend(path for _, path in merged_sources)
    result["_input_files"] = [str(Path(path).resolve()) for path in result.get("_input_files", []) if path]
    if fmt == "otlp":
        # The OTLP reader hashes the exact bytes it consumed and stamps the
        # selected session/profile identity; retain it on fallback detection.
        return result
    if claude_children:
        result["_source_file_sha256"] = source_sha
        result["_source_merged_count"] = len(claude_children)
        source_sha = claude_tree_sha256(source_sha, claude_children)
    if codex_children:
        result["_source_file_sha256"] = source_sha
        result["_source_merged_count"] = len(codex_children)
        source_sha = _codex_tree_sha256(source_sha, codex_children)
    if merged_sources:
        # A DSH export is a TREE: the converter merged sibling
        # `subagents/<id>/session.jsonl` logs that are not in `source_sha`, so
        # the parent file's bytes do not identify what is displayed — two trees
        # with identical parents and different children would hash alike and
        # attribution would certify either as the other. Keep the plain sha for
        # display/debug and make the identity cover the whole tree.
        result["_source_file_sha256"] = source_sha
        result["_source_merged_count"] = len(merged_sources)
        source_sha = _dsh_tree_sha256(source_sha, merged_sources, dsh_child_hashes)
    # The displayed content's immutable identity — the sha256 of the EXACT
    # bytes parsed above (one read, one buffer): attribution requires the
    # canonical real export to still have these bytes at diagnosis time
    # (TOCTOU guard — never diagnose bytes the UI isn't showing).
    result["_source_sha256"] = source_sha
    info = result.get("info") if isinstance(result.get("info"), dict) else {}
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    parent_id = info.get("id") or metadata.get("session_id")
    stamp_file_import(result, format_id=fmt, source_path=file_path, source_sha=file_sha,
                      adapter=builtin_adapter(fmt, dialect=payload.get("schema_version") if fmt == "atif" else None), members=[
                          manifest_member(portable_name(file_path), "parent", sha256=file_sha,
                                          byte_size=len(data), records=source_records, session_id=parent_id,
                                          parent_id=_recorded_parent_identity(payload, fmt)),
                          *import_members,
                      ])
    if fmt == "atif":
        _stamp_atif_member_refs(result, f"parent:{portable_name(file_path)}")
    return result


def _bounded_non_otlp_format(file_path: str) -> str:
    """Recognize an explicitly mismatched JSON source without converting it.

    Forcing OTLP must not fall back to the native loader's unbounded read or
    sibling-session discovery before the bounded capture reader can refuse it.
    """
    from ..errors import LoadError
    from .formats.otlp_files import MAX_MEMBER_BYTES, _open_file
    from pathlib import Path

    try:
        with _open_file(Path(file_path)) as handle:
            data = handle.read(MAX_MEMBER_BYTES + 1)
        if len(data) > MAX_MEMBER_BYTES:
            raise LoadError("OTLP capture size limit exceeded", code="size_limit", path=file_path)
        payload, error = _parse_trajectory_text(data.decode("utf-8-sig"), file_path)
        return detect_format(_normalize_payload(payload, file_path)) if error is None else "unknown"
    except (OSError, UnicodeError, ValueError, RecursionError):
        return "unknown"


def _sha256_bytes(data: bytes) -> str:
    import hashlib

    return hashlib.sha256(data).hexdigest()


def _recorded_parent_identity(payload: Any, fmt: str) -> str | None:
    """A declared parent reference, never a source path to discover or open."""
    if not isinstance(payload, list):
        return None
    if fmt == "codex":
        from .formats.codex_files import parent_thread_id, session_meta

        return parent_thread_id(session_meta(payload)) or None
    if fmt in {"pi", "dsh"}:
        header = next((event for event in payload if isinstance(event, dict) and event.get("type") == "session"), {})
        value = header.get("parentSession")
        return value if isinstance(value, str) and value else None
    return None


def _stamp_otlp_identity(raw: dict) -> None:
    """Identify the selected run separately from its source artifact bytes."""
    import json

    metadata = raw["_otel"]
    capture_sha = raw.get("_source_capture_sha256") or raw["_source_sha256"]
    selection = {"capture_sha256": capture_sha, "session_id": metadata.get("session_id"),
                 "profile": metadata.get("profile"), "profile_version": metadata.get("profile_version")}
    identity = _sha256_bytes(b"trajviz-otlp-run-v1\x00" + json.dumps(
        selection, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
    raw["_source_capture_sha256"] = capture_sha
    raw["_source_sha256"] = identity
    metadata.update(capture_sha256=capture_sha, run_sha256=identity)


def _dsh_tree_sha256(
    parent_sha: str, merged_sources: list[tuple[str, str]], child_hashes: dict[str, str] | None = None,
) -> str:
    """Content identity of a DSH export tree: parent log + merged child logs.

    Domain-separated so it can never collide with a plain file sha256, and keyed
    on each child's SESSION ID (see ``_dsh_merged_source_key``) so relocating or
    re-downloading the export does not change the identity of the same run.
    Computed ONLY when at least one child was merged, which is what keeps every
    single-file load — every other DSH load and every other format — on the
    plain sha256 it has always had.

    The bundled evaluator uses this loader for its canonical composite identity;
    child changes invalidate both the displayed run and evaluation caches.
    """
    import hashlib

    h = hashlib.sha256(b"trajviz-dsh-tree-v1\n")
    h.update(b"parent\x00" + parent_sha.encode() + b"\n")
    for key, path in sorted(merged_sources):
        if child_hashes and key in child_hashes:
            child_sha = child_hashes[key]
            h.update(key.encode() + b"\x00" + child_sha.encode() + b"\n")
            continue
        try:
            with open_source(path, max_bytes=MAX_SELECTED_SOURCE_BYTES) as f:
                child_sha = _sha256_bytes(f.read())
        except OSError:
            # It parsed moments ago; if it has since vanished the identity must
            # still differ from any tree whose children are all readable.
            child_sha = "unreadable"
        h.update(key.encode() + b"\x00" + child_sha.encode() + b"\n")
    return h.hexdigest()


def _codex_tree_sha256(parent_sha: str, child_hashes: dict[str, str]) -> str:
    """Identify the exact verified parent and child bytes merged into a run."""
    import hashlib

    digest = hashlib.sha256(b"trajviz-codex-tree-v1\n")
    digest.update(b"parent\x00" + parent_sha.encode() + b"\n")
    for key, child_sha in sorted(child_hashes.items()):
        digest.update(key.encode() + b"\x00" + child_sha.encode() + b"\n")
    return digest.hexdigest()
