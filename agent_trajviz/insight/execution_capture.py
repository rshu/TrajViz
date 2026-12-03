"""Bounded, inert converter-owned facts for recorded execution relationships.

This is provenance carried by a loaded snapshot, not authenticated runtime
truth. No fact in this first profile establishes a blocking prerequisite.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .._json_contracts import copy_json

MAX_SPANS = 64
MAX_RELATIONS = 128
MAX_LINKS = 128
MAX_REFS = 256
PROFILES = {"codex_native_v1", "claude_code_otlp_v1"}
RELATION_PROFILES = {
    "codex_call_result_v1", "codex_multi_agent_v1_terminal_wait",
    "codex_multi_agent_v2_mailbox_wait", "codex_lifecycle_other", "claude_code_otlp_v1",
}
RELATION_KINDS = {
    "call_result", "spawns", "waits_for", "completion_observed", "mailbox_wait",
    "submission", "previous_status", "resume_status", "message_sent", "followup_requested",
    "span_parent", "span_link", "contains_execution", "contains_permission_wait",
}
ACTIONS = {
    "call_result", "spawn_agent", "wait_agent", "send_input", "close_agent", "resume_agent",
    "send_message", "followup_task", "interrupt_agent", "span_parent", "span_link",
    "contains_execution", "contains_permission_wait",
}
STATUSES = {
    "requested", "observed", "acknowledged", "pending_init", "running", "completed",
    "errored", "interrupted", "shutdown", "not_found", "timed_out", "update_available", "unknown",
}
TIMING_KINDS = {"instant", "execution", "permission_wait", "inclusive_envelope", "receipt_envelope", "unknown"}
EVIDENCE = {"observed", "derived", "estimated", "partial", "unavailable", "unknown"}
_REF_FIELDS = {
    "step_position", "workflow_index", "member_id", "session_id", "thread_id", "message_id",
    "raw_index", "part_index", "tool_call_index", "call_id", "trajectory_id", "json_pointer",
}
_COORDINATES = {"step_position", "workflow_index", "raw_index", "part_index", "tool_call_index"}


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid execution evidence sidecar.")


def _string(value: object, *, empty: bool = False) -> bool:
    return isinstance(value, str) and (empty or bool(value)) and len(value) <= 4096


def _integer(value: object, *, nullable: bool = False) -> bool:
    return (nullable and value is None) or (type(value) is int and 0 <= value <= 2**64 - 1)


def _refs(value: object) -> None:
    _require(isinstance(value, list) and len(value) <= MAX_REFS)
    for ref in value:
        _require(isinstance(ref, dict) and not (set(ref) - _REF_FIELDS))
        for key, item in ref.items():
            _require(item is None or (_integer(item) if key in _COORDINATES else _string(item, empty=True)))
            if key == "json_pointer" and isinstance(item, str):
                _require(item == "" or item.startswith("/"))


def validate_execution_evidence(value: object) -> dict[str, Any]:
    """Copy a version-1 sidecar, rejecting oversized/unknown executable claims.

    Up to 1 MiB, 25,000 JSON nodes and 24 nesting levels are accepted. Native
    names/identifiers and source coordinates are data only and never paths to
    resolve. Every currently supported relation must remain nonblocking.
    """
    try:
        result = copy_json(value, name="execution evidence", max_depth=24, max_nodes=25_000, max_bytes=1_048_576)
        _require(isinstance(result, dict) and set(result) == {
            "schema_version", "producer", "profile", "source_refs", "relations", "spans", "truncated",
        })
        _require(type(result["schema_version"]) is int and result["schema_version"] == 1)
        _require(result["producer"] in {"codex", "otlp"} and result["profile"] in PROFILES)
        _require((result["producer"] == "codex") == (result["profile"] == "codex_native_v1"))
        _refs(result["source_refs"])
        _require(isinstance(result["relations"], list) and len(result["relations"]) <= MAX_RELATIONS)
        for relation in result["relations"]:
            _require(isinstance(relation, dict) and set(relation) == {
                "kind", "target", "basis", "profile", "action", "status", "source_refs", "blocking_prerequisite",
            })
            _require(relation["kind"] in RELATION_KINDS and relation["profile"] in RELATION_PROFILES)
            _require(relation["action"] in ACTIONS and relation["status"] in STATUSES)
            _require(_string(relation["basis"]) and relation["blocking_prerequisite"] is False)
            _refs(relation["source_refs"])
            target = relation["target"]
            _require(target is None or isinstance(target, dict))
            if target is not None:
                _require(not (set(target) - {"kind", "id", "trace_id", "span_id", "scope_id", "raw_index"}))
                _require(target.get("kind") in {"agent", "span", "call"})
                _require(all(_integer(item) if key == "raw_index" else _string(item)
                             for key, item in target.items() if key != "kind"))
                _require((target["kind"] == "span" and {"trace_id", "span_id"} <= set(target))
                         or (target["kind"] != "span" and "id" in target))
            kind, profile, action, status = (relation[key] for key in ("kind", "profile", "action", "status"))
            if result["producer"] == "otlp":
                _require(profile == "claude_code_otlp_v1" and kind in {
                    "span_parent", "span_link", "contains_execution", "contains_permission_wait",
                } and action == kind and status == "observed" and target is not None and target["kind"] == "span")
            elif profile == "codex_call_result_v1":
                _require(kind == action == "call_result" and status == "observed" and target is not None
                         and target["kind"] == "call" and len(relation["source_refs"]) == 2)
            elif profile == "codex_multi_agent_v1_terminal_wait":
                _require(action == "wait_agent" and (
                    (kind == "waits_for" and status == "requested" and target is not None and target["kind"] == "agent")
                    or (kind == "completion_observed" and status in {"completed", "errored", "interrupted", "shutdown", "not_found"}
                        and target is not None and target["kind"] == "agent")
                    or (kind == "mailbox_wait" and status == "timed_out" and target is None)))
            elif profile == "codex_multi_agent_v2_mailbox_wait":
                _require(kind == "mailbox_wait" and action == "wait_agent" and target is None
                         and status in {"timed_out", "update_available"})
            else:
                _require(profile == "codex_lifecycle_other" and target is not None and target["kind"] == "agent")
                _require((kind == "spawns" and action == "spawn_agent" and status == "acknowledged")
                         or (kind == "submission" and action == "send_input" and status == "acknowledged")
                         or (kind == "previous_status" and action in {"close_agent", "interrupt_agent"}
                             and status in {"pending_init", "running", "completed", "errored", "interrupted", "shutdown", "not_found"})
                         or (kind == "resume_status" and action == "resume_agent"
                             and status in {"pending_init", "running", "completed", "errored", "interrupted", "shutdown", "not_found"})
                         or (kind == "message_sent" and action == "send_message" and status == "requested")
                         or (kind == "followup_requested" and action == "followup_task" and status == "requested"))
        _require(isinstance(result["spans"], list) and len(result["spans"]) <= MAX_SPANS)
        _require(result["producer"] != "codex" or not result["spans"])
        for span in result["spans"]:
            _require(isinstance(span, dict) and set(span) == {
                "trace_id", "span_id", "parent_span_id", "span_kind", "links", "timing", "source_refs",
                "dropped_links_count", "dropped_events_count", "dropped_attributes_count", "conflicting_identity",
            })
            _require(_string(span["trace_id"]) and _string(span["span_id"]) and _string(span["parent_span_id"], empty=True))
            _require(span["span_kind"] in {"operation", "execution", "permission_wait", "context", "unknown"})
            _require(type(span["conflicting_identity"]) is bool)
            _require(all(_integer(span[key]) for key in ("dropped_links_count", "dropped_events_count", "dropped_attributes_count")))
            _refs(span["source_refs"])
            _require(isinstance(span["links"], list) and len(span["links"]) <= MAX_LINKS)
            for link in span["links"]:
                _require(isinstance(link, dict) and set(link) == {"trace_id", "span_id"})
                _require(_string(link["trace_id"]) and _string(link["span_id"]))
            timing = span["timing"]
            _require(isinstance(timing, dict) and set(timing) == {
                "start_ns", "end_ns", "duration_ns", "kind", "evidence", "clock_domain", "source_refs",
            })
            _require(all(_integer(timing[key], nullable=True) for key in ("start_ns", "end_ns", "duration_ns")))
            _require(timing["kind"] in TIMING_KINDS and timing["evidence"] in EVIDENCE and timing["clock_domain"] is None)
            _refs(timing["source_refs"])
            if timing["start_ns"] is not None and timing["end_ns"] is not None:
                _require(timing["end_ns"] >= timing["start_ns"])
                _require(timing["duration_ns"] in (None, timing["end_ns"] - timing["start_ns"]))
        truncated = result["truncated"]
        _require(isinstance(truncated, dict) and set(truncated) == {"relations", "spans", "links", "source_refs"})
        _require(all(_integer(item) for item in truncated.values()))
    except (TypeError, KeyError, RecursionError, ValueError) as exc:
        raise ValueError("Invalid execution evidence sidecar.") from exc
    return result


def execution_evidence(*, producer: str, profile: str, source_refs=(), relations=(), spans=(), truncated=None) -> dict:
    """Build a validated converter envelope; builders disclose any truncation."""
    return validate_execution_evidence({
        "schema_version": 1, "producer": producer, "profile": profile, "source_refs": list(source_refs),
        "relations": list(relations), "spans": list(spans),
        "truncated": {"relations": 0, "spans": 0, "links": 0, "source_refs": 0, **(truncated or {})},
    })


def _native_call_coordinate(ref: Mapping[str, Any]) -> tuple[str, int, str] | None:
    scope, raw_index, call_id = ref.get("session_id"), ref.get("raw_index"), ref.get("call_id")
    if not isinstance(scope, str) or not scope or type(raw_index) is not int or not isinstance(call_id, str) or not call_id:
        return None
    return scope, raw_index, call_id


def matching_codex_result_fields(
    call: dict[str, Any], *, facts: Mapping[str, Mapping[str, Any]] | None = None,
) -> frozenset[str]:
    """Find result fields whose native receipt agrees with the recorded call association."""
    metadata = call.get("metadata")
    identity = call.get("tool_id")
    if not isinstance(metadata, Mapping) or not isinstance(identity, str) or not identity:
        return frozenset()
    try:
        capture = validate_execution_evidence(metadata.get("_execution_evidence"))
    except (TypeError, ValueError):
        return frozenset()
    if capture["producer"] != "codex" or capture["profile"] != "codex_native_v1":
        return frozenset()

    result_fields = ("tool_outputs", "tool_outcomes")
    if facts is None:
        from .native_evidence import get_field_evidence

        facts = {field: get_field_evidence(call, field, tool=True) for field in ("tool_inputs", *result_fields)}
    coordinates = {
        field: {_native_call_coordinate(ref) for ref in fact.get("source_refs", ()) if isinstance(ref, Mapping)}
        for field, fact in facts.items() if fact.get("status") in {"observed", "derived", "partial"}
    }
    matched: set[str] = set()
    for relation in capture["relations"]:
        if relation["kind"] != "call_result":
            continue
        call_ref, result_ref = (_native_call_coordinate(ref) for ref in relation["source_refs"])
        if call_ref is None or result_ref is None:
            continue
        target = relation["target"]
        expected = target.get("scope_id"), target.get("raw_index"), identity
        if target.get("id") != identity or call_ref != expected or call_ref not in coordinates.get("tool_inputs", ()):
            continue
        if result_ref[0] != call_ref[0] or result_ref[1] <= call_ref[1] or result_ref[2] != identity:
            continue
        matched.update(field for field in result_fields if result_ref in coordinates.get(field, ()))
    return frozenset(matched)
