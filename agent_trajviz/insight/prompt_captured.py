"""Project a saved client JSON capture into the shared prompt inspector."""

from __future__ import annotations

from collections.abc import Mapping
import json
from typing import Any

from .request_capture import BODY_FIELDS, RequestCapture, _plain, _text

_LIMITATIONS = [
    "Saved client request content is scoped to this attachment. Provider receipt and processing are unverified.",
    "Omitted or redacted fields remain unknown. Estimates cover visible content only.",
]


def inspect_captured(capture: RequestCapture | None, steps: list[dict], request_id: str | None,
                     *, detail_cache: dict) -> dict:
    if capture is None:
        if request_id is not None:
            raise ValueError(f"Unknown prompt request id: {request_id}")
        return {"available": False, "requests": [], "selected_request": None,
                "limitations": ["No saved client request capture is attached."]}
    catalog: dict[str, dict] = {}
    for recorded in capture.requests:
        identifier = recorded["request_id"]
        position = recorded["canonical_position"]
        step = steps[position]
        predecessor = capture.by_id.get(recorded.get("previous_request_id"))
        availability = capture.availability[identifier]
        body = recorded["body"]
        parameters = body.get("parameters", {})
        model = recorded.get("model", parameters.get("model", ""))
        child = step.get("is_sub_agent") is True or bool(step.get("parent_agent_id"))
        agent = recorded.get("agent_id") or (step.get("agent") if child else "")
        # As in capture lineage and the trajectory view, a child's own session
        # names it when no agent label was recorded.
        sid, parent = _text(step.get("session_id")), _text(step.get("parent_session_id"))
        actor = agent or (sid if child and sid and parent and sid != parent else "")
        index = step.get("index")
        events = [{"kind": "request_snapshot", "label": "Request snapshot recorded", "evidence": "captured"}]
        if predecessor is not None:
            # Compare JSON digests, as groups_changed and the parameter table compare
            # JSON text: Python equality would treat false, 0 and 0.0 as unchanged.
            digests, older = capture.field_digests[identifier], capture.field_digests[predecessor["request_id"]]
            for field, kind, label in (
                ("system", "system_changed", "System instructions changed"),
                ("tools", "tools_changed", "Tool definitions changed"),
                ("parameters", "parameters_changed", "Request parameters changed"),
            ):
                if field in digests and field in older and digests[field] != older[field]:
                    events.append({"kind": kind, "label": label, "evidence": "captured"})
        catalog[identifier] = {
            "id": identifier, "label": f"Client request {identifier}", "evidence": "captured",
            "scope": "recorded_request", "capture_basis": "recorded_client_json",
            "session_id": str(recorded.get("session_id") or step.get("session_id") or ""),
            "agent_id": str(agent or ""),
            "actor_kind": "subagent" if child and actor else "unknown_child" if child else "main",
            "actor_name": str(actor or "") if child else "",
            "model": model if isinstance(model, str) else "",
            "branch_id": recorded.get("branch_id") or step.get("branch_id") or None,
            "context_id": capture.lineage_ids[identifier],
            "step_index": index if type(index) is int else None,
            "step_position": position, "timestamp_ms": recorded.get("timestamp_ms"),
            "previous_request_id": recorded.get("previous_request_id"),
            "missing_references": [], "prompt_events": events,
            "known_fields": [field for field in BODY_FIELDS if availability[field] == "recorded"],
            "omitted_fields": [field for field in BODY_FIELDS if availability[field] != "recorded"],
        }

    def load(identifier: str) -> dict:
        recorded = capture.by_id[identifier]
        body = _plain(recorded["body"])
        summary = catalog[identifier]
        omitted = summary["omitted_fields"]
        parameters = body.get("parameters", {})
        provider = recorded.get("provider")
        referenced_context = (
            provider == "openai" and bool(parameters.get("previous_response_id"))
            or provider == "anthropic" and bool(parameters.get("previous_message_id"))
        )
        limitations = list(_LIMITATIONS)
        if referenced_context:
            limitations.append("The saved request refers to provider-side history whose content is unavailable here.")
        source = {"record": "client_json_capture", "capture_id": capture.capture_id,
                  "capture_sha256": capture.sha256, "request_id": identifier,
                  "step_position": summary["step_position"]}
        refs: dict[str, list[dict]] = {}
        for field, key in (("system", "system_refs"), ("tools", "tools_refs"), ("messages", "message_refs")):
            values = body.get(field, [])
            pointers = ([f"/body/{field}/{index}" for index in range(len(values))] if isinstance(values, list)
                        else [f"/body/{field}"] if values else [])
            refs[key] = [{**source, "json_pointer": pointer} for pointer in pointers]
        detail: dict[str, Any] = {
            **summary, **refs, "system": body.get("system", []), "tools": body.get("tools", []),
            "messages": body.get("messages", []), "parameters": body.get("parameters", {}),
            "parameter_source": {**source, "json_pointer": "/body/parameters"} if "parameters" in body else None,
            "field_availability": dict(capture.availability[identifier]),
            "sources": [source], "limitations": limitations,
            "evidence_quality": {
                "status": "partial" if omitted or referenced_context else "complete",
                "content_complete": not omitted and not referenced_context,
                "missing_references": [], "unsupported_settings": [], "transport_omitted": True,
                "provider_request_verified": False,
                "estimation": {"token_counts": "character_estimate", "provider_request_verified": False},
                "limitations": list(limitations),
            },
        }
        if "response" in recorded:
            detail["response"] = _plain(recorded["response"])
        if "provider" in recorded:
            detail["provider"] = recorded["provider"]
        if identifier in capture.source_bindings:
            detail["source_bindings"] = _plain(capture.source_bindings[identifier])
        return detail

    wanted = request_id if request_id is not None else next(reversed(catalog))
    if wanted not in catalog:
        raise ValueError(f"Unknown prompt request id: {request_id}")
    detail_cache["load"] = load
    return {"available": True, "requests": list(catalog.values()), "selected_request": load(wanted),
            "capture": {"id": capture.capture_id, "profile": capture.profile, "sha256": capture.sha256},
            "limitations": list(_LIMITATIONS)}


def component_identity(kind: str, value: Any, detail: dict, tool_counts: Mapping[str, int]) -> str | None:
    if kind == "system" and isinstance(detail.get("system"), str):
        return "client:system"
    if isinstance(value, dict):
        if kind == "tool" and isinstance(name := value.get("name"), str) and tool_counts.get(name) == 1:
            return f"client:tool:{name}"
        if kind in {"system", "message"} and isinstance(identifier := value.get("id"), str) and identifier:
            return f"client:{kind}:{identifier}"
    return None


def parameter_changes(before: dict, after: dict) -> list[dict]:
    """Compare settings only when both complete settings objects were recorded."""
    result = []
    for key in sorted(before.keys() | after.keys()):
        old, new = before.get(key), after.get(key)
        if (key in before) != (key in after) or json.dumps(old, sort_keys=True) != json.dumps(new, sort_keys=True):
            result.append({"name": key, "before_known": key in before, "after_known": key in after,
                           "before": old, "after": new})
    return result
