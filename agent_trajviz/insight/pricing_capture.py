"""Bounded native monetary observations, separate from modeled pricing.

Recorded charges are source claims, never verified provider invoices. Currency
and overlapping scopes stay unknown unless a named source contract supplies
them. This module performs no file, network, provider or settings access.
"""
from __future__ import annotations

from decimal import Decimal, InvalidOperation, localcontext
import hashlib
import json
import math
import re
from typing import Any

from .._json_contracts import copy_json
from .native_evidence import field_evidence

MAX_FACTS = 64
MAX_FACT_BYTES = 524_288
MAX_AMOUNT_CHARS = 512
PROFILES = {name: name + "_recorded_charge_v1" for name in ("atif", "opencode", "pi")}
_KINDS = {"source_step_charge", "source_component_charge", "source_aggregate"}
_SCOPES = {"loaded_row", "document_summary", "whole_session_all_branches", "unknown"}
_SCOPE_KEYS = {"session_id", "trajectory_id", "document_pointer", "message_id", "native_charge_id"}
_PLAIN = re.compile(r"(?:0|[1-9][0-9]*)(?:\.[0-9]+)?\Z")
_FACT_KEYS = {"id", "kind", "amount_decimal", "currency", "currency_basis", "accounting_scope", "scope_identity",
              "includes_children", "covered_positions", "source_refs", "status", "basis", "precision",
              "participates_in_current_recording", "copied_context", "overlap_group", "alias_status"}


class _CapturedChargeEvidence(dict):
    """In-process converter receipt; JSON cannot supply this ownership tag."""


def is_converter_charge_evidence(value: object) -> bool:
    return isinstance(value, _CapturedChargeEvidence)


def _native_identity(value: object) -> str | None:
    return value if isinstance(value, str) and value and len(value) <= 4096 else None


def _require(condition: bool) -> None:
    if not condition:
        raise ValueError("Invalid recorded charge evidence.")


def _text(value: object, *, nullable: bool = False, empty: bool = False) -> bool:
    return nullable and value is None or isinstance(value, str) and (empty or bool(value)) and len(value) <= 4096


def amount_decimal(value: object) -> tuple[str | None, str]:
    """Return a canonical decimal and the source precision without float math."""
    if isinstance(value, bool):
        return None, "unknown"
    if isinstance(value, str):
        if len(value) > MAX_AMOUNT_CHARS or not _PLAIN.fullmatch(value):
            return None, "unknown"
        precision = "decimal_lexeme"
    elif type(value) is int:
        if value < 0 or value.bit_length() > 1700:
            return None, "unknown"
        precision = "exact_integer"
    elif isinstance(value, float):
        if not math.isfinite(value) or value < 0:
            return None, "unknown"
        precision = "binary_float_import"
    else:
        return None, "unknown"
    try:
        number = Decimal(str(value))
        if not number.is_finite() or number < 0:
            return None, "unknown"
        rendered = format(number, "f")
    except (InvalidOperation, ValueError, OverflowError):
        return None, "unknown"
    if "." in rendered:
        rendered = rendered.rstrip("0").rstrip(".")
    if number == 0:
        rendered = "0"
    return (rendered, precision) if len(rendered) <= MAX_AMOUNT_CHARS else (None, "unknown")


def validate_charge_evidence(value: object) -> dict[str, Any]:
    """Deep-copy a strict versioned sidecar; source paths never grant access."""
    try:
        data = copy_json(value, name="recorded charge evidence", max_depth=20, max_nodes=10_000, max_bytes=1_048_576)
        _require(isinstance(data, dict) and set(data) == {"schema_version", "producer", "profile", "facts", "truncated_facts"})
        _require(type(data["schema_version"]) is int and data["schema_version"] == 1)
        _require(data["producer"] in PROFILES and data["profile"] == PROFILES[data["producer"]])
        _require(type(data["truncated_facts"]) is int and 0 <= data["truncated_facts"] <= 2**53 - 1)
        _require(isinstance(data["facts"], list) and len(data["facts"]) <= MAX_FACTS)
        identifiers = set()
        for fact in data["facts"]:
            _require(isinstance(fact, dict) and set(fact) == _FACT_KEYS)
            _require(_text(fact["id"]) and fact["id"] not in identifiers)
            identifiers.add(fact["id"])
            _require(fact["kind"] in _KINDS and fact["accounting_scope"] in _SCOPES)
            _require(fact["status"] in {"observed", "derived", "partial", "unavailable", "unknown"})
            _require(_text(fact["basis"]) and fact["precision"] in {"decimal_lexeme", "exact_integer", "binary_float_import", "unknown"})
            amount = fact["amount_decimal"]
            _require(amount is None or isinstance(amount, str) and amount_decimal(amount)[0] == amount)
            _require((amount is None) == (fact["status"] in {"unavailable", "unknown"}))
            _require(fact["currency"] is None or isinstance(fact["currency"], str) and re.fullmatch(r"[A-Z]{3}", fact["currency"]) is not None)
            _require(fact["currency_basis"] in {"source_explicit", "native_profile", "unknown"})
            _require((fact["currency"] is None) == (fact["currency_basis"] == "unknown"))
            if data["producer"] == "atif":
                _require(fact["currency"] == "USD" and fact["currency_basis"] == "native_profile")
            else:
                _require(fact["currency_basis"] != "native_profile")
            scope = fact["scope_identity"]
            _require(isinstance(scope, dict) and set(scope) == _SCOPE_KEYS)
            _require(all(_text(item, nullable=True, empty=key == "document_pointer") for key, item in scope.items()))
            pointer = scope["document_pointer"]
            _require(pointer is None or pointer == "" or pointer.startswith("/"))
            if pointer is not None:
                field_evidence("observed", basis="charge_scope", source_refs=[{"json_pointer": pointer}])
            _require(fact["includes_children"] is None or type(fact["includes_children"]) is bool)
            positions = fact["covered_positions"]
            _require(positions is None or isinstance(positions, list) and len(positions) <= 200
                     and all(type(item) is int and 0 <= item <= 2**53 - 1 for item in positions)
                     and len(set(positions)) == len(positions))
            _require(isinstance(fact["source_refs"], list) and len(fact["source_refs"]) <= 4)
            field_evidence("observed", basis="recorded_charge", source_refs=fact["source_refs"])
            _require(type(fact["participates_in_current_recording"]) is bool and type(fact["copied_context"]) is bool)
            _require(not fact["participates_in_current_recording"] or (fact["accounting_scope"] == "loaded_row" and not fact["copied_context"]))
            _require(_text(fact["overlap_group"], nullable=True) and fact["alias_status"] in {"distinct", "unknown"})
    except (KeyError, TypeError, ValueError, RecursionError) as exc:
        raise ValueError("Invalid recorded charge evidence.") from exc
    return data


def charge_evidence(*, producer: str, facts=(), truncated_facts: int = 0) -> dict:
    """Bound a converter preview without truncating any retained identifier."""
    kept, size, seen = [], 0, set()
    for fact in facts:
        if fact["id"] in seen:
            continue
        seen.add(fact["id"])
        amount = len(json.dumps(fact, ensure_ascii=True))
        if len(kept) >= MAX_FACTS or size + amount > MAX_FACT_BYTES:
            truncated_facts += 1
        else:
            kept.append(fact)
            size += amount
    return _CapturedChargeEvidence(validate_charge_evidence({"schema_version": 1, "producer": producer, "profile": PROFILES[producer],
                                     "facts": kept, "truncated_facts": truncated_facts}))


def recorded_charge(value: object, *, producer: str, kind: str, basis: str, accounting_scope: str,
                    scope_identity: dict, source_refs, currency=None, currency_basis="unknown",
                    copied_context=False, overlap_group=None, alias_status="unknown", includes_children=None) -> dict:
    amount, precision = amount_decimal(value)
    scope = {key: scope_identity.get(key) for key in _SCOPE_KEYS}
    refs = field_evidence("observed", basis="recorded_charge", source_refs=list(source_refs)[:4])["source_refs"]
    identity = [PROFILES[producer], kind, basis, scope, refs]
    return {"id": "charge:" + hashlib.sha256(json.dumps(identity, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:32],
            "kind": kind, "amount_decimal": amount, "currency": currency, "currency_basis": currency_basis,
            "accounting_scope": accounting_scope, "scope_identity": scope, "includes_children": includes_children,
            "covered_positions": None, "source_refs": refs, "status": "observed" if amount is not None else "unavailable",
            "basis": basis, "precision": precision, "participates_in_current_recording": accounting_scope == "loaded_row" and not copied_context,
            "copied_context": copied_context, "overlap_group": overlap_group, "alias_status": alias_status}


def capture_opencode_message(message: dict, *, raw_index: int, session_id: str = "", flat: bool = False,
                             native_v2: bool = False) -> dict:
    """Capture only recognized OpenCode message/finish charge locations."""
    info = message if flat else message.get("info", {})
    info = info if isinstance(info, dict) else {}
    sid = _native_identity(info.get("sessionID")) or _native_identity(session_id)
    mid = _native_identity(info.get("id"))
    scope = {"session_id": sid, "message_id": mid}
    overlap = "opencode:" + hashlib.sha256(json.dumps([sid, mid, raw_index]).encode()).hexdigest()[:24]
    base = f"/messages/{raw_index}"
    refs = {key: value for key, value in {"raw_index": raw_index, "session_id": sid, "message_id": mid}.items() if value is not None}
    facts = []
    if "cost" in info and info["cost"] is not None:
        facts.append(recorded_charge(info["cost"], producer="opencode", kind="source_step_charge",
                                     basis="opencode.message_cost", accounting_scope="loaded_row", scope_identity=scope,
                                     source_refs=[{**refs, "json_pointer": base + ("/cost" if flat else "/info/cost")}], overlap_group=overlap))
    parts = message.get("content") if flat and native_v2 else message.get("parts")
    if flat and not native_v2:
        parts = message.get("content") if isinstance(message.get("content"), list) else []
    for index, part in enumerate(parts if isinstance(parts, list) else []):
        if isinstance(part, dict) and part.get("type") in {"step_finish", "step-finish"} and part.get("cost") is not None:
            facts.append(recorded_charge(part["cost"], producer="opencode", kind="source_component_charge",
                                         basis="opencode.step_finish_cost", accounting_scope="loaded_row",
                                         scope_identity={**scope, "native_charge_id": _native_identity(part.get("id"))},
                                         source_refs=[{**refs, "part_index": index,
                                                       "json_pointer": f"{base}/{'content' if flat else 'parts'}/{index}/cost"}],
                                         overlap_group=overlap))
    return charge_evidence(producer="opencode", facts=facts)


def capture_pi_event(event: dict, *, raw_index: int, session_id: str = "", prefix: str = "") -> dict:
    session_id = _native_identity(session_id) or ""
    message = event.get("message")
    if event.get("type") == "message" and (not isinstance(message, dict) or message.get("role") not in {"assistant", "toolResult"}):
        return charge_evidence(producer="pi")
    source = message if event.get("type") == "message" and isinstance(message, dict) else event
    usage = source.get("usage") if event.get("type") in {"message", "usage", "compaction", "branch_summary"} else None
    cost = usage.get("cost") if isinstance(usage, dict) else None
    facts = []
    if isinstance(cost, dict) and cost.get("total") is not None:
        pointer = prefix + ("/message" if source is message else "") + "/usage/cost/total"
        ref = {"raw_index": raw_index, "json_pointer": pointer, **({"session_id": session_id} if session_id else {}),
               **({"message_id": identity} if (identity := _native_identity(event.get("id"))) else {})}
        facts.append(recorded_charge(cost["total"], producer="pi", kind="source_step_charge", basis="pi.final_event_usage_cost_total",
                                     accounting_scope="loaded_row", scope_identity={"session_id": session_id or None,
                                     "message_id": _native_identity(event.get("id"))}, source_refs=[ref], alias_status="distinct"))
    return charge_evidence(producer="pi", facts=facts)


def pi_all_branches_charges(events: list) -> dict:
    facts = [fact for event in events if isinstance(event, dict) for fact in event.get("_charge_evidence", {}).get("facts", [])]
    if not facts:
        return charge_evidence(producer="pi")
    known = [fact for fact in facts if fact["amount_decimal"] is not None]
    with localcontext() as context:
        context.prec = 800
        total = sum((Decimal(fact["amount_decimal"]) for fact in known), Decimal(0))
    ref = recorded_charge(format(total, "f") if known else None, producer="pi", kind="source_aggregate",
                          basis="pi.derived_all_branches_final_event_cost_sum", accounting_scope="whole_session_all_branches",
                          scope_identity={"session_id": facts[0]["scope_identity"]["session_id"]},
                          source_refs=[source for fact in known for source in fact["source_refs"]][:4], alias_status="unknown")
    if known and ref["amount_decimal"] is not None:
        ref["status"] = "partial" if len(known) != len(facts) else "derived"
        ref["precision"] = "binary_float_import" if any(fact["precision"] == "binary_float_import" for fact in known) else "decimal_lexeme"
    return charge_evidence(producer="pi", facts=[ref])
