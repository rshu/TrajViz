"""Source-owned billing identity from supported native model records."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

from .._json_contracts import copy_json
from .native_evidence import field_evidence
from .pricing_terms import PricingTermsError, _aware, _time_text

_PROFILES = {"opencode": {"opencode.message_model", "opencode.desktop_model", "opencode.v2_model"},
             "pi": {"pi.assistant_message_model"}}
_KEYS = {"schema_version", "provider_id", "model_id", "origin_quality", "basis", "source_refs", "timestamp", "timestamp_basis"}


class _CapturedPricingIdentity(dict[str, Any]):
    """Fresh adapter receipt. Native JSON cannot set this ownership tag."""


def is_converter_pricing_identity(value: object) -> bool:
    return isinstance(value, _CapturedPricingIdentity)


def _identifier(value: object) -> str | None:
    if (isinstance(value, str) and 1 <= len(value) <= 512 and value == value.strip()
            and not any(ord(character) < 32 or ord(character) == 127 for character in value)
            and "*" not in value and "?" not in value):
        return value
    return None


def _instant(value: object) -> str | None:
    if type(value) is int and 0 <= value <= 253_402_300_799_999:
        return _time_text(datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=value))
    if isinstance(value, str):
        try:
            return _time_text(_aware(value))
        except PricingTermsError:
            return None
    return None


def step_time_instant(value: object) -> str | None:
    """A normalized step's recorded epoch milliseconds as canonical UTC text.

    This is when the recording saved the row, not a provider billing time, so
    callers keep it under its own basis. Non-positive, non-finite and
    out-of-range values are not a clock reading and give ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 < value <= 253_402_300_799_999:
        return None
    return _time_text(datetime(1970, 1, 1, tzinfo=UTC) + timedelta(milliseconds=value))


def capture_pricing_identity(
    provider: object, model: object, *, basis: str, raw_index: int, pointer: str,
    message_id: object, session_id: object, timestamp: object,
) -> dict[str, Any] | None:
    """Record a paired identity before normalization can add defaults."""
    provider_id, model_id = _identifier(provider), _identifier(model)
    if provider_id is None or model_id is None:
        return None
    reference = {"raw_index": raw_index, "json_pointer": pointer}
    for key, value in (("message_id", message_id), ("session_id", session_id)):
        if isinstance(value, str) and 1 <= len(value) <= 4096:
            reference[key] = value
    recorded_time = _instant(timestamp)
    return _CapturedPricingIdentity({"schema_version": 1, "provider_id": provider_id, "model_id": model_id,
        "origin_quality": "source_explicit", "basis": basis, "source_refs": [reference], "timestamp": recorded_time,
        "timestamp_basis": "recorded_utc" if recorded_time is not None else "unknown"})


def capture_opencode_pricing(record: dict[str, Any], *, raw_index: int, basis: str) -> dict[str, Any] | None:
    consolidated = basis == "opencode.message_model"
    if (record.get("role") if consolidated else record.get("type")) != "assistant":
        return None
    pointer = f"/messages/{raw_index}" + ("/info" if consolidated else "")
    model = record.get("model")
    if not isinstance(model, dict) and basis == "opencode.desktop_model":
        details = record.get("metadata")
        model = details.get("model") if isinstance(details, dict) else None
        pointer += "/metadata"
    model = model if isinstance(model, dict) else {}
    if model.get("modelID") and model.get("id") and model["modelID"] != model["id"]:
        return None
    nested_model, nested_provider = model.get("modelID") or model.get("id"), model.get("providerID")
    direct_model = record.get("modelID") if consolidated else None
    direct_provider = record.get("providerID") if consolidated else None
    if (direct_model and nested_model and direct_model != nested_model
            or direct_provider and nested_provider and direct_provider != nested_provider):
        return None
    if direct_model and direct_provider:
        model_id, provider_id = direct_model, direct_provider
    else:
        model_id, provider_id = nested_model, nested_provider
        pointer += "/model"
    time = record.get("time")
    return capture_pricing_identity(provider_id, model_id, basis=basis, raw_index=raw_index, pointer=pointer,
        message_id=record.get("id"), session_id=record.get("sessionID"),
        timestamp=time.get("created") if isinstance(time, dict) else None)


def validate_pricing_identity(value: object, format_id: str) -> dict[str, Any]:
    """Validate one saved source claim without reading its references."""
    try:
        data = copy_json(value, name="recorded model identity", max_depth=6, max_nodes=64, max_bytes=48_000)
        if (not isinstance(data, dict) or set(data) != _KEYS or type(data["schema_version"]) is not int
                or data["schema_version"] != 1 or data["basis"] not in _PROFILES.get(format_id, ())
                or data["origin_quality"] != "source_explicit" or _identifier(data["provider_id"]) is None
                or _identifier(data["model_id"]) is None):
            raise ValueError
        if not isinstance(data["source_refs"], list) or not 1 <= len(data["source_refs"]) <= 4:
            raise ValueError
        data["source_refs"] = field_evidence("observed", basis=data["basis"], source_refs=data["source_refs"])["source_refs"]
        timestamp = data["timestamp"]
        if timestamp is None:
            if data["timestamp_basis"] != "unknown":
                raise ValueError
        elif (data["timestamp_basis"] != "recorded_utc" or not isinstance(timestamp, str)
                or _instant(timestamp) != timestamp):
            raise ValueError
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise ValueError("Invalid recorded model identity.") from None
    return data
