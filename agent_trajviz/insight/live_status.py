"""A bounded JSON status for a locally selected native recording."""

from __future__ import annotations

import json

from .._fileio import SourceReadError
from .formats.sniff import _EVENT_FORMATS
from .live_source import LiveSource
from .native_evidence import get_field_evidence


MAX_STATUS_SOURCE_BYTES = 32 * 1024 * 1024
MAX_STATUS_OUTPUT_BYTES = 1_024
_MAX_JSON_COUNT = 2**53 - 1
_WAITING = frozenset({"pending_tail", "waiting_for_records"})
_ERRORS = frozenset({
    "changed_during_read", "invalid_record", "parse_failed", "scope_unavailable", "size_limit",
    "source_missing", "source_unreadable", "unsupported_source",
})


def _token_count(value: object, steps: list, field: str) -> int | None:
    if type(value) is not int or not 0 <= value <= _MAX_JSON_COUNT:
        return None
    if value or any(get_field_evidence(step, field)["status"] in {"observed", "derived", "estimated"}
                    for step in steps if step.get("role") == "assistant"):
        return value
    return None


def _status_envelope(status: str, include_family: bool) -> dict:
    return {"schema_version": 1, "status": status, "scope": "family" if include_family else "file"}


def _read_status(source: str, include_family: bool) -> dict:
    result = _status_envelope("source_unavailable", include_family)
    try:
        observation = LiveSource(
            source, include_family=include_family, source_limit=MAX_STATUS_SOURCE_BYTES, snapshot_only=True,
        ).refresh()
        if observation.revision is None:
            if observation.status in _WAITING | _ERRORS:
                result["status"] = observation.status
            return result
        revision = observation.revision
        run = revision.run
        if run.format not in _EVENT_FORMATS:
            return _status_envelope("unsupported_source", include_family)
        tokens = run.metrics["tokens"]
        result.update(
            status="ready",
            format=run.format,
            counts={"steps": len(run.steps), "agents": len(run.agents),
                    "included_sources": 1 + len(revision._included_children)},
            usage={"total_tokens": _token_count(tokens.get("total"), run.steps, "tokens.total"),
                   "cached_input_tokens": _token_count(tokens.get("cache_read"), run.steps, "tokens.cache_read"),
                   "estimated": run.tokens_estimated},
        )
    except SourceReadError as exc:
        if exc.code in _ERRORS:
            result["status"] = exc.code
    except Exception:  # noqa: BLE001 -- this command must not echo source data or paths
        return _status_envelope("source_unavailable", include_family)
    return result


def print_live_status(source: str, *, include_family: bool = False) -> int:
    """Print exactly one local status JSON line without creating artifacts."""
    result = _read_status(source, include_family)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":"))
    if len(payload) + 1 > MAX_STATUS_OUTPUT_BYTES:
        result = _status_envelope("source_unavailable", include_family)
        payload = json.dumps(result, separators=(",", ":"))
    print(payload)
    return 0 if result["status"] == "ready" or result["status"] in _WAITING else 1
