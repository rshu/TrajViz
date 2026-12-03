"""Check explicitly declared request inclusion against already loaded steps."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from .._json_contracts import copy_json
from .native_evidence import _hidden, get_field_evidence, is_copied_context
from .request_capture import RequestCaptureError, _check

MAX_BINDINGS_PER_REQUEST = 200
MAX_BINDINGS = 10_000
MAX_POINTER_LENGTH = 512
_MAX_SEGMENTS = 16
_MAX_VALUE_BYTES = 128 * 1024
_MAX_COMPARE_BYTES = 16 * 1024 * 1024
_POINTER = re.compile(r"/(?:[^~]|~[01])*\Z")
_INDEX = re.compile(r"(?:0|[1-9][0-9]{0,5})\Z")
_FIELDS = {"system", "tools", "messages"}


def _path(pointer: Any) -> tuple[str, ...]:
    _check(isinstance(pointer, str) and 1 <= len(pointer) <= MAX_POINTER_LENGTH
           and _POINTER.fullmatch(pointer) is not None
           and not any(ord(char) < 32 or ord(char) == 127 for char in pointer), "invalid_source_binding_pointer")
    parts = tuple(part.replace("~1", "/").replace("~0", "~") for part in pointer.split("/")[1:])
    _check(len(parts) <= _MAX_SEGMENTS, "source_binding_limit")
    return parts


def _lookup(root: Any, parts: tuple[str, ...]) -> Any:
    for part in parts:
        if isinstance(root, Mapping) and part in root:
            root = root[part]
        elif isinstance(root, (list, tuple)) and _INDEX.fullmatch(part) and int(part) < len(root):
            root = root[int(part)]
        else:
            raise RequestCaptureError("unresolved_source_binding_pointer")
    return root


def _source_value(step: Mapping[str, Any], parts: tuple[str, ...]) -> tuple[Any, Any]:
    _check(len(parts) == 3 and not is_copied_context(step) and not _hidden(step), "ineligible_source_binding_value")
    location, index, key = parts
    _check(_INDEX.fullmatch(index) is not None, "invalid_source_binding_pointer")
    if location == "parts" and key == "text":
        record = _lookup(step, parts[:2])
        _check(isinstance(record, dict) and record.get("type") == "text" and not _hidden(record)
               and record.get("synthetic") is not True, "ineligible_source_binding_value")
        metadata = record.get("metadata")
        _check(not isinstance(metadata, dict) or metadata.get("derived_from_text_preview") is not True,
               "ineligible_source_binding_value")
        _check(get_field_evidence(step, "text")["status"] == "observed", "ineligible_source_binding_value")
        value = _lookup(record, (key,))
        _check(isinstance(value, str) and bool(value), "ineligible_source_binding_value")
        return value, step.get("time_completed_ms")
    if location == "tool_calls" and key in {"input", "output"}:
        record = _lookup(step, parts[:2])
        _check(isinstance(record, dict) and not _hidden(record), "ineligible_source_binding_value")
        field = "tool_inputs" if key == "input" else "tool_outputs"
        _check(get_field_evidence(record, field, tool=True)["status"] == "observed", "ineligible_source_binding_value")
        # Legacy telemetry snapshots may carry placeholder evidence created
        # by the generic stamper. Require the provider's source availability.
        metadata = record.get("metadata")
        telemetry = metadata.get("_otel") if isinstance(metadata, dict) else None
        if isinstance(telemetry, dict) and telemetry.get("profile") != "claude_code":
            fields = telemetry.get("fields")
            _check(isinstance(fields, dict) and fields.get(field) == "observed", "ineligible_source_binding_value")
        value = _lookup(record, (key,))
        _check(isinstance(value, (str, dict, list)), "ineligible_source_binding_value")
        return value, record.get("time_end" if key == "output" else "time_start")
    raise RequestCaptureError("ineligible_source_binding_value")


def _encoded(value: Any) -> bytes:
    try:
        bounded = copy_json(value, name="source binding value", max_depth=_MAX_SEGMENTS,
                            max_nodes=8192, max_bytes=_MAX_VALUE_BYTES)
        return json.dumps(bounded, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("ascii")
    except (ValueError, TypeError, OverflowError, RecursionError):
        raise RequestCaptureError("source_binding_limit") from None


def _id(prefix: str, *items: Any) -> str:
    return prefix + hashlib.sha256(json.dumps(items, ensure_ascii=True, separators=(",", ":")).encode("ascii")).hexdigest()


class SourceBindingValidator:
    """Resolve bounded value matches without retaining content or opening locators."""

    def __init__(self, steps: Sequence[Mapping[str, Any]], contexts: Mapping[int, tuple],
                 snapshot_sha256: str, capture_id: str) -> None:
        self.steps = steps
        self.contexts = contexts
        self.snapshot = snapshot_sha256
        self.capture_id = capture_id
        self.count = 0
        self.compared_bytes = 0

    def validate(self, row: dict, position: int) -> list[dict]:
        if "source_bindings" not in row:
            return []
        declared = row["source_bindings"]
        _check(isinstance(declared, list), "invalid_source_binding")
        self.count += len(declared)
        _check(len(declared) <= MAX_BINDINGS_PER_REQUEST and self.count <= MAX_BINDINGS, "source_binding_limit")
        seen: set[str] = set()
        result = []
        for binding in declared:
            _check(isinstance(binding, dict) and set(binding) == {"request_pointer", "step_position", "source_pointer"},
                   "invalid_source_binding")
            source_pos = binding["step_position"]
            _check(type(source_pos) is int and 0 <= source_pos < position, "invalid_source_binding_position")
            _check(self.contexts[source_pos] == self.contexts[position], "source_binding_context_mismatch")
            target = binding["request_pointer"]
            request_path = _path(target)
            _check(len(request_path) >= 2 and request_path[0] == "body" and request_path[1] in _FIELDS,
                   "invalid_source_binding_pointer")
            _check(target not in seen, "duplicate_source_binding_target")
            request_value = _lookup(row, request_path)
            _check(len(request_path) > 2 or request_path[1] == "system" and isinstance(request_value, str),
                   "invalid_source_binding_pointer")
            source = binding["source_pointer"]
            source_value, completed = _source_value(self.steps[source_pos], _path(source))
            _check(not isinstance(source_value, str) or source_value.strip() not in {"<REDACTED>", "[REDACTED]"},
                   "ineligible_source_binding_value")
            stamp = row.get("timestamp_ms")
            _check(stamp is None or type(completed) not in (float, int) or completed <= stamp,
                   "source_binding_clock_conflict")
            before, after = _encoded(source_value), _encoded(request_value)
            self.compared_bytes += len(before) + len(after)
            _check(self.compared_bytes <= _MAX_COMPARE_BYTES, "source_binding_limit")
            _check(before == after, "source_binding_value_mismatch")
            seen.add(target)
            result.append({**binding, "source_id": _id("source:", self.snapshot, source_pos, source),
                           "occurrence_id": _id("inclusion:", self.snapshot, self.capture_id, row["request_id"], target),
                           "value_sha256": hashlib.sha256(after).hexdigest(),
                           "request_evidence": "recorded_value", "origin_evidence": "declared_exact_match"})
        return result
