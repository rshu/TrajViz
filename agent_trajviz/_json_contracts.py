"""Bounded copies of finite JSON data for inert analysis contracts.

This module imports only the standard library. It does not interpret strings
as paths, URLs, commands, capabilities, or permission to perform an action.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping
from typing import Any


def copy_json(
    value: Any, *, name: str, max_depth: int, max_nodes: int, max_bytes: int,
) -> Any:
    """Copy finite JSON data while enforcing structural and allocation limits.

    Mappings become plain objects and list/tuple values become JSON arrays.
    The root is depth zero and counts as one node. Byte accounting matches
    ``json.dumps(..., ensure_ascii=True)`` with its default separators; it is
    incremental, so oversized strings are rejected before encoding them.
    Returned containers are independent even when source containers repeat.

    Raises ``TypeError`` for non-JSON values or non-string object keys, and
    ``ValueError`` for cycles, nonfinite numbers, invalid limits, or an exceeded
    budget. No source object is modified, and no referenced resource is read.
    """
    for limit_name, limit in (("max_depth", max_depth), ("max_nodes", max_nodes), ("max_bytes", max_bytes)):
        if type(limit) is not int or limit < 0:
            raise ValueError(f"{limit_name} must be a nonnegative integer")
    active: set[int] = set()
    remaining = max_nodes
    remaining_bytes = max_bytes

    def consume_bytes(count: int) -> None:
        nonlocal remaining_bytes
        remaining_bytes -= count
        if remaining_bytes < 0:
            raise ValueError(f"{name} exceeds {max_bytes:,} encoded JSON bytes")

    def encoded_size(item: Any) -> int:
        # A JSON string is at least as long as its source text. Refuse a huge
        # string before asking the encoder to allocate an even larger escape.
        if isinstance(item, str) and len(item) > remaining_bytes:
            raise ValueError(f"{name} exceeds {max_bytes:,} encoded JSON bytes")
        try:
            return len(json.dumps(item, allow_nan=False, ensure_ascii=True))
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"{name} must contain serializable JSON data") from exc

    def copy(item: Any, depth: int) -> Any:
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise ValueError(f"{name} exceeds {max_nodes:,} JSON items")
        if depth > max_depth:
            raise ValueError(f"{name} exceeds {max_depth} nesting levels")
        if item is None or type(item) in (str, bool, int):
            consume_bytes(encoded_size(item))
            return item
        if type(item) is float:
            if not math.isfinite(item):
                raise ValueError(f"{name} must contain finite JSON numbers")
            consume_bytes(encoded_size(item))
            return item
        if isinstance(item, (Mapping, list, tuple)):
            identity = id(item)
            if identity in active:
                raise ValueError(f"{name} must not contain cycles")
            active.add(identity)
            try:
                consume_bytes(2)  # {} or []
                if isinstance(item, Mapping):
                    result: dict[str, Any] = {}
                    for key, child in item.items():
                        if not isinstance(key, str):
                            raise TypeError(f"{name} JSON object keys must be strings")
                        if result:
                            consume_bytes(2)  # comma and space
                        consume_bytes(encoded_size(key) + 2)  # key, colon and space
                        result[key] = copy(child, depth + 1)
                    return result
                copied: list[Any] = []
                for child in item:
                    if copied:
                        consume_bytes(2)
                    copied.append(copy(child, depth + 1))
                return copied
            finally:
                active.remove(identity)
        raise TypeError(f"{name} contains non-JSON data: {type(item).__name__}")

    return copy(value, 0)


class SnapshotDigest:
    """Length-framed incremental hashing avoids duplicating transcript bodies."""

    def __init__(self, *, max_bytes: int, max_nodes: int, error_type: Callable[[str], ValueError]) -> None:
        self.max_bytes = max_bytes
        self.max_nodes = max_nodes
        self.error_type = error_type
        self.hash = hashlib.sha256()
        self.bytes = 0
        self.nodes = 0
        self.active: set[int] = set()

    def write(self, value: bytes) -> None:
        self.bytes += len(value)
        if self.bytes > self.max_bytes:
            raise self.error_type("snapshot_limit")
        self.hash.update(value)

    def add(self, value: Any, depth: int = 0) -> None:
        self.nodes += 1
        if self.nodes > self.max_nodes or depth > 64:
            raise self.error_type("snapshot_limit")
        if value is None:
            self.write(b"N;")
        elif type(value) is bool:
            self.write(b"T;" if value else b"F;")
        elif type(value) is int:
            size = max(1, (value.bit_length() + 7) // 8)
            if size > self.max_bytes - self.bytes:
                raise self.error_type("snapshot_limit")
            self.write(b"I" + str(size).encode() + (b"-" if value < 0 else b"+"))
            self.write(abs(value).to_bytes(size, "big"))
        elif type(value) is float:
            self.write(b"D" + (value.hex() if math.isfinite(value) else "nan" if math.isnan(value) else "+inf" if value > 0 else "-inf").encode() + b";")
        elif isinstance(value, str):
            if len(value) > self.max_bytes - self.bytes:
                raise self.error_type("snapshot_limit")
            self.write(b"S" + str(len(value)).encode() + b":")
            for start in range(0, len(value), 4096):
                self.write(value[start:start + 4096].encode("utf-8", "surrogatepass"))
        elif isinstance(value, (Mapping, list, tuple)):
            identity = id(value)
            if identity in self.active:
                raise self.error_type("invalid_snapshot")
            self.active.add(identity)
            try:
                self.write((b"M" if isinstance(value, Mapping) else b"L") + str(len(value)).encode() + b":")
                if isinstance(value, Mapping):
                    if any(not isinstance(key, str) for key in value):
                        raise self.error_type("invalid_snapshot")
                    for key in sorted(value):
                        self.add(key, depth + 1)
                        self.add(value[key], depth + 1)
                else:
                    for item in value:
                        self.add(item, depth + 1)
            finally:
                self.active.remove(identity)
        else:
            raise self.error_type("invalid_snapshot")
