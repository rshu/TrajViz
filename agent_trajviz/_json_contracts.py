"""Bounded copies of finite JSON data for inert analysis contracts.

This module imports only the standard library. It does not interpret strings
as paths, URLs, commands, capabilities, or permission to perform an action.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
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
