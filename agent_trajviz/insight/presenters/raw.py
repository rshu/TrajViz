"""Raw Data tab presenter."""

from __future__ import annotations

from collections.abc import Mapping
import json
from math import isfinite
from typing import Any


MAX_PREVIEW_NODES = 512
MAX_PREVIEW_DEPTH = 12
MAX_PREVIEW_TEXT_CHARACTERS = 16_000
_TOKEN_BYTE_BUDGET = 24 * 1024

# At most two indented lines plus eight punctuation or placeholder bytes per
# node. The outer JSON preview string escapes at most twice the inner bytes.
MAX_PREVIEW_BYTES = 128 * 1024


def _json(value: Any, *, indent: int | None = None) -> bytes:
    return json.dumps(value, indent=indent, ensure_ascii=False, allow_nan=False).encode("utf-8", "backslashreplace")


def raw_json_text(raw: Mapping[str, Any], *, import_report: bool = False) -> str:
    """Render small source JSON or a bounded, explicitly incomplete projection."""
    nodes = MAX_PREVIEW_NODES - 1  # The root is already visited.
    budget = _TOKEN_BYTE_BUDGET
    limited: set[str] = set()

    def take_node() -> bool:
        nonlocal nodes
        if nodes == 0:
            limited.add("node_limit")
            return False
        if budget < 2:  # Even an empty quoted key or text needs two bytes.
            limited.add("byte_limit")
            return False
        nodes -= 1
        return True

    def charge(value: Any) -> bool:
        nonlocal budget
        size = len(_json(value))
        if size > budget:
            limited.add("byte_limit")
            return False
        budget -= size
        return True

    def bounded_text(value: str) -> str:
        take = min(len(value), MAX_PREVIEW_TEXT_CHARACTERS, max(0, budget - 2))
        if len(value) > MAX_PREVIEW_TEXT_CHARACTERS:
            limited.add("text_limit")
        if len(value) > take and take < MAX_PREVIEW_TEXT_CHARACTERS:
            limited.add("byte_limit")
        prefix = value[:take]
        if charge(prefix):
            return prefix
        # One ordinary JSON character can require up to six escaped bytes.
        prefix = prefix[:max(0, (budget - 2) // 6)]
        charge(prefix)
        return prefix

    def visit(value: Any, depth: int) -> Any:
        if isinstance(value, str):
            return bounded_text(value)
        if isinstance(value, (Mapping, list, tuple)):
            if depth >= MAX_PREVIEW_DEPTH:
                limited.add("depth_limit")
                return None
            if isinstance(value, Mapping):
                result = {}
                for key, item in value.items():
                    if not take_node():
                        break
                    if not isinstance(key, str):
                        limited.add("unsupported_value")
                    elif len(key) > MAX_PREVIEW_TEXT_CHARACTERS:
                        limited.add("text_limit")
                    elif len(key) > budget or not charge(key):
                        limited.add("byte_limit")
                    else:
                        result[key] = visit(item, depth + 1)
                return result
            items = []
            for item in value:
                if not take_node():
                    break
                items.append(visit(item, depth + 1))
            return items
        if value is None or type(value) is bool:
            return value if charge(value) else None
        if (type(value) is int and value.bit_length() <= 256) or (type(value) is float and isfinite(value)):
            return value if charge(value) else None
        limited.add("unsupported_value")
        return None

    preview = _json(visit(raw, 0), indent=2).decode("utf-8")
    if not limited:
        return preview
    # Keep the partial copy inside a literal string so this preview cannot be
    # mistaken for a complete reloadable recording.
    return _json({
        "preview_only": True,
        "note": ("Preview only. Use Download full import report JSON for every source member and declaration."
                 if import_report else "Preview only. Use Download complete trajectory JSON for every normalized step "
                 "and preserved source data. Keep the source file for its original bytes."),
        "preview": preview,
        "limits_hit": sorted(limited),
    }, indent=2).decode("utf-8")
