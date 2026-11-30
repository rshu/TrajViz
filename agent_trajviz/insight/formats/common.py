"""Shared helpers for trajectory format converters."""

import math
import re
from datetime import datetime
from typing import Any

# In a decoded str, a code point in this range is always an unpaired half of a
# UTF-16 surrogate pair: json.loads joins a valid escaped pair into one character.
_LONE_SURROGATE = re.compile("[\ud800-\udfff]")


def _without_lone_surrogates(text: str) -> str:
    return text if text.isascii() or not _LONE_SURROGATE.search(text) else _LONE_SURROGATE.sub("�", text)


def replace_lone_surrogates(value: Any) -> Any:
    """*value* with every unpaired UTF-16 surrogate in its strings replaced by U+FFFD.

    JavaScript tools write a string cut through an emoji as the escape
    ``\\ud83d``. ``json.loads`` keeps that half character, and every strict UTF-8
    writer, content hash and chart serializer downstream then fails on it.
    Lists and dicts (keys included) are fixed in place, iteratively, so deeply
    nested JSON cannot exhaust the recursion limit; a bare string is returned fixed.
    """
    if isinstance(value, str):
        return _without_lone_surrogates(value)
    stack, seen = [value], set()
    while stack:
        node = stack.pop()
        if id(node) in seen:
            continue
        seen.add(id(node))
        if isinstance(node, dict):
            for key in [key for key in node if isinstance(key, str) and _without_lone_surrogates(key) is not key]:
                node[_without_lone_surrogates(key)] = node.pop(key)
            items = node.items()
        elif isinstance(node, list):
            items = enumerate(node)
        else:
            continue
        for key, item in list(items):
            if isinstance(item, str):
                fixed = _without_lone_surrogates(item)
                if fixed is not item:
                    node[key] = fixed
            elif isinstance(item, (dict, list)):
                stack.append(item)
    return value


def safe_get(d: Any, *keys: Any, default: Any = None) -> Any:
    """Safe nested dict access."""
    for k in keys:
        if isinstance(d, dict):
            d = d.get(k, default)
        else:
            return default
    return d



def decode_session_text(data: bytes) -> str:
    """Decode a session file saved as UTF-8 or as PowerShell's Unicode (UTF-16).

    Windows PowerShell 5.1 ``Out-File`` and ``Set-Content`` write UTF-16 LE
    with a ``FF FE`` BOM, and ``utf-16`` also accepts the big-endian ``FE FF``
    BOM. ``utf-8-sig`` still strips a UTF-8 BOM. A ``FF`` byte that is not a
    UTF-16 BOM stays a ``UnicodeDecodeError``.
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16")
    return data.decode("utf-8-sig")


def as_text(value: Any) -> str:
    """A string field's value, or ``""`` when the export recorded a non-scalar.

    Exports are copied as found, so an id, a name or a path occasionally arrives
    as a list, dict or boolean. Numbers keep their text form (an integer id is
    still an id); anything else degrades to empty rather than breaking every
    consumer that treats the field as a string.
    """
    if isinstance(value, str):
        return value
    if isinstance(value, bool) or value is None:
        return ""
    if isinstance(value, int) or (isinstance(value, float) and math.isfinite(value)):
        return str(value)
    return ""


def _iso_to_epoch_ms(iso_str: str | None) -> int | None:
    """Convert ISO 8601 string to epoch milliseconds.

    Non-string input (e.g. an already-numeric epoch timestamp in a
    hand-edited file) degrades to None (missing timestamp) instead of raising.
    """
    if not iso_str or not isinstance(iso_str, str):
        return None
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        return int(dt.timestamp() * 1000)
    except (ValueError, TypeError):
        return None

_TOOL_ERROR_PATTERNS = [
    # Platform / shell-level
    ("command not found", "platform_error"),
    ("not recognized as", "platform_error"),  # Windows "not recognized as internal or external command"
    ("command timed out", "platform_error"),
    # Permission / policy
    ("Permission denied", "permission_error"),
    ("permission denied", "permission_error"),
    ("rule which prevents", "permission_error"),  # OpenCode: "user has specified a rule which prevents..."
    ("must read file", "permission_error"),       # OpenCode: edit/write before read enforcement
    # Missing file / path
    ("No such file or directory", "missing_file"),
    ("cannot find the path", "missing_file"),
    ("ENOENT", "missing_file"),
    # Bad input / invalid args
    ("out of range", "bad_input"),
    # Generic tool failure (catch-all for tools that errored without a recognized cause)
    ("ripgrep failed", "tool_error"),
]


def _classify_tool_error(output: str) -> str | None:
    """Classify a Bash tool output as an error type, or None if no error detected."""
    if not output:
        return None
    for pattern, error_type in _TOOL_ERROR_PATTERNS:
        if pattern in output:
            return error_type
    return None
