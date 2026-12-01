"""Closed, inert evaluator report identities recorded by one tool result.

These values identify a source assertion. They neither read a report nor
establish that an evaluator ran independently of the recorded agent.
"""
from __future__ import annotations

import re
from typing import TypedDict, cast

from .._json_contracts import copy_json


class EvaluatorReceipt(TypedDict):
    profile: str
    instance_id: str
    report_sha256: str
    repository_id: str
    base_revision: str
    patch_sha256: str


_KEYS = frozenset(EvaluatorReceipt.__annotations__)
_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,255}")
_REPOSITORY = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}/[A-Za-z0-9][A-Za-z0-9_.-]{0,127}")
_SHA256 = re.compile(r"[0-9a-f]{64}")
_REVISION = re.compile(r"(?:[0-9a-f]{40}|[0-9a-f]{64})")


def validate_evaluator_receipt(value: object) -> EvaluatorReceipt | None:
    """Copy the supported result receipt, returning ``None`` for unknown input.

    Identifiers are literal ASCII labels, repository identity is an owner/name
    pair, and hashes are lowercase hexadecimal. No path or URL is resolved.
    """
    if not isinstance(value, dict) or set(value) != _KEYS:
        return None
    try:
        record = copy_json(value, name="recorded evaluator receipt", max_bytes=4096,
                           max_nodes=16, max_depth=2)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    if not isinstance(record, dict) or not all(isinstance(item, str) for item in record.values()):
        return None
    if (record["profile"] != "swebench_report_v1"
            or _IDENTIFIER.fullmatch(record["instance_id"]) is None
            or _REPOSITORY.fullmatch(record["repository_id"]) is None
            or _SHA256.fullmatch(record["report_sha256"]) is None
            or _SHA256.fullmatch(record["patch_sha256"]) is None
            or _REVISION.fullmatch(record["base_revision"]) is None):
        return None
    return cast(EvaluatorReceipt, record)
