"""Reviewed group definitions over genuine recorded task units."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
from importlib.resources import files
import json
from os import PathLike
import re
from typing import TYPE_CHECKING, Any, cast

from .._json_contracts import SnapshotDigest, copy_json
from ..errors import TrajVizError

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_BYTES = 512 * 1024
MAX_GROUPS = 500
MAX_STEPS = 100_000
MAX_GROUP_MEMBERS = 10_000
_GROUP_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")


class TaskDefinitionsError(TrajVizError, ValueError):
    """A fixed-message error that can be shown without source file details."""

    def __init__(self, code: str = "invalid_task_definitions") -> None:
        self.code = code
        super().__init__("Invalid reviewed task definitions.")


def _check(condition: bool, code: str = "invalid_task_definitions") -> None:
    if not condition:
        raise TaskDefinitionsError(code)


def task_definitions_snapshot_sha256(run: Trajectory, *, ledger: Mapping[str, Any] | None = None) -> str:
    """Bind definitions to normalized steps and the resolved ownership partition."""
    from .tasks import build_task_usage_ledger

    _check(len(run.steps) <= MAX_STEPS, "snapshot_limit")
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=TaskDefinitionsError)
    digest.add(["trajviz_task_definitions_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in run.steps:
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    # Some native ownership links live in raw launch metadata. If a lightweight
    # export omits that evidence, review must not silently shift its usage.
    if ledger is None:
        ledger = build_task_usage_ledger(run)
    for task in ledger["tasks"]:
        digest.add([task["prompt_ref"]["step_position"], task["step_positions"]])
    digest.add(ledger["unassigned_step_positions"])
    return digest.hash.hexdigest()


def _document(value: Mapping[str, Any], *, expected_source: tuple[str, int] | None = None,
              prompt_positions: set[int] | None = None) -> dict[str, Any]:
    """Copy and check the standalone v1 document and any supplied source constraints."""
    try:
        data = copy_json(value, name="task definitions", max_depth=8, max_nodes=60_000, max_bytes=MAX_BYTES)
    except (TypeError, ValueError, OverflowError, RecursionError):
        raise TaskDefinitionsError() from None
    _check(isinstance(data, dict) and set(data) == {"type", "schema_version", "source", "groups"})
    _check(data["type"] == "agent-trajviz-task-definitions" and type(data["schema_version"]) is int
           and data["schema_version"] == 1, "unsupported_task_definitions")
    source = data["source"]
    _check(isinstance(source, dict) and set(source) == {"snapshot_sha256", "step_count"})
    _check(isinstance(source["snapshot_sha256"], str) and _SHA256.fullmatch(source["snapshot_sha256"]) is not None)
    _check(type(source["step_count"]) is int and 0 <= source["step_count"] <= MAX_STEPS)
    if expected_source is not None:
        _check((source["snapshot_sha256"], source["step_count"]) == expected_source,
               "task_definitions_snapshot_mismatch")
    groups = data["groups"]
    _check(isinstance(groups, list) and len(groups) <= MAX_GROUPS)
    ids, used = set(), set()
    for group in groups:
        _check(isinstance(group, dict) and set(group) == {"id", "title", "prompt_positions"})
        identifier, title, positions = group["id"], group["title"], group["prompt_positions"]
        _check(isinstance(identifier, str) and _GROUP_ID.fullmatch(identifier) is not None)
        _check(identifier not in ids, "duplicate_task_group")
        _check(isinstance(title, str) and bool(title.strip()) and len(title) <= 512 and all(
            ord(char) >= 32 and ord(char) != 127 and not 0xD800 <= ord(char) <= 0xDFFF for char in title
        ))
        _check(isinstance(positions, list) and 1 <= len(positions) <= MAX_GROUP_MEMBERS)
        for position in positions:
            _check(type(position) is int and 0 <= position < source["step_count"]
                   and (prompt_positions is None or position in prompt_positions),
                   "invalid_task_group_prompt")
            _check(position not in used, "overlapping_task_groups")
            used.add(position)
        ids.add(identifier)
    return cast("dict[str, Any]", data)


def validate_task_definitions(value: Mapping[str, Any], *, snapshot_sha256: str, step_count: int,
                              prompt_positions: set[int]) -> dict[str, Any]:
    """Copy and bind a direct JSON document to known genuine prompt positions."""
    return _document(value, expected_source=(snapshot_sha256, step_count), prompt_positions=prompt_positions)


def project_task_groups(run: Trajectory, ledger: dict[str, Any], definitions: Mapping[str, Any]) -> dict[str, Any]:
    """Group whole request units pinned to the exact steps and supplied ownership ledger."""
    from .tasks import _empty_usage, _usage_breakdown

    units = {task["prompt_ref"]["step_position"]: task for task in ledger["tasks"]}
    snapshot_sha256 = task_definitions_snapshot_sha256(run, ledger=ledger)
    data = validate_task_definitions(definitions, snapshot_sha256=snapshot_sha256,
                                     step_count=len(run.steps), prompt_positions=set(units))
    groups, reviewed = [], set()
    for group in data["groups"]:
        positions = sorted(group["prompt_positions"])
        members = [units[position] for position in positions]
        reviewed.update(positions)
        steps = sorted(position for unit in members for position in unit["step_positions"])
        groups.append({
            "id": group["id"], "title": group["title"], "basis": "user_reviewed_group",
            "prompt_positions": positions, "member_ids": [unit["stable_id"] for unit in members],
            "step_positions": steps,
            "usage": {field: sum(unit["usage"][field] for unit in members) for field in _empty_usage()},
            "usage_breakdown": _usage_breakdown([run.steps[position] for position in steps],
                                                 estimated=run.tokens_estimated),
        })
    automatic = [unit["stable_id"] for position, unit in units.items() if position not in reviewed]
    digest = hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()
    return {"schema_version": 1, "basis": "reviewed_request_groups", "definitions_sha256": digest,
            "reviewed_units": len(reviewed), "automatic_units": len(automatic),
            "automatic_unit_ids": automatic, "groups": groups}


def read_task_definitions_file(source: str | PathLike[str]) -> Mapping[str, Any]:
    """Read one bounded local JSON definition file selected by the caller."""
    from .pricing_terms import PricingTermsError, _decode_pricing_json, _load_local_bytes

    try:
        data = _decode_pricing_json(_load_local_bytes(source, max_bytes=MAX_BYTES))
    except PricingTermsError as exc:
        raise TaskDefinitionsError(exc.code) from None
    _check(isinstance(data, dict))
    return cast("dict[str, Any]", data)


def task_definitions_schema() -> dict[str, Any]:
    """Return the installed schema for reviewed task definitions."""
    return cast("dict[str, Any]", json.loads(files("agent_trajviz").joinpath(
        "schemas", "tasks", "task_definitions.schema.json").read_text(encoding="utf-8")))
