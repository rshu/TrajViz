"""Ordered action and recorded evidence for a single pinned trial pair."""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from ..converge.alignment import align_trajectories
from ..converge.canonical import (
    CanonicalAction, _comparison_actions, _READ_TOOLS, _SEARCH_TOOLS, _SPAWN_TOOLS, canonicalize_steps,
)
from ..insight.native_evidence import get_field_evidence, is_copied_context
from ..insight.task_evidence import source_reference
from ..tool_vocab import BASH_TOOL_NAMES, WRITE_PATH_KEYS, WRITE_TOOL_NAMES
from ._matched_trials import _compare_requests, _delta, _measure_runtime, _requests
from ._models import LibraryError, TRIAL_METRICS, TRIAL_STRATEGY_ACTION_LIMIT, TRIAL_STRATEGY_PAGE_LIMIT
from ._trial_evidence import _coordinates, _evidence_page, _selected_pair

if TYPE_CHECKING:
    from ..api import Trajectory
    from ._index import SessionLibrary

_MAX_STEPS = 10_000
_MAX_CALLS = 1_024
_MAX_ARG = 8_192
_MAX_FILES = 32
_EVIDENCE_PREVIEW = 5
_DISPLAY_TEXT = 256
_TARGET_FIELDS = {
    **dict.fromkeys(_READ_TOOLS, ("file_path", "filePath", "path")),
    **dict.fromkeys(WRITE_TOOL_NAMES, WRITE_PATH_KEYS),
    **dict.fromkeys(_SEARCH_TOOLS, ("pattern", "path")),
    **dict.fromkeys(BASH_TOOL_NAMES, ("command",)),
    **dict.fromkeys(_SPAWN_TOOLS, ("description", "prompt")),
}
_SIDES = ("baseline", "candidate")


def _action_input(value: Any, tool_name: str) -> dict[str, Any] | None:
    """Bound the fields Converge uses to resolve this tool's action target."""
    if not isinstance(value, Mapping):
        return None
    args: dict[str, Any] = {}
    for key in _TARGET_FIELDS.get(tool_name, ()):
        field = value.get(key)
        if field is not None:
            if not isinstance(field, str) or len(field) > _MAX_ARG:
                return None
            args[key] = field
    files = value.get("file_paths") if tool_name in WRITE_TOOL_NAMES else None
    if files is not None:
        if (not isinstance(files, list) or len(files) > _MAX_FILES
                or any(not isinstance(path, str) or len(path) > _MAX_ARG for path in files)):
            return None
        args["file_paths"] = files
    return args


def _action_scope(run: Trajectory) -> tuple[list[CanonicalAction], list[dict[str, Any]]] | None:
    if len(run.steps) > _MAX_STEPS:
        return None
    context = {"steps": run.steps, "indices": Counter(row.get("index") for row in run.steps if type(row.get("index")) is int)}
    metadata = run.raw.get("metadata")
    directory = metadata.get("directory") if isinstance(metadata, dict) else None
    workspace = {"metadata": {"directory": directory}} if isinstance(directory, str) and len(directory) <= _MAX_ARG else {}
    actions: list[CanonicalAction] = []
    described: list[dict[str, Any]] = []
    calls_seen = 0
    for position, step in enumerate(run.steps):
        if is_copied_context(step):
            continue
        calls = step.get("tool_calls", [])
        calls_seen += len(calls)
        if calls_seen > _MAX_CALLS:
            return None
        for slot, call in enumerate(calls):
            name = call["tool_name"]
            fact = get_field_evidence(call, "tool_inputs", tool=True)
            args = (_action_input(call.get("input"), name) if fact["status"] in {"observed", "derived"} else None)
            projected = {"tool_name": name[:_DISPLAY_TEXT], "input": args or {}}
            canonical = canonicalize_steps([{"index": position, "tokens": {"total": 0}, "tool_calls": [projected]}])
            if canonical[0].action_type == "REASON":
                continue
            if len(actions) + len(canonical) > TRIAL_STRATEGY_ACTION_LIMIT:
                return None
            source = _coordinates(source_reference(context, position, {"tool_call_index": slot}))
            assert source is not None
            # Native part coordinates qualify only when every field reference
            # points at this call and they agree on the coordinate.
            refs = fact["source_refs"]
            if refs and all(ref.get("step_position") == position and ref.get("tool_call_index") == slot for ref in refs):
                for key in ("raw_index", "part_index"):
                    values = {ref.get(key) for ref in refs}
                    source[key] = values.pop() if len(values) == 1 else None
            compared = _comparison_actions(canonical, workspace)
            actions.extend(compared)
            for action in compared:
                eligible = args is not None and bool(action.target) and len(name) <= _DISPLAY_TEXT
                described.append({"ordinal": len(described), "source_ref": dict(source),
                                  "kind": action.action_type, "tool": action.tool,
                                  "target": action.target[:_DISPLAY_TEXT] if eligible else None,
                                  "target_truncated": eligible and len(action.target) > _DISPLAY_TEXT,
                                  "matching_status": "eligible" if eligible else "target_unavailable"})
    return actions, described


def _rows(left: list[dict[str, Any]], right: list[dict[str, Any]], pairs: list[tuple[int, int]]) -> list[dict[str, Any]]:
    left_start = right_start = 0
    rows: list[dict[str, Any]] = []
    for i, j in [*pairs, (len(left), len(right))]:
        rows.extend({"baseline": item, "candidate": None, "relation": "baseline_only"} for item in left[left_start:i])
        rows.extend({"baseline": None, "candidate": item, "relation": "candidate_only"} for item in right[right_start:j])
        if i < len(left) and j < len(right):
            rows.append({"baseline": left[i], "candidate": right[j], "relation": "matched"})
        left_start, right_start = i + 1, j + 1
    return rows


def _ordered_actions(baseline: Trajectory, candidate: Trajectory, *, offset: int, limit: int) -> dict[str, Any]:
    status = "available"
    rows: list[dict[str, Any]] = []
    counts = None
    if any(run.format == "otlp" or run.raw.get("_otel") for run in (baseline, candidate)):
        status = "operation_records_only"
    else:
        left, right = _action_scope(baseline), _action_scope(candidate)
        if left is None or right is None:
            status = "action_limit"
        else:
            left_actions, left_rows = left
            right_actions, right_rows = right
            ixs = [i for i, row in enumerate(left_rows) if row["matching_status"] == "eligible"]
            jxs = [j for j, row in enumerate(right_rows) if row["matching_status"] == "eligible"]
            matches = align_trajectories([left_actions[i] for i in ixs], [right_actions[j] for j in jxs])["matched_pairs"]
            rows = _rows(left_rows, right_rows, [(ixs[i], jxs[j]) for i, j in matches])
            counts = {"baseline_observations": len(left_rows), "candidate_observations": len(right_rows),
                      "baseline_eligible": len(ixs), "candidate_eligible": len(jxs), "matched": len(matches)}
            if not ixs or not jxs:
                status = "no_comparable_actions"
    start = min(offset, len(rows))
    stop = start + limit
    return {"status": status, "basis": "converge_count_weighted_canonical_order", "counts": counts,
            "window": {"offset": start, "limit": limit, "total": len(rows) if counts is not None else None,
                       "next_offset": stop if stop < len(rows) else None}, "rows": rows[start:stop]}


def inspect_trial_strategy(library: SessionLibrary, cohort_id: str, *, baseline: str, candidate: str,
                           pair_index: int, offset: int, limit: int) -> dict[str, Any]:
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= TRIAL_STRATEGY_PAGE_LIMIT:
        raise LibraryError("Choose a valid strategy page.", code="invalid_window")
    manifest, pair, sources, recordings = _selected_pair(library, cohort_id, baseline=baseline,
                                                          candidate=candidate, pair_index=pair_index)
    left, right = recordings["baseline"], recordings["candidate"]
    ready = left is not None and right is not None
    sides = {key: {**sources[key], "recorded": None} for key in _SIDES}
    report = {"schema_version": 1, "cohort_id": manifest["id"], "pair_index": pair_index, "keys": pair["keys"],
              **sides, "status": "available" if ready else "source_unavailable",
              "deltas": None, "request_comparison": None, "actions": None, "edits": None, "tests": None,
              "limits": {"causal_effect": "not_established", "official_outcome": "not_established"}}
    if left is None or right is None:
        return report
    sides["baseline"]["recorded"] = _measure_runtime(left)
    sides["candidate"]["recorded"] = _measure_runtime(right)
    report.update(deltas={key: _delta(sides["baseline"], sides["candidate"], key) for key in TRIAL_METRICS},
                  request_comparison=_compare_requests(_requests(left), _requests(right)),
                  actions=_ordered_actions(left, right, offset=offset, limit=limit))
    for kind in ("edits", "tests"):
        report[kind] = _evidence_page(recordings, sources, kind=kind, offset=0, limit=_EVIDENCE_PREVIEW)
    return report
