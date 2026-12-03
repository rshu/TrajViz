"""Bounded, exact-pin inspection of recorded edits and test receipts."""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Any

from ._matched_trials import _open_pin, _require_distinct_variants, _slots
from ._models import LibraryError, TRIAL_EVIDENCE_LIMIT

if TYPE_CHECKING:
    from ..api import Trajectory
    from ._index import SessionLibrary
    from ._models import CohortManifest

_FRAGMENT_LIMIT = 4
_TYPED_LIMIT = 8
_TEXT_LIMIT = 512
_COMMAND_LIMIT = 1024
_COORDINATES = ("step_position", "workflow_index", "part_index", "tool_call_index", "raw_index")
_SIDES = ("baseline", "candidate")


def _coordinates(ref: dict[str, Any] | None) -> dict[str, int | None] | None:
    if ref is None or type(ref.get("step_position")) is not int:
        return None
    return {key: ref.get(key) if type(ref.get(key)) is int else None for key in _COORDINATES}


def _edit_key(row: dict[str, Any]) -> tuple[str, ...] | None:
    """Associate uniquely recorded replacements of an identical path and fragment."""
    if row["action"] != "edit" or row["paths_truncated"] or row["fragments_truncated"]:
        return None
    if len(row["paths"]) != 1 or len(row["fragments"]) != 1:
        return None
    fragment = row["fragments"][0]
    if (fragment["kind"] != "replace" or not fragment["complete"] or not fragment["old_sha256"]
            or not fragment["new_sha256"] or fragment["path"] != row["paths"][0]):
        return None
    return fragment["path"], fragment["old_sha256"]


def _test_key(row: dict[str, Any]) -> tuple[str, ...] | None:
    command = row["command"]
    # Verification lineage retains at most 8192 characters. At that boundary
    # two distinct source commands can share the same preview.
    return (command,) if 0 < len(command) < 8192 else None


def _candidate_index(rows: list[dict[str, Any]], key) -> dict[tuple[str, ...], list[dict[str, Any]]]:
    index: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        value = key(row)
        if value is not None:
            index[value].append(row)
    return index


def _peer(row: dict[str, Any], key, own: dict, other: dict, *, kind: str) -> dict[str, Any] | None:
    value = key(row)
    if value is None or len(own.get(value, ())) != 1 or len(other.get(value, ())) != 1:
        return None
    opposite = other[value][0]
    position = _coordinates(opposite["source_ref"])
    if position is None:
        return None
    if kind == "edits":
        equal = row["fragments"][0]["new_sha256"] == opposite["fragments"][0]["new_sha256"]
        relation = "same_recorded_replacement" if equal else "different_recorded_replacement"
    else:
        relation = "same_recorded_command"
    return {"relation": relation, "source_ref": position}


def _preview_fragment(fragment: dict[str, Any]) -> dict[str, Any]:
    old, new = fragment["old_text"], fragment["new_text"]
    return {"kind": fragment["kind"], "path": fragment["path"], "complete": fragment["complete"],
            "old_text": old[:_TEXT_LIMIT] if old is not None else None,
            "new_text": new[:_TEXT_LIMIT] if new is not None else None,
            "preview_truncated": fragment["preview_truncated"] or any(
                len(text) > _TEXT_LIMIT for text in (old, new) if text is not None),
            **{key: fragment[key] for key in ("old_start", "old_count", "new_start", "new_count")}}


def _edit(row: dict[str, Any]) -> dict[str, Any]:
    return {"action": row["action"], "status": row["status"], "paths": row["paths"],
            "paths_truncated": row["paths_truncated"],
            "fragments": [_preview_fragment(fragment) for fragment in row["fragments"][:_FRAGMENT_LIMIT]],
            "fragments_truncated": row["fragments_truncated"] or len(row["fragments"]) > _FRAGMENT_LIMIT}


def _test(row: dict[str, Any]) -> dict[str, Any]:
    process, summary, typed = row["process"], row["summary"], row["typed_tests"]
    tests = typed["results"][:_TYPED_LIMIT]
    return {"command": row["command"][:_COMMAND_LIMIT], "command_truncated": len(row["command"]) > _COMMAND_LIMIT,
            "exit_code": process["exit_code"], "process_status": process["status"],
            "summary_runner": summary["runner"], "summary_counts": summary["counts"],
            "typed_complete": typed["complete"],
            "typed_tests": [{"test_id": test["test_id"][:_TEXT_LIMIT], "status": test["status"],
                             "id_truncated": len(test["test_id"]) > _TEXT_LIMIT} for test in tests],
            "additional_typed_tests": typed["total_results"] - len(tests)}


def _rows(run: Trajectory | None, *, kind: str) -> tuple[list[dict[str, Any]], int, bool]:
    if run is None:
        return [], 0, False
    if kind == "edits":
        from ..insight.repository_evolution import build_repository_evolution
        edits = build_repository_evolution(run)
        coverage = edits["coverage"]
        return edits["rows"], coverage["change_attempts"], (
            coverage["rows_truncated"] or "source_steps_truncated" in coverage["unavailable"])
    from ..insight.verification_lineage import build_verification_lineage
    tests = build_verification_lineage(run)
    scope = tests["scope"]
    return tests["rows"], scope["total_rows"], bool(scope["rows_truncated"])


def _selected_pair(library: SessionLibrary, cohort_id: str, *, baseline: str, candidate: str,
                   pair_index: int) -> tuple[CohortManifest, dict[str, Any], dict[str, Any], dict[str, Trajectory | None]]:
    _require_distinct_variants(baseline, candidate)
    if type(pair_index) is not int or pair_index < 0:
        raise LibraryError("Choose a valid evidence page.", code="invalid_window")
    manifest = library.get_cohort(cohort_id)
    pairs, _ = _slots(manifest, baseline, candidate)
    if pair_index >= len(pairs):
        raise LibraryError("The matched pair is unavailable.", code="invalid_pair")
    pair = pairs[pair_index]
    sources, recordings = {}, {}
    for side in _SIDES:
        status, run = _open_pin(library, pair[side])
        sources[side] = {"pin": pair[side], "status": status}
        recordings[side] = run
    return manifest, pair, sources, recordings


def _evidence_page(recordings: dict[str, Trajectory | None], sources: dict[str, Any], *,
                   kind: str, offset: int, limit: int) -> dict[str, Any]:
    # Do not build a comparison from one pin if its peer no longer opens.
    available = all(run is not None for run in recordings.values())
    sides = {side: dict(sources[side]) for side in _SIDES}
    data = {side: _rows(recordings[side] if available else None, kind=kind) for side in _SIDES}
    length = max(len(rows) for rows, _, _ in data.values())
    start = min(offset, length)
    end = start + limit
    key = _edit_key if kind == "edits" else _test_key
    bound_complete = available and not any(truncated for _, _, truncated in data.values())
    indexes = {side: _candidate_index(data[side][0], key) if bound_complete else {} for side in _SIDES}
    for side, other in (_SIDES, tuple(reversed(_SIDES))):
        rows, total, truncated = data[side]
        sides[side].update(total=total if available else None, truncated=truncated,
            rows=[{"source_ref": _coordinates(row["source_ref"]), "result_source_ref": _coordinates(row["result_source_ref"]),
                   "peer": _peer(row, key, indexes[side], indexes[other], kind=kind),
                   "edit": _edit(row) if kind == "edits" else None,
                   "test": _test(row) if kind == "tests" else None} for row in rows[start:end]])
    return {**sides, "window": {"offset": start, "limit": limit, "next_offset": end if end < length else None}}


def inspect_trial_evidence(library: SessionLibrary, cohort_id: str, *, baseline: str, candidate: str,
                           pair_index: int, kind: str, offset: int, limit: int) -> dict[str, Any]:
    _require_distinct_variants(baseline, candidate)
    if kind not in ("edits", "tests"):
        raise LibraryError("Choose recorded edits or tests.", code="invalid_evidence_kind")
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= TRIAL_EVIDENCE_LIMIT:
        raise LibraryError("Choose a valid evidence page.", code="invalid_window")
    manifest, pair, sources, recordings = _selected_pair(library, cohort_id, baseline=baseline,
                                                          candidate=candidate, pair_index=pair_index)
    page = _evidence_page(recordings, sources, kind=kind, offset=offset, limit=limit)
    available = all(run is not None for run in recordings.values())
    return {"schema_version": 1, "cohort_id": manifest["id"], "pair_index": pair_index, "keys": pair["keys"],
            "kind": kind, **page, "status": "available" if available else "source_unavailable",
            "scope": "recorded_evidence_only"}
