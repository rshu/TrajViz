"""Measure explicitly matched, revision-pinned trial recordings."""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from hashlib import sha256
from itertools import zip_longest
from random import Random
from statistics import median, quantiles
from typing import TYPE_CHECKING, Any

from ..insight.native_evidence import get_field_evidence
from ..insight.repository_evolution import json_bytes
from ..insight.tasks import _prompt
from ._models import (
    LibraryError, TRIAL_COMPARISON_LIMIT, TRIAL_MATCH_FIELDS, TRIAL_METRICS,
    TRIAL_REQUEST_LIMIT, TRIAL_REQUEST_STATUSES, TRIAL_WORK_FIELDS,
)

if TYPE_CHECKING:
    from ..api import Trajectory
    from ._index import SessionLibrary
    from ._models import CohortManifest, LibraryEntry

_RESAMPLING_REPLICATES = 1000
_RESAMPLING_SEED = 0


def _requests(run: Trajectory) -> tuple[int, list[tuple[int, str | None]]]:
    """Capture exact positions and private text fingerprints of recorded user requests."""
    total = 0
    observations: list[tuple[int, str | None]] = []
    for position, step in enumerate(run.steps):
        if _prompt(dict(step)) is None:
            continue
        total += 1
        if len(observations) == TRIAL_REQUEST_LIMIT:
            continue
        parts = step.get("parts") or ()
        fragments = [part["text"] for part in parts if isinstance(part, Mapping)
                     and part.get("type") == "text" and not part.get("synthetic")
                     and isinstance(part.get("text"), str)] if len(parts) <= 128 else []
        digest = None
        if (fragments and sum(map(len, fragments)) <= 65_536
                and get_field_evidence(dict(step), "text")["status"] == "observed"):
            digest = sha256(json_bytes(fragments)).hexdigest()
        observations.append((position, digest))
    return total, observations


def _compare_requests(left: tuple[int, list[tuple[int, str | None]]],
                      right: tuple[int, list[tuple[int, str | None]]]) -> dict[str, Any]:
    baseline_count, baseline = left
    candidate_count, candidate = right
    rows = []
    for before, after in zip_longest(baseline, candidate):
        if before is None:
            status = "candidate_only"
        elif after is None:
            status = "baseline_only"
        elif before[1] is None or after[1] is None:
            status = "text_unavailable"
        else:
            status = "same_text" if before[1] == after[1] else "changed_text"
        rows.append({"baseline_position": before[0] if before else None,
                     "candidate_position": after[0] if after else None, "status": status})
    counts = Counter(row["status"] for row in rows)
    return {"baseline_count": baseline_count, "candidate_count": candidate_count, "rows": rows,
            "omitted_rows": max(baseline_count, candidate_count) - len(rows),
            "counts": {status: counts[status] for status in TRIAL_REQUEST_STATUSES}}


def _compare_work(left: Mapping[str, Any] | None, right: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if left is None or right is None:
        return None
    return {category: {key: right[category][key] - left[category][key] for key in keys}
            for category, keys in TRIAL_WORK_FIELDS.items()}


_WALL_CLOCK_BASES = frozenset({"loader_total_duration", "recorded_timestamp_range"})


def _pin(member: Mapping[str, Any]) -> dict[str, Any]:
    return {key: member[key] for key in ("entry_id", "revision", "locator", "include_family")}


def _slots(manifest: CohortManifest, baseline: str, candidate: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    slots: dict[tuple[str, ...], dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    copies = {entry_id for group in manifest["matching"]["possible_duplicates"] for entry_id in group}
    excluded = []
    for member in manifest["members"]:
        values = member["metadata"]
        variant = values.get("variant_id")
        missing = [key for key in (*TRIAL_MATCH_FIELDS, "variant_id") if not values.get(key)]
        if missing or variant not in (baseline, candidate):
            excluded.append({"pin": _pin(member), "reason": "missing_metadata" if missing else "other_variant",
                             "missing_fields": missing})
            continue
        slots[tuple(values[key] for key in TRIAL_MATCH_FIELDS)][variant].append(member)

    pairs = []
    for matching, variants in sorted(slots.items()):
        keys = dict(zip(TRIAL_MATCH_FIELDS, matching, strict=True))
        sides = (variants.get(baseline, []), variants.get(candidate, []))
        if any(len(side) > 1 for side in sides):
            reason = "ambiguous_slot"
        elif not all(sides):
            reason = "missing_peer"
        elif any(member["entry_id"] in copies for side in sides for member in side):
            reason = "possible_duplicate"
        elif sides[0][0]["include_family"] != sides[1][0]["include_family"]:
            # Only one pin reads its session's sub-agent files.
            reason = "mismatched_family_scope"
        else:
            pairs.append({"keys": keys, "baseline": _pin(sides[0][0]), "candidate": _pin(sides[1][0])})
            continue
        excluded.extend({"pin": _pin(member), "reason": reason, "missing_fields": []} for side in sides for member in side)
    return pairs, sorted(excluded, key=lambda row: row["pin"]["entry_id"])


def _measure_runtime(run: Trajectory) -> dict[str, Any]:
    from ..insight.usage_latency import build_usage_latency_index

    accounting = build_usage_latency_index(run)
    usage = accounting.usage
    latency = accounting.latency["session_duration"]
    # A recorded launch whose sub-agent transcript was not loaded, for example
    # under a parent-only session-family setting, leaves every measurement partial.
    missing_children = len({branch["target_native_identity"] for branch in run._execution_index.branches
                            if branch["child_capture_status"] == "missing"})
    measurements = {}
    for key, metric in (("tokens", usage["known_tokens"]), ("cached_input", usage["cached_input"]),
                        ("session_duration_ns", latency)):
        population = metric["population"]
        eligible = population["eligible"]
        # Token rows with only some fields recorded are partial, not known, as in
        # pairwise Comparison's usage coverage.
        known, partial = ((usage["ledger"]["observed"], usage["ledger"]["partial"]) if key == "tokens"
                          else (population["known"], 0))
        usable_basis = (metric["basis"] in _WALL_CLOCK_BASES if key == "session_duration_ns"
                        else accounting.reconciliation["status"] == "reconciled")
        measurements[key] = {"value": metric["value"], "basis": metric["basis"], "status": metric["status"],
                             "eligible": eligible, "known": known, "partial": partial,
                             "complete": bool(usable_basis and not missing_children and metric["value"] is not None
                                              and eligible > 0 and eligible == known
                                              and metric["status"] in {"observed", "derived"})}
    return {"format": run.format, "steps": len(run.steps),
            "copied_steps_excluded": accounting.scope["copied_steps_excluded"],
            "missing_child_captures": missing_children, "measurements": measurements,
            "official_outcome": "not_established"}


def _measure(run: Trajectory) -> dict[str, Any]:
    from ..insight.repository_evolution import build_repository_evolution
    from ..insight.verification_lineage import build_verification_lineage

    changes = build_repository_evolution(run)["coverage"]
    verification = build_verification_lineage(run)["coverage"]
    return {**_measure_runtime(run), "repository": {key: changes[key] for key in TRIAL_WORK_FIELDS["repository"]},
            "verification": {key: verification[key] for key in TRIAL_WORK_FIELDS["verification"]}}


def _catalog_entry(library: SessionLibrary, entry_id: str) -> LibraryEntry | None:
    try:
        return library.get(entry_id)
    except LibraryError:
        return None


def _refused(library: SessionLibrary, pin: Mapping[str, Any], member: Mapping[str, Any]) -> str:
    """Name why open() refused a pin, and call bytes unchanged only after reading them."""
    entry = _catalog_entry(library, pin["entry_id"])
    if entry is None or entry["status"] != "ready":
        return "stale_revision"  # open() marks changed bytes
    receipt = member["source_receipt"]
    same_bytes = entry["physical_digest"] == receipt["physical_digest"]
    family, selected = entry["indexing"].get("include_family"), receipt["selected"]["sha256"]
    # Another session-family setting changes the files read; the selected file must keep its bytes.
    rescoped = (type(family) is bool and family != member["include_family"]
                and selected is not None and entry["source_sha256"] == selected)
    if not (same_bytes or rescoped):
        return "stale_revision"  # a refresh recorded changed bytes
    if entry["revision"] != pin["revision"]:
        # A refresh re-indexed the recording under another TrajViz version or index
        # settings. Reading the refreshed revision compares the current bytes.
        try:
            library.open(pin["entry_id"], expected_revision=entry["revision"])
        except LibraryError as exc:
            current = _catalog_entry(library, pin["entry_id"]) if exc.code == "stale_revision" else None
            if current is None or current["status"] != "ready" or current["revision"] != entry["revision"]:
                return exc.code
        else:
            # Without the same bytes, the refreshed index reads another set of session-family files.
            return "index_rebuilt" if same_bytes else "family_scope_changed"
    # open() refused a ready revision before reading it: the installed TrajViz
    # version or index settings no longer produce that revision.
    return "index_outdated"


def _open_pin(library: SessionLibrary, pin: Mapping[str, Any], *,
              member: Mapping[str, Any] | None = None) -> tuple[str, Trajectory | None]:
    try:
        run = library.open(pin["entry_id"], expected_revision=pin["revision"])
    except LibraryError as exc:
        status = exc.code
        if status == "source_unavailable":
            entry = _catalog_entry(library, pin["entry_id"])
            if entry is not None and entry["status"] != "ready":
                status = entry["status"]
        elif status == "stale_revision" and member is not None:
            status = _refused(library, pin, member)
        return status, None
    return "ready", run


def _open(library: SessionLibrary, pin: Mapping[str, Any], member: Mapping[str, Any], *,
          with_requests: bool = True) -> tuple[
    dict[str, Any], tuple[int, list[tuple[int, str | None]]] | None
]:
    status, run = _open_pin(library, pin, member=member)
    return ({"pin": dict(pin), "status": status, "recorded": _measure(run) if run is not None else None},
            _requests(run) if with_requests and run is not None else None)


def _delta(left: Mapping[str, Any], right: Mapping[str, Any], key: str) -> dict[str, Any]:
    if left["recorded"] is None or right["recorded"] is None:
        return {"value": None, "known_subtotal_delta": None, "status": "source_unavailable"}
    before = left["recorded"]["measurements"][key]
    after = right["recorded"]["measurements"][key]
    if before["value"] is None or after["value"] is None:
        return {"value": None, "known_subtotal_delta": None, "status": "unavailable"}
    if key == "session_duration_ns" and before["basis"] != after["basis"]:
        return {"value": None, "known_subtotal_delta": None, "status": "mismatched_timing_basis"}
    if key == "session_duration_ns" and before["basis"] not in _WALL_CLOCK_BASES:
        # A shared cumulative-duration basis matches, but is not elapsed time.
        return {"value": None, "known_subtotal_delta": None, "status": "non_elapsed_timing_basis"}
    difference = after["value"] - before["value"]
    if before["complete"] and after["complete"]:
        return {"value": difference, "known_subtotal_delta": None, "status": "complete_recorded_pair"}
    return {"value": None, "known_subtotal_delta": difference if key != "session_duration_ns" else None,
            "status": "incomplete_coverage"}


def _distribution(values: list[int | float], *, eligible: int) -> dict[str, Any]:
    # A comparison page or saved group is bounded. Recalculate the median once per omitted
    # pair to show how much one recording can move the observed comparison.
    without_one = [median(values[:index] + values[index + 1:]) for index in range(len(values))] if len(values) > 1 else []
    return {"eligible": eligible, "included": len(values), "excluded": eligible - len(values),
            "minimum": min(values, default=None), "median": median(values) if values else None,
            "maximum": max(values, default=None),
            "direction_counts": {"lower": sum(value < 0 for value in values), "same": values.count(0),
                                 "higher": sum(value > 0 for value in values)},
            "median_without_one_pair": {"minimum": min(without_one), "maximum": max(without_one)} if without_one else None}


def _require_distinct_variants(baseline: str, candidate: str) -> None:
    if any(not isinstance(label, str) or not label.strip() or len(label) > 512 for label in (baseline, candidate)) or baseline == candidate:
        raise LibraryError("Choose two distinct declared variants.", code="invalid_variant")


def compare_trials(library: SessionLibrary, cohort_id: str, *, baseline: str, candidate: str,
                   offset: int, limit: int) -> dict[str, Any]:
    _require_distinct_variants(baseline, candidate)
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= TRIAL_COMPARISON_LIMIT:
        raise LibraryError(f"Choose a non-negative offset and a limit from 1 to {TRIAL_COMPARISON_LIMIT}.", code="invalid_window")
    manifest = library.get_cohort(cohort_id)
    pairs, excluded = _slots(manifest, baseline, candidate)
    members = {member["entry_id"]: member for member in manifest["members"]}
    rows = []
    start = min(offset, len(pairs))
    for pair in pairs[start:start + limit]:
        left, left_requests = _open(library, pair["baseline"], members[pair["baseline"]["entry_id"]])
        right, right_requests = _open(library, pair["candidate"], members[pair["candidate"]["entry_id"]])
        rows.append({"keys": pair["keys"], "baseline": left, "candidate": right,
                     "deltas": {key: _delta(left, right, key) for key in TRIAL_METRICS},
                     "request_comparison": _compare_requests(left_requests, right_requests)
                     if left_requests is not None and right_requests is not None else None,
                     "recorded_work_changes": _compare_work(left["recorded"], right["recorded"])})
    return {"schema_version": 1, "cohort_id": manifest["id"], "cohort_name": manifest["name"],
            "baseline": baseline, "candidate": candidate, "match_fields": list(TRIAL_MATCH_FIELDS), "rows": rows,
            "window": {"offset": start, "limit": limit, "total_pairs": len(pairs), "returned": len(rows),
                       "next_offset": start + len(rows) if start + len(rows) < len(pairs) else None},
            "coverage": {"pinned_members": len(manifest["members"]), "eligible_pairs": len(pairs), "excluded_members": excluded},
            "distribution_scope": "current_window_complete_recorded_pairs",
            "distributions": {key: _distribution([row["deltas"][key]["value"] for row in rows
                                                  if row["deltas"][key]["value"] is not None], eligible=len(rows))
                              for key in TRIAL_METRICS},
            "limits": {"statistical_independence": "not_established", "causal_effect": "not_established",
                       "official_outcome": "not_established"}}

def _task_resampling(task_values: Sequence[list[int | float]]) -> dict[str, Any]:
    task_count = len(task_values)
    if task_count < 2:
        return {"status": "insufficient_task_groups", "task_count": task_count, "interval": None}
    rng = Random(_RESAMPLING_SEED)
    observed_medians = []
    for _ in range(_RESAMPLING_REPLICATES):
        sampled_tasks = rng.choices(task_values, k=task_count)
        observed_medians.append(median(value for task in sampled_tasks for value in task))
    boundaries = quantiles(observed_medians, n=40, method="inclusive")
    return {"status": "available", "task_count": task_count,
            "interval": {"lower": boundaries[0], "upper": boundaries[-1]}}


def measure_trial_group(library: SessionLibrary, cohort_id: str, *, baseline: str,
                        candidate: str, resample_tasks: bool = False) -> dict[str, Any]:
    """Measure all eligible pairs in one saved, revision-pinned cohort."""
    _require_distinct_variants(baseline, candidate)
    if type(resample_tasks) is not bool:
        raise LibraryError("Task resampling must be a boolean.")
    manifest = library.get_cohort(cohort_id)
    pairs, excluded = _slots(manifest, baseline, candidate)
    members = {member["entry_id"]: member for member in manifest["members"]}
    groups: dict[str, dict[tuple[str, str], list[int | float]]] = {
        metric: defaultdict(list) for metric in TRIAL_METRICS
    }
    statuses: dict[str, Counter[str]] = {metric: Counter() for metric in TRIAL_METRICS}
    recorded_pairs = 0
    for pair in pairs:
        left, _ = _open(library, pair["baseline"], members[pair["baseline"]["entry_id"]], with_requests=False)
        right, _ = _open(library, pair["candidate"], members[pair["candidate"]["entry_id"]], with_requests=False)
        recorded_pairs += left["recorded"] is not None and right["recorded"] is not None
        grouping = (pair["keys"]["dataset"], pair["keys"]["task_id"])
        for metric in TRIAL_METRICS:
            delta = _delta(left, right, metric)
            statuses[metric][delta["status"]] += 1
            if delta["value"] is not None:
                groups[metric][grouping].append(delta["value"])

    metrics = {}
    for metric, by_task in groups.items():
        values = [value for task_values in by_task.values() for value in task_values]
        # A task may have many trials. Remove them together to show the range
        # of observed medians, without assuming statistical independence.
        without_task = [
            median(value for other, rows in by_task.items() if other != task for value in rows)
            for task in by_task
        ] if len(by_task) > 1 else []
        metrics[metric] = {
            **_distribution(values, eligible=len(pairs)),
            "pair_status_counts": dict(statuses[metric]),
            "contributing_tasks": len(by_task),
            "median_without_one_task": {"minimum": min(without_task), "maximum": max(without_task)}
            if without_task else None,
        }
    return {
        "schema_version": 1, "cohort_id": manifest["id"],
        "cohort_sha256": sha256(json_bytes(manifest)).hexdigest(),
        "baseline": baseline, "candidate": candidate,
        "match_fields": list(TRIAL_MATCH_FIELDS), "task_group_fields": ["dataset", "task_id"],
        "distribution_scope": "whole_group_complete_recorded_pairs",
        "coverage": {
            "pinned_members": len(manifest["members"]), "eligible_pairs": len(pairs),
            "recorded_pairs": recorded_pairs, "excluded_members_by_reason": dict(Counter(row["reason"] for row in excluded)),
        },
        "distributions": metrics,
        **({"task_resampling": {
            "method": "paired_task_cluster_percentile_v1", "central_fraction": 0.95,
            "replicates": _RESAMPLING_REPLICATES, "seed": _RESAMPLING_SEED,
            "target": "pair_weighted_median_delta", "scope": "recorded_metric_population",
            "metrics": {metric: _task_resampling(tuple(by_task.values())) for metric, by_task in groups.items()},
        }} if resample_tasks else {}),
        "limits": {"statistical_independence": "not_established", "causal_effect": "not_established",
                   "official_outcome": "not_established"},
    }
