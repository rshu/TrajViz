"""Reconciled captured usage and evidence-aware latency, without source I/O.

Task ownership comes from the existing Tasks ledger. Recorded operation
intervals come from the execution evidence index. Independent axes and
inclusive timing categories are never presented as additive elapsed work.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, TypedDict, cast
from weakref import ref as weakref_ref

from .execution_evidence import ExecutionIndex, _freeze, _plain, _safe_reference
from .metrics import (
    _request_lead_seconds,
    generation_seconds,
    output_throughput,
    session_wall_clock_evidence,
    tool_call_duration_ms,
)
from .native_evidence import get_field_evidence, is_copied_context, is_deterministic_step, spans_atif_archive_members
from .parser import usable_token_count
from .task_evidence import source_reference
from .tasks import _count_usage, _empty_usage, _usage_breakdown, build_task_usage_ledger

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_WINDOW = 200
MAX_REFS = 4
FIELDS = ("total", "input", "output", "reasoning", "cache_read", "cache_write")
STATES = ("observed", "derived", "estimated", "partial", "unavailable", "unknown")
LATENCY_KEYS = (
    "session_duration", "recorded_timestamp_span", "model_operation_duration", "tool_operation_duration",
    "tool_execution_duration", "permission_wait_duration", "delegation_envelope_duration",
    "generation_residual", "output_rate",
)


class UsageLatencyError(ValueError):
    """Invalid ledger options; messages contain no recorded values."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid usage and latency option.")


class CoveredQuantity(TypedDict):
    value: int | float | None
    unit: str
    status: str
    basis: str
    population: dict[str, int]
    additive_scope: str
    clock_comparability: str
    source_refs: list[dict[str, Any]]
    numerator: int | float | None
    denominator: int | float | None


@dataclass(frozen=True)
class UsageLatencyIndex:
    """Immutable full-run summary and compact atoms for on-demand row detail."""

    owner_ref: Any
    scope: Mapping[str, Any]
    usage: Mapping[str, Any]
    reconciliation: Mapping[str, Any]
    latency: Mapping[str, Any]
    findings: tuple[Mapping[str, Any], ...]
    groups: Mapping[str, tuple[Mapping[str, Any], ...]]
    atoms: tuple[Mapping[str, Any], ...]
    nodes: Mapping[str, Mapping[str, Any]]
    operation_owner: Mapping[str, int | None]
    position_context: Mapping[int, str]
    estimated: bool


def _mapping(value: Any) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _number(value: Any) -> int | float | None:
    try:
        return value if type(value) in {int, float} and value >= 0 and math.isfinite(value) else None
    except OverflowError:
        return None


def _ns(value: Any) -> int | None:
    number = _number(value)
    if number is None:
        return None
    try:
        result = round(number * 1_000_000_000)
        return result if 0 <= result <= 2**64 - 1 else None
    except (OverflowError, ValueError):
        return None


def _sum(values: Sequence[int | float]) -> int | float | None:
    return _number(sum(values)) if values else None


def _label(value: Any, default: str) -> str:
    return value[:160] + ("…" if len(value) > 160 else "") if isinstance(value, str) and value else default


def _refs(values: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    result = []
    seen = set()
    for value in values:
        ref = _safe_reference(dict(value))
        key = tuple(sorted((key, str(item)) for key, item in ref.items()))
        if key not in seen:
            seen.add(key)
            result.append(ref)
        if len(result) >= MAX_REFS:
            break
    return result


def _quantity(value: Any, *, unit: str, basis: str, eligible: int, known: int = 0,
              estimated: int = 0, invalid: int = 0, status: str | None = None,
              additive_scope: str = "none", refs: Sequence[Mapping[str, Any]] = (),
              numerator: Any = None, denominator: Any = None) -> CoveredQuantity:
    usable = _number(value)
    if status is None:
        status = "unavailable" if usable is None else "partial" if known < eligible else "derived"
    if usable is None:
        status = "unavailable" if status != "unknown" else "unknown"
    return {"value": usable, "unit": unit, "status": status, "basis": basis,
            "population": {"eligible": eligible, "known": known, "missing": max(0, eligible - known),
                           "estimated": estimated, "invalid": invalid},
            "additive_scope": additive_scope,
            "clock_comparability": "not_applicable" if unit == "tokens" else "unknown",
            "source_refs": _refs(refs), "numerator": _number(numerator), "denominator": _number(denominator)}


def _snapshot(step: dict[str, Any]) -> dict[str, Any]:
    """Only the accounting/timing scalar inputs, never message/tool bodies."""
    tokens = _mapping(step.get("tokens"))
    result: dict[str, Any] = {key: step.get(key) for key in (
        "role", "duration", "time_created_ms", "time_completed_ms", "timing_source",
        "_token_total_observed", "_cache_read_observed",
    )}
    result["tokens"] = {key: tokens.get(key) if type(tokens.get(key)) in {int, float, bool} else usable_token_count(tokens.get(key))
                        for key in FIELDS if key in tokens}
    missing = step.get("_metrics_unavailable_fields") or []
    result["_metrics_unavailable_fields"] = [key for key in (
        "Total Tokens", "Input Tokens", "Output Tokens", "Reasoning Tokens", "Cache Read", "Cache Write",
    ) if key in missing]
    result["field_evidence"] = {
        "tokens." + key: {"status": get_field_evidence(step, "tokens." + key)["status"],
                          "basis": "usage_latency_snapshot", "source_refs": []} for key in FIELDS
    }
    duration_fact = get_field_evidence(step, "duration")
    result["field_evidence"]["duration"] = {"status": duration_fact["status"], "basis": duration_fact["basis"],
                                             "reason": duration_fact.get("reason"), "source_refs": []}
    if isinstance(step.get("_atif"), dict):
        result["_atif"] = {key: step["_atif"].get(key) for key in ("llm_call_count", "is_copied_context")}
        if isinstance(member := step["_atif"].get("archive_member_id"), str):
            result["_atif"]["archive_member_id"] = member
    if isinstance(step.get("_otel"), dict):
        fields = step["_otel"].get("fields")
        fields = fields if isinstance(fields, dict) else {}
        result["_otel"] = {"kind": step["_otel"].get("kind"),
                           "fields": {"tokens." + key: fields.get("tokens." + key) for key in FIELDS}}
    return result


def _usage(atoms: Sequence[Mapping[str, Any]], *, estimated: bool,
           ledger_override: Mapping[str, Any] | None = None) -> dict[str, Any]:
    ledger = _empty_usage()
    for atom in atoms:
        for key in ledger:
            ledger[key] += atom["ledger"][key]
    if ledger_override is not None:
        ledger = dict(ledger_override)
    eligible = [atom for atom in atoms if sum(atom["ledger"][key] for key in ("observed", "partial", "missing"))]
    coverage = {field: dict.fromkeys((*STATES, "invalid"), 0) for field in FIELDS}
    for atom in eligible:
        for field in FIELDS:
            coverage[field][atom["fields"][field]] += 1
            coverage[field]["invalid"] += int(atom["invalid"][field])
    complete = [atom for atom in eligible if atom["ledger"]["observed"]]
    partial = [atom for atom in eligible if atom["ledger"]["partial"]]
    estimates = [atom for atom in eligible if atom["estimated_total"] is not None]
    usable_count = ledger["observed"] + ledger["partial"]
    known_value = ledger["tokens"] if usable_count else None
    strict = any(atom["fields"]["total"] in {"observed", "derived"} or atom["snapshot"].get("_token_total_observed") is True
                 or atom["ledger"]["partial"] and any(atom["fields"][field] in {"observed", "derived"} for field in FIELDS)
                 for atom in eligible)
    if known_value == 0 and not strict:
        known_value = None
    legacy_totals = any(atom["ledger"]["observed"] and atom["fields"]["total"] not in {"observed", "derived"}
                        and atom["snapshot"].get("_token_total_observed") is not True for atom in eligible)
    legacy_cache = any(atom["ledger"]["cached_input_observed"] and atom["fields"]["cache_read"] not in {"observed", "derived"}
                       and atom["snapshot"].get("_cache_read_observed") is not True for atom in eligible)
    status = "partial" if ledger["partial"] or ledger["missing"] or legacy_totals else "derived" if strict else "unknown"
    complete_value = _sum([atom["ledger"]["tokens"] for atom in complete])
    if complete_value == 0 and not any(atom["fields"]["total"] in {"observed", "derived"} or
                                      atom["snapshot"].get("_token_total_observed") is True for atom in complete):
        complete_value = None
    partial_value = _sum([atom["ledger"]["tokens"] for atom in partial])
    if partial_value == 0 and not strict:
        partial_value = None
    refs = [atom["source_ref"] for atom in eligible]
    cached_count = ledger["cached_input_observed"]
    cached_value = ledger["cached_input"] if cached_count else None
    if cached_value == 0 and not any(atom["fields"]["cache_read"] in {"observed", "derived"} or
                                     atom["snapshot"].get("_cache_read_observed") is True for atom in eligible):
        cached_value = None
    return {
        "ledger": ledger,
        "known_tokens": _quantity(known_value, unit="tokens", basis="tasks_lower_bound_with_legacy_presence_coverage" if legacy_totals else "tasks_reported_lower_bound", eligible=len(eligible),
                                   known=usable_count, estimated=len(estimates), status=status, additive_scope="per_usage_row", refs=refs),
        "complete_tokens": _quantity(complete_value, unit="tokens", basis="tasks_total_rows_with_legacy_presence_coverage" if legacy_totals else "tasks_complete_total_rows",
                                      eligible=len(eligible), known=len(complete), status="partial" if legacy_totals or len(complete) < len(eligible) else "derived",
                                      additive_scope="per_usage_row", refs=[atom["source_ref"] for atom in complete]),
        "partial_lower_bound": _quantity(partial_value, unit="tokens", basis="tasks_safe_partial_lower_bounds",
                                          eligible=len(eligible), known=len(partial), status="partial", additive_scope="per_usage_row", refs=[atom["source_ref"] for atom in partial]),
        "cached_input": _quantity(cached_value, unit="tokens", basis="cache_read_subset_with_legacy_presence_coverage" if legacy_cache else "cache_read_subset_not_additional_tokens", eligible=len(eligible),
                                   known=cached_count, status="partial" if legacy_cache or cached_count < len(eligible) else "derived",
                                   additive_scope="per_usage_row", refs=refs),
        "estimates": _quantity(_sum([atom["estimated_total"] for atom in estimates]), unit="tokens", basis="excluded_estimated_total_counters",
                                eligible=len(eligible), known=len(estimates), estimated=len(estimates), status="estimated", refs=[atom["source_ref"] for atom in estimates]),
        "breakdown": _usage_breakdown([_plain(atom["snapshot"]) for atom in atoms], estimated=estimated),
        "field_coverage": coverage, "components_additive": False,
    }


def _latency(atoms: Sequence[Mapping[str, Any]], nodes: Sequence[Mapping[str, Any]], *,
             timing: dict[str, Any] | None = None, complete: bool = True) -> dict[str, CoveredQuantity]:
    active = [atom for atom in atoms if not atom["copied"]]
    snapshots = [_plain(atom["snapshot"]) for atom in atoms]
    envelope = session_wall_clock_evidence(snapshots, timing)
    result: dict[str, CoveredQuantity] = {}
    # Prefer the captured nanosecond coordinates to rounded canonical ms.
    native = [node for node in nodes if node["participates_in_runtime"] and node.get("native_span") is not None]
    points: list[tuple[int, Sequence[Mapping[str, Any]]]] = []
    stamp_value: int | None
    stamp_refs: list[Mapping[str, Any]] = []
    envelope_refs: list[Mapping[str, Any]] = []
    native_known = 0
    for node in native:
        if node["timing"]["evidence"] not in {"observed", "derived"}:
            continue
        row_points = [(node["timing"][key], node["timing"].get("source_refs") or [node["source_ref"]])
                      for key in ("start_ns", "end_ns") if type(node["timing"][key]) is int]
        native_known += bool(row_points)
        points.extend(row_points)
    if spans_atif_archive_members(snapshots):
        stamp_value, stamp_basis, stamp_eligible, stamp_known = None, "atif_archive_independent_member_clocks", len(active), 0
    elif len(points) >= 2:
        lo, hi = min(points, key=lambda item: item[0]), max(points, key=lambda item: item[0])
        stamp_value, stamp_basis, stamp_eligible, stamp_known = hi[0] - lo[0], "recorded_native_nanosecond_range", len(native), native_known
        stamp_refs = [*lo[1], *hi[1]]
    else:
        stamp_known = 0
        ms_points: list[tuple[int | float, Sequence[Mapping[str, Any]]]] = []
        for atom in active:
            row_ms = [(_number(atom["snapshot"].get(key)), [atom["source_ref"]]) for key in ("time_created_ms", "time_completed_ms")]
            usable_ms = [(value, refs) for value, refs in row_ms if value is not None and _ns(value / 1000) is not None]
            stamp_known += bool(usable_ms)
            ms_points.extend(usable_ms)
        if len(ms_points) >= 2:
            lo_ms, hi_ms = min(ms_points, key=lambda item: item[0]), max(ms_points, key=lambda item: item[0])
            # Float epoch ms times 10**6 exceeds double precision. Subtract in ms
            # and convert once, exactly as the session envelope measures the range.
            stamp_value, stamp_refs = _ns((hi_ms[0] - lo_ms[0]) / 1000), [*lo_ms[1], *hi_ms[1]]
        else:
            stamp_value, stamp_refs = None, []
        stamp_basis, stamp_eligible = "recorded_timestamp_range", len(active)
    result["recorded_timestamp_span"] = _quantity(stamp_value, unit="ns", basis=stamp_basis,
                                                 eligible=stamp_eligible, known=stamp_known,
                                                 additive_scope="non_additive_snapshot", refs=stamp_refs)
    if envelope["basis"] == "loader_total_duration":
        envelope_eligible, envelope_known, envelope_refs = 1, int(envelope["seconds"] is not None), []
    elif envelope["basis"] == "recorded_timestamp_range":
        envelope_eligible, envelope_known = len(active), sum(any(_number(atom["snapshot"].get(key)) is not None
                                                             for key in ("time_created_ms", "time_completed_ms")) for atom in active)
        # The shared helper measures normalized row coordinates, not child span ns.
        envelope_points: list[tuple[int | float, Mapping[str, Any]]] = []
        for atom in active:
            for time_key in ("time_created_ms", "time_completed_ms"):
                point = _number(atom["snapshot"].get(time_key))
                if point is not None:
                    envelope_points.append((point, atom["source_ref"]))
        envelope_refs = [min(envelope_points, key=lambda item: item[0])[1], max(envelope_points, key=lambda item: item[0])[1]] if envelope_points else []
    else:
        contributors = [atom for atom in active if atom["duration_fallback"]]
        envelope_eligible, envelope_known = sum(not atom["deterministic"] for atom in active), len(contributors)
        envelope_refs = [atom["source_ref"] for atom in contributors]
    result["session_duration"] = _quantity(_ns(envelope["seconds"]), unit="ns", basis=envelope["basis"],
                                           eligible=envelope_eligible, known=envelope_known,
                                           status=envelope["evidence"], refs=envelope_refs,
                                           additive_scope="cumulative_operations" if envelope["basis"] == "reported_step_duration_sum" else "non_additive_snapshot")
    metric_nodes: dict[str, list[Mapping[str, Any]]] = {
        "model_operation_duration": [], "tool_operation_duration": [], "tool_execution_duration": [],
        "permission_wait_duration": [], "delegation_envelope_duration": [],
    }
    model_ids = {atom["step_node_id"] for atom in active if atom["model_row"]}
    # A transcript row's generation residual starts at its recorded request.
    # Measure its model operation over that window, not only its saved blocks.
    request_leads = {atom["step_node_id"]: atom["request_lead_ns"] for atom in active
                     if atom["model_row"] and atom["request_lead_ns"]}
    for node in nodes:
        if not node["participates_in_runtime"]:
            continue
        if node["kind"] == "step" and node["id"] in model_ids:
            metric_nodes["model_operation_duration"].append(node)
        elif node["kind"] == "tool_call":
            metric_nodes["tool_operation_duration"].append(node)
        if node["timing"]["kind"] == "execution":
            metric_nodes["tool_execution_duration"].append(node)
        if node["timing"]["kind"] == "permission_wait":
            metric_nodes["permission_wait_duration"].append(node)
        if node.get("delegation_envelope"):
            metric_nodes["delegation_envelope_duration"].append(node)
    for key, candidates in metric_nodes.items():
        known = [node for node in candidates if node["timing"]["evidence"] in {"observed", "derived"}
                 and _number(node["timing"]["duration_ns"]) is not None]
        leads = request_leads if key == "model_operation_duration" else {}
        values = [node["timing"]["duration_ns"] + leads.get(node["id"], 0) for node in known]
        basis = ("captured_model_operation_including_recorded_request_lead"
                 if any(node["id"] in leads for node in known) else "captured_" + key)
        eligible_count = len(model_ids) if key == "model_operation_duration" else sum(atom["tool_count"] for atom in active) if key == "tool_operation_duration" and active else len(candidates)
        result[key] = _quantity(_sum(values), unit="ns", basis=basis,
                                eligible=eligible_count, known=len(known),
                                estimated=sum(node["timing"]["evidence"] == "estimated" for node in candidates),
                                additive_scope="cumulative_operations", refs=[node["source_ref"] for node in known])
        if not complete and result[key]["value"] is not None:
            result[key]["status"] = "partial"
    model = [atom for atom in active if atom["model_row"]]
    generation = [atom for atom in model if atom["generation_ns"] is not None]
    result["generation_residual"] = _quantity(_sum([atom["generation_ns"] for atom in generation]), unit="ns",
                                               basis="compatibility_capped_tool_and_spawn_residual", eligible=len(model), known=len(generation),
                                               estimated=sum(atom["generation_status"] == "estimated" for atom in generation),
                                               additive_scope="cumulative_model_usage_rows", refs=[atom["source_ref"] for atom in generation])
    if generation and any(atom["generation_status"] == "estimated" for atom in generation):
        result["generation_residual"]["status"] = "estimated" if len(generation) == len(model) else "partial"
    rates = [atom for atom in model if atom["rate"] is not None]
    numerator = _sum([atom["rate"]["tokens"] for atom in rates])
    denominator = _sum([atom["rate"]["seconds"] for atom in rates])
    value = round(numerator / denominator, 1) if numerator is not None and denominator is not None and denominator > 0 else None
    result["output_rate"] = _quantity(value, unit="tokens/s", basis="matched_output_tokens_per_generation_residual_second",
                                       eligible=len(model), known=len(rates), additive_scope="matched_population",
                                       refs=[atom["source_ref"] for atom in rates], numerator=numerator, denominator=denominator)
    if rates and any(atom["generation_status"] == "estimated" or atom["fields"]["output"] == "estimated" for atom in rates):
        result["output_rate"]["status"] = "estimated" if len(rates) == len(model) else "partial"
    if not complete:
        for quantity in result.values():
            if quantity["value"] is not None:
                quantity["status"] = "partial"
    return result


def _reconcile(session: Mapping[str, Any], partitions: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for field in _empty_usage():
        total = sum(part[field] for part in partitions)
        expected = session[field]
        rows.append({"field": field, "session": expected, "partitioned": total, "difference": total - expected,
                     "status": "reconciled" if total == expected else "mismatch"})
    return rows


def build_usage_latency_index(run: Trajectory, *, execution_index: ExecutionIndex | None = None) -> UsageLatencyIndex:
    """Cache full-source reconciliation and compact atoms without model/file I/O."""
    task_ledger = build_task_usage_ledger(run)
    execution = execution_index if execution_index is not None else run._execution_index
    reference_context = {"steps": run.steps, "indices": Counter(row.get("index") for row in run.steps if type(row.get("index")) is int)}
    step_nodes = {node["source_ref"]["step_position"]: node for node in execution.nodes if node["kind"] == "step"}
    atoms: list[dict[str, Any]] = []
    for position, original_step in enumerate(run.steps):
        step: dict[str, Any] = dict(original_step)
        snapshot = _snapshot(step)
        usage = _empty_usage()
        _count_usage(step, usage, estimated=run.tokens_estimated, format_id=run.format)
        node = step_nodes.get(position)
        reference = _safe_reference(dict(node["source_ref"])) if node else _safe_reference(source_reference(reference_context, position) or {})
        fields = {}
        invalid = {}
        tokens = _mapping(step.get("tokens"))
        for field in FIELDS:
            state = get_field_evidence(step, "tokens." + field)["status"]
            fields[field] = "estimated" if run.tokens_estimated and usable_token_count(tokens.get(field)) is not None else state
            invalid[field] = field in tokens and usable_token_count(tokens.get(field)) is None
        copied, deterministic = is_copied_context(step), is_deterministic_step(step)
        otel = step.get("_otel") if isinstance(step.get("_otel"), dict) else {}
        model = step.get("role") == "assistant" and not copied and not deterministic and (not otel or otel.get("kind") == "model_request")
        gen_value = None
        gen_status = "unavailable"
        rate = None
        duration = _number(step.get("duration"))
        duration_state = get_field_evidence(step, "duration")["status"]
        usable_duration = duration is not None and (duration_state in {"observed", "derived"} or duration > 0 and duration_state in {"unknown", "estimated"})
        if model and usable_duration:
            pair = generation_seconds(step)
            if pair is not None and _number(pair[0]) is not None:
                gen_value = _ns(pair[0])
                gen_status = "derived" if duration_state in {"observed", "derived"} else "estimated"
            measured = output_throughput([step])
            if (measured["timed_steps"] and fields["output"] not in {"unavailable", "partial"}
                    and not invalid["output"]):
                rate = {"tokens": measured["tokens"], "seconds": measured["seconds"]}
        # The same request lead that generation_seconds adds to a transcript row.
        lead = _request_lead_seconds(step) if model and step.get("timing_source") == "transcript" else 0.0
        atoms.append({"position": position, "snapshot": snapshot, "ledger": usage, "fields": fields,
                      "request_lead_ns": _ns(lead) or 0, "invalid": invalid, "tool_count": len(step.get("tool_calls") or []), "source_ref": reference, "copied": copied, "deterministic": deterministic,
                      "duration_fallback": session_wall_clock_evidence([snapshot], None)["basis"] == "reported_step_duration_sum",
                      "model_row": model, "step_node_id": f"step:{position}", "generation_ns": gen_value,
                      "generation_status": gen_status, "rate": rate,
                      "estimated_total": usable_token_count(tokens.get("total")) if fields["total"] == "estimated" and not copied and not deterministic else None})
    position_context = {position: node["context_id"] for position, node in step_nodes.items() if node["context_id"] is not None}
    position_task: dict[int, str | None] = dict.fromkeys(range(len(atoms)))
    task_descriptors: list[dict[str, Any]] = []
    for task in task_ledger["tasks"]:
        tid = task["id"]
        for position in task["step_positions"]:
            position_task[position] = tid
        task_descriptors.append({"id": task.get("stable_id") or "task:" + tid, "group": "task",
                                 "label": _label(task["prompt"], tid), "positions": tuple(task["step_positions"]),
                                 "source_ref": _safe_reference(task["prompt_ref"]) if task.get("prompt_ref") else None,
                                 "source_ref_basis": "recorded_user_turn", "task_id": tid, "context_id": None,
                                 "operation_kind": None, "native_span": None, "participates_in_runtime": True})
    task_descriptors.append({"id": "task:unassigned", "group": "task", "label": "Unassigned",
                             "positions": tuple(task_ledger["unassigned_step_positions"]), "source_ref": None,
                             "source_ref_basis": "unassigned_usage", "task_id": None, "context_id": None,
                             "operation_kind": None, "native_span": None, "participates_in_runtime": True})
    # A portable storage holder is not semantic task ownership. Follow only
    # uniquely recorded parent/contains links to an actual canonical operation.
    parents: dict[str, set[str]] = defaultdict(set)
    launches = set()
    for edge in execution.relations:
        if edge["kind"] in {"span_parent", "contains_execution", "contains_permission_wait"} and edge["resolution"] == "resolved" and edge["from_node_id"] and edge["to_node_id"]:
            parents[edge["to_node_id"]].add(edge["from_node_id"])
        if edge["kind"] == "spawns" and edge["participates_in_runtime"] and edge["from_node_id"]:
            launches.add(edge["from_node_id"])
    operation_owner: dict[str, int | None] = {}
    for node in execution.nodes:
        if node["kind"] in {"step", "tool_call"} and node["source_ref_basis"] in {"exact_step", "owning_tool"}:
            operation_owner[node["id"]] = node["source_ref"]["step_position"]
    for node in execution.nodes:
        identity = node["id"]
        if identity in operation_owner or node["kind"] not in {"step", "tool_call", "span"}:
            continue
        current, trail, seen = identity, [], set()
        while current not in operation_owner and current not in seen:
            seen.add(current)
            trail.append(current)
            candidates = parents.get(current, set())
            if len(candidates) != 1:
                break
            current = next(iter(candidates))
        owner = operation_owner.get(current)
        for item in trail:
            operation_owner[item] = owner
    nodes = {}
    operation_descriptors: list[dict[str, Any]] = []
    task_node_ids: dict[str | None, list[str]] = defaultdict(list)
    context_node_ids: dict[str | None, list[str]] = defaultdict(list)
    for node in execution.nodes:
        if node["kind"] not in {"step", "tool_call", "span"}:
            continue
        identity = node["id"]
        owner = operation_owner.get(identity)
        runtime = bool(node["participates_in_runtime"]) and (owner is None or not atoms[owner]["copied"])
        mapped = {**node, "participates_in_runtime": runtime, "delegation_envelope": identity in launches}
        if node["kind"] == "tool_call" and node["timing"]["duration_ns"] is None:
            ref = node["source_ref"]
            call = run.steps[ref["step_position"]]["tool_calls"][ref["tool_call_index"]]
            fact = get_field_evidence(call, "duration", tool=True)
            duration_ms = _number(tool_call_duration_ms(call))
            if fact["status"] in {"observed", "derived"} and duration_ms is not None:
                mapped["timing"] = {**node["timing"], "duration_ns": _ns(duration_ms / 1000), "evidence": fact["status"]}
        nodes[identity] = mapped
        tid = position_task.get(owner) if owner is not None else None
        cid = node["context_id"]
        task_node_ids[tid].append(identity)
        context_node_ids[cid].append(identity)
        operation_descriptors.append({"id": identity, "group": "operation", "label": _label(node["label"], "Recorded operation"),
                                      "positions": (owner,) if owner is not None else (), "source_ref": dict(node["source_ref"]),
                                      "source_ref_basis": node["source_ref_basis"], "task_id": tid, "context_id": cid,
                                      "operation_kind": node["kind"], "native_span": _plain(node["native_span"]),
                                      "participates_in_runtime": runtime, "node_ids": (identity,),
                                      "usage_positions": (owner,) if node["kind"] == "step" and owner is not None else ()})
    for descriptor in task_descriptors:
        descriptor["node_ids"] = tuple(task_node_ids[descriptor["task_id"]])
    context_positions: dict[str | None, list[int]] = defaultdict(list)
    for position in range(len(atoms)):
        context_positions[position_context.get(position)].append(position)
    context_descriptors: list[dict[str, Any]] = []
    context_meta = {context["id"]: context for context in execution.contexts}
    for cid, positions in context_positions.items():
        metadata = context_meta.get(cid, {})
        source_refs = metadata.get("source_refs", ())
        native = metadata.get("native_scope", {})
        context_descriptors.append({"id": "context:" + (cid or "unassigned"), "group": "context",
                                    "label": _label(native.get("thread_id") or native.get("session_id"), "Unassigned context" if cid is None else cid),
                                    "positions": tuple(positions), "source_ref": dict(source_refs[0]) if source_refs else None,
                                    "source_ref_basis": "scoped_execution_context" if cid is not None else "unassigned_context",
                                    "task_id": None, "context_id": cid, "operation_kind": None, "native_span": None,
                                    "participates_in_runtime": True, "node_ids": tuple(context_node_ids[cid])})
    # Preserve timing-only contexts which have no canonical usage rows.
    for cid, identities in context_node_ids.items():
        if cid not in context_positions:
            context_descriptors.append({"id": "context:" + (cid or "unassigned"), "group": "context",
                                        "label": "Unassigned context" if cid is None else cid, "positions": (), "source_ref": None,
                                        "source_ref_basis": "unassigned_context", "task_id": None, "context_id": cid,
                                        "operation_kind": None, "native_span": None, "participates_in_runtime": True,
                                        "node_ids": tuple(identities)})
    usage = _usage(atoms, estimated=run.tokens_estimated, ledger_override=task_ledger["usage"])
    task_checks = _reconcile(task_ledger["usage"], [*([task["usage"] for task in task_ledger["tasks"]]), task_ledger["unassigned_usage"]])
    context_ledgers = []
    for descriptor in context_descriptors:
        subtotal = _empty_usage()
        for position in descriptor["positions"]:
            for field in subtotal:
                subtotal[field] += atoms[position]["ledger"][field]
        context_ledgers.append(subtotal)
    context_checks = _reconcile(task_ledger["usage"], context_ledgers)
    reconciled = all(row["status"] == "reconciled" for row in [*task_checks, *context_checks])
    reconciliation = {"status": "reconciled" if reconciled else "mismatch", "basis": "tasks_plus_unassigned_and_context_partitions",
                      "task_fields": task_checks, "context_fields": context_checks}
    timing = run.raw.get("timing")
    timing = timing if isinstance(timing, dict) else None
    latency = _latency(atoms, list(nodes.values()), timing=timing, complete=execution.scope["index_complete"])
    findings = []
    missing_time = latency["model_operation_duration"]["population"]["missing"] + latency["tool_operation_duration"]["population"]["missing"]
    if missing_time:
        findings.append({"code": "missing_operation_timing", "count": missing_time, "source_refs": []})
    if task_ledger["usage"]["partial"] or task_ledger["usage"]["missing"]:
        findings.append({"code": "incomplete_usage", "count": task_ledger["usage"]["partial"] + task_ledger["usage"]["missing"], "source_refs": []})
    if execution.recorded_timestamp_overlaps["total_pairs"]:
        findings.append({"code": "overlapping_timing_categories", "count": execution.recorded_timestamp_overlaps["total_pairs"], "source_refs": []})
    if not execution.scope["index_complete"]:
        findings.append({"code": "timing_index_truncated", "count": max(0, len(atoms) - execution.scope["indexed_steps"]), "source_refs": []})
    if not reconciled:
        findings.append({"code": "usage_reconciliation_mismatch", "count": sum(row["status"] == "mismatch" for row in [*task_checks, *context_checks]), "source_refs": []})
    return UsageLatencyIndex(
        owner_ref=weakref_ref(run),
        scope=_freeze({"identity_scope": "loaded_snapshot", "total_source_steps": len(run.steps),
                       "indexed_steps": execution.scope["indexed_steps"], "copied_steps_excluded": sum(atom["copied"] for atom in atoms),
                       "deterministic_steps_excluded": sum(atom["deterministic"] for atom in atoms),
                       "complete_index": execution.scope["index_complete"], "capture_complete": None,
                       "usage_rows": sum(task_ledger["usage"][key] for key in ("observed", "partial", "missing"))}),
        usage=_freeze(usage), reconciliation=_freeze(reconciliation), latency=_freeze(latency), findings=_freeze(findings),
        groups=_freeze({"task": task_descriptors, "context": context_descriptors, "operation": operation_descriptors}),
        atoms=_freeze(atoms), nodes=_freeze(nodes), operation_owner=_freeze(operation_owner),
        position_context=_freeze(position_context), estimated=run.tokens_estimated,
    )


def build_usage_latency(run: Trajectory, *, group_by: str = "task", offset: int = 0, limit: int = 100,
                        index: UsageLatencyIndex | None = None) -> dict[str, Any]:
    """A bounded projection; paging never changes full-source reconciliation."""
    if group_by not in {"task", "context", "operation"}:
        raise UsageLatencyError("invalid_group_by")
    if type(offset) is not int or offset < 0:
        raise UsageLatencyError("invalid_offset")
    if type(limit) is not int or not 1 <= limit <= MAX_WINDOW:
        raise UsageLatencyError("invalid_limit")
    selected = index if index is not None else build_usage_latency_index(run)
    if not isinstance(selected, UsageLatencyIndex) or selected.owner_ref() is not run:
        raise UsageLatencyError("mismatched_index")
    descriptors = selected.groups[group_by]
    start = min(offset, len(descriptors))
    rows = []
    for descriptor in descriptors[start:start + limit]:
        positions = descriptor["positions"]
        usage_positions = descriptor.get("usage_positions", positions)
        atoms = [selected.atoms[position] for position in positions]
        usage_atoms = [selected.atoms[position] for position in usage_positions]
        nodes = [selected.nodes[identity] for identity in descriptor["node_ids"]]
        row = {key: _plain(value) for key, value in descriptor.items() if key not in {"positions", "usage_positions", "node_ids"}}
        row["source_refs"] = _refs([atom["source_ref"] for atom in atoms] or [node["source_ref"] for node in nodes])
        row["usage"] = _usage(usage_atoms, estimated=selected.estimated)
        timing_atoms = atoms if descriptor["group"] != "operation" or descriptor["operation_kind"] == "step" else []
        row["latency"] = _latency(timing_atoms, nodes, complete=selected.scope["complete_index"])
        row["coverage"] = {"source_steps": len(positions), "eligible_usage_rows": sum(row["usage"]["ledger"][key] for key in ("observed", "partial", "missing")),
                           "context_count": len({selected.position_context.get(position) for position in positions} - {None}),
                           "copied_steps_excluded": sum(atom["copied"] for atom in atoms),
                           "deterministic_steps_excluded": sum(atom["deterministic"] for atom in atoms)}
        rows.append(row)
    return {"schema_version": 1, "scope": _plain(selected.scope), "usage": _plain(selected.usage),
            "reconciliation": _plain(selected.reconciliation), "latency": _plain(selected.latency),
            "rows": rows, "window": {"group_by": group_by, "offset": start, "limit": limit, "returned": len(rows),
                                      "total": len(descriptors), "has_more": start + len(rows) < len(descriptors)},
            "findings": _plain(selected.findings)}
