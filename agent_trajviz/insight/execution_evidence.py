"""Recorded execution relationships over an already loaded snapshot.

The graph preserves source order, associations and causal/hierarchy evidence
without turning them into completion prerequisites. No source path is opened
and no recorded action is executed. Captured intervals and clock-qualified
parallel work are deliberately different results.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import copy
import heapq
import json
import math
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypedDict, cast
from weakref import ref as weakref_ref

from .formats.opencode_v2 import (
    FOREGROUND_SUBAGENT_JOIN, FOREGROUND_SUBAGENT_RESUME, foreground_subagent_target, native_subagent_resume_requested,
)
from .native_evidence import atif_named_child_references, get_field_evidence, is_copied_context, is_deterministic_step
from .parser import spawned_child_session_id
from .task_evidence import source_reference
from ..tool_vocab import SPAWN_TOOL_NAMES

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_NODES = 100_000
MAX_RELATIONS = 200_000
MAX_WINDOW = 200
MAX_WINDOW_RELATIONS = 400
MAX_OVERLAPS = 100
MAX_ANCESTORS = 64
MAX_REFS = 4
_STATES = {"observed", "derived", "estimated", "partial", "unavailable", "unknown"}
# Recorded containment, where a child record is part of its parent. A launch
# (spawns) only associates a call with a child context, so it is not included.
_HIERARCHY = frozenset({"contains", "contains_execution", "contains_permission_wait", "span_parent"})


class ExecutionEvidenceError(ValueError):
    """An invalid analysis option; the message contains no recorded values."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid execution evidence option.")


class ExecutionTiming(TypedDict):
    start_ns: int | None
    end_ns: int | None
    duration_ns: int | None
    kind: str
    evidence: str
    clock_domain: str | None
    source_refs: list[dict[str, Any]]


class ExecutionNode(TypedDict):
    id: str
    kind: str
    context_id: str | None
    label: str
    source_ref: dict[str, Any]
    source_ref_basis: str
    timing: ExecutionTiming
    participates_in_runtime: bool
    operation_status: str
    native_span: dict[str, str] | None


class ExecutionRelation(TypedDict):
    id: str
    kind: str
    from_node_id: str | None
    to_node_id: str | None
    target_context_id: str | None
    target_native_identity: str | None
    resolution: str
    basis: str
    source_refs: list[dict[str, Any]]
    blocking_prerequisite: bool
    participates_in_runtime: bool
    action: str | None
    status: str | None
    from_in_window: bool
    to_in_window: bool


class ExecutionEvidence(TypedDict):
    schema_version: int
    identity_scope: str
    scope: dict[str, Any]
    window: dict[str, Any]
    contexts: list[dict[str, Any]]
    nodes: list[ExecutionNode]
    relations: list[ExecutionRelation]
    branches: list[dict[str, Any]]
    coverage: dict[str, Any]
    recorded_timestamp_overlaps: dict[str, Any]
    parallel_intervals: dict[str, Any]
    critical_path: dict[str, Any]
    findings: list[dict[str, Any]]


@dataclass(frozen=True)
class ExecutionIndex:
    """Immutable source-fact cache. Public results are defensive projections."""

    owner_ref: Any
    scope: Mapping[str, Any]
    contexts: tuple[Mapping[str, Any], ...]
    nodes: tuple[Mapping[str, Any], ...]
    relations: tuple[Mapping[str, Any], ...]
    branches: tuple[Mapping[str, Any], ...]
    coverage: Mapping[str, Any]
    recorded_timestamp_overlaps: Mapping[str, Any]
    parallel_intervals: Mapping[str, Any]
    critical_path: Mapping[str, Any]
    findings: tuple[Mapping[str, Any], ...]


def _freeze(value: Any) -> Any:
    if isinstance(value, dict):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(item) for item in value)
    return value


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_plain(item) for item in value]
    return value


def _mapping(value: Any) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _text(value: Any, limit: int = 4096) -> str:
    return value if isinstance(value, str) and len(value) <= limit else ""


def _label(value: Any) -> str:
    return (value[:160] + ("…" if len(value) > 160 else "")) if isinstance(value, str) else ""


def _number(value: Any) -> float | int | None:
    try:
        return value if type(value) in {int, float} and value >= 0 and math.isfinite(value) else None
    except OverflowError:
        return None


def _nano(value: Any, multiplier: int = 1) -> int | None:
    number = _number(value)
    if number is None:
        return None
    try:
        result = round(number * multiplier)
        return result if 0 <= result <= 2**64 - 1 else None
    except (OverflowError, ValueError):
        return None


def _context_key(step: dict[str, Any], position: int, root: str) -> tuple[str, ...]:
    atif = step.get("_atif")
    if isinstance(atif, dict) and isinstance(atif.get("document_pointer"), str):
        return "atif", atif["document_pointer"]
    sid = _text(step.get("session_id")) or root
    thread = _text(step.get("thread_id"))
    if thread:
        return "thread", sid, thread
    parent = _text(step.get("parent_session_id"))
    child = bool(step.get("is_sub_agent") or step.get("parent_agent_id") or parent and parent != sid)
    if child and (sid == parent or "parent_agent_id" in step):
        return "agent", sid, _text(step.get("agent")) or f"unknown:{position}"
    return "session", sid or "main"


def _safe_reference(value: dict[str, Any]) -> dict[str, Any]:
    coordinates = {"step_position", "workflow_index", "raw_index", "part_index", "tool_call_index"}
    result: dict[str, Any] = {}
    for key, item in value.items():
        if key in coordinates:
            result[key] = item if type(item) is int and 0 <= item <= 2**53 - 1 else None
        elif key == "json_pointer":
            if (isinstance(item, str) and len(item) <= 4096 and (not item or item.startswith("/"))
                    and not any(item[i] == "~" and (i + 1 >= len(item) or item[i + 1] not in "01") for i in range(len(item)))):
                result[key] = item
        else:
            result[key] = item if isinstance(item, str) and len(item) <= 4096 else None
    if not result.get("thread_id"):
        result["thread_id"] = "unknown"
    return result


def _reference(context: dict[str, Any], position: int, tool_index: int | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {}
    if tool_index is not None:
        row["tool_call_index"] = tool_index
        call = context["steps"][position].get("tool_calls", [])[tool_index]
        row["call_id"] = _text(call.get("tool_id")) or None
    reference = source_reference(context, position, row) or {"step_position": position, "thread_id": "unknown"}
    return _safe_reference(reference)


def _refs(base: dict[str, Any], values: Any = ()) -> list[dict[str, Any]]:
    result = []
    if isinstance(values, (list, tuple)):
        for value in values[:MAX_REFS]:
            if not isinstance(value, Mapping):
                continue
            ref = dict(base)
            for key, item in value.items():
                if key in base or key in {"member_id", "trajectory_id", "json_pointer"}:
                    if item is None or type(item) is int or isinstance(item, str) and len(item) <= 4096:
                        ref[key] = item
            # Converter positions are not normalized full-run coordinates.
            ref["step_position"] = base["step_position"]
            ref["workflow_index"] = base.get("workflow_index")
            ref["tool_call_index"] = base.get("tool_call_index")
            result.append(_safe_reference(ref))
    return result or [_safe_reference(dict(base))]


def _opencode_native_parent_ref(context: dict[str, Any], positions: list[int], *, parent: str,
                                child: str) -> dict[str, Any] | None:
    known_parents = set()
    anchor = None
    for position in positions:
        row = context["steps"][position]
        native_parent = _text(row.get("_opencode_v2_native_parent"))
        if row.get("session_id") != child or not native_parent or is_copied_context(row):
            continue
        known_parents.add(native_parent)
        raw_index = row.get("raw_index")
        if native_parent == parent and anchor is None and type(raw_index) is int and raw_index >= 0:
            anchor = {**_reference(context, position), "json_pointer": f"/messages/{raw_index}/parentSessionID"}
    return anchor if known_parents == {parent} else None


def _opencode_native_join_refs(call: dict[str, Any], base: dict[str, Any]) -> tuple[dict, dict] | None:
    """Resolve both fields to the same source tool part before linking a receipt."""
    facts = [get_field_evidence(call, key, tool=True) for key in ("tool_inputs", "tool_outcomes")]
    refs = [fact["source_refs"] for fact in facts]
    if any(fact["status"] not in {"observed", "derived"} or len(fact["source_refs"]) != 1 for fact in facts):
        return None
    source, outcome = refs[0][0], refs[1][0]
    if source.get("member_id") != outcome.get("member_id"):
        return None
    ordinal, part = source.get("raw_index"), source.get("part_index")
    if type(ordinal) is not int or ordinal != base.get("raw_index") or type(part) is not int:
        return None
    pointer = f"/messages/{ordinal}/content/{part}"
    if any(ref.get("call_id") != base["call_id"] or ref.get("session_id") != base["session_id"]
           or ref.get("raw_index") != ordinal or ref.get("part_index") != part or ref.get("json_pointer") != pointer
           for ref in (source, outcome)):
        return None
    request, = _refs(base, [{**source, "json_pointer": pointer + "/state/input"}])
    receipt, = _refs(base, [{**outcome, "json_pointer": pointer + "/state/metadata"}])
    return request, receipt


def _timing(record: dict[str, Any], ref: dict[str, Any], *, tool: bool = False, format_id: str = "") -> ExecutionTiming:
    facts = get_field_evidence(record, "duration", tool=tool)
    status = facts["status"]
    owner = record.get("metadata") if tool else record
    owner = owner if isinstance(owner, dict) else {}
    otel = owner.get("_otel") if format_id == "otlp" else None
    otel = otel if isinstance(otel, dict) else {}
    if tool and otel:
        start, end = _nano(otel.get("wall_start_time_unix_nano")), _nano(otel.get("wall_end_time_unix_nano"))
        duration = _nano(otel.get("wall_duration_ms"), 1_000_000)
        kind = "inclusive_envelope"
    elif otel:
        start, end = _nano(otel.get("start_time_unix_nano")), _nano(otel.get("end_time_unix_nano"))
        duration = _nano(record.get("duration"), 1_000_000_000)
        kind = "inclusive_envelope"
    else:
        start = _nano(record.get("time_start" if tool else "time_created_ms"), 1_000_000)
        end = _nano(record.get("time_end" if tool else "time_completed_ms"), 1_000_000)
        duration = _nano(record.get("duration_ms" if tool else "duration"), 1_000_000 if tool else 1_000_000_000)
        basis = str(facts.get("basis") or "")
        kind = "receipt_envelope" if any(word in basis for word in ("transcript", "persistence", "next_message")) else "inclusive_envelope"
    if start is not None and end is not None:
        if end >= start:
            # Exact bounds define the displayed elapsed envelope, not compute.
            duration = end - start
        else:
            start = end = None
            status = "unavailable"
    if start is None and end is None and duration is None:
        kind = "unknown"
    elif start is not None and end is None and duration is None:
        kind = "instant"
    return {"start_ns": start, "end_ns": end, "duration_ns": duration, "kind": kind,
            "evidence": status if status in _STATES else "unknown", "clock_domain": None,
            "source_refs": _refs(ref, facts.get("source_refs"))}


def _empty_timing(ref: dict[str, Any]) -> ExecutionTiming:
    return {"start_ns": None, "end_ns": None, "duration_ns": None, "kind": "unknown",
            "evidence": "unavailable", "clock_domain": None, "source_refs": [dict(ref)]}


def _recorded_ancestors(identity: str, parents: Mapping[str, Mapping[str, None]]) -> list[str]:
    """Nearest recorded containers first, at most MAX_ANCESTORS; a cycle ends the walk."""
    found: list[str] = []
    seen = {identity}
    frontier = [identity]
    cursor = 0
    while cursor < len(frontier):
        for parent in parents.get(frontier[cursor], ()):
            if parent in seen:
                continue
            if len(found) >= MAX_ANCESTORS:
                return found
            seen.add(parent)
            found.append(parent)
            frontier.append(parent)
        cursor += 1
    return found


def _overlaps(nodes: list[dict[str, Any]], relations: list[dict[str, Any]]) -> dict[str, Any]:
    intervals = []
    for node in nodes:
        timing = node["timing"]
        start, end = timing["start_ns"], timing["end_ns"]
        if (node["participates_in_runtime"] and timing["evidence"] in {"observed", "derived"}
                and type(start) is int and type(end) is int and end > start):
            intervals.append((start, end, node["id"], timing["kind"]))
    intervals.sort()
    # A record overlaps its recorded container (a step its own call, a tool its
    # execution span) by construction, so neither direction is a candidate.
    parents: dict[str, dict[str, None]] = defaultdict(dict)
    for edge in relations:
        source, target = edge["from_node_id"], edge["to_node_id"]
        if edge["kind"] in _HIERARCHY and edge["resolution"] == "resolved" and source and target and source != target:
            parents[target][source] = None
    order = {identity: rank for rank, (_, _, identity, _) in enumerate(intervals)}
    ancestry = {identity: [item for item in _recorded_ancestors(identity, parents) if item in order]
                for identity in order} if parents else {}
    active: dict[str, tuple[int, int, str, str]] = {}
    # Descendants already active when their container's interval starts later.
    early_descendants: dict[str, set[str]] = defaultdict(set)
    heap: list[tuple[int, str]] = []
    pairs: list[dict[str, Any]] = []
    total = excluded = 0
    for start, end, identity, kind in intervals:
        while heap and heap[0][0] <= start:
            _, expired = heapq.heappop(heap)
            active.pop(expired, None)
            for ancestor in ancestry.get(expired, ()):
                waiting = early_descendants.get(ancestor)
                if waiting is not None:
                    waiting.discard(expired)
        nested = early_descendants.pop(identity, set())
        nested.update(ancestor for ancestor in ancestry.get(identity, ()) if ancestor in active)
        total += len(active) - len(nested)
        excluded += len(nested)
        if len(pairs) < MAX_OVERLAPS and len(active) > len(nested):
            for left in active.values():
                if len(pairs) >= MAX_OVERLAPS:
                    break
                if left[2] in nested:
                    continue
                lo, hi = start, min(end, left[1])
                pairs.append({"left_node_id": left[2], "right_node_id": identity,
                              "start_ns": lo, "end_ns": hi, "duration_ns": hi - lo,
                              "left_kind": left[3], "right_kind": kind, "clock_qualified": False})
        active[identity] = start, end, identity, kind
        heapq.heappush(heap, (end, identity))
        for ancestor in ancestry.get(identity, ()):
            if order[ancestor] > order[identity]:
                early_descendants[ancestor].add(identity)
    return {"status": "available" if pairs else "unavailable", "basis": "recorded_timestamp_ranges",
            "clock_comparability": "unknown", "eligible_intervals": len(intervals), "total_pairs": total,
            "excluded_nested_pairs": excluded, "returned_pairs": len(pairs), "truncated": total > len(pairs),
            "pairs": pairs,
            "reason_codes": ["unknown_or_incomparable_clock"] if intervals else ["missing_positioned_execution_time"]}


def build_execution_index(run: Trajectory) -> ExecutionIndex:
    """Index source-backed relationships once, without I/O or graph execution."""
    from .execution_capture import matching_codex_result_fields, validate_execution_evidence

    # Private format metadata is inert in unrelated normalized formats.
    source_count = len(run.steps)
    steps: list[dict[str, Any]] = []
    for original in run.steps[:MAX_NODES]:
        step: dict[str, Any] = dict(original)
        if run.format != "atif":
            step.pop("_atif", None)
        if run.format != "otlp":
            step.pop("_otel", None)
        steps.append(step)
    reference_context = {"steps": steps, "indices": Counter(
        step.get("index") for step in steps if type(step.get("index")) is int
    ) if source_count <= MAX_NODES else Counter()}
    root_sid = next((_text(step.get("session_id")) for step in steps if _text(step.get("session_id"))), "main")
    nodes: list[dict[str, Any]] = []
    node_by_id: dict[str, dict[str, Any]] = {}
    relations: list[dict[str, Any]] = []
    relation_keys: set[tuple[Any, ...]] = set()
    relation_lookup: dict[tuple[Any, ...], dict[str, Any]] = {}
    contexts: list[dict[str, Any]] = []
    context_by_key: dict[tuple[str, ...], dict[str, Any]] = {}
    context_rows: dict[str, list[int]] = defaultdict(list)
    position_context: dict[int, str] = {}
    native_contexts: dict[str, set[str]] = defaultdict(set)
    native_parents: dict[str, set[tuple[str, str]]] = defaultdict(set)
    call_nodes: dict[tuple[int, int], str] = {}
    result_nodes: dict[tuple[int, int], str] = {}
    call_ids: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    sidecars: list[tuple[int, int | None, dict[str, Any]]] = []
    span_sources: dict[tuple[str, str], list[tuple[int, int | None, dict[str, Any]]]] = defaultdict(list)
    span_nodes: dict[tuple[str, str], str] = {}
    issues: Counter[str] = Counter()
    truncated: Counter[str] = Counter()
    if source_count > len(steps):
        truncated["steps"] = source_count - len(steps)
    indexed_steps = 0

    def add_node(node: dict[str, Any]) -> bool:
        if len(nodes) >= MAX_NODES:
            truncated["nodes"] += 1
            return False
        nodes.append(node)
        node_by_id[node["id"]] = node
        return True

    def relation(kind: str, source: str | None, target: str | None, *, target_context: str | None = None,
                 native: str | None = None, resolution: str = "resolved", basis: str,
                 refs: list[dict[str, Any]], action: str | None = None, status: str | None = None) -> None:
        key = ((kind, source, target) if kind == "call_result" else
               (kind, source, target_context or target, native if target_context is None else None)
               if kind == "spawns" else (kind, source, target, target_context, native, action, status))
        if key in relation_keys:
            if kind == "call_result" and action == "call_result":
                existing = relation_lookup[key]
                existing.update(basis=basis, source_refs=refs[:MAX_REFS], action=action, status=status)
            return
        if len(relations) >= MAX_RELATIONS:
            truncated["relations"] += 1
            return
        relation_keys.add(key)
        runtime = all(node_by_id[endpoint]["participates_in_runtime"]
                      for endpoint in (source, target) if endpoint in node_by_id and node_by_id[endpoint]["kind"] != "context")
        relations.append({"id": f"relation:{len(relations)}", "kind": kind, "from_node_id": source,
                          "to_node_id": target, "target_context_id": target_context,
                          "target_native_identity": native, "resolution": resolution, "basis": basis,
                          "source_refs": refs[:MAX_REFS], "blocking_prerequisite": False, "participates_in_runtime": runtime,
                          "action": action, "status": status})
        relation_lookup[key] = relations[-1]

    def capture(value: Any, position: int, tool_index: int | None = None) -> dict[str, Any] | None:
        if value is None:
            return None
        try:
            data = validate_execution_evidence(value)
            if data["producer"] != run.format:
                raise ValueError("Mismatched execution evidence.")
        except (ValueError, TypeError):
            issues["invalid_sidecar"] += 1
            return None
        sidecars.append((position, tool_index, data))
        for name, count in data["truncated"].items():
            truncated["capture_" + name] += count
        for span in data["spans"]:
            span_sources[span["trace_id"], span["span_id"]].append((position, tool_index, span))
        return data

    # Containers distinguish context identity from the first observed operation.
    for position, step in enumerate(steps):
        if len(nodes) >= MAX_NODES:
            truncated["steps"] += len(steps) - position
            break
        key = _context_key(step, position, root_sid)
        context = context_by_key.get(key)
        ref = _reference(reference_context, position)
        if context is None:
            if len(nodes) + 2 > MAX_NODES:
                truncated["steps"] += len(steps) - position
                break
            cid = f"c{len(contexts)}"
            metadata = _mapping(step.get("_atif"))
            context = {"id": cid, "node_id": "context:" + cid, "parent_context_id": None,
                       "identity_status": "resolved" if not any(item.startswith("unknown:") for item in key) else "unresolved",
                       "resolution_basis": "scoped_native_identity" if key[0] != "session" or key[1] != "main" else "loaded_root_context",
                       "source_refs": [ref], "native_scope": {
                           "session_id": _text(step.get("session_id")) or None,
                           "thread_id": _text(step.get("thread_id")) or _text(step.get("agent")) or None,
                           "document_pointer": metadata.get("document_pointer") if isinstance(metadata.get("document_pointer"), str) and len(metadata["document_pointer"]) <= 4096 else None,
                           "trajectory_id": _text(metadata.get("trajectory_id")) or None,
                       }, "recorded_usage": {}, "child_capture_status": "captured"}
            context_by_key[key] = context
            contexts.append(context)
            add_node({"id": context["node_id"], "kind": "context", "context_id": cid,
                      "label": _label(step.get("agent") or step.get("session_id")) or "Recorded context",
                      "source_ref": ref, "source_ref_basis": "context_anchor", "timing": _empty_timing(ref),
                      "participates_in_runtime": False, "operation_status": "not_an_operation", "native_span": None})
        cid = context["id"]
        for value in (step.get("session_id"), step.get("thread_id"), step.get("agent"),
                      (step.get("_atif") or {}).get("trajectory_id") if isinstance(step.get("_atif"), dict) else None):
            native_value = _text(value)
            if native_value:
                native_contexts[native_value].add(cid)
        metadata = _mapping(step.get("_atif"))
        if isinstance(metadata.get("parent_document_pointer"), str):
            native_parents[cid].add(("atif", metadata["parent_document_pointer"]))
        else:
            parent_session = _text(step.get("parent_session_id"))
            parent_agent = _text(step.get("parent_agent_id"))
            if (parent_agent or parent_session and parent_session != _text(step.get("session_id"))
                    or step.get("is_sub_agent") and (parent_session or "parent_agent_id" in step)):
                native_parents[cid].add((parent_session or _text(step.get("session_id")), parent_agent))
        runtime = not is_copied_context(step)
        node_id = f"step:{position}"
        if not add_node({"id": node_id, "kind": "step", "context_id": cid,
                         "label": _label(step.get("role")) or "Recorded step", "source_ref": ref,
                         "source_ref_basis": "exact_step", "timing": _timing(step, ref, format_id=run.format),
                         "participates_in_runtime": runtime, "operation_status": "recorded", "native_span": None}):
            break
        indexed_steps += 1
        position_context[position] = cid
        context_rows[cid].append(position)
        relation("contains", context["node_id"], node_id, basis="recorded_context_membership", refs=[ref])
        capture(step.get("_execution_evidence"), position)
        for ti, call in enumerate(step.get("tool_calls") or []):
            if len(nodes) >= MAX_NODES:
                truncated["tools"] += len(step.get("tool_calls") or []) - ti
                break
            if not isinstance(call, dict):
                continue
            call_ref = _reference(reference_context, position, ti)
            identity = f"call:{position}:{ti}"
            call_nodes[position, ti] = identity
            if _text(call.get("tool_id")):
                call_ids[cid, call["tool_id"]].append((position, ti))
            outcome = get_field_evidence(call, "tool_outcomes", tool=True)["status"]
            status = _text(call.get("status"), 64) if outcome in {"observed", "derived"} else "unknown"
            add_node({"id": identity, "kind": "tool_call", "context_id": cid,
                      "label": _label(call.get("tool_name")) or "Recorded tool", "source_ref": call_ref,
                      "source_ref_basis": "owning_tool", "timing": _timing(call, call_ref, tool=True, format_id=run.format),
                      "participates_in_runtime": runtime, "operation_status": status or "unknown", "native_span": None})
            relation("contains", node_id, identity, basis="normalized_call_membership", refs=[call_ref])
            call_metadata = _mapping(call.get("metadata"))
            capture(call_metadata.get("_execution_evidence"), position, ti)
            output = get_field_evidence(call, "tool_outputs", tool=True)
            result_linked = run.format != "codex" or "tool_outputs" in matching_codex_result_fields(call)
            if output["status"] in {"observed", "derived", "partial"} and result_linked:
                result_id = f"result:{position}:{ti}"
                if add_node({"id": result_id, "kind": "result", "context_id": cid, "label": "Recorded result group",
                             "source_ref": _refs(call_ref, output.get("source_refs"))[0], "source_ref_basis": "owning_tool",
                             "timing": _empty_timing(call_ref), "participates_in_runtime": runtime,
                             "operation_status": "recorded_result", "native_span": None}):
                    result_nodes[position, ti] = result_id
                    relation("call_result", identity, result_id, basis="captured_call_result_association",
                             refs=_refs(call_ref, output.get("source_refs")))
            else:
                issues["missing_result" if output["status"] == "unavailable" else "result_presence_unknown"] += 1

    context_by_id = {context["id"]: context for context in contexts}
    native_roots: dict[str, set[str]] = defaultdict(set)
    child_contexts: set[str] = set()
    for context in contexts:
        for position in context_rows[context["id"]]:
            row = steps[position]
            sid, parent = _text(row.get("session_id")), _text(row.get("parent_session_id"))
            if not (row.get("is_sub_agent") or row.get("parent_agent_id") or parent and parent != sid):
                native_roots[sid].add(context["id"])
            else:
                child_contexts.add(context["id"])
    parent_candidates: dict[tuple[str, str], set[str]] = {}
    for context in contexts:
        cid = context["id"]
        candidates: set[str] = set()
        for left, right in native_parents[cid]:
            if (left, right) in parent_candidates:
                candidates.update(parent_candidates[left, right])
                continue
            matches: set[str] = set()
            if left == "atif":
                parent_entry = context_by_key.get(("atif", right))
                if parent_entry:
                    matches.add(parent_entry["id"])
            elif right:
                matches.update(target for target in native_contexts.get(right, set())
                               if context_by_id[target]["native_scope"]["session_id"] in {left, None})
            else:
                # A nested child's parent thread is itself a child. Agents that
                # share the root's session ID are not that session's context.
                session = context_by_key.get(("session", left))
                matches.update(native_roots.get(left) or ({session["id"]} if session else set()))
            parent_candidates[left, right] = matches
            candidates.update(matches)
        candidates.discard(cid)
        if len(candidates) == 1:
            context["parent_context_id"] = next(iter(candidates))
        elif len(candidates) > 1:
            issues["ambiguous_context_parent"] += 1
        own = [steps[position] for position in context_rows[cid]]
        eligible = [row for row in own if row.get("role") == "assistant" and not is_copied_context(row) and not is_deterministic_step(row)]
        known, cached, missing, cache_missing = [], [], 0, 0
        for row in eligible:
            tokens = row.get("tokens") or {}
            if get_field_evidence(row, "tokens.total")["status"] in {"observed", "derived"} and _number(tokens.get("total")) is not None:
                known.append(tokens["total"])
            else:
                missing += 1
            if get_field_evidence(row, "tokens.cache_read")["status"] in {"observed", "derived"} and _number(tokens.get("cache_read")) is not None:
                cached.append(tokens["cache_read"])
            else:
                cache_missing += 1
        token_sum = sum(known) if known else None
        cached_sum = sum(cached) if cached else None
        if token_sum is not None and _number(token_sum) is None:
            token_sum = None
            issues["usage_aggregate_overflow"] += 1
        if cached_sum is not None and _number(cached_sum) is None:
            cached_sum = None
            issues["usage_aggregate_overflow"] += 1
        context["recorded_usage"] = {"tokens": token_sum, "known_steps": len(known),
                                     "unknown_steps": missing, "cached_input": cached_sum,
                                     "cached_known_steps": len(cached), "cached_unknown_steps": cache_missing,
                                     "copied_steps_excluded": sum(is_copied_context(row) for row in own),
                                     "basis": "own_recorded_rows", "status": "partial" if token_sum is not None and missing else "observed" if token_sum is not None else "unavailable"}
        positions = context_rows[cid]
        for previous, current in zip(positions, positions[1:], strict=False):
            relation("source_order", f"step:{previous}", f"step:{current}",
                     basis="loaded_context_row_order", refs=[_reference(reference_context, current)])

    # Exact message ancestry is not a completion prerequisite. A converter can
    # stamp _parent_step_id when the parent record is not a step ("" when its
    # recorded chain reaches a root first); the native parent stays the identity.
    message_ids: dict[tuple[str, str], set[int]] = defaultdict(set)
    for position, cid in position_context.items():
        for id_field in ("id", "message_id"):
            value = _text(steps[position].get(id_field))
            if value:
                message_ids[cid, value].add(position)
    for position, cid in position_context.items():
        parent = _text(steps[position].get("parent_id"))
        nearest = steps[position].get("_parent_step_id")
        if not parent or nearest == "" or isinstance(steps[position].get("_otel"), dict):
            continue
        lookup = nearest if isinstance(nearest, str) else parent
        owners = set(message_ids.get((cid, lookup), set()))
        if not owners and context_by_id[cid]["parent_context_id"]:
            owners.update(message_ids.get((context_by_id[cid]["parent_context_id"], lookup), set()))
        owners.discard(position)
        resolution = "resolved" if len(owners) == 1 else "ambiguous" if owners else "missing"
        target = f"step:{next(iter(owners))}" if len(owners) == 1 else None
        relation("message_parent", target, f"step:{position}", native=parent, resolution=resolution,
                 basis="nearest_recorded_step_ancestor" if isinstance(nearest, str) else "scoped_native_message_parent",
                 refs=[_reference(reference_context, position)])

    unparented_targets: dict[str, set[str]] = defaultdict(set)
    child_targets: dict[tuple[str, str], set[str]] = defaultdict(set)
    for identity, candidates in native_contexts.items():
        for candidate in candidates:
            parent = context_by_id[candidate]["parent_context_id"]
            if parent is None:
                unparented_targets[identity].add(candidate)
            else:
                child_targets[parent, identity].add(candidate)

    # Codex multi-agent v2 addresses threads by agent path (AgentPath.resolve
    # at the revision pinned in formats/codex.py): "/root" is the root thread,
    # which records no path of its own, and a name without a leading "/"
    # descends from the caller's path. Spawn targets are resolved above.
    agent_paths: dict[str, str] = {}
    if run.format == "codex":
        for context in contexts:
            path = context["native_scope"]["thread_id"]
            if isinstance(path, str) and path.startswith("/"):
                agent_paths[context["id"]] = path
        roots = [context["id"] for context in contexts
                 if context["parent_context_id"] is None and context["id"] not in child_contexts]
        if len(roots) == 1 and not native_contexts.get("/root"):
            agent_paths[roots[0]] = "/root"
            native_contexts["/root"].add(roots[0])

    def target_agent(identity: str, caller: str, *, spawn: bool = False) -> tuple[str | None, str]:
        if not spawn:
            candidates = set(native_contexts.get(identity, set()))
            if caller in agent_paths and not identity.startswith("/"):
                # A thread ID and a relative name naming different threads stay ambiguous.
                candidates.update(native_contexts.get(agent_paths[caller] + "/" + identity, set()))
            return (next(iter(candidates)), "resolved") if len(candidates) == 1 else (None, "ambiguous" if candidates else "missing")
        found = set()
        for group in (unparented_targets.get(identity, set()), child_targets.get((caller, identity), set())):
            for candidate in group:
                if candidate != caller:
                    found.add(candidate)
                if len(found) > 1:
                    return None, "ambiguous"
        return (next(iter(found)), "resolved") if found else (None, "missing")

    # Known metadata must identify a child; a tool's name alone creates no edge.
    atif_targets: dict[tuple[str, str], set[str]] = defaultdict(set)
    if run.format == "atif":
        for context in contexts:
            identity = context["native_scope"]["trajectory_id"]
            if identity:
                for profile, parent in native_parents[context["id"]]:
                    if profile == "atif":
                        atif_targets[parent, identity].add(context["id"])
    for (position, ti), call_id in call_nodes.items():
        call = steps[position]["tool_calls"][ti]
        if run.format == "atif":
            caller = context_by_id[position_context[position]]
            pointer = caller["native_scope"]["document_pointer"]
            if isinstance(pointer, str):
                for child, child_refs in atif_named_child_references(steps[position], call).items():
                    candidates = atif_targets.get((pointer, child), set())
                    target = next(iter(candidates)) if len(candidates) == 1 else None
                    resolution = ("resolved" if target else "ambiguous" if candidates
                                  else "unresolved" if indexed_steps < source_count else "missing")
                    relation("spawns", call_id, context_by_id[target]["node_id"] if target else None,
                             target_context=target, native=child, resolution=resolution,
                             basis="scoped_native_launch_call_reference",
                             refs=_refs(_reference(reference_context, position, ti), child_refs),
                             action="spawn_agent", status="acknowledged")
        name = _text(call.get("tool_name"))
        if name.rsplit(".", 1)[-1] not in SPAWN_TOOL_NAMES or run.format == "codex":
            continue
        metadata = _mapping(call.get("metadata"))
        if native_subagent_resume_requested(metadata):
            continue
        native = spawned_child_session_id(metadata, caller_session_id=_text(steps[position].get("session_id"))) or _text(metadata.get("agentId"))
        if not native:
            continue
        target, resolution = target_agent(native, position_context[position], spawn=True)
        relation("spawns", call_id, context_by_id[target]["node_id"] if target else None,
                 target_context=target, native=native, resolution=resolution,
                 basis="explicit_native_child_identifier", refs=[_reference(reference_context, position, ti)], action="spawn_agent", status="acknowledged")

    # OTLP exports saved before child rows carried _spawn_call_id keep the
    # converter's span-ancestry launch call only in its sub-agent list.
    recorded_launches: dict[str, set[str]] = defaultdict(set)
    sub_agents = run.raw.get("_otlp_sub_agents") if run.format == "otlp" else None
    for child in sub_agents if isinstance(sub_agents, list) else ():
        if isinstance(child, dict) and _text(child.get("agent_id")) and _text(child.get("spawned_by")):
            recorded_launches[child["agent_id"]].add(child["spawned_by"])

    # Embedded ATIF/other retained launch-call references have explicit scope.
    for context in contexts:
        cid = context["id"]
        launches = set()
        launch_refs = []
        for position in context_rows[cid]:
            step = steps[position]
            native_call = _text(step.get("_spawn_call_id"))
            native_calls = {native_call} if native_call else recorded_launches.get(_text(step.get("agent")), set())
            if not native_calls:
                continue
            metadata = _mapping(step.get("_atif"))
            parent_pointer = metadata.get("launch_parent_document_pointer", metadata.get("parent_document_pointer"))
            parent_context = context_by_key.get(("atif", parent_pointer)) if isinstance(parent_pointer, str) else None
            parent_cid = parent_context["id"] if parent_context else context["parent_context_id"]
            if not parent_cid:
                continue
            # Claude child parent IDs are in-thread message ancestry. OTLP
            # parent IDs name spans. Neither is the row that launched the
            # child; the explicitly recorded call ID is scoped to its parent.
            owner_id = metadata.get("launch_parent_step_id") or (
                None if run.format == "claude_code" or isinstance(step.get("_otel"), dict) else step.get("parent_id"))
            for native_call in sorted(native_calls):
                for owner_pos, owner_ti in call_ids.get((parent_cid, native_call), []):
                    if owner_id and owner_id not in {steps[owner_pos].get("id"), steps[owner_pos].get("message_id")}:
                        continue
                    launches.add((owner_pos, owner_ti))
                    launch_refs.append(_reference(reference_context, position))
        if launches:
            resolution = "resolved" if len(launches) == 1 else "ambiguous"
            for owner_pos, owner_ti in sorted(launches):
                relation("spawns", call_nodes[owner_pos, owner_ti], context["node_id"] if resolution == "resolved" else None,
                         target_context=cid, resolution=resolution, basis="scoped_native_launch_call_reference",
                         refs=[_reference(reference_context, owner_pos, owner_ti), *launch_refs[:1]], action="spawn_agent", status="acknowledged")

    # Only validated summaries owned by the same normalized row/tool can
    # establish native-span aliases. Wrapper messages are not extra work.
    alias_candidates: dict[tuple[str, str], list[str]] = defaultdict(list)
    for node in nodes:
        if run.format != "otlp" or node["kind"] not in {"step", "tool_call"}:
            continue
        ref = node["source_ref"]
        position, tool_slot = ref["step_position"], ref.get("tool_call_index")
        record = steps[position]["tool_calls"][tool_slot] if type(tool_slot) is int else steps[position]
        owner = _mapping(record.get("metadata")) if type(tool_slot) is int else record
        otel = _mapping(owner.get("_otel"))
        native_key = _text(otel.get("trace_id")), _text(otel.get("span_id"))
        if all(native_key) and any(pos == position and slot == tool_slot for pos, slot, _ in span_sources.get(native_key, [])):
            alias_candidates[native_key].append(node["id"])
    for native_key, alias_ids in alias_candidates.items():
        if len(alias_ids) == 1:
            span_nodes[native_key] = alias_ids[0]
            node_by_id[alias_ids[0]]["native_span"] = {"trace_id": native_key[0], "span_id": native_key[1]}
        else:
            issues["ambiguous_span_owner"] += 1
    for position in position_context:
        metadata = _mapping(steps[position].get("_otel"))
        if metadata.get("kind") != "tool":
            continue
        key_for_wrapper = _text(metadata.get("trace_id")), _text(metadata.get("span_id"))
        actual = span_nodes.get(key_for_wrapper)
        if actual and node_by_id[actual]["kind"] == "tool_call" and node_by_id[actual]["source_ref"]["step_position"] == position:
            node_by_id[f"step:{position}"]["timing"] = _empty_timing(_reference(reference_context, position))
    span_records: dict[tuple[str, str], dict[str, Any]] = {}
    for key, sources in span_sources.items():
        position, span_tool_index, span = sources[0]
        distinct = {json.dumps({
            "parent": item[2]["parent_span_id"], "kind": item[2]["span_kind"], "links": item[2]["links"],
            "timing": {name: value for name, value in item[2]["timing"].items() if name != "source_refs"},
        }, sort_keys=True) for item in sources}
        conflict = any(item[2]["conflicting_identity"] for item in sources) or len(distinct) > 1
        if conflict:
            issues["conflicting_span_identity"] += 1
        for field in ("dropped_links_count", "dropped_events_count", "dropped_attributes_count"):
            issues[field] += max(item[2][field] for item in sources)
        span_records[key] = span
        ref = _reference(reference_context, position, span_tool_index)
        timing = copy.deepcopy(span["timing"])
        timing["source_refs"] = _refs(ref, timing.get("source_refs"))
        if conflict:
            timing["evidence"] = "partial"
        existing = span_nodes.get(key)
        if existing:
            node_by_id[existing]["timing"] = timing
        else:
            identity = f"span:{len(span_nodes)}"
            if add_node({"id": identity, "kind": "span", "context_id": None,
                         "label": "Recorded " + span["span_kind"], "source_ref": _refs(ref, span["source_refs"])[0],
                         "source_ref_basis": "portable_storage_anchor", "timing": timing,
                         "participates_in_runtime": not is_copied_context(steps[position]),
                         "operation_status": "recorded", "native_span": {"trace_id": key[0], "span_id": key[1]}}):
                span_nodes[key] = identity
    for key, span in span_records.items():
        span_identity = span_nodes.get(key)
        if span_identity is None:
            continue
        node = node_by_id[span_identity]
        parent_key = key[0], span["parent_span_id"]
        parent_node = span_nodes.get(parent_key)
        if parent_node:
            kind = {"execution": "contains_execution", "permission_wait": "contains_permission_wait"}.get(span["span_kind"], "span_parent")
            relation(kind, parent_node, span_identity, native=span["parent_span_id"],
                     basis="recorded_span_parent", refs=node["timing"]["source_refs"])
        elif span["parent_span_id"]:
            relation("span_parent", None, span_identity, native=span["parent_span_id"], resolution="external",
                     basis="recorded_span_parent", refs=node["timing"]["source_refs"])
        for link in span["links"]:
            target = span_nodes.get((link["trace_id"], link["span_id"]))
            relation("span_link", span_identity, target, native=link["trace_id"] + ":" + link["span_id"],
                     resolution="resolved" if target else "external", basis="recorded_span_link",
                     refs=node["timing"]["source_refs"])
    # Cache exhausted/cyclic chains as well as successful ownership lookups.
    span_context: dict[tuple[str, str], str | None] = {}
    for key in span_nodes:
        trail: list[tuple[str, str]] = []
        seen: set[tuple[str, str]] = set()
        span_cursor = key
        span_cid: str | None = None
        cycle = False
        while span_cursor in span_nodes:
            if span_cursor in seen:
                cycle = True
                break
            if span_cursor in span_context:
                span_cid = span_context[span_cursor]
                break
            seen.add(span_cursor)
            candidate_node = node_by_id[span_nodes[span_cursor]]
            if candidate_node["context_id"] is not None:
                span_cid = candidate_node["context_id"]
                break
            trail.append(span_cursor)
            source = span_records.get(span_cursor)
            if source is None:
                break
            span_cursor = span_cursor[0], source["parent_span_id"]
        if cycle:
            issues["span_parent_cycle"] += 1
        for visited in trail:
            span_context[visited] = span_cid
            if span_cid is not None:
                node_by_id[span_nodes[visited]]["context_id"] = span_cid

    for position, side_tool_index, data in sidecars:
        owner_id = call_nodes.get((position, side_tool_index)) if side_tool_index is not None else f"step:{position}"
        if owner_id is None:
            continue
        ref = _reference(reference_context, position, side_tool_index)
        for fact in data["relations"]:
            kind, target = fact["kind"], fact["target"]
            refs = _refs(ref, fact["source_refs"])
            if kind == "call_result":
                result = result_nodes.get((position, side_tool_index)) if side_tool_index is not None else None
                if result:
                    relation(kind, owner_id, result, basis=fact["basis"], refs=refs,
                             action=fact["action"], status=fact["status"])
                continue
            if target and target["kind"] == "agent":
                resolved_cid, resolution = target_agent(target["id"], position_context[position], spawn=kind == "spawns")
                relation(kind, owner_id, context_by_id[resolved_cid]["node_id"] if resolved_cid else None, target_context=resolved_cid,
                         native=target["id"], resolution=resolution, basis=fact["basis"], refs=refs,
                         action=fact["action"], status=fact["status"])
            elif target and target["kind"] == "span":
                target_node = span_nodes.get((target["trace_id"], target["span_id"]))
                relation(kind, owner_id, target_node, native=target["trace_id"] + ":" + target["span_id"],
                         resolution="resolved" if target_node else "external", basis=fact["basis"], refs=refs,
                         action=fact["action"], status=fact["status"])
            elif target is None:
                relation(kind, owner_id, None, resolution="resolved", basis=fact["basis"], refs=refs,
                         action=fact["action"], status=fact["status"])

    # A child with several recorded launch owners stays ambiguous throughout.
    launch_owners: dict[str, set[str]] = defaultdict(set)
    for edge in relations:
        if edge["kind"] == "spawns" and edge["participates_in_runtime"] and edge["target_context_id"] and edge["from_node_id"]:
            launch_owners[edge["target_context_id"]].add(edge["from_node_id"])
    for edge in relations:
        if edge["kind"] == "spawns" and edge["participates_in_runtime"] and len(launch_owners.get(edge["target_context_id"], set())) > 1:
            edge["resolution"] = "ambiguous"
            edge["to_node_id"] = None
    if run.format == "opencode":
        def opencode_receipt(owner: dict[str, Any], *, resume: bool = False) -> tuple[str, dict, dict] | None:
            source = owner["source_ref"]
            if (owner["kind"] != "tool_call" or not owner["participates_in_runtime"]
                    or not source.get("call_id") or not source.get("session_id")):
                return None
            call = steps[source["step_position"]]["tool_calls"][source["tool_call_index"]]
            child = foreground_subagent_target(call, resume=resume)
            if not child or sum(not is_copied_context(steps[position])
                                for position, _ in call_ids[owner["context_id"], source["call_id"]]) != 1:
                return None
            refs = _opencode_native_join_refs(call, source)
            return (child, *refs) if refs is not None else None

        verified_launches: dict[tuple[str, str], tuple[dict, dict, dict, int | None]] = {}
        live_launches = [edge for edge in relations if edge["kind"] == "spawns" and edge["resolution"] == "resolved"
                         and edge["target_context_id"] and edge["from_node_id"] and edge["participates_in_runtime"]]
        for launch in live_launches:
            owner = node_by_id[launch["from_node_id"]]
            child_id = launch["target_native_identity"]
            target = context_by_id[launch["target_context_id"]]
            observed = opencode_receipt(owner)
            if (observed is None or observed[0] != child_id or target["parent_context_id"] != owner["context_id"]):
                continue
            _, request_ref, receipt_ref = observed
            child_ref = _opencode_native_parent_ref(reference_context, context_rows[target["id"]],
                                                     parent=request_ref["session_id"], child=child_id)
            if child_ref is None:
                continue
            verified_launches[owner["context_id"], child_id] = target, child_ref, receipt_ref, owner["timing"]["end_ns"]
            relation("waits_for", owner["id"], target["node_id"], target_context=target["id"], native=child_id,
                     basis=FOREGROUND_SUBAGENT_JOIN, refs=[request_ref, child_ref], action="subagent", status="requested")
            relation("completion_observed", owner["id"], target["node_id"], target_context=target["id"], native=child_id,
                     basis=FOREGROUND_SUBAGENT_JOIN, refs=[request_ref, receipt_ref], action="subagent", status="completed")

        # A follow-up receipt establishes a new parent observation only. The
        # original launch owns the child lane, which may span several turns.
        for call_node in call_nodes.values() if verified_launches else ():
            owner = node_by_id[call_node]
            observed = opencode_receipt(owner, resume=True)
            if observed is None:
                continue
            child_id, request_ref, receipt_ref = observed
            prior = verified_launches.get((owner["context_id"], child_id))
            if prior is None:
                continue
            target, child_ref, launch_ref, launch_end = prior
            call_start = owner["timing"]["start_ns"]
            if (launch_ref["session_id"] != request_ref["session_id"]
                    or launch_ref["step_position"] >= request_ref["step_position"]
                    or launch_ref["raw_index"] >= request_ref["raw_index"]
                    or (launch_end is not None and call_start is not None and launch_end > call_start)):
                continue
            relation("waits_for", call_node, target["node_id"], target_context=target["id"], native=child_id,
                     basis=FOREGROUND_SUBAGENT_RESUME, refs=[request_ref, child_ref, launch_ref],
                     action="subagent", status="requested")
            relation("completion_observed", call_node, target["node_id"], target_context=target["id"], native=child_id,
                     basis=FOREGROUND_SUBAGENT_RESUME, refs=[request_ref, receipt_ref, launch_ref],
                     action="subagent", status="completed")

    launches_by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    completions_by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for edge in relations:
        target_context = edge["target_context_id"]
        if target_context and edge["kind"] == "spawns" and edge["participates_in_runtime"]:
            launches_by_context[target_context].append(edge)
        if target_context and edge["kind"] == "completion_observed" and edge["participates_in_runtime"]:
            completions_by_context[target_context].append({"relation_id": edge["id"], "status": edge["status"],
                                                          "source_refs": edge["source_refs"]})
    branches = []
    for context in contexts:
        cid = context["id"]
        branch_launches = launches_by_context[cid]
        first = steps[context_rows[cid][0]]
        if not branch_launches and (not any(not is_copied_context(steps[pos]) for pos in context_rows[cid])
                                    or not (first.get("is_sub_agent") or native_parents[cid])):
            continue
        resolved = [edge for edge in branch_launches if edge["resolution"] == "resolved"]
        resolution = "resolved" if len({edge["from_node_id"] for edge in resolved}) == 1 else "ambiguous" if branch_launches else "missing"
        branches.append({"context_id": cid, "target_native_identity": None,
                         "launch_ref": resolved[0]["source_refs"][0] if resolution == "resolved" else None,
                         "launch_resolution": resolution, "child_capture_status": "captured",
                         "completion_observations": completions_by_context[cid][:MAX_REFS],
                         "missing_or_ambiguous_refs": sum(edge["resolution"] != "resolved" for edge in branch_launches),
                         "own_recorded_usage": context["recorded_usage"]})
    for edge in relations:
        if edge["kind"] == "spawns" and edge["participates_in_runtime"] and edge["resolution"] in {
            "missing", "ambiguous", "unresolved",
        } and edge["target_context_id"] is None:
            branches.append({"context_id": None, "target_native_identity": edge["target_native_identity"],
                             "launch_ref": edge["source_refs"][0] if edge["source_refs"] else None,
                             "launch_resolution": edge["resolution"], "child_capture_status": edge["resolution"],
                             "completion_observations": [], "missing_or_ambiguous_refs": 1, "own_recorded_usage": None})
    for edge in relations:
        if edge["resolution"] != "resolved":
            issues[edge["resolution"] + "_" + edge["kind"]] += 1
    for branch in branches:
        if branch["launch_resolution"] != "resolved":
            issues[branch["launch_resolution"] + "_branch_launch"] += 1
    index_complete = not any(truncated.values())
    timing_counts = Counter(node["timing"]["kind"] for node in nodes if node["kind"] != "context")
    evidence_counts = Counter(node["timing"]["evidence"] for node in nodes if node["kind"] != "context")
    reasons = ["no_supported_blocking_dependency_profile", "unknown_or_incomparable_clock"]
    operational = []
    for node in nodes:
        if not node["participates_in_runtime"]:
            continue
        if node["kind"] == "tool_call" or node["kind"] == "span" and node["label"] != "Recorded context":
            operational.append(node)
        elif node["kind"] == "step":
            row = steps[node["source_ref"]["step_position"]]
            otel_kind = _mapping(row.get("_otel")).get("kind")
            if row.get("role") == "assistant" and not is_deterministic_step(row) and otel_kind in {None, "model_request"}:
                operational.append(node)
    if any(node["timing"]["start_ns"] is None or node["timing"]["end_ns"] is None for node in operational):
        reasons.append("missing_positioned_execution_time")
    for state in ("estimated", "partial"):
        if any(node["timing"]["evidence"] == state for node in operational):
            reasons.append(state + "_timing")
    if operational and all(node["timing"]["kind"] in {"inclusive_envelope", "receipt_envelope"} for node in operational):
        reasons.append("inclusive_envelope_only")
    if any(branch["child_capture_status"] == "missing" for branch in branches):
        reasons.append("missing_child_capture")
    if any(branch["launch_resolution"] == "ambiguous" for branch in branches):
        reasons.append("ambiguous_dependency_target")
    if issues["conflicting_span_identity"]:
        reasons.append("conflicting_span_identity")
    if any(issues[name] for name in ("dropped_links_count", "dropped_events_count", "invalid_sidecar")):
        reasons.append("incomplete_relation_capture")
    if not index_complete:
        reasons.append("scope_truncated")
    overlaps = _overlaps(nodes, relations)
    coverage = {"identity": dict(Counter(context["identity_status"] for context in contexts)),
                "relations": dict(Counter(edge["kind"] for edge in relations)),
                "relation_resolution": dict(Counter(edge["resolution"] for edge in relations)),
                "timing": dict(timing_counts), "timing_evidence": dict(evidence_counts),
                "clock_domains": {"qualified": 0, "unknown": sum(node["timing"]["start_ns"] is not None for node in nodes)},
                "incomplete_reasons": [{"code": name, "count": count} for name, count in sorted(issues.items()) if count],
                "truncated": dict(sorted(truncated.items()))}
    findings = [{"code": name, "severity": "warning", "node_ids": [], "source_refs": [], "count": count}
                for name, count in sorted(issues.items()) if count][:50]
    if overlaps["total_pairs"]:
        findings.append({"code": "overlapping_recorded_timestamp_ranges", "severity": "info", "node_ids": [],
                         "source_refs": [], "count": overlaps["total_pairs"]})
    # A hard boundary may leave a container without its first operation.
    empty_contexts = {context["id"] for context in contexts if not context_rows[context["id"]]}
    if empty_contexts:
        contexts = [context for context in contexts if context["id"] not in empty_contexts]
        nodes = [node for node in nodes if node["context_id"] not in empty_contexts]
    return ExecutionIndex(
        owner_ref=weakref_ref(run), scope=_freeze({"total_steps": source_count, "indexed_steps": indexed_steps, "index_complete": index_complete,
                       "total_contexts": len(contexts), "total_nodes": len(nodes), "total_relations": len(relations),
                       "copied_context_rows": sum(is_copied_context(step) for step in steps[:indexed_steps]),
                       "runtime_rows": sum(not is_copied_context(step) for step in steps[:indexed_steps]), "capture_complete": None}),
        contexts=_freeze(contexts), nodes=_freeze(nodes), relations=_freeze(relations), branches=_freeze(branches),
        coverage=_freeze(coverage), recorded_timestamp_overlaps=_freeze(overlaps),
        parallel_intervals=_freeze({"status": "unavailable", "clock_domains": [], "pairs": [],
                                   "reason_codes": ["unknown_or_incomparable_clock"]}),
        critical_path=_freeze({"status": "unavailable", "duration_ns": None, "node_ids": [], "qualified_scope": None,
                               "reason_codes": list(dict.fromkeys(reasons)), "capture_complete": None}), findings=_freeze(findings),
    )


def build_execution_evidence(
    run: Trajectory, *, focus_position: int | None = None, offset: int = 0,
    limit: int = 200, index: ExecutionIndex | None = None,
) -> ExecutionEvidence:
    """A bounded public graph projection with full-index coverage and eligibility.

    Source positions refer to the complete loaded run. Windowing never changes
    the underlying relationship resolution or makes a critical path complete.
    Returned structures can be edited by a caller without changing the cache.
    """
    if type(offset) is not int or offset < 0:
        raise ExecutionEvidenceError("invalid_offset")
    if type(limit) is not int or not 1 <= limit <= MAX_WINDOW:
        raise ExecutionEvidenceError("invalid_limit")
    if focus_position is not None and (type(focus_position) is not int or not 0 <= focus_position < len(run.steps)):
        raise ExecutionEvidenceError("invalid_focus_position")
    selected_index = index if index is not None else build_execution_index(run)
    if not isinstance(selected_index, ExecutionIndex) or selected_index.owner_ref() is not run:
        raise ExecutionEvidenceError("mismatched_index")
    total = len(selected_index.nodes)
    focus_found = True
    if focus_position is not None:
        hits = [ordinal for ordinal, node in enumerate(selected_index.nodes)
                if node["source_ref"]["step_position"] == focus_position and node["kind"] == "step"]
        focus_found = bool(hits)
        offset = max(0, min(hits[0] - limit // 2, max(0, total - limit))) if hits else total
    start = min(offset, total)
    selected = list(selected_index.nodes[start:start + limit]) if focus_found else []
    ids = {node["id"] for node in selected}
    noncontainers = {node["id"] for node in selected if node["kind"] != "context"}
    relevant = [edge for edge in selected_index.relations
                if edge["from_node_id"] in noncontainers or edge["to_node_id"] in noncontainers
                or edge["from_node_id"] in ids and edge["to_node_id"] in ids]
    visible_edges = relevant[:MAX_WINDOW_RELATIONS]
    cid = {node["context_id"] for node in selected if node["context_id"] is not None}
    cid.update(edge["target_context_id"] for edge in visible_edges if edge["target_context_id"] is not None)
    contexts = [context for context in selected_index.contexts if context["id"] in cid][:MAX_WINDOW]
    visible_positions = {node["source_ref"]["step_position"] for node in selected}
    branches = [branch for branch in selected_index.branches
                if branch["context_id"] in cid or branch["launch_ref"] is not None
                and branch["launch_ref"]["step_position"] in visible_positions][:MAX_WINDOW]
    edges = _plain(tuple(visible_edges))
    for edge in edges:
        edge["from_in_window"] = edge["from_node_id"] in ids
        edge["to_in_window"] = edge["to_node_id"] in ids
    return {
        "schema_version": 1, "identity_scope": "loaded_snapshot", "scope": _plain(selected_index.scope),
        "window": {"offset": start, "limit": limit, "returned_nodes": len(selected), "returned_relations": len(edges),
                   "has_more": start + len(selected) < total, "focus_position": focus_position,
                   "focus_available": focus_found, "omitted_relation_count": len(relevant) - len(edges)},
        "contexts": _plain(tuple(contexts)), "nodes": _plain(tuple(selected)), "relations": edges,
        "branches": _plain(tuple(branches)), "coverage": _plain(selected_index.coverage),
        "recorded_timestamp_overlaps": _plain(selected_index.recorded_timestamp_overlaps),
        "parallel_intervals": _plain(selected_index.parallel_intervals), "critical_path": _plain(selected_index.critical_path),
        "findings": _plain(selected_index.findings),
    }
