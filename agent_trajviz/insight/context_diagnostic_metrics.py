"""Request-bound recorded occupancy and compatible cache counters.

The prompt inspector supplies the qualified occupancy observation. A saved
client request's response position alone never binds its body to usage. This
helper reads loaded mappings only and does not estimate missing measurements.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

from .native_evidence import get_field_evidence
from .prompt_construction import _identity, _observed_prompt, _token_count

if TYPE_CHECKING:
    from ..api import Trajectory

_KNOWN = {"observed", "derived"}
_REQUIRED = ("input", "output", "cache_read", "cache_write", "total")
_BILLING_BASIS = "validated_recorded_input_and_cache_counts"
_ATIF_BASIS = "recorded_atif_single_call_input"
_CONTEXT_BASIS = "recorded_context_occupancy"
_PEAK_BASIS = "recorded_largest_request_in_step"
_SINGLE_RESPONSE_FORMATS = {"opencode", "claude_code", "pi", "otlp"}


class ContextObservation(TypedDict):
    step_position: int
    prompt_tokens: int
    prompt_basis: str
    cache_read: int | None
    fresh_input: int | None
    cache_read_share: float | None
    cache_basis: str | None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any) -> list[Mapping[str, Any]]:
    return [row for row in value if isinstance(row, Mapping)] if isinstance(value, (list, tuple)) else []


def _unique(rows: list[Mapping[str, Any]]) -> dict[str, Mapping[str, Any]]:
    counts = Counter(row.get("id") for row in rows if isinstance(row.get("id"), str))
    return {row["id"]: row for row in rows if isinstance(row.get("id"), str) and counts[row["id"]] == 1}


def _position(row: Mapping[str, Any], catalog: Mapping[str, Any], indices: dict[int, list[int]],
              total: int) -> int | None:
    explicit: set[int] = set()
    for owner in (row, catalog):
        for key in ("step_position", "_position"):
            if key not in owner:
                continue
            value = owner[key]
            if type(value) is not int or not 0 <= value < total:
                return None
            explicit.add(value)
    index = row.get("step_index")
    if index is not None:
        if type(index) is not int or len(indices.get(index, ())) != 1:
            return None
        explicit.add(indices[index][0])
    return next(iter(explicit)) if len(explicit) == 1 else None


def _known(step: Mapping[str, Any], field: str) -> bool:
    return get_field_evidence(dict(step), field)["status"] in _KNOWN


def _matching_row(step: Mapping[str, Any], row: Mapping[str, Any]) -> bool:
    if step.get("role") != "assistant" or step.get("is_compaction_checkpoint") or step.get("message_type") == "compaction":
        return False
    for row_key, step_key in (("session_id", "session_id"), ("agent_id", "agent")):
        if row.get(row_key) and row[row_key] != step.get(step_key):
            return False
    branch = row.get("branch_id")
    return not (branch and step.get("branch_id") and branch != step["branch_id"])


def _occupancy(run: Trajectory, step: Mapping[str, Any], row: Mapping[str, Any],
               catalog: Mapping[str, Any]) -> tuple[int, str] | None:
    if row.get("scope") == "recorded_request" and (
        row.get("capture_basis") == "recorded_client_json" or catalog.get("capture_basis") == "recorded_client_json"
    ):
        return None
    value = _token_count(row.get("observed_prompt_tokens"))
    basis = row.get("observed_prompt_basis")
    if value is None or not isinstance(basis, str) or basis not in {_BILLING_BASIS, _ATIF_BASIS, _CONTEXT_BASIS, _PEAK_BASIS}:
        return None
    tokens = _mapping(step.get("tokens"))
    atif = _mapping(step.get("_atif")) if run.format == "atif" else {}
    if atif and (atif.get("is_copied_context") is True or atif.get("llm_call_count") == 0):
        return None
    if run.format == "otlp" and _mapping(step.get("_otel")).get("kind") != "model_request":
        return None
    if basis == _ATIF_BASIS:
        count = atif.get("llm_call_count")
        if (type(count) is not int or count != 1 or run.tokens_estimated
                or not _known(step, "tokens.input") or _token_count(tokens.get("input")) != value):
            return None
    elif basis in {_CONTEXT_BASIS, _PEAK_BASIS}:
        key = "context_window" if basis == _CONTEXT_BASIS else "prompt_peak"
        if not _known(step, "context") or _token_count(tokens.get(key)) != value:
            return None
    elif run.tokens_estimated or not all(_known(step, "tokens." + field) for field in _REQUIRED):
        return None
    # Evolution's observation must still describe this exact canonical row.
    observed, observed_basis = _observed_prompt(dict(step))
    return (value, str(basis)) if (observed, observed_basis) == (value, basis) else None


def _cache(run: Trajectory, step: Mapping[str, Any], prompt: int, basis: str,
           anchor_count: int) -> tuple[int | None, int | None, float | None, str | None]:
    tokens = _mapping(step.get("tokens"))
    cached = _token_count(tokens.get("cache_read"))
    if (run.tokens_estimated or anchor_count != 1 or cached is None or cached > prompt
            or step.get("_cache_read_observed") is False or not _known(step, "tokens.cache_read")):
        return None, None, None, None
    if basis == _ATIF_BASIS:
        # The ATIF single-call input explicitly includes its cached subset.
        pass
    elif basis == _BILLING_BASIS and run.format in _SINGLE_RESPONSE_FORMATS:
        # A maximum or separate window measurement is not a per-response
        # billing decomposition, even if the two happen to be numerically equal.
        if tokens.get("prompt_peak") is not None or not all(_known(step, "tokens." + field) for field in _REQUIRED):
            return None, None, None, None
    else:
        return None, None, None, None
    return cached, prompt - cached, cached / prompt if prompt else None, basis


def _canonical_context(run: Trajectory, position: int) -> tuple[Any, ...]:
    step = run.steps[position]
    if run.format == "atif":
        native = _mapping(step.get("_atif"))
        pointer = native.get("document_pointer")
        if isinstance(pointer, str):
            return "atif", pointer
    if run.format == "otlp":
        native = _mapping(step.get("_otel"))
        trace = native.get("trace_id")
        if isinstance(trace, str) and trace:
            return "otlp", trace, step.get("session_id"), step.get("thread_id")
    return tuple(_identity(dict(step), position))


def recorded_context_metrics(run: Trajectory, prompt_data: Mapping[str, Any]) -> dict[str, Any]:
    """Observe selected/exact predecessor occupancy without assigning hidden usage.

    ``fresh_input`` is the non-cache-read prompt portion, including any cache
    writes. A zero-sized prompt has no cache share because 0/0 is undefined.
    Context/model changes and absent predecessors make deltas unavailable.
    """
    empty = {"selected": None, "previous": None, "comparable": False, "prompt_delta": None, "cache_read_delta": None}
    selected = _mapping(prompt_data.get("selected_request"))
    evolution = _unique(_rows(prompt_data.get("evolution")))
    catalog = _unique(_rows(prompt_data.get("requests")))
    identifier = selected.get("id")
    if not isinstance(identifier, str) or identifier not in evolution:
        return empty
    indices: dict[int, list[int]] = {}
    for position, step in enumerate(run.steps):
        index = step.get("index")
        if type(index) is int:
            indices.setdefault(index, []).append(position)
    positions = {key: _position(row, catalog.get(key, {}), indices, len(run.steps)) for key, row in evolution.items()}
    # A saved response may anchor several requests/retries. One row's counters
    # cannot be copied onto every request sharing that position.
    anchors = Counter(position for position in positions.values() if position is not None)

    def observe(key: str) -> ContextObservation | None:
        row, position = evolution[key], positions[key]
        owner = catalog.get(key, {})
        if position is None or anchors[position] != 1 or not _matching_row(run.steps[position], row):
            return None
        step = dict(run.steps[position])
        # Metadata from another adapter can be retained as inert extension
        # data; it cannot supply that adapter's measurement semantics.
        for key, format_id in (("_otel", "otlp"), ("_atif", "atif")):
            if run.format != format_id:
                step.pop(key, None)
        occupancy = _occupancy(run, step, row, owner)
        if occupancy is None:
            return None
        prompt, basis = occupancy
        cached, fresh, share, cache_basis = _cache(run, step, prompt, basis, anchors[position])
        return {"step_position": position, "prompt_tokens": prompt, "prompt_basis": basis,
                "cache_read": cached, "fresh_input": fresh, "cache_read_share": share, "cache_basis": cache_basis}

    current = observe(identifier)
    current_row = evolution[identifier]
    # Never repair an absent/invalid explicit predecessor with a catalog neighbor.
    previous_id = current_row.get("previous_request_id")
    if previous_id is None and current_row.get("scope") == "trajectory_estimate":
        previous_id = current_row.get("previous_candidate_id")
    earlier = observe(previous_id) if isinstance(previous_id, str) and previous_id in evolution else None
    result: dict[str, Any] = {**empty, "selected": current, "previous": earlier}
    if current is None or earlier is None or not isinstance(previous_id, str):
        return result
    before = evolution[previous_id]
    context, model = current_row.get("context_id"), current_row.get("model")
    if (not isinstance(context, str) or not context or context != before.get("context_id")
            or not isinstance(model, str) or not model or model != before.get("model")
            or current["prompt_basis"] != earlier["prompt_basis"]
            or (current_row.get("branch_id") or None) != (before.get("branch_id") or None)
            or earlier["step_position"] >= current["step_position"]
            or _canonical_context(run, earlier["step_position"]) != _canonical_context(run, current["step_position"])):
        return result
    for observation in (current, earlier):
        native_model = run.steps[observation["step_position"]].get("model_id")
        if native_model and native_model != model:
            return result
    result.update(comparable=True, prompt_delta=current["prompt_tokens"] - earlier["prompt_tokens"])
    if (current["cache_basis"] is not None and current["cache_basis"] == earlier["cache_basis"]
            and current["cache_read"] is not None and earlier["cache_read"] is not None):
        result["cache_read_delta"] = current["cache_read"] - earlier["cache_read"]
    return result
