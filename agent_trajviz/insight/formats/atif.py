"""Public ATIF import, retaining native turns and inert embedded documents.

This adapter uses the published Harbor field contracts without importing a
Harbor runtime. It neither executes actions nor opens any referenced paths.
An explicit family container may supply additional validated documents. Source steps are kept whole rather than split
into the evaluator's separate atomic-event representation.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import UTC, datetime
import math
from typing import Any

from ..._json_contracts import copy_json
from ..native_evidence import capture_step_fields, capture_tool_fields, field_evidence

SUPPORTED_VERSIONS = tuple(f"ATIF-v1.{minor}" for minor in range(9))
MAX_DOCUMENTS = 256
MAX_EMBEDDED_DEPTH = 16
MAX_STEPS = 100_000
MAX_JSON_NODES = 1_000_000
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_JSON_DEPTH = 64

_ROOT_KEYS = {"schema_version", "session_id", "trajectory_id", "agent", "steps", "notes", "final_metrics",
              "continued_trajectory_ref", "extra", "subagent_trajectories"}
_STEP_KEYS = {"step_id", "timestamp", "source", "message", "model_name", "reasoning_effort", "reasoning_content",
              "tool_calls", "observation", "metrics", "is_copied_context", "llm_call_count", "extra"}
_METRIC_KEYS = {"prompt_tokens", "completion_tokens", "cached_tokens", "cost_usd", "prompt_token_ids",
                "completion_token_ids", "logprobs", "extra"}
# Per-step rollout arrays can hold millions of items. Rows keep their lengths;
# the arrays themselves stay in the retained source document.
_TOKEN_ARRAYS = ("prompt_token_ids", "completion_token_ids", "logprobs")
_IMAGE_TYPES = {"image/jpeg", "image/png", "image/gif", "image/webp"}
_AUDIO_TYPES = {"audio/wav", "audio/mpeg", "audio/mp4", "audio/aac", "audio/ogg", "audio/flac", "audio/webm", "audio/aiff"}
_AUDIO_ALIASES = {"audio/mp3", "audio/mpga", "audio/x-mpeg", "audio/x-wav", "audio/wave", "audio/vnd.wave",
                  "audio/x-m4a", "audio/m4a", "audio/x-aac", "audio/x-flac", "audio/x-aiff"}


class _InvalidAtif(ValueError):
    def __init__(self, pointer: str, message: str, *, code: str = "invalid_atif") -> None:
        super().__init__(f"ATIF {pointer or '/'}: {message}")
        self.code = code


def _fail(pointer: str, message: str, *, code: str = "invalid_atif") -> None:
    raise _InvalidAtif(pointer, message, code=code)


def _pointer(base: str, key: object) -> str:
    return f"{base}/{str(key).replace('~', '~0').replace('/', '~1')}"


def _object(value: Any, pointer: str) -> dict:
    if not isinstance(value, dict):
        _fail(pointer, "expected an object")
    return value


def _optional(value: dict, key: str, kind: type, pointer: str) -> None:
    if value.get(key) is not None and not isinstance(value[key], kind):
        _fail(_pointer(pointer, key), f"expected {kind.__name__} or null")


def _string(value: Any, pointer: str, *, identifier: bool = False) -> str:
    if not isinstance(value, str):
        _fail(pointer, "expected a string")
    if identifier and len(value) > 4096:
        _fail(pointer, "identifier exceeds 4096 characters", code="size_limit")
    return value


def _count(value: Any, pointer: str) -> int:
    if type(value) is not int or value < 0:
        _fail(pointer, "expected a nonnegative integer")
    _finite(value, pointer)
    return value


def _finite(value: Any, pointer: str, *, nonnegative: bool = True) -> int | float:
    try:
        valid = type(value) in (int, float) and math.isfinite(value) and (not nonnegative or value >= 0)
    except OverflowError:
        valid = False
    if not valid:
        _fail(pointer, "expected a finite nonnegative number" if nonnegative else "expected a finite number")
    return value


def _extensions(value: dict, allowed: set[str], pointer: str, unsupported: set[str]) -> None:
    unsupported.update(_pointer(pointer, key) for key in value if key not in allowed)


def _content(value: Any, pointer: str, unsupported: set[str], *, nullable: bool = False) -> list[dict]:
    if value is None and nullable:
        return []
    if isinstance(value, str):
        return [{"type": "text", "text": value, "_atif_pointer": pointer}]
    if not isinstance(value, list):
        _fail(pointer, "expected text or an array of content parts")
    parts = []
    for position, original in enumerate(value):
        where = _pointer(pointer, position)
        part = _object(original, where)
        kind = part.get("type")
        if kind not in ("text", "image", "audio"):
            _fail(_pointer(where, "type"), "expected text, image or audio")
        _extensions(part, {"type", "text", "source"}, where, unsupported)
        if kind == "text":
            _string(part.get("text"), _pointer(where, "text"))
            if part.get("source") is not None:
                _fail(_pointer(where, "source"), "text content cannot carry a media source")
        else:
            if part.get("text") is not None:
                _fail(_pointer(where, "text"), "media content cannot carry text")
            source = _object(part.get("source"), _pointer(where, "source"))
            mime = _string(source.get("media_type"), f"{where}/source/media_type")
            _string(source.get("path"), f"{where}/source/path")
            valid = mime in _IMAGE_TYPES if kind == "image" else mime.strip().lower() in (_AUDIO_TYPES | _AUDIO_ALIASES)
            if not valid:
                _fail(f"{where}/source/media_type", "media type does not match the declared content kind")
            if source.get("duration_sec") is not None:
                if kind != "audio":
                    _fail(f"{where}/source/duration_sec", "audio duration is not an image property")
                _finite(source["duration_sec"], f"{where}/source/duration_sec")
            _extensions(source, {"media_type", "path", "duration_sec"} if kind == "audio" else {"media_type", "path"},
                        _pointer(where, "source"), unsupported)
        parts.append({**part, "_atif_pointer": where})
    return parts


def _timestamp(value: Any, pointer: str, warnings: set[str]) -> int | None:
    if value is None:
        return None
    text = _string(value, pointer)
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        _fail(pointer, "expected a valid ISO 8601 timestamp")
    if stamp.utcoffset() is None:
        warnings.add("ATIF timestamps without a timezone are retained but not converted to an absolute timeline.")
        return None
    try:
        milliseconds = round(stamp.timestamp() * 1000)
    except (OverflowError, OSError, ValueError):
        milliseconds = 0
    if milliseconds <= 0:
        warnings.add("An ATIF timestamp is outside the positive epoch range used by the normalized timeline.")
        return None
    return milliseconds


def _metrics(value: Any, pointer: str, unsupported: set[str]) -> dict:
    if value is None:
        return {}
    metrics = _object(value, pointer)
    _extensions(metrics, _METRIC_KEYS, pointer, unsupported)
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens"):
        if metrics.get(key) is not None:
            _count(metrics[key], _pointer(pointer, key))
    if metrics.get("cost_usd") is not None:
        _finite(metrics["cost_usd"], _pointer(pointer, "cost_usd"))
    if metrics.get("prompt_tokens") is not None and metrics.get("cached_tokens") is not None:
        if metrics["cached_tokens"] > metrics["prompt_tokens"]:
            _fail(_pointer(pointer, "cached_tokens"), "cached tokens exceed the inclusive prompt count")
    for key in _TOKEN_ARRAYS:
        if metrics.get(key) is not None:
            _token_array(metrics[key], _pointer(pointer, key), logprobs=key == "logprobs")
    _optional(metrics, "extra", dict, pointer)
    return metrics


def _token_array(values: Any, pointer: str, *, logprobs: bool) -> None:
    if not isinstance(values, list):
        _fail(pointer, "expected an array")
    # Check large arrays at C speed; walk one only to name its first invalid item.
    try:
        kinds = set(map(type, values))
        if logprobs:
            valid = kinds <= {int, float} and all(map(math.isfinite, values))
        else:
            valid = kinds <= {int} and (not values or (min(values) >= 0 and math.isfinite(max(values))))
    except OverflowError:
        valid = False
    if not valid:
        for index, number in enumerate(values):
            if logprobs:
                _finite(number, _pointer(pointer, index), nonnegative=False)
            else:
                _count(number, _pointer(pointer, index))


def _token_array_items(raw: Any) -> int:
    """Count the step token-array items that rows summarize by length.

    Only the top-level items of ``steps[*].metrics`` token arrays, in the
    documents ``_convert`` imports, are counted. They remain within the exact
    byte budget; any container nested in them still uses the node budget and
    then fails validation. The walk stops at the import limits, beyond which
    ``_convert`` rejects the document anyway.
    """
    total = documents = steps_seen = 0
    pending = [(raw, 0)]
    while pending and documents < MAX_DOCUMENTS:
        native, depth = pending.pop()
        if not isinstance(native, dict) or depth > MAX_EMBEDDED_DEPTH:
            continue
        documents += 1
        steps = native.get("steps")
        for step in steps if isinstance(steps, list) else ():
            steps_seen += 1
            if steps_seen > MAX_STEPS:
                return total
            metrics = step.get("metrics") if isinstance(step, dict) else None
            if isinstance(metrics, dict):
                total += sum(len(metrics[key]) for key in _TOKEN_ARRAYS if isinstance(metrics.get(key), list))
        children = native.get("subagent_trajectories")
        if isinstance(children, list):
            pending.extend((child, depth + 1) for child in children[:MAX_DOCUMENTS])
    return total


def _ref(document: dict, pointer: str, *, call_id: str | None = None) -> dict:
    result = {"session_id": document["session_id"], "trajectory_id": document["trajectory_id"],
              "thread_id": document["thread_id"], "json_pointer": pointer}
    if document["member_id"] is not None:
        result["member_id"] = document["member_id"]
    if call_id is not None:
        result["call_id"] = call_id
    return result


def _fact(status: str, basis: str, refs: list[dict], reason: str | None = None) -> dict:
    if len(refs) > 256:
        refs = refs[:256]
        reason = (reason + "; " if reason else "") + "source_reference_preview_limited; full source retained"
    return field_evidence(status, basis=basis, reason=reason, source_refs=refs)


def _step(document: dict, native: dict, index: int, source_path: str, unsupported: set[str], warnings: set[str]) -> dict:
    pointer = _pointer(_pointer(document["pointer"], "steps"), index)
    if type(native.get("step_id")) is not int or native["step_id"] != index + 1:
        _fail(_pointer(pointer, "step_id"), "step IDs must be sequential integers starting at 1")
    role = native.get("source")
    if role not in ("system", "user", "agent"):
        _fail(_pointer(pointer, "source"), "expected system, user or agent")
    _extensions(native, _STEP_KEYS, pointer, unsupported)
    parts = _content(native.get("message"), _pointer(pointer, "message"), unsupported)
    for key in ("model_name", "reasoning_content"):
        _optional(native, key, str, pointer)
    effort = native.get("reasoning_effort")
    if effort is not None and not isinstance(effort, str):
        _finite(effort, _pointer(pointer, "reasoning_effort"), nonnegative=False)
    _optional(native, "extra", dict, pointer)
    _optional(native, "is_copied_context", bool, pointer)
    count = native.get("llm_call_count")
    if count is not None:
        _count(count, _pointer(pointer, "llm_call_count"))
    if role != "agent" and any(native.get(key) is not None for key in
                               ("model_name", "reasoning_effort", "reasoning_content", "tool_calls", "metrics")):
        _fail(pointer, "model, reasoning, tools and metrics are only valid on agent steps")
    if role == "agent" and count == 0 and any(native.get(key) is not None for key in ("metrics", "reasoning_content")):
        _fail(pointer, "deterministic dispatch cannot carry LLM metrics or reasoning")
    if native.get("reasoning_content") is not None:
        parts.insert(0, {"type": "reasoning", "text": native["reasoning_content"],
                         "_atif_pointer": _pointer(pointer, "reasoning_content")})
    metrics = _metrics(native.get("metrics"), _pointer(pointer, "metrics"), unsupported)
    tokens = {target: metrics[source] for source, target in
              (("prompt_tokens", "input"), ("completion_tokens", "output"), ("cached_tokens", "cache_read"))
              if metrics.get(source) is not None}
    total_known = metrics.get("prompt_tokens") is not None and metrics.get("completion_tokens") is not None
    if total_known:
        tokens["total"] = metrics["prompt_tokens"] + metrics["completion_tokens"]
        _finite(tokens["total"], _pointer(pointer, "metrics"))
    given = {"tokens": tokens, "parts": parts}
    fields = capture_step_fields(given, format_id="atif")
    metrics_pointer = _pointer(pointer, "metrics") if isinstance(native.get("metrics"), dict) else pointer
    for target, source in (("input", "prompt_tokens"), ("output", "completion_tokens"), ("cache_read", "cached_tokens")):
        source_pointer = _pointer(metrics_pointer, source) if source in metrics else metrics_pointer
        fields[f"tokens.{target}"] = _fact(
            "observed" if source in metrics and metrics[source] is not None else "unavailable", "atif:step_metrics",
            [_ref(document, source_pointer)],
            None if source in metrics and metrics[source] is not None else "not_recorded",
        )
    fields["tokens.total"] = _fact(
        "derived" if total_known else "unavailable", "atif:inclusive_prompt_plus_completion",
        ([_ref(document, _pointer(metrics_pointer, key)) for key in ("prompt_tokens", "completion_tokens")]
         if total_known else [_ref(document, metrics_pointer)]),
        None if total_known else "prompt_or_completion_count_not_recorded",
    )
    for key in ("tokens.reasoning", "tokens.cache_write", "duration", "context"):
        fields[key] = _fact("unavailable", "atif:core_schema", [_ref(document, pointer)], "not_recorded_by_core_schema")
    text_refs = [_ref(document, part["_atif_pointer"]) for part in parts if part["type"] in ("text", "reasoning")]
    fields["text"] = _fact(fields["text"]["status"], "atif:message_content",
                           text_refs or [_ref(document, _pointer(pointer, "message"))], fields["text"]["reason"])
    stamp = _timestamp(native.get("timestamp"), _pointer(pointer, "timestamp"), warnings)
    preview = next((part["text"] for part in parts if part.get("type") == "text" and part.get("text")), "")
    row = {"role": "assistant" if role == "agent" else role, "parts": parts, "tokens": {"total": 0, **tokens},
           "field_evidence": fields, "text_preview": preview, "duration": None,
           "time_created_ms": stamp, "time_completed_ms": None, "source_path": source_path, "raw_index": index,
           "message_id": str(native["step_id"]), "id": f"{document['thread_id']}:step:{native['step_id']}",
           "thread_id": document["thread_id"], "session_id": document["session_id"] or "",
           "agent": document["label"], "is_sub_agent": document["depth"] > 0, "session_depth": document["depth"],
           "session_title": document["label"], "model_id": native.get("model_name") or document["agent"].get("model_name") or "",
           "tool_calls": [], "_token_total_observed": False,
           "_cache_read_observed": metrics.get("cached_tokens") is not None,
           "_metrics_unavailable_fields": [label for key, label in (
               ("total", "Total Tokens"), ("input", "Input Tokens"), ("output", "Output Tokens"),
               ("reasoning", "Reasoning Tokens"), ("cache_read", "Cache Read"), ("cache_write", "Cache Write"))
               if key not in tokens],
           "_atif": {"document_pointer": document["scope"], "parent_document_pointer": document["parent_pointer"],
                     "step_pointer": pointer,
                     "trajectory_id": document["trajectory_id"], "session_id": document["session_id"],
                     "native_step_id": native["step_id"], "timestamp": native.get("timestamp"),
                     "llm_call_count": count, "is_copied_context": native.get("is_copied_context"),
                     "extra": native.get("extra"), "reasoning_effort": effort,
                     "metrics": {key: value for key, value in metrics.items() if key not in _TOKEN_ARRAYS}}}
    # Token arrays stay addressable at step_pointer + "/metrics/<key>".
    lengths = {key: len(metrics[key]) for key in _TOKEN_ARRAYS if isinstance(metrics.get(key), list)}
    if lengths:
        row["_atif"]["token_array_lengths"] = lengths
    if document["member_id"] is not None:
        row["_atif"]["archive_member_id"] = document["member_id"]
        row["_atif"]["native_document_pointer"] = document["pointer"]
    if document["depth"]:
        row.update(parent_agent_id=document["parent_label"], parent_session_id=document["parent_session_id"] or "")
    if metrics.get("cost_usd") is not None:
        from ..pricing_capture import charge_evidence, recorded_charge

        row["_charge_evidence"] = charge_evidence(producer="atif", facts=[recorded_charge(
            metrics["cost_usd"], producer="atif", kind="source_step_charge", basis="atif.metrics.cost_usd",
            accounting_scope="loaded_row", scope_identity={"session_id": document["session_id"],
                "trajectory_id": document["trajectory_id"], "document_pointer": document["scope"],
                "message_id": str(native["step_id"])},
            source_refs=[_ref(document, _pointer(metrics_pointer, "cost_usd"))],
            currency="USD", currency_basis="native_profile", copied_context=native.get("is_copied_context") is True,
            alias_status="distinct",
        )])
    # One ATIF step remains one row. Calls/results are nested evidence, not
    # invented additional model generations.
    calls = native.get("tool_calls")
    if calls is not None and not isinstance(calls, list):
        _fail(_pointer(pointer, "tool_calls"), "expected an array or null")
    by_id = {}
    for position, original in enumerate(calls or []):
        where = _pointer(_pointer(pointer, "tool_calls"), position)
        call = _object(original, where)
        identity = _string(call.get("tool_call_id"), _pointer(where, "tool_call_id"), identifier=True)
        if identity in by_id:
            _fail(_pointer(where, "tool_call_id"), "duplicate tool call ID within this step")
        name = _string(call.get("function_name"), _pointer(where, "function_name"))
        arguments = _object(call.get("arguments"), _pointer(where, "arguments"))
        _optional(call, "extra", dict, where)
        _extensions(call, {"tool_call_id", "function_name", "arguments", "extra"}, where, unsupported)
        evidence = capture_tool_fields({"input": arguments}, format_id="atif")
        for key in evidence:
            evidence[key]["source_refs"] = [_ref(document, _pointer(where, "arguments") if key == "tool_inputs" else where,
                                                 call_id=identity)]
        converted = {"type": "tool_call", "tool_name": name, "tool_id": identity, "input": arguments,
                     "output": "", "status": "unknown", "duration_ms": None,
                     "metadata": {"field_evidence": evidence, "_outcome_observed": False,
                                  "_output_observed": False, "_atif": {
                                      "json_pointer": where, "document_pointer": document["scope"],
                                      "trajectory_id": document["trajectory_id"], "session_id": document["session_id"],
                                      "native_step_id": native["step_id"], "native_call_id": identity,
                                      "is_copied_context": native.get("is_copied_context"), "extra": call.get("extra")},
                                  "_atif_observations": []}}
        by_id[identity] = converted
        row["tool_calls"].append(converted)
        row["parts"].append(converted)
    observation = native.get("observation")
    if observation is not None:
        observation = _object(observation, _pointer(pointer, "observation"))
        _extensions(observation, {"results"}, _pointer(pointer, "observation"), unsupported)
        results = observation.get("results")
        if not isinstance(results, list):
            _fail(f"{pointer}/observation/results", "expected an array")
        for position, original in enumerate(results):
            where = f"{pointer}/observation/results/{position}"
            result = _object(original, where)
            _optional(result, "source_call_id", str, where)
            _optional(result, "extra", dict, where)
            _extensions(result, {"source_call_id", "content", "subagent_trajectory_ref", "extra"}, where, unsupported)
            source_id = result.get("source_call_id")
            if source_id is not None and source_id not in by_id:
                _fail(_pointer(where, "source_call_id"), "observation references no tool call in this step")
            _content(result.get("content"), _pointer(where, "content"), unsupported, nullable=True)
            refs = result.get("subagent_trajectory_ref")
            if refs is not None and not isinstance(refs, list):
                _fail(_pointer(where, "subagent_trajectory_ref"), "expected an array or null")
            for ref_index, native_ref in enumerate(refs or []):
                ref_pointer = f"{where}/subagent_trajectory_ref/{ref_index}"
                child_ref = _object(native_ref, ref_pointer)
                for key in ("trajectory_id", "session_id", "trajectory_path"):
                    _optional(child_ref, key, str, ref_pointer)
                _optional(child_ref, "extra", dict, ref_pointer)
                _extensions(child_ref, {"trajectory_id", "session_id", "trajectory_path", "extra"}, ref_pointer, unsupported)
                if child_ref.get("trajectory_id") is None and child_ref.get("trajectory_path") is None:
                    legacy = document["minor"] <= 6 and child_ref.get("session_id") is not None
                    if not legacy:
                        _fail(ref_pointer, "child reference needs trajectory_id or trajectory_path")
                    warnings.add("Legacy ATIF session-only subagent references are retained without discovering other files.")
                document["references"].append((child_ref, row, source_id, ref_pointer))
            observed = {"json_pointer": where, "source_call_id": source_id, "content": result.get("content"),
                        "subagent_trajectory_ref": refs, "extra": result.get("extra")}
            row["parts"].append({"type": "observation", "content": result.get("content"),
                                  "_atif": {key: value for key, value in observed.items() if key != "content"}})
            if source_id is not None:
                by_id[source_id]["metadata"]["_atif_observations"].append(observed)
    for call in row["tool_calls"]:
        observations = call["metadata"]["_atif_observations"]
        present = [result for result in observations if result["content"] is not None]
        if not present:
            if observations:
                call["metadata"]["field_evidence"]["tool_outputs"] = _fact(
                    "unavailable", "atif:observation_content",
                    [_ref(document, result["json_pointer"], call_id=call["tool_id"]) for result in observations],
                    "observation_content_not_recorded",
                )
            continue
        call["metadata"]["_output_observed"] = True
        pieces = []
        text_only = True
        for result in present:
            content = result["content"]
            if isinstance(content, str):
                pieces.append(content)
            else:
                pieces.extend(part["text"] for part in content if part.get("type") == "text")
                text_only = text_only and all(part.get("type") == "text" for part in content)
        call["output"] = "\n".join(pieces)
        direct = len(present) == 1 and isinstance(present[0]["content"], str)
        status = "observed" if direct else "derived" if text_only else "partial"
        call["metadata"]["field_evidence"]["tool_outputs"] = _fact(
            status, "atif:observation_content" if direct else "atif:observation_text_projection",
            [_ref(document, result["json_pointer"] + "/content", call_id=call["tool_id"]) for result in present],
            None if text_only else "non_text_observation_parts_retained_outside_text_projection",
        )
    return row


def _launch_order(documents: list[dict], launches: dict[str, set], referenced: dict[str, str],
                  rows: list[dict]) -> list[dict]:
    """Splice each referenced child's rows in after the row that places it.

    A child with a unique recorded launch follows its launching row. Any
    other referenced child (no call ID, several calls or several rows)
    follows its parent's first referencing row, as its trajectory existed by
    then; placement claims no launch. Siblings placed at one row keep their
    embedded order. A child its parent never references has no recorded
    position, so it still follows all rows of its parent document. Each
    subtree stays contiguous, so a step window that truncates the list drops
    the latest recorded work rather than every delegated document.
    Timestamps are optional in ATIF and cannot place untimed rows.
    """
    placed, trailing = defaultdict(list), defaultdict(list)
    for document in documents[1:]:
        launch = launches.get(document["scope"], set())
        anchor = next(iter(launch))[1] if len(launch) == 1 else referenced.get(document["scope"])
        if anchor is not None:
            placed[anchor].append(document)
        else:
            trailing[document["parent_pointer"]].append(document)
    ordered = []

    def emit(document: dict) -> None:  # Recursion is bounded by MAX_EMBEDDED_DEPTH.
        for row in document["rows"]:
            ordered.append(row)
            for child in placed.get(row["id"], ()):
                emit(child)
        for child in trailing.get(document["scope"], ()):
            emit(child)

    emit(documents[0])
    # A launch or reference always names a row of the child's parent
    # document; keep the document order if that ever fails to place every
    # row exactly once.
    if len(ordered) != len(rows) or {id(row) for row in ordered} != {id(row) for row in rows}:
        return rows
    return ordered


def _convert(raw: Any, source_path: str, *, member_id: str | None = None,
             scope_prefix: str = "", label_prefix: str = "") -> dict:
    unsupported: set[str] = set()
    warnings: set[str] = set()
    documents = []
    pending = [(raw, "", None, 0)]
    total_steps = 0
    while pending:
        native, pointer, parent, depth = pending.pop()
        if len(documents) >= MAX_DOCUMENTS or depth > MAX_EMBEDDED_DEPTH:
            _fail(pointer, "embedded document count or depth exceeds the import limit", code="size_limit")
        native = _object(native, pointer)
        version = native.get("schema_version")
        if version not in SUPPORTED_VERSIONS:
            _fail(_pointer(pointer, "schema_version"), "unsupported or missing ATIF schema version",
                  code="unsupported_version" if isinstance(version, str) and version.startswith("ATIF-v") else "invalid_atif")
        agent = _object(native.get("agent"), _pointer(pointer, "agent"))
        for key in ("name", "version"):
            _string(agent.get(key), _pointer(_pointer(pointer, "agent"), key), identifier=True)
        _optional(agent, "model_name", str, _pointer(pointer, "agent"))
        _optional(agent, "extra", dict, _pointer(pointer, "agent"))
        _optional(agent, "tool_definitions", list, _pointer(pointer, "agent"))
        if any(not isinstance(item, dict) for item in agent.get("tool_definitions") or []):
            _fail(f"{pointer}/agent/tool_definitions", "tool definitions must be objects")
        _extensions(agent, {"name", "version", "model_name", "tool_definitions", "extra"}, _pointer(pointer, "agent"), unsupported)
        for key in ("session_id", "trajectory_id", "notes", "continued_trajectory_ref"):
            _optional(native, key, str, pointer)
        for key in ("session_id", "trajectory_id"):
            if native.get(key) is not None:
                _string(native[key], _pointer(pointer, key), identifier=True)
        _optional(native, "extra", dict, pointer)
        steps = native.get("steps")
        if not isinstance(steps, list) or not steps:
            _fail(_pointer(pointer, "steps"), "expected a nonempty array")
        total_steps += len(steps)
        if total_steps > MAX_STEPS:
            _fail(_pointer(pointer, "steps"), "step count exceeds the import limit", code="size_limit")
        _extensions(native, _ROOT_KEYS, pointer, unsupported)
        scope = scope_prefix + pointer
        thread = "atif:" + (scope or "root")
        label = f"{agent['name']} [{label_prefix}{pointer}]" if label_prefix or parent else agent["name"]
        document = {"native": native, "pointer": pointer, "scope": scope, "member_id": member_id,
                    "parent_pointer": parent["scope"] if parent else None,
                    "depth": depth, "thread_id": thread, "session_id": native.get("session_id"),
                    "trajectory_id": native.get("trajectory_id"), "agent": agent, "label": label,
                    "parent_label": parent["label"] if parent and parent["depth"] else "",
                    "parent_session_id": parent["session_id"] if parent else None,
                    "minor": int(version.rsplit(".", 1)[1]), "references": [], "children": {}, "rows": []}
        documents.append(document)
        if parent:
            parent["children"][document["trajectory_id"]] = document
        final = native.get("final_metrics")
        if final is not None:
            final = _object(final, _pointer(pointer, "final_metrics"))
            for key in ("total_prompt_tokens", "total_completion_tokens", "total_cached_tokens", "total_steps"):
                if final.get(key) is not None:
                    _count(final[key], _pointer(_pointer(pointer, "final_metrics"), key))
            if final.get("total_cost_usd") is not None:
                _finite(final["total_cost_usd"], f"{pointer}/final_metrics/total_cost_usd")
            if final.get("total_prompt_tokens") is not None and final.get("total_cached_tokens") is not None:
                if final["total_cached_tokens"] > final["total_prompt_tokens"]:
                    _fail(f"{pointer}/final_metrics/total_cached_tokens", "cached aggregate exceeds inclusive prompt count")
            _optional(final, "extra", dict, _pointer(pointer, "final_metrics"))
            _extensions(final, {"total_prompt_tokens", "total_completion_tokens", "total_cached_tokens", "total_steps",
                                "total_cost_usd", "extra"}, _pointer(pointer, "final_metrics"), unsupported)
            if final.get("total_steps") is not None and final["total_steps"] != len(steps):
                warnings.add("ATIF reported final step counts differ from the document rows; aggregate values are retained separately.")
        children = native.get("subagent_trajectories")
        if children is not None and not isinstance(children, list):
            _fail(_pointer(pointer, "subagent_trajectories"), "expected an array or null")
        identities = set()
        for position, child in enumerate(children or []):
            where = f"{pointer}/subagent_trajectories/{position}"
            child = _object(child, where)
            identity = child.get("trajectory_id")
            if not isinstance(identity, str) or identity in identities:
                _fail(_pointer(where, "trajectory_id"), "embedded children need unique trajectory IDs within their parent")
            identities.add(identity)
        pending.extend((child, f"{pointer}/subagent_trajectories/{position}", document, depth + 1)
                       for position, child in reversed(list(enumerate(children or []))))
    rows = []
    for document in documents:
        for position, native in enumerate(document["native"]["steps"]):
            native = _object(native, f"{document['pointer']}/steps/{position}")
            row = _step(document, native, position, source_path, unsupported, warnings)
            document["rows"].append(row)
            rows.append(row)
    launches = defaultdict(set)
    referenced: dict[str, str] = {}
    for document in documents:
        for reference, row, call_id, _reference_pointer in document["references"]:
            child = document["children"].get(reference.get("trajectory_id"))
            if child is None:
                if member_id is None:
                    warnings.add("Some ATIF child references are unresolved or external; no referenced path was opened.")
                continue
            referenced.setdefault(child["scope"], row["id"])  # References are recorded in row order.
            if call_id is not None and not row["_atif"]["is_copied_context"]:
                launches[child["scope"]].add((document["scope"], row["id"], row["message_id"], call_id))
    for document in documents:
        launch = launches.get(document["scope"], set())
        if len(launch) == 1:
            parent_pointer, parent_id, parent_message_id, call_id = next(iter(launch))
            for row in document["rows"]:
                row.update(_spawn_call_id=call_id, parent_id=parent_id)
                row["_atif"].update(launch_parent_document_pointer=parent_pointer,
                                    launch_parent_message_id=parent_message_id, launch_parent_step_id=parent_id)
        elif len(launch) > 1:
            warnings.add("An ATIF child has multiple possible launch calls; its task ownership is left unresolved.")
    rows = _launch_order(documents, launches, referenced, rows)
    if unsupported:
        warnings.add("Unrecognized ATIF fields are retained in the source document and are not treated as runtime evidence.")
    if member_id is None and any(document["native"].get("continued_trajectory_ref") is not None for document in documents):
        warnings.add("ATIF continuation references are retained without loading additional files.")
    timestamps = [row["time_created_ms"] for row in rows
                  if row["time_created_ms"] is not None and row["_atif"].get("is_copied_context") is not True]
    unsupported_preview = []
    remaining = 512 * 1024
    for pointer in sorted(unsupported):
        size = len(pointer.encode("utf-8", errors="replace"))
        if len(unsupported_preview) < 1000 and size <= remaining:
            unsupported_preview.append(pointer)
            remaining -= size
    if len(unsupported_preview) < len(unsupported):
        warnings.add("Unsupported-field locations are shown as a bounded preview; the complete source document is retained.")
    root = documents[0]
    from ..pricing_capture import charge_evidence, recorded_charge

    summaries = []
    for document in documents:
        final = document["native"].get("final_metrics")
        if isinstance(final, dict) and final.get("total_cost_usd") is not None:
            summaries.append(recorded_charge(
                final["total_cost_usd"], producer="atif", kind="source_aggregate", basis="atif.final_metrics.total_cost_usd",
                accounting_scope="document_summary", scope_identity={"session_id": document["session_id"],
                    "trajectory_id": document["trajectory_id"], "document_pointer": document["scope"]},
                source_refs=[_ref(document, _pointer(_pointer(document["pointer"], "final_metrics"), "total_cost_usd"))],
                currency="USD", currency_basis="native_profile",
            ))
    has_usage = any(evidence["status"] == "observed" for row in rows
                    for field, evidence in row["field_evidence"].items() if field.startswith("tokens."))
    return {"_atif_format": True, "_source_format": "atif", "_atif_parsed_steps": rows, "_atif_document": raw,
            "_charge_evidence": charge_evidence(producer="atif", facts=summaries),
            "_atif_documents": [{"document_pointer": document["scope"], "trajectory_id": document["trajectory_id"],
                                 "session_id": document["session_id"], "parent_document_pointer": document["parent_pointer"],
                                 "agent": document["agent"], "schema_version": document["native"]["schema_version"],
                                 "steps": len(document["rows"]), "final_metrics": document["native"].get("final_metrics"),
                                 **({"member_id": member_id, "native_document_pointer": document["pointer"],
                                     "continued_trajectory_ref": document["native"].get("continued_trajectory_ref")}
                                    if member_id is not None else {})}
                                for document in documents],
            "_atif_unsupported_fields": unsupported_preview, "_atif_unsupported_fields_total": len(unsupported),
            "_load_warnings": sorted(warnings),
            "info": {"id": root["session_id"] or "", "title": root["agent"]["name"]},
            "metadata": {"session_id": root["session_id"] or "", "agent": root["agent"]["name"],
                         "model": root["agent"].get("model_name") or "", "generator_name": root["agent"]["name"],
                         "generator_version": root["agent"]["version"], "format_version": raw["schema_version"],
                         "sub_agent_count": len(documents) - 1, "reported_final_metrics": raw.get("final_metrics")},
            "timing": {"total_duration": None,
                       "started_at": datetime.fromtimestamp(min(timestamps) / 1000, tz=UTC).isoformat() if timestamps else "",
                       "finished_at": datetime.fromtimestamp(max(timestamps) / 1000, tz=UTC).isoformat() if timestamps else ""},
            "token_usage": {},
            "_capabilities": {"has_timing": False, "has_model_timing": False, "has_tool_calls": any(row["tool_calls"] for row in rows),
                              "has_runtime_token_usage": has_usage, "has_reasoning_content": any(
                                  part.get("type") == "reasoning" for row in rows for part in row["parts"]),
                              "has_session_hierarchy": len(documents) > 1, "has_context_snapshot": False,
                              "has_complete_tool_outcomes": not any(row["tool_calls"] for row in rows)}}


def convert_atif(raw: Any, *, source_path: str = "") -> dict:
    """Import one marked ATIF JSON document and its bounded embedded children.

    The return value follows the built-in loader convention: normalized
    partial steps, or an explicit ``_error``/``_error_code`` pair. References
    and extension metadata remain finite JSON data and never drive I/O.
    """
    try:
        # Token-array items are bounded by the byte budget; the node budget
        # still bounds every structure that becomes normalized row data.
        snapshot = copy_json(raw, name="ATIF document", max_depth=MAX_JSON_DEPTH,
                             max_nodes=MAX_JSON_NODES + _token_array_items(raw), max_bytes=MAX_JSON_BYTES)
        return _convert(snapshot, source_path)
    except _InvalidAtif as error:
        return {"_error": str(error), "_error_code": error.code}
    except (TypeError, ValueError) as error:
        code = "size_limit" if "exceeds" in str(error) else "invalid_atif"
        return {"_error": str(error), "_error_code": code}
