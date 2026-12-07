"""Source-linked structural observations, without intent or causal verdicts."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from typing import TYPE_CHECKING, Any

from .._json_contracts import SnapshotDigest, copy_json
from ..awe._engine.trajectory import _codex_result_parts
from ..review_extract import _owners, _restricted
from ..tool_vocab import WRITE_PATH_KEYS, WRITE_TOOL_NAMES
from .execution_capture import matching_codex_result_fields
from .execution_evidence import _reference, _refs
from .native_evidence import get_field_evidence, is_copied_context, is_deterministic_step
from .task_evidence import evidence_context
from .tasks import build_task_usage_ledger
from .tool_failure import tool_call_search_miss

if TYPE_CHECKING:
    from ..api import Trajectory
    from .workflow_finding_reviews import WorkflowFindingReviews

MAX_STEPS = 100_000
MAX_TOOLS = 200_000
MAX_FINDINGS = 10_000
MAX_PHASES = 200
MAX_INPUT_BYTES = 32_768
_REFS = 4
_OPERATIONS = 20
_KNOWN = {"observed", "derived"}
_READ = {"read", "read_file", "get_file", "view_file", "grep", "glob", "search", "search_files", "find_files"}
_SEARCH = {"grep", "glob", "search", "search_files", "find_files"}
_FILE_READ = _READ - _SEARCH
_WITHHELD_READ_TEXT = {"<redacted>", "[redacted]", "[redacted private key]", "<hidden>", "[hidden]",
                       "<truncated>", "[truncated]", "[output truncated]"}
_WITHHELD_READ_TYPES = {"redacted_text", "redacted_thinking", "encrypted_content", "directory"}
_WRITE = {name.lower() for name in WRITE_TOOL_NAMES} | {"apply_patch"}
_PLAN = {"todowrite", "todo_write", "todoupdate", "taskcreate", "taskupdate", "tasklist", "enterplanmode", "update_plan"}
_FAIL = {"error", "failed", "failure", "cancelled", "canceled", "timeout", "timed_out"}
_SUCCESS = {"success", "succeeded", "completed", "complete", "done", "ok"}


class WorkflowDiagnosticsError(ValueError):
    """A fixed-message analysis option or evidence-limit error."""

    def __init__(self, code: str):
        self.code = code
        super().__init__("Invalid workflow diagnostics request.")


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()


def _snapshot(run) -> str:
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=WorkflowDiagnosticsError)
    digest.add(["workflow_diagnostics_v1", run.format, run.sha256, len(run.steps)])
    for step in run.steps:
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


def _context(step, position, format_id):
    if format_id == "atif" and isinstance(step.get("_atif"), dict):
        pointer = step["_atif"].get("document_pointer")
        if isinstance(pointer, str):
            return "context:" + _digest(["atif", pointer])
    telemetry = step.get("_otel") if format_id == "otlp" else None
    trace = telemetry.get("trace_id") if isinstance(telemetry, dict) else None
    sid = step.get("session_id") or "main"
    thread = step.get("thread_id")
    parent = step.get("parent_session_id")
    if not thread and (step.get("is_sub_agent") or step.get("parent_agent_id") or parent and parent != sid):
        thread = step.get("agent") or f"unknown-child:{position}"
    return "context:" + _digest([sid, thread or "main", trace if isinstance(trace, str) and trace else None])


def _fact(call, field, format_id):
    metadata = call.get("metadata") if isinstance(call.get("metadata"), dict) else {}
    # Other formats may retain arbitrary telemetry-shaped metadata inertly.
    if format_id != "otlp" and "_otel" in metadata:
        call = {**call, "metadata": {key: value for key, value in metadata.items() if key != "_otel"}}
    fact = get_field_evidence(call, field, tool=True)
    return fact


def _command(call):
    inputs = call.get("input")
    if not isinstance(inputs, dict):
        return ""
    value = inputs.get("command", inputs.get("cmd"))
    return value if isinstance(value, str) and len(value) <= 8192 else ""


def _kind(call, known_input):
    if not known_input:
        return "unknown", False
    name = str(call.get("tool_name") or "").rsplit(".", 1)[-1].lower()
    if name in _PLAN:
        return "plan", False
    if name in _WRITE:
        return "modify", False
    if name in _READ:
        return "explore", name in _SEARCH
    command = _command(call)
    if command:
        from ..awe._engine.trajectory import is_test_command
        from .shell_cmd import shell_runs_search
        if is_test_command(command):
            return "verify", False
        if shell_runs_search(command):
            return "explore", True
    return "unknown", False


def _outcome(call):
    metadata = call.get("metadata") if isinstance(call.get("metadata"), dict) else {}
    code = metadata.get("exit_code", metadata.get("exitCode", metadata.get("exit")))
    status = str(call.get("status") or "").lower()
    if type(code) is int and code != 0 or status in _FAIL or call.get("error") or call.get("error_type"):
        if code == 1 and tool_call_search_miss(call):
            return "succeeded"
        return "failed"
    if type(code) is int and code == 0 or status in _SUCCESS:
        return "succeeded"
    return "unknown"


def _empty_output(output, format_id):
    if isinstance(output, str):
        if format_id == "codex":
            # Codex prefixes command output with a runtime header (exit code,
            # wall time). Only the body after "Output:" is the command's result.
            output = _codex_result_parts(output)[1]
        return output.strip() in {"", "No matches found", "No results", "No files found"}
    if isinstance(output, list):
        return not output
    if isinstance(output, dict):
        containers = [output[key] for key in ("matches", "files", "results") if key in output]
        if output.get("error") or output.get("isError"):
            return None
        if containers:
            return all(not value for value in containers) if all(isinstance(value, list) for value in containers) else None
        if set(output) <= {"content", "text"} and output:
            return all(value == "" or value == [] for value in output.values())
    return None


def _state(value):
    if not isinstance(value, dict):
        return {}
    return {key: value[key] for key in ("cwd", "root", "repository_id", "revision", "verification_state", "verification_state_conflicts")
            if key in value}


def _signature(call, step):
    metadata = call.get("metadata") if isinstance(call.get("metadata"), dict) else {}
    try:
        value = copy_json({"tool": call.get("tool_name"), "input": call.get("input"),
                           "call_state": _state(metadata), "step_state": _state(step),
                           "step_metadata_state": _state(step.get("metadata")), "result_state": _state(call.get("output"))},
                          name="workflow input", max_depth=16, max_nodes=4096, max_bytes=MAX_INPUT_BYTES)
        return _digest(value)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _read_value_available(value):
    """Check bounded result content for explicit omission or non-file markers."""
    if isinstance(value, str):
        return (value.strip().casefold() not in _WITHHELD_READ_TEXT
                and not (value.startswith("<path>") and "\n<type>directory</type>" in value[:4096]))
    if isinstance(value, list):
        return all(_read_value_available(item) for item in value)
    if isinstance(value, dict):
        kind = value.get("type")
        if (any(_restricted(owner) for owner in _owners(value))
                or isinstance(kind, str) and kind.casefold() in _WITHHELD_READ_TYPES
                or value.get("error") or value.get("isError") or value.get("truncated") is True):
            return False
        return all(_read_value_available(item) for item in value.values())
    return True


def _read_result_digest(call, step):
    name = str(call.get("tool_name") or "").rsplit(".", 1)[-1].lower()
    inputs = call.get("input")
    if (name not in _FILE_READ or not isinstance(inputs, dict)
            or any(_restricted(owner) for source in (step, call) for owner in _owners(source))):
        return None
    paths = {value for key in WRITE_PATH_KEYS if isinstance(value := inputs.get(key), str) and value.strip()}
    if len(paths) != 1:
        return None
    value = call.get("output")
    if not isinstance(value, (str, dict, list)) or not value:
        return None
    if isinstance(value, str) and (len(value) > MAX_INPUT_BYTES or not value.strip()):
        return None
    try:
        result = copy_json(value, name="workflow read result", max_depth=16, max_nodes=4096, max_bytes=MAX_INPUT_BYTES)
        return _digest(result) if _read_value_available(result) else None
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


def _preview(call):
    inputs = call.get("input")
    if isinstance(inputs, dict):
        for key in ("pattern", "query", "command", "cmd", "path", "file_path"):
            if isinstance(inputs.get(key), str):
                return inputs[key][:240]
    return str(call.get("tool_name") or "")[:160]


def _append_refs(target, refs, *, omitted=0):
    for ref in refs:
        target["source_ref_count"] += 1
        if len(target["source_refs"]) < _REFS:
            target["source_refs"].append(dict(ref))
    target["source_ref_count"] += omitted
    target["source_refs_truncated"] = target["source_ref_count"] - len(target["source_refs"])


def _build_workflow_diagnostics_index(run: Trajectory, *, label_positions: range = range(0)) -> dict[str, Any]:
    """Build one bounded index for paged diagnostics and exact finding lookups."""
    snapshot = _snapshot(run)
    context = evidence_context(run)
    ledger = build_task_usage_ledger(run, context=context)
    owners = {position: task["stable_id"] for task in ledger["tasks"] for position in task["step_positions"]}
    def copied(step):
        return run.format == "atif" and is_copied_context(step)
    def deterministic(step):
        return run.format == "atif" and is_deterministic_step(step)
    def eligible(step):
        return step.get("role") == "assistant" and not copied(step) and not deterministic(step)
    total_tools = sum(len(step.get("tool_calls") or []) for step in run.steps if eligible(step))
    coverage = {"tool_calls": total_tools, "known_inputs": 0, "known_outputs": 0, "known_outcomes": 0,
        "classified_steps": 0, "unknown_steps": 0, "repeat_candidates": 0, "signature_limited_calls": 0,
        "unindexed_steps": max(0, len(run.steps) - MAX_STEPS), "unindexed_tool_calls": 0}
    segments, current_segments, segment_count = [], {}, 0
    label_phases = {}
    buckets, findings, indexed_tools = {}, [], 0

    def finish(key):
        bucket = buckets.pop(key, None)
        if bucket is None or bucket["operation_count"] < (3 if bucket["kind"] == "repeated_empty_search" else 2):
            return
        coverage["repeat_candidates"] += 1
        if len(findings) < MAX_FINDINGS:
            findings.append(bucket)

    for position, step in enumerate(run.steps[:MAX_STEPS]):
        cid, task_id = _context(step, position, run.format), owners.get(position)
        scope = cid, task_id
        if not eligible(step):
            current_segments.pop(cid, None)
            if position in label_positions:
                reason = "copied_context" if copied(step) else "deterministic_step" if deterministic(step) else "non_assistant_step"
                label_phases[position] = {"phase": None, "status": "not_applicable", "reason": reason,
                                          "operation_count": 0, "source_refs": [_reference(context, position)]}
            continue
        calls = step.get("tool_calls") or []
        categories, phase_refs, phase_ref_count, processed = set(), [], 0, 0
        for tool_index, call in enumerate(calls):
            if indexed_tools >= MAX_TOOLS:
                break
            if not isinstance(call, dict):
                continue
            processed += 1
            indexed_tools += 1
            facts = {field: _fact(call, field, run.format) for field in ("tool_inputs", "tool_outputs", "tool_outcomes")}
            exact = matching_codex_result_fields(call, facts=facts) if run.format == "codex" else facts.keys()
            known = {field: facts[field]["status"] in _KNOWN and (field == "tool_inputs" or field in exact) for field in facts}
            coverage["known_inputs"] += known["tool_inputs"]
            coverage["known_outputs"] += known["tool_outputs"]
            coverage["known_outcomes"] += known["tool_outcomes"]
            kind, search = _kind(call, known["tool_inputs"])
            categories.add(kind)
            base = _reference(context, position, tool_index)
            refs = _refs(base, facts["tool_inputs"].get("source_refs"))
            phase_ref_count += 1
            if len(phase_refs) < _REFS:
                phase_refs.extend(refs[:1])
            signature = _signature(call, step) if known["tool_inputs"] else None
            if known["tool_inputs"] and signature is None:
                coverage["signature_limited_calls"] += 1
            if signature is None:
                continue
            outcome = _outcome(call) if known["tool_outcomes"] else "unknown"
            empty = None
            if known["tool_outputs"]:
                empty = tool_call_search_miss(call) or _empty_output(call.get("output"), run.format)
            read_result = _read_result_digest(call, step) if (
                task_id is not None and outcome == "succeeded" and known["tool_outputs"]
                and facts["tool_inputs"]["status"] == facts["tool_outputs"]["status"] == "observed"
            ) else None
            for signal, matches in (("repeated_empty_search", search and outcome == "succeeded" and empty is True),
                                    ("repeated_failed_invocation", outcome == "failed"),
                                    ("repeated_matching_read", read_result is not None)):
                matching_read = signal == "repeated_matching_read"
                use_output = signal != "repeated_failed_invocation"
                key = (scope, signal, signature, read_result) if matching_read else (scope, signal, signature)
                if (signal == "repeated_empty_search" and search and empty is False and outcome == "succeeded"
                        or signal == "repeated_failed_invocation" and outcome == "succeeded"):
                    finish(key)
                if not matches:
                    continue
                opid = f"call:{position}:{tool_index}"
                if key not in buckets:
                    buckets[key] = {"id": "workflow-finding:" + _digest([snapshot, key, opid]), "kind": signal,
                        "basis": "exact_recorded_input_and_result", "detector_version": 1, "context_id": cid,
                        "task_id": task_id, "source_ref": refs[0], "source_refs": [], "source_ref_count": 0,
                        "source_refs_truncated": 0, "first_position": position, "last_position": position,
                        "step_positions": [], "step_positions_truncated": 0,
                        "operation_ids": [], "operation_ids_truncated": 0, "operation_count": 0,
                        "preview": _preview(call), "input_sha256": signature,
                        "evidence": {"inputs": facts["tool_inputs"]["status"], "outputs": facts["tool_outputs"]["status"]
                            if use_output else "not_used", "outcomes": facts["tool_outcomes"]["status"]},
                        "alternatives": ["intentional_retry", "changed_external_state", "incomplete_capture", "purpose_not_recorded"],
                        "cause_status": "unknown", "review_status": "unreviewed"}
                    if matching_read:
                        buckets[key]["result_sha256"] = read_result
                bucket = buckets[key]
                # A group containing a derived field has derived provenance,
                # even when its first member was directly recorded.
                for field, key_name in (("tool_inputs", "inputs"), ("tool_outcomes", "outcomes"),
                                        ("tool_outputs", "outputs")):
                    if bucket["evidence"][key_name] != "not_used" and facts[field]["status"] == "derived":
                        bucket["evidence"][key_name] = "derived"
                # Positions are listed apart from the bounded reference preview,
                # where an operation's input and result records can fill it.
                # A bucket's positions only increase, so distinct is one check.
                if not bucket["operation_count"] or bucket["last_position"] != position:
                    if len(bucket["step_positions"]) < _OPERATIONS:
                        bucket["step_positions"].append(position)
                    else:
                        bucket["step_positions_truncated"] += 1
                bucket["operation_count"] += 1
                bucket["last_position"] = position
                if len(bucket["operation_ids"]) < _OPERATIONS:
                    bucket["operation_ids"].append(opid)
                bucket["operation_ids_truncated"] = bucket["operation_count"] - len(bucket["operation_ids"])
                result_refs = _refs(base, facts["tool_outcomes"].get("source_refs"))
                if use_output:
                    result_refs += _refs(base, facts["tool_outputs"].get("source_refs"))
                unique = {json.dumps(ref, sort_keys=True): ref for ref in [*refs, *result_refs]}
                _append_refs(bucket, list(unique.values()))
        name = "unknown" if not categories or "unknown" in categories or processed < len(calls) else next(iter(categories)) if len(categories) == 1 else "mixed"
        coverage["unknown_steps" if name == "unknown" else "classified_steps"] += 1
        if position in label_positions:
            reason = ("tool_index_incomplete" if processed < len(calls) else "no_recorded_tools" if not calls
                      else "unknown_tool_structure") if name == "unknown" else None
            label_phases[position] = {"phase": None if reason else name, "status": "unknown" if reason else "derived",
                                      "reason": reason, "operation_count": processed,
                                      "source_refs": phase_refs or [_reference(context, position)]}
        segment = current_segments.get(cid)
        if segment is None or segment["name"] != name or segment["task_id"] != task_id:
            segment_count += 1
            segment = {"id": "workflow-phase:" + _digest([snapshot, cid, task_id, position, name]),
                "context_id": cid, "task_id": task_id, "name": name, "first_position": position, "last_position": position,
                "step_count": 0, "operation_count": 0, "step_positions": [], "step_positions_truncated": 0,
                "source_refs": [], "source_ref_count": 0, "source_refs_truncated": 0}
            current_segments[cid] = segment
            if len(segments) < MAX_PHASES:
                segments.append(segment)
        segment["last_position"] = position
        segment["step_count"] += 1
        segment["operation_count"] += processed
        if len(segment["step_positions"]) < _OPERATIONS:
            segment["step_positions"].append(position)
        segment["step_positions_truncated"] = segment["step_count"] - len(segment["step_positions"])
        _append_refs(segment, phase_refs or [_reference(context, position)], omitted=max(0, phase_ref_count - len(phase_refs)))
    for key in list(buckets):
        finish(key)
    findings.sort(key=lambda row: (row["first_position"], row["kind"], row["id"]))
    coverage["unindexed_tool_calls"] = max(0, total_tools - indexed_tools)
    omitted = coverage["repeat_candidates"] - len(findings)
    return {"schema_version": 1,
        "scope": {"snapshot_sha256": snapshot, "total_source_steps": len(run.steps),
            "eligible_runtime_steps": sum(eligible(step) for step in run.steps), "indexed_steps": min(len(run.steps), MAX_STEPS),
            "copied_steps_excluded": sum(copied(step) for step in run.steps),
            "deterministic_steps_excluded": sum(deterministic(step) and not copied(step) for step in run.steps),
            "indexed_tool_calls": indexed_tools, "index_complete": not coverage["unindexed_steps"] and not coverage["unindexed_tool_calls"] and not omitted,
            "capture_complete": None, "findings_truncated": omitted},
        **({"_label_phases": label_phases} if label_positions else {}),
        "coverage": coverage, "phases": {"basis": "recorded_tool_structure_v1", "total_segments": segment_count,
            "returned_segments": len(segments), "truncated_segments": segment_count - len(segments), "segments": segments},
        "rows": findings,
        "limits": {"max_indexed_steps": MAX_STEPS, "max_indexed_tools": MAX_TOOLS, "max_findings": MAX_FINDINGS,
            "phase_preview": MAX_PHASES, "source_refs_preview": _REFS, "operation_ids_preview": _OPERATIONS, "input_bytes": MAX_INPUT_BYTES},
        "limitations": ["Structural phases describe recorded tool categories; intent and phase-return causes remain unknown.",
            "Repeated requests and failures do not establish waste, blind retries, or an unchanged external workspace.",
            "Missing or hidden outputs are not empty results. Unrecorded operations and unknown fields limit detection.",
            "This inspection executes no commands and validates no recommendation or official outcome."]}


def build_workflow_diagnostics(
    run: Trajectory, *, offset: int = 0, limit: int = 100,
    reviews: WorkflowFindingReviews | Mapping[str, Any] | None = None,
    labels: Mapping[str, Any] | None = None, label_offset: int = 0, label_limit: int = 20,
) -> dict[str, Any]:
    """Describe recorded phases and repeated operations without causal claims."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= 200:
        raise WorkflowDiagnosticsError("invalid_window")
    if type(label_offset) is not int or label_offset < 0 or type(label_limit) is not int or not 1 <= label_limit <= 200:
        raise WorkflowDiagnosticsError("invalid_label_window")
    total = min(len(run.steps), MAX_STEPS)
    positions = range(label_offset, min(total, label_offset + label_limit)) if labels is not None else range(0)
    report = _build_workflow_diagnostics_index(run, label_positions=positions)
    if labels is not None:
        from .workflow_label_reconciliation import build_workflow_label_comparison

        report["label_comparison"] = build_workflow_label_comparison(
            run, labels, report.pop("_label_phases", {}), offset=label_offset, limit=label_limit, total=total,
        )
    findings = report["rows"]
    page = findings[offset:offset + limit]
    if reviews is not None:
        from .workflow_finding_reviews import _matched_reviews

        decisions = _matched_reviews(report, reviews)
        page = [
            {**row, "review_status": decisions[row["id"]]["decision"], "review": decisions[row["id"]]}
            if row["id"] in decisions else row
            for row in page
        ]
    next_offset = offset + len(page) if offset + len(page) < len(findings) else None
    return {**report, "rows": page, "window": {
        "offset": offset, "limit": limit, "returned": len(page), "total": len(findings),
        "has_more": next_offset is not None, "next_offset": next_offset,
    }}
