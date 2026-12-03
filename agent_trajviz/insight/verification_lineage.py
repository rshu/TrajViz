"""Verification observations and revision links from one loaded recording.

No source, repository, interpreter, command or external artifact is opened.
Recorded process exits, runner summaries and typed results remain separate.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import re
from typing import TYPE_CHECKING, Any

from .._json_contracts import copy_json
from .execution_capture import matching_codex_result_fields
from .execution_evidence import _reference, _refs
from .native_evidence import get_field_evidence, is_copied_context
from .task_evidence import evidence_context
from .telemetry_quality import tool_field_observed

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_ROWS = 10_000
MAX_TESTS = 500
_FIELDS = frozenset({"revision", "cwd", "repository_id", "interpreter", "import_paths", "artifact_hashes",
                     "dirty", "workspace_dirty", "worktree_clean"})
_STRINGS = frozenset({"revision", "cwd", "repository_id", "interpreter"})
_FLAGS = frozenset({"dirty", "workspace_dirty", "worktree_clean"})
_TEST_STATUSES = frozenset({"passed", "failed", "skipped", "error", "not_run"})


def _state_fields(value: Any) -> dict | None:
    if not isinstance(value, dict):
        return None
    try:
        fields = copy_json({key: item for key, item in value.items() if key in _FIELDS}, name="verification state",
                           max_bytes=65_536, max_nodes=1024, max_depth=5)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None
    for key, item in fields.items():
        if key in _STRINGS and not (isinstance(item, str) and item.strip() and len(item) <= 4096):
            return None
        if key in _FLAGS and type(item) is not bool:
            return None
        if key == "import_paths" and not (isinstance(item, list) and len(item) <= 128
                and all(isinstance(path, str) and len(path) <= 4096 for path in item)):
            return None
        if key == "artifact_hashes" and not (isinstance(item, dict) and len(item) <= 128
                and all(isinstance(path, str) and len(path) <= 4096 and isinstance(digest, str)
                        and 0 < len(digest) <= 4096 for path, digest in item.items())):
            return None
    return fields


def _states(call, result, call_refs: list[dict], result_refs: list[dict]) -> dict:
    records, conflicts, invalid = [], [], False
    for source, event in (("call", call), ("result", result)):
        if event is None or event.observability != "observed":
            continue
        args = event.args or {}
        refs = call_refs if source == "call" else result_refs
        if "verification_state" in args:
            fields = _state_fields(args["verification_state"])
            if fields is None:
                invalid = True
            elif fields:
                records.append({"source": source, "fields": fields, "source_refs": refs})
        if "verification_state_conflicts" in args:
            values = args["verification_state_conflicts"]
            if not isinstance(values, list) or len(values) > 16:
                invalid = True
            else:
                for value in values:
                    fields = _state_fields(value)
                    if fields is None:
                        invalid = True
                    elif fields:
                        conflicts.append({"source": source, "fields": fields, "source_refs": refs})
    combined = {}
    for record in records:
        fields = record["fields"]
        if any(key in combined and combined[key] != value for key, value in fields.items()):
            conflicts.append(record)
        combined.update(fields)
    return {"status": "invalid" if invalid else "conflicting" if conflicts else "recorded" if records else "not_recorded",
            "records": records, "conflicts": conflicts[:16]}


def _binding(state: dict, *, linked: bool) -> dict:
    result = {"status": "unavailable", "revision": None, "basis": "unavailable", "reason_codes": []}
    if state["status"] in {"invalid", "conflicting"}:
        result["status"] = "conflicting" if state["status"] == "conflicting" else "unavailable"
        result["reason_codes"] = ["verification_state_" + state["status"]]
        return result
    if not linked:
        result["reason_codes"] = ["result_not_linked"]
        return result
    fields = {key: value for record in state["records"] for key, value in record["fields"].items()}
    if not fields:
        result["reason_codes"] = ["verification_state_missing"]
        return result
    clean = []
    for key in ("dirty", "workspace_dirty", "worktree_clean"):
        if key in fields:
            clean.append(fields[key] if key == "worktree_clean" else not fields[key])
    if len(set(clean)) > 1:
        result.update(status="conflicting", reason_codes=["workspace_state_conflict"])
        return result
    revision = fields.get("revision")
    if not isinstance(revision, str):
        result["reason_codes"] = ["revision_missing"]
        return result
    if re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", revision) is None:
        result["reason_codes"] = ["revision_not_exact_object_id"]
        return result
    if not any(fields.get(key) for key in ("cwd", "repository_id")):
        result["reason_codes"] = ["workspace_identity_missing"]
        return result
    if not clean:
        result["reason_codes"] = ["workspace_state_unknown"]
    elif not clean[0]:
        result["reason_codes"] = ["workspace_dirty"]
    else:
        result.update(status="recorded_clean_revision", revision=revision,
                      basis="same_operation_state", reason_codes=[])
    return result


def _recorded_status(tool: dict, *, linked: bool) -> str | None:
    # Converters write placeholders where no outcome was recorded (from_steps
    # pads "completed"), and an inexactly linked Codex result may carry another
    # call's status. Unstamped snapshots keep theirs, as Tasks read them.
    status = tool.get("status")
    outcome = get_field_evidence(tool, "tool_outcomes", tool=True)
    recorded = outcome["status"] in {"observed", "derived"} or (
        outcome["basis"] == "unstamped_normalized_snapshot" and tool_field_observed(tool, "tool_outcomes"))
    return str(status)[:96] if status and recorded and linked else None


def _typed_preview(value: dict, call, result) -> dict:
    results = value.get("results") if value.get("status") == "recorded" else []
    results = results if isinstance(results, list) else []
    conflicts = []
    for event in (call, result):
        if event is None:
            continue
        args = event.args or {}
        values = args.get("verification_tests_conflicts")
        candidates = list(values[:4]) if isinstance(values, list) else []
        if value.get("reason") == "conflicting_recorded_tests":
            candidates.append(args.get("verification_tests"))
        for record in candidates:
            if not isinstance(record, dict):
                continue
            try:
                conflicts.append(copy_json(record, name="typed verification conflict", max_bytes=32_768,
                                           max_nodes=1024, max_depth=5))
            except (TypeError, ValueError, OverflowError, RecursionError):
                pass
    return {"status": "recorded" if value.get("status") == "recorded" else "unknown",
            "complete": value.get("complete") if type(value.get("complete")) is bool else None,
            "results": [{"test_id": row["test_id"][:4096], "status": row["status"]} for row in results[:MAX_TESTS]],
            "total_results": len(results), "truncated_results": max(0, len(results) - MAX_TESTS),
            "reason": value.get("reason"), "conflicts": conflicts}


def build_verification_lineage(
    run: Trajectory, *, include_evaluator_receipts: bool = False, include_tool_locations: bool = False,
) -> dict[str, Any]:
    """Inspect exact recorded test attempts without deriving official success.

    Internal opt-ins add result-side report identities or canonical tool
    locations. Default output remains the recorded verification lineage contract.
    """
    from ..awe.inspection import _projection
    from ..awe._engine.adapters import _recorded_verification_state
    from ..awe._engine.verification import verification_observations

    steps = list(run.steps)
    indices = Counter(step.get("index") for step in steps if type(step.get("index")) is int)
    trajectory, tools = _projection(run, steps, {index for index, count in indices.items() if count == 1})
    context = evidence_context(run)

    def tool_for(event):
        source = event.source_ref
        return tools.get((source.get("step_position"), source.get("part")), {})

    def tool_location(event):
        if event is None:
            return None
        source = event.source_ref
        return source.get("step_position"), source.get("tool_call_index"), source.get("part_index")

    def source_ref(event, field):
        source = event.source_ref
        position, tool_index = source.get("step_position"), source.get("tool_call_index")
        base = _reference(context, position, tool_index) if type(position) is int else {}
        if type(source.get("part_index")) is int:
            base["part_index"] = source["part_index"]
        facts = get_field_evidence(tool_for(event), field, tool=True)
        return _refs(base, facts.get("source_refs")) if base else []

    def evaluator_receipt(call, result, state, typed, summary):
        from .evaluator_receipt import validate_evaluator_receipt

        if (result is None or call.observability != "observed" or result.observability != "observed"
                or state["status"] in {"invalid", "conflicting"}
                or typed["conflicts"] or "conflicting" in str(typed.get("reason"))
                or "conflicting" in str(summary.get("reason"))):
            return None
        # The projection retains result ownership by canonical tool part. A
        # later session completion or another tool part is not this result.
        coordinates = ("step_position", "part", "tool_call_index")
        if any(call.source_ref.get(key) != result.source_ref.get(key) for key in coordinates):
            return None
        tool = tool_for(result)
        metadata = tool.get("metadata")
        if not isinstance(metadata, dict):
            return None
        position = result.source_ref.get("step_position")
        if type(position) is not int or not 0 <= position < len(steps) or is_copied_context(steps[position]):
            return None
        for owner in (steps[position], tool, metadata):
            if any(owner.get(key) is True for key in ("hidden", "redacted", "encrypted")) or owner.get("observability") == "hidden":
                return None
        if any(key in owner for owner in (metadata, tool)
               for key in ("verification_state_conflicts", "verification_tests_conflicts")):
            return None
        atif = metadata.get("_atif")
        if metadata.get("is_copied_context") is True or isinstance(atif, dict) and atif.get("is_copied_context") is True:
            return None
        facts = {field: get_field_evidence(tool, field, tool=True) for field in ("tool_inputs", "tool_outputs")}
        if any(fact["status"] not in {"observed", "derived"} for fact in facts.values()):
            return None
        # Explicit native identities may not contradict this canonical owner.
        # Raw record offsets are deliberately not compared with Workflow rows.
        call_id = tool.get("tool_id") or tool.get("id")
        session_id = steps[position].get("session_id")
        for fact in facts.values():
            for ref in fact.get("source_refs", ()):
                if ((call_id and ref.get("call_id") and ref["call_id"] != call_id)
                        or (session_id and ref.get("session_id") and ref["session_id"] != session_id)):
                    return None
        if run.format == "codex" and "tool_outputs" not in matching_codex_result_fields(tool, facts=facts):
            return None
        # Receipt declarations in call input and stdout are never candidates.
        native_state = metadata.get("verification_state")
        receipt = validate_evaluator_receipt(native_state.get("scorer_receipt")) if isinstance(native_state, dict) else None
        if receipt is None:
            return None
        for event in (call, result):
            args = event.args or {}
            if "verification_state_conflicts" in args:
                return None
            declared = args.get("verification_state")
            if not isinstance(declared, dict):
                continue
            for key in ("repository_id", "base_revision", "patch_sha256", "report_sha256", "instance_id"):
                if key in declared and declared[key] != receipt[key]:
                    return None
        return receipt

    # The native Codex converter can retain normalized output after an
    # ambiguous reused call ID. Its exact relation sidecar controls pairing.
    unlinked = set()
    for event in trajectory.steps:
        tool = tool_for(event)
        if event.type in {"tool_call", "tool_result"}:
            # Repository lineage reports each assertion at its actual scope.
            # The broader AWE projection combines operation metadata for its
            # own analyses. Keep input and result claims distinct here.
            records = (tool.get("input"),) if event.type == "tool_call" else (tool.get("metadata"), tool)
            for key in ("verification_state", "verification_state_conflicts",
                        "verification_tests", "verification_tests_conflicts"):
                event.args.pop(key, None)
            event.args.update(_recorded_verification_state(*records))
        if event.type == "tool_call":
            facts = get_field_evidence(tool, "tool_inputs", tool=True)
            if facts["status"] not in {"observed", "derived", "partial"} and facts["basis"] != "unstamped_normalized_snapshot":
                event.test_run = False
        if event.type == "tool_result":
            facts = get_field_evidence(tool, "tool_outputs", tool=True)
            hidden = facts["status"] not in {"observed", "derived", "partial"} and facts["basis"] != "unstamped_normalized_snapshot"
            codex_fields = matching_codex_result_fields(tool) if run.format == "codex" else None
            codex_missing = codex_fields is not None and "tool_outputs" not in codex_fields
            if codex_missing:
                unlinked.add(event.call_id)
            if hidden or codex_missing:
                event.observability = "hidden"
            outcome = get_field_evidence(tool, "tool_outcomes", tool=True)
            if (outcome["status"] not in {"observed", "derived"} and outcome["basis"] != "unstamped_normalized_snapshot"
                    or codex_fields is not None and "tool_outcomes" not in codex_fields):
                event.args.pop("exit_code", None)

    observations = verification_observations(trajectory)["runs"]
    rows = []
    coverage = {"test_runs": len(observations), "matched_results": 0, "missing_results": 0,
                "recorded_states": 0, "typed_test_runs": 0, "revision_bound_runs": 0,
                "unknown_revision_runs": 0, "conflicting_runs": 0}
    for observation in observations:
        call = trajectory.steps[observation["call"]["position"]]
        result_position = (observation.get("result") or {}).get("position")
        result = trajectory.steps[result_position] if type(result_position) is int else None
        call_refs = source_ref(call, "tool_inputs")
        result_refs = source_ref(result, "tool_outputs") if result is not None else []
        refs = [*call_refs, *result_refs][:8]
        state = _states(call, result, call_refs, result_refs)
        binding = _binding(state, linked=result is not None)
        summary = observation.get("summary") or {}
        typed = _typed_preview(observation.get("tests") or {}, call, result)
        code = observation.get("exit_code")
        coverage["matched_results" if result is not None else "missing_results"] += 1
        coverage["recorded_states"] += state["status"] == "recorded"
        coverage["typed_test_runs"] += typed["status"] == "recorded"
        coverage["revision_bound_runs" if binding["status"] == "recorded_clean_revision" else "unknown_revision_runs"] += 1
        coverage["conflicting_runs"] += (state["status"] == "conflicting" or binding["status"] == "conflicting"
            or bool(typed["conflicts"]) or "conflicting" in str(typed["reason"])
            or "conflicting" in str(summary.get("reason")))
        if len(rows) >= MAX_ROWS:
            continue
        source = call_refs[0] if call_refs else None
        identity = json.dumps([context["identity"], source], sort_keys=True, separators=(",", ":"))
        rows.append({"id": "verification:" + hashlib.sha256(identity.encode()).hexdigest(),
            "source_ref": source, "result_source_ref": result_refs[0] if result_refs else None,
            "source_refs": refs, "command": str(observation.get("command") or "")[:8192],
            "linkage": "missing_exact_native_result" if call.call_id in unlinked else observation["linkage"],
            "process": {"exit_code": code, "status": "nonzero_exit" if type(code) is int and code != 0
                        else "zero_exit" if type(code) is int else "unknown",
                        "recorded_status": _recorded_status(tool_for(call), linked=call.call_id not in unlinked)},
            "summary": {"status": summary.get("status", "unknown"), "runner": summary.get("runner"),
                        "counts": summary.get("counts"), "reason": summary.get("reason")},
            "typed_tests": typed, "verification_state": state, "revision_binding": binding,
            "independent_artifact": {"status": "not_supplied", "source_refs": []},
            "official_result": {"status": "not_established", "basis": "recorded_evidence_only"},
            "reason_codes": list(binding["reason_codes"]),
        })
        if include_evaluator_receipts:
            rows[-1]["evaluator_receipt"] = evaluator_receipt(call, result, state, typed, summary)
        if include_tool_locations:
            rows[-1]["_tool_locations"] = (tool_location(call), tool_location(result))
    return {"schema_version": 1,
        "scope": {"total_source_steps": len(steps), "copied_steps_excluded": sum(is_copied_context(step) for step in steps),
                  "total_rows": len(observations), "returned_rows": len(rows), "rows_truncated": len(observations) - len(rows)},
        "rows": rows, "coverage": coverage,
        "limitations": ["Revision links describe compatible recorded operation state; repository contents were not independently checked.",
            "Process exits, parsed runner summaries and typed test records remain separate observations.",
            "Dirty or unknown workspace state cannot establish which committed revision was tested.",
            "Recorded artifact hashes are assertions in the source, not validated independent scorer artifacts.",
            "External scorer artifacts need a separately validated snapshot and operation binding; no such artifact was supplied.",
            "Recorded tests do not establish official task success, causal coverage of an edit, or execution of unrecorded checks."]}
