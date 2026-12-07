"""Shared tool-call failure predicates (single source of truth).

Used by diagnostics, patterns, metrics, charts, and Issues so "failed tool
call" cannot drift across status sets or exit-code handling.
"""

from __future__ import annotations

from typing import Literal

from agent_trajviz.tool_vocab import BASH_TOOL_NAMES, SYSTEM_TOOL_NAMES

from .native_evidence import get_field_evidence
from .shell_cmd import shell_is_match_query

# Union of former metrics/diagnostics/patterns status sets (lowercased).
FAILURE_STATUSES: frozenset[str] = frozenset({
    "error",
    "failed",
    "failure",
    "cancelled",
    "canceled",
    "timeout",
    "timed_out",
})

StepErrorKind = Literal["system", "tool"]


def tool_call_search_miss(tc: dict) -> bool:
    """A completed standalone shell search with exit 1 and no error evidence."""
    meta, args, name = tc.get("metadata"), tc.get("input"), tc.get("tool_name")
    if (str(tc.get("status") or "").lower() not in {"completed", "success", "ok"}
            or not isinstance(name, str) or name not in BASH_TOOL_NAMES or tc.get("error") or tc.get("error_type")
            or not isinstance(meta, dict) or type(meta.get("exit")) is not int or meta["exit"] != 1
            or meta.get("stderr") or meta.get("truncated") or meta.get("_output_observed") is False
            or meta.get("output_available") is False or meta.get("_outcome_observed") is False
            or any(meta.get(key) not in (None, 1) for key in ("exit_code", "exitCode"))
            or not isinstance(args, dict)):
        return False
    fields = meta.get("field_evidence")
    if isinstance(meta.get("_otel"), dict) or isinstance(fields, dict) and "tool_outputs" in fields:
        if get_field_evidence(tc, "tool_outputs", tool=True)["status"] not in {"observed", "derived"}:
            return False
    command, output = args.get("command"), tc.get("output")
    # OpenCode appends an exit notice to the captured output. The absence of
    # diagnostics is significant if the command starts with a directory change.
    return (isinstance(command, str) and isinstance(output, str)
            and output.strip() in {"", "0", "(no output)", "(no output)\nExited with code 1", "0\nExited with code 1"}
            and shell_is_match_query(command))


def tool_call_failed(tc: dict) -> bool:
    """True when a tool call clearly failed (status, exit code, or error fields)."""
    return tool_call_reports_failure(tc) and not tool_call_search_miss(tc)


def tool_call_reports_failure(tc: dict) -> bool:
    """Read the recorder's status and exit markers before interpreting commands."""
    status = str(tc.get("status") or "").lower()
    if status in FAILURE_STATUSES or tc.get("error") or tc.get("error_type"):
        return True
    meta = tc.get("metadata")
    return isinstance(meta, dict) and meta.get("exit") not in (None, 0)


def step_tool_error_count(step: dict) -> int:
    """Correct countable search misses without changing a pinned recording."""
    count = step.get("error_count") or 0
    calls = step.get("tool_calls") or []
    if not count or not calls:
        return count
    reported_errors = [call for call in calls if tool_call_reports_failure(call)]
    if count == len(reported_errors):
        return count - sum(tool_call_search_miss(call) for call in reported_errors)
    return count


def status_failed(status: object) -> bool:
    """True when a bare status *string* names a failure.

    For callers that hold a status in isolation rather than a whole tool-call
    dict (converge canonicalization). Prefer :func:`tool_call_failed` whenever
    the dict is available — it also honours exit codes and error fields, which
    a status alone cannot express.
    """
    return str(status or "").lower() in FAILURE_STATUSES


def step_has_success(step: dict) -> bool:
    """True when the step has at least one tool call that did not fail.

    A step with no tool calls is **not** a success: the recovery walk in
    ``patterns.detect_failure_patterns`` relies on that so a bare text step
    does not count as recovering from an error cluster.
    """
    from .telemetry_quality import tool_field_observed

    return any(tool_field_observed(tc, "tool_outcomes") and not tool_call_failed(tc)
               for tc in step.get("tool_calls") or [])


def tool_call_error_kind(tc: dict) -> StepErrorKind:
    """Classify one failed tool call as scaffold (system) or agentic (tool)."""
    name = tc.get("tool_name")
    if isinstance(name, str) and name in SYSTEM_TOOL_NAMES:
        return "system"
    return "tool"


def step_error_kind(step: dict) -> StepErrorKind | None:
    """Classify a step as system (scaffold) or tool (agentic) failure.

    System: Grep/Read/Write-style primitives, or ``finish == "error"``.
    Tool: Bash, Skill, Task, MCP, custom. Tool wins when both apply.
    See ``SYSTEM_TOOL_NAMES`` for the scaffold set.
    """
    saw_system = False
    for tc in step.get("tool_calls") or []:
        if not tool_call_failed(tc):
            continue
        name = tc.get("tool_name")
        if isinstance(name, str) and name in SYSTEM_TOOL_NAMES:
            saw_system = True
        else:
            return "tool"
    if saw_system:
        return "system"

    finish = step.get("finish") or ""
    if isinstance(finish, str) and finish.strip().lower() == "error":
        return "system"
    # Fallback when tool_calls were not attached but the step was flagged.
    if step_tool_error_count(step) > 0:
        return "tool"
    return None
