"""Task-scoped recorded evidence from an already-loaded session.

This analysis never opens source paths, runs commands, contacts models or
certifies task correctness. References identify loaded rows and recorded calls.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from bisect import bisect_left
from collections import Counter
from types import SimpleNamespace

from ..awe._engine.trajectory import EDIT, READ, RUN_COMMAND, SEARCH, WRITE, plan_items
from ..awe._engine.verification import tool_observations
from ..awe.inspection import _inspect, _parts, _projection
from ..awe.native import _execution_tool
from ..tool_vocab import PLAN_SNAPSHOT_TOOLS, plan_snapshot
from .tasks import _is_child
from .shell_cmd import _shell_segments
from .telemetry_quality import field_observed, tool_field_observed
from .tool_failure import tool_call_failed, tool_call_search_miss

_NEXT = re.compile(r"^(?:next(?: steps?)?|remaining(?: work)?|still to do|下一步|剩余(?:工作|事项))\s*[:：]\s*(.*)$", re.I)

_BLOCKED = re.compile(
    r"^(?:blocked(?:\s+on\b|\s+by\b|\s*[:：])|waiting for (?:your )?(?:approval|permission|credentials)\b"
    r"|requires (?:human )?(?:approval|permission)\b|受阻\s*[:：]|等待(?:批准|授权|凭据))", re.I
)

_NO_FOLLOWUP = re.compile(r"^(?:none|nothing(?: remaining)?|n/a|无|没有)[.。]?$", re.I)

_INCOMPLETE_FINISHES = {
    "aborted", "cancelled", "canceled", "error", "interrupted", "length", "max_tokens", "max_output_tokens",
}

_OPEN_TODO_STATES = {"pending", "in_progress", "in progress", "todo", "blocked"}

_LOCAL_TARGET = r"(?:\./)?[\w-]+(?:[/.][\w-]+)*(?:::[\w.-]+)*"

_LOCAL_CHECK = re.compile(
    rf"(?:(?:python3? -m )?pytest(?: -[qvx])* {_LOCAL_TARGET}(?: {_LOCAL_TARGET}| -[qvx])*"
    rf"|python3? -m unittest(?: -[qv])* {_LOCAL_TARGET}(?: {_LOCAL_TARGET}| -[qv])*"
    rf"|ruff check {_LOCAL_TARGET}(?: {_LOCAL_TARGET})*|git diff --check)"
)

_CHECK_PREFIX = re.compile(r"^(?:run\s+|执行\s*|运行\s*)", re.I)

def _reply(step: dict) -> str:
    if not field_observed(step, "text"):
        return ""
    parts = [part for part in step.get("parts") or [] if isinstance(part, dict) and part.get("type") == "text"]
    if parts:
        return "\n".join(
            part["text"].strip() for part in parts
            if isinstance(part.get("text"), str)
            and not any(part.get(flag) for flag in ("synthetic", "hidden", "redacted", "encrypted"))
            and part.get("observability") != "hidden"
        ).strip()
    return str(step.get("text_preview") or "").strip() if not step.get("parts") else ""

def _latest_plan(steps: list[dict]) -> tuple[int | None, list[dict]]:
    for step in reversed(steps):
        for call in reversed(_parts(step)):
            name = str(call.get("tool_name") or "").lower().rsplit(".", 1)[-1]
            args = call.get("input")
            if (name not in PLAN_SNAPSHOT_TOOLS or not isinstance(args, dict)
                    or not tool_field_observed(call, "tool_inputs") or tool_call_failed(call)):
                continue
            if (snapshot := plan_snapshot(call)) is not None:
                return step.get("index"), plan_items(snapshot)
    return None, []

def _states_blocker(text: str) -> bool:
    """A recorded blocker, not an explicit statement such as "Blocked: none"."""
    match = _BLOCKED.match(text)
    return bool(match) and not _NO_FOLLOWUP.fullmatch(text[match.end():].strip().lstrip(":：").strip())

def _recorded_followup(main_steps: list[dict], reply: str, reply_index: int | None) -> tuple[list[tuple[int | None, str]], bool, bool]:
    followup = []
    blocked = False
    no_remaining = False
    fence = ""
    next_list = False
    for raw_line in reply.splitlines():
        line = raw_line.strip()
        if fence:
            if line.startswith(fence):
                fence = ""
            continue
        if line.startswith(("```", "~~~")):
            fence = line[:3]
            next_list = False
            continue
        bullet = re.match(r"^(?:[-*]|\d+\.)\s+", line)
        line = line[bullet.end():] if bullet else line
        line = line.replace("**", "").strip()
        if _BLOCKED.match(line):
            # "Blocked: none" records no blocker, but it does not say that no
            # other work remains either.
            if _states_blocker(line):
                followup.append((reply_index, line))
                blocked = True
        elif match := _NEXT.match(line):
            note = match[1].strip()
            next_list = not note
            if note:
                no_remaining |= bool(_NO_FOLLOWUP.fullmatch(note))
                followup.append((reply_index, note))
        elif next_list and bullet:
            no_remaining |= bool(_NO_FOLLOWUP.fullmatch(line))
            followup.append((reply_index, line))
        elif line:
            next_list = False

    index, plan = _latest_plan(main_steps)
    for todo in plan:
        status = todo["status"]
        if todo["content"] and status in _OPEN_TODO_STATES:
            followup.append((index, todo["content"]))
            blocked |= status == "blocked" or _states_blocker(todo["content"])
    # The latest reply appears first, so it supplies the citation if it also
    # states a check from the plan. Differently worded "nothing left"
    # statements are one statement, not a conflict.
    unique = {}
    for index, note in followup:
        key = None if _NO_FOLLOWUP.fullmatch(note) else _local_check(note) or " ".join(note.split())
        unique.setdefault(key, (index, note))
    if no_remaining and len(unique) == 1:
        return [], False, False
    return list(unique.values()), blocked, no_remaining

def _local_check(note: str) -> str:
    command = _CHECK_PREFIX.sub("", note).strip().removesuffix(".").strip("`").strip()
    command = " ".join(command.split())
    return command if _LOCAL_CHECK.fullmatch(command) else ""

def _overnight_status(followup: list[tuple[int | None, str]], blocked: bool, conflicting: bool, steps: list[dict], has_work: bool) -> str:
    if conflicting:
        return "review"
    if blocked:
        return "blocked"
    if not followup:
        return "none" if has_work else "review"
    positions = {step.get("index"): position for position, step in enumerate(steps)}
    checks = [(_local_check(note), positions.get(index, 0)) for index, note in followup]
    for check, position in checks:
        if not check:
            return "review"
        # A check attempted after it was proposed may already have run, failed,
        # or produced unknown output. Never call that a fresh candidate.
        for step in steps[position:]:
            for call in _parts(step):
                if not _execution_tool(str(call.get("tool_name") or "")) or not tool_field_observed(call, "tool_inputs"):
                    continue
                args = call.get("input")
                command = (args.get("command") or args.get("cmd")) if isinstance(args, dict) else None
                if isinstance(command, str) and " ".join(command.split()) == check:
                    return "review"
    return "candidate"


def evidence_context(run) -> dict:
    """Shared source identity and global Workflow uniqueness for this snapshot."""
    digest = getattr(run, "sha256", None)
    identity_basis = "loaded_source_hash"
    if not isinstance(digest, str) or not digest:
        body = json.dumps(run.steps, sort_keys=True, ensure_ascii=True, default=str)
        digest = hashlib.sha256(body.encode("utf-8")).hexdigest()
        identity_basis = "normalized_snapshot_hash"
    return {
        "source": {
            "format": str(getattr(run, "format", "unknown")),
            "name": str(getattr(run, "source", "") or "Loaded session").replace("\\", "/").rsplit("/", 1)[-1],
            "sha256": getattr(run, "sha256", None), "identity_basis": "loaded_snapshot",
        },
        "identity": digest, "stable_id_basis": identity_basis,
        "indices": Counter(step.get("index") for step in run.steps if type(step.get("index")) is int),
        "steps": run.steps,
    }


def source_reference(context: dict, position: int | None, row: dict | None = None) -> dict | None:
    """Reference an original row, without inventing a unique Workflow index."""
    if type(position) is not int or not 0 <= position < len(context["steps"]):
        return None
    step = context["steps"][position]
    index = step.get("index")
    row = row or {}
    ref = {
        "step_position": position,
        "workflow_index": index if type(index) is int and context["indices"][index] == 1 else None,
        "session_id": step.get("session_id") or None,
        "thread_id": row.get("thread_id") or step.get("agent") or step.get("session_id") or "main",
        "message_id": step.get("message_id") or step.get("id") or None,
        "raw_index": step.get("raw_index") if type(step.get("raw_index")) is int else None,
        "part_index": row.get("part_index"), "tool_call_index": row.get("tool_call_index"),
        "call_id": row.get("call_id"),
    }
    metadata = step.get("_atif")
    if isinstance(metadata, dict):
        ref["trajectory_id"] = metadata.get("trajectory_id") or None
        pointer = metadata.get("step_pointer")
        if isinstance(pointer, str):
            ref["json_pointer"] = pointer
            member = metadata.get("archive_member_id")
            if isinstance(member, str) and 0 < len(member) <= 4096:
                ref["member_id"] = member
        if isinstance(step.get("thread_id"), str):
            ref["thread_id"] = step["thread_id"]
    return ref


def _identity(context: dict, kind: str, ref: dict, suffix: str = "") -> str:
    values = [context["identity"], kind, ref, suffix]
    return kind + ":" + hashlib.sha256(json.dumps(values, sort_keys=True, ensure_ascii=True).encode()).hexdigest()[:24]


def task_identity(context: dict, prompt_position: int) -> str:
    return _identity(context, "task", source_reference(context, prompt_position) or {})


def _referenced_row(context: dict, row: dict, kind: str) -> dict:
    result = copy.deepcopy(row)
    # Inspection positions belong to the task-local projection. Tasks already
    # maps its synthetic indices back to full-snapshot SourceRefs below; retain
    # that public contract rather than leaking coordinates from another scope.
    for key in ("step_position", "result_step_position", "recovery_step_position", "step_positions"):
        result.pop(key, None)
    ref = source_reference(context, row.get("workflow_index"), row)
    result["source_ref"] = ref
    result["id"] = _identity(context, kind, ref or {}, str(row.get("command") or ""))
    result["workflow_index"] = ref["workflow_index"] if ref else None
    if "result_workflow_index" in result:
        result_ref = source_reference(context, row.get("result_workflow_index"))
        result["result_source_ref"] = result_ref
        result["result_workflow_index"] = result_ref["workflow_index"] if result_ref else None
    if "recovery_workflow_index" in result:
        recovery_ref = source_reference(context, row.get("recovery_workflow_index"))
        result["recovery_source_ref"] = recovery_ref
        result["recovery_workflow_index"] = recovery_ref["workflow_index"] if recovery_ref else None
    if "step_indices" in result:
        result["source_refs"] = [source_reference(context, p) for p in row["step_indices"]]
        result["step_indices"] = [ref["workflow_index"] for ref in result["source_refs"]
                                  if ref and ref["workflow_index"] is not None]
    return result


def _recorded_outcome(tool: dict, result=None) -> str:
    if not tool_field_observed(tool, "tool_outcomes"):
        return "unknown"
    if tool_call_failed(tool):
        return "failed"
    if tool_call_search_miss(tool):
        return "succeeded"
    meta = tool.get("metadata") if isinstance(tool.get("metadata"), dict) else {}
    code = meta.get("exit_code", meta.get("exitCode", meta.get("exit")))
    if type(code) is not int and result is not None:
        code = result.args.get("exit_code")
    if type(code) is int:
        return "succeeded" if code == 0 else "failed"
    # A shell API response can be complete while the actual process runs on.
    if _execution_tool(str(tool.get("tool_name") or "")):
        return "unknown"
    return "succeeded" if str(tool.get("status") or "").lower() in {"success", "completed"} else "unknown"


def _file_evidence(context: dict, projected) -> list[dict]:
    trajectory, tools = projected
    files = {}
    for _cp, call, _rp, result, _linkage in tool_observations(trajectory):
        action = call.canonical_action
        if action == RUN_COMMAND and call.files:
            action = READ
        if action not in {READ, EDIT, WRITE, SEARCH}:
            continue
        native = call.source_ref
        tool = tools.get((native.get("projection_row"), native.get("part")), {})
        ref = source_reference(context, native.get("workflow_index"), {
            "part_index": native.get("part_index"), "tool_call_index": native.get("tool_call_index"),
            "call_id": native.get("native_call_id"), "thread_id": native.get("thread_id"),
        })
        for path in dict.fromkeys(call.files):
            if not isinstance(path, str) or not path or not ref:
                continue
            row = files.setdefault(path, {
                "path": path, "actions": [], "events": [], "step_positions": [], "step_indices": [],
                "first_step": None, "last_step": None, "attempts": 0, "succeeded": 0, "failed": 0, "unknown": 0,
            })
            status = _recorded_outcome(tool, result)
            row["events"].append({"id": _identity(context, "file", ref, path), "action": action,
                                  "tool_name": call.native_tool, "recorded_outcome": status, "source_ref": ref})
            row["attempts"] += 1
            row[status] += 1
            if action not in row["actions"]:
                row["actions"].append(action)
            if ref["step_position"] not in row["step_positions"]:
                row["step_positions"].append(ref["step_position"])
            if ref["workflow_index"] is not None and ref["workflow_index"] not in row["step_indices"]:
                row["step_indices"].append(ref["workflow_index"])
    for row in files.values():
        row["first_step"] = row["step_indices"][0] if row["step_indices"] else None
        row["last_step"] = row["step_indices"][-1] if row["step_indices"] else None
    return list(files.values())


def _test_outcome(tests: list[dict]) -> dict:
    passed = failed = reported = contradictions = 0
    for row in tests:
        counts = row.get("counts")
        if row.get("summary_status") != "reported" or not isinstance(counts, dict):
            continue
        reported += 1
        has_failures = any(type(counts.get(key)) is int and counts[key] > 0 for key in ("failed", "errors"))
        has_passes = type(counts.get("passed")) is int and counts["passed"] > 0 and not has_failures
        failed += has_failures
        passed += has_passes
        code = row.get("exit_code")
        contradictions += (has_failures and code == 0) or (has_passes and type(code) is int and code != 0)
    status = ("not_recorded" if not tests else "contradictory" if contradictions else
              "mixed" if passed and failed else "reported_failures" if failed else
              "reported_passes" if passed else "unknown")
    return {"status": status, "runs": len(tests), "reported_summaries": reported,
            "passed_summaries": passed, "failed_summaries": failed,
            "unknown_summaries": len(tests) - reported, "contradictory_runs": contradictions}


def _test_targets(command: str) -> list[str]:
    """Named pytest operands before redirects; option values are not paths."""
    short_values = {"-k", "-m", "-c", "-o", "-p", "-n", "-W", "-r"}
    values = short_values | {
        "--override-ini", "--rootdir", "--confcutdir", "--basetemp", "--junitxml", "--junit-xml", "--log-file",
        "--capture", "--tb", "--durations", "--durations-min", "--import-mode", "--color", "--code-highlight",
        "--cov", "--cov-report", "--cov-config", "--maxfail", "--ignore", "--ignore-glob", "--deselect",
        "--numprocesses", "--dist"}
    flags = {"--disable-warnings", "--no-header", "--no-summary", "--strict-markers", "--strict-config",
             "--lf", "--ff", "--last-failed", "--failed-first", "--pyargs"}
    targets = []
    for segment in _shell_segments(command):
        # Shell redirection and heredoc bodies are not pytest operands. A
        # redirect ends its own command's operands. Heredoc bodies lex as later
        # segments, so a heredoc (or here-string) ends all parsing and a body
        # line cannot masquerade as another test command. Quoted angle
        # brackets are conservatively treated the same way; missing a target
        # is safer than inventing one.
        heredoc = any("<<" in value for value in segment)
        redirect = next((i for i, value in enumerate(segment) if "<" in value or ">" in value), None)
        segment = segment[:redirect] if redirect is not None else segment
        head = segment[0].replace("\\", "/").rsplit("/", 1)[-1].lower() if segment else ""
        if head in {"pytest", "pytest.exe"}:
            args = segment[1:]
        elif re.fullmatch(r"(?:python|python3|pypy3?)(?:\.\d+)*(?:\.exe)?", head) and segment[1:3] == ["-m", "pytest"]:
            args = segment[3:]
        else:
            if heredoc:
                break
            continue
        i = 0
        while i < len(args):
            value = args[i]
            option, separator, _operand = value.partition("=")
            if value == "--":
                targets.extend(args[i + 1:])
                break
            if option in values:
                i += 1 if separator else 2
            elif (value in flags or re.fullmatch(r"-[qvxsl]+", value)
                  or (value[:2] in short_values and len(value) > 2)):  # Attached value: -ra, -n4.
                i += 1
            elif value.startswith("--") and separator:
                i += 1  # An inline value cannot consume the following operand.
            elif value.startswith("-"):
                break  # An unknown option may consume the following operand.
            else:
                targets.append(value)
                i += 1
        if heredoc:
            break
    return list(dict.fromkeys(targets))


def _link_files_and_tests(files: list[dict], tests: list[dict]) -> None:
    """Link recorded targets and earlier attempts, without claiming coverage."""
    def target_path(value):
        return value.partition("::")[0].replace("\\", "/").removeprefix("./")

    writes = [{"path": row["path"], "source_ref": event["source_ref"],
               "recorded_outcome": event["recorded_outcome"], "relation": "earlier_recorded_task_write"}
              for row in files for event in row["events"] if event["action"] in {EDIT, WRITE}]
    writes.sort(key=lambda event: event["source_ref"]["step_position"])
    write_positions = [event["source_ref"]["step_position"] for event in writes]
    for test in tests:
        targets = _test_targets(test.get("command") or "")
        test["test_targets"] = targets
        test["target_basis"] = "recorded_pytest_operands" if targets else "not_extracted"
        test["revision_status"] = "not_recorded"
        test["lineage_basis"] = "record_order_within_task"
        test_position = (test.get("source_ref") or {}).get("step_position")
        stop = bisect_left(write_positions, test_position) if type(test_position) is int else 0
        test["preceding_writes"] = writes[max(0, stop - 64):stop]
        test["preceding_writes_truncated"] = stop > 64
    for row in files:
        links = []
        first_write = min((event["source_ref"]["step_position"] for event in row["events"]
                           if event["action"] in {EDIT, WRITE}), default=None)
        for test in tests:
            named = target_path(row["path"]) in {target_path(t) for t in test["test_targets"]}
            position = test["source_ref"].get("step_position")
            prior = first_write is not None and type(position) is int and first_write < position
            if named or prior:
                links.append({"source_ref": test["source_ref"],
                              "relation": "named_test_target" if named else "later_recorded_task_test"})
        row["related_tests"] = links[:64]
        row["related_tests_truncated"] = len(links) > 64


def build_task_evidence(run, task: dict, *, context: dict | None = None) -> dict:
    """A machine-readable evidence ledger scoped to one causally owned task."""
    context = context if context is not None else evidence_context(run)
    steps = [{**copy.deepcopy(run.steps[position]), "index": position} for position in task["step_positions"]]
    snapshot = SimpleNamespace(steps=steps, source=getattr(run, "source", None),
                               sha256=getattr(run, "sha256", None), format=getattr(run, "format", "unknown"))
    # Project once; inspection and file evidence only read the projection.
    # Task positions are unique, so every index is an allowed Workflow link.
    projected = _projection(snapshot, steps, {step["index"] for step in steps})
    inspection = _inspect(snapshot, projected)
    files = _file_evidence(context, projected)
    tests = [_referenced_row(context, row, "test") for row in inspection["tests"]]
    _link_files_and_tests(files, tests)
    failures = [_referenced_row(context, row, "failure") for row in inspection["failures"]]
    recovery = [_referenced_row(context, row, "recovery") for row in inspection["recovery"]]
    main_steps = [step for step in steps if step.get("role") == "assistant" and not _is_child(step)]
    replies = [(step, text) for step in main_steps if (text := _reply(step))]
    reply_step, reply = replies[-1] if replies else ({}, "")
    reply_position = reply_step.get("index")
    latest_reply = {"text": reply, "source_ref": source_reference(context, reply_position)} if reply else None
    # A truncated response can end in a valid-looking command. Keep its text
    # for inspection without treating it as a completed handoff.
    finish = main_steps[-1].get("finish") if main_steps else None
    incomplete = isinstance(finish, str) and finish.strip().lower() in _INCOMPLETE_FINISHES
    handoff = latest_reply if main_steps and reply_step is main_steps[-1] and not incomplete else None
    followup, blocked, conflicting = _recorded_followup(main_steps, handoff["text"] if handoff else "", reply_position)
    status = _overnight_status(followup, blocked, conflicting, steps, bool(main_steps or inspection["summary"]["tool_calls"]))
    if incomplete and status != "blocked":
        status = "review"
    summary = dict(inspection["summary"])
    summary.update(files=len(files), write_targets=sum(bool({EDIT, WRITE}.intersection(row["actions"])) for row in files),
                   tool_failures=len(failures))
    return {
        "source": dict(context["source"]), "summary": summary, "files": files, "tests": tests,
        "failures": failures, "recovery": recovery, "latest_reply": latest_reply, "handoff": handoff,
        "outcome": {"status": "not_established", "official_result": {
            "status": "not_recorded", "basis": "No independent per-task evaluator artifact was supplied."},
            "agent_statement": latest_reply, "tests": _test_outcome(tests)},
        "followup": [{"text": text, "source_ref": source_reference(context, position),
                      "command": _local_check(text) or None} for position, text in followup],
        "advisory": {"status": status, "reason_code": {
            "candidate": "recorded_local_checks_require_review",
            "review": "incomplete_response" if incomplete else "scope_or_prerequisites_need_review",
            "blocked": "recorded_blocker", "none": "no_explicit_remaining_work",
        }[status], "execution": "not_run"},
        "coverage": inspection["coverage"],
        "limitations": [*inspection["limitations"],
                        "Successful file-tool results describe recorded attempts, not independently verified filesystem changes.",
                        "Agent completion statements and passing test summaries do not establish official task success.",
                        "A test recorded after a write attempt does not prove that it covered that file or ran against its changed revision.",
                        "Overnight guidance is advisory; even local checks can execute arbitrary project code and require review."],
    }
