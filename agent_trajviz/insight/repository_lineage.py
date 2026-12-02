"""Source-bound file observations and patch lineage from a saved recording."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
from importlib.resources import files
import json
import re
from typing import TYPE_CHECKING, Any, TypeGuard, cast

from ..awe._engine.trajectory import EDIT, PLAN, READ, SEARCH, WRITE, _codex_result_parts
from ..awe._engine.verification import tool_observations
from ..awe.inspection import _projection
from .execution_capture import matching_codex_result_fields
from .native_evidence import get_field_evidence
from .repository_evidence import _request_owner
from .repository_evolution import (
    MAX_FRAGMENTS,
    MAX_PATHS,
    MAX_PREVIEW,
    MAX_SCAN_STEPS,
    MAX_SOURCE_FRAGMENT,
    _alias,
    _conflicting_exit_codes,
    _conflicting_receipt_identity,
    _fragment,
    _patch,
    _ref,
    _scope,
    json_bytes,
)
from .task_evidence import _recorded_outcome, evidence_context
from .tasks import build_task_usage_ledger

if TYPE_CHECKING:
    from ..api import Trajectory

MAX_ROWS = 2000
MAX_PAGE = 200
_MAX_PATH = 4096
_MAX_LINES = 4096
_KINDS = ("file_version", "hunk", "rename", "revert", "commit")
_PATH_KEYS = ("file_path", "filePath", "path", "filename")
_OID = r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})"
_REVERT = re.compile(r"git revert(?: --no-edit)? (" + _OID + r")")
_OID_OUTPUT = re.compile(r"(" + _OID + r")(?:\r?\n)?")
_GIT_COMMIT = re.compile(
    r"""git commit(?: -a)? (?:-m|-am|--message) (?:'([^'\r\n]+)'|"([^"$`\\\r\n]+)"|([A-Za-z0-9_.,:/+-]+))"""
)
_GIT_RECEIPT = re.compile(r"\[(?:[A-Za-z0-9._/-]+|detached HEAD)(?: \(root-commit\))? ([0-9a-f]{7,64})\] (.+)")
_GIT_AUTHOR = re.compile(r" Author: [^<>\r\n]+ <[^<>\r\n]+>")
_GIT_DATE = re.compile(
    r" Date: +(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)"
    r" +[0-9]{1,2} [0-9]{2}:[0-9]{2}:[0-9]{2} [0-9]{4} [+-][0-9]{4}"
)
_GIT_CHANGE_SUMMARY = re.compile(
    r" [1-9][0-9]* files? changed(?:, [1-9][0-9]* insertions?\(\+\))?(?:, [1-9][0-9]* deletions?\(-\))?"
)
_SHELL_TOOLS = {"bash", "shell", "exec_command"}
_HUNK_RANGE = re.compile(r"^@@ -(\d{1,9})(?:,(\d{1,9}))? \+(\d{1,9})(?:,(\d{1,9}))? @@(?:.*)$")
_GIT_HEADER = re.compile(r"^diff --git a/([^\s\\\"]+) b/([^\s\\\"]+)$")


def _digest(value: str) -> tuple[str, int]:
    encoded = value.encode("utf-8", "surrogatepass")
    return hashlib.sha256(encoded).hexdigest(), len(encoded)


def _path(value: object) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= _MAX_PATH and not any(
        ord(char) < 32 or 0xD800 <= ord(char) <= 0xDFFF for char in value
    ) else None


def _small_text(value: object) -> TypeGuard[str]:
    return isinstance(value, str) and len(value) <= MAX_SOURCE_FRAGMENT


def _result_key(tool: dict[str, Any]) -> tuple[str, int] | None:
    """Identify one native result record, ignoring an individual tool's call ID."""
    refs = get_field_evidence(tool, "tool_outputs", tool=True)["source_refs"]
    if len(refs) != 1:
        return None
    source = refs[0]
    index = source.get("raw_index")
    locator = source.get("member_id") or source.get("session_id") or source.get("trajectory_id")
    return (locator, index) if isinstance(locator, str) and type(index) is int else None


def _result_status(format_id: str, tool: dict[str, Any], result: Any) -> tuple[Any, str]:
    if (get_field_evidence(tool, "tool_outputs", tool=True)["status"] not in {"observed", "derived"}
            or _conflicting_receipt_identity(tool, "tool_inputs") or _conflicting_receipt_identity(tool, "tool_outputs")):
        return None, "unknown"
    if format_id == "codex" and not {"tool_outputs", "tool_outcomes"}.issubset(matching_codex_result_fields(tool)):
        return None, "unknown"
    if result is None or _conflicting_exit_codes(tool, result):
        return result, "unknown"
    return result, _recorded_outcome(tool, result)


_NativePoint = tuple[str, int, int | None, str]


def _git_point(tool: dict[str, Any], field: str) -> _NativePoint | None:
    fact = get_field_evidence(tool, field, tool=True)
    refs = fact["source_refs"]
    if fact["status"] not in {"observed", "derived"} or len(refs) != 1:
        return None
    source = refs[0]
    locator = source.get("member_id") or source.get("session_id") or source.get("trajectory_id")
    index, part, call = source.get("raw_index"), source.get("part_index"), source.get("call_id")
    if not isinstance(locator, str) or not locator or type(index) is not int:
        return None
    if not isinstance(call, str) or not call or call != tool.get("tool_id"):
        return None
    return locator, index, part, call


def _git_points(tool: dict[str, Any], receipts: Counter[_NativePoint]) -> tuple[_NativePoint, _NativePoint] | None:
    call = _git_point(tool, "tool_inputs")
    result = _git_point(tool, "tool_outputs")
    if call is None or result is None or result != _git_point(tool, "tool_outcomes") or receipts[result] != 1:
        return None
    if call[0] != result[0] or call[1] > result[1] or (call[1] == result[1] and call != result):
        return None
    return call, result


def _git_stdout(format_id: str, tool: dict[str, Any], metadata: Mapping[str, Any]) -> str | None:
    output = tool.get("output")
    if (not _small_text(output) or metadata.get("truncated") is True or metadata.get("output_truncated") is True
            or metadata.get("interrupted") is True or metadata.get("backgroundTaskId")):
        return None
    if format_id == "codex" and metadata.get("native_tool_name") == "exec_command":
        header, body = _codex_result_parts(output)
        if header != body:
            return body
    return output


def _claude_git_result(tool: dict[str, Any], metadata: Mapping[str, Any], result: Any) -> bool:
    return (result is not None and tool.get("status") == "success" and metadata.get("interrupted") is False
            and metadata.get("stderr") == "" and isinstance(metadata.get("stdout"), str)
            and metadata.get("truncated") is not True and metadata.get("output_truncated") is not True
            and not metadata.get("backgroundTaskId") and metadata.get("isImage") is not True
            and metadata["stdout"] == tool.get("output") and not _conflicting_exit_codes(tool, result)
            and get_field_evidence(tool, "tool_outcomes", tool=True)["basis"] == "claude-code.tool_result_status")


def _created_oid(stdout: str, message: str | None, *, reverting: bool) -> str | None:
    lines = stdout.splitlines()
    if len(lines) < 2 or (receipt := _GIT_RECEIPT.fullmatch(lines[0])) is None:
        return None
    summary = 1
    for optional in (_GIT_AUTHOR, _GIT_DATE):
        if summary < len(lines) and optional.fullmatch(lines[summary]):
            summary += 1
    if summary == len(lines) or _GIT_CHANGE_SUMMARY.fullmatch(lines[summary]) is None:
        return None
    # Multiple commit-looking headers leave the result ambiguous.
    if any(_GIT_RECEIPT.fullmatch(line) for line in lines[summary + 1:]):
        return None
    oid, subject = receipt.groups()
    if reverting:
        return oid if subject.startswith('Revert "') and subject.endswith('"') else None
    return oid if message is None or subject == message else None


def _creation_identity(oid: str, target: str | None) -> dict[str, Any]:
    # A 40-character commit summary can still be abbreviated in a SHA-256
    # repository. An exact HEAD response, unlike the human summary, resolves it.
    full = len(oid) == 64
    return {"oid": oid, "relationship": "created_by_recorded_revert" if target else "created_by_recorded_commit",
            "identity_basis": "full_receipt" if full else "abbreviated_receipt",
            "abbreviated_oid": None if full else oid, "reverted_oid": target,
            "head_source_ref": None, "head_result_source_ref": None}


def _complete_read(metadata: Mapping[str, Any], path: str) -> str | None:
    file = metadata.get("file")
    if (not isinstance(file, Mapping) or file.get("filePath") != path
            or metadata.get("truncated") is True or file.get("truncated") is True):
        return None
    content, start, count, total = (file.get(key) for key in ("content", "startLine", "numLines", "totalLines"))
    if (not _small_text(content) or type(start) is not int or type(count) is not int or type(total) is not int
            or start != 1 or count != total or total < 0):
        return None
    if content == "":
        return content if total in {0, 1} else None
    return content if content.count("\n") + 1 == total else None


def _structured_hunk(path: str, value: object) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        return None
    coordinates = [value.get(key) for key in ("oldStart", "oldLines", "newStart", "newLines")]
    if any(type(item) is not int or not 0 <= item <= 10**9 for item in coordinates):
        return None
    old_start, old_count, new_start, new_count = coordinates
    if (old_count and not old_start) or (new_count and not new_start):
        return None
    lines = value.get("lines")
    if not isinstance(lines, list) or len(lines) > _MAX_LINES or not all(isinstance(line, str) for line in lines):
        return None
    if sum(len(line) + 1 for line in lines) > MAX_SOURCE_FRAGMENT:
        return None
    old, new = [], []
    for line in lines:
        marker = line[:1]
        if marker in {" ", "-"}:
            old.append(line[1:])
        if marker in {" ", "+"}:
            new.append(line[1:])
        if marker not in {" ", "+", "-"} and line != "\\ No newline at end of file":
            return None
    if len(old) != old_count or len(new) != new_count:
        return None
    return _fragment(path, "patch_hunk", "\n".join(old), "\n".join(new), complete=True,
                     old_start=old_start, old_count=old_count, new_start=new_start, new_count=new_count)


def _git_renames(lines: list[str]) -> list[dict[str, str]]:
    """Accept paired Git rename headers within their matching file section."""
    renames: list[dict[str, str]] = []
    headers: list[str] = []
    section = None

    def finish() -> None:
        if section is None or len(headers) != 2:
            return
        old, new = section.groups()
        if old != new and _path(old) and _path(new) and headers == ["rename from " + old, "rename to " + new]:
            renames.append({"from_path": old, "to_path": new, "basis": "recorded_git_rename_header"})

    for line in lines:
        if line.startswith("diff --git "):
            finish()
            section, headers = _GIT_HEADER.fullmatch(line), []
        elif line.startswith(("rename from ", "rename to ")) and section is not None:
            headers.append(line)
        elif line.startswith(("@@", "--- ", "+++ ")):
            finish()
            section, headers = None, []
    finish()
    return renames


def _recorded_patch(body: str) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    fragments, renames = _patch(body)
    lines = body.splitlines()
    ranges = [_HUNK_RANGE.fullmatch(line) for line in lines if line.startswith("@@")]
    if len(ranges) == len(fragments):
        for match, fragment in zip(ranges, fragments, strict=True):
            if match is None or not fragment["complete"]:
                continue
            old_start, old_count, new_start, new_count = (int(item) if item is not None else 1 for item in match.groups())
            if (old_count and not old_start) or (new_count and not new_start):
                fragment.update(complete=False, old_start=None, old_count=None, new_count=None)
            elif (old_start, old_count, new_count) == (fragment["old_start"], fragment["old_count"], fragment["new_count"]):
                fragment["new_start"] = new_start
    git_renames = [] if body.lstrip().startswith("*** Begin Patch") else _git_renames(lines)
    return fragments, [*renames, *git_renames]


def _preimage_id(fragment: dict[str, Any], path: str, version: tuple[str, str] | None) -> str | None:
    if (version is None or fragment["path"] != path or type(fragment["old_start"]) is not int
            or not fragment["complete"]):
        return None
    identifier, content = version
    start, count = fragment["old_start"] - 1, fragment["old_count"]
    if start < 0 or type(count) is not int or count == 0:
        return None
    lines = content.split("\n")
    if start + count > len(lines):
        return None
    return identifier if _digest("\n".join(lines[start:start + count]))[0] == fragment["old_sha256"] else None


def build_repository_lineage(run: Trajectory, *, offset: int = 0, limit: int = 100) -> dict[str, Any]:
    """Page recorded file versions, patch rows and exact revision observations."""
    if type(offset) is not int or offset < 0 or type(limit) is not int or not 1 <= limit <= MAX_PAGE:
        raise ValueError("invalid_repository_lineage_window")
    context = evidence_context(run)
    key = hashlib.sha256(json_bytes(["repository_lineage_v1", run.format, context["identity"]])).hexdigest()[:24]
    steps = [cast("dict[str, Any]", step) for step in run.steps[:MAX_SCAN_STEPS]]
    projection, tools = _projection(run, steps, set())
    receipts = Counter(coordinate for tool in tools.values() if (coordinate := _result_key(tool)) is not None)
    git_receipts = Counter(point for tool in tools.values() if (point := _git_point(tool, "tool_outputs")) is not None)
    rows: list[dict[str, Any]] = []
    counts: Counter[str] = Counter()
    unavailable: set[str] = set()
    previous_versions: dict[tuple[str, str], str] = {}
    inverse_pairs: dict[str, tuple[str, str, dict[str, Any], str, str]] = {}
    preceding_creation: tuple[dict[str, Any], _NativePoint] | None = None
    confirmations: list[tuple[dict[str, Any], dict[str, Any]]] = []
    exact_commit = False
    created_commit = False
    rows_truncated = False

    for _cp, call, _rp, native_result, _linkage in tool_observations(projection):  # type: ignore[no-untyped-call]
        previous_creation, preceding_creation = preceding_creation, None
        native = call.source_ref
        tool = tools.get((native.get("projection_row"), native.get("part")), {})
        position = native["step_position"]
        input_seen = get_field_evidence(tool, "tool_inputs", tool=True)["status"] in {"observed", "derived"}
        arguments = tool.get("input") if input_seen and isinstance(tool.get("input"), Mapping) else {}
        metadata = tool.get("metadata") if isinstance(tool.get("metadata"), Mapping) else {}
        result, status = _result_status(run.format, tool, native_result)
        path_value, path_conflict = _alias(arguments, _PATH_KEYS)
        path = _path(path_value) if not path_conflict else None
        scope = _scope(steps[position], arguments, metadata, native.get("thread_id") or "main")
        call_ref = _ref(context, call, tool)
        result_ref = _ref(context, result, tool, result=True) if result is not None else None
        tool_index = native.get("tool_call_index")
        part_index = native.get("part_index")
        slot = f"tool-{tool_index}" if tool_index is not None else f"part-{part_index}"
        prefix = f"repository:{key}:{position}:{slot}"
        common = {"source_ref": call_ref, "result_source_ref": result_ref, "workspace_scope": scope, "status": status}
        sequence = 0

        def add(kind: str, basis: str, target: str | None, *,
                row_prefix: str = prefix, row_common: dict[str, Any] = common, **payload: Any) -> str:
            nonlocal sequence, rows_truncated
            identifier = f"{row_prefix}:{sequence}"
            sequence += 1
            counts[kind] += 1
            if len(rows) < MAX_ROWS:
                rows.append({"id": identifier, "kind": kind, "basis": basis, "path": target,
                             **row_common, **payload})
            else:
                rows_truncated = True
            return identifier

        name = str(tool.get("tool_name") or call.native_tool).casefold()
        original = None
        file_text, role, basis = None, "", ""
        recorded_receipt = _result_key(tool)
        if run.format == "claude_code" and name in {"read", "edit"} and status == "succeeded" and path:
            if recorded_receipt is None or receipts[recorded_receipt] != 1:
                unavailable.add("ambiguous_native_file_receipt")
            elif name == "read":
                file_text = _complete_read(metadata, path)
                role, basis = "read", "claude_code_complete_read"
                if file_text is None and isinstance(metadata.get("file"), Mapping):
                    unavailable.add("partial_or_invalid_file_read")
            elif metadata.get("userModified") is False and _small_text(metadata.get("originalFile")):
                file_text = metadata["originalFile"]
                role, basis = "before_edit", "claude_code_original_file"
        elif run.format == "opencode" and name == "write" and status == "succeeded" and path:
            content = arguments.get("content")
            if _small_text(content):
                file_text, role, basis = content, "write_payload", "opencode_completed_write_payload"
            elif isinstance(content, str):
                unavailable.add("file_version_limit")
        if file_text is not None and path is not None:
            digest, size = _digest(file_text)
            previous_key = (scope, path) if scope is not None else None
            earlier = previous_versions.get(previous_key) if previous_key is not None else None
            identifier = add("file_version", basis, path, version={"sha256": digest, "byte_size": size,
                "text_preview": file_text[:MAX_PREVIEW], "preview_truncated": len(file_text) > MAX_PREVIEW,
                "role": role, "previous_version_id": earlier})
            if previous_key is not None and not rows_truncated:
                previous_versions[previous_key] = identifier
            if role == "before_edit":
                original = (identifier, file_text)

        native_hunks = metadata.get("structuredPatch")
        if (run.format == "claude_code" and name == "edit" and path and status == "succeeded"
                and recorded_receipt is not None and receipts[recorded_receipt] == 1
                and metadata.get("userModified") is False and isinstance(native_hunks, list)):
            if len(native_hunks) > MAX_FRAGMENTS:
                unavailable.add("hunk_limit")
            for item in native_hunks[:MAX_FRAGMENTS]:
                fragment = _structured_hunk(path, item)
                if fragment is None:
                    unavailable.add("invalid_native_hunk")
                    continue
                add("hunk", "claude_code_structured_patch", path,
                    hunk={**fragment, "before_version_id": _preimage_id(fragment, path, original)})

        patch, patch_conflict = _alias(arguments, ("patch", "patchText", "input"))
        patch_call = name.rsplit(".", 1)[-1] in {"apply_patch", "patch"}
        if patch_conflict and (patch_call or call.canonical_action in {EDIT, WRITE}):
            inverse_pairs.clear()
            unavailable.add("conflicting_patch_aliases")
            continue
        if (patch is not None and (patch_call or call.canonical_action in {EDIT, WRITE})
                and patch[:128].lstrip().startswith(("*** Begin Patch", "diff --git ", "--- "))):
            inverse_pairs.clear()
            if not _small_text(patch):
                unavailable.add("patch_limit")
                continue
            try:
                fragments, renames = _recorded_patch(patch)
            except (ValueError, OverflowError):
                unavailable.add("invalid_patch")
                continue
            if len(fragments) > MAX_FRAGMENTS:
                unavailable.add("hunk_limit")
            if len(renames) > MAX_PATHS:
                unavailable.add("rename_limit")
            targets = [fragment["path"] for fragment in fragments if fragment["path"]]
            targets.extend(rename[field] for rename in renames for field in ("from_path", "to_path"))
            if scope is not None and any(_scope(steps[position], {**arguments, "path": target}, metadata,
                                                native.get("thread_id") or "main") != scope for target in targets):
                common["workspace_scope"] = None
            for fragment in fragments[:MAX_FRAGMENTS]:
                add("hunk", "recorded_patch_input", _path(fragment["path"]),
                    hunk={**fragment, "before_version_id": None})
            for rename in renames[:MAX_PATHS]:
                if _path(rename["from_path"]) and _path(rename["to_path"]):
                    add("rename", rename["basis"], rename["to_path"],
                        rename={field: rename[field] for field in ("from_path", "to_path")})
            continue

        old, conflict_old = _alias(arguments, ("old_string", "oldString", "oldText"))
        new, conflict_new = _alias(arguments, ("new_string", "newString", "newText"))
        if call.canonical_action == EDIT and path:
            earlier_pair = inverse_pairs.pop(path, None)
            if _small_text(old) and _small_text(new) and not (conflict_old or conflict_new):
                if native_hunks is None:
                    identifier = add("hunk", "recorded_edit_pair", path,
                                     hunk={**_fragment(path, "replace", old, new, complete=True), "before_version_id": None})
                    if status == "succeeded" and result_ref is not None and scope is not None and call_ref is not None:
                        if earlier_pair is not None and earlier_pair[0] == scope and (old, new) == (
                                earlier_pair[4], earlier_pair[3]) and old != new:
                            add("revert", "recorded_inverse_fragment", path, revert={"relationship": "inverse_fragment",
                                "requested_commit_oid": None, "inverse_hunk_id": earlier_pair[1], "inverse_source_ref": earlier_pair[2]})
                        inverse_pairs[path] = (scope, identifier, call_ref, old, new)
            elif isinstance(old, str) or isinstance(new, str):
                unavailable.add("edit_pair_incomplete")
        elif call.canonical_action not in {READ, SEARCH, PLAN} or not input_seen or arguments.get("command") or arguments.get("cmd"):
            inverse_pairs.clear()

        command, conflicting_command = _alias(arguments, ("command", "cmd"))
        if (name not in _SHELL_TOOLS or command is None or conflicting_command or len(command) > 512
                or any(field in arguments and not isinstance(arguments[field], str) for field in ("command", "cmd"))):
            continue
        command = command.strip(" \t")
        match = _REVERT.fullmatch(command)
        target = match[1].lower() if match else None
        commit_call = _GIT_COMMIT.fullmatch(command)
        if not (command in {"git commit", "git rev-parse HEAD"} or commit_call or target):
            continue
        native_points = _git_points(tool, git_receipts)
        if (run.format == "claude_code" and status == "unknown" and native_points is not None
                and recorded_receipt is not None and receipts[recorded_receipt] == 1
                and _claude_git_result(tool, metadata, result)):
            status = common["status"] = "succeeded"
        if target is not None:
            add("revert", "recorded_git_revert_request", None, revert={"relationship": "git_revert_request",
                "requested_commit_oid": target, "inverse_hunk_id": None, "inverse_source_ref": None})
        if status != "succeeded" or call_ref is None or result_ref is None:
            continue
        output = _git_stdout(run.format, tool, metadata)
        if output is None:
            continue
        if command == "git rev-parse HEAD":
            oid = _OID_OUTPUT.fullmatch(output)
            if oid is None:
                continue
            head_oid = oid[1].lower()
            exact_commit = True
            add("commit", "recorded_git_head_result", None,
                commit={"oid": head_oid, "relationship": "head_at_recorded_query"})
            if previous_creation is not None and native_points is not None and not rows_truncated:
                creation, prior_result = previous_creation
                head_call = native_points[0]
                value = creation["commit"]
                if (scope is not None and creation["workspace_scope"] == scope and prior_result[0] == head_call[0]
                        and prior_result[1] < head_call[1] and head_oid != value["reverted_oid"]
                        and head_oid.startswith(value["abbreviated_oid"])):
                    confirmations.append((creation, rows[-1]))
            continue
        if native_points is None:
            unavailable.add("native_git_commit_receipt_unavailable")
            continue
        message = next((group for group in commit_call.groups() if group is not None), None) if commit_call else None
        created_oid = _created_oid(output, message, reverting=target is not None)
        if created_oid is None or created_oid == target:
            unavailable.add("native_git_commit_receipt_unavailable")
            continue
        value = _creation_identity(created_oid, target)
        basis = "recorded_git_revert_receipt" if target else "recorded_git_commit_receipt"
        add("commit", basis, None, commit=value)
        created_commit = True
        exact_commit |= value["identity_basis"] == "full_receipt"
        if value["abbreviated_oid"] is not None and not rows_truncated:
            preceding_creation = rows[-1], native_points[1]

    start = min(offset, len(rows))
    page = rows[start:start + limit]
    if page:
        ledger = build_task_usage_ledger(run, context=context)
        owners = {}
        for task in ledger["tasks"]:
            owner = {"id": task["id"], "stable_id": task["stable_id"], "prompt_ref": task["prompt_ref"]}
            for position in task["step_positions"]:
                owners[position] = owner
        for creation, head in confirmations:
            creation_owner = _request_owner(creation, owners)
            if creation_owner is not None and _request_owner(head, owners) is creation_owner:
                creation["commit"].update(oid=head["commit"]["oid"], identity_basis="adjacent_recorded_head",
                                          head_source_ref=head["source_ref"], head_result_source_ref=head["result_source_ref"])
        for row in page:
            row["task"] = _request_owner(row, owners)
    if len(steps) < len(run.steps):
        unavailable.add("source_steps_truncated")
    if not counts["file_version"]:
        unavailable.add("full_file_versions_not_recorded")
    if not exact_commit:
        unavailable.add("exact_commit_identity_not_recorded")
    if not created_commit:
        unavailable.add("created_commit_not_recorded")
    return {"schema_version": 1, "source": context["source"], "rows": page,
            "coverage": {"source_steps": len(run.steps), "scanned_steps": len(steps),
                         **{kind: counts[kind] for kind in _KINDS},
                         "rows_truncated": rows_truncated, "unavailable": sorted(unavailable)},
            "window": {"offset": start, "limit": limit, "total": len(rows),
                       "next_offset": start + limit if start + limit < len(rows) else None},
            "limitations": ["recorded_file_text_not_verified_disk_content", "write_payload_not_confirmed_file_after_state",
                            "prior_observations_do_not_establish_continuous_versions", "patch_rename_is_recorded_assertion",
                            "inverse_fragment_not_git_revert", "git_request_not_commit_creation",
                            "observed_head_not_task_authored_commit", "creation_receipt_not_commit_parent_history"]}


def repository_lineage_schema() -> dict[str, Any]:
    """Return a new copy of the stored repository lineage result schema."""
    resource = files("agent_trajviz").joinpath("schemas", "repository_lineage.schema.json")
    return cast("dict[str, Any]", json.loads(resource.read_text(encoding="utf-8")))
