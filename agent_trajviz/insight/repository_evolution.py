"""Bounded recorded change fragments, without reading or reconstructing a repository."""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import ntpath
import posixpath
import re
import shlex
from typing import TYPE_CHECKING, Any, cast

from ..awe._engine.diffutil import parse_unified_diff
from ..awe._engine.trajectory import EDIT, PLAN, READ, SEARCH, WRITE
from ..awe._engine.verification import tool_observations
from ..awe.inspection import _projection
from .execution_capture import matching_codex_result_fields
from .native_evidence import get_field_evidence, is_copied_context
from .task_evidence import _recorded_outcome, evidence_context, source_reference
from .telemetry_quality import tool_field_observed

if TYPE_CHECKING:
    from ..api import Trajectory

# Every scanned change stays pageable, as in verification lineage.
MAX_ROWS = 10_000
MAX_SCAN_STEPS = 10_000
MAX_PATHS = 32
MAX_FRAGMENTS = 16
MAX_SOURCE_FRAGMENT = 65_536
MAX_PREVIEW = 2048
_FILE = re.compile(r"^\*\*\* (Update|Add|Delete) File: (.+)$")
_APPLY_PATCH = ("apply_patch", "applypatch")
_HEREDOC = re.compile(r"[ \t\n]*(?:apply_patch|applypatch)[ \t]*<<(-?)[ \t]*(?:'(\w+)'|\"(\w+)\"|(\w+))[ \t]*\n")
# shlex.join leaves a safe word bare and single-quotes any other, writing ' as '"'"'.
_SHELL_WORD = re.compile(r"""[\w@%+=:,./-]+|'[^']*(?:'"'"'[^']*)*'""", re.ASCII)


def _text(value: object, maximum: int = 512) -> str | None:
    return value if isinstance(value, str) and 0 < len(value) <= maximum else None


def _fragment(path: str | None, kind: str, old: str | None, new: str | None, *, complete: bool,
              old_start: int | None = None, old_count: int | None = None,
              new_start: int | None = None, new_count: int | None = None) -> dict[str, Any]:
    return {"path": path, "kind": kind,
            "old_text": old[:MAX_PREVIEW] if old is not None else None,
            "new_text": new[:MAX_PREVIEW] if new is not None else None,
            "old_sha256": hashlib.sha256(old.encode("utf-8", "surrogatepass")).hexdigest() if old is not None else None,
            "new_sha256": hashlib.sha256(new.encode("utf-8", "surrogatepass")).hexdigest() if new is not None else None,
            "complete": complete, "preview_truncated": any(len(value) > MAX_PREVIEW for value in (old, new) if value is not None),
            "old_start": old_start, "old_count": old_count, "new_start": new_start, "new_count": new_count,
            "inverse_of_row_id": None}


def _alias(arguments: Mapping[str, Any], keys: tuple[str, ...]) -> tuple[str | None, bool]:
    values = [arguments[key] for key in keys if isinstance(arguments.get(key), str)]
    return (values[0] if values else None), any(value != values[0] for value in values[1:])


def _edit_pairs(arguments: Mapping[str, Any]) -> tuple[list[tuple[str, str]], str | None]:
    """Every recorded MultiEdit pair in order, or why none is selected; never a partial set."""
    edits = arguments.get("edits")
    pairs = []
    for edit in edits if isinstance(edits, list) else ():
        if not isinstance(edit, Mapping):
            return [], "edit_content_not_recorded"
        old, conflict_old = _alias(edit, ("old_string", "oldString", "oldText"))
        new, conflict_new = _alias(edit, ("new_string", "newString", "newText"))
        if conflict_old or conflict_new:
            return [], "conflicting_edit_aliases"
        if old is None or new is None:
            return [], "edit_content_not_recorded"
        pairs.append((old, new))
    return pairs, None if pairs else "edit_content_not_recorded"


def _custom_patch(body: str, exact: bool = True) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    fragments: list[dict[str, Any]] = []
    renames: list[dict[str, str]] = []
    path = None
    old: list[str] = []
    new: list[str] = []
    active = implicit = False
    valid = True
    complete = exact and body.strip().startswith("*** Begin Patch") and body.strip().endswith("*** End Patch")

    def finish() -> None:
        # Codex applies an update whose first chunk has no "@@" header. That
        # implicit chunk is a hunk only once it records a line.
        if active and path is not None and (old or new or not implicit):
            fragments.append(_fragment(path, "patch_hunk", "\n".join(old), "\n".join(new), complete=complete and valid))

    for line in body.splitlines():
        match = _FILE.fullmatch(line)
        if match:
            finish()
            path = _text(match[2])
            old, new, active, implicit, valid = [], [], match[1] != "Delete", match[1] == "Update", True
        elif line.startswith("*** Move to: "):
            target = _text(line[len("*** Move to: "):])
            if path and target:
                renames.append({"from_path": path, "to_path": target, "basis": "recorded_patch_move"})
        elif line.startswith("@@"):
            finish()
            old, new, active, implicit, valid = [], [], True, False, True
        elif line in {"*** Begin Patch", "*** End Patch", "*** End of File"}:
            continue
        elif implicit and not old and not new and not line.strip():
            continue  # Codex skips blank lines before an update's first chunk.
        elif active:
            if line.startswith(("-", " ")):
                old.append(line[1:])
            if line.startswith(("+", " ")):
                new.append(line[1:])
            if not line.startswith(("-", "+", " ")):
                valid = False
    finish()
    return fragments, renames


def _patch(
    body: str, exact: bool = True, *, include_new_ranges: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    if body.lstrip().startswith("*** Begin Patch"):
        return _custom_patch(body, exact)
    fragments = []
    for file in parse_unified_diff(body):
        for hunk in file.hunk_contents:
            complete = hunk["complete"]
            old_start, new_start = hunk["old_start"], None
            if include_new_ranges:
                if (old_start == 0 and hunk["old"]) or (hunk["new_start"] == 0 and hunk["new"]):
                    complete, old_start = False, None
                if complete and exact:
                    new_start = hunk["new_start"]
            fragments.append(_fragment(_text(file.path), "patch_hunk", "\n".join(hunk["old"]),
                                       "\n".join(hunk["new"]), complete=exact and bool(complete),
                                       old_start=old_start, new_start=new_start,
                                       old_count=len(hunk["old"]) if complete else None,
                                       new_count=len(hunk["new"]) if complete else None))
    return fragments, []


def _shell_words(command: str) -> list[str] | None:
    """The argv that shlex.join rendered as this command, which is how the
    Codex loader stores a recorded argv. Other shell text could expand or
    split differently, so it has no exact reading here."""
    words: list[str] = []
    position = 0
    while (match := _SHELL_WORD.match(command, position)) is not None:
        word = match[0]
        words.append(word[1:-1].replace("'\"'\"'", "'") if word.startswith("'") else word)
        position = match.end() + 1
        if command[match.end():position] != " ":
            break
    return words if words and shlex.join(words) == command else None


def _heredoc_patch(script: str) -> tuple[str, bool] | None:
    """The body of a script that is only `apply_patch <<DELIMITER`, and whether it is verbatim."""
    match = _HEREDOC.match(script)
    if match is None:
        return None
    dash, single, double, bare = match.groups()
    lines = script[match.end():].split("\n")
    body = [line.lstrip("\t") if dash else line for line in lines]
    delimiter = single or double or bare
    if delimiter not in body:
        return None
    end = body.index(delimiter)
    if "\n".join(lines[end + 1:]).strip(" \t\n"):
        return None  # Another command follows the patch.
    text = "".join(line + "\n" for line in body[:end])
    # A shell expands an unquoted delimiter's body, and <<- strips leading tabs.
    return text, body[:end] == lines[:end] and not (bare and any(char in text for char in "$`\\"))


def _shell_patch(command: str) -> tuple[str, bool] | None:
    """The body one lone apply_patch receives from this shell command, as an
    argv word or a heredoc inside at most one `bash|sh|zsh -c|-lc` wrapper,
    and whether it is verbatim. A `cd dir &&` prefix stays unparsed, since
    its patch paths would be relative to another directory."""
    if "*** Begin Patch" not in command or not any(name in command for name in _APPLY_PATCH):
        return None
    argv = _shell_words(command)
    if argv and len(argv) == 3 and posixpath.basename(argv[0]) in {"bash", "sh", "zsh"} and argv[1] in {"-c", "-lc"}:
        command = argv[2]
        argv = _shell_words(command)
    found = (argv[1], True) if argv and len(argv) == 2 and argv[0] in _APPLY_PATCH else _heredoc_patch(command)
    return found if found is not None and found[0].lstrip().startswith("*** Begin Patch") else None


def _recorded_patch(arguments: Mapping[str, Any]) -> tuple[str, bool] | None:
    """A recorded patch body, and whether it is exactly the text the tool received."""
    # OpenCode's apply_patch/patch tool records its body as patchText.
    for key in ("patch", "patchText", "input", "command"):
        value = arguments.get(key)
        if isinstance(value, str) and value.lstrip().startswith(("*** Begin Patch", "diff --git ", "--- ")):
            return value, True
    # Codex's shell tools keep an apply_patch body only inside the command.
    for key in ("command", "cmd"):
        value = arguments.get(key)
        if isinstance(value, str) and (found := _shell_patch(value)) is not None:
            return found
    return None


def _scope(step: Mapping[str, Any], arguments: Mapping[str, Any], metadata: Mapping[str, Any], thread: str) -> str | None:
    if not _text(thread, 4096):
        return None
    directory_fields = ((arguments, "workdir"), (arguments, "cwd"), (metadata, "cwd"), (step, "cwd"))
    directories = [record[key] for record, key in directory_fields if record.get(key)]
    if not directories or any(not _text(value, 4096) for value in directories):
        return None
    windows = bool(re.match(r"^[A-Za-z]:[/\\]", directories[0]))
    path_module = ntpath if windows else posixpath
    if any(not path_module.isabs(value) for value in directories):
        return None
    normalized = [path_module.normcase(path_module.normpath(value)) for value in directories]
    if len(set(normalized)) != 1:
        return None
    cwd = normalized[0]
    for key in ("file_path", "filePath", "path", "filename", "notebook_path"):
        value = arguments.get(key)
        if not _text(value, 4096):
            continue
        target = path_module.normcase(path_module.normpath(path_module.join(cwd, value)))
        try:
            if path_module.commonpath([cwd, target]) != cwd:
                return None
        except ValueError:
            return None
    identities = {}
    for key in ("workspace_id", "worktree_id", "repository_id", "repo_id"):
        values = [record[key] for record in (step, arguments, metadata) if key in record]
        if any(not _text(value, 4096) for value in values) or len(set(values)) > 1:
            return None
        if values:
            identities[key] = values[0]
    return "recorded:" + hashlib.sha256(json_bytes([cwd, thread, identities])).hexdigest()[:24]


def json_bytes(value: object) -> bytes:
    import json

    return json.dumps(value, ensure_ascii=True, separators=(",", ":")).encode()


def _ref(context: dict[str, Any], event: Any, tool: dict[str, Any], *, result: bool = False) -> dict[str, Any] | None:
    native = event.source_ref
    position = native.get("step_position")
    reference = source_reference(context, position, {
        "part_index": native.get("part_index"), "tool_call_index": native.get("tool_call_index"),
        "call_id": native.get("native_call_id"), "thread_id": native.get("thread_id"),
    })
    if reference is not None:
        refs = get_field_evidence(tool, "tool_outputs" if result else "tool_inputs", tool=True)["source_refs"]
        # Native coordinates belong to this field, not its enclosing assistant
        # message. A grouped result can have several contributors; only retain
        # coordinates shared by every receipt, never a first-wins hybrid.
        keys = ("raw_index", "message_id", "session_id", "trajectory_id", "json_pointer", "call_id", "member_id")
        if refs:
            common = {key: refs[0][key] for key in keys if key in refs[0]
                      and all(key in ref and ref[key] == refs[0][key] for ref in refs)}
            for key in ("trajectory_id", "json_pointer", "member_id"):
                reference.pop(key, None)
            for key in ("raw_index", "message_id", "session_id", "call_id"):
                reference[key] = common.get(key)
            reference.update(common)
        else:
            reference["raw_index"] = None
    return reference


def _conflicting_exit_codes(tool: dict[str, Any], result: Any) -> bool:
    metadata = tool.get("metadata")
    metadata = metadata if isinstance(metadata, Mapping) else {}
    values = [metadata.get(key) for key in ("exit_code", "exitCode", "exit")]
    if result is not None:
        values.append((result.args or {}).get("exit_code"))
    return len({value for value in values if type(value) is int}) > 1


def _field_usable(tool: dict[str, Any], field: str) -> bool:
    evidence = get_field_evidence(tool, field, tool=True)
    if evidence["status"] in {"observed", "derived"}:
        return True
    # Snapshots exported without field-evidence sidecars (such as 0.7.2) keep
    # their recorded fields. Read them as Tasks and verification lineage do,
    # still honoring explicit absence flags and ATIF's stricter rule.
    return evidence["basis"] == "unstamped_normalized_snapshot" and tool_field_observed(tool, field)


def _conflicting_receipt_identity(tool: dict[str, Any], field: str) -> bool:
    refs = get_field_evidence(tool, field, tool=True)["source_refs"]
    return any(len({ref[key] for ref in refs if ref.get(key) is not None}) > 1
               for key in ("member_id", "session_id", "trajectory_id", "call_id"))


def build_repository_evolution(run: Trajectory) -> dict[str, Any]:
    """Describe recorded edits and fragment inverses; never establish file/repository state."""
    context = evidence_context(run)
    snapshot_key = hashlib.sha256(json_bytes(["repository_change_v1", run.format, context["identity"]])).hexdigest()[:24]
    steps = [cast("dict[str, Any]", step) for step in run.steps[:MAX_SCAN_STEPS]]
    projection, tools = _projection(run, steps, set())
    coverage: dict[str, Any] = {"source_steps": len(run.steps), "change_attempts": 0, "returned_rows": 0,
        "rows_truncated": False, "fragment_pairs": 0, "hunks": 0, "rename_assertions": 0,
        "succeeded": 0, "failed": 0, "unknown": 0,
        "copied_steps_excluded": sum(is_copied_context(step) for step in steps), "unavailable": []}
    unavailable: set[str] = {"file_versions_not_established", "commit_lineage_not_recorded"}
    if len(steps) < len(run.steps):
        unavailable.add("source_steps_truncated")
    rows: list[dict[str, Any]] = []
    # Any intervening unclassified operation or failed/unknown change breaks
    # applicability. Histories never cross recorded thread/directory scope.
    history: dict[str, tuple[str, str, str, str]] = {}
    for _cp, call, _rp, result, _linkage in tool_observations(projection):  # type: ignore[no-untyped-call]
        native = call.source_ref
        tool = tools.get((native.get("projection_row"), native.get("part")), {})
        input_usable = _field_usable(tool, "tool_inputs")
        arguments = tool.get("input") if input_usable and isinstance(tool.get("input"), Mapping) else {}
        patch, exact_patch = _recorded_patch(arguments) or (None, True)
        tool_key = str(call.native_tool).rsplit(".", 1)[-1].lower()
        patch_call = patch is not None and tool_key in {"apply_patch", "patch"}
        if call.canonical_action not in {EDIT, WRITE} and not patch_call:
            if not input_usable or call.canonical_action not in {READ, SEARCH, PLAN} or arguments.get("command") or arguments.get("cmd"):
                history.clear()
            continue
        coverage["change_attempts"] += 1
        codex_fields = matching_codex_result_fields(tool) if run.format == "codex" else None
        if codex_fields is not None and "tool_outputs" not in codex_fields:
            result = None
            status = "unknown"
            unavailable.add("result_not_exactly_linked")
        elif _conflicting_receipt_identity(tool, "tool_inputs") or _conflicting_receipt_identity(tool, "tool_outputs"):
            result = None
            status = "unknown"
            unavailable.add("conflicting_source_receipts")
        elif _conflicting_exit_codes(tool, result):
            status = "unknown"
            unavailable.add("conflicting_result_exit_codes")
        elif (not _field_usable(tool, "tool_outcomes")
              or codex_fields is not None and "tool_outcomes" not in codex_fields):
            status = "unknown"
        else:
            status = _recorded_outcome(tool, result)
        coverage[status] += 1
        if len(rows) >= MAX_ROWS:
            coverage["rows_truncated"] = True
            history.clear()
            continue
        paths = list(dict.fromkeys(path for path in call.files if input_usable and _text(path)))
        position = native["step_position"]
        metadata = tool.get("metadata") if isinstance(tool.get("metadata"), Mapping) else {}
        scope = _scope(steps[position], arguments, metadata, native.get("thread_id") or "main")
        row_id = f"change:{snapshot_key}:{position}:{native.get('tool_call_index') if native.get('tool_call_index') is not None else native.get('part')}"
        row: dict[str, Any] = {"id": row_id, "action": "edit" if call.canonical_action == EDIT else "write",
            "status": status, "tool_name": str(call.native_tool)[:160], "paths": paths[:MAX_PATHS],
            "paths_truncated": len(paths) > MAX_PATHS, "source_ref": _ref(context, call, tool),
            "result_source_ref": _ref(context, result, tool, result=True) if result is not None else None,
            "result_available": result is not None, "workspace_scope": scope, "fragments": [],
            "fragments_truncated": False, "inverse_fragment_of": [], "renames": [],
            "revision_status": "not_recorded", "state_status": "not_established"}
        old, conflict_old = _alias(arguments, ("old_string", "oldString", "oldText"))
        new, conflict_new = _alias(arguments, ("new_string", "newString", "newText", "content"))
        # MultiEdit applies its recorded pairs in sequence and NotebookEdit
        # records only a cell's new source; neither is one before/after pair.
        multi = tool_key == "multiedit" and "edits" in arguments
        notebook = tool_key == "notebookedit" and "new_source" in arguments
        complete_pair = old is not None and new is not None and not multi and not notebook
        target = paths[0] if len(paths) == 1 else None
        if patch is not None:
            row["action"] = "patch"
            if len(patch) <= MAX_SOURCE_FRAGMENT:
                try:
                    row["fragments"], row["renames"] = _patch(patch, exact_patch)
                except ValueError:
                    # A hunk header number beyond int()'s digit limit cannot be
                    # read; keep the attempt without inventing its fragments.
                    unavailable.add("fragment_source_unparsed")
                    row["fragments_truncated"] = True
            else:
                unavailable.add("fragment_source_limit")
                row["fragments_truncated"] = True
        elif multi:
            pairs, reason = _edit_pairs(arguments)
            if reason is not None:
                unavailable.add(reason)
            elif any(len(value) > MAX_SOURCE_FRAGMENT for pair in pairs for value in pair):
                unavailable.add("fragment_source_limit")
                row["fragments_truncated"] = True
            else:
                row["fragments"] = [_fragment(target, "replace", before, after, complete=True)
                                    for before, after in pairs[:MAX_FRAGMENTS]]
                row["fragments_truncated"] = len(pairs) > MAX_FRAGMENTS
        elif notebook:
            source = arguments["new_source"]
            if arguments.get("edit_mode", "replace") not in ("replace", "insert") or not isinstance(source, str):
                # A deleted cell's source is not in the recording.
                unavailable.add("edit_content_not_recorded")
            elif len(source) > MAX_SOURCE_FRAGMENT:
                unavailable.add("fragment_source_limit")
                row["fragments_truncated"] = True
            else:
                row["fragments"] = [_fragment(target, "notebook_cell", None, source, complete=True)]
        elif conflict_old or conflict_new:
            unavailable.add("conflicting_edit_aliases")
        elif any(len(value) > MAX_SOURCE_FRAGMENT for value in (old, new) if value is not None):
            unavailable.add("fragment_source_limit")
            row["fragments_truncated"] = True
        elif old is not None or new is not None:
            row["fragments"] = [_fragment(target, "replace" if complete_pair else "write", old, new, complete=True)]
        else:
            unavailable.add("edit_content_not_recorded")
        row["fragments_truncated"] |= len(row["fragments"]) > MAX_FRAGMENTS
        row["fragments"] = row["fragments"][:MAX_FRAGMENTS]
        row["renames"] = row["renames"][:MAX_PATHS]
        paths = list(dict.fromkeys([*paths, *(fragment["path"] for fragment in row["fragments"] if fragment["path"]),
                                    *(rename[key] for rename in row["renames"] for key in ("from_path", "to_path"))]))
        row["paths"] = paths[:MAX_PATHS]
        row["paths_truncated"] = len(paths) > MAX_PATHS
        coverage["fragment_pairs"] += sum(fragment["kind"] == "replace" and fragment["complete"] for fragment in row["fragments"])
        coverage["hunks"] += sum(fragment["kind"] == "patch_hunk" for fragment in row["fragments"])
        coverage["rename_assertions"] += len(row["renames"])
        prior = history.pop(paths[0], None) if len(paths) == 1 else None
        for path in paths:
            history.pop(path, None)
        eligible = (complete_pair and row["action"] == "edit" and not conflict_old and not conflict_new
                    and bool(scope) and len(paths) == 1 and status == "succeeded" and result is not None
                    and not row["fragments_truncated"])
        if eligible:
            assert old is not None and new is not None and scope is not None
            if prior is not None and prior[0] == scope and old == prior[3] and new == prior[2] and old != new:
                row["inverse_fragment_of"] = [prior[1]]
                row["fragments"][0]["inverse_of_row_id"] = prior[1]
            history[paths[0]] = (scope, row_id, old, new)
        elif not paths:
            history.clear()
        rows.append(row)
    coverage["returned_rows"] = len(rows)
    coverage["unavailable"] = sorted(unavailable)
    return {"schema_version": 1, "rows": rows, "coverage": coverage,
            "limitations": ["recorded_attempts_not_filesystem_state", "fragments_not_complete_file_versions",
                            "inverse_fragments_not_repository_reverts", "recorded_scope_not_verified_workspace"]}
