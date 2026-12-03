"""Recorded directed fragments are distinct from file state and repository history."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.awe.native import project_native
from agent_trajviz.insight import repository_evolution
from agent_trajviz.insight.native_evidence import field_evidence, get_field_evidence
from agent_trajviz.insight.repository_evolution import (
    MAX_FRAGMENTS,
    MAX_PREVIEW,
    MAX_SOURCE_FRAGMENT,
    build_repository_evolution,
)


def _edit(old="before", new="after", *, path="src/a.py", status="success", output="Updated", **extra):
    return {"tool_name": "edit", "tool_id": "recorded-edit", "status": status, "output": output,
            "input": {"filePath": path, "oldString": old, "newString": new}, **extra}


def _run(*calls, cwd="/workspace", fmt="opencode", **extra):
    steps = [{"role": "user", "text_preview": "Review visible changes", "cwd": cwd}]
    steps.extend({"role": "assistant", "cwd": cwd, "tokens": {"total": 10}, "tool_calls": [call]}
                 for call in calls)
    return tv.Trajectory.from_steps(steps, format=fmt, **extra)


def test_native_opencode_aliases_preserve_ordered_content_and_recorded_result():
    run = _run(_edit("x = 1\nx = 1\n", "x = 2\nx = 1\n"))
    projected = project_native(run, "opencode", "controlled", verify_source=False)
    call = next(step for step in projected.steps if step.type == "tool_call")
    assert call.args["old_content"] == "x = 1\nx = 1\n"
    assert call.args["new_content"] == "x = 2\nx = 1\n"
    report = build_repository_evolution(run)
    row = report["rows"][0]
    fragment = row["fragments"][0]
    assert row["action"] == "edit" and row["status"] == "succeeded" and row["result_available"]
    assert row["paths"] == ["src/a.py"]
    assert fragment["old_text"] == call.args["old_content"]
    assert fragment["new_text"] == call.args["new_content"]
    assert fragment["old_sha256"] == hashlib.sha256(call.args["old_content"].encode()).hexdigest()
    assert fragment["complete"] and not fragment["preview_truncated"]
    assert row["state_status"] == "not_established" and row["revision_status"] == "not_recorded"
    assert row["source_ref"]["step_position"] == row["result_source_ref"]["step_position"] == 1
    assert report["coverage"]["fragment_pairs"] == 1


def _codex_patch_stream(tmp_path, *, ambiguous=False):
    body = "*** Begin Patch\n*** Update File: src/a.py\n@@\n-before\n+after\n*** End Patch\n"
    records = [
        {"type": "session_meta", "payload": {"id": "exact-source", "cwd": "/workspace"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "Inspect the patch"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Applying recorded changes"}]}},
        {"type": "response_item", "payload": {"type": "custom_tool_call", "name": "apply_patch",
         "call_id": "patch-1", "input": body}},
    ]
    if ambiguous:
        records.append(copy.deepcopy(records[-1]))
    records.append({"type": "response_item", "payload": {"type": "custom_tool_call_output",
                    "call_id": "patch-1", "output": "Success."}})
    source = tmp_path / "recording.jsonl"
    source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(source)


def test_field_specific_native_call_and_result_refs_preserve_exact_member_identity(tmp_path):
    run = _codex_patch_stream(tmp_path)
    row = build_repository_evolution(run)["rows"][0]
    call_ref, result_ref = row["source_ref"], row["result_source_ref"]
    assert run.steps[1]["raw_index"] == 2
    assert call_ref["raw_index"] == 3 and result_ref["raw_index"] == 4
    assert call_ref["member_id"] == result_ref["member_id"] == "parent:recording.jsonl"
    assert call_ref["step_position"] == result_ref["step_position"] == 1
    assert call_ref["tool_call_index"] == result_ref["tool_call_index"] == 0
    assert call_ref["part_index"] == result_ref["part_index"] == 1
    assert call_ref["call_id"] == result_ref["call_id"] == "patch-1"


def test_ambiguous_codex_reused_call_id_cannot_promote_a_canonical_output_to_result(tmp_path):
    report = build_repository_evolution(_codex_patch_stream(tmp_path, ambiguous=True))
    assert report["rows"]
    for row in report["rows"]:
        assert row["status"] == "unknown" and not row["result_available"]
        assert row["result_source_ref"] is None and row["inverse_fragment_of"] == []
    assert "result_not_exactly_linked" in report["coverage"]["unavailable"]


def test_conflicting_result_coordinates_do_not_select_a_first_receipt_or_retarget_the_tool():
    edit = _edit()
    edit["metadata"] = {"field_evidence": {"tool_outputs": field_evidence("observed", basis="multiple_receipts", source_refs=[
        {"step_position": 0, "tool_call_index": 9, "part_index": 9, "raw_index": 10, "member_id": "same"},
        {"step_position": 2, "tool_call_index": 8, "part_index": 8, "raw_index": 11, "member_id": "same"},
    ])}}
    row = build_repository_evolution(_run(edit))["rows"][0]
    reference = row["result_source_ref"]
    assert reference["step_position"] == 1
    assert reference["tool_call_index"] == 0 and reference["part_index"] == 0
    assert all(reference[key] is None for key in ("raw_index", "message_id", "session_id"))
    assert reference["call_id"] == "recorded-edit" and reference["member_id"] == "same"


def test_conflicting_native_result_identities_do_not_promote_result_or_inverse():
    edit = _edit("after", "before")
    edit["metadata"] = {"field_evidence": {"tool_outputs": field_evidence("observed", basis="conflicting_receipts", source_refs=[
        {"raw_index": 10, "member_id": "one", "call_id": "one"},
        {"raw_index": 11, "member_id": "two", "call_id": "two"},
    ])}}
    report = build_repository_evolution(_run(_edit(), edit))
    row = report["rows"][-1]
    assert row["status"] == "unknown" and not row["result_available"]
    assert row["result_source_ref"] is None and row["inverse_fragment_of"] == []
    assert "conflicting_source_receipts" in report["coverage"]["unavailable"]


def test_conflicting_recorded_exit_codes_stay_unknown_and_cannot_qualify_inverse():
    call = _edit("after", "before", metadata={"exit_code": 0, "exitCode": 1})
    report = build_repository_evolution(_run(_edit(), call))
    assert report["rows"][-1]["status"] == "unknown"
    assert report["rows"][-1]["inverse_fragment_of"] == []
    assert "conflicting_result_exit_codes" in report["coverage"]["unavailable"]


def test_unavailable_outcome_cannot_be_promoted_from_a_padded_success_status():
    call = _edit("after", "before", metadata={"field_evidence": {
        "tool_outcomes": field_evidence("unavailable", basis="outcome_not_recorded"),
    }})
    report = build_repository_evolution(_run(_edit(), call))
    row = report["rows"][-1]
    assert row["status"] == "unknown" and row["inverse_fragment_of"] == []


@pytest.mark.parametrize("old,new", [("", "new"), ("old", ""), ("", "")])
def test_recorded_empty_fragment_is_known_and_not_missing(old, new):
    fragment = build_repository_evolution(_run(_edit(old, new)))["rows"][0]["fragments"][0]
    assert fragment["old_text"] == old and fragment["new_text"] == new and fragment["complete"]
    assert fragment["old_sha256"] == hashlib.sha256(old.encode()).hexdigest()


def test_inverse_requires_exact_ordered_content_and_keeps_both_attempts():
    report = build_repository_evolution(_run(_edit("a\nb\na", "c\nb\na"), _edit("c\nb\na", "a\nb\na")))
    first, second = report["rows"]
    assert second["inverse_fragment_of"] == [first["id"]]
    assert second["fragments"][0]["inverse_of_row_id"] == first["id"]
    assert second["state_status"] == "not_established"
    different_order = build_repository_evolution(_run(_edit("a\nb", "c\nd"), _edit("d\nc", "b\na")))
    assert different_order["rows"][-1]["inverse_fragment_of"] == []


@pytest.mark.parametrize("barrier", [
    _edit("after", "intermediate", status="error", output="Failed"),
    _edit("after", "intermediate", status="running", output=None),
    {"tool_name": "shell", "input": {"command": "touch src/a.py"}, "status": "success", "output": ""},
    {"tool_name": "read", "input": {"path": "src/a.py", "command": "cat src/a.py; unknown-operation"},
     "status": "success", "output": "Recorded output"},
])
def test_failed_unknown_or_opaque_intervening_operation_breaks_applicability(barrier):
    report = build_repository_evolution(_run(_edit(), copy.deepcopy(barrier), _edit("after", "before")))
    assert report["rows"][-1]["inverse_fragment_of"] == []


@pytest.mark.parametrize("cwd", ["", ".", "relative/workspace"])
def test_unestablished_workspace_cannot_qualify_an_inverse(cwd):
    report = build_repository_evolution(_run(_edit(), _edit("after", "before"), cwd=cwd))
    assert all(row["workspace_scope"] is None for row in report["rows"])
    assert report["rows"][-1]["inverse_fragment_of"] == []


@pytest.mark.parametrize("constraint", ["workspace_id", "repository_id", "repo_id", "worktree_id"])
def test_explicit_workspace_identity_changes_exclude_inverse_even_at_same_directory(constraint):
    first, second = _edit(metadata={constraint: "one"}), _edit("after", "before", metadata={constraint: "two"})
    report = build_repository_evolution(_run(first, second))
    assert report["rows"][0]["workspace_scope"] != report["rows"][1]["workspace_scope"]
    assert report["rows"][-1]["inverse_fragment_of"] == []


def test_conflicting_directory_and_outside_target_never_establish_workspace_scope():
    first = _edit()
    conflicting = _edit("after", "before")
    conflicting["input"]["cwd"] = "/other"
    report = build_repository_evolution(_run(first, conflicting))
    assert report["rows"][-1]["workspace_scope"] is None
    outside = build_repository_evolution(_run(_edit(path="/other/src/a.py"), _edit("after", "before", path="/other/src/a.py")))
    assert outside["rows"][-1]["workspace_scope"] is None
    assert outside["rows"][-1]["inverse_fragment_of"] == []


def test_conflicting_aliases_are_not_silently_selected_for_fragment_inference():
    edit = _edit()
    edit["input"]["old_string"] = "conflicting source content"
    report = build_repository_evolution(_run(edit))
    assert report["rows"][0]["fragments"] == []
    assert "conflicting_edit_aliases" in report["coverage"]["unavailable"]


def _multiedit(*edits, name="MultiEdit", path_key="file_path"):
    return {"tool_name": name, "tool_id": "recorded-multiedit", "status": "success", "output": "Applied",
            "input": {path_key: "/workspace/src/a.py", "edits": list(edits)}}


def _notebook(mode=None):
    arguments = {"notebook_path": "/workspace/nb/a.ipynb", "cell_id": "cell-1", "new_source": "print(1)"}
    if mode is not None:
        arguments["edit_mode"] = mode
    return {"tool_name": "NotebookEdit", "tool_id": "recorded-notebook", "status": "success", "output": "Updated",
            "input": arguments}


def _fragments(row):
    return [(fragment["kind"], fragment["path"], fragment["old_text"], fragment["new_text"], fragment["complete"])
            for fragment in row["fragments"]]


# Claude Code records MultiEdit pairs under "edits" and NotebookEdit's cell as
# new_source at notebook_path. Each pair stays its own fragment, never joined.
def test_multiedit_pairs_and_notebook_cell_are_recorded_fragments():
    multi = _multiedit({"old_string": "a = 1", "new_string": "a = 2"}, {"old_string": "b = 1", "new_string": "b = 2"})
    report = build_repository_evolution(_run(multi, _notebook("replace"), fmt="claude_code"))
    first, second = report["rows"]
    assert first["paths"] == ["src/a.py"] and first["status"] == "succeeded"
    assert _fragments(first) == [("replace", "src/a.py", "a = 1", "a = 2", True),
                                 ("replace", "src/a.py", "b = 1", "b = 2", True)]
    assert first["inverse_fragment_of"] == [] and report["coverage"]["fragment_pairs"] == 2
    assert second["paths"] == ["nb/a.ipynb"] and second["workspace_scope"]
    assert _fragments(second) == [("notebook_cell", "nb/a.ipynb", None, "print(1)", True)]
    assert "edit_content_not_recorded" not in report["coverage"]["unavailable"]


def test_opencode_multiedit_pairs_use_its_recorded_aliases():
    multi = _multiedit({"filePath": "/workspace/src/a.py", "oldString": "x", "newString": "y"},
                       {"filePath": "/workspace/src/a.py", "oldString": "y", "newString": "z", "replaceAll": True},
                       name="multiedit", path_key="filePath")
    row, = build_repository_evolution(_run(multi))["rows"]
    assert _fragments(row) == [("replace", "src/a.py", "x", "y", True), ("replace", "src/a.py", "y", "z", True)]


# Only the new cell source is recorded; a deleted cell's source is not.
@pytest.mark.parametrize("mode,fragments", [
    (None, [("notebook_cell", "nb/a.ipynb", None, "print(1)", True)]),
    ("insert", [("notebook_cell", "nb/a.ipynb", None, "print(1)", True)]),
    ("delete", []),
], ids=["default-replace", "insert", "delete"])
def test_notebook_edit_keeps_its_path_and_only_a_recorded_cell_source(mode, fragments):
    report = build_repository_evolution(_run(_notebook(mode), fmt="claude_code"))
    row, = report["rows"]
    assert row["paths"] == ["nb/a.ipynb"] and _fragments(row) == fragments
    assert ("edit_content_not_recorded" in report["coverage"]["unavailable"]) == (mode == "delete")


@pytest.mark.parametrize("pair,reason", [
    ({"old_string": "b", "oldString": "conflicting", "new_string": "c"}, "conflicting_edit_aliases"),
    ({"old_string": "b"}, "edit_content_not_recorded"),
    ("b -> c", "edit_content_not_recorded"),
], ids=["conflicting-alias", "missing-new-text", "not-a-pair"])
def test_malformed_or_conflicting_multiedit_pair_is_not_partially_selected(pair, reason):
    report = build_repository_evolution(_run(_multiedit({"old_string": "a", "new_string": "b"}, pair),
                                             fmt="claude_code"))
    assert report["rows"][0]["fragments"] == [] and report["coverage"]["fragment_pairs"] == 0
    assert reason in report["coverage"]["unavailable"]


def test_multiedit_limits_keep_ordered_pairs_or_none():
    pairs = [{"old_string": f"old {index}", "new_string": f"new {index}"} for index in range(MAX_FRAGMENTS + 1)]
    row = build_repository_evolution(_run(_multiedit(*pairs), fmt="claude_code"))["rows"][0]
    assert [fragment["old_text"] for fragment in row["fragments"]] == [f"old {index}" for index in range(MAX_FRAGMENTS)]
    assert row["fragments_truncated"]
    oversized = _multiedit({"old_string": "a", "new_string": "b"}, {"old_string": "x" * (MAX_SOURCE_FRAGMENT + 1),
                                                                     "new_string": "y"})
    report = build_repository_evolution(_run(oversized, fmt="claude_code"))
    assert report["rows"][0]["fragments"] == [] and report["rows"][0]["fragments_truncated"]
    assert "fragment_source_limit" in report["coverage"]["unavailable"]


# Sequential MultiEdit pairs are not one recorded before/after pair, so they
# never qualify as an inverse, and they change the file between two edits.
def test_multiedit_is_never_an_inverse_and_breaks_applicability():
    multi = _multiedit({"oldString": "after", "newString": "before"}, name="multiedit", path_key="filePath")
    report = build_repository_evolution(_run(_edit(), multi, _edit("after", "before")))
    assert [row["inverse_fragment_of"] for row in report["rows"]] == [[], [], []]
    assert [fragment["inverse_of_row_id"] for row in report["rows"] for fragment in row["fragments"]] == [None] * 3


def test_custom_patch_preserves_hunks_rename_and_distinct_addition_target():
    body = ("*** Begin Patch\n*** Update File: src/old.py\n*** Move to: src/new.py\n@@\n-old\n+new\n"
            "*** Add File: tests/test_new.py\n+assert True\n*** End Patch\n")
    report = build_repository_evolution(_run({"tool_name": "apply_patch", "input": {"patch": body},
                                            "status": "success", "output": "Success"}))
    row = report["rows"][0]
    assert row["action"] == "patch"
    assert set(row["paths"]) == {"src/old.py", "src/new.py", "tests/test_new.py"}
    assert row["renames"] == [{"from_path": "src/old.py", "to_path": "src/new.py", "basis": "recorded_patch_move"}]
    assert [(fragment["path"], fragment["old_text"], fragment["new_text"]) for fragment in row["fragments"]] == [
        ("src/old.py", "old", "new"), ("tests/test_new.py", "", "assert True"),
    ]
    assert all(fragment["complete"] for fragment in row["fragments"])
    assert report["coverage"]["hunks"] == 2 and report["coverage"]["rename_assertions"] == 1
    assert row["inverse_fragment_of"] == []


# Codex's apply_patch applies an update whose first chunk has no "@@" header,
# skipping blank lines before it; every later chunk starts with "@@".
@pytest.mark.parametrize("sections,expected,renames", [
    ("*** Update File: a.py\n-old\n+new", [("old", "new")], 0),
    ("*** Update File: a.py\n@@\n-old\n+new", [("old", "new")], 0),
    ("*** Update File: a.py\n\n \n@@\n-old\n+new", [("old", "new")], 0),
    ("*** Update File: a.py\n \n-old\n keep\n+new\n@@ def f():\n-one\n+two",
     [("old\nkeep", "keep\nnew"), ("one", "two")], 0),
    ("*** Update File: old.py\n*** Move to: new.py\n-old\n+new", [("old", "new")], 1),
    ("*** Update File: old.py\n*** Move to: new.py", [], 1),
    ("*** Delete File: a.py", [], 0),
], ids=["first-chunk-without-header", "explicit-header", "blank-lines-before-header", "implicit-then-explicit",
        "rename-with-implicit-chunk", "rename-only", "delete"])
def test_first_update_chunk_without_hunk_header_is_a_hunk(sections, expected, renames):
    report = build_repository_evolution(_run({"tool_name": "apply_patch", "input": {
        "patch": f"*** Begin Patch\n{sections}\n*** End Patch"}, "status": "success", "output": "Success"}))
    row = report["rows"][0]
    assert [(fragment["old_text"], fragment["new_text"]) for fragment in row["fragments"]] == expected
    assert all(fragment["complete"] for fragment in row["fragments"])
    assert report["coverage"]["hunks"] == len(expected) and len(row["renames"]) == renames
    unterminated = build_repository_evolution(_run({"tool_name": "apply_patch", "input": {
        "patch": f"*** Begin Patch\n{sections}"}, "status": "success", "output": "Success"}))["rows"][0]
    assert [fragment["complete"] for fragment in unterminated["fragments"]] == [False] * len(expected)


@pytest.mark.parametrize("tool_name", ["apply_patch", "patch"])
def test_opencode_patch_text_is_a_recorded_patch(tool_name):
    body = "*** Begin Patch\n*** Update File: src/app.py\n@@\n-old\n+new\n*** End Patch"
    patch_call = {"tool_name": tool_name, "tool_id": "recorded-patch", "input": {"patchText": body},
                  "status": "success", "output": "Success. Updated the following files:\nM src/app.py"}
    report = build_repository_evolution(_run(patch_call, _edit()))
    assert report["coverage"]["change_attempts"] == 2 and report["coverage"]["hunks"] == 1
    row = report["rows"][0]
    assert row["action"] == "patch" and row["status"] == "succeeded" and row["paths"] == ["src/app.py"]
    assert [(fragment["path"], fragment["old_text"], fragment["new_text"], fragment["complete"])
            for fragment in row["fragments"]] == [("src/app.py", "old", "new", True)]
    assert report["rows"][1]["action"] == "edit"
    only = _run(copy.deepcopy(patch_call)).view("repository_evidence")
    assert only.to_dict()["availability"]["status"] == "partial"
    assert only.data["window"]["total_changes"] == 1


def _codex_call(tmp_path, call):
    kind = "custom_tool_call_output" if call["type"] == "custom_tool_call" else "function_call_output"
    records = [
        {"type": "session_meta", "payload": {"id": "shell-patch", "cwd": "/workspace"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "Apply the recorded patch"}]}},
        {"type": "response_item", "payload": {**call, "call_id": "patch-1"}},
        {"type": "response_item", "payload": {"type": kind, "call_id": "patch-1",
         "output": json.dumps({"output": "Success.", "metadata": {"exit_code": 0}})}},
    ]
    source = tmp_path / "shell-patch.jsonl"
    source.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(source)


def _shell(*argv):
    return {"type": "function_call", "name": "shell", "arguments": json.dumps({"command": list(argv)})}


def _exec(cmd):
    return {"type": "function_call", "name": "exec_command", "arguments": json.dumps({"cmd": cmd})}


_SHELL_PATCH = ("*** Begin Patch\n*** Update File: src/app.py\n*** Move to: src/main.py\n@@\n-old\n+new\n"
                "*** Add File: tests/test_app.py\n+assert True\n*** End Patch\n")


# Codex also runs apply_patch through its shell tools. The loader keeps only
# the command: shlex.join of the recorded argv, or the heredoc script itself.
@pytest.mark.parametrize("call", [
    {"type": "custom_tool_call", "name": "apply_patch", "input": _SHELL_PATCH},
    _shell("apply_patch", _SHELL_PATCH),
    _shell("applypatch", _SHELL_PATCH),
    _shell("bash", "-lc", f"apply_patch <<'PATCH'\n{_SHELL_PATCH}PATCH\n"),
    _shell("/bin/zsh", "-c", f'applypatch <<"PATCH"\n{_SHELL_PATCH}PATCH'),
    _exec(f"apply_patch <<'PATCH'\n{_SHELL_PATCH}PATCH\n"),
], ids=["custom-tool", "shell-argv", "shell-argv-alias", "bash-heredoc", "zsh-heredoc", "exec-heredoc"])
def test_codex_shell_apply_patch_forms_keep_patch_content(tmp_path, call):
    run = _codex_call(tmp_path, call)
    report = build_repository_evolution(run)
    row, = report["rows"]
    assert row["action"] == "patch" and row["status"] == "succeeded"
    assert row["paths"] == ["src/app.py", "src/main.py", "tests/test_app.py"]
    lineage = run.view("repository_lineage").data
    assert lineage["coverage"]["hunk"] == 2 and lineage["coverage"]["rename"] == 1
    assert all(item["source_ref"]["step_position"] == row["source_ref"]["step_position"] for item in lineage["rows"])
    assert _fragments(row) == [("patch_hunk", "src/app.py", "old", "new", True),
                               ("patch_hunk", "tests/test_app.py", "", "assert True", True)]
    assert row["renames"] == [{"from_path": "src/app.py", "to_path": "src/main.py", "basis": "recorded_patch_move"}]
    assert report["coverage"]["hunks"] == 2 and report["coverage"]["rename_assertions"] == 1
    assert "edit_content_not_recorded" not in report["coverage"]["unavailable"]


# Single-quoted argv words and quoted heredoc delimiters reach apply_patch
# verbatim, so quotes, $, backticks and backslashes stay exact.
_QUOTED = "*** Begin Patch\n*** Update File: src/app.py\n@@\n-print('a')\n+print('b', \"$HOME\", `id`, '\\n')\n*** End Patch\n"


@pytest.mark.parametrize("call", [
    _shell("apply_patch", _QUOTED),
    _shell("bash", "-lc", f"apply_patch <<'PATCH'\n{_QUOTED}PATCH\n"),
    _exec(f'apply_patch <<"PATCH"\n{_QUOTED}PATCH\n'),
], ids=["argv", "bash-quoted-heredoc", "exec-double-quoted-heredoc"])
def test_quoted_single_quotes_round_trip_exactly(tmp_path, call):
    row, = build_repository_evolution(_codex_call(tmp_path, call))["rows"]
    assert _fragments(row) == [("patch_hunk", "src/app.py", "print('a')", "print('b', \"$HOME\", `id`, '\\n')", True)]


# A shell expands an unquoted heredoc body and strips <<- tabs, so that text
# may not be what apply_patch received: it stays visible but incomplete.
@pytest.mark.parametrize("operator,line,complete", [
    ("<<PATCH", "+x = 1", True),
    ("<<PATCH", "+home = $HOME", False),
    ("<<PATCH", "+now = `date`", False),
    ("<<PATCH", "+path = 'a\\b'", False),
    ("<<-PATCH", "+x = 1", True),
    ("<<-PATCH", "\t+x = 1", False),
], ids=["plain", "parameter", "command-substitution", "backslash", "dash-without-tabs", "dash-strips-tabs"])
def test_unquoted_heredoc_with_expansion_is_not_complete(tmp_path, operator, line, complete):
    script = f"apply_patch {operator}\n*** Begin Patch\n*** Update File: src/app.py\n@@\n-x = 0\n{line}\n*** End Patch\nPATCH\n"
    run = _codex_call(tmp_path, _exec(script))
    row, = build_repository_evolution(run)["rows"]
    assert row["action"] == "patch"
    assert _fragments(row) == [("patch_hunk", "src/app.py", "x = 0", line.lstrip("\t")[1:], complete)]
    [lineage_row] = run.view("repository_lineage").data["rows"]
    assert lineage_row["hunk"]["complete"] is complete


# Anything beyond one apply_patch invocation keeps today's opaque write row.
@pytest.mark.parametrize("cmd", [
    f"apply_patch <<'PATCH'\n{_SHELL_PATCH}PATCH\necho applied\n",
    f"apply_patch <<'PATCH' && echo applied\n{_SHELL_PATCH}PATCH\n",
    f"cd sub && apply_patch <<'PATCH'\n{_SHELL_PATCH}PATCH\n",
    f"apply_patch <<'PATCH'\n{_SHELL_PATCH}",
    f"apply_patch '{_SHELL_PATCH}'; echo applied",
], ids=["command-after-heredoc", "command-after-operator", "cd-prefix", "unterminated", "command-after-argv"])
def test_shell_text_beyond_a_lone_apply_patch_is_not_parsed(tmp_path, cmd):
    row, = build_repository_evolution(_codex_call(tmp_path, _exec(cmd)))["rows"]
    assert row["action"] == "write" and row["fragments"] == [] and row["renames"] == []


def test_oversized_shell_patch_reports_the_source_limit(tmp_path):
    body = f"*** Begin Patch\n*** Update File: src/app.py\n@@\n-old\n+{'x' * MAX_SOURCE_FRAGMENT}\n*** End Patch\n"
    report = build_repository_evolution(_codex_call(tmp_path, _shell("apply_patch", body)))
    row, = report["rows"]
    assert row["action"] == "patch" and row["fragments"] == [] and row["fragments_truncated"]
    assert "fragment_source_limit" in report["coverage"]["unavailable"]
    assert "edit_content_not_recorded" not in report["coverage"]["unavailable"]


def test_unified_hunk_coordinates_never_shift_from_a_malformed_preceding_section():
    body = ("--- a/broken.py\n+++ b/broken.py\n@@ -999,3 +777,3 @@\n-x\n+y\n"
            "--- a/good.py\n+++ b/good.py\n@@ -25,1 +40,1 @@\n-before\n+after\n")
    row = build_repository_evolution(_run({"tool_name": "apply_patch", "input": {"patch": body},
                                         "status": "success", "output": "Recorded"}))["rows"][0]
    good = next(fragment for fragment in row["fragments"] if fragment["path"] == "good.py")
    assert good["old_start"] == 25 and good["old_count"] == 1 and good["new_count"] == 1
    assert good["new_start"] is None
    broken = next(fragment for fragment in row["fragments"] if fragment["path"] == "broken.py")
    assert not broken["complete"] and broken["old_count"] is None


# int() refuses more than 4,300 digits by default, so one crafted hunk header
# must not stop the default views or export.
@pytest.mark.parametrize("header", ["@@ -{n},1 +1,1 @@", "@@ -1,{n} +1,1 @@", "@@ -1,1 +1,{n} @@"],
                         ids=["old-start", "old-count", "new-count"])
def test_oversized_hunk_header_does_not_break_default_views(header, tmp_path):
    oversized = "--- a/x.py\n+++ b/x.py\n" + header.format(n="9" * 4301) + "\n-a\n+b\n"
    parsed = "--- a/y.py\n+++ b/y.py\n@@ -1,1 +1,1 @@\n-c\n+d\n"
    run = _run(*({"tool_name": "apply_patch", "tool_id": f"patch-{index}", "input": {"patch": body},
                  "status": "success", "output": "Recorded"} for index, body in enumerate((oversized, parsed))))
    changes = run.views()["repository_evidence"].data["changes"]
    unparsed, kept = changes["rows"]
    assert unparsed["action"] == "patch" and unparsed["fragments"] == [] and unparsed["fragments_truncated"]
    assert "fragment_source_unparsed" in changes["coverage"]["unavailable"]
    assert [(fragment["path"], fragment["old_text"], fragment["new_text"], fragment["complete"])
            for fragment in kept["fragments"]] == [("y.py", "c", "d", True)]
    assert changes["coverage"]["hunks"] == 1
    assert tmp_path / "export" / "repository_evidence.json" in tv.export_json(run, tmp_path / "export")


def test_incomplete_custom_patch_cannot_establish_complete_fragment_or_revert():
    row = build_repository_evolution(_run({"tool_name": "apply_patch", "input": {
        "patch": "*** Begin Patch\n*** Update File: a.py\n@@\n-before\n+after\n"},
        "status": "success", "output": "Recorded"}))["rows"][0]
    assert row["fragments"] and not row["fragments"][0]["complete"]
    assert row["inverse_fragment_of"] == []


def test_hidden_input_and_copied_history_do_not_create_runtime_change_content():
    hidden = _edit()
    hidden["metadata"] = {"field_evidence": {"tool_inputs": field_evidence("unavailable", basis="hidden")}}
    run = _run(hidden)
    report = build_repository_evolution(run)
    assert not report["rows"] or report["rows"][0]["fragments"] == []
    copied = _run(_edit())
    copied.steps[1]["_atif"] = {"is_copied_context": True}
    report = build_repository_evolution(copied)
    assert report["rows"] == [] and report["coverage"]["copied_steps_excluded"] == 1


def _without_field_evidence(run):
    exported = run.to_dict()
    for step in exported["steps"]:
        for call in step.get("tool_calls") or []:
            call.get("metadata", {}).pop("field_evidence", None)
    return tv.Trajectory.from_dict(exported)


def test_unstamped_portable_snapshot_keeps_paths_fragments_and_outcome():
    edit = {"tool_name": "Edit", "tool_id": "legacy-edit", "status": "success",
            "output": "The file /w/src/a.py has been updated.",
            "input": {"file_path": "/w/src/a.py", "old_string": "a", "new_string": "b"}}
    test = {"tool_name": "Bash", "tool_id": "legacy-test", "status": "success", "output": "1 passed in 0.01s",
            "input": {"command": "pytest -q"}, "metadata": {"exit_code": 0}}
    steps = [{"role": "user", "text_preview": "Fix and test", "cwd": "/w"}]
    steps.extend({"role": "assistant", "cwd": "/w", "tokens": {"total": 5}, "tool_calls": [call]}
                 for call in (edit, test))
    legacy = _without_field_evidence(tv.Trajectory.from_steps(copy.deepcopy(steps), format="claude_code"))
    evidence = get_field_evidence(legacy.steps[1]["tool_calls"][0], "tool_inputs", tool=True)
    assert evidence["basis"] == "unstamped_normalized_snapshot"
    report = build_repository_evolution(legacy)
    row, = report["rows"]
    assert row["paths"] == ["src/a.py"] and row["status"] == "succeeded" and row["result_available"]
    assert [(fragment["old_text"], fragment["new_text"]) for fragment in row["fragments"]] == [("a", "b")]
    assert "edit_content_not_recorded" not in report["coverage"]["unavailable"]
    verification = legacy.view("repository_evidence").data["verification"]["rows"]
    assert [test_row["summary"]["status"] for test_row in verification] == ["reported"]
    # An explicit absence flag still withholds the recorded input, as in Tasks.
    steps[1]["tool_calls"][0]["metadata"] = {"_input_observed": False}
    hidden = build_repository_evolution(_without_field_evidence(tv.Trajectory.from_steps(steps, format="claude_code")))
    assert [(row["paths"], row["fragments"]) for row in hidden["rows"]] == [([], [])]
    assert "edit_content_not_recorded" in hidden["coverage"]["unavailable"]


def test_long_controlled145_steps_preserve_attempts_unknowns_rename_and_exact_positions():
    body = "*** Begin Patch\n*** Update File: old.py\n*** Move to: new.py\n@@\n-old\n+new\n*** End Patch\n"
    actions = {4: _edit(), 10: _edit("after", "bad", status="error", output="Failed"),
               30: _edit("after", "unknown", status="running", output=None),
               60: {"tool_name": "apply_patch", "input": {"patch": body}, "status": "success", "output": "Recorded"},
               100: _edit("one", "two"), 130: _edit("two", "one")}
    steps = [{"role": "user", "text_preview": "Inspect changes"}]
    steps.extend({"role": "assistant", "cwd": "/workspace", "tokens": {"total": 3},
                  "text_preview": "Recorded progress", "tool_calls": [actions[position]] if position in actions else []}
                 for position in range(1, 145))
    run = tv.Trajectory.from_steps(steps, format="opencode")
    before = copy.deepcopy(run.to_dict(include_raw=True))
    report = build_repository_evolution(run)
    assert report["coverage"]["source_steps"] == 145
    assert report["coverage"]["change_attempts"] == 6
    assert [row["source_ref"]["step_position"] for row in report["rows"]] == [4, 10, 30, 60, 100, 130]
    assert [report["coverage"][key] for key in ("succeeded", "failed", "unknown")] == [4, 1, 1]
    assert report["coverage"]["fragment_pairs"] == 5
    assert report["rows"][-1]["inverse_fragment_of"] == [report["rows"][-2]["id"]]
    assert run.to_dict(include_raw=True) == before
    assert sum(step["tokens"]["total"] for step in run.steps) == 432


def test_display_limits_do_not_turn_shortened_text_into_complete_source_equality():
    long = "x" * (MAX_PREVIEW + 1)
    row = build_repository_evolution(_run(_edit(long, "short")))["rows"][0]
    fragment = row["fragments"][0]
    assert len(fragment["old_text"]) == MAX_PREVIEW and fragment["preview_truncated"]
    assert fragment["complete"] and fragment["old_sha256"] == hashlib.sha256(long.encode()).hexdigest()
    oversized = build_repository_evolution(_run(_edit("x" * (MAX_SOURCE_FRAGMENT + 1), "y")))["rows"][0]
    assert oversized["fragments"] == [] and oversized["fragments_truncated"]


def test_rows_are_bounded_and_ids_are_qualified_by_snapshot(monkeypatch):
    monkeypatch.setattr(repository_evolution, "MAX_ROWS", 5)
    run = _run(*[_edit() for _ in range(8)])
    report = build_repository_evolution(run)
    assert len(report["rows"]) == 5 and report["coverage"]["rows_truncated"]
    assert report["coverage"]["change_attempts"] == 8
    first, other = build_repository_evolution(_run(_edit())), build_repository_evolution(_run(_edit("different", "after")))
    assert first["rows"][0]["id"] != other["rows"][0]["id"]


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_replay_is_identical_without_source_reads_or_recorded_execution(include_raw):
    run = _run(_edit(), _edit("after", "before"))
    original = build_repository_evolution(run)
    restored = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
    with (patch("builtins.open", side_effect=AssertionError("source read")),
          patch("subprocess.Popen", side_effect=AssertionError("recorded execution")),
          patch("socket.create_connection", side_effect=AssertionError("network"))):
        replay = build_repository_evolution(restored)
    assert replay == original


@pytest.mark.parametrize("number,steps,pairs,tokens,cache", [(1, 204, 2, 13286804, 13165312), (2, 104, 60, 7084932, 6968576)])
def test_opted_in_real_opencode_change_pairs_preserve_captured_usage(number, steps, pairs, tokens, cache):
    source = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not source:
        pytest.skip("Set the approved OpenCode replay path to exercise this unchanged local source")
    from agent_trajviz.library._sources import load_source
    from agent_trajviz.insight.tasks import build_task_usage_ledger

    run, receipt = load_source(Path(source))
    before = build_task_usage_ledger(run)
    report = build_repository_evolution(run)
    assert len(run.steps) == steps and len(receipt["consumed"]) == 1
    assert report["coverage"]["fragment_pairs"] == pairs
    assert before["usage"]["tokens"] == tokens and before["usage"]["cached_input"] == cache
    assert build_task_usage_ledger(run) == before
