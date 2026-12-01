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
from agent_trajviz.insight.native_evidence import field_evidence
from agent_trajviz.insight.repository_evolution import (
    MAX_PREVIEW,
    MAX_ROWS,
    MAX_SOURCE_FRAGMENT,
    build_repository_evolution,
)


def _edit(old="before", new="after", *, path="src/a.py", status="success", output="Updated", **extra):
    return {"tool_name": "edit", "tool_id": "recorded-edit", "status": status, "output": output,
            "input": {"filePath": path, "oldString": old, "newString": new}, **extra}


def _run(*calls, cwd="/workspace", **extra):
    steps = [{"role": "user", "text_preview": "Review visible changes", "cwd": cwd}]
    steps.extend({"role": "assistant", "cwd": cwd, "tokens": {"total": 10}, "tool_calls": [call]}
                 for call in calls)
    return tv.Trajectory.from_steps(steps, format="opencode", **extra)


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


def test_rows_are_bounded_and_ids_are_qualified_by_snapshot():
    run = _run(*[_edit() for _ in range(MAX_ROWS + 3)])
    report = build_repository_evolution(run)
    assert len(report["rows"]) == MAX_ROWS and report["coverage"]["rows_truncated"]
    assert report["coverage"]["change_attempts"] == MAX_ROWS + 3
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
