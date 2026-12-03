"""Exact recorded file observations, hunks and repository command provenance."""

from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import repository_lineage as lineage
from agent_trajviz.insight.native_evidence import field_evidence

FIXTURES = Path(__file__).parent / "fixtures" / "native_claude_code"
GIT_RENAME = (
    "diff --git a/src/old.py b/src/new.py\n"
    "similarity index 90%\nrename from src/old.py\nrename to src/new.py\n"
    "--- a/src/old.py\n+++ b/src/new.py\n@@ -2,1 +4,1 @@\n-original\n+replacement\n"
)
OID = "a" * 40
CREATED = "b9d01e3" + "7" * 33
REVERTED = "f21a67c" + "c" * 33
CREATE_COMMIT = 'git commit -m "Fix the boundary"'


def _git_receipt(oid, subject="Fix the boundary"):
    return f"[main {oid}] {subject}\n 1 file changed, 1 insertion(+), 1 deletion(-)\n"


def _native_claude_git(path, operations):
    records = []

    def add(role, content, cwd, **metadata):
        index = len(records)
        records.append({
            "type": role, "sessionId": "repository-source", "cwd": cwd, "uuid": f"event-{index}",
            "timestamp": f"2026-01-01T00:00:{index:02d}Z",
            "message": {"id": f"message-{index}", "role": role, "content": content},
            **metadata,
        })

    cwd = "/recorded-worktree"
    add("user", "Make a recorded update.", cwd)
    for number, operation in enumerate(operations):
        if isinstance(operation, str):
            add("user", operation, cwd)
            continue
        command, stdout, *qualifiers = operation
        options = qualifiers[0] if qualifiers else {}
        directory = options.get("cwd", cwd)
        call = f"git-call-{number}"
        add("assistant", [{"type": "tool_use", "name": "Bash", "id": call,
                           "input": {"command": command}}], directory)
        add("user", [{"type": "tool_result", "tool_use_id": call, "content": stdout,
                     "is_error": options.get("error", False)}], directory,
            toolUseResult={"stdout": stdout, "stderr": "", "interrupted": False, **options.get("receipt", {})})
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(path)


def _native_codex_git(path, commands):
    records = [
        {"type": "session_meta", "payload": {"id": "repository-source", "cwd": "/recorded-worktree"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "Make a recorded update."}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "assistant",
         "content": [{"type": "output_text", "text": "Recording repository observations."}]}},
    ]
    for number, (command, stdout, exit_code, *directories) in enumerate(commands):
        call = f"git-call-{number}"
        workdir = directories[0] if directories else "/recorded-worktree"
        records.extend((
            {"type": "response_item", "payload": {"type": "function_call", "name": "exec_command", "call_id": call,
             "arguments": json.dumps({"cmd": command, "workdir": workdir})}},
            {"type": "response_item", "payload": {"type": "function_call_output", "call_id": call,
             "output": f"Chunk ID: a001ab\nWall time: 0.0001 seconds\nProcess exited with code {exit_code}\n"
                       f"Final output:\n{stdout}"}},
        ))
    path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
    return tv.load(path)


def _tool(name, arguments, *, output="Recorded result", status="completed", **metadata):
    return {"tool_name": name, "input": arguments, "output": output, "status": status, "metadata": metadata}


def _step(tool, *, cwd="/recorded-worktree"):
    return {"role": "assistant", "cwd": cwd, "tokens": {"total": 10}, "tool_calls": [tool]}


def _edit(old, new):
    return _step(_tool("edit", {"filePath": "src/new.py", "oldString": old, "newString": new}))


def _scope(*steps):
    return tv.Trajectory.from_steps([{"role": "user", "text_preview": "Review the recorded files"}, *steps], format="opencode")


@pytest.mark.parametrize(("name", "read_at", "first_edit", "first_counts", "hunks"), [
    ("astropy__astropy-13033.jsonl", 3, 5, (76, 6, 76, 13), 4),
    ("django__django-11477.jsonl", 7, 13, (172, 7, 172, 7), 1),
])
def test_native_claude_complete_reads_and_originals_bind_exact_hunk_ranges(name, read_at, first_edit, first_counts, hunks):
    run = tv.load(FIXTURES / name)
    with patch("builtins.open", side_effect=AssertionError("The recording was already loaded")), patch(
            "subprocess.run", side_effect=AssertionError("A recorded operation is data")):
        result = lineage.build_repository_lineage(run)
    versions = [row for row in result["rows"] if row["kind"] == "file_version"]
    [read, edit] = versions
    assert [row["basis"] for row in versions] == ["claude_code_complete_read", "claude_code_original_file"]
    assert [row["source_ref"]["step_position"] for row in versions] == [read_at, first_edit]
    for row, role in zip(versions, ("read", "before_edit"), strict=True):
        base = row["source_ref"]
        assert base["raw_index"] != row["result_source_ref"]["raw_index"]
        assert base["call_id"] == row["result_source_ref"]["call_id"]
        assert row["result_source_ref"]["member_id"] == base["member_id"]
        tool = run.steps[base["step_position"]]["tool_calls"][base["tool_call_index"]]
        meta = tool["metadata"]
        content = meta["file"]["content"] if role == "read" else meta["originalFile"]
        exact = content.encode("utf-8")
        assert row["version"]["role"] == role
        assert row["version"]["sha256"] == hashlib.sha256(exact).hexdigest()
        assert row["version"]["byte_size"] == len(exact)
        assert row["version"]["text_preview"] == content[:2048]
        assert row["task"]["prompt_ref"]["step_position"] == 0
    first, *_ = [row for row in result["rows"] if row["kind"] == "hunk"]
    fragment = first["hunk"]
    assert first["source_ref"] == edit["source_ref"] and first["result_source_ref"] == edit["result_source_ref"]
    assert fragment["before_version_id"] == edit["id"] and fragment["complete"]
    assert tuple(fragment[key] for key in ("old_start", "old_count", "new_start", "new_count")) == first_counts
    assert result["coverage"]["hunk"] == hunks
    assert "partial_or_invalid_file_read" in result["coverage"]["unavailable"]
    assert result["coverage"]["commit"] == 0


def test_claude_partial_mismatched_or_shared_read_receipts_cannot_claim_whole_file():
    run = tv.load(FIXTURES / "django__django-11477.jsonl")
    position = 7
    calls = run.steps[position]["tool_calls"]
    original = deepcopy(calls[0])
    for field, value in (("startLine", 2), ("totalLines", 999), ("filePath", "/unrelated/other.py"), ("truncated", True)):
        calls[0] = deepcopy(original)
        calls[0]["metadata"]["file"][field] = value
        report = lineage.build_repository_lineage(run)
        assert all(row["source_ref"]["step_position"] != position for row in report["rows"])
        assert "partial_or_invalid_file_read" in report["coverage"]["unavailable"]
    calls[0] = original
    calls.append({**deepcopy(original), "tool_id": "same-result-different-call"})
    ambiguous = lineage.build_repository_lineage(run)
    assert all(row["source_ref"]["step_position"] != position for row in ambiguous["rows"])
    assert "ambiguous_native_file_receipt" in ambiguous["coverage"]["unavailable"]


def test_opencode_write_payloads_preserve_exact_bytes_and_link_recorded_predecessor():
    path = "src/main.py"
    text = "记录 <literal>\n"
    run = _scope(
        _step(_tool("write", {"filePath": path, "content": text})),
        _step(_tool("write", {"filePath": path, "content": "Second recorded text\n"})),
        _step(_tool("write", {"filePath": path, "content": "failed"}, status="error")),
        _step(_tool("write", {"filePath": path, "content": "Separate workspace"}), cwd="/different-worktree"),
        _step(_tool("write", {"filePath": path, "content": "hidden"},
                    field_evidence={"tool_outputs": field_evidence("unavailable", basis="hidden")})),
    )
    first, second, separate = lineage.build_repository_lineage(run)["rows"]
    assert [row["source_ref"]["step_position"] for row in (first, second, separate)] == [1, 2, 4]
    assert first["basis"] == "opencode_completed_write_payload"
    assert first["version"] == {"role": "write_payload", "sha256": hashlib.sha256(text.encode()).hexdigest(),
                                "byte_size": len(text.encode()), "text_preview": text, "preview_truncated": False,
                                "previous_version_id": None}
    assert second["version"]["previous_version_id"] == first["id"]
    assert separate["version"]["previous_version_id"] is None
    assert first["task"]["prompt_ref"]["step_position"] == 0
    assert first["workspace_scope"] == second["workspace_scope"] != separate["workspace_scope"]


def test_patch_ranges_explicit_rename_and_inverse_fragment_remain_distinct():
    run = _scope(_step(_tool("apply_patch", {"patchText": GIT_RENAME})),
                 _edit("first", "last"), _edit("last", "first"))
    result = lineage.build_repository_lineage(run)
    hunk, rename, before, after, inverse = result["rows"]
    assert hunk["kind"] == "hunk" and hunk["hunk"]["old_start"] == 2 and hunk["hunk"]["new_start"] == 4
    assert hunk["hunk"]["old_count"] == hunk["hunk"]["new_count"] == 1
    assert rename["basis"] == "recorded_git_rename_header"
    assert rename["rename"] == {"from_path": "src/old.py", "to_path": "src/new.py"}
    assert rename["source_ref"] == hunk["source_ref"]
    assert before["hunk"]["old_start"] is None and after["hunk"]["new_start"] is None
    assert inverse["revert"] == {"relationship": "inverse_fragment", "requested_commit_oid": None,
                                 "inverse_hunk_id": before["id"], "inverse_source_ref": before["source_ref"]}
    assert "inverse_fragment_not_git_revert" in result["limitations"]
    bad = GIT_RENAME.replace("rename from src/old.py", "rename from different.py")
    broken = lineage.build_repository_lineage(_scope(_step(_tool("apply_patch", {"patch": bad}))))
    assert broken["coverage"]["rename"] == 0
    conflict = lineage.build_repository_lineage(_scope(_step(_tool("apply_patch", {"patch": bad, "patchText": GIT_RENAME}))))
    assert conflict["rows"] == []
    assert "conflicting_patch_aliases" in conflict["coverage"]["unavailable"]


def test_exact_new_range_survives_a_short_preceding_hunk():
    bad = "--- a/broken.py\n+++ b/broken.py\n@@ -2,3 +9,3 @@\n-old\n+new\n"
    good = "--- a/good.py\n+++ b/good.py\n@@ -7 +15 @@\n-old\n+new\n"
    run = _scope(_step(_tool("apply_patch", {"patch": bad + good})))
    first, second = [row["hunk"] for row in lineage.build_repository_lineage(run)["rows"]]
    assert not first["complete"] and first["new_start"] is None
    assert second["complete"] and second["new_start"] == 15
    malformed_header = good.replace("@@ -7", "@@ invalid @@\n@@ -7")
    [row] = lineage.build_repository_lineage(_scope(_step(_tool("apply_patch", {"patch": malformed_header}))))["rows"]
    assert row["hunk"]["old_start"] == 7 and row["hunk"]["new_start"] == 15
    impossible = good.replace("@@ -7 +15 @@", "@@ -0,1 +0,1 @@")
    run = _scope(_step(_tool("apply_patch", {"patch": impossible})))
    [row] = lineage.build_repository_lineage(run)["rows"]
    assert not row["hunk"]["complete"] and row["hunk"]["new_start"] is None


def test_exact_head_observation_and_revert_request_get_only_their_recorded_owner():
    run = _scope(
        _step(_tool("shell", {"command": "git rev-parse HEAD"}, output=OID + "\n", exit=0)),
        {"role": "user", "text_preview": "Review a separate recorded task"},
        _step(_tool("shell", {"command": "git revert --no-edit " + OID}, output="Recorded result", exit=1)),
        _step(_tool("shell", {"command": "git rev-parse HEAD"}, output=OID[:12] + "\n", exit=0)),
        _step(_tool("shell", {"command": "git rev-parse HEAD"}, output=OID + "\n", exit=0, truncated=True)),
        _step(_tool("shell", {"command": "echo ignored; git rev-parse HEAD"}, output=OID + "\n", exit=0)),
    )
    [commit, revert] = lineage.build_repository_lineage(run)["rows"]
    assert commit["commit"] == {"oid": OID, "relationship": "head_at_recorded_query"}
    assert commit["status"] == "succeeded" and commit["result_source_ref"] is not None
    assert commit["task"]["prompt_ref"]["step_position"] == 0
    assert revert["revert"] == {"relationship": "git_revert_request", "requested_commit_oid": OID,
                                "inverse_hunk_id": None, "inverse_source_ref": None}
    assert revert["status"] == "failed"
    assert revert["task"]["prompt_ref"]["step_position"] == 2


def test_native_claude_git_receipts_distinguish_commit_revert_and_confirmation(tmp_path):
    revert = _git_receipt(REVERTED[:7], 'Revert "Fix the boundary"').replace(
        "\n", "\n Date:   Thu Jan 1 00:00:00 2026 +0000\n", 1,
    )
    run = _native_claude_git(tmp_path / "recording.jsonl", [
        (CREATE_COMMIT, _git_receipt(CREATED[:7])),
        ("git rev-parse HEAD", CREATED + "\n"),
        ("git revert --no-edit " + CREATED, revert),
        ("git rev-parse HEAD", REVERTED + "\n"),
    ])
    view = run.view("repository_lineage")
    data = view.data
    created, head, request, reverted, new_head = data["rows"]
    assert view.availability["status"] == "partial"
    assert [row["basis"] for row in data["rows"]] == [
        "recorded_git_commit_receipt", "recorded_git_head_result", "recorded_git_revert_request",
        "recorded_git_revert_receipt", "recorded_git_head_result",
    ]
    assert created["commit"] == {
        "relationship": "created_by_recorded_commit", "oid": CREATED, "abbreviated_oid": CREATED[:7],
        "identity_basis": "adjacent_recorded_head", "reverted_oid": None,
        "head_source_ref": head["source_ref"], "head_result_source_ref": head["result_source_ref"],
    }
    assert head["commit"] == {"oid": CREATED, "relationship": "head_at_recorded_query"}
    assert reverted["commit"] == {
        "relationship": "created_by_recorded_revert", "oid": REVERTED, "abbreviated_oid": REVERTED[:7],
        "identity_basis": "adjacent_recorded_head", "reverted_oid": CREATED,
        "head_source_ref": new_head["source_ref"], "head_result_source_ref": new_head["result_source_ref"],
    }
    assert request["revert"]["requested_commit_oid"] == CREATED
    assert all(row["status"] == "succeeded" and row["task"]["prompt_ref"]["step_position"] == 0 for row in data["rows"])
    assert created["result_source_ref"]["raw_index"] == 2 and head["source_ref"]["raw_index"] == 3
    assert lineage.build_repository_lineage(run, limit=1)["rows"] == [created]
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.Draft202012Validator(tv.view_schema("repository_lineage")).validate(view.to_dict())


@pytest.mark.parametrize("barrier", ["other-tool", "other-task", "other-workspace", "wrong-prefix", "opaque-head"])
def test_exact_head_does_not_resolve_an_abbreviation_across_a_boundary(tmp_path, barrier):
    operations = [(CREATE_COMMIT, _git_receipt(CREATED[:7]))]
    head = ("git rev-parse HEAD", CREATED + "\n")
    if barrier == "other-tool":
        operations.append(("git status --short", ""))
    elif barrier == "other-task":
        operations.append("Review a second independent request.")
    elif barrier == "other-workspace":
        head = (*head, {"cwd": "/another-worktree"})
    elif barrier == "wrong-prefix":
        head = (head[0], REVERTED + "\n")
    else:
        head = (head[0], "HEAD is " + CREATED + "\n")
    operations.append(head)
    run = _native_claude_git(tmp_path / "recording.jsonl", operations)
    receipt = lineage.build_repository_lineage(run)["rows"][0]
    assert receipt["commit"]["identity_basis"] == "abbreviated_receipt"
    assert receipt["commit"]["oid"] == receipt["commit"]["abbreviated_oid"] == CREATED[:7]
    assert receipt["commit"]["head_source_ref"] is receipt["commit"]["head_result_source_ref"] is None


@pytest.mark.parametrize(("command", "stdout", "qualifiers"), [
    (CREATE_COMMIT + " && git status", _git_receipt(CREATED[:7]), {}),
    ("git commit -m \"$(printf 'Fix the boundary')\"", _git_receipt(CREATED[:7]), {}),
    (CREATE_COMMIT, "stdout before receipt\n" + _git_receipt(CREATED[:7]), {}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7], "Wrong subject"), {}),
    (CREATE_COMMIT, f"[main {CREATED[:7]}] Fix the boundary\n", {}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7]) + _git_receipt(REVERTED[:7]), {}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7]), {"error": True}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7]), {"receipt": {"output_truncated": True}}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7]), {"receipt": {"backgroundTaskId": "waiting"}}),
    (CREATE_COMMIT, _git_receipt(CREATED[:7]), {"receipt": {"stdout": "Another result"}}),
])
def test_native_receipt_requires_exact_successful_command_and_complete_matching_result(tmp_path, command, stdout, qualifiers):
    run = _native_claude_git(tmp_path / "recording.jsonl", [(command, stdout, qualifiers)])
    report = lineage.build_repository_lineage(run)
    assert not report["rows"] and "created_commit_not_recorded" in report["coverage"]["unavailable"]


def test_git_receipts_without_verified_result_provenance_never_establish_a_creation():
    run = _scope(_step(_tool("shell", {"command": CREATE_COMMIT}, output=_git_receipt(CREATED[:7]), exit=0)))
    assert lineage.build_repository_lineage(run)["coverage"]["commit"] == 0


def test_reused_or_mixed_native_receipts_never_establish_a_creation(tmp_path):
    path = tmp_path / "recording.jsonl"
    run = _native_claude_git(path, [(CREATE_COMMIT, _git_receipt(CREATED[:7]))])
    calls = run.steps[1]["tool_calls"]
    [receipt] = calls
    saved = deepcopy(receipt)
    fields = receipt["metadata"]["field_evidence"]
    fields["tool_outcomes"]["source_refs"][0]["raw_index"] += 1
    assert lineage.build_repository_lineage(run)["coverage"]["commit"] == 0
    calls[0] = saved
    calls.append(deepcopy(saved))
    assert lineage.build_repository_lineage(run)["coverage"]["commit"] == 0


@pytest.mark.parametrize(("length", "identity"), [(40, "abbreviated_receipt"), (64, "full_receipt")])
def test_native_codex_git_receipts_use_exact_terminal_results_and_distinguish_oid_width(tmp_path, length, identity):
    oid = "1234567890abcdef" * 4
    run = _native_codex_git(tmp_path / "recording.jsonl", [
        (CREATE_COMMIT, _git_receipt(oid[:length]), 0),
        ("git revert --no-edit " + CREATED, _git_receipt(REVERTED[:7], 'Revert "Fix the boundary"'), 1),
    ])
    data = lineage.build_repository_lineage(run)
    created, failed = data["rows"]
    assert created["commit"]["oid"] == oid[:length] and created["commit"]["identity_basis"] == identity
    assert created["result_source_ref"]["raw_index"] == 4 and created["source_ref"]["raw_index"] == 3
    assert failed["kind"] == "revert" and failed["status"] == "failed"
    assert ("exact_commit_identity_not_recorded" in data["coverage"]["unavailable"]) == (length == 40)


@pytest.mark.parametrize(("created_dir", "head_dir", "retained", "confirmed"), [
    ("/recorded-worktree", "/recorded-worktree", True, True),
    (r"C:\recorded-worktree", r"C:\recorded-worktree", True, True),
    ("relative-worktree", "relative-worktree", True, False),
    ("/recorded-worktree", "/other-worktree", True, False),
    (None, None, False, False),
    ({"path": "/recorded-worktree"}, {"path": "/recorded-worktree"}, False, False),
    ("/recorded\nworktree", "/recorded\nworktree", False, False),
])
def test_codex_only_matches_next_head_with_its_recorded_absolute_workdir(
    tmp_path, created_dir, head_dir, retained, confirmed,
):
    run = _native_codex_git(tmp_path / "recording.jsonl", [
        (CREATE_COMMIT, _git_receipt(CREATED[:7]), 0, created_dir),
        ("git rev-parse HEAD", CREATED + "\n", 0, head_dir),
    ])
    call, head_call = run.steps[1]["tool_calls"]
    assert set(call["input"]) == set(head_call["input"]) == {"command"}
    assert call["metadata"].get("cwd") == (created_dir if retained else None)
    assert head_call["metadata"].get("cwd") == (head_dir if retained else None)
    created, head = run.view("repository_lineage").data["rows"]
    assert created["task"]["prompt_ref"]["step_position"] == head["task"]["prompt_ref"]["step_position"] == 0
    if confirmed:
        assert created["workspace_scope"] == head["workspace_scope"] and created["workspace_scope"]
        assert created["commit"]["oid"] == CREATED
        assert created["commit"]["identity_basis"] == "adjacent_recorded_head"
        assert created["commit"]["head_source_ref"] == head["source_ref"]
    else:
        assert created["commit"]["oid"] == CREATED[:7]
        assert created["commit"]["identity_basis"] == "abbreviated_receipt"
        assert created["commit"]["head_source_ref"] is None


def test_unclassified_command_or_different_workspace_breaks_inverse_applicability():
    run = _scope(_edit("old", "new"), _step(_tool("shell", {"command": "recorded opaque wrapper"})),
                 _edit("new", "old"), {**_edit("old", "new"), "cwd": "/different-worktree"})
    assert lineage.build_repository_lineage(run)["coverage"]["revert"] == 0


def test_paging_and_schema_expose_only_bounded_rows_stable_ids_and_exact_positions(monkeypatch):
    jsonschema = pytest.importorskip("jsonschema")
    run = _scope(*[_step(_tool("write", {"filePath": "src/main.py", "content": "x" * 2100})) for _ in range(5)])
    monkeypatch.setattr(lineage, "MAX_ROWS", 3)
    first = lineage.build_repository_lineage(run, limit=2)
    last = lineage.build_repository_lineage(run, offset=2, limit=2)
    schema = lineage.repository_lineage_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    envelope = {"schema_version": 2, "id": "repository_lineage", "title": "Lineage", "kind": "summary",
                "description": "Recorded repository lineage"}
    validator.validate({**envelope, "data": first})
    validator.validate({**envelope, "data": last})
    assert first["window"] == {"offset": 0, "limit": 2, "total": 3, "next_offset": 2}
    assert last["window"] == {"offset": 2, "limit": 2, "total": 3, "next_offset": None}
    assert first["coverage"] == last["coverage"]
    assert first["coverage"]["file_version"] == 5 and first["coverage"]["rows_truncated"]
    assert last["rows"][0]["source_ref"]["step_position"] == 3
    assert last["rows"][0]["version"]["previous_version_id"] == first["rows"][-1]["id"]
    for row in first["rows"]:
        assert row["version"]["preview_truncated"] and len(row["version"]["text_preview"]) == 2048
    for args in ({"offset": -1}, {"limit": True}, {"limit": 201}):
        with pytest.raises(ValueError, match="invalid_repository_lineage_window"):
            lineage.build_repository_lineage(run, **args)


def test_all_lineage_row_kinds_match_the_view_schema():
    jsonschema = pytest.importorskip("jsonschema")
    run = _scope(_step(_tool("write", {"filePath": "src/main.py", "content": "Recorded text"})),
                 _step(_tool("apply_patch", {"patch": GIT_RENAME})),
                 _edit("before", "after"), _edit("after", "before"),
                 _step(_tool("shell", {"command": "git rev-parse HEAD"}, output=OID + "\n", exit=0)))
    data = lineage.build_repository_lineage(run)
    assert {row["kind"] for row in data["rows"]} == {"file_version", "hunk", "rename", "revert", "commit"}
    validator = jsonschema.Draft202012Validator(lineage.repository_lineage_schema())
    validator.validate({"schema_version": 2, "id": "repository_lineage", "title": "Lineage", "kind": "summary",
                        "description": "Recorded repository lineage", "data": data})
