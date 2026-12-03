"""Artifact declarations stay source-exact, bounded and inert."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import artifact_inventory as inventory
from agent_trajviz.insight.artifact_inventory import (
    ArtifactInventoryError,
    artifact_snapshot_sha256,
    build_artifact_inventory,
    build_artifact_inventory_index,
)


def controlled_artifacts_run():
    steps = [{"role": "user" if i in (0, 100) else "assistant", "text_preview": f"Recorded message {i}",
              "tokens": {"total": i, "input": i, "output": 0}} for i in range(145)]
    for position in (0, 99, 100, 144):
        steps[position]["parts"] = [{"type": "text", "text": "Recorded content"},
                                    {"type": "image", "mime": "image/png", "path": f"../unopened/{position}.png"}]
    steps[100]["parts"].append({"type": "audio", "source": {"media_type": "audio/mpeg", "path": "https://invalid.example/a.mp3", "duration_sec": 0}})
    return tv.Trajectory.from_steps(steps)


def atif_document():
    content = [{"type": "text", "text": "Inspect the image"},
               {"type": "image", "source": {"media_type": "image/png", "path": "../unopened/image.png"}},
               {"type": "audio", "source": {"media_type": "audio/mp3", "path": "https://invalid.example/a.mp3", "duration_sec": 0}}]
    child = {"schema_version": "ATIF-v1.8", "agent": {"name": "Controlled agent", "version": "1"},
             "trajectory_id": "shared", "session_id": "shared", "steps": [{"step_id": 1, "source": "user", "message": content}]}
    return {"schema_version": "ATIF-v1.8", "agent": {"name": "Controlled agent", "version": "1"},
            "trajectory_id": "shared", "session_id": "shared", "steps": [{"step_id": 1, "source": "agent",
                "message": content, "reasoning_content": "Recorded reasoning", "tool_calls": [
                    {"tool_call_id": "reused", "function_name": "read_file", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "reused", "content": content}]}}] + [
                    {"step_id": i, "source": "agent", "message": f"Recorded response {i}"} for i in range(2, 144)],
            "subagent_trajectories": [copy.deepcopy(child), {**copy.deepcopy(child), "trajectory_id": "other"}]}


def write_atif(tmp_path):
    path = tmp_path / "controlled.atif.json"
    path.write_text(json.dumps(atif_document()), encoding="utf-8")
    return tv.load(path)


def test_long_fixture_inventory_preserves_exact_positions_and_accounting():
    run = controlled_artifacts_run()
    before = copy.deepcopy(run.to_dict(include_raw=True))
    report = build_artifact_inventory(run)
    assert report["scope"]["total_source_steps"] == 145
    assert report["scope"]["total_references"] == 5
    assert report["scope"]["index_complete"] is True and report["scope"]["capture_complete"] is None
    assert [row["source_ref"]["step_position"] for row in report["rows"]] == [0, 99, 100, 100, 144]
    assert [row["source_ref"]["part_index"] for row in report["rows"]] == [1, 1, 1, 2, 1]
    assert report["coverage"]["by_kind"] == {"image": 4, "audio": 1, "video": 0, "file": 0}
    assert report["rows"][3]["declared_duration_s"] == 0
    assert all(row["recorded_hash"] is None and row["availability"] == "reference_only" for row in report["rows"])
    assert run.to_dict(include_raw=True) == before


def test_locators_are_literal_no_reads_decodes_network_or_commands():
    locators = ["../outside/a.png", "/never/open/a.png", "file:///never/open/a.png", "https://invalid.example/a.png",
                "<img src=x onerror=alert(1)>", "data:image/png;base64,INLINE_CANARY"]
    run = tv.Trajectory.from_steps([{"parts": [{"type": "image", "path": value} for value in locators]}])
    with patch("builtins.open", side_effect=AssertionError("no source reads")), \
         patch("io.open", side_effect=AssertionError("no source reads")), \
         patch("urllib.request.urlopen", side_effect=AssertionError("no network")), \
         patch("socket.create_connection", side_effect=AssertionError("no network")), \
         patch("subprocess.run", side_effect=AssertionError("no commands")), \
         patch("base64.b64decode", side_effect=AssertionError("no inline decode")):
        report = build_artifact_inventory(run)
    assert [row["declared_locator"] for row in report["rows"][:-1]] == locators[:-1]
    inline = report["rows"][-1]
    assert inline["declared_locator"] is None and inline["reference_detail"] == "not_retained"
    assert "inline_payload_not_retained" in inline["reason_codes"]
    assert "INLINE_CANARY" not in json.dumps(report)


def test_atif_ordered_media_observations_have_exact_existing_pointers_and_no_duplicates(tmp_path):
    run = write_atif(tmp_path)
    report = build_artifact_inventory(run)
    assert report["scope"]["total_references"] == 8
    rows = report["rows"]
    assert [row["source_ref_basis"] for row in rows[:4]] == ["atif_content", "atif_content", "atif_observation", "atif_observation"]
    assert report["scope"]["total_source_steps"] == 145
    assert [row["source_ref"]["part_index"] for row in rows[:4]] == [2, 3, 5, 5]
    assert [row["content_index"] for row in rows[:4]] == [None, None, 1, 2]
    assert rows[2]["source_ref"]["call_id"] == "reused"
    assert rows[2]["source_ref"]["tool_call_index"] is None
    assert len({row["id"] for row in rows}) == 8
    assert len({row["source_ref"]["thread_id"] for row in rows}) == 3
    native = atif_document()
    for row in rows:
        value = native
        for token in row["source_ref"]["json_pointer"].split("/")[1:]:
            value = value[int(token)] if isinstance(value, list) else value[token.replace("~1", "/").replace("~0", "~")]
        assert value["type"] == row["kind"]
        assert row["source_ref"]["trajectory_id"] in {"shared", "other"}
        assert row["source_ref"]["member_id"] is not None


def test_pi_image_marker_is_named_metadata_not_lookalike_text(tmp_path):
    events = [{"type": "session", "version": 3, "id": "controlled", "timestamp": "2026-01-01T00:00:00Z", "cwd": "/controlled"},
              {"type": "message", "id": "u", "timestamp": "2026-01-01T00:00:01Z", "message": {"role": "user", "content": [
                  {"type": "text", "text": "[Image: image/jpeg]"},
                  {"type": "image", "mimeType": "image/png", "data": "INLINE_CANARY"}]}}]
    path = tmp_path / "pi.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    report = build_artifact_inventory(tv.load(path))
    [row] = report["rows"]
    assert row["source_ref_basis"] == "pi_image_marker" and row["source_ref"]["part_index"] == 1
    assert row["declared_mime"] == "image/png" and row["declared_locator"] is None
    assert "INLINE_CANARY" not in json.dumps(report)
    foreign = tv.Trajectory.from_steps([{"parts": [{"type": "text", "metadata": {"pi_image": {"mimeType": "image/png"}}}]}])
    assert build_artifact_inventory(foreign)["rows"] == []


def test_codex_retains_only_attachment_presence(tmp_path):
    records = [{"type": "session_meta", "payload": {"id": "controlled", "cwd": "/controlled"}},
               {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [
                   {"type": "input_image", "image_url": "data:image/png;base64,INLINE_CANARY"},
                   {"type": "input_file", "filename": "/unopened/private.txt", "file_data": "PRIVATE_CANARY"}]}}]
    path = tmp_path / "codex.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in records), encoding="utf-8")
    report = build_artifact_inventory(tv.load(path))
    assert [row["kind"] for row in report["rows"]] == ["image", "file"]
    assert all(row["source_ref_basis"] == "codex_presence" and row["reference_detail"] == "presence_only"
               and row["declared_locator"] is None for row in report["rows"])
    assert not any(marker in json.dumps(report) for marker in ("INLINE_CANARY", "PRIVATE_CANARY", "/unopened/private.txt"))


def test_opencode_typed_file_wrapper_uses_declarations_not_tool_output():
    run = tv.Trajectory.from_steps([{"parts": [
        {"type": "file", "raw": {"type": "file", "mime": "image/png", "url": "https://invalid.example/a.png", "filename": "a.png"}},
        {"type": "tool_call", "output": '{"type":"image","path":"invented.png"}'}],
        "tool_calls": [{"tool_name": "read", "output": {"type": "image", "path": "invented.png"}}]}], format="opencode")
    [row] = build_artifact_inventory(run)["rows"]
    assert row["kind"] == "file" and row["source_ref_basis"] == "opencode_file"
    assert row["declared_mime"] == "image/png" and row["declared_locator"] == "https://invalid.example/a.png"
    foreign = tv.Trajectory.from_steps([{"parts": [{"type": "file", "raw": {"path": "not-a-canonical-declaration"}}]}])
    assert build_artifact_inventory(foreign)["rows"][0]["declared_locator"] is None


@pytest.mark.parametrize("flags,status", [({"redacted": True}, "redacted"), ({"hidden": True}, "hidden"),
                                        ({"metadata": {"encrypted": True}}, "hidden"),
                                        ({"observability": "unknown"}, "unknown")])
def test_source_visibility_is_independent_of_local_preview(flags, status):
    run = tv.Trajectory.from_steps([{"parts": [{"type": "image", "path": "WITHHELD_CANARY", "mime": "image/png", **flags}]}])
    [row] = build_artifact_inventory(run)["rows"]
    assert row["observability"] == status and row["availability"] == status
    if status != "unknown":
        assert row["declared_locator"] is None and row["declared_mime"] is None
        assert row["reference_detail"] == "not_retained"
        assert "WITHHELD_CANARY" not in json.dumps(row)


def test_literal_limits_and_invalid_duration_are_explicit_without_hash_claims():
    run = tv.Trajectory.from_steps([{"parts": [{"type": "video", "mime": "x" * 600, "path": "p" * 5000,
                                               "duration_sec": True, "sha256": "a" * 64}]}])
    [row] = build_artifact_inventory(run)["rows"]
    assert len(row["declared_mime"]) == 512 and len(row["declared_locator"]) == 4096
    assert row["truncated_fields"] == {"declared_mime": 88, "declared_locator": 904}
    assert row["declared_duration_s"] is None and row["recorded_hash"] is None
    assert "declaration_preview_limited" in row["reason_codes"]


def test_duplicate_native_indices_and_foreign_native_metadata_do_not_redirect_refs():
    run = tv.Trajectory.from_steps([{"index": 7, "parts": [{"type": "image"}],
                                    "_atif": {"trajectory_id": "fake", "step_pointer": "/wrong"}} for _ in range(2)])
    for step in run.steps:
        step["index"] = 7
    rows = build_artifact_inventory(run)["rows"]
    assert [row["source_ref"]["step_position"] for row in rows] == [0, 1]
    assert all(row["source_ref"]["workflow_index"] is None and "json_pointer" not in row["source_ref"] for row in rows)
    assert rows[0]["id"] != rows[1]["id"]


def test_document_attachments_are_file_references(tmp_path):
    # Tasks and Workflow roles already treat a document part as a user
    # attachment; a session whose only attachment is a PDF is not empty.
    [row] = build_artifact_inventory(tv.Trajectory.from_steps([{"parts": [{"type": "document", "path": "spec.pdf"}]}]))["rows"]
    assert row["kind"] == "file" and row["declared_locator"] == "spec.pdf" and row["source_ref_basis"] == "canonical_part"
    events = [{"type": "user", "sessionId": "s1", "uuid": "u1", "timestamp": "2026-11-01T09:00:00.000Z",
               "message": {"role": "user", "content": [
                   {"type": "text", "text": "Summarize the attached specification."},
                   {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "PDF_PAYLOAD_CANARY"}}]}},
              {"type": "assistant", "sessionId": "s1", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-11-01T09:00:01.000Z",
               "message": {"role": "assistant", "id": "r1", "model": "fixture-model", "usage": {"input_tokens": 3, "output_tokens": 1},
                           "content": [{"type": "text", "text": "Done."}]}}]
    path = tmp_path / "pdf-only.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    view = tv.load(path).view("artifact_inventory")
    report = view.data
    assert report["scope"]["total_references"] == 1 and view.availability["status"] == "partial"
    assert report["coverage"]["by_kind"] == {"image": 0, "audio": 0, "video": 0, "file": 1}
    [row] = report["rows"]
    assert row["kind"] == "file" and row["availability"] == "reference_only"
    assert (row["source_ref"]["step_position"], row["source_ref"]["part_index"]) == (0, 1)
    assert "PDF_PAYLOAD_CANARY" not in json.dumps(report)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(view.to_dict(), tv.view_schema("artifact_inventory"))


def test_claude_code_media_and_document_blocks_keep_recorded_declarations(tmp_path):
    # Claude Code keeps each native content block under ``raw``. Its source
    # media type and URL are declarations; an inline payload is never copied.
    blocks = [{"type": "text", "text": "Compare these attachments."},
              {"type": "image", "source": {"type": "url", "url": "https://invalid.example/shot.png"}},
              {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "IMAGE_PAYLOAD_CANARY"}},
              {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "PDF_PAYLOAD_CANARY"}},
              {"type": "document", "source": {"type": "url", "url": "https://invalid.example/spec.pdf"}},
              {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "TEXT_PAYLOAD_CANARY"}},
              {"type": "document", "source": {"type": "content", "content": [{"type": "text", "text": "BLOCK_PAYLOAD_CANARY"}]}}]
    events = [{"type": "user", "sessionId": "s1", "uuid": "u1", "timestamp": "2026-11-01T09:00:00.000Z",
               "message": {"role": "user", "content": blocks}},
              {"type": "assistant", "sessionId": "s1", "uuid": "a1", "parentUuid": "u1", "timestamp": "2026-11-01T09:00:01.000Z",
               "message": {"role": "assistant", "id": "r1", "model": "fixture-model", "usage": {"input_tokens": 3, "output_tokens": 1},
                           "content": [{"type": "text", "text": "Done."}]}}]
    path = tmp_path / "attachments.jsonl"
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    view = tv.load(path).view("artifact_inventory")
    report = view.data
    assert [(row["kind"], row["source_ref"]["part_index"], row["source_ref_basis"], row["declared_mime"],
             row["declared_locator"], row["reference_detail"]) for row in report["rows"]] == [
        ("image", 1, "claude_content", None, "https://invalid.example/shot.png", "declared_reference"),
        ("image", 2, "claude_content", "image/png", None, "not_retained"),
        ("file", 3, "claude_content", "application/pdf", None, "not_retained"),
        ("file", 4, "claude_content", None, "https://invalid.example/spec.pdf", "declared_reference"),
        ("file", 5, "claude_content", "text/plain", None, "not_retained"),
        ("file", 6, "claude_content", None, None, "not_retained")]
    for row in report["rows"]:
        assert "normalized_presence_only" not in row["reason_codes"]
        assert ("inline_payload_not_retained" in row["reason_codes"]) is (row["reference_detail"] == "not_retained")
    assert "PAYLOAD_CANARY" not in json.dumps(report)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(view.to_dict(), tv.view_schema("artifact_inventory"))
    # Another format's part with the same shape is not a Claude content block.
    [foreign] = build_artifact_inventory(tv.Trajectory.from_steps([{"parts": [{"type": "image", "raw": blocks[2]}]}]))["rows"]
    assert foreign["source_ref_basis"] == "canonical_part" and foreign["declared_mime"] is None


def test_opencode_v2_file_attachments_keep_recorded_declarations(tmp_path):
    # OpenCode 2.x records typed user ``files``, which normalize to a file part
    # whose declaration is under ``raw.data`` instead of 1.x top-level fields.
    document = {"info": {"id": "ses_v2", "title": "Controlled v2", "version": "2.1.4", "location": {"directory": "/controlled"},
                         "model": {"id": "fixture-model", "providerID": "fixture"}, "time": {"created": 1000, "updated": 4000}},
                "messages": [
                    {"id": "msg_u", "type": "user", "time": {"created": 1000}, "text": "Use the attached files.",
                     "files": [{"path": "notes/input.txt", "mime": "text/plain"},
                               {"path": "/controlled/screens/shot.png", "mime": "image/png"}]},
                    {"id": "msg_a", "type": "assistant", "agent": "build", "time": {"created": 1100, "completed": 3000},
                     "model": {"id": "fixture-model", "providerID": "fixture"}, "finish": "stop",
                     "tokens": {"input": 5, "output": 2, "reasoning": 0, "cache": {"read": 0, "write": 0}},
                     "content": [{"type": "text", "text": "Read them."}]},
                    {"id": "msg_i", "type": "idle", "time": {"created": 4000}, "outcome": "succeeded"}]}
    path = tmp_path / "opencode-v2.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    report = build_artifact_inventory(tv.load(path))
    assert [(row["kind"], row["source_ref_basis"], row["declared_mime"], row["declared_locator"], row["reference_detail"])
            for row in report["rows"]] == [
        ("file", "opencode_file", "text/plain", "notes/input.txt", "declared_reference"),
        ("file", "opencode_file", "image/png", "/controlled/screens/shot.png", "declared_reference")]
    assert not any("normalized_presence_only" in row["reason_codes"] for row in report["rows"])
    # A canonical part's ``data`` is not an OpenCode attachment declaration.
    [foreign] = build_artifact_inventory(tv.Trajectory.from_steps([{"parts": [
        {"type": "file", "data": {"path": "not-a-canonical-declaration", "mime": "text/plain"}}]}]))["rows"]
    assert foreign["declared_locator"] is None and foreign["declared_mime"] is None


def test_empty_inventory_has_known_zero_references_with_unknown_source_coverage():
    run = tv.Trajectory.from_steps([{"parts": [{"type": "text", "text": "[Image: image/png]"}],
                                    "tool_calls": [{"tool_name": "read", "output": "https://invalid.example/image.png"}]}])
    report = build_artifact_inventory(run)
    assert report["rows"] == [] and report["selected"] is None
    assert report["scope"]["total_references"] == 0 and report["scope"]["index_complete"] is True
    assert report["scope"]["capture_complete"] is None
    assert report["scope"]["adapter_coverage"] == "recognized_normalized_parts_only"
    assert report["coverage"]["steps_with_references"] == 0
    assert report["lookup"]["status"] == "not_requested"


def test_reference_after_ui_window_uses_full_run_position():
    steps = [{"text_preview": f"Recorded response {position}"} for position in range(2105)]
    steps[-1]["parts"] = [{"type": "file", "path": "tail.txt", "mime": "text/plain"}]
    run = tv.Trajectory.from_steps(steps)
    run.steps[0]["index"] = run.steps[-1]["index"] = 0
    [row] = build_artifact_inventory(run, step_position=2104)["rows"]
    assert row["source_ref"]["step_position"] == 2104 and row["source_ref"]["workflow_index"] is None
    assert row["source_ref"]["part_index"] == 0 and row["declared_locator"] == "tail.txt"


def test_paging_and_global_lookup_preserve_coverage_and_are_defensive():
    run = controlled_artifacts_run()
    index = build_artifact_inventory_index(run)
    full = build_artifact_inventory(run, index=index)
    selected_id = full["rows"][-1]["id"]
    page = build_artifact_inventory(run, step_position=100, limit=1, reference_id=selected_id, index=index)
    assert page["scope"] == full["scope"] and page["coverage"] == full["coverage"]
    assert page["window"] == {"step_position": 100, "offset": 0, "limit": 1, "returned": 1, "total": 2, "has_more": True, "next_offset": 1}
    assert page["lookup"]["status"] == "found" and page["selected"]["source_ref"]["step_position"] == 144
    page["selected"]["declared_locator"] = "mutated"
    page["rows"][0]["source_ref"]["step_position"] = 0
    assert build_artifact_inventory(run, reference_id=selected_id, index=index)["selected"] == full["rows"][-1]
    assert build_artifact_inventory(run, reference_id="unknown", index=index)["lookup"]["status"] == "not_found"
    assert build_artifact_inventory(run, offset=100, index=index)["rows"] == []
    with pytest.raises(TypeError):
        index.rows[0]["declared_locator"] = "mutated"


@pytest.mark.parametrize("option", [{"offset": True}, {"offset": -1}, {"limit": 0}, {"limit": 101},
                                    {"step_position": True}, {"step_position": 145}, {"reference_id": ""}])
def test_invalid_controls_have_fixed_safe_errors(option):
    with pytest.raises(ArtifactInventoryError) as error:
        build_artifact_inventory(controlled_artifacts_run(), **option)
    assert str(error.value) == "Artifact references could not be inspected."
    assert error.value.code in {"invalid_window", "invalid_position", "invalid_reference_id"}


def test_index_cannot_be_reused_for_a_different_snapshot():
    run = controlled_artifacts_run()
    with pytest.raises(ArtifactInventoryError, match="Artifact references") as error:
        build_artifact_inventory(controlled_artifacts_run(), index=build_artifact_inventory_index(run))
    assert error.value.code == "index_source_mismatch"


@pytest.mark.parametrize("limit_name", ["MAX_STEPS", "MAX_PARTS", "MAX_REFERENCES", "MAX_CONTENT_ITEMS"])
def test_index_limits_are_explicit_and_unknown_lookup_does_not_claim_absence(tmp_path, monkeypatch, limit_name):
    run = write_atif(tmp_path)
    monkeypatch.setattr(inventory, limit_name, 1)
    report = build_artifact_inventory(run, reference_id="off-prefix-reference")
    assert report["scope"]["index_complete"] is False
    assert report["scope"]["capture_complete"] is None
    assert report["lookup"]["status"] == "unknown_due_to_index_limit"
    if limit_name == "MAX_CONTENT_ITEMS":
        assert report["coverage"]["content_items_limited"] is True


def test_snapshot_limits_named_in_workflow_are_the_enforced_budget(monkeypatch):
    # Workflow names these limits when a recording exceeds them before any
    # part is indexed. Nesting counts from the recorded step, at depth zero.
    def snapshot(value):
        return artifact_snapshot_sha256(tv.Trajectory.from_steps(
            [{"role": "user", "text_preview": "Recorded message", "extra": value}]))

    def leaf_at(depth):
        value = "leaf"
        for _ in range(depth - 1):
            value = [value]
        return value

    snapshot(leaf_at(inventory.MAX_SNAPSHOT_DEPTH))
    with pytest.raises(ArtifactInventoryError) as error:
        snapshot(leaf_at(inventory.MAX_SNAPSHOT_DEPTH + 1))
    assert error.value.code == "snapshot_limit"
    for limit_name in ("MAX_SNAPSHOT_NODES", "MAX_SNAPSHOT_BYTES"):
        with monkeypatch.context() as patched:
            patched.setattr(inventory, limit_name, 1)
            with pytest.raises(ArtifactInventoryError) as error:
                snapshot("leaf")
        assert error.value.code == "snapshot_limit"


@pytest.mark.parametrize("raw", [False, True])
def test_source_free_full_light_replay_preserves_inventory(tmp_path, raw):
    run = write_atif(tmp_path)
    report = build_artifact_inventory(run)
    payload = run.to_dict(include_raw=raw)
    for path in tmp_path.iterdir():
        path.unlink()
    replay = tv.Trajectory.from_dict(payload)
    assert build_artifact_inventory(replay) == report


def test_snapshot_excludes_source_paths_but_changes_for_recorded_reference():
    run = controlled_artifacts_run()
    before = artifact_snapshot_sha256(run)
    run.steps[0]["source_path"] = "/other/local/source.json"
    assert artifact_snapshot_sha256(run) == before
    run.steps[0]["parts"][1]["path"] = "other.png"
    assert artifact_snapshot_sha256(run) != before


def test_shipped_schema_validates_actual_report_and_rejects_extra_claim():
    jsonschema = pytest.importorskip("jsonschema")
    path = Path(__file__).parents[1] / "agent_trajviz/schemas/artifact_inventory.schema.json"
    schema = json.loads(path.read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    value = {"schema_version": 2, "id": "artifact_inventory", "title": "Artifact references", "kind": "table",
             "description": "Recorded media and file references with exact Workflow positions and availability.",
             "data": build_artifact_inventory(controlled_artifacts_run())}
    jsonschema.validate(value, schema)
    value["data"]["rows"][0]["verified"] = True
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(value, schema)
