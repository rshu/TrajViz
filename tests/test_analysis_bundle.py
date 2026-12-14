"""Exact selected offline components and value-free privacy observations."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError
from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz import analysis_bundle as module
from agent_trajviz.analysis_bundle import AnalysisBundle, BundleError, BundlePlan, prepare_analysis_bundle, read_analysis_bundle
from agent_trajviz.insight.review_notes import create_review_notes, revise_review_note
from test_wait_capture import capture_document

CANARY = "sk-" + "Ab9" * 12
FIXTURES = Path(__file__).resolve().parent / "fixtures"


def controlled_run(count=145):
    run = tv.Trajectory.from_steps([{"role": "user" if position in (0, 1001) else "assistant",
        "text_preview": f"Recorded operation {position}", "session_id": "controlled-bundle",
        **({"tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}} if position not in (0, 1001) else {})}
        for position in range(count)], source="/not-read/recording.json", sha256="b" * 64)
    for step in run.steps:
        step["index"] = 7
    run.raw["timing"] = {"total_duration": 14.0}
    run.raw["retained_native_marker"] = "CONTROLLED-NATIVE-ONLY"
    return run


def reviewer_notes(run):
    notes = create_review_notes(run, review_id="local-bundle-notebook")
    for identity, position in (("n1", 1), ("n2", len(run.steps) - 1)):
        notes = revise_review_note(run, notes, note_id=identity, reviewer="local-alias", timestamp="2026-12-01T00:00:00Z",
            body="Old retained body " + CANARY if identity == "n2" else "Local opinion 中文", step_position=position)
    return revise_review_note(run, notes, note_id="n2", reviewer="local-alias", timestamp="2026-12-01T00:00:00Z", withdraw=True)


def attached_run():
    run = controlled_run(6)
    requests = {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
        "capture_id": "controlled-client", "source": {"snapshot_sha256": run.request_capture_snapshot_sha256, "step_count": 6},
        "requests": [{"request_id": "r1", "canonical_position": 1, "body": {"system": "CLIENT-ONLY-" + CANARY,
            "tools": [], "messages": [], "parameters": {"temperature": 0.2}}}]}
    timing = capture_document()
    timing["source"]["snapshot_sha256"] = run.wait_capture_snapshot_sha256
    return run.with_request_capture(requests).with_wait_capture(timing)


def rewrite(plan, *, recording=None, manifest=None, notes=None):
    from agent_trajviz._analysis_bundle_archive import build_bundle_archive, read_bundle_archive
    archive = read_bundle_archive(plan.to_zip_bytes())
    data = plan.manifest if manifest is None else manifest
    members = {name: body for name, body in archive.members.items() if name != "manifest.json"}
    for name, value in (("recording.json", recording), ("review-notes.json", notes)):
        if value is not None:
            members[name] = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
            descriptor = next(item for item in data["members"] if item["name"] == name)
            descriptor.update(byte_size=len(members[name]), sha256=sha256(members[name]).hexdigest())
    return build_bundle_archive(data, members)


@pytest.mark.parametrize("profile", ["canonical", "recorded"])
def test_long_bundle_replay_retains_exact_positions_notes_history_and_accounting(profile):
    run = controlled_run(2105)
    notes = reviewer_notes(run)
    before = copy.deepcopy(run.to_dict(include_raw=True))
    ledger = run.view("session_tasks").data
    plan = prepare_analysis_bundle(run, profile=profile, notes=notes)
    loaded = read_analysis_bundle(plan.to_zip_bytes())
    assert loaded.run.view("session_tasks").data == ledger
    assert ledger["usage"]["tokens"] == 21030 and ledger["usage"]["cached_input"] == 12618
    assert loaded.notes.to_dict() == notes.to_dict()
    assert loaded.notes.document["notes"][1]["anchor"]["step_position"] == 2104
    assert "body" not in loaded.notes.document["notes"][1]["revisions"][-1]
    assert loaded.preview()["privacy"]["notes"] == {"total_notes": 2, "current_notes": 1, "withdrawn_notes": 1,
        "total_revisions": 3, "retained_bodies": 2, "history_retained": True}
    # The node budget ends inside this recording, after the selected notes.
    assert "/review_notes/notes/1/revisions/0/body" in {row["path"] for row in loaded.preview()["privacy"]["scan"]["match_fields"]}
    assert plan.preview() == loaded.preview()
    assert run.to_dict(include_raw=True) == before


def test_profile_and_overlay_omissions_are_explicit_and_do_not_mutate_attached_source():
    run = attached_run()
    original = copy.deepcopy(run.to_dict(include_raw=True))
    plan = prepare_analysis_bundle(run)
    loaded = read_analysis_bundle(plan.to_zip_bytes())
    assert loaded.run.request_capture is None and loaded.run.wait_capture is None and loaded.notes is None
    assert "retained_native_marker" not in loaded.run.raw
    assert b"CLIENT-ONLY-" not in plan.to_zip_bytes()
    assert plan.preview()["selection"] == {"profile": "canonical", "raw": False, "request_capture": False, "wait_capture": False, "review_notes": False}
    assert {item["component"] for item in plan.preview()["omissions"]} == {"raw", "request_capture", "wait_capture", "review_notes"}
    recorded = prepare_analysis_bundle(run, profile="recorded", include_request_capture=True, include_wait_capture=True)
    replay = read_analysis_bundle(recorded.to_zip_bytes()).run
    assert replay.request_capture == run.request_capture and replay.wait_capture == run.wait_capture
    assert replay.raw["retained_native_marker"] == "CONTROLLED-NATIVE-ONLY"
    for view in ("prompt_construction", "wait_accounting", "session_tasks", "usage_latency"):
        assert replay.view(view).data == run.view(view).data
    assert run.to_dict(include_raw=True) == original


@pytest.mark.parametrize("profile", ["canonical", "recorded"])
def test_bundle_preserves_structured_test_output_order(profile):
    call = {"tool_name": "shell", "tool_id": "check", "input": {"command": "pytest tests"},
            "status": "success", "output": {"stdout": "7 passed", "exit_code": 0}}
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Run tests"},
                                    {"role": "assistant", "tool_calls": [call]}], format="codex")
    before = run.view("session_tasks").data
    assert before["tasks"][0]["evidence"]["tests"][0]["output_excerpt"].startswith('{"stdout"')
    plan = prepare_analysis_bundle(run, profile=profile)
    replay = read_analysis_bundle(plan.to_zip_bytes())
    assert replay.run.view("session_tasks").data == before


def test_recorded_bundle_preserves_pi_prompt_section_order(tmp_path):
    from tests.test_prompt_pi import entry, header

    events = [header(),
              entry("sys", None, "system", sections={"preamble": "Base", "tools": "Tools", "cwd": "/project"}),
              entry("u", "sys", "user", "Fix the regression"),
              entry("a", "u", "assistant", "Done")]
    source = tmp_path / "pi.jsonl"
    source.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
    run = tv.load(source)
    before = run.view("prompt_construction").data
    assert [item["section"] for item in before["selected_request"]["system"]] == ["preamble", "tools", "cwd"]
    plan = prepare_analysis_bundle(run, profile="recorded")
    replay = read_analysis_bundle(plan.to_zip_bytes())
    assert replay.run.view("prompt_construction").data == before
    assert replay.preview() == plan.preview()


def test_unavailable_requested_capture_is_unknown_availability_not_fake_inclusion():
    run = controlled_run(6)
    plan = prepare_analysis_bundle(run, include_request_capture=True, include_wait_capture=True)
    preview = plan.preview()
    assert preview["selection"]["request_capture"] is preview["selection"]["wait_capture"] is False
    reasons = {entry["component"]: entry["reason"] for entry in preview["omissions"]}
    assert reasons["request_capture"] == reasons["wait_capture"] == "not_available"
    assert plan.selection_sha256 != prepare_analysis_bundle(run).selection_sha256


def test_privacy_preview_never_reveals_secret_values_aliases_or_object_keys():
    run = controlled_run()
    run.steps[1]["parts"] = [{"type": "text", "text": CANARY}]
    run.steps[2]["extension"] = {CANARY: "Bearer " + CANARY}
    notes = reviewer_notes(run)
    preview = prepare_analysis_bundle(run, profile="recorded", notes=notes).preview()
    encoded = json.dumps(preview, ensure_ascii=False)
    assert CANARY not in encoded and "local-alias" not in encoded and "Old retained body" not in encoded
    assert preview["privacy"]["scan"]["candidate_matches"] >= 4
    assert any(row["kind"] == "object_key" and "<key:" in row["path"] for row in preview["privacy"]["scan"]["match_fields"])
    assert "review_note_history_and_aliases" in {entry["id"] for entry in preview["privacy"]["classes"]}
    assert "native_raw_metadata" in {entry["id"] for entry in preview["privacy"]["classes"]}


@pytest.mark.parametrize("limit_name", ["MAX_SCAN_CHARACTERS", "MAX_SCAN_NODES", "MAX_FIELD_SCAN"])
def test_privacy_budget_exhaustion_stays_explicit(monkeypatch, limit_name):
    monkeypatch.setattr(module, limit_name, 5)
    scan = prepare_analysis_bundle(controlled_run()).preview()["privacy"]["scan"]
    assert scan["complete"] is False
    if limit_name == "MAX_SCAN_NODES":
        assert scan["total_characters"] is scan["omitted_characters"] is None
    else:
        assert scan["omitted_characters"] > 0


@pytest.mark.parametrize(("limit_name", "limit"), [("MAX_SCAN_NODES", 20_000), ("MAX_SCAN_CHARACTERS", 2048)])
def test_selected_notes_are_scanned_before_the_recording_budget(monkeypatch, limit_name, limit):
    monkeypatch.setattr(module, limit_name, limit)
    run = controlled_run()
    plan = prepare_analysis_bundle(run, notes=reviewer_notes(run))
    for preview in (plan.preview(), read_analysis_bundle(plan.to_zip_bytes()).preview()):
        privacy = preview["privacy"]
        assert privacy["scan"]["complete"] is False and privacy["scan"]["candidate_matches"] == 1
        assert [row["path"] for row in privacy["scan"]["match_fields"]] == ["/review_notes/notes/1/revisions/0/body"]
        assert "review_note_history_and_aliases" in {entry["id"] for entry in privacy["classes"]}


def test_token_counters_are_not_tool_io():
    def tool_io(steps):
        run = tv.Trajectory.from_steps(steps)
        run.raw["usage"] = {"input": 8, "output": 2}  # native counters, kept by the recorded profile
        classes = prepare_analysis_bundle(run, profile="recorded").preview()["privacy"]["classes"]
        return next((entry for entry in classes if entry["id"] == "tool_io"), None)

    steps = [{"role": "user", "text_preview": "Controlled prompt"},
             {"role": "assistant", "text_preview": "Controlled reply", "tokens": {"total": 10, "input": 8, "output": 2}}]
    assert tool_io(steps) is None
    call = {"tool_name": "bash", "input": {"cmd": "ls"}, "output": "ok"}
    assert tool_io([*steps, {"role": "assistant", "text_preview": "Controlled call", "tool_calls": [call]}]) == {
        "id": "tool_io", "fields": 4, "paths_truncated": 0, "paths": [
            "/recording/steps/2/parts/1/input", "/recording/steps/2/parts/1/output",
            "/recording/steps/2/tool_calls/0/input", "/recording/steps/2/tool_calls/0/output"]}


def test_native_run_prompt_and_outcome_are_not_tool_io(tmp_path, monkeypatch):
    # Native loaders keep the run's task prompt and outcome summary at raw input/output, with or without tool calls.
    monkeypatch.setattr(module, "MAX_PRIVACY_PATHS", 10_000)
    def classes(source):
        run = tv.load(str(source))
        assert isinstance(run.raw["input"], dict) and isinstance(run.raw["output"], dict)
        privacy = prepare_analysis_bundle(run, profile="recorded").preview()["privacy"]
        found = {entry["id"]: entry for entry in privacy["classes"]}
        assert "native_raw_metadata" in found
        return found

    codex = FIXTURES / "codex_current" / "root.jsonl"
    no_calls = tmp_path / "codex" / "root.jsonl"
    no_calls.parent.mkdir()
    no_calls.write_text("".join(line + "\n" for line in codex.read_text(encoding="utf-8").splitlines()
        if json.loads(line)["payload"].get("type") not in {"function_call", "function_call_output"}), encoding="utf-8")
    claude = tmp_path / "claude" / "session.jsonl"
    claude.parent.mkdir()
    claude.write_text("".join(json.dumps(record) + "\n" for record in (
        {"type": "user", "sessionId": "s", "uuid": "u1", "timestamp": "2026-10-26T10:00:00.000Z", "cwd": "/workspace",
         "message": {"role": "user", "content": "Controlled prompt"}},
        {"type": "assistant", "sessionId": "s", "uuid": "a1", "parentUuid": "u1",
         "timestamp": "2026-10-26T10:00:01.000Z", "message": {"role": "assistant", "id": "m1", "model": "fixture-model",
             "content": [{"type": "text", "text": "Controlled reply"}], "stop_reason": "end_turn",
             "usage": {"input_tokens": 3, "output_tokens": 2}}})), encoding="utf-8")
    assert "tool_io" not in classes(no_calls)
    found = classes(claude)
    assert "tool_io" not in found
    # The recorded prompt text stays counted as a retained text field.
    assert any(path.startswith("/recording/raw/input/") for path in found["retained_text_fields"]["paths"])
    for source in (codex, FIXTURES / "claude_current" / "session-current.jsonl"):
        paths = classes(source)["tool_io"]["paths"]
        assert any(path.startswith("/recording/raw/") for path in paths)  # native tool records are still tool data
        assert not {"/recording/raw/input", "/recording/raw/output"} & set(paths)


def test_unknown_format_and_origin_claim_are_not_leaked_as_preview_values():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Controlled"}], format=CANARY, sha256=CANARY)
    preview = prepare_analysis_bundle(run).preview()
    assert preview["source"]["format"] == "custom" and preview["source"]["origin_sha256"] is None
    assert CANARY not in json.dumps(preview)


def test_prepared_bytes_are_deterministic_owned_and_factory_only():
    run = controlled_run()
    first = prepare_analysis_bundle(run)
    assert prepare_analysis_bundle(run).to_zip_bytes() == first.to_zip_bytes()
    view = first.preview()
    view["selection"]["profile"] = "changed"
    manifest = first.manifest
    manifest["members"][0]["sha256"] = "0" * 64
    assert first.preview()["selection"]["profile"] == "canonical"
    assert first.manifest["members"][0]["sha256"] != "0" * 64
    with pytest.raises(FrozenInstanceError):
        first.selection_sha256 = "changed"
    for constructor in (BundlePlan, AnalysisBundle):
        with pytest.raises(BundleError) as error:
            constructor()
        assert error.value.code == "bundle_factory_required"
    run.steps[1]["text_preview"] = "Changed after preparation"
    assert read_analysis_bundle(first.to_zip_bytes()).run.steps[1]["text_preview"] != "Changed after preparation"


def test_replay_objects_and_reports_are_defensive_and_hashes_are_physical():
    plan = prepare_analysis_bundle(controlled_run(), notes=reviewer_notes(controlled_run()))
    body = plan.to_zip_bytes()
    loaded = read_analysis_bundle(body)
    assert loaded.physical_report["sha256"] == sha256(body).hexdigest() == plan.preview()["archive"]["sha256"]
    assert loaded.physical_report["sha256"] != loaded.run.sha256
    loaded.run.steps[1]["text_preview"] = "Caller mutation"
    loaded.physical_report["members"].clear()
    loaded.manifest["members"].clear()
    assert loaded.run.steps[1]["text_preview"] != "Caller mutation" and loaded.physical_report["members"]
    assert CANARY not in repr(loaded) and CANARY not in repr(plan)


def test_open_replays_previewed_bytes_once_without_a_second_preview(tmp_path, monkeypatch):
    # Opening follows a preview of the same archive bytes, so it decodes the
    # recording once and skips the privacy scan, pin and replay the preview built.
    run = controlled_run()
    notes = reviewer_notes(run)
    selected = tmp_path / "selected.zip"
    selected.write_bytes(prepare_analysis_bundle(run, profile="recorded", notes=notes).to_zip_bytes())
    previewed = read_analysis_bundle(selected)
    expected = previewed.run.to_dict(include_raw=True)
    scans, decodes = [], []
    privacy, decode = module._privacy, module._decode
    monkeypatch.setattr(module, "_privacy", lambda *args: scans.append(args) or privacy(*args))
    monkeypatch.setattr(module, "_decode", lambda data, *, maximum: decodes.append(maximum) or decode(data, maximum=maximum))
    opened, opened_notes, artifacts = module._open_verified_bundle(selected, archive_sha256=previewed.physical_report["sha256"])
    assert not artifacts.previews
    assert scans == [] and decodes.count(module._MAX_RECORDING) == 1
    assert opened.to_dict(include_raw=True) == expected and opened_notes.to_dict() == notes.to_dict()
    # The replay keeps the consumed archive's export protection.
    assert opened._artifact_input_sources == (str(selected),) == opened_notes._input_sources
    decodes.clear()
    for digest in ("0" * 64, previewed.physical_report["sha256"].upper(), None):
        with pytest.raises(BundleError) as error:
            module._open_verified_bundle(selected, archive_sha256=digest)
        assert error.value.code == "source_changed"
    assert decodes == []


def test_notes_from_different_source_reject_atomic_preparation():
    run, other = controlled_run(), controlled_run()
    other.steps[2]["text_preview"] = "Different canonical source"
    with pytest.raises(BundleError):
        prepare_analysis_bundle(run, notes=reviewer_notes(other))


def test_member_hashes_cannot_make_incorrect_notes_source_binding_valid():
    run = controlled_run()
    plan = prepare_analysis_bundle(run, notes=reviewer_notes(run))
    manifest = plan.manifest
    descriptor = next(value for value in manifest["members"] if value["id"] == "review_notes")
    descriptor["source_binding"]["snapshot_sha256"] = "c" * 64
    with pytest.raises(BundleError) as error:
        read_analysis_bundle(rewrite(plan, manifest=manifest))
    assert error.value.code == "bundle_notes_binding_mismatch"


def test_manifest_selection_cannot_hide_retained_raw_or_capture_payload():
    run = attached_run()
    plan = prepare_analysis_bundle(run, profile="recorded", include_request_capture=True)
    manifest = plan.manifest
    manifest["selection"]["request_capture"] = False
    manifest["omissions"].append({"component": "request_capture", "reason": "not_selected"})
    with pytest.raises(BundleError):
        read_analysis_bundle(rewrite(plan, manifest=manifest))
    plan = prepare_analysis_bundle(run, profile="recorded")
    recording = read_analysis_bundle(plan.to_zip_bytes()).run.to_dict(include_raw=True)
    recording["raw"]["request_capture"] = run.request_capture
    with pytest.raises(BundleError):
        read_analysis_bundle(rewrite(plan, recording=recording))


@pytest.mark.parametrize(("key", "value"), [("source", 123), ("source", True), ("source", ["/x"]), ("sha256", []), ("sha256", 5)])
def test_non_text_source_identity_is_an_unsupported_recording(key, value):
    # Trajectory.from_dict keeps these fields unchecked and the dashboard
    # formats them as text, so a bundle carrying another type is never verified.
    plan = prepare_analysis_bundle(controlled_run(6))
    recording = read_analysis_bundle(plan.to_zip_bytes()).run.to_dict()
    for attempt in (lambda: read_analysis_bundle(rewrite(plan, recording={**recording, key: value})),
                    lambda: prepare_analysis_bundle(tv.Trajectory.from_dict({**recording, key: value}))):
        with pytest.raises(BundleError) as error:
            attempt()
        assert error.value.code == "unsupported_recording"
    assert getattr(read_analysis_bundle(rewrite(plan, recording={**recording, key: None})).run, key) is None


def test_explicit_file_and_offline_bytes_replay_never_follow_source_references(tmp_path):
    run = controlled_run()
    plan = prepare_analysis_bundle(run, profile="recorded", notes=reviewer_notes(run))
    selected = tmp_path / "selected.trajviz.zip"
    selected.write_bytes(plan.to_zip_bytes())
    from_file = read_analysis_bundle(selected)
    selected.unlink()
    with patch.object(builtins, "open", side_effect=AssertionError("No referenced reads")), \
         patch.object(subprocess, "run", side_effect=AssertionError("No commands")), \
         patch.object(socket.socket, "connect", side_effect=AssertionError("No network")):
        replay = read_analysis_bundle(plan.to_zip_bytes())
        assert replay.run.view("session_tasks").data == from_file.run.view("session_tasks").data
        assert replay.notes.to_dict() == from_file.notes.to_dict()


@pytest.mark.parametrize("options", [{"profile": "unknown"}, {"profile": []}, {"include_request_capture": 1}, {"include_wait_capture": "yes"}])
def test_invalid_selection_has_fixed_safe_error(options):
    with pytest.raises(BundleError, match="portable analysis bundle"):
        prepare_analysis_bundle(controlled_run(6), **options)


@pytest.mark.parametrize("number", [1, 2])
def test_approved_real_offline_recorded_bundle_keeps_tasks_and_usage(number):
    selected = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not selected:
        pytest.skip("Explicit approved exact real-source opt-in")
    run = tv.load(selected)
    plan = prepare_analysis_bundle(run, profile="recorded")
    replay = read_analysis_bundle(plan.to_zip_bytes()).run
    assert len(run.steps) == (204 if number == 1 else 104)
    for view in ("session_tasks", "usage_latency", "workflow_diagnostics", "prompt_construction"):
        assert replay.view(view).data == run.view(view).data
