"""Local review opinions preserve source evidence and exact canonical anchors."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch
from zipfile import ZipFile

import pytest
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import review_notes as review

TIME = "2026-12-01T12:00:00Z"
FIXTURES = Path(__file__).parent / "fixtures"


def run_with_steps(count=4):
    run = tv.Trajectory.from_steps([{"role": "user" if i in (0, 1001) else "assistant",
        "text_preview": f"Recorded row {i}", **({} if i in (0, 1001) else
        {"tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}})} for i in range(count)])
    for step in run.steps:
        step["index"] = 7
    return run


def add(run, notes, note_id="note-1", *, position=1, body="Local observation 中文 🙂", **kwargs):
    return review.revise_review_note(run, notes, note_id=note_id, reviewer="local-reviewer",
        timestamp=TIME, body=body, step_position=position, **kwargs)


def test_long_exact_positions_and_copy_on_write_revision_history_preserve_source_ledger():
    run = run_with_steps(2105)
    source = copy.deepcopy(run.to_dict(include_raw=True))
    tasks_before = run.view("session_tasks").data
    notes = review.create_review_notes(run, review_id="local-notebook")
    first = add(run, notes, "n1", position=99, body="First revision")
    current = add(run, first, "n2", position=100, body="Second note")
    current = add(run, current, "n3", position=2104, body="Late note")
    current = add(run, current, "n1", position=99, body="Revised note", expected_document_sha256=current.sha256,
                  expected_note_revision=1)
    current = review.revise_review_note(run, current, note_id="n2", reviewer="another-local-reviewer",
        timestamp=TIME, withdraw=True, expected_document_sha256=current.sha256, expected_note_revision=1)
    report = review.build_review_notes(run, current, include_withdrawn=True, history_note_id="n2")
    assert report["scope"]["document_revision"] == report["scope"]["total_revisions"] == 5
    assert report["scope"]["current_notes"] == 2 and report["scope"]["withdrawn_notes"] == 1
    assert [row["anchor"]["step_position"] for row in report["rows"]] == [99, 100, 2104]
    assert [row["revision"] for row in report["rows"]] == [2, 2, 1]
    assert "body" not in report["rows"][1] and "tags" not in report["rows"][1]
    assert report["history"]["rows"][0]["body"] == "Second note"
    assert report["history"]["rows"][1]["state"] == "withdrawn"
    assert review.build_review_notes(run, current)["scope"]["history_retained"] is True
    assert [row["id"] for row in review.build_review_notes(run, current)["rows"]] == ["n1", "n3"]
    assert first.to_dict()["notes"][0]["revisions"][0]["body"] == "First revision"
    assert len(first.to_dict()["notes"]) == 1 and notes.to_dict()["notes"] == []
    assert run.to_dict(include_raw=True) == source and run.view("session_tasks").data == tasks_before
    assert tasks_before["usage"]["tokens"] == 21030 and tasks_before["usage"]["cached_input"] == 12618
    assert [task["usage"]["tokens"] for task in tasks_before["tasks"]] == [10000, 11030]


def test_defensive_immutable_document_and_returned_projections():
    run = run_with_steps()
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    with pytest.raises(TypeError):
        notes.document["source"]["step_count"] = 99
    value = notes.to_dict()
    value["notes"][0]["revisions"][0]["body"] = "Changed caller copy"
    report = review.build_review_notes(run, notes, history_note_id="note-1")
    report["rows"][0]["body"] = "Changed projection"
    report["rows"][0]["anchor"]["step_position"] = 0
    assert notes.to_dict()["notes"][0]["revisions"][0]["body"] == "Local observation 中文 🙂"
    assert review.build_review_notes(run, notes)["rows"][0]["anchor"]["step_position"] == 1


def test_unattached_default_view_is_compact_and_never_hashes_source_rows():
    run = run_with_steps()
    with patch.object(review, "review_snapshot_sha256", side_effect=AssertionError), \
            patch.object(review, "_step_hash", side_effect=AssertionError):
        result = review.build_review_notes(run)
    assert result["scope"]["snapshot_sha256"] is None and result["scope"]["document_sha256"] is None
    assert result["scope"]["step_count"] == 4 and result["scope"]["total_notes"] == 0
    assert result["rows"] == result["history"]["rows"] == []


def test_recording_note_and_deterministic_bounded_current_and_history_pages():
    run = run_with_steps()
    notes = review.create_review_notes(run, review_id="notebook")
    value = notes.to_dict()
    sample = add(run, notes, position=None).to_dict()["notes"][0]
    value["notes"] = [{**copy.deepcopy(sample), "id": f"n{i:03}"} for i in range(205)]
    notes = review.validate_review_notes(run, value)
    first = review.build_review_notes(run, notes, limit=100)
    second = review.build_review_notes(run, notes, offset=100, limit=100)
    final = review.build_review_notes(run, notes, offset=200, limit=100)
    assert [len(page["rows"]) for page in (first, second, final)] == [100, 100, 5]
    assert first["scope"] == second["scope"] == final["scope"]
    assert second["rows"][0]["id"] == "n100" and final["rows"][-1]["id"] == "n204"
    assert review.build_review_notes(run, notes, selected_position=0)["rows"] == []
    notes = add(run, notes, "history", body="rev1")
    for number in range(2, 6):
        notes = add(run, notes, "history", body=f"rev{number}")
    result = review.build_review_notes(run, notes, limit=2, history_note_id="history", history_offset=2)
    assert [row["revision"] for row in result["history"]["rows"]] == [3, 4]
    assert result["history"]["window"]["total"] == 5 and result["history"]["window"]["has_more"] is True


@pytest.mark.parametrize("change", ["source", "count", "step", "position", "parent", "revision", "duplicate", "withdraw_body",
    "extra_root", "extra_revision", "bool", "bad_state", "surrogate", "nonfinite", "long_body", "duplicate_tags"])
def test_untrusted_sidecar_is_closed_bounded_and_has_fixed_safe_failure(change):
    run = run_with_steps()
    value = add(run, review.create_review_notes(run, review_id="notebook")).to_dict()
    note = value["notes"][0]
    head = note["revisions"][0]
    if change == "source":
        value["source"]["snapshot_sha256"] = "0" * 64
    elif change == "count":
        value["source"]["step_count"] = 1
    elif change == "step":
        note["anchor"]["step_sha256"] = "0" * 64
    elif change == "position":
        note["anchor"]["step_position"] = 100
    elif change == "parent":
        head["parent_sha256"] = "0" * 64
    elif change == "revision":
        head["revision"] = 2
    elif change == "duplicate":
        value["notes"].append(copy.deepcopy(note))
    elif change == "withdraw_body":
        head["state"] = "withdrawn"
    elif change == "extra_root":
        value["source_path"] = "/private/not-read"
    elif change == "extra_revision":
        head["execute"] = "never run"
    elif change == "bool":
        head["revision"] = True
    elif change == "bad_state":
        head.pop("body")
        head.pop("tags")
        head["state"] = []
    elif change == "surrogate":
        head["body"] = "Invalid \ud800"
    elif change == "nonfinite":
        head["revision"] = float("nan")
    elif change == "long_body":
        head["body"] = "x" * 4097
    else:
        head["tags"] = ["same", "same"]
    with pytest.raises(review.ReviewNotesError) as error:
        review.validate_review_notes(run, value)
    assert isinstance(error.value, (TrajVizError, ValueError))
    assert str(error.value) == "Invalid source-bound review notes."
    assert error.value.__cause__ is None


def test_local_revision_conflicts_and_anchor_changes_never_modify_previous_branch():
    run = run_with_steps()
    empty = review.create_review_notes(run, review_id="notebook")
    first = add(run, empty)
    branch_a = add(run, first, body="Branch A", expected_document_sha256=first.sha256, expected_note_revision=1)
    branch_b = add(run, first, body="Branch B", expected_document_sha256=first.sha256, expected_note_revision=1)
    assert branch_a.sha256 != branch_b.sha256 and first.revision == 1
    for arguments in ({"expected_document_sha256": first.sha256}, {"expected_note_revision": 1}, {"position": 2}):
        with pytest.raises(review.ReviewNotesError):
            add(run, branch_a, **arguments)
    withdrawn = review.revise_review_note(run, first, note_id="note-1", reviewer="local-reviewer", timestamp=TIME, withdraw=True)
    with pytest.raises(review.ReviewNotesError):
        add(run, withdrawn, expected_note_revision=1)
    restored = add(run, withdrawn, body="Explicit new revision", expected_note_revision=2)
    assert restored.revision == 3 and review.build_review_notes(run, restored)["rows"][0]["revision"] == 3


def test_same_notebook_imports_only_advance_exact_history_without_rollback_or_merge():
    run = run_with_steps()
    empty = review.create_review_notes(run, review_id="notebook")
    first = add(run, empty)
    advanced = add(run, first, body="Next revision")
    advanced = add(run, advanced, "new-note", position=2)
    assert review.validate_review_notes_import(run, first, advanced, expected_document_sha256=first.sha256) is advanced
    branch = add(run, first, body="Divergent branch")
    for incoming in (empty, first, branch):
        with pytest.raises(review.ReviewNotesError) as error:
            review.validate_review_notes_import(run, advanced, incoming)
        assert error.value.code == "review_import_conflict"
    moved = first.to_dict()
    moved["notes"][0]["anchor"] = advanced.to_dict()["notes"][1]["anchor"]
    with pytest.raises(review.ReviewNotesError):
        review.validate_review_notes_import(run, first, moved)
    different = review.create_review_notes(run, review_id="explicit-different-notebook")
    assert review.validate_review_notes_import(run, advanced, different) is different
    with pytest.raises(review.ReviewNotesError):
        review.validate_review_notes_import(run, advanced, different, expected_document_sha256=first.sha256)


def test_source_caps_and_revision_limits_are_explicit(monkeypatch):
    run = run_with_steps()
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    with monkeypatch.context() as scoped:
        scoped.setattr(review, "MAX_NOTES", 1)
        with pytest.raises(review.ReviewNotesError):
            add(run, notes, "new")
    with monkeypatch.context() as scoped:
        scoped.setattr(review, "MAX_NOTE_REVISIONS", 1)
        with pytest.raises(review.ReviewNotesError):
            add(run, notes)
    with monkeypatch.context() as scoped:
        scoped.setattr(review, "MAX_REVISIONS", 1)
        with pytest.raises(review.ReviewNotesError):
            add(run, notes, "new")
    monkeypatch.setattr(review, "MAX_STEPS", 1)
    with pytest.raises(review.ReviewNotesError) as error:
        review.create_review_notes(run, review_id="notebook")
    assert error.value.code == "snapshot_limit"


@pytest.mark.parametrize("timestamp", ["2026-01-01", "2026-01-01T12:00:00", "2026-01-01T12:00:00-00:00",
    "2026-01-01T12:00:00+01:60", "2026-02-30T12:00:00Z"])
def test_local_timestamps_are_explicit_valid_aware_values(timestamp):
    run = run_with_steps()
    with pytest.raises(review.ReviewNotesError) as error:
        review.revise_review_note(run, review.create_review_notes(run, review_id="notebook"), note_id="note",
            reviewer="explicit-local-alias", timestamp=timestamp, body="Comment")
    assert error.value.code == "invalid_review_timestamp"


@pytest.mark.parametrize("options", [{"offset": True}, {"limit": 201}, {"limit": 0}, {"selected_position": True},
    {"history_offset": -1}, {"include_withdrawn": "yes"}, {"history_note_id": "missing"}])
def test_window_and_history_options_remain_strict(options):
    run = run_with_steps()
    with pytest.raises(review.ReviewNotesError):
        review.build_review_notes(run, review.create_review_notes(run, review_id="notebook"), **options)


def test_snapshots_and_step_pins_survive_relocation_but_never_changed_source():
    run = run_with_steps()
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    run.steps[1]["source_path"] = "/different/physical/source.jsonl"
    review.validate_review_notes(run, notes)
    run.steps[1]["text_preview"] = "Changed canonical content"
    with pytest.raises(review.ReviewNotesError) as error:
        review.validate_review_notes(run, notes)
    assert error.value.code == "review_snapshot_mismatch"


@pytest.mark.parametrize("source", ["codex_current/root.jsonl", "native_claude_code/astropy__astropy-13033.jsonl"])
def test_native_notebook_reopens_after_rename_zip_and_canonical_replay(source, tmp_path):
    original_path = FIXTURES / source
    run = tv.load(original_path)
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    renamed = tmp_path / "archived.jsonl"
    shutil.copyfile(original_path, renamed)
    child_dir = original_path.with_suffix("")
    renamed_children = renamed.with_suffix("")
    if child_dir.is_dir():
        shutil.copytree(child_dir, renamed_children)
    wrapped = tmp_path / "review.zip"
    with ZipFile(wrapped, "w") as archive:
        archive.write(renamed, arcname=renamed.name)
        for child in renamed_children.rglob("*.jsonl"):
            archive.write(child, arcname=child.relative_to(tmp_path))

    zipped = tv.load(wrapped)
    assert zipped.sha256 != run.sha256
    for replay in (tv.load(renamed), zipped, tv.Trajectory.from_dict(run.to_dict())):
        assert len(replay.steps) == len(run.steps)
        assert review.validate_review_notes(replay, notes).to_dict() == notes.to_dict()
        revised = add(replay, notes, "additional", position=2)
        assert review.validate_review_notes(run, revised).to_dict() == revised.to_dict()

    # Preserve recorded bytes the current adapter does not surface as steps.
    with renamed.open("ab") as output:
        output.write(b"\n")
    changed = tv.load(renamed)
    assert len(changed.steps) == len(run.steps)
    with pytest.raises(review.ReviewNotesError, match="Invalid source-bound") as error:
        review.validate_review_notes(changed, notes)
    assert error.value.code == "review_snapshot_mismatch"


def test_relocated_otlp_capture_preserves_note_binding(tmp_path):
    path = FIXTURES / "otlp_claude_2_1_310"
    run = tv.load(path)
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    moved = tmp_path / "relocated"
    shutil.copytree(path, moved)
    relocated = tv.load(moved)
    assert review.review_snapshot_sha256(run) != review.review_snapshot_sha256(relocated)
    assert review.validate_review_notes(relocated, notes).to_dict() == notes.to_dict()


def test_review_binding_ignores_adapter_enrichment_but_pins_payloads_and_row_order():
    run = tv.load(FIXTURES / "codex_current" / "root.jsonl")
    pos = next(i for i, step in enumerate(run.steps) if step["tool_calls"])
    notes = add(run, review.create_review_notes(run, review_id="notebook"), position=pos)
    doc = run.to_dict()
    step = doc["steps"][pos]
    step["field_evidence"] = {"extra": {"status": "derived"}}
    step["_token_total_observed"] = not step.get("_token_total_observed", False)
    step["_spawn_call_id"] = "newly-recovered-link"
    step["tool_calls"][0].setdefault("metadata", {})["field_evidence"] = {"extra": {"status": "observed"}}
    replay = tv.Trajectory.from_dict(doc)
    assert review.validate_review_notes(replay, notes).to_dict() == notes.to_dict()

    payload_changed = copy.deepcopy(doc)
    payload_changed["steps"][pos]["tool_calls"][0]["input"] = {"path": "different-recorded-path"}
    rows_reordered = copy.deepcopy(doc)
    rows = rows_reordered["steps"]
    rows[0], rows[1] = rows[1], rows[0]
    for changed in (payload_changed, rows_reordered):
        with pytest.raises(review.ReviewNotesError) as error:
            review.validate_review_notes(tv.Trajectory.from_dict(changed), notes)
        assert error.value.code == "review_snapshot_mismatch"


def test_legacy_v1_notes_keep_exact_anchors_and_accept_new_revisions():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Question"},
        {"role": "assistant", "text_preview": "Reply", "tokens": {"total": 5, "input": 3, "output": 2}}])
    # Wire values produced by the original v1 snapshot and anchor algorithms.
    legacy = {"type": review.TYPE, "schema_version": 1, "review_id": "legacy",
        "source": {"snapshot_sha256": "cd04d08805565c0f41b493ad75352fb05588be8ad2a61f29e02883b60172833f", "step_count": 2},
        "notes": [{"id": "original", "anchor": {"kind": "step", "step_position": 1,
            "step_sha256": "3f086902302a8e448eb6b3dfd1df2582457dcdfe994c859ac0d4814d3cd74494"},
            "revisions": [{"revision": 1, "parent_sha256": None, "state": "current", "reviewer": "local",
                           "timestamp": TIME, "body": "Original review note", "tags": []}]}]}
    assert review.validate_review_notes(run, legacy).to_dict() == legacy
    revised = add(run, legacy, "original", body="Revised old note")
    revised = add(run, revised, "another", position=0)
    assert revised.document["source"] == legacy["source"]
    assert revised.to_dict()["notes"][0]["anchor"] == legacy["notes"][0]["anchor"]
    assert review.validate_review_notes(run, revised).revision == 3


@pytest.mark.parametrize("include_raw", [False, True])
def test_source_removed_portable_replay_is_inert_and_independent(include_raw):
    run = run_with_steps()
    notes = add(run, review.create_review_notes(run, review_id="notebook"), body="Literal <script> text /not-read https://not-fetched")
    document = run.to_dict(include_raw=include_raw)
    sidecar = json.loads(json.dumps(notes.to_dict(), ensure_ascii=False))
    expected = review.build_review_notes(run, notes, history_note_id="note-1")
    with patch.object(Path, "open", side_effect=AssertionError), patch("builtins.open", side_effect=AssertionError), \
            patch("socket.socket", side_effect=AssertionError), patch.object(subprocess, "Popen", side_effect=AssertionError):
        replay = tv.Trajectory.from_dict(document)
        assert review.build_review_notes(replay, sidecar, history_note_id="note-1") == expected
    assert "source_path" not in json.dumps(sidecar)


def test_selected_file_reader_and_schema_are_bounded_closed_and_defensive(tmp_path, monkeypatch):
    run = run_with_steps()
    notes = add(run, review.create_review_notes(run, review_id="notebook"))
    schema = review.review_notes_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(notes.to_dict())
    path = tmp_path / "explicit-review.json"
    path.write_text(json.dumps(notes.to_dict()), encoding="utf-8")
    assert review.read_review_notes_file(path) == notes.to_dict()
    schema.clear()
    assert review.review_notes_schema()["title"]
    monkeypatch.setattr(review, "MAX_BYTES", 10)
    with pytest.raises(review.ReviewNotesError):
        review.read_review_notes_file(path)


def test_consumed_file_provenance_is_private_and_survives_validation_revision_and_import(tmp_path):
    run = run_with_steps()
    original = add(run, review.create_review_notes(run, review_id="file-notebook"))
    selected = tmp_path / "review_notes.json"
    selected.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    loaded = review.read_review_notes_file(selected)
    assert loaded == original.to_dict()
    assert review.review_notes_input_sources(loaded) == (str(selected),)
    assert review.review_notes_input_sources(loaded.copy()) == (str(selected),)
    mutable_value = loaded["notes"]
    mutable_value[0]["revisions"][0]["body"] = "Cannot change the reader"
    assert loaded["notes"][0]["revisions"][0]["body"] == "Local observation 中文 🙂"
    with pytest.raises(TypeError):
        loaded["review_id"] = "not-mutable"
    validated = review.validate_review_notes(run, loaded)
    revised = add(run, validated, body="Derived local revision")
    withdrawn = review.revise_review_note(run, revised, note_id="note-1", reviewer="local", timestamp=TIME, withdraw=True)
    for value in (validated, revised, withdrawn):
        assert review.review_notes_input_sources(value) == (str(selected),)
        assert str(tmp_path) not in json.dumps(value.to_dict(), ensure_ascii=True)
        assert value.sha256 == review.validate_review_notes(run, value.to_dict()).sha256
    second_path = tmp_path / "newer-sidecar.json"
    second_path.write_text(json.dumps(revised.to_dict()), encoding="utf-8")
    imported = review.validate_review_notes_import(run, validated, review.read_review_notes_file(second_path))
    assert review.review_notes_input_sources(imported) == (str(selected), str(second_path))
    assert review.review_notes_input_sources(imported.to_dict()) == ()


@pytest.mark.parametrize("alias", ["direct", "hardlink", "directory_symlink"])
def test_private_consumed_source_protects_file_aliases_from_export_preflight(tmp_path, alias):
    from agent_trajviz._fileio import ensure_output_does_not_overwrite

    run = run_with_steps()
    original = add(run, review.create_review_notes(run, review_id="protected-file"))
    selected = tmp_path / "review_notes.json"
    selected.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    before = selected.read_bytes()
    if alias == "hardlink":
        target = tmp_path / "hardlink.json"
        target.hardlink_to(selected)
    elif alias == "directory_symlink":
        directory_alias = tmp_path / "directory-alias"
        try:
            directory_alias.symlink_to(tmp_path, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("Directory symlink is unavailable on this host")
        target = directory_alias / selected.name
    else:
        target = selected
    loaded = review.validate_review_notes(run, review.read_review_notes_file(selected))
    derived = add(run, loaded, body="Another revision")
    with pytest.raises(ValueError):
        ensure_output_does_not_overwrite(target, review.review_notes_input_sources(derived))
    assert selected.read_bytes() == before


@pytest.mark.parametrize("filename", ["review_notes.json", "index.json"])
@pytest.mark.parametrize("shape", ["reader", "validated", "revised", "reader_copy"])
def test_public_view_export_preserves_every_consumed_review_sidecar(tmp_path, filename, shape):
    run = run_with_steps()
    notebook = add(run, review.create_review_notes(run, review_id="export-protection"))
    selected = tmp_path / filename
    selected.write_text(json.dumps(notebook.to_dict()), encoding="utf-8")
    before = selected.read_bytes()
    loaded = review.read_review_notes_file(selected)
    if shape == "validated":
        loaded = review.validate_review_notes(run, loaded)
    elif shape == "revised":
        loaded = add(run, review.validate_review_notes(run, loaded), body="Derived revision")
    elif shape == "reader_copy":
        loaded = loaded.copy()
    view = run.view("review_notes", notes=loaded)
    assert str(selected) not in view.to_json()
    views = dict({"review_notes": view})
    with pytest.raises(ValueError):
        tv.export_json(views, tmp_path)
    assert selected.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == [filename]


@pytest.mark.parametrize("alias", ["hardlink", "directory_symlink"])
def test_public_view_export_rejects_aliases_of_consumed_review_files(tmp_path, alias):
    run = run_with_steps()
    original = add(run, review.create_review_notes(run, review_id="alias-export"))
    selected = tmp_path / "source" / "review_notes.json"
    selected.parent.mkdir()
    selected.write_text(json.dumps(original.to_dict()), encoding="utf-8")
    before = selected.read_bytes()
    target = tmp_path / "export"
    if alias == "hardlink":
        target.mkdir()
        (target / "review_notes.json").hardlink_to(selected)
    else:
        try:
            target.symlink_to(selected.parent, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("Directory symlink is unavailable on this host")
    notes = review.validate_review_notes(run, review.read_review_notes_file(selected))
    view = run.view("review_notes", notes=add(run, notes, body="Derived note revision"))
    with pytest.raises(ValueError):
        tv.export_json(dict({"review_notes": view}), target)
    assert selected.read_bytes() == before
    assert not (target / "index.json").exists()
