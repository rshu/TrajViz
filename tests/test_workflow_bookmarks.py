"""Local bookmarks preserve exact snapshot positions and immutable source data."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError, replace
import hashlib
import json
from pathlib import Path
import shutil
import socket
import subprocess
from zipfile import ZipFile

import pytest

import agent_trajviz as tv
from agent_trajviz.errors import TrajVizError
from agent_trajviz.insight import workflow_bookmarks as bookmarks
from agent_trajviz.insight.review_notes import review_snapshot_sha256


def recording(count=2105):
    run = tv.Trajectory.from_steps([
        {"role": "user" if position in (0, 1001) else "assistant",
         "parts": [{"type": "text", "text": f"PRIVATE_SOURCE_BODY_{position}"}],
         "tokens": {"total": 0 if position in (0, 1001) else 10}}
        for position in range(count)
    ])
    for step in run.steps:
        step["index"] = 7
        step["source_path"] = "/private/PRIVATE_SOURCE_PATH"
        step["session_id"] = "PRIVATE_SESSION_ID"
    return run


def populated(run=None):
    run = recording() if run is None else run
    blank = bookmarks.create_workflow_bookmarks(run)
    return bookmarks.save_workflow_bookmark(run, blank, step_position=2104 if len(run.steps) > 2104 else 1,
                                            title="Literal local title 中文 😀")


def test_long_exact_position_literal_navigation_aids_preserve_source_tasks_and_hashes():
    run = recording()
    source = copy.deepcopy(run.to_dict(include_raw=True))
    tasks = run.view("session_tasks").data
    blank = bookmarks.create_workflow_bookmarks(run)
    first = bookmarks.save_workflow_bookmark(run, blank, step_position=99, title="Window boundary")
    second = bookmarks.save_workflow_bookmark(run, first, step_position=100, title="Next window")
    current = bookmarks.save_workflow_bookmark(run, second, step_position=2104, title="Last exact position")
    rows = current.to_dict()["bookmarks"]
    assert [row["step_position"] for row in rows] == [99, 100, 2104]
    assert [row["id"] for row in rows] == ["bookmark-1", "bookmark-2", "bookmark-3"]
    assert all(set(row) == {"id", "step_position", "title"} for row in rows)
    assert set(current.to_dict()) == {"type", "schema_version", "source", "bookmarks"}
    assert current.document["source"]["snapshot_sha256"] != review_snapshot_sha256(run)
    assert current.document["source"]["snapshot_sha256"] == bookmarks.workflow_bookmarks_snapshot_sha256(run)
    assert b"PRIVATE_" not in current.to_json_bytes()
    assert blank.to_dict()["bookmarks"] == [] and len(first.to_dict()["bookmarks"]) == 1
    assert run.to_dict(include_raw=True) == source and run.view("session_tasks").data == tasks
    assert tasks["usage"]["tokens"] == 21030 and len(tasks["tasks"]) == 2


def test_copy_on_write_upsert_and_remove_have_no_hidden_history():
    run = recording(4)
    original = populated(run)
    modified = bookmarks.save_workflow_bookmark(run, original, bookmark_id="bookmark-1",
                                               step_position=2, title="Renamed literal title")
    assert original.to_dict()["bookmarks"][0]["step_position"] == 1
    assert modified.to_dict()["bookmarks"] == [{"id": "bookmark-1", "step_position": 2, "title": "Renamed literal title"}]
    removed = bookmarks.remove_workflow_bookmark(run, modified, bookmark_id="bookmark-1")
    assert removed.to_dict()["bookmarks"] == []
    assert b"Renamed" not in removed.to_json_bytes() and b"history" not in removed.to_json_bytes()
    assert modified.to_dict()["bookmarks"][0]["title"] == "Renamed literal title"


def test_generation_uses_lowest_free_safe_identifier_without_entropy_or_file_access():
    run = recording(4)
    doc = bookmarks.create_workflow_bookmarks(run)
    doc = bookmarks.save_workflow_bookmark(run, doc, bookmark_id="bookmark-2", step_position=1, title="second")
    doc = bookmarks.save_workflow_bookmark(run, doc, step_position=2, title="first free")
    assert [row["id"] for row in doc.to_dict()["bookmarks"]] == ["bookmark-2", "bookmark-1"]
    again = bookmarks.save_workflow_bookmark(run, bookmarks.remove_workflow_bookmark(run, doc, bookmark_id="bookmark-1"),
                                            step_position=3, title="same free ID")
    assert again.to_dict()["bookmarks"][-1]["id"] == "bookmark-1"


def test_immutable_document_defensive_copies_and_safe_repr():
    run = recording(4)
    source = populated(run).to_dict()
    doc = bookmarks.WorkflowBookmarks(source)
    source["bookmarks"][0]["title"] = "Caller mutation"
    assert doc.document["bookmarks"][0]["title"] != "Caller mutation"
    with pytest.raises(TypeError):
        doc.document["source"]["step_count"] = 99
    with pytest.raises(TypeError):
        doc.document["bookmarks"][0]["title"] = "changed"
    with pytest.raises(FrozenInstanceError):
        doc.document = {}
    copied = doc.to_dict()
    copied["bookmarks"].clear()
    assert len(doc.to_dict()["bookmarks"]) == 1
    assert copy.deepcopy(doc) is doc
    assert "Literal local" not in repr(doc)


def test_serialization_is_deterministic_utf8_and_digest_matches_exact_saved_bytes():
    run = recording(4)
    doc = populated(run)
    serialized = doc.to_json_bytes()
    assert "中文 😀".encode() in serialized
    assert doc.sha256 == hashlib.sha256(serialized).hexdigest()
    parsed = bookmarks.read_workflow_bookmarks(run, serialized)
    assert parsed.to_json_bytes() == serialized and parsed.sha256 == doc.sha256
    reformatted = json.dumps(doc.to_dict(), indent=3, ensure_ascii=True).encode()
    assert bookmarks.read_workflow_bookmarks(run, reformatted).to_json_bytes() == serialized


@pytest.mark.parametrize("title", ["中文 😀", "x" * 120, "  keep literal spaces  ", "<img src='https://example.invalid/x' onerror='literal'>",
                                  "/private/literal-file-name", "https://example.invalid/literal"])
def test_valid_literal_titles_are_preserved_without_interpretation(title):
    run = recording(4)
    doc = bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run), step_position=1, title=title)
    assert doc.to_dict()["bookmarks"][0]["title"] == title


@pytest.mark.parametrize("title", [None, True, 1, [], {}, "", " ", "\t", "x" * 121, "a\nb", "a\rb", "\x00", "\x1f", "\x7f", "\ud800", "\udfff"])
def test_invalid_titles_have_fixed_errors_without_echo(title):
    run = recording(4)
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run), step_position=1, title=title)
    assert caught.value.code == "invalid_workflow_bookmark_title"
    assert str(caught.value) == "Invalid source-bound Workflow bookmarks."


@pytest.mark.parametrize("identifier", ["", " ", "_first", "-first", ".first", "id with space", "../private", "<img>", "中文", "x" * 129, 1, True, []])
def test_invalid_local_ids_are_not_paths_native_identifiers_or_markup(identifier):
    run = recording(4)
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run),
                                        step_position=1, title="title", bookmark_id=identifier)
    assert caught.value.code == "invalid_workflow_bookmark_id"


@pytest.mark.parametrize("identifier", ["A", "0", "a" * 128, "local_7.test-1"])
def test_safe_local_id_boundaries(identifier):
    run = recording(4)
    doc = bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run),
                                         step_position=1, title="title", bookmark_id=identifier)
    assert doc.to_dict()["bookmarks"][0]["id"] == identifier


@pytest.mark.parametrize("position", [True, False, -1, 4, 2**53, 1.0, "1", None])
def test_strict_canonical_positions_never_resolve_duplicate_legacy_index(position):
    run = recording(4)
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run),
                                        step_position=position, title="title")
    assert caught.value.code == "invalid_workflow_bookmark_position"


def test_missing_remove_target_is_explicit_and_keeps_original_document():
    run = recording(4)
    doc = populated(run)
    original = doc.to_json_bytes()
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.remove_workflow_bookmark(run, doc, bookmark_id="missing")
    assert caught.value.code == "workflow_bookmark_not_found" and doc.to_json_bytes() == original


def test_maximum_bookmarks_allows_updates_and_removes_but_rejects_new_rows():
    run = recording(4)
    value = bookmarks.create_workflow_bookmarks(run).to_dict()
    value["bookmarks"] = [{"id": f"local-{number}", "step_position": number % 4, "title": "local"}
                          for number in range(bookmarks.MAX_BOOKMARKS)]
    doc = bookmarks.validate_workflow_bookmarks(run, value)
    changed = bookmarks.save_workflow_bookmark(run, doc, step_position=3, title="updated", bookmark_id="local-0")
    assert len(changed.to_dict()["bookmarks"]) == 500
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.save_workflow_bookmark(run, doc, step_position=3, title="extra")
    assert caught.value.code == "workflow_bookmarks_limit"
    assert len(bookmarks.remove_workflow_bookmark(run, doc, bookmark_id="local-0").to_dict()["bookmarks"]) == 499
    value["bookmarks"].append({"id": "extra", "step_position": 0, "title": "extra"})
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.WorkflowBookmarks(value)
    assert caught.value.code == "workflow_bookmarks_limit"


@pytest.mark.parametrize("where", ["root", "source", "bookmark"])
def test_closed_document_rejects_unknown_fields_without_fetching_or_copying_them(where):
    run = recording(4)
    value = populated(run).to_dict()
    target = value if where == "root" else value["source"] if where == "source" else value["bookmarks"][0]
    target["path"] = "https://example.invalid/PRIVATE_UNKNOWN"
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.validate_workflow_bookmarks(run, value)
    assert "PRIVATE_" not in str(caught.value)


@pytest.mark.parametrize(("key", "value"), [("type", "other"), ("schema_version", 2), ("schema_version", True)])
def test_unsupported_type_or_version_is_explicit(key, value):
    run = recording(4)
    data = populated(run).to_dict()
    data[key] = value
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.validate_workflow_bookmarks(run, data)
    assert caught.value.code == "unsupported_workflow_bookmarks"


def test_duplicate_ids_and_positions_have_distinct_semantics():
    run = recording(4)
    data = populated(run).to_dict()
    first = data["bookmarks"][0]
    data["bookmarks"].append({**first, "title": "duplicate"})
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.validate_workflow_bookmarks(run, data)
    assert caught.value.code == "duplicate_workflow_bookmark_id"
    data["bookmarks"][-1]["id"] = "another-ID"
    assert len(bookmarks.validate_workflow_bookmarks(run, data).document["bookmarks"]) == 2


@pytest.mark.parametrize("data", [b"", b"{", b"[]", b"null", b'{"x":NaN}', b'{"x":Infinity}', b'{"x":1e999}',
                                   b'{"x":1,"x":2}', b'{"x":"\\ud800"}', b"[" * 20 + b"0" + b"]" * 20, b"\xff"])
def test_strict_json_reader_rejects_duplicate_nonfinite_deep_and_invalid_unicode(data):
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.read_workflow_bookmarks(recording(4), data)
    assert isinstance(caught.value, TrajVizError)
    assert caught.value.code == "invalid_workflow_bookmarks_json"


@pytest.mark.parametrize("data", ["{}", Path("not-read.json"), bytearray(b"{}"), memoryview(b"{}"), None])
def test_reader_accepts_owned_bytes_only(data):
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.read_workflow_bookmarks(recording(4), data)
    assert caught.value.code == "invalid_workflow_bookmarks_json"


def test_duplicate_required_keys_never_silently_select_a_different_source_or_position():
    run = recording(4)
    encoded = populated(run).to_json_bytes()
    encoded = encoded.replace(b'"step_position":1', b'"step_position":2,"step_position":1')
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.read_workflow_bookmarks(run, encoded)
    assert caught.value.code == "invalid_workflow_bookmarks_json"


def test_raw_bytes_and_nested_document_budgets_reject_without_truncation():
    run = recording(4)
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.read_workflow_bookmarks(run, b" " * (bookmarks.MAX_BYTES + 1))
    assert caught.value.code == "workflow_bookmarks_limit"
    data = populated(run).to_dict()
    data["unknown"] = "PRIVATE_" * bookmarks.MAX_BYTES
    with pytest.raises(bookmarks.WorkflowBookmarksError):
        bookmarks.validate_workflow_bookmarks(run, data)


@pytest.mark.parametrize("value", [True, -1, 100001, 4.0, "4"])
def test_source_step_count_is_a_bounded_integer(value):
    data = populated(recording(4)).to_dict()
    data["source"]["step_count"] = value
    with pytest.raises(bookmarks.WorkflowBookmarksError):
        bookmarks.WorkflowBookmarks(data)


@pytest.mark.parametrize("value", ["A" * 64, "0" * 63, "x" * 64, None, 123])
def test_source_digest_has_exact_lowercase_sha256_shape(value):
    data = populated(recording(4)).to_dict()
    data["source"]["snapshot_sha256"] = value
    with pytest.raises(bookmarks.WorkflowBookmarksError):
        bookmarks.WorkflowBookmarks(data)


def test_changed_same_length_or_format_or_usage_snapshot_rejects_old_document():
    run = recording(4)
    doc = populated(run)
    other = recording(4)
    other.steps[2]["parts"][0]["text"] = "changed unselected source row"
    variants = [other, replace(run, format="different"), replace(run, tokens_estimated=True), recording(5)]
    for changed in variants:
        with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
            bookmarks.validate_workflow_bookmarks(changed, doc)
        assert caught.value.code == "workflow_bookmarks_snapshot_mismatch"
    run.steps[2]["parts"][0]["text"] = "in-place source mutation"
    with pytest.raises(bookmarks.WorkflowBookmarksError):
        bookmarks.validate_workflow_bookmarks(run, doc)


def test_physical_labels_and_optional_overlays_do_not_change_binding():
    run = recording(4)
    doc = populated(run)
    moved = replace(run, source="/different/outer/source-label", steps=copy.deepcopy(run.steps),
                    raw=copy.deepcopy(run.raw))
    for step in moved.steps:
        step["source_path"] = "/different/member-label"
    moved.raw["optional_local_notes"] = {"body": "PRIVATE_OVERLAY_BODY"}
    assert bookmarks.validate_workflow_bookmarks(moved, doc).sha256 == doc.sha256
    renamed = bookmarks.save_workflow_bookmark(moved, doc, step_position=1, title="new title", bookmark_id="bookmark-1")
    assert renamed.document["source"] == doc.document["source"]


@pytest.mark.parametrize("relative", [
    "codex_current/root.jsonl", "native_claude_code/astropy__astropy-13033.jsonl",
])
def test_native_sidecars_reopen_after_rename_wrapping_and_evidence_enrichment(tmp_path, relative):
    source = Path(__file__).parent / "fixtures" / relative
    run = tv.load(source)
    task = next(task for task in run.view("session_tasks").data["tasks"] if len(task["step_positions"]) > 1)
    prompt = task["prompt_ref"]["step_position"]
    step = task["step_positions"][1]
    bookmark = tv.save_workflow_bookmark(run, tv.create_workflow_bookmarks(run), step_position=step, title="Review step")
    intent = tv.save_task_intent_segment(run, tv.create_task_intents(run), prompt_position=prompt,
                                         step_positions=[step], title="Review work")

    renamed = tmp_path / "renamed.jsonl"
    shutil.copyfile(source, renamed)
    if (children := source.with_suffix("")).is_dir():
        shutil.copytree(children, renamed.with_suffix(""))
    zipped = tmp_path / "session.zip"
    with ZipFile(zipped, "w") as archive:
        for path in [renamed, *renamed.with_suffix("").rglob("*.jsonl")]:
            archive.write(path, arcname=path.relative_to(tmp_path))

    enriched = run.to_dict()
    enriched["steps"][step]["field_evidence"] = {"extra": {"status": "derived"}}
    by_zip = tv.load(zipped)
    assert run.sha256 != by_zip.sha256
    for replay in (tv.load(renamed), by_zip, tv.Trajectory.from_dict(enriched)):
        assert tv.read_workflow_bookmarks(replay, bookmark.to_json_bytes()).to_dict() == bookmark.to_dict()
        assert tv.read_task_intents(replay, intent.to_json_bytes()).to_dict() == intent.to_dict()

    with renamed.open("ab") as output:
        output.write(b"\n")
    changed = tv.load(renamed)
    assert len(changed.steps) == len(run.steps)
    with pytest.raises(tv.WorkflowBookmarksError) as bookmark_error:
        tv.read_workflow_bookmarks(changed, bookmark.to_json_bytes())
    assert bookmark_error.value.code == "workflow_bookmarks_snapshot_mismatch"
    with pytest.raises(tv.TaskIntentsError) as intent_error:
        tv.read_task_intents(changed, intent.to_json_bytes())
    assert intent_error.value.code == "task_intents_snapshot_mismatch"


def test_legacy_bookmark_and_intent_sidecars_stay_editable_on_exact_original_rows():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Question"},
        {"role": "assistant", "text_preview": "Reply", "tokens": {"total": 5, "input": 3, "output": 2}}])
    bookmark = tv.create_workflow_bookmarks(run).to_dict()
    intent = tv.create_task_intents(run).to_dict()
    bookmark["source"]["snapshot_sha256"] = "5e4fd39f8c94f0a138a482177c948661edc59efd195ceb5146afb1836105631d"
    intent["source"]["snapshot_sha256"] = "31655e4db15528448534cca41a25ab9cf2a7c95193219024b1c522db136a83fe"
    bookmark["bookmarks"].append({"id": "original", "step_position": 1, "title": "Old bookmark"})
    intent["segments"].append({"id": "original", "prompt_position": 0, "step_positions": [1], "title": "Old intent"})
    bookmark = tv.read_workflow_bookmarks(run, json.dumps(bookmark).encode())
    intent = tv.read_task_intents(run, json.dumps(intent).encode())
    edited_bookmark = tv.save_workflow_bookmark(run, bookmark, step_position=1, title="Edited bookmark", bookmark_id="original")
    edited_intent = tv.save_task_intent_segment(run, intent, prompt_position=0, step_positions=[1],
                                               title="Edited intent", segment_id="original")
    assert edited_bookmark.document["source"] == bookmark.document["source"]
    assert edited_intent.document["source"] == intent.document["source"]
    assert edited_bookmark.document["bookmarks"][0]["title"] == "Edited bookmark"
    assert edited_intent.document["segments"][0]["title"] == "Edited intent"


def test_empty_source_has_empty_bound_document_without_a_fabricated_position():
    run = tv.Trajectory(format="custom", steps=[])
    doc = bookmarks.create_workflow_bookmarks(run)
    assert doc.to_dict()["bookmarks"] == [] and doc.document["source"]["step_count"] == 0
    assert bookmarks.read_workflow_bookmarks(run, doc.to_json_bytes()).sha256 == doc.sha256
    with pytest.raises(bookmarks.WorkflowBookmarksError):
        bookmarks.save_workflow_bookmark(run, doc, step_position=0, title="no source row")


def test_all_operations_are_inert_and_use_no_original_path_network_or_process(monkeypatch):
    run = recording(4)
    doc = bookmarks.create_workflow_bookmarks(run)

    def forbidden(*args, **kwargs):
        raise AssertionError("source references must remain inert")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    saved = bookmarks.save_workflow_bookmark(run, doc, step_position=1,
                                            title="https://example.invalid/literal /private/literal")
    restored = bookmarks.read_workflow_bookmarks(run, saved.to_json_bytes())
    assert bookmarks.validate_workflow_bookmarks(run, restored).sha256 == saved.sha256
    assert bookmarks.remove_workflow_bookmark(run, restored, bookmark_id="bookmark-1").to_dict()["bookmarks"] == []


def test_full_and_lightweight_source_free_replay_retain_exact_binding(tmp_path, monkeypatch):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"info": {"id": "controlled-native"},
        "messages": [{"info": {"id": f"m{position}", "role": "user" if position == 0 else "assistant"},
                      "parts": [{"type": "text", "text": f"PRIVATE_NATIVE_{position}"}]}
                     for position in range(145)]}))
    run = tv.load(source)
    doc = bookmarks.save_workflow_bookmark(run, bookmarks.create_workflow_bookmarks(run),
                                          step_position=144, title="Final exact position")
    snapshots = [run.to_dict(include_raw=raw) for raw in (False, True)]
    serialized = doc.to_json_bytes()
    source.unlink()

    def forbidden(*args, **kwargs):
        raise AssertionError("replay must not reopen original source")

    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    for value in snapshots:
        restored = tv.Trajectory.from_dict(value)
        validated = bookmarks.read_workflow_bookmarks(restored, serialized)
        assert validated.to_json_bytes() == serialized
        assert validated.to_dict()["bookmarks"][0]["step_position"] == 144
        assert b"PRIVATE_NATIVE_" not in serialized


def test_source_snapshot_failure_is_fixed_and_does_not_echo_unselected_source(monkeypatch):
    from agent_trajviz.insight.review_notes import ReviewNotesError

    def failed(run):
        raise ReviewNotesError("PRIVATE_SOURCE_DETAIL")

    monkeypatch.setattr(bookmarks, "_portable_review_snapshot_sha256", failed)
    with pytest.raises(bookmarks.WorkflowBookmarksError) as caught:
        bookmarks.create_workflow_bookmarks(recording(4))
    assert caught.value.code == "invalid_workflow_bookmarks_source"
    assert "PRIVATE_" not in str(caught.value)


def test_bundled_schema_accessor_returns_independent_valid_schema():
    from jsonschema import Draft202012Validator

    schema = bookmarks.workflow_bookmarks_schema()
    Draft202012Validator.check_schema(schema)
    Draft202012Validator(schema).validate(populated().to_dict())
    assert schema["additionalProperties"] is False
    schema["additionalProperties"] = True
    assert bookmarks.workflow_bookmarks_schema()["additionalProperties"] is False
