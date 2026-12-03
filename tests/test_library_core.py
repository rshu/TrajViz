"""Persistent catalog workflows, provenance, privacy, and exact search semantics."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
import sqlite3
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, SessionLibrary, library_schema


def source(path, texts=("Inspect visible work",), *, models=(), hidden=False, secret=None):
    steps = [{"role": "user" if index == 0 else "assistant", "parts": [
        {"type": "text", "text": text, **({"hidden": True} if hidden else {})}],
        "text_preview": text, "session_id": "same-native-id",
        **({"model_id": models[index % len(models)]} if models else {})}
        for index, text in enumerate(texts)]
    run = tv.Trajectory.from_steps(steps, format="codex", sha256="a" * 64)
    if secret:
        for step in run.steps:
            step["session_title"] = secret
        run = dataclasses.replace(run, raw={"metadata": {"title": secret}}, warnings=(secret,))
    path.write_text(json.dumps(run.to_dict(include_raw=True), ensure_ascii=False), encoding="utf-8")
    return path


def indexed(tmp_path, texts=("Inspect visible work",), *, index_text=True, **values):
    folder = tmp_path / "recordings"
    folder.mkdir()
    selected = source(folder / "saved.json", texts, **values)
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(folder, index_text=index_text, label="Project A")
    report = library.refresh()
    assert report["complete"] and report["counts"]["ready"] == 1
    return library, selected, library.search()["items"][0]["entry"]


def test_persisted_uuid_and_current_artifact_are_separate_from_origin(tmp_path):
    library, path, entry = indexed(tmp_path)
    assert entry["origin_sha256"] == "a" * 64
    assert entry["source_sha256"] != entry["origin_sha256"]
    assert entry["physical_digest"] != entry["revision"]
    first_id, first_revision = entry["id"], entry["revision"]
    library.close()
    reopened = SessionLibrary(tmp_path / "catalog.sqlite")
    assert reopened.search("visible")["items"][0]["entry_id"] == first_id
    original = path.stat()
    path.write_text(path.read_text().replace("visible", "recorded"), encoding="utf-8")
    os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
    with pytest.raises(LibraryError) as caught:
        reopened.open(first_id, expected_revision=first_revision)
    assert caught.value.code == "stale_revision"
    reopened.refresh()
    changed = reopened.get(first_id)
    assert changed["revision"] != first_revision
    assert changed["origin_sha256"] == entry["origin_sha256"]
    assert reopened.search("visible")["total_matches"] == 0
    assert reopened.search("recorded")["total_matches"] == 1


def test_unchanged_refresh_hashes_sources_without_reparsing_or_analysis(tmp_path):
    library, _path, entry = indexed(tmp_path)
    from agent_trajviz.library import _sources
    with (patch.object(_sources, "load_source", side_effect=AssertionError("No repeated parse")),
          patch.object(_sources, "list_source_sessions", side_effect=AssertionError("No repeated discovery")),
          patch.object(tv.Trajectory, "_analysis", property(lambda _run: pytest.fail("No index analysis")))):
        report = library.refresh()
    assert report["counts"]["unchanged"] == 1
    assert library.get(entry["id"])["revision"] == entry["revision"]


def test_parser_or_package_profile_change_invalidates_open_then_refresh(tmp_path, monkeypatch):
    library, _path, entry = indexed(tmp_path)
    from agent_trajviz.library import _index
    monkeypatch.setattr(_index, "_ADAPTER_PROFILE", "changed-mapping-version")
    with pytest.raises(LibraryError) as caught:
        library.open(entry["id"], expected_revision=entry["revision"])
    assert caught.value.code == "stale_revision"
    assert library.refresh()["counts"]["updated"] == 1
    fresh = library.get(entry["id"])
    assert fresh["revision"] != entry["revision"]
    library.open(entry["id"], expected_revision=fresh["revision"])
    monkeypatch.setattr(tv, "__version__", "different-installed-version")
    with pytest.raises(LibraryError, match="mapping or profile"):
        library.open(entry["id"])


@pytest.mark.parametrize("body,query", [
    ("x" * 16383 + "EnglishNeedle" + " tail", "englishneedle"),
    ("x" * 16382 + "中文边界检查", "中文边界"),
    ("x" * 16383 + "E\u0301nd of message", "énd"),
    ("x" * 16383 + "ßXYZ", "ssxyz"),
])
def test_full_part_normalization_and_literal_search_cross_chunk_boundaries(tmp_path, body, query):
    library, _path, _entry = indexed(tmp_path, (body,))
    page = library.search(query)
    assert page["total_matches"] == 1
    hit = page["items"][0]["hits"][0]
    assert hit["step_position"] == 0 and hit["source_ref"]["workflow_index"] == 0
    assert hit["excerpt"] != "x" * 400
    with library._connection() as connection:
        assert connection.execute("SELECT MAX(length(CAST(body AS BLOB))) FROM chunks").fetchone()[0] <= 16384
        connection.execute("UPDATE meta SET value='bounded_literal' WHERE key='search_mode'")
    assert library.search(query)["total_matches"] == 1


@pytest.mark.parametrize("query", ["中文", "中", '" OR task:*', "x'; DROP TABLE entries;--", "🦊🐈🦁", "\n  \n"])
def test_literal_unicode_punctuation_and_fts_fallback_have_the_same_results(tmp_path, query):
    library, _path, _entry = indexed(tmp_path, ("Before " + query + " after",))
    first = library.search(query)
    with library._connection() as connection:
        connection.execute("UPDATE meta SET value='bounded_literal' WHERE key='search_mode'")
    second = library.search(query)
    assert first["total_matches"] == second["total_matches"] == 1


def test_metadata_only_never_persists_auto_title_warning_or_hidden_message(tmp_path):
    secret = "PRIVATE-BODY-7f66531a"
    library, path, entry = indexed(tmp_path, (secret,), index_text=False, secret=secret)
    assert entry["title"] == path.name and library.search(secret)["total_matches"] == 0
    assert secret.encode() not in library.path.read_bytes()
    assert secret not in json.dumps(library.get(entry["id"]))
    hidden = path.parent / "hidden.json"
    source(hidden, (secret,), hidden=True)
    library.add_root(path.parent, index_text=True)
    library.refresh()
    assert library.search(secret)["total_matches"] == 1  # Visible first source only.
    hidden_entry = next(item["entry"] for item in library.search()["items"] if item["entry"]["relative_source"] == "hidden.json")
    assert hidden_entry["indexing"]["indexed_bytes"] == 0
    library.add_root(path.parent, index_text=False)
    assert library.search(secret)["total_matches"] == 0
    assert all(item["entry"]["title"] in {path.name, hidden.name} for item in library.search()["items"])


def test_facets_and_pagination_cover_full_population_and_mixed_models(tmp_path):
    root = tmp_path / "recordings"
    root.mkdir()
    for index in range(5):
        source(root / f"{index}.json", (f"work {index}", "more work"), models=("m1", "m2") if index < 3 else ())
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(root, index_text=True)
    library.refresh()
    first = library.search("work", limit=2)
    assert first["total_matches"] == 5
    assert {row["value"]: row["count"] for row in first["facets"]["model"]} == {"m1": 3, "m2": 3, None: 2}
    seen = [item["entry_id"] for item in first["items"]]
    cursor = first["next_cursor"]
    while cursor:
        page = library.search("work", limit=2, cursor=cursor)
        seen.extend(item["entry_id"] for item in page["items"])
        cursor = page["next_cursor"]
    assert len(seen) == len(set(seen)) == 5
    assert library.search(filters={"model": "m2"})["total_matches"] == 3
    assert library.search(filters={"model": "__unknown__"})["total_matches"] == 2
    library.refresh()
    with pytest.raises(LibraryError) as caught:
        library.search("work", cursor=first["next_cursor"])
    assert caught.value.code == "stale_cursor"


def test_all_steps_are_indexed_and_text_limits_explain_omissions(tmp_path):
    texts = [f"Turn {index}" for index in range(2105)]
    texts[-1] = "Late evidence marker 中文检索"
    library, _path, entry = indexed(tmp_path, texts)
    hit = library.search("中文检索")["items"][0]["hits"][0]
    assert hit["step_position"] == 2104 and hit["source_ref"]["workflow_index"] == 2104
    assert entry["summary"]["steps"] == 2105
    library.refresh(limits={"max_text_bytes": 13, "max_chunk_bytes": 4})
    updated = library.get(entry["id"])
    assert updated["indexing"]["indexed_bytes"] <= 13
    assert updated["indexing"]["omitted_bytes"] > 0 and updated["indexing"]["text_complete"] is False
    assert library.search("中文检索")["total_matches"] == 0
    library.open(entry["id"], expected_revision=updated["revision"])


def test_confirmed_deletion_and_forget_clear_search_without_altering_sources(tmp_path):
    library, path, entry = indexed(tmp_path, ("Visible deletion canary",))
    before = path.read_bytes()
    path.unlink()
    report = library.refresh()
    assert report["counts"]["missing"] == 1
    assert library.get(entry["id"])["status"] == "source_missing"
    assert library.search("deletion", include_stale=True)["total_matches"] == 0
    path.write_bytes(before)
    library.refresh()
    assert library.get(entry["id"])["revision"] == entry["revision"]
    assert library.forget([entry["id"]]) == {"removed": 1}
    assert path.read_bytes() == before and library.search()["total_matches"] == 0


def test_incomplete_scan_never_invents_deleted_sources(tmp_path):
    library, path, entry = indexed(tmp_path)
    for position in range(3):
        source(path.parent / f"000-{position}.json", ("new",))
    report = library.refresh(limits={"max_files": 1})
    assert report["complete"] is False
    assert library.get(entry["id"])["status"] in {"not_checked", "ready"}
    assert report["counts"]["missing"] == 0


def test_family_refresh_detects_new_child_with_unchanged_parent_and_avoids_duplicate_entries(tmp_path):
    from tests.test_claude_native import make_tree
    parent, child = make_tree(tmp_path)
    original = parent.read_bytes()
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(tmp_path, index_text=True)
    library.refresh()
    assert library.search()["total_matches"] == 1
    entry = library.search()["items"][0]["entry"]
    child.with_name("agent-b.jsonl").write_bytes(child.read_bytes().replace(b'"agentId": "a"', b'"agentId": "b"'))
    report = library.refresh()
    changed = library.get(entry["id"])
    assert report["counts"]["updated"] == 1 and changed["revision"] != entry["revision"]
    assert library.search()["total_matches"] == 1 and parent.read_bytes() == original


def test_public_dtos_validate_and_schema_copies_are_independent(tmp_path):
    library, _path, entry = indexed(tmp_path)
    schemas = tv.library.library_schemas() if hasattr(tv, "library") else {}
    assert len(schemas) == 4
    report = library.refresh()
    page = library.search("visible")
    group = library.save_cohort("Review", entry_revisions={entry["id"]: entry["revision"]})
    for key, value in (("library_entry", entry), ("library_index_report", report),
                       ("library_search_page", page), ("library_cohort_manifest", group)):
        jsonschema.validate(value, library_schema(key))
    schemas["library_entry"]["properties"].clear()
    assert library_schema("library_entry")["properties"]


def test_unknown_sqlite_database_is_refused_without_mutation(tmp_path):
    path = tmp_path / "foreign.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE unrelated(value TEXT)")
    before = path.read_bytes()
    with pytest.raises(LibraryError) as caught:
        SessionLibrary(path, create=True)
    assert caught.value.code == "invalid_database" and path.read_bytes() == before


@pytest.mark.parametrize("filters", [{"model": []}, {"model": [True]}, {"unknown": "x"},
                                     {"started_after": "2026-01-01"}, {"include_inherited": 1}])
def test_invalid_filters_never_become_sql(filters, tmp_path):
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    with pytest.raises(LibraryError):
        library.search(filters=copy.deepcopy(filters))


def test_opaque_declared_origin_is_not_promoted_to_a_sha256_identity(tmp_path):
    library, path, entry = indexed(tmp_path)
    document = json.loads(path.read_text())
    document["sha256"] = "unverified producer identity"
    path.write_text(json.dumps(document), encoding="utf-8")
    library.refresh()
    restored = library.get(entry["id"])
    assert restored["origin_sha256"] is None
    assert len(restored["source_sha256"]) == 64
    jsonschema.validate(restored, library_schema("library_entry"))
