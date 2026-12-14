"""Persistent catalog workflows, provenance, privacy, and exact search semantics."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import dataclasses
import json
import os
import sqlite3
from threading import Event, local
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


def test_index_retention_applies_exact_scope_and_preserves_unselected_data(tmp_path, monkeypatch):
    from agent_trajviz.library import _index

    monkeypatch.setattr(_index, "_now", lambda: "2025-01-01T00:00:00.000001+00:00")
    library, old, entry = indexed(tmp_path, ("Old searchable recording",))
    other = source(tmp_path / "other.json", ("Other searchable recording",))
    library.add_files([other], index_text=True)
    library.refresh()
    latest = source(old.parent / "new.json", ("New searchable recording",))
    monkeypatch.setattr(_index, "_now", lambda: "2025-01-01T00:00:00.000002+00:00")
    library.refresh()
    contents = {path: path.read_bytes() for path in (old, other, latest)}
    root_id = entry["root_id"]
    cutoff = "2025-01-01T08:00:00.000002+08:00"
    plan = library.prune_index(cutoff, root_id=root_id)
    assert plan["matched"] == 1
    assert plan["removed"] == 0
    assert library.search("searchable")["total_matches"] == 3
    with pytest.raises(LibraryError, match="Preview the selection again"):
        library.prune_index(cutoff, expected_plan=plan["plan"])

    library.set_match_metadata(entry["id"], task_id="catalog changed")
    with pytest.raises(LibraryError) as stale:
        library.prune_index(cutoff, root_id=root_id, expected_plan=plan["plan"])
    assert stale.value.code == "stale_retention_plan"
    assert library.search("old searchable")["total_matches"] == 1
    plan = library.prune_index(cutoff, root_id=root_id)
    result = library.prune_index(cutoff, root_id=root_id, expected_plan=plan["plan"])
    assert result["removed"] == 1
    assert library.search("old searchable")["total_matches"] == 0
    assert library.search("other searchable")["total_matches"] == 1
    assert library.search("new searchable")["total_matches"] == 1
    assert len(library.list_roots()) == 2
    assert {path: path.read_bytes() for path in contents} == contents
    library.refresh()
    assert library.search("old searchable")["total_matches"] == 1


def test_forget_rejects_other_root_before_deleting_any_selected_entry(tmp_path):
    library, _path, selected = indexed(tmp_path, ("Primary root text",))
    library.add_files([source(tmp_path / "other.json", ("Other root text",))], index_text=True)
    library.refresh()
    other = library.search("other root")["items"][0]["entry"]
    assert other["root_id"] != selected["root_id"]
    before = library.path.read_bytes()
    with pytest.raises(LibraryError) as error:
        library.forget([selected["id"], other["id"]], root_id=selected["root_id"])
    assert error.value.code == "scope_unavailable"
    assert library.path.read_bytes() == before

    assert library.forget([selected["id"]], root_id=selected["root_id"])["removed"] == 1
    assert library.get(other["id"]) == other


def test_retention_refuses_refresh_status_change_before_generation_advances(tmp_path, monkeypatch):
    from agent_trajviz.library import _scan

    library, path, selected = indexed(tmp_path)
    path.write_text("{", encoding="utf-8")
    scanning, begin_read, failure_committed, finish_refresh = Event(), Event(), Event(), Event()
    stage = local()
    scan, fail, transaction = _scan.scan_sources, library._failure, library._connection

    def pause_scan(*args, **kwargs):
        scanning.set()
        assert begin_read.wait(10)
        return scan(*args, **kwargs)

    def mark_failure(*args, **kwargs):
        result = fail(*args, **kwargs)
        stage.failed = True
        return result

    @contextlib.contextmanager
    def pause_after_failure(*, write=False, purge=True):
        with transaction(write=write, purge=purge) as connection:
            yield connection
        if getattr(stage, "failed", False):
            stage.failed = False
            failure_committed.set()
            assert finish_refresh.wait(10)

    monkeypatch.setattr(_scan, "scan_sources", pause_scan)
    monkeypatch.setattr(library, "_failure", mark_failure)
    monkeypatch.setattr(library, "_connection", pause_after_failure)
    cutoff = "2100-01-01T00:00:00Z"
    with ThreadPoolExecutor(1) as pool:
        refresh = pool.submit(library.refresh)
        try:
            assert scanning.wait(10)
            generation = library.info()["generation"]
            preview = library.prune_index(cutoff, root_id=selected["root_id"])
            begin_read.set()
            assert failure_committed.wait(10)
            assert library.info()["generation"] == generation
            assert library.get(selected["id"])["status"] == "parse_failed"
            before = library.path.read_bytes()
            with pytest.raises(LibraryError) as error:
                library.prune_index(cutoff, root_id=selected["root_id"], expected_plan=preview["plan"])
            assert error.value.code == "stale_retention_plan"
            assert library.path.read_bytes() == before
        finally:
            begin_read.set()
            finish_refresh.set()
        refresh.result(timeout=10)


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


def test_text_index_respects_step_part_and_nested_visibility_including_previews(tmp_path):
    marker = "not-visible-7b3d84"
    hidden = {"type": "text", "text": marker}
    visible = {"type": "text", "text": "Visible response"}
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [hidden], "hidden": True},
        {"role": "assistant", "parts": [hidden], "metadata": {"encrypted": True}},
        {"role": "assistant", "text_preview": marker, "metadata": {"observability": "hidden"}},
        {"role": "assistant", "parts": [
            {**hidden, "metadata": {"redacted": True}},
            {**hidden, "_atif": {"visibility": "hidden"}},
            {**hidden, "observability": "unavailable"},
            visible,
        ]},
    ])
    path = tmp_path / "saved.json"
    path.write_text(json.dumps(run.to_dict()), encoding="utf-8")
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_files([path], index_text=True)
        assert library.refresh()["complete"]
        assert library.search(marker)["total_matches"] == 0
        assert marker.encode() not in library.path.read_bytes()
        [match] = library.search("Visible response")["items"]
        assert match["entry"]["indexing"]["indexed_bytes"] == len(visible["text"])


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


@pytest.mark.parametrize("key", ["status", "state"])
def test_explicit_status_filter_selects_non_ready_entries(tmp_path, key):
    root = tmp_path / "recordings"
    root.mkdir()
    source(root / "valid.json", ("Valid recorded work",))
    (root / "broken.json").write_text(json.dumps({"not": "a trajectory"}), encoding="utf-8")
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(root, index_text=True)
    library.refresh()
    assert library.search()["total_matches"] == 1  # Ready entries only by default.
    failed = library.search(filters={key: "parse_failed"})
    assert failed["total_matches"] == 1
    assert [item["status"] for item in failed["items"]] == ["parse_failed"]
    both = library.search(filters={key: ["ready", "parse_failed"]})
    assert both["total_matches"] == 2
    assert {row["value"]: row["count"] for row in both["facets"]["status"]} == {"parse_failed": 1, "ready": 1}
    assert library.search(filters={key: "parse_failed"}, include_stale=True)["total_matches"] == 1
    with pytest.raises(LibraryError, match="ready entries only"):
        library.save_cohort("Failed parses", query="", filters={key: ["ready", "parse_failed"]})
    assert library.list_cohorts() == []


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


_MARKER = "隐私标记甲乙丙丁戊己"


def _marker_on_disk(library):
    """Marker characters whose UTF-8 bytes remain in the catalog file or its index blobs.

    Each character is checked on its own: FTS5 prefix-compresses index terms,
    so a leftover trigram need not appear whole in the file.
    """
    blobs = [library.path.read_bytes()]
    with contextlib.closing(sqlite3.connect(library.path.as_uri() + "?mode=ro", uri=True)) as connection:
        if connection.execute("SELECT value FROM meta WHERE key='search_mode'").fetchone()[0] == "fts5_trigram":
            blobs += [row[0] or b"" for row in connection.execute(
                "SELECT block FROM text_fts_data UNION ALL SELECT term FROM text_fts_idx")]
    return [char for char in _MARKER if any(char.encode("utf-8") in blob for blob in blobs)]


def test_refresh_reindexes_unchanged_sources_and_purges_old_hidden_text(tmp_path):
    from agent_trajviz.library import _index

    path = source(tmp_path / "recorded.json", (_MARKER,))
    data = json.loads(path.read_text(encoding="utf-8"))
    data["steps"][0]["metadata"] = {"hidden": True}
    path.write_text(json.dumps(data), encoding="utf-8")
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_files([path], index_text=True)
        with (patch.object(_index, "_PROFILE_VERSION", "visible-messages-v1"),
              patch.object(_index, "_visible_message", return_value=True)):
            assert library.refresh()["complete"]
            [old] = library.search(_MARKER)["items"]
            assert _marker_on_disk(library) == list(_MARKER)
        assert library.refresh()["counts"]["updated"] == 1
        assert library.get(old["entry_id"])["revision"] != old["revision"]
        assert library.search(_MARKER, include_stale=True)["total_matches"] == 0
        assert _marker_on_disk(library) == []
        assert library.refresh()["counts"]["unchanged"] == 1


def _marked_catalog(tmp_path, *, others=3, private_root=True):
    """Index one marked session in recordings/private beside ``others`` shared sessions."""
    shared = tmp_path / "recordings"
    private = shared / "private"
    private.mkdir(parents=True)
    for index in range(others):
        source(shared / f"{index}.json", (f"Shared visible work {index}",))
    marked = source(private / "marked.json", (f"Before {_MARKER} after",))
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(shared, index_text=True)
    root = library.add_root(private, index_text=True) if private_root else None
    library.refresh()
    [item] = library.search(_MARKER)["items"]
    assert _marker_on_disk(library) == list(_MARKER)
    return library, marked, item, root


def _reindex_keeping_marker(library, marked, item):
    # The re-index stores the marked text again, so it only appends delete
    # markers: the replaced postings stay as duplicates of current text.
    revision = library.get(item["entry_id"])["revision"]
    source(marked, (f"Before {_MARKER} after", "Appended visible work"))
    library.refresh()
    entry = library.get(item["entry_id"])
    assert entry["revision"] != revision and entry["indexing"]["chunks"] == 2
    assert library.search(_MARKER)["total_matches"] == 1


@pytest.mark.parametrize("operation", ["forget", "remove_root", "remove_root_keep_entries", "revoke_text",
                                       "nested_root_without_text", "clear", "deleted_source", "deleted_on_open"])
def test_deleted_text_leaves_no_fts_fragments_in_catalog(tmp_path, operation):
    nested = operation == "nested_root_without_text"
    library, marked, item, private_root = _marked_catalog(tmp_path, private_root=not nested)
    private = marked.parent
    if operation == "forget":
        library.forget([item["entry_id"]])
    elif operation == "remove_root":
        library.remove_root(private_root["id"])
    elif operation == "remove_root_keep_entries":
        library.remove_root(private_root["id"], forget=False)
    elif operation in {"revoke_text", "nested_root_without_text"}:
        library.add_root(private, index_text=False)
    elif operation == "clear":
        library.clear()
    else:
        marked.unlink()
        if operation == "deleted_source":
            library.refresh()
        else:
            with pytest.raises(LibraryError) as caught:
                library.open(item["entry_id"])
            assert caught.value.code == "source_missing"
    assert library.search(_MARKER, include_stale=True)["total_matches"] == 0
    assert _marker_on_disk(library) == []
    if operation != "clear":
        assert library.search("shared visible work 1")["total_matches"] == 1


@pytest.mark.parametrize("operation", ["forget", "forget_root", "remove_root_keep_entries", "revoke_text",
                                       "clear", "deleted_source", "deleted_on_open"])
def test_text_replaced_by_reindexing_is_purged_by_a_later_deletion(tmp_path, operation):
    # Deleting the entry purges its replaced postings with its current text.
    # Clear runs where that entry is the catalog's only one.
    library, marked, item, private_root = _marked_catalog(tmp_path, others=0 if operation == "clear" else 3)
    _reindex_keeping_marker(library, marked, item)
    if operation == "forget":
        library.forget([item["entry_id"]])
    elif operation == "forget_root":
        library.forget(root_id=private_root["id"])
    elif operation == "remove_root_keep_entries":
        library.remove_root(private_root["id"], forget=False)
    elif operation == "revoke_text":
        library.add_root(marked.parent, index_text=False)
    elif operation == "clear":
        library.clear()
    else:
        marked.unlink()
        if operation == "deleted_source":
            library.refresh()
        else:
            with pytest.raises(LibraryError) as caught:
                library.open(item["entry_id"])
            assert caught.value.code == "source_missing"
    assert _marker_on_disk(library) == []
    if operation != "clear":
        assert library.search("shared visible work 1")["total_matches"] == 1


@pytest.mark.parametrize("move", ["relocate", "relocate_after_reindex", "import"])
def test_moving_an_entry_into_a_metadata_only_root_purges_its_text(tmp_path, move):
    library, marked, item, _root = _marked_catalog(tmp_path, private_root=move != "import")
    if move == "import":
        # Importing into the unregistered private folder registers it without text.
        origin = SessionLibrary(tmp_path / "origin.sqlite", create=True)
        origin.add_root(marked.parent)
        origin.refresh()
        entry = origin.search()["items"][0]["entry"]
        library.import_cohort(origin.save_cohort("Moved", entry_revisions={entry["id"]: entry["revision"]}),
                              roots=[marked.parent])
    else:
        if move == "relocate_after_reindex":
            _reindex_keeping_marker(library, marked, item)
        metadata_only = tmp_path / "metadata-only"
        metadata_only.mkdir()
        library.add_root(metadata_only, index_text=False)
        copy = metadata_only / marked.name
        copy.write_bytes(marked.read_bytes())
        library.relocate(item["entry_id"], copy, expected_revision=library.get(item["entry_id"])["revision"])
    assert library.get(item["entry_id"])["indexing"]["enabled"] is False
    assert _marker_on_disk(library) == []
    library.forget([item["entry_id"]])
    assert _marker_on_disk(library) == []
    assert library.search("shared visible work 1")["total_matches"] == 1


@pytest.mark.parametrize("change", ["edited", "hidden", "budget", "moved_then_edited"])
def test_text_that_reindexing_drops_is_purged_by_the_refresh(tmp_path, change):
    library, marked, item, _root = _marked_catalog(tmp_path, private_root=change != "moved_then_edited")
    limits = None
    if change == "hidden":
        # The source keeps the text, in a part that is never indexed.
        source(marked, (f"Before {_MARKER} after",), hidden=True)
    elif change == "budget":
        limits = {"max_text_bytes": len(b"Before ")}
    else:
        if change == "moved_then_edited":
            # A nested root takes the entry over; the next refresh indexes it again.
            library.add_root(marked.parent, index_text=True)
        source(marked, ("Before redacted after",))
    library.refresh(limits=limits)
    assert library.get(item["entry_id"])["status"] == "ready"
    assert library.search(_MARKER, include_stale=True)["total_matches"] == 0
    assert _marker_on_disk(library) == []
    assert library.search("shared")["total_matches"] == 3


def test_folding_a_family_member_purges_text_its_owner_does_not_hold(tmp_path):
    from tests.test_claude_native import make_tree
    parent, child = make_tree(tmp_path / "selected")
    original = child.read_bytes()
    child.write_bytes(original.replace(b"Found it", _MARKER.encode("utf-8")))
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(parent.parent, index_text=True, include_family=False)
    library.refresh()
    member = next(item["entry"] for item in library.search(_MARKER)["items"])
    assert member["relative_source"].endswith(child.name) and _marker_on_disk(library) == list(_MARKER)
    # The child loses the marked text, then its parent's family takes it in.
    child.write_bytes(original)
    library.add_root(parent.parent, index_text=True, include_family=True)
    library.refresh()
    assert library.get(member["id"])["status"] == "family_member"
    assert _marker_on_disk(library) == []
    assert library.search("found it")["total_matches"] == 1


def test_index_text_that_an_older_build_left_is_purged_by_the_next_deletion(tmp_path):
    library, _marked, item, _root = _marked_catalog(tmp_path)
    # An older build re-indexed with index delete markers only, and its
    # catalog has no record of the residue they leave.
    with contextlib.closing(sqlite3.connect(library.path)) as connection, connection:
        connection.execute("PRAGMA secure_delete=ON")
        for row in connection.execute("SELECT id,text FROM documents WHERE entry_id=?", (item["entry_id"],)).fetchall():
            connection.execute("INSERT INTO text_fts(text_fts,rowid,text) VALUES('delete',?,?)", row)
        for table in ("chunks", "documents"):
            connection.execute(f"DELETE FROM {table} WHERE entry_id=?", (item["entry_id"],))
        connection.execute("DELETE FROM meta WHERE key='fts_residue'")
    assert library.search(_MARKER, include_stale=True)["total_matches"] == 0 and _marker_on_disk(library)
    library.forget([item["entry_id"]])
    assert _marker_on_disk(library) == []
    assert library.search("shared visible work 1")["total_matches"] == 1


def test_text_purges_run_once_per_operation(tmp_path, monkeypatch):
    folder, exact = tmp_path / "recordings", tmp_path / "exact"
    folder.mkdir()
    exact.mkdir()
    inner = [source(folder / f"{index}.json", (f"Shared visible work {index}",)) for index in range(3)]
    files = [source(exact / f"{index}.json", (f"Exact visible work {index}",)) for index in range(3)]
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(folder, index_text=True)
    library.add_files(files, index_text=True)
    library.refresh()
    statements = []
    connect = sqlite3.connect

    def traced(*args, **kwargs):
        connection = connect(*args, **kwargs)
        connection.set_trace_callback(statements.append)
        return connection

    def purges():
        count = sum("VALUES('optimize')" in statement for statement in statements)
        statements.clear()
        return count

    monkeypatch.setattr(sqlite3, "connect", traced)
    for path in files:
        path.unlink()
    assert library.refresh()["counts"]["missing"] == 3
    assert purges() == 1
    # Exact-file roots take these entries over and index them at the next
    # refresh, from the sources as they are then, so the moved text is purged.
    library.add_files(inner, index_text=True)
    assert purges() == 1
    library.refresh()
    assert purges() == 0
    # A re-index that stores an entry's earlier text again needs no purge.
    source(inner[0], ("Shared visible work 0", "Appended visible work"))
    assert library.refresh()["counts"]["updated"] == 1
    assert purges() == 0
    library.add_files(inner, index_text=False)
    assert purges() == 1
    assert library.search("visible work", include_stale=True)["total_matches"] == 0


def test_a_purge_left_due_by_an_interrupted_refresh_runs_with_the_next_write(tmp_path, monkeypatch):
    class Interrupted(Exception):
        pass

    def interrupted(_library):
        raise Interrupted

    library, marked, item, _root = _marked_catalog(tmp_path)
    marked.unlink()
    with monkeypatch.context() as patched:
        patched.setattr(SessionLibrary, "_purge_pending", interrupted)
        with pytest.raises(Interrupted):
            library.refresh()
    assert library.get(item["entry_id"])["status"] == "source_missing"
    assert _marker_on_disk(library)
    other = library.search("shared visible work 1")["items"][0]
    library.set_match_metadata(other["entry_id"], task_id="next-write")
    assert _marker_on_disk(library) == []


class _AdapterBug(Exception):
    pass


@pytest.mark.parametrize("operation", ["add_files", "refresh"])
def test_text_removed_before_an_operation_fails_is_still_purged(tmp_path, monkeypatch, operation):
    # An earlier transaction of the failing call has already removed the text.
    library, marked, item, _root = _marked_catalog(tmp_path, private_root=operation == "add_files")
    if operation == "add_files":
        # A shell glob can match a directory too; registering it fails after
        # the marked file has stopped indexing text.
        with pytest.raises(LibraryError) as caught:
            library.add_files([marked, marked.parent], index_text=False)
        assert caught.value.code == "source_missing"
    else:
        # The marked entry's root is refreshed first; a later root then fails.
        later = tmp_path / "zz-later"
        later.mkdir()
        library.add_root(later, index_text=True)
        source(later / "later.json", ("Later visible work",))
        marked.unlink()
        from agent_trajviz.library import _sources
        listed = _sources.list_source_sessions

        def adapter_bug(path, **options):
            if os.path.basename(path) == "later.json":
                raise _AdapterBug
            return listed(path, **options)

        monkeypatch.setattr(_sources, "list_source_sessions", adapter_bug)
        with pytest.raises(_AdapterBug):
            library.refresh()
        assert library.get(item["entry_id"])["status"] == "source_missing"
    assert library.search(_MARKER, include_stale=True)["total_matches"] == 0
    assert _marker_on_disk(library) == []
    assert library.search("shared visible work 1")["total_matches"] == 1


def test_a_failed_purge_never_hides_the_operation_error(tmp_path, monkeypatch):
    def busy(_library):
        raise LibraryError("The library is busy.", code="library_busy")

    library, marked, _item, _root = _marked_catalog(tmp_path)
    with monkeypatch.context() as patched:
        patched.setattr(SessionLibrary, "_purge_pending", busy)
        with pytest.raises(LibraryError) as caught:
            library.add_files([marked, marked.parent], index_text=False)
    assert caught.value.code == "source_missing"
    # The purge stays due and runs with the next write.
    assert _marker_on_disk(library)
    other = library.search("shared visible work 1")["items"][0]
    library.set_match_metadata(other["entry_id"], task_id="next-write")
    assert _marker_on_disk(library) == []


def test_incomplete_scan_never_invents_deleted_sources(tmp_path):
    library, path, entry = indexed(tmp_path)
    for position in range(3):
        source(path.parent / f"000-{position}.json", ("new",))
    report = library.refresh(limits={"max_files": 1})
    assert report["complete"] is False
    assert library.get(entry["id"])["status"] in {"not_checked", "ready"}
    assert report["counts"]["missing"] == 0


def test_directory_refresh_skips_paired_claude_subagent_metadata_only(tmp_path):
    from tests.test_claude_native import make_tree

    root = tmp_path / "recordings"
    parent, child = make_tree(root)
    child.with_suffix(".meta.json").write_text('{"agentType":"Explore"}', encoding="utf-8")
    standalone = source(root / "agent-a.meta.json")
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_root(root)
        first = library.refresh()
        assert first["complete"] and first["counts"]["skipped"] == 0
        assert first["roots"][0]["counts"]["candidates"] == 4
        entries = {item["entry"]["relative_source"]: item["entry"] for item in library.search(include_stale=True)["items"]}
        assert set(entries) == {parent.name, standalone.name}
        assert len(library.open(entries[parent.name]["id"]).steps) == 6
        second = library.refresh()
        assert second["complete"] and second["counts"]["unchanged"] == 2


def test_refresh_checks_paired_label_contents_and_keeps_real_recordings(tmp_path):
    root = tmp_path / "recordings"
    root.mkdir()
    sidecar = root / "run_labeled.json"
    sidecar.write_text(json.dumps({"taxonomy_version": "v1", "trajectory_file": "run.json", "steps": []}),
                       encoding="utf-8")
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_root(root)
        assert library.refresh()["counts"]["skipped"] == 1
        source(root / "run.json")
        assert library.refresh()["complete"]
        assert library.search(include_stale=True)["total_matches"] == 1
        source(sidecar, ("A real recording with a similar name",))
        assert library.refresh()["complete"]
        assert library.search()["total_matches"] == 2
        sidecar.write_text("{", encoding="utf-8")
        assert library.refresh()["counts"]["skipped"] == 1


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
    assert set(schemas) == {"library_entry", "library_index_report", "library_search_page",
                            "library_cohort_manifest", "library_trial_comparison", "library_trial_evidence",
                            "library_trial_group_measurement", "library_trial_strategy"}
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
