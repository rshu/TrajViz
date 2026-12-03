"""Pinned repeated-trial metadata remains explicit, portable, and non-executing."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agent_trajviz.library import LibraryError, SessionLibrary
from tests.test_library_core import source


def populated(tmp_path, count=2):
    root = tmp_path / "recordings"
    root.mkdir()
    for number in range(count):
        source(root / f"run-{number}.json", (f"Recorded trial {number}",))
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(root, index_text=True)
    library.refresh()
    return library, root, [item["entry"] for item in library.search(limit=100)["items"]]


def test_two_tasks_variants_and_repeated_trials_are_pinned_without_claiming_outcomes(tmp_path):
    library, root, entries = populated(tmp_path, 8)
    index = 0
    for task in ("task-A", "task-B"):
        for trial in ("1", "2"):
            for variant in ("baseline", "candidate"):
                library.set_match_metadata(entries[index]["id"], task_id=task, dataset="controlled",
                    repo_revision="revision-1", experiment_id="experiment-1", trial_id=trial, variant_id=variant)
                index += 1
    cohort = library.save_cohort("Reviewed trials", entry_revisions={row["id"]: row["revision"] for row in entries})
    assert cohort["matching"]["matched"] == 8
    assert cohort["matching"]["unmatched"] == 0
    assert cohort["matching"]["unknown_outcomes"] == 8
    assert len(cohort["matching"]["groups"]) == 4
    assert all(group["variant_counts"] == {"baseline": 1, "candidate": 1} for group in cohort["matching"]["groups"])
    assert str(tmp_path) not in json.dumps(cohort)
    saved = library.export_cohort(cohort["id"], tmp_path / "cohort.json")
    assert json.loads(saved.read_text()) == cohort
    source_path = root / entries[0]["relative_source"]
    source_path.unlink()
    assert library.validate_cohort(cohort["id"])["verification"] == "catalog_snapshot"
    checked = library.validate_cohort(cohort["id"], verify_sources=True)
    assert checked["available"] is False
    assert library.get_cohort(cohort["id"]) == cohort


def test_missing_metadata_stays_unmatched_and_conflicting_trial_slots_are_rejected(tmp_path):
    library, _root, entries = populated(tmp_path)
    selection = {row["id"]: row["revision"] for row in entries}
    missing = library.save_cohort("Unknown task IDs", entry_revisions=selection)
    assert missing["matching"]["matched"] == 0 and missing["matching"]["unmatched"] == 2
    assert len(missing["matching"]["missing_metadata"]) == 2
    for row in entries:
        library.set_match_metadata(row["id"], task_id="same-task", dataset="fixture", repo_revision="r1",
                                   experiment_id="e1", variant_id="same-variant", trial_id="same-trial")
    before = library.list_cohorts()
    with pytest.raises(LibraryError) as caught:
        library.save_cohort("Ambiguous trial", entry_revisions=selection)
    assert caught.value.code == "conflicting_trials" and library.list_cohorts() == before


def test_save_all_query_matches_crosses_pages_without_saving_only_first_page(tmp_path):
    library, _root, _entries = populated(tmp_path, 105)
    first = library.search("Recorded trial", limit=2)
    assert first["total_matches"] == 105 and len(first["items"]) == 2
    cohort = library.save_cohort("All reviewed recordings", query="Recorded trial")
    assert len(cohort["members"]) == 105
    assert len({member["entry_id"] for member in cohort["members"]}) == 105


@pytest.mark.parametrize("mutation", [
    lambda group: group.update(unrecognized=True),
    lambda group: group["members"][0]["metadata"].update(api_key="untrusted value"),
    lambda group: group["members"][0]["source_receipt"]["selected"].update(path="/outside/file"),
    lambda group: group["members"][0].update(locator="../outside.json"),
    lambda group: group["members"][0].update(revision="g" * 64),
    lambda group: group.update(schema_version=True),
])
def test_nested_untrusted_manifest_fields_fail_before_source_reads(tmp_path, mutation):
    original, root, entries = populated(tmp_path)
    manifest = original.save_cohort("Controlled", entry_revisions={entries[0]["id"]: entries[0]["revision"]})
    changed = copy.deepcopy(manifest)
    mutation(changed)
    destination = SessionLibrary(tmp_path / "destination.sqlite", create=True)
    before = destination.info()
    with (patch("agent_trajviz.library._sources.load_source", side_effect=AssertionError("No unvalidated reads")),
          pytest.raises(LibraryError)):
        destination.import_cohort(changed, roots=[root])
    assert destination.info() == before


def test_duplicate_copies_are_flagged_as_possible_duplicates_not_independent_trials(tmp_path):
    library, root, entries = populated(tmp_path, 1)
    original = root / entries[0]["relative_source"]
    (root / "copied.json").write_bytes(original.read_bytes())
    library.refresh()
    rows = library.search()["items"]
    group = library.save_cohort("Possible copies", entry_revisions={row["entry_id"]: row["revision"] for row in rows})
    assert len(group["matching"]["possible_duplicates"]) == 1
    assert group["matching"]["matched"] == 0


def test_native_family_metadata_only_child_scope_revokes_parent_text_immediately(tmp_path):
    from tests.test_claude_native import make_tree
    parent, child = make_tree(tmp_path / "selected")
    library = SessionLibrary(tmp_path / "catalog.sqlite", create=True)
    library.add_root(parent.parent, index_text=True)
    library.refresh()
    assert library.search("Found it")["total_matches"] == 1
    library.add_root(child.parent, index_text=False)
    assert library.search("Found it", include_stale=True)["total_matches"] == 0
    library.refresh()
    assert library.search("Found it", include_stale=True)["total_matches"] == 0
    parent_entry = next(item["entry"] for item in library.search()["items"]
                        if item["entry"]["relative_source"] == parent.name)
    assert parent_entry["indexing"]["policy_restriction"] is True
    assert len(library.open(parent_entry["id"]).steps) == 6


def test_imported_capture_policy_changes_only_on_an_explicit_scope_option_action(tmp_path):
    from tests.test_claude_native import make_tree
    parent, _child = make_tree(tmp_path / "selected")
    original = SessionLibrary(tmp_path / "original.sqlite", create=True)
    original.add_root(parent.parent, include_family=True)
    original.refresh()
    entry = original.search()["items"][0]["entry"]
    manifest = original.save_cohort("Family", entry_revisions={entry["id"]: entry["revision"]})
    destination = SessionLibrary(tmp_path / "destination.sqlite", create=True)
    destination.add_root(parent.parent, include_family=False)
    imported = destination.import_cohort(manifest, roots=[parent.parent])
    member = imported["members"][0]
    destination.refresh()
    assert len(destination.open(member["entry_id"]).steps) == 6
    destination.add_root(parent.parent, include_family=False)
    destination.refresh()
    assert len(destination.open(member["entry_id"]).steps) == 3


def test_cohort_export_protects_database_journal_names_and_hardlink_aliases(tmp_path):
    library, root, entries = populated(tmp_path, 1)
    group = library.save_cohort("Controlled", entry_revisions={entries[0]["id"]: entries[0]["revision"]})
    for suffix in ("", "-wal", "-shm", "-journal"):
        with pytest.raises(LibraryError):
            library.export_cohort(group["id"], str(library.path) + suffix)
    alias = tmp_path / "source-alias.json"
    alias.hardlink_to(root / entries[0]["relative_source"])
    with pytest.raises(LibraryError):
        library.export_cohort(group["id"], alias)


def test_schema_resources_match_runtime_contracts():
    from agent_trajviz.library import library_schemas
    base = Path(__file__).parents[1] / "agent_trajviz/library/schemas"
    for name, schema in library_schemas().items():
        assert json.loads((base / f"{name}.schema.json").read_text()) == schema


@pytest.mark.parametrize("identical", [False, True])
def test_same_basename_exact_files_preserve_distinct_root_membership(tmp_path, identical):
    roots = [tmp_path / "model-a", tmp_path / "model-b"]
    for root in roots:
        root.mkdir()
    first = source(roots[0] / "session.json", ("First controlled run",))
    second = source(roots[1] / "session.json", ("Second controlled run",))
    if identical:
        second.write_bytes(first.read_bytes())
    original = SessionLibrary(tmp_path / "original.sqlite", create=True)
    registered = original.add_files([first, second])
    original.refresh()
    items = original.search()["items"]
    manifest = original.save_cohort("Same filenames", entry_revisions={item["entry_id"]: item["revision"] for item in items})
    assert len(manifest["members"]) == 2
    assert len({member["root_id"] for member in manifest["members"]}) == 2
    destination = SessionLibrary(tmp_path / "destination.sqlite", create=True)
    scope = {record["id"]: Path(record["path"]).parent for record in registered} if identical else roots
    imported = destination.import_cohort(manifest, roots=scope)
    assert len(imported["members"]) == len({member["entry_id"] for member in imported["members"]}) == 2
