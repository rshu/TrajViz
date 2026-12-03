"""Library imports use explicit physical snapshots, not saved provenance authority."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz import _fileio, plugins
from agent_trajviz.library._scan import scan_sources
from agent_trajviz.library._sources import SourceError, list_source_sessions, load_source, verify_source_receipt
from tests.test_claude_native import make_tree

FIXTURES = Path(__file__).parent / "fixtures"


def portable(path: Path, *, text: str = "Inspect the visible work", source: str = "/old/capture.jsonl") -> bytes:
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": text},
                                   {"role": "assistant", "text_preview": "Done", "total": 12}],
                                  source=source, sha256="a" * 64)
    data = json.dumps(run.to_dict(), ensure_ascii=False).encode()
    path.write_bytes(data)
    return data


def test_portable_receipt_is_current_artifact_not_origin(tmp_path):
    source = tmp_path / "snapshot.json"
    data = portable(source, source=str(tmp_path / "do-not-open.jsonl"))
    with patch.object(tv.Trajectory, "_analysis", property(lambda self: pytest.fail("heavy analysis"))):
        run, receipt = load_source(source)
    assert run.sha256 == "a" * 64
    assert receipt["origin_sha256"] == "a" * 64
    assert receipt["selected"]["sha256"] == hashlib.sha256(data).hexdigest()
    assert receipt["read_bytes"] == len(data)  # All probes reuse the same bytes.
    assert [member["path"] for member in receipt["consumed"]] == [str(source)]
    assert receipt["consumed"][0]["byte_size"] == len(data)
    assert receipt["consumed"][0]["stat_identity"]["size"] == len(data)


def test_physical_digest_changes_with_artifact_but_not_touch(tmp_path):
    source = tmp_path / "snapshot.json"
    portable(source)
    _, first = load_source(source)
    os.utime(source, None)
    _, touched = load_source(source)
    assert first["physical_digest"] == touched["physical_digest"]
    portable(source, text="A different visible request")
    _, changed = load_source(source)
    assert changed["physical_digest"] != first["physical_digest"]
    assert changed["origin_sha256"] == first["origin_sha256"]


def test_builtin_only_import_never_calls_registry_callbacks(tmp_path):
    source = tmp_path / "unknown.json"
    source.write_text('{"unsupported":true}')
    with (patch.object(plugins, "registered_format", side_effect=AssertionError("registry")),
          patch.object(plugins, "registered_formats", side_effect=AssertionError("entrypoints")),
          pytest.raises(SourceError) as caught):
        load_source(source)
    assert caught.value.code == "parse_failed"
    assert caught.value.read_bytes == source.stat().st_size


def test_exact_file_does_not_discover_children_or_env_roots(tmp_path, monkeypatch):
    parent, child = make_tree(tmp_path)
    monkeypatch.setenv("TRAJVIZ_DSH_EXPORT_ROOT", str(tmp_path / "unapproved"))
    run, receipt = load_source(parent, approved_roots=[tmp_path])
    assert {step["agent"] for step in run.steps} == {""}
    assert [row["path"] for row in receipt["consumed"]] == [str(parent)]
    assert receipt["family_directories"] == []
    assert child.exists()
    # Existing public import behavior remains family-aware.
    assert {step["agent"] for step in tv.load(parent).steps} == {"", "a"}


def test_family_hashes_change_for_child_edit_add_remove_with_parent_unchanged(tmp_path):
    parent, child = make_tree(tmp_path)
    parent_bytes = parent.read_bytes()
    args = {"approved_roots": [tmp_path], "include_family": True}
    run, first = load_source(parent, **args)
    assert {step["agent"] for step in run.steps} == {"", "a"}
    assert {row["path"] for row in first["consumed"]} == {str(parent), str(child)}
    assert str(child.parent) in first["family_directories"]
    child.write_bytes(child.read_bytes().replace(b"Found it", b"Found another detail"))
    _, edited = load_source(parent, **args)
    assert edited["physical_digest"] != first["physical_digest"]
    added = child.with_name("agent-b.jsonl")
    added.write_bytes(child.read_bytes().replace(b'"agentId": "a"', b'"agentId": "b"'))
    _, added_receipt = load_source(parent, **args)
    assert len(added_receipt["consumed"]) == 3
    assert added_receipt["physical_digest"] != edited["physical_digest"]
    added.unlink()
    _, removed = load_source(parent, **args)
    assert removed["physical_digest"] == edited["physical_digest"]
    child.unlink()
    _, empty = load_source(parent, **args)
    assert str(child.parent) in empty["family_directories"]
    assert len(empty["consumed"]) == 1
    assert parent.read_bytes() == parent_bytes


def test_scope_rejects_unapproved_family_root(tmp_path):
    parent, _ = make_tree(tmp_path)
    run, receipt = load_source(parent, approved_roots=[parent], include_family=True)
    assert {step["agent"] for step in run.steps} == {""}
    assert len(receipt["consumed"]) == 1
    outside = tmp_path / "other" / "snapshot.json"
    outside.parent.mkdir()
    portable(outside)
    with pytest.raises(SourceError, match="approved"):
        load_source(outside, approved_roots=[tmp_path / "approved"])


def test_codex_family_and_zip_receipts_hash_only_physical_files(tmp_path):
    source = tmp_path / "root.jsonl"
    shutil.copyfile(FIXTURES / "codex_current/root.jsonl", source)
    child = tmp_path / "root/subagents/agent-child.jsonl"
    child.parent.mkdir(parents=True)
    shutil.copyfile(FIXTURES / "codex_current/root/subagents/agent-child.jsonl", child)
    run, receipt = load_source(source, approved_roots=[tmp_path], include_family=True)
    assert len(run.steps) == 4
    assert {row["sha256"] for row in receipt["consumed"]} == {hashlib.sha256(path.read_bytes()).hexdigest() for path in (source, child)}
    archive = tmp_path / "bundle.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.write(source, "root.jsonl")
        handle.write(child, "root/subagents/agent-child.jsonl")
    zipped, archive_receipt = load_source(archive)
    assert len(zipped.steps) == 4
    assert [row["path"] for row in archive_receipt["consumed"]] == [str(archive)]
    assert archive_receipt["selected"]["sha256"] == hashlib.sha256(archive.read_bytes()).hexdigest()


def test_mutation_or_replacement_during_read_refuses_revision(tmp_path, monkeypatch):
    source = tmp_path / "snapshot.json"
    portable(source, text="Visible work " * 12000)
    original = os.read
    changed = False

    def mutate(descriptor, size):
        nonlocal changed
        data = original(descriptor, size)
        if not changed and data:
            changed = True
            replacement = tmp_path / "replacement.json"
            portable(replacement, text="Different capture")
            replacement.replace(source)
        return data

    monkeypatch.setattr(_fileio.os, "read", mutate)
    with pytest.raises(SourceError) as caught:
        load_source(source)
    assert caught.value.code == "changed_during_read"
    assert caught.value.read_bytes > 0


@pytest.mark.parametrize("ancestor", [False, True])
def test_symlinks_never_read_target_bytes(tmp_path, monkeypatch, ancestor):
    directory = tmp_path / "real"
    directory.mkdir()
    source = directory / "snapshot.json"
    portable(source)
    linked = tmp_path / "linked"
    linked.symlink_to(directory if ancestor else source, target_is_directory=ancestor)
    selected = linked / source.name if ancestor else linked
    with (patch.object(_fileio.os, "read", side_effect=AssertionError("outside bytes")),
          pytest.raises(SourceError) as caught):
        load_source(selected, approved_roots=[tmp_path])
    assert caught.value.code == "scope_unavailable"
    assert caught.value.read_bytes == 0


def test_actual_budget_and_selected_source_cap_precede_allocation(tmp_path, monkeypatch):
    source = tmp_path / "snapshot.json"
    data = portable(source)
    for kwargs in ({"remaining_bytes": len(data) - 1},):
        with (patch.object(_fileio.os, "read", side_effect=AssertionError("oversized bytes")),
              pytest.raises(SourceError) as caught):
            load_source(source, **kwargs)
        assert caught.value.code == "size_limit" and caught.value.read_bytes == 0
    monkeypatch.setattr("agent_trajviz.insight.loaders.MAX_SELECTED_SOURCE_BYTES", len(data) - 1)
    with pytest.raises(SourceError) as caught:
        load_source(source)
    assert caught.value.code == "size_limit"


def test_discovery_counts_bytes_even_for_native_and_unknown_sources(tmp_path):
    source = tmp_path / "snapshot.json"
    data = portable(source)
    sessions = list_source_sessions(source)
    assert sessions == [] and sessions.read_bytes == len(data)
    source.write_text('{"not":"a trajectory"}')
    sessions = list_source_sessions(source)
    assert sessions == [] and sessions.read_bytes == source.stat().st_size


def test_otlp_manifest_and_members_are_approved_and_receipted(tmp_path):
    capture = tmp_path / "capture"
    shutil.copytree(FIXTURES / "otlp", capture)
    choices = list_source_sessions(capture, approved_roots=[capture])
    assert choices and choices.read_bytes > 0
    run, receipt = load_source(capture, approved_roots=[capture], selector=choices[0]["id"], include_family=True)
    assert run.format == "otlp"
    assert {Path(row["path"]).name for row in receipt["consumed"]} == {"manifest.json", "claude_code_traces.jsonl", "claude_code_logs.jsonl"}
    assert receipt["read_bytes"] == sum(row["byte_size"] for row in receipt["consumed"])
    for row in receipt["consumed"]:
        assert row["sha256"] == hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest()


def test_scanner_is_bounded_skips_private_and_excluded_sources(tmp_path):
    source = tmp_path / "session.json"
    portable(source)
    private = tmp_path / "credentials.json"
    private.write_text("never inspect")
    (tmp_path / ".env").write_text("never inspect")
    (tmp_path / "native.db").write_text("never inspect")
    catalog = tmp_path / "catalog.json"
    catalog.write_text("never inspect")
    (tmp_path / "link.json").symlink_to(source)
    nested = tmp_path / "nested"
    nested.mkdir()
    portable(nested / "second.json")
    result = scan_sources(tmp_path, excluded_paths=[catalog])
    assert result["complete"]
    assert {row["relative_source"] for row in result["candidates"]} == {"session.json", "nested/second.json"}
    partial = scan_sources(tmp_path, limits={"candidate_files_per_refresh": 1})
    assert not partial["complete"] and partial["warnings"]
    assert all(row["path"] != str(private) for row in result["candidates"])


def test_unrelated_manifest_does_not_hide_other_trajectories(tmp_path):
    (tmp_path / "manifest.json").write_text('{"unrelated":true}')
    portable(tmp_path / "session.json")
    result = scan_sources(tmp_path)
    assert {row["path"] for row in result["candidates"]} == {str(tmp_path), str(tmp_path / "session.json")}


@pytest.mark.parametrize("filename", [".env", "settings.json", "secrets.json", "native.db"])
def test_forbidden_exact_selections_do_not_read(tmp_path, filename):
    source = tmp_path / filename
    source.write_text("private")
    with (patch.object(_fileio.os, "read", side_effect=AssertionError("private bytes")),
          pytest.raises(SourceError) as caught):
        load_source(source)
    assert caught.value.code == "scope_unavailable"


def test_excluded_catalog_hardlink_is_not_read(tmp_path):
    catalog = tmp_path / "catalog.sqlite"
    catalog.write_bytes(b"Private catalog contents")
    alias = tmp_path / "capture.json"
    alias.hardlink_to(catalog)
    with (patch.object(_fileio.os, "read", side_effect=AssertionError("catalog bytes")),
          pytest.raises(SourceError) as caught):
        load_source(alias, excluded_paths=[catalog])
    assert caught.value.code == "scope_unavailable" and caught.value.read_bytes == 0


def test_receipt_is_relative_to_encompassing_approved_root(tmp_path):
    project = tmp_path / "project"
    parent, _ = make_tree(project / "nested")
    _, first = load_source(parent, approved_roots=[project], include_family=True)
    assert all(row["relative_path"].startswith("nested/") for row in first["consumed"])
    moved = tmp_path / "relocated"
    shutil.copytree(project, moved)
    _, second = load_source(moved / "nested" / parent.name, approved_roots=[moved], include_family=True)
    assert first["physical_digest"] == second["physical_digest"]
    assert {row["path"] for row in first["consumed"]} != {row["path"] for row in second["consumed"]}


def test_native_dsh_family_remains_inside_explicit_project(tmp_path, monkeypatch):
    project = tmp_path / "capture"
    shutil.copytree(FIXTURES / "dsh_native_v4", project)
    source = project / "root/session.v4.jsonl"
    monkeypatch.setenv("TRAJVIZ_DSH_EXPORT_ROOT", str(tmp_path / "not-approved"))
    parent, parent_receipt = load_source(source)
    family, family_receipt = load_source(source, approved_roots=[project], include_family=True)
    assert len(family.steps) > len(parent.steps)
    assert len(parent_receipt["consumed"]) == 1
    assert {row["relative_path"] for row in family_receipt["consumed"]} == {
        "root/session.v4.jsonl", "reviewer-a/session.v4.jsonl", "reviewer-b/session.v4.jsonl"}
    assert str(project) in family_receipt["family_directories"]


def test_appearing_family_child_during_import_refuses_partial_snapshot(tmp_path, monkeypatch):
    parent, child = make_tree(tmp_path)
    child.unlink()
    original_verify = _fileio.SourceReadScope.verify
    changed = False

    def add_child(scope):
        nonlocal changed
        if not changed:
            changed = True
            child.write_text("{}\n")
        return original_verify(scope)

    monkeypatch.setattr(_fileio.SourceReadScope, "verify", add_child)
    with pytest.raises(SourceError) as caught:
        load_source(parent, approved_roots=[tmp_path], include_family=True)
    assert caught.value.code == "changed_during_read"


def test_source_snapshot_read_requests_stay_small(tmp_path, monkeypatch):
    source = tmp_path / "snapshot.json"
    data = portable(source, text="Visible work " * 12000)
    original = os.read
    requests = []

    def bounded(descriptor, size):
        requests.append(size)
        return original(descriptor, size)

    monkeypatch.setattr(_fileio.os, "read", bounded)
    _, receipt = load_source(source)
    assert requests and max(requests) <= 64 * 1024
    assert receipt["read_bytes"] == len(data)


def test_tiny_family_sources_cannot_exhaust_descriptors(tmp_path, monkeypatch):
    parent, _ = make_tree(tmp_path)
    monkeypatch.setattr(_fileio, "MAX_RECEIPT_FILES", 1)
    with pytest.raises(SourceError) as caught:
        load_source(parent, approved_roots=[tmp_path], include_family=True)
    assert caught.value.code == "size_limit"
    assert caught.value.read_bytes == parent.stat().st_size


def test_directory_queue_and_entry_work_are_globally_bounded(tmp_path):
    for number in range(10):
        (tmp_path / f"directory-{number}").mkdir()
    result = scan_sources(tmp_path, limits={"candidate_files_per_refresh": 20,
                                           "visited_directories_per_refresh": 2})
    assert not result["complete"]
    assert result["counts"]["directories"] <= 2
    assert len(result["dependency_directories"]) <= 2


def test_unchanged_receipt_hashes_current_bytes_without_parser_or_analysis(tmp_path):
    parent, child = make_tree(tmp_path)
    args = {"approved_roots": [tmp_path], "include_family": True}
    _, receipt = load_source(parent, **args)
    with (patch("agent_trajviz.api._load", side_effect=AssertionError("unchanged import parsed")),
          patch.object(tv.Trajectory, "_analysis", property(lambda self: pytest.fail("analysis")))):
        unchanged, read_bytes = verify_source_receipt(parent, receipt, **args)
    assert unchanged
    assert read_bytes == parent.stat().st_size + child.stat().st_size
    child.write_bytes(child.read_bytes().replace(b"Found it", b"Changed!"))  # Same byte count.
    unchanged, read_bytes = verify_source_receipt(parent, receipt, **args)
    assert not unchanged and read_bytes > 0


def test_receipt_membership_detects_new_and_deleted_children_without_parsing(tmp_path):
    parent, child = make_tree(tmp_path)
    args = {"approved_roots": [tmp_path], "include_family": True}
    _, receipt = load_source(parent, **args)
    extra = child.with_name("agent-extra.jsonl")
    extra.write_bytes(child.read_bytes())
    assert verify_source_receipt(parent, receipt, **args) == (False, 0)
    extra.unlink()
    assert verify_source_receipt(parent, receipt, **args)[0]
    child.unlink()
    assert verify_source_receipt(parent, receipt, **args) == (False, 0)


def test_missing_family_directory_creation_invalidates_unchanged_receipt(tmp_path):
    parent, child = make_tree(tmp_path)
    shutil.rmtree(child.parent)
    args = {"approved_roots": [tmp_path], "include_family": True}
    _, receipt = load_source(parent, **args)
    assert any(row["sha256"] is None for row in receipt["family_state"])
    child.parent.mkdir()
    child.write_text("{}\n")
    assert verify_source_receipt(parent, receipt, **args) == (False, 0)


def test_fast_receipt_never_authorizes_origin_or_outside_paths(tmp_path):
    source = tmp_path / "snapshot.json"
    portable(source)
    _, receipt = load_source(source)
    receipt["consumed"][0]["path"] = str(tmp_path / "unapproved.json")
    with patch.object(_fileio.os, "read", side_effect=AssertionError("outside bytes")):
        assert verify_source_receipt(source, receipt) == (False, 0)


def test_receipt_hashing_budget_failure_accounts_actual_bytes(tmp_path):
    parent, child = make_tree(tmp_path)
    args = {"approved_roots": [tmp_path], "include_family": True}
    _, receipt = load_source(parent, **args)
    with pytest.raises(SourceError) as caught:
        verify_source_receipt(parent, receipt, remaining_bytes=parent.stat().st_size, **args)
    assert caught.value.code == "size_limit"
    assert 0 < caught.value.read_bytes <= parent.stat().st_size


def test_scanner_reports_present_refused_paths_separately_from_absence(tmp_path):
    actual = tmp_path / "actual.json"
    portable(actual)
    link = tmp_path / "link.json"
    link.symlink_to(actual)
    result = scan_sources(tmp_path)
    assert result["complete"]
    assert {"path": str(link), "code": "scope_unavailable", "directory": True} in result["unavailable_paths"]


def test_later_directory_change_cannot_authorize_missing_state(tmp_path, monkeypatch):
    from agent_trajviz.library import _scan

    nested = tmp_path / "nested"
    nested.mkdir()
    original = _scan.source_directory_entries

    def changed_during_later_directory(path, **kwargs):
        entries = original(path, **kwargs)
        if Path(path) == nested:
            portable(tmp_path / "restored-after-root-scan.json")
        return entries

    monkeypatch.setattr(_scan, "source_directory_entries", changed_during_later_directory)
    result = scan_sources(tmp_path)
    assert not result["complete"]
    assert any("changed during scanning" in warning for warning in result["warnings"])


@pytest.mark.parametrize("filename", ["session-secret-handling.json", "api_key_refactor_session.json",
                                      "credentials_cleanup_session.json", "auth-flow-session.jsonl"])
def test_native_session_task_keywords_are_valid_artifact_names(tmp_path, filename):
    fixture = FIXTURES / "claude_current/session-current.jsonl"
    source = tmp_path / filename
    events = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines() if line.strip()]
    source.write_text(json.dumps(events) if source.suffix == ".json" else fixture.read_text(encoding="utf-8"), encoding="utf-8")
    run, receipt = load_source(source)
    assert run.format == "claude_code" and run.steps
    assert receipt["selected"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert verify_source_receipt(source, receipt)[0]
    assert [row["path"] for row in scan_sources(tmp_path)["candidates"]] == [str(source)]


@pytest.mark.parametrize("filename", [".env", ".env.production.json", "credentials.json", "credentials.local.json",
                                      "credentials_backup.json", "auth.json", "auth-profiles.json", "settings.json",
                                      "settings.local.json", "config.json", "secrets.json", "api_key.json", "api-key.json",
                                      "api_keys.prod.json", "tokens.json", "id_ed25519", "private.pem"])
def test_actual_private_filenames_are_blocked_before_read(tmp_path, filename):
    source = tmp_path / filename
    source.write_bytes(b"Controlled private fixture, never read")
    with (patch.object(_fileio.os, "read", side_effect=AssertionError("private bytes")),
          pytest.raises(SourceError) as caught):
        load_source(source)
    assert caught.value.code == "scope_unavailable" and caught.value.read_bytes == 0
    assert scan_sources(tmp_path)["candidates"] == []
