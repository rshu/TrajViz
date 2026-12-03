"""Import provenance refers to exact consumed bytes and never opens saved paths."""

from __future__ import annotations

import builtins
import copy
import hashlib
import json
import shutil
import zipfile
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import loaders
from agent_trajviz.insight.formats import codex_files
from agent_trajviz.insight.import_report import build_import_report, validate_import_report
from test_dsh_source_identity import _dsh_events
from test_claude_native import make_tree

FIXTURES = Path(__file__).parent / "fixtures"
CODEX = FIXTURES / "codex_current"


def _jsonl(rows):
    return ("\n".join(json.dumps(row) for row in rows) + "\n").encode()


def _codex_rows(name="root.jsonl"):
    return [json.loads(line) for line in (CODEX / name).read_text().splitlines()]


def _archive(path, members):
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)
    return path


def _members(run):
    return {member["name"]: member for member in run.import_report["members"]}


def test_manifest_remains_bound_to_parsed_buffer_when_file_changes(tmp_path, monkeypatch):
    path = tmp_path / "run.json"
    original = (FIXTURES / "codearts_minimal.json").read_bytes()
    path.write_bytes(original)
    apply = loaders._apply_format

    def replace_after_parse(*args, **kwargs):
        result = apply(*args, **kwargs)
        path.write_text('{"different":"bytes"}')
        return result

    monkeypatch.setattr(loaders, "_apply_format", replace_after_parse)
    run = tv.load(path)
    path.unlink()

    def no_reads(*_args, **_kwargs):
        raise AssertionError("saved import provenance must not read source paths")

    monkeypatch.setattr(builtins, "open", no_reads)
    report = run.import_report
    [member] = report["members"]
    assert member["sha256"] == run.sha256 == hashlib.sha256(original).hexdigest()
    assert member["byte_size"] == len(original)
    assert member["records"] == report["record_counts"]["read"] == 1
    assert report["record_counts"]["normalized"] == len(run.steps)
    assert report["record_counts"]["skipped"] is None
    assert report["capture_complete"] is report["mapping_complete"] is None
    assert tv.Trajectory.from_dict(run.to_dict()).import_report == report
    assert run.view("import_report").data == report


def test_native_codex_family_manifest_is_portable_and_counts_source_records(tmp_path):
    first = tmp_path / "first"
    second = tmp_path / "relocated"
    shutil.copytree(CODEX, first)
    shutil.copytree(CODEX, second)
    run = tv.load(first / "root.jsonl")
    report = run.import_report
    assert report == tv.load(second / "root.jsonl").import_report
    members = _members(run)
    assert set(members) == {"root.jsonl", "root/subagents/agent-child.jsonl"}
    assert report["record_counts"] == {"read": 25, "normalized": 4, "skipped": None}
    assert run.metrics["tokens"]["total"] == 22  # copied 13-token child history is not charged again
    assert members["root.jsonl"]["session_id"] == "root"
    assert members["root/subagents/agent-child.jsonl"]["parent_id"] == "root"
    for name, member in members.items():
        data = (first / name).read_bytes()
        assert member["sha256"] == hashlib.sha256(data).hexdigest()
        assert member["byte_size"] == len(data)
    assert report["source"]["sha256"] == run.sha256
    assert report["source"]["sha256"] != members["root.jsonl"]["sha256"]


def test_loading_one_native_child_retains_parent_reference_without_loading_parent(tmp_path):
    source = tmp_path / "agent-child.jsonl"
    source.write_bytes((CODEX / "root/subagents/agent-child.jsonl").read_bytes())
    run = tv.load(source)
    [member] = run.import_report["members"]
    assert member["session_id"] == "child" and member["parent_id"] == "root"
    assert member["role"] == "parent"  # selected artifact, though its recorded session is a child
    assert run.metrics["tokens"]["total"] == 9


def test_dsh_children_with_the_same_basename_keep_distinct_source_members(tmp_path):
    root, child = _dsh_events("First child")
    source = tmp_path / "session.jsonl"
    source.write_bytes(_jsonl(root))
    for identity in ("child-1", "child-2"):
        events = copy.deepcopy(child)
        events[0]["id"] = identity
        path = tmp_path / "subagents" / identity / "session.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(_jsonl(events))
    run = tv.load(source)
    members = _members(run)
    assert set(members) == {"session.jsonl", "subagents/child-1/session.jsonl", "subagents/child-2/session.jsonl"}
    assert len({entry["id"] for entry in members.values()}) == 3
    assert {entry["session_id"] for entry in members.values() if entry["role"] == "child"} == {"child-1", "child-2"}
    assert run.metrics["tokens"]["total"] == 39


_NESTED_DSH = {"subagents/c1/session.jsonl", "subagents/c1/subagents/g/session.jsonl",
               "subagents/c2/session.jsonl", "subagents/c2/subagents/g/session.jsonl"}


def _dsh_nested_family(export):
    """A DSH export whose two children each delegated to a grandchild with the same id."""
    root, child = _dsh_events("Nested child")
    export.mkdir(parents=True)
    (export / "session.jsonl").write_bytes(_jsonl(root))
    for identity in ("c1", "c2"):
        events, grand = copy.deepcopy(child), copy.deepcopy(child)
        events[0]["id"] = identity
        grand[0].update(id="g", parentSession=identity)
        for name, rows in ((f"subagents/{identity}/session.jsonl", events),
                           (f"subagents/{identity}/subagents/g/session.jsonl", grand)):
            (export / name).parent.mkdir(parents=True)
            (export / name).write_bytes(_jsonl(rows))
    return root


def _assert_unique_exportable(run):
    report = run.import_report
    assert len({member["id"] for member in report["members"]}) == len(report["members"])
    assert run.to_dict()["import_report"] == report


@pytest.mark.parametrize("cwd,relative", [("tree", "session.jsonl"), (".", "tree/session.jsonl"), (".", "tree")])
def test_dsh_relative_load_keeps_nested_member_names(tmp_path, monkeypatch, cwd, relative):
    _dsh_nested_family(tmp_path / "tree")
    expected = tv.load(tmp_path / "tree" / "session.jsonl").import_report
    monkeypatch.chdir(tmp_path / cwd)
    run = tv.load(relative)
    assert set(_members(run)) == {"session.jsonl", *_NESTED_DSH}
    assert run.import_report == expected
    _assert_unique_exportable(run)


@pytest.mark.parametrize("relative", [False, True])
def test_dsh_export_root_children_have_unique_member_names(tmp_path, monkeypatch, relative):
    root = _dsh_nested_family(tmp_path / "exports" / "dsh-session-session-parent")
    upload = tmp_path / "upload" / "session.jsonl"
    upload.parent.mkdir()
    upload.write_bytes(_jsonl(root))  # an isolated copy, as a dashboard upload is
    monkeypatch.setenv("TRAJVIZ_DSH_EXPORT_ROOT", str(tmp_path / "exports"))
    expected = tv.load(upload).import_report
    if relative:
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRAJVIZ_DSH_EXPORT_ROOT", "exports")
    run = tv.load("upload/session.jsonl" if relative else upload)
    assert set(_members(run)) == {"session.jsonl", *(f"dsh-session-session-parent/{name}" for name in _NESTED_DSH)}
    assert run.import_report == expected
    _assert_unique_exportable(run)


def test_claude_archive_members_retain_exact_parent_child_and_skipped_hashes(tmp_path):
    parent, child = make_tree(tmp_path / "native")
    unrelated = [{"type": "user", "sessionId": "other", "message": {"role": "user", "content": "unrelated"}}]
    source = _archive(tmp_path / "claude.zip", {
        "session-1.jsonl": parent.read_bytes(),
        "session-1/subagents/agent-a.jsonl": child.read_bytes(),
        "agent-unrelated.jsonl": _jsonl(unrelated),
    })
    run = tv.load(source)
    members = _members(run)
    assert run.metrics["tokens"]["total"] == 148
    assert members["session-1.jsonl"]["sha256"] == hashlib.sha256(parent.read_bytes()).hexdigest()
    assert members["session-1/subagents/agent-a.jsonl"]["sha256"] == hashlib.sha256(child.read_bytes()).hexdigest()
    assert members["agent-unrelated.jsonl"]["status"] == "skipped"
    assert members["agent-unrelated.jsonl"]["reason"] == "unrelated_session"
    assert run.import_report["record_counts"]["read"] == 9


@pytest.mark.parametrize("archived", [False, True])
def test_saved_telemetry_manifest_is_exact_and_never_hashes_reencoded_content(tmp_path, archived):
    fixture = FIXTURES / "otlp"
    names = ("manifest.json", "claude_code_traces.jsonl", "claude_code_logs.jsonl")
    if archived:
        source = _archive(tmp_path / "telemetry.zip", {f"capture/{name}": (fixture / name).read_bytes() for name in names})
    else:
        source = tmp_path / "capture"
        source.mkdir()
        for name in names:
            (source / name).write_bytes((fixture / name).read_bytes())
    run = tv.load(source)
    members = _members(run)
    prefix = "capture/" if archived else ""
    assert set(members) == {prefix + name for name in names}
    for name in names:
        data = (fixture / name).read_bytes()
        member = members[prefix + name]
        assert member["sha256"] == hashlib.sha256(data).hexdigest()
        assert member["byte_size"] == len(data)
    expected = 1 + sum(len([line for line in (fixture / name).read_bytes().splitlines() if line.strip()])
                       for name in names[1:])
    assert run.import_report["record_counts"]["read"] == expected
    assert run.import_report["adapter"] == {"id": "otlp", "version": "1", "api_version": 1, "dialect": "claude_code"}
    assert tv.Trajectory.from_dict(run.to_dict()).import_report == run.import_report


def test_dsh_zip_manifest_marks_unrelated_members_and_never_loads_siblings(tmp_path):
    root, child = _dsh_events("Included child")
    unrelated = copy.deepcopy(child)
    unrelated[0].update(id="other", parentSession="different-root")
    source = _archive(tmp_path / "family.zip", {
        "session.jsonl": _jsonl(root),
        "subagents/child-1/session.jsonl": _jsonl(child),
        "subagents/other/session.jsonl": _jsonl(unrelated),
    })
    run = tv.load(source)
    members = _members(run)
    assert run.metrics["tokens"]["total"] == 26
    assert members["subagents/other/session.jsonl"]["status"] == "skipped"
    assert members["subagents/other/session.jsonl"]["reason"] == "not_merged_by_adapter"
    assert members["subagents/child-1/session.jsonl"]["sha256"] == hashlib.sha256(_jsonl(child)).hexdigest()
    assert all("_child_position" not in member for member in members.values())
    assert run.import_report["record_counts"]["read"] == 6


def test_codex_zip_preserves_native_children_and_inherited_usage(tmp_path, monkeypatch):
    root = (CODEX / "root.jsonl").read_bytes()
    child = (CODEX / "root/subagents/agent-child.jsonl").read_bytes()
    path = _archive(tmp_path / "capture.zip", {
        "session.jsonl": root, "session/subagents/agent-child.jsonl": child,
        "unrelated.jsonl": b'not-json\xff',
    })

    def external_discovery(*_args, **_kwargs):
        pytest.fail("an explicit archive must not discover filesystem rollouts")

    monkeypatch.setattr(codex_files, "discover_codex_children", external_discovery)
    run = tv.load(path)
    assert run.format == "codex" and len(run.steps) == 4
    assert run.metrics["tokens"]["total"] == 22
    members = _members(run)
    assert members["session/subagents/agent-child.jsonl"]["sha256"] == hashlib.sha256(child).hexdigest()
    assert members["unrelated.jsonl"]["status"] == "skipped"
    assert run.import_report["record_counts"] == {"read": 25, "normalized": 4, "skipped": None}
    assert run.raw["_input_files"] == [str(path.resolve())]
    assert tv.Trajectory.from_dict(run.to_dict(include_raw=True)).import_report == run.import_report


def test_codex_zip_directory_child_layout_and_nested_lineage(tmp_path):
    root = _codex_rows()
    child = _codex_rows("root/subagents/agent-child.jsonl")
    grand = copy.deepcopy(child)
    grand[0]["payload"].update(id="grand", parent_thread_id="child", agent_path="/root/review/nested")
    grand[0]["payload"]["source"]["subagent"]["thread_spawn"]["parent_thread_id"] = "child"
    grand[0]["payload"]["source"]["subagent"]["thread_spawn"]["depth"] = 2
    source = _archive(tmp_path / "nested.zip", {
        "session.jsonl": _jsonl(root),
        "subagents/child/session.jsonl": _jsonl(child),
        "subagents/child/subagents/grand/session.jsonl": _jsonl(grand),
    })
    run = tv.load(source)
    assert run.metrics["tokens"]["total"] == 31
    members = _members(run)
    assert members["subagents/child/subagents/grand/session.jsonl"]["parent_id"] == "child"
    assert any(step.get("session_id") == "grand" and step.get("session_depth") == 2 for step in run.steps)


@pytest.mark.parametrize("archived", [False, True])
def test_root_identity_collision_is_retained_as_skipped(tmp_path, archived):
    child = _codex_rows("root/subagents/agent-child.jsonl")
    child[0]["payload"]["id"] = "root"
    if archived:
        source = _archive(tmp_path / "collision.zip", {
            "session.jsonl": (CODEX / "root.jsonl").read_bytes(),
            "session/subagents/agent-root.jsonl": _jsonl(child),
        })
    else:
        source = tmp_path / "root.jsonl"
        source.write_bytes((CODEX / "root.jsonl").read_bytes())
        path = tmp_path / "root/subagents/agent-root.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(_jsonl(child))
    run = tv.load(source)
    children = [member for member in run.import_report["members"] if member["role"] == "child"]
    assert len(children) == 1
    assert children[0]["status"] == "skipped" and children[0]["reason"] == "root_identity_collision"
    assert run.metrics["tokens"]["total"] == 13
    assert any("collides" in warning for warning in run.warnings)


def test_codex_zip_duplicate_child_identity_excludes_both_copies(tmp_path):
    child = (CODEX / "root/subagents/agent-child.jsonl").read_bytes()
    source = _archive(tmp_path / "duplicates.zip", {
        "session.jsonl": (CODEX / "root.jsonl").read_bytes(),
        "session/subagents/agent-child.jsonl": child,
        "session/subagents/nested/agent-child.jsonl": child,
    })
    run = tv.load(source)
    children = [member for member in run.import_report["members"] if member["role"] == "child"]
    assert len(children) == 2 and all(member["status"] == "skipped" for member in children)
    assert {member["reason"] for member in children} == {"ambiguous_child_identity"}
    assert run.metrics["tokens"]["total"] == 13


@pytest.mark.parametrize("valid_header", [False, True])
def test_even_codex_zip_fallback_cannot_discover_external_children(tmp_path, monkeypatch, valid_header):
    rows = _codex_rows()
    if not valid_header:
        rows = [row for row in rows if row["type"] != "session_meta"]
    source = _archive(tmp_path / "capture.zip", {"session.jsonl": _jsonl(rows)})
    external = tmp_path / "capture/subagents/agent-child.jsonl"
    external.parent.mkdir(parents=True)
    external.write_bytes((CODEX / "root/subagents/agent-child.jsonl").read_bytes())

    def external_discovery(*_args, **_kwargs):
        pytest.fail("archive fallback attempted filesystem discovery")

    monkeypatch.setattr(codex_files, "discover_codex_children", external_discovery)
    run = tv.load(source, format="codex")
    assert run.metrics["tokens"]["total"] == 13
    assert not any(step.get("is_sub_agent") for step in run.steps)


def test_manifest_namespace_from_native_input_never_becomes_authoritative(tmp_path):
    document = json.loads((FIXTURES / "codearts_minimal.json").read_text())
    forged = {"schema_version": 1, "source": {"path": "/unrelated/private.jsonl"}}
    for key in ("_import_manifest", "_saved_import_report", "_adapter_declarations", "_import_members"):
        document[key] = copy.deepcopy(forged)
    source = tmp_path / "forged.json"
    source.write_text(json.dumps(document))
    run = tv.load(source)
    assert [member["name"] for member in run.import_report["members"]] == ["forged.json"]
    assert run.import_report["declarations"]["basis"] == "unspecified"
    assert "/unrelated/private.jsonl" not in json.dumps(run.import_report)


@pytest.mark.parametrize("change", [
    lambda report: report.update(schema_version=True),
    lambda report: report["source"].update(container=[]),
    lambda report: report["adapter"].update(api_version=2),
    lambda report: report["members"][0].update(sha256="not-a-digest"),
    lambda report: report["members"][0].update(records=True),
    lambda report: report["members"][0].update(role={}),
    lambda report: report.update(capture_complete=True),
    lambda report: report.update(mapping_complete=True),
    lambda report: report["declarations"].update(basis=[]),
    lambda report: report["declarations"]["provenance"].update(value=float("nan")),
    lambda report: report["record_counts"].update(normalized=-1),
])
def test_malformed_saved_manifests_fail_structurally_without_io(change, monkeypatch):
    report = tv.load(FIXTURES / "codearts_minimal.json").import_report
    change(report)

    def no_reads(*_args, **_kwargs):
        pytest.fail("manifest validation tried to read a path")

    monkeypatch.setattr(builtins, "open", no_reads)
    with pytest.raises(ValueError):
        validate_import_report(report)


def test_unknown_same_version_extensions_are_preserved_inertly():
    report = tv.load(FIXTURES / "codearts_minimal.json").import_report
    report["future_extension"] = {"referenced_path": "/not-to-be-opened", "value": 0}
    copied = validate_import_report(report)
    assert copied == report and copied is not report
    copied["future_extension"]["value"] = 1
    assert report["future_extension"]["value"] == 0


@pytest.mark.parametrize("kind", ["metadata", "provenance"])
def test_restored_declaration_limits_match_live_plugin_limits(kind):
    report = tv.load(FIXTURES / "codearts_minimal.json").import_report
    report["declarations"][kind]["value"] = "x" * (1024 * 1024)
    with pytest.raises(ValueError, match="byte|size"):
        validate_import_report(report)
    report["declarations"][kind] = {"values": [0] * 10_001}
    with pytest.raises(ValueError, match="node|items"):
        validate_import_report(report)


def test_saved_manifest_and_unknown_extensions_are_bounded_as_one_document():
    report = tv.load(FIXTURES / "codearts_minimal.json").import_report
    report["future_extension"] = "x" * (8 * 1024 * 1024)
    with pytest.raises(ValueError, match="byte|size"):
        validate_import_report(report)
    report.pop("future_extension")
    report["future_extension"] = [None] * 100_001
    with pytest.raises(ValueError, match="node|items"):
        validate_import_report(report)
    report["future_extension"] = report
    with pytest.raises(ValueError, match="cycle"):
        validate_import_report(report)


def test_saved_normalized_count_tracks_current_subset_without_mutating_origin():
    run = tv.load(FIXTURES / "codearts_minimal.json")
    restored = tv.Trajectory.from_dict(run.to_dict())
    assert len(restored.steps) > 1
    subset = replace(restored, steps=restored.steps[:1])
    report = subset.import_report
    assert report["record_counts"]["normalized"] == 1
    assert restored.import_report["record_counts"]["normalized"] == len(restored.steps)
    assert len([warning for warning in report["warnings"] if "at origin" in warning]) == 1
    assert subset.import_report == report
    assert tv.Trajectory.from_dict(subset.to_dict()).import_report == report


def test_positive_stale_normalized_count_is_reported_as_current_snapshot():
    document = tv.load(FIXTURES / "codearts_minimal.json").to_dict()
    document["import_report"]["record_counts"]["normalized"] = 999
    restored = tv.Trajectory.from_dict(document)
    report = restored.import_report
    assert report["record_counts"]["normalized"] == len(restored.steps)
    assert any("999 normalized steps at origin" in warning for warning in report["warnings"])


def test_saved_count_correction_cannot_emit_a_report_over_the_size_limit():
    report = tv.load(FIXTURES / "codearts_minimal.json").import_report
    report["future_extension"] = ""
    remaining = 8 * 1024 * 1024 - len(json.dumps(report, ensure_ascii=True))
    report["future_extension"] = "x" * remaining
    validate_import_report(report)  # the origin report fits exactly
    subset = SimpleNamespace(raw={"_saved_import_report": report}, steps=[])
    with pytest.raises(ValueError, match="byte"):
        build_import_report(subset)
