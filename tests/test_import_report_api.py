"""Portable import provenance remains data and preserves original source facts."""

from __future__ import annotations

import builtins
import copy
import hashlib
import json
from pathlib import Path

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz import plugins

FIXTURES = Path(__file__).parent / "fixtures"
NATIVE = ["codeagent_minimal.json", "codearts_minimal.json", "cursor_minimal.json", "icode_minimal.json",
          "claude_current/session-current.jsonl", "codex_current/root.jsonl", "otlp/manifest.json"]


@pytest.fixture
def isolated_format_registry():
    saved = dict(plugins._CUSTOM), dict(plugins._LABELS)
    yield
    for current, previous in zip((plugins._CUSTOM, plugins._LABELS), saved, strict=True):
        current.clear()
        current.update(previous)


@pytest.mark.parametrize("filename", NATIVE)
def test_native_load_exposes_the_exact_consumed_source_and_a_valid_public_view(filename):
    path = FIXTURES / filename
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    run = tv.load(path)
    report = run.import_report
    assert report["source"]["format"] == run.format
    assert report["source"]["sha256"] == run.sha256
    assert report["adapter"]["api_version"] == tv.ADAPTER_API_VERSION
    assert report["adapter"]["version"] == "1"
    assert any(member["sha256"] == digest for member in report["members"])
    assert report["record_counts"]["normalized"] == len(run.steps)
    assert report["record_counts"]["skipped"] is None
    assert report["capture_complete"] is report["mapping_complete"] is None
    view = run.view("import_report")
    assert view.data == report
    assert view.availability["basis"] == "loaded_import_provenance"
    jsonschema.validate(view.to_dict(), tv.view_schema("import_report"))


def test_programmatic_and_old_exports_do_not_invent_source_member_facts():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect this"}],
                                   format="codex", source="/missing/native.jsonl", sha256="a" * 64)
    report = run.import_report
    assert report["adapter"]["version"] is None
    assert report["members"] == []
    assert report["source"]["container"] == "memory"
    assert report["record_counts"] == {"read": None, "normalized": 1, "skipped": None}
    old = run.to_dict()
    del old["import_report"]
    assert tv.Trajectory.from_dict(old).import_report == report


@pytest.mark.parametrize("direct", [False, True])
def test_unnamed_programmatic_format_still_exports(direct):
    run = tv.Trajectory.from_steps([{"role": "user", "text": "hi"}], format="")
    if direct:
        run = tv.Trajectory(format="", steps=run.steps)
    document = run.to_dict()
    report = document["import_report"]
    # The report names the documented from_steps default instead of an empty id.
    assert report["adapter"]["id"] == report["source"]["format"] == "custom"
    assert run.import_report == report
    assert len(run.views()) == len(tv.VIEW_CATALOG)
    view = run.view("import_report")
    assert view.data == report
    jsonschema.validate(view.to_dict(), tv.view_schema("import_report"))
    with pytest.raises(ValueError, match="no format"):
        tv.Trajectory.from_dict(document)  # still not restorable, as before import reports


def test_legacy_canonical_alias_also_migrates_the_new_report():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}], format="ccsession")
    restored = tv.Trajectory.from_dict(run.to_dict())
    assert restored.format == "claude_code"
    assert restored.import_report["source"]["format"] == "claude_code"
    assert restored.import_report["adapter"]["id"] == "claude_code"
    assert tv.Trajectory.from_dict(restored.to_dict()).import_report == restored.import_report


def test_native_input_cannot_supply_loader_owned_import_provenance(tmp_path):
    payload = json.loads((FIXTURES / "codearts_minimal.json").read_text())
    payload.update({
        "_saved_import_report": {"members": [{"name": "/private/never-read"}]},
        "_import_manifest": {"members": [{"name": "forged-member"}], "read_count": 999999},
        "_adapter_declarations": {"provenance": {"unsupported_fields": ["forged-field"]}},
        "_import_members": [{"name": "forged-member"}],
    })
    source = tmp_path / "native.json"
    source.write_text(json.dumps(payload), encoding="utf-8")
    run = tv.load(source)
    report = run.import_report
    assert report["declarations"]["basis"] == "unspecified"
    assert report["unsupported_fields"] == []
    assert [member["name"] for member in report["members"]] == [source.name]
    assert report["record_counts"]["read"] == 1


def test_restored_report_and_all_views_do_not_reopen_source_paths(tmp_path, monkeypatch):
    source = tmp_path / "native.json"
    source.write_bytes((FIXTURES / "codearts_minimal.json").read_bytes())
    run = tv.load(source)
    before = run.to_dict(include_raw=True)
    views = {key: value.to_dict() for key, value in run.views().items()}
    source.unlink()
    original_open = builtins.open

    def refuse_source(file, *args, **kwargs):
        if str(file) == str(source):
            raise AssertionError("Portable inspection must not reopen original source paths")
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(builtins, "open", refuse_source)
    restored = tv.Trajectory.from_dict(before)
    assert restored.import_report == run.import_report
    assert restored.to_dict(include_raw=True) == before
    assert {key: value.to_dict() for key, value in restored.views().items()} == views


@pytest.mark.parametrize("path,value", [
    (("schema_version",), 2), (("schema_version",), True),
    (("source", "format"), "other-format"), (("capture_complete",), True),
    (("record_counts", "normalized"), -1), (("record_counts", "skipped"), False),
    (("adapter", "api_version"), True), (("declarations", "metadata"), []),
    (("members_omitted",), {"included": -1, "skipped": 0}), (("members_omitted",), []),
    (("members_omitted",), {"included": True, "skipped": 0}), (("members_omitted",), {"skipped": 0}),
])
def test_invalid_portable_reports_fail_explicitly(path, value):
    document = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}]).to_dict()
    node = document["import_report"]
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = value
    with pytest.raises(ValueError, match="import report"):
        tv.Trajectory.from_dict(document)


def test_unknown_same_version_report_extensions_remain_inert_and_copied():
    document = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}]).to_dict()
    document["import_report"]["future_extension"] = {"source_path": "https://invalid.example/private.json", "values": [1]}
    restored = tv.Trajectory.from_dict(document)
    original = copy.deepcopy(restored.import_report)
    report = restored.import_report
    report["future_extension"]["values"].append(2)
    assert restored.import_report == original
    assert restored.to_dict()["import_report"] == document["import_report"]


def _fill_report_byte_budget(report):
    report["future_extension"] = ""
    size = len(json.dumps(report, ensure_ascii=True))
    report["future_extension"] = "x" * (8 * 1024 * 1024 - size)


@pytest.mark.parametrize("legacy_alias", [False, True])
def test_report_changes_must_fit_budget_at_acceptance(legacy_alias):
    from agent_trajviz.insight.import_report import validate_import_report

    document = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}],
                                       format="ccsession" if legacy_alias else "custom").to_dict()
    report = document["import_report"]
    if not legacy_alias:
        report["record_counts"]["normalized"] = 999
    _fill_report_byte_budget(report)
    validate_import_report(report)  # The saved report itself fits exactly.
    with pytest.raises(ValueError, match="import report.*encoded JSON bytes"):
        tv.Trajectory.from_dict(document)


def test_report_at_budget_without_migration_survives_its_own_export():
    document = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}]).to_dict()
    _fill_report_byte_budget(document["import_report"])
    restored = tv.Trajectory.from_dict(document)
    assert tv.Trajectory.from_dict(restored.to_dict()).import_report == restored.import_report


def test_saved_normalized_count_cannot_misdescribe_the_current_rows():
    document = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}]).to_dict()
    document["import_report"]["record_counts"]["normalized"] = 100_000
    restored = tv.Trajectory.from_dict(document)
    report = restored.import_report
    assert report["record_counts"]["normalized"] == 1
    assert any("100000 normalized steps at origin" in warning for warning in report["warnings"])
    assert tv.Trajectory.from_dict(restored.to_dict()).import_report == report


@pytest.mark.parametrize("generated", [False, True])
@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize("autodetect", [False, True])
def test_mutating_parser_retains_original_source_counts_and_hash(
    tmp_path, isolated_format_registry, generated, rich, autodetect,
):
    source = tmp_path / "plugin.jsonl"
    contents = b'{"agent":"mutable-source","message":"one"}\n{"agent":"mutable-source","message":"two"}\n'
    source.write_bytes(contents)
    consumed = []

    def parse(payload):
        def mutate():
            consumed.append(len(payload))
            payload.clear()
            # A parser may change the file too; neither count nor digest may
            # come from a second read after it has consumed the input.
            source.write_text('{"different":"bytes"}', encoding="utf-8")
            return {"role": "user", "text_preview": "Inspect the recorded task"}

        def rows():
            yield mutate()

        steps = rows() if generated else [mutate()]
        return tv.ParseResult(steps) if rich else steps

    tv.register_format(tv.Format(
        "mutable-source", "Mutable source", parse,
        lambda payload: isinstance(payload, list) and payload[0].get("agent") == "mutable-source",
    ))
    run = tv.load(source, **({} if autodetect else {"format": "mutable-source"}))
    source.unlink()
    report = run.import_report
    [member] = report["members"]
    assert consumed == [2]
    assert report["record_counts"] == {"read": 2, "normalized": 1, "skipped": None}
    assert member["records"] == 2
    assert member["sha256"] == report["source"]["sha256"] == run.sha256 == hashlib.sha256(contents).hexdigest()
    assert tv.Trajectory.from_dict(run.to_dict()).import_report == report


def test_source_count_precedes_the_autodetector_callback(tmp_path, isolated_format_registry):
    source = tmp_path / "plugin.jsonl"
    contents = b'{"agent":"mutable-detect"}\n{"agent":"mutable-detect"}\n'
    source.write_bytes(contents)

    def detect(payload):
        if not isinstance(payload, list) or len(payload) != 2:
            return False
        payload.clear()
        return True

    tv.register_format(tv.Format(
        "mutable-detect", "Mutable detector", lambda payload: [{"role": "user", "text_preview": "Inspect"}], detect,
    ))
    run = tv.load(source)
    report = run.import_report
    assert report["record_counts"]["read"] == report["members"][0]["records"] == 2
    assert report["source"]["sha256"] == hashlib.sha256(contents).hexdigest()
