"""Versioned plugin imports retain origin reports without trusting declarations."""

from __future__ import annotations

import builtins
import copy
import hashlib
import io
import json
import os
from pathlib import Path

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz import plugins


@pytest.fixture(autouse=True)
def isolated_plugin_registry():
    saved = dict(plugins._CUSTOM), dict(plugins._LABELS)
    yield
    for current, previous in zip((plugins._CUSTOM, plugins._LABELS), saved, strict=True):
        current.clear()
        current.update(previous)


def _steps():
    return [
        {"role": "user", "text_preview": "Repair request coalescing", "id": "request-1"},
        {"role": "assistant", "text_preview": "Recorded a local check", "tokens": {
            "total": 23, "input": 20, "output": 3, "cache_read": 10, "cache_write": 0, "reasoning": 0},
         "tool_calls": [{"tool_name": "Bash", "input": {"command": "pytest tests/test_cache.py -q"},
                         "status": "completed", "output": "2 passed in 0.02s", "metadata": {"exit": 0}}]},
        {"role": "assistant", "text_preview": "Recorded response only", "tokens": {
            "total": 17, "input": 15, "output": 2, "cache_read": 5, "cache_write": 0, "reasoning": 0}},
    ]


def _source(tmp_path):
    path = tmp_path / "plugin-session.json"
    contents = json.dumps({"plugin_format": "import-toy", "turns": ["user", "assistant", "assistant"]}).encode()
    path.write_bytes(contents)
    return path, contents


def _register(parse, *, rich=True, label="Import Toy", capabilities=("messages", "tool_calls", "token_usage")):
    fmt = tv.Format(
        "import-toy", label, parse,
        lambda payload: isinstance(payload, dict) and payload.get("plugin_format") == "import-toy",
        **({"adapter_version": "2.4.0", "dialect": "toy-session/v4",
            "capabilities": capabilities} if rich else {}),
    )
    tv.register_format(fmt)
    return fmt


def _reject_reads(monkeypatch, *paths):
    forbidden = {os.fspath(path) for path in paths}
    attempted = []

    def guard(original):
        def open_saved(file, *args, **kwargs):
            if isinstance(file, (str, os.PathLike)) and os.fspath(file) in forbidden:
                attempted.append(os.fspath(file))
                raise AssertionError("Import declarations and saved source paths must not trigger file reads")
            return original(file, *args, **kwargs)
        return open_saved

    monkeypatch.setattr(builtins, "open", guard(builtins.open))
    monkeypatch.setattr(io, "open", guard(io.open))
    return attempted


@pytest.mark.parametrize("rich", [False, True])
@pytest.mark.parametrize("detect", [False, True])
def test_legacy_and_rich_plugin_loads_use_the_same_canonical_contract(tmp_path, rich, detect):
    path, contents = _source(tmp_path)
    parsed_payloads, emitted = [], []

    def parse(payload):
        parsed_payloads.append(payload)

        def generated_steps():
            for position, step in enumerate(_steps()):
                emitted.append(position)
                yield step

        if rich:
            return tv.ParseResult(generated_steps(), metadata={"title": "Recorded task"},
                                  provenance={"unsupported_fields": ["private_debug_field"]})
        return generated_steps()

    fmt = _register(parse, rich=rich)
    run = tv.load(path, **({} if detect else {"format": fmt.key}))
    report = run.import_report
    assert run.format == "import-toy" and len(run.steps) == 3
    assert run.metrics["tokens"]["total"] == 40
    assert emitted == [0, 1, 2] and len(parsed_payloads) == 1
    assert report["adapter"] == {"id": "import-toy", "api_version": 1,
                                 "version": "2.4.0" if rich else None,
                                 "dialect": "toy-session/v4" if rich else None}
    assert report["source"]["sha256"] == run.sha256 == hashlib.sha256(contents).hexdigest()
    assert report["record_counts"] == {"read": 1, "normalized": 3, "skipped": None}
    assert report["declarations"]["basis"] == "adapter_declared"
    assert report["declarations"]["capabilities"] == list(fmt.capabilities)
    assert report["declarations"]["metadata"] == ({"title": "Recorded task"} if rich else {})
    assert report["unsupported_fields"] == (["private_debug_field"] if rich else [])
    view = run.view("import_report")
    assert view.data == report
    assert view.to_dict()["availability"]["status"] == "partial"
    jsonschema.validate(view.to_dict(), tv.view_schema("import_report"))
    assert json.loads(view.to_json())["data"] == report


def test_declared_members_hashes_and_internal_keys_never_override_actual_import(tmp_path, monkeypatch):
    path, contents = _source(tmp_path)
    declared_file = tmp_path / "declared-member.json"
    declared_file.write_text("This is not part of the selected trajectory.", encoding="utf-8")
    metadata = {
        "_input_files": [str(declared_file)], "_source_sha256": "f" * 64,
        "_source_format": "codex", "_load_warnings": ["forged warning"],
        "_otel": {"capture_complete": True},
    }
    provenance = {
        "members": [{"name": str(declared_file), "sha256": "f" * 64, "status": "included"}],
        "adapter": {"id": "forged", "version": "999", "api_version": 999},
        "record_counts": {"read": 9999, "normalized": 9999, "skipped": 0},
        "capture_complete": True, "mapping_complete": True,
    }
    result = tv.ParseResult(_steps(), metadata=metadata, provenance=provenance)
    fmt = _register(lambda _payload: result, capabilities=("filesystem", "network", "discover_subagents"))
    attempted = _reject_reads(monkeypatch, declared_file)
    run = tv.load(path)
    report = run.import_report
    assert attempted == []
    assert run.sha256 == hashlib.sha256(contents).hexdigest()
    assert run.format == "import-toy" and run.warnings == ()
    assert run.raw["_input_files"] == [str(path.resolve())]
    assert "_otel" not in run.raw and "_source_format" not in run.raw
    assert report["adapter"]["id"] == fmt.key and report["adapter"]["version"] == "2.4.0"
    assert report["source"]["sha256"] == hashlib.sha256(contents).hexdigest()
    assert report["source"]["container"] == "file"
    assert len(report["members"]) == 1
    member = report["members"][0]
    assert member["role"] == "parent" and member["status"] == "included"
    assert member["name"] == path.name and member["sha256"] == hashlib.sha256(contents).hexdigest()
    assert member["records"] == 1
    assert report["record_counts"] == {"read": 1, "normalized": 3, "skipped": None}
    assert report["capture_complete"] is report["mapping_complete"] is None
    assert report["declarations"]["metadata"] == metadata
    assert report["declarations"]["provenance"] == provenance
    assert report["declarations"]["capabilities"] == list(fmt.capabilities)


@pytest.mark.parametrize("claim", [[{"source": "runtime-only"}], ["valid.name", None], [1], {"field": "unknown"}])
def test_opaque_provenance_claims_cannot_break_the_typed_public_report(tmp_path, claim):
    path, _contents = _source(tmp_path)
    _register(lambda _payload: tv.ParseResult(_steps(), provenance={"unsupported_fields": claim}))
    run = tv.load(path)
    report = run.import_report
    assert report["declarations"]["provenance"]["unsupported_fields"] == claim
    assert report["unsupported_fields"] == []
    assert run.to_dict()["import_report"] == report
    jsonschema.validate(run.view("import_report").to_dict(), tv.view_schema("import_report"))


@pytest.mark.parametrize("invalid", ["nonfinite", "path", "cycle", "oversized"])
def test_rich_declarations_are_revalidated_before_step_iterator_consumption(tmp_path, invalid):
    path, _contents = _source(tmp_path)
    consumed = []

    def steps():
        consumed.append(True)
        yield from _steps()

    result = tv.ParseResult(steps(), metadata={"nested": {}})
    value = {"nonfinite": float("nan"), "path": Path("never-open.json"),
             "cycle": [], "oversized": "x" * (plugins._DECLARATION_MAX_BYTES + 1)}[invalid]
    if invalid == "cycle":
        value.append(value)
    result.metadata["nested"]["mutated"] = value
    _register(lambda _payload: result)
    with pytest.raises(tv.LoadError) as caught:
        tv.load(path)
    assert caught.value.code == "parse_failed"
    assert consumed == []


def test_report_snapshots_plugin_declarations_and_is_independent_of_registry(tmp_path):
    path, _contents = _source(tmp_path)
    parsed = tv.ParseResult(_steps(), metadata={"nested": {"title": "Recorded title"}},
                            provenance={"dialect_notes": ["original"]})
    fmt = _register(lambda _payload: parsed)
    run = tv.load(path)
    original = copy.deepcopy(run.import_report)
    parsed.metadata["nested"]["title"] = "Changed after load"
    parsed.provenance["dialect_notes"].append("changed")
    returned = run.import_report
    returned["declarations"]["metadata"]["nested"]["title"] = "Changed public copy"
    returned["members"].clear()
    replacement = tv.Format(fmt.key, "Replacement label", lambda _payload: [],
                            adapter_version="99", dialect="unrelated", capabilities=("unrelated",))
    tv.register_format(replacement, replace=True)
    assert run.import_report == original
    assert run.view("import_report").data == original
    plugins._CUSTOM.pop(fmt.key)
    plugins._LABELS.pop(fmt.key)
    assert run.import_report == original
    assert run.format_label == "Import Toy"
    assert run.to_dict()["format_label"] == "Import Toy"


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_custom_imports_reload_without_source_or_registered_parser(tmp_path, monkeypatch, include_raw):
    path, contents = _source(tmp_path)
    missing_member = tmp_path / "declared-but-not-loaded.json"
    _register(lambda _payload: tv.ParseResult(_steps(), metadata={"title": "Saved declaration"},
                                            provenance={"members": [str(missing_member)]}))
    run = tv.load(path)
    original_report = run.import_report
    original_views = {key: run.view(key).to_dict() for key in ("import_report", "metrics", "session_tasks")}
    exported = run.to_dict(include_raw=include_raw)
    # The dedicated canonical report survives even without raw evidence and
    # is not duplicated as mutable loader-internal state inside a raw export.
    assert exported["import_report"] == original_report
    if include_raw:
        assert not {"_import_manifest", "_import_members", "_saved_import_report", "_adapter_declarations"} & exported["raw"].keys()
    destination = tmp_path / "relocated" / "portable.json"
    destination.parent.mkdir()
    destination.write_text(json.dumps(exported), encoding="utf-8")
    path.unlink()
    plugins._CUSTOM.pop("import-toy")
    plugins._LABELS.pop("import-toy")
    attempted = _reject_reads(monkeypatch, path, missing_member)
    restored = tv.load(destination)
    assert attempted == []
    assert restored.sha256 == hashlib.sha256(contents).hexdigest()
    assert restored.import_report == original_report
    assert restored.format_label == "Import Toy"
    assert restored.steps == run.steps
    for key, original in original_views.items():
        assert restored.view(key).to_dict() == original
    jsonschema.validate(restored.view("import_report").to_dict(), tv.view_schema("import_report"))
    second = tv.Trajectory.from_dict(json.loads(json.dumps(restored.to_dict(include_raw=include_raw))))
    assert second.import_report == original_report and second.format_label == "Import Toy"
