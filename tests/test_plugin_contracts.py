"""Versioned parsers keep legacy callbacks and declarations safely distinct."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from types import MappingProxyType

import pytest

import agent_trajviz as tv
from agent_trajviz import _json_contracts, plugins


@pytest.fixture(autouse=True)
def isolated_format_registry():
    saved = dict(plugins._CUSTOM), dict(plugins._LABELS)
    yield
    for current, previous in zip((plugins._CUSTOM, plugins._LABELS), saved, strict=True):
        current.clear()
        current.update(previous)


def _steps(_payload):
    return [{"role": "user", "text_preview": "Check the cache"},
            {"role": "assistant", "text_preview": "Recorded response", "tokens": {"total": 17}}]


def test_existing_positional_format_and_generator_callback_still_load(tmp_path):
    calls = []

    def parse(payload):
        calls.append(payload)
        yield from _steps(payload)

    fmt = plugins.Format("contracttoy", "Contract Toy", parse, lambda payload: payload.get("contract") == "toy")
    assert fmt.adapter_api_version == plugins.ADAPTER_API_VERSION == 1
    assert fmt.adapter_version is None and fmt.dialect is None and fmt.capabilities == ()
    tv.register_format(fmt)
    path = tmp_path / "run.json"
    path.write_text(json.dumps({"contract": "toy"}), encoding="utf-8")
    run = tv.load(path)
    assert run.format == "contracttoy" and len(run.steps) == 2
    assert run.metrics["tokens"]["total"] == 17
    assert calls == [{"contract": "toy"}]


@pytest.mark.parametrize("version", [0, 2, -1, True, False, 1.0, "1", None])
def test_unsupported_contract_is_rejected_before_detect_or_parse(version):
    def must_not_run(_payload):
        raise AssertionError("An incompatible parser must not execute")

    fmt = plugins.Format("contracttoy", "Toy", must_not_run, must_not_run, adapter_api_version=version)
    with pytest.raises(ValueError, match="unsupported adapter_api_version"):
        tv.register_format(fmt)
    assert "contracttoy" not in plugins._CUSTOM
    assert "contracttoy" not in tv.FORMATS


def test_declared_implementation_revision_and_dialect_are_retained():
    fmt = plugins.Format("contracttoy", "Toy", _steps, adapter_version="2.3.0+local",
                         dialect="toy-session/4", capabilities=("messages", "tool_calls", "request.capture"))
    tv.register_format(fmt)
    assert plugins.registered_format("contracttoy") is fmt
    assert fmt.adapter_version == "2.3.0+local" and fmt.dialect == "toy-session/4"
    assert fmt.capabilities == ("messages", "tool_calls", "request.capture")


@pytest.mark.parametrize("key", ["adapter_version", "dialect"])
@pytest.mark.parametrize("value", ["", " ", " padded", "padded ", "a\x00b", "a\nb", "a" * 129, True, 2])
def test_malformed_declared_revision_or_dialect_is_refused(key, value):
    with pytest.raises(ValueError, match=key):
        tv.register_format(plugins.Format("contracttoy", "Toy", _steps, **{key: value}))


@pytest.mark.parametrize("capabilities", [[], ["tools"], "tools", None])
def test_capability_container_must_be_a_frozen_tuple(capabilities):
    with pytest.raises(TypeError, match="capabilities must be a tuple"):
        tv.register_format(plugins.Format("contracttoy", "Toy", _steps, capabilities=capabilities))


@pytest.mark.parametrize("capabilities", [("tools", "tools"), ("",), ("Has Space",), ("x" * 65,),
                                         (None,), tuple(f"field_{i}" for i in range(65))])
def test_capability_names_are_bounded_unique_identifiers(capabilities):
    with pytest.raises(ValueError, match="capabilities"):
        tv.register_format(plugins.Format("contracttoy", "Toy", _steps, capabilities=capabilities))


@pytest.mark.parametrize("key,value", [("parse", None), ("parse", []), ("detect", True)])
def test_parser_and_optional_detector_must_be_callable(key, value):
    kwargs = {"key": "contracttoy", "label": "Toy", "parse": _steps, key: value}
    with pytest.raises(TypeError, match=key):
        tv.register_format(plugins.Format(**kwargs))


def test_invalid_replacement_leaves_the_working_format_registered():
    original = plugins.Format("contracttoy", "Original", _steps)
    tv.register_format(original)
    with pytest.raises(ValueError, match="adapter_api_version"):
        tv.register_format(dataclasses.replace(original, adapter_api_version=99, label="Invalid"), replace=True)
    assert plugins.registered_format("contracttoy") is original
    assert tv.FORMATS["contracttoy"] == "Original"


def test_rich_result_freezes_wrapper_and_snapshots_json_declarations():
    metadata = {"title": "Recorded request", "labels": ["cache"], "nested": {"value": 1}}
    provenance = MappingProxyType({"wire_version": "4", "source_members": ("parent.json", "child.json")})
    result = plugins.ParseResult(iter(_steps(None)), metadata=metadata, provenance=provenance)
    metadata["labels"].append("changed")
    metadata["nested"]["value"] = 2
    assert result.metadata == {"title": "Recorded request", "labels": ["cache"], "nested": {"value": 1}}
    assert result.provenance == {"wire_version": "4", "source_members": ["parent.json", "child.json"]}
    assert len(list(result.steps)) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.metadata = {}
    assert plugins.ParseResult([]).metadata is not plugins.ParseResult([]).metadata


@pytest.mark.parametrize("steps", [None, 1, "rows", b"rows", {"role": "user"}])
def test_rich_result_requires_an_iterable_of_step_mappings(steps):
    with pytest.raises(TypeError, match="iterable of step mappings"):
        plugins.ParseResult(steps)


@pytest.mark.parametrize("key", ["metadata", "provenance"])
@pytest.mark.parametrize("value", [None, [], "declaration", {1: "numeric key"}, {"path": Path("never-read.json")},
                                  {"value": float("nan")}, {"value": float("inf")}, {"value": float("-inf")}])
def test_declarations_accept_only_finite_json_data(key, value):
    with pytest.raises((TypeError, ValueError)):
        plugins.ParseResult([], **{key: value})


def test_cyclic_or_excessively_nested_declarations_are_refused():
    cyclic = {}
    cyclic["self"] = cyclic
    with pytest.raises(ValueError, match="cycles"):
        plugins.ParseResult([], metadata=cyclic)
    nested = {}
    for _ in range(34):
        nested = {"nested": nested}
    with pytest.raises(ValueError, match="nesting"):
        plugins.ParseResult([], provenance=nested)


def test_shared_noncyclic_values_are_copied_as_independent_json_data():
    common = {"result": [1, 2, 3]}
    result = plugins.ParseResult([], metadata={"first": common, "second": common})
    assert result.metadata == {"first": {"result": [1, 2, 3]}, "second": {"result": [1, 2, 3]}}
    assert result.metadata["first"] is not result.metadata["second"]


def test_declaration_size_limits_are_explicit():
    with pytest.raises(ValueError, match="JSON items"):
        plugins.ParseResult([], metadata={"items": list(range(10_001))})
    with pytest.raises(ValueError, match="encoded JSON bytes"):
        plugins.ParseResult([], provenance={"text": "x" * 1_048_576})


def test_oversized_string_is_refused_before_allocating_its_json_encoding(monkeypatch):
    original = json.dumps
    huge = "x" * (plugins._DECLARATION_MAX_BYTES + 1)

    def bounded_encoder(value, **kwargs):
        assert value is not huge, "Over-limit text should never reach the JSON encoder"
        return original(value, **kwargs)

    monkeypatch.setattr(_json_contracts.json, "dumps", bounded_encoder)
    with pytest.raises(ValueError, match="encoded JSON bytes"):
        plugins.ParseResult([], metadata={"huge": huge})


def test_nested_string_sizes_share_the_same_declaration_budget(monkeypatch):
    monkeypatch.setattr(plugins, "_DECLARATION_MAX_BYTES", 60)
    with pytest.raises(ValueError, match="60 encoded JSON bytes"):
        plugins.ParseResult([], metadata={"first": "a" * 30, "nested": {"second": "b" * 30}})


def test_declared_paths_and_internal_looking_keys_are_inert(monkeypatch):
    def must_not_open(*_args, **_kwargs):
        raise AssertionError("Adapter declarations are data, not file access instructions")

    monkeypatch.setattr("builtins.open", must_not_open)
    metadata = {"_input_files": ["/not-present/credentials"], "_source_sha256": "forged"}
    provenance = {"members": [{"path": "../outside.json", "capture_complete": True}], "run": "rm -rf /"}
    result = plugins.ParseResult([], metadata=metadata, provenance=provenance)
    fmt = plugins.Format("contracttoy", "Toy", lambda _payload: result, capabilities=("filesystem",))
    tv.register_format(fmt)
    assert result.metadata == metadata and result.provenance == provenance


def test_loader_can_revalidate_declarations_after_nested_mutation():
    result = plugins.ParseResult([], metadata={"nested": {"status": "recorded"}})
    result.metadata["nested"]["path"] = Path("never-open.json")
    with pytest.raises(TypeError, match="non-JSON data"):
        plugins._copy_declarations(result.metadata, name="metadata")
