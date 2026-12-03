"""Portable JSON contracts have consistent finite-data and resource bounds."""

from __future__ import annotations

import json
from pathlib import Path
from types import MappingProxyType

import pytest

from agent_trajviz._json_contracts import copy_json


def _copy(value, **limits):
    return copy_json(value, name="contract", **{
        "max_depth": 32, "max_nodes": 1000, "max_bytes": 1_048_576, **limits,
    })


@pytest.mark.parametrize("value", [None, True, False, 0, -42, 1.25, "保留原文", [], {},
                                  [1, "2", None], {"recorded": [True, 3.5]}])
def test_all_json_root_kinds_roundtrip_without_coercion(value):
    copied = _copy(value)
    assert copied == value
    assert json.loads(json.dumps(copied)) == value
    assert type(copied) is type(value)


def test_mapping_and_tuple_containers_become_independent_json_objects_and_arrays():
    nested = {"value": [1, 2]}
    value = MappingProxyType({"first": nested, "second": (nested, None)})
    copied = _copy(value)
    assert copied == {"first": {"value": [1, 2]}, "second": [{"value": [1, 2]}, None]}
    nested["value"].append(3)
    assert copied["first"]["value"] == [1, 2]
    copied["first"]["value"].append(4)
    assert copied["second"][0]["value"] == [1, 2]


@pytest.mark.parametrize("value", ["保留😀\n\"", [1, None, True], {"label": "数值", "n": 1.5}, {"empty": []}])
def test_encoded_byte_limit_matches_standard_json_separators_and_escapes(value):
    size = len(json.dumps(value, ensure_ascii=True).encode("ascii"))
    assert _copy(value, max_bytes=size) == value
    with pytest.raises(ValueError, match="encoded JSON bytes"):
        _copy(value, max_bytes=size - 1)


def test_node_and_depth_limits_include_the_root_and_all_child_values():
    value = {"items": [1, 2]}
    assert _copy(value, max_nodes=4, max_depth=2) == value
    with pytest.raises(ValueError, match="3 JSON items"):
        _copy(value, max_nodes=3)
    with pytest.raises(ValueError, match="1 nesting levels"):
        _copy(value, max_depth=1)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), {"nested": float("nan")}])
def test_nonfinite_values_never_cross_the_json_contract(value):
    with pytest.raises(ValueError, match="finite JSON numbers"):
        _copy(value)


@pytest.mark.parametrize("value", [Path("data.json"), b"bytes", {"set"}, {1: "numeric key"}])
def test_non_json_types_are_rejected_without_stringifying_them(value):
    with pytest.raises(TypeError):
        _copy(value)


@pytest.mark.parametrize("kind", ["list", "object"])
def test_recursive_containers_fail_before_python_recursion_overflow(kind):
    value = [] if kind == "list" else {}
    if kind == "list":
        value.append(value)
    else:
        value["cycle"] = value
    with pytest.raises(ValueError, match="cycles"):
        _copy(value)


@pytest.mark.parametrize("key", ["max_depth", "max_nodes", "max_bytes"])
@pytest.mark.parametrize("value", [-1, True, "100"])
def test_resource_limits_are_nonnegative_integer_configuration(key, value):
    with pytest.raises(ValueError, match=key):
        _copy(None, **{key: value})


def test_paths_urls_and_commands_are_only_literal_json_data(monkeypatch):
    def reject_open(*_args, **_kwargs):
        raise AssertionError("JSON contracts must never open referenced resources")

    monkeypatch.setattr("builtins.open", reject_open)
    monkeypatch.setattr("io.open", reject_open)
    value = {"source": "../private/session.json", "url": "https://invalid.example/data", "command": "touch marker"}
    assert _copy(value) == value
