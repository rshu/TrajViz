"""Raw Data preview allocation and literal JSON contracts."""

from __future__ import annotations

import json
import tracemalloc

from agent_trajviz.insight.presenters.raw import (
    MAX_PREVIEW_BYTES,
    MAX_PREVIEW_DEPTH,
    MAX_PREVIEW_NODES,
    MAX_PREVIEW_TEXT_CHARACTERS,
    raw_json_text,
)


def _partial(raw):
    text = raw_json_text(raw)
    assert len(text.encode("utf-8")) <= MAX_PREVIEW_BYTES
    envelope = json.loads(text)
    assert envelope["preview_only"] is True and "Download complete trajectory JSON" in envelope["note"]
    return json.loads(envelope["preview"]), envelope["limits_hit"]


def test_small_source_preview_keeps_literal_and_formatted_json():
    raw = {"true": True, "literal": '<recorded> 中文 " \\', "nested": [None, {"one": 1}], "number": -0.0}
    assert raw_json_text(raw) == json.dumps(raw, indent=2, ensure_ascii=False)


def test_massive_existing_unicode_string_allocation_does_not_scale_with_source():
    source = 'source "text" 中文\n' * 1_500_000
    raw = {"recorded_payload": source, "metadata": {"format": "test", "keep": "原文"}}
    assert len(source) == 25_500_000
    tracemalloc.start()
    try:
        visible, limits = _partial(raw)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_048_576
    assert "text_limit" in limits
    preview_text = visible["recorded_payload"]
    assert 0 < len(preview_text) <= MAX_PREVIEW_TEXT_CHARACTERS
    assert source.startswith(preview_text)
    assert visible["metadata"] == raw["metadata"]
    assert raw["recorded_payload"] is source


class _CountedList(list):
    visited = 0

    def __iter__(self):
        for item in super().__iter__():
            self.visited += 1
            assert self.visited <= MAX_PREVIEW_NODES
            yield item


class _CountedDict(dict):
    visited = 0

    def items(self):
        for item in super().items():
            self.visited += 1
            assert self.visited <= MAX_PREVIEW_NODES
            yield item


def test_large_collections_visit_only_a_bounded_prefix():
    sequence = _CountedList(range(100_000))
    sequence_preview, limits = _partial({"records": sequence})
    assert limits == ["node_limit"]
    assert sequence_preview["records"] == list(range(len(sequence_preview["records"])))
    assert len(sequence_preview["records"]) == MAX_PREVIEW_NODES - 2
    assert sequence.visited < 520

    mapping = _CountedDict((f"key-{i:06}", i) for i in range(100_000))
    mapping_preview, limits = _partial(mapping)
    assert limits == ["node_limit"]
    assert list(mapping_preview.items()) == [(f"key-{i:06}", i) for i in range(MAX_PREVIEW_NODES - 1)]
    assert mapping.visited == MAX_PREVIEW_NODES


def test_deep_and_recursive_input_return_bounded_valid_json():
    value = "tail"
    for _ in range(3_000):
        value = {"entry": value}
    preview, limits = _partial(value)
    assert limits == ["depth_limit"]
    for _ in range(MAX_PREVIEW_DEPTH):
        preview = preview["entry"]
    assert preview is None
    repeated = {}
    repeated["cycle"] = repeated
    _, limits = _partial(repeated)
    assert limits == ["depth_limit"] and repeated["cycle"] is repeated


def test_escape_budget_and_oversize_keys_keep_literals_unambiguous():
    raw = {"big_cell": "\\\u0000\ud800中文" * MAX_PREVIEW_TEXT_CHARACTERS,
           "x" * (MAX_PREVIEW_TEXT_CHARACTERS + 1): "omitted key",
           "untouched": "literal"}
    preview, limits = _partial(raw)
    assert set(limits) >= {"text_limit", "byte_limit"}
    assert raw["big_cell"].startswith(preview["big_cell"])
    assert preview["untouched"] == "literal"
    assert "omitted key" not in preview.values()


def test_invalid_non_json_scalars_do_not_invoke_user_display_code():
    class Opaque:
        def __str__(self):
            raise AssertionError("A raw preview must not format opaque objects")

    preview, limits = _partial({"object": Opaque(), "float": float("nan"), "large_int": 1 << 10_000})
    assert limits == ["unsupported_value"]
    assert preview == {"object": None, "float": None, "large_int": None}
