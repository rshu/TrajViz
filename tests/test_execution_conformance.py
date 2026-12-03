"""Bounded execution-evidence presentation, independent of provider/runtime I/O."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
from types import SimpleNamespace

import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.execution import build_execution_outputs, render_execution_evidence


def data():
    ref = {"step_position": 2104, "workflow_index": None}
    timing = {"start_ns": 10, "end_ns": 30, "duration_ns": 20, "kind": "execution",
              "evidence": "observed", "clock_domain": None, "source_refs": [ref]}
    return {"schema_version": 1, "identity_scope": "loaded_snapshot",
        "scope": {"total_steps": 2105, "indexed_steps": 2105, "index_complete": True, "total_contexts": 2,
            "total_nodes": 3000, "total_relations": 4000, "copied_context_rows": 1, "runtime_rows": 2104, "capture_complete": None},
        "window": {"offset": 0, "limit": 100, "returned_nodes": 2, "returned_relations": 2, "has_more": True,
                   "focus_position": None, "omitted_relation_count": 3},
        "contexts": [{"id": "c0", "parent_context_id": None, "identity_status": "resolved", "resolution_basis": "recorded",
                      "source_refs": [ref], "recorded_usage": {}, "child_capture_status": "captured"}],
        "nodes": [{"id": "call:2104:0", "kind": "tool_call", "context_id": "c0", "label": "recorded_read",
                   "source_ref": ref, "timing": timing, "participates_in_runtime": True, "operation_status": "completed"},
                  {"id": "result:2104:0", "kind": "result", "context_id": "c0", "label": "recorded result",
                   "source_ref": ref, "timing": {**timing, "duration_ns": 0}, "participates_in_runtime": False,
                   "operation_status": "unknown"}],
        "relations": [{"id": "r0", "kind": "call_result", "from_node_id": "call:2104:0", "to_node_id": "result:2104:0",
                       "target_native_identity": None, "resolution": "resolved", "basis": "exact_native_reference",
                       "source_refs": [ref], "blocking_prerequisite": False, "participates_in_runtime": True},
                      {"id": "r1", "kind": "spawns", "from_node_id": "call:2104:0", "to_node_id": None,
                       "target_native_identity": "missing-worker", "resolution": "missing", "basis": "recorded_launch",
                       "source_refs": [ref], "blocking_prerequisite": False, "participates_in_runtime": False}],
        "branches": [{"context_id": None, "target_native_identity": "missing-worker", "launch_ref": ref,
                      "launch_resolution": "missing", "child_capture_status": "missing", "completion_observations": [],
                      "missing_or_ambiguous_refs": 1, "own_recorded_usage": None}],
        "coverage": {"identity": {"resolved": 1}, "relations": {"call_result": 1}, "timing": {"execution": 1},
                     "clock_domains": {"unknown": 2}, "incomplete_reasons": [{"code": "missing_child_capture", "count": 1}]},
        "critical_path": {"status": "unavailable", "duration_ns": None, "node_ids": [], "qualified_scope": None,
                          "reason_codes": ["no_supported_blocking_dependency_profile", "missing_child_capture"], "capture_complete": None},
        "recorded_timestamp_overlaps": {"status": "available", "clock_comparability": "unknown", "returned_pairs": 1,
             "pairs": [{"left_node_id": "call:2104:0", "right_node_id": "result:2104:0", "duration_ns": 20,
                        "left_kind": "execution", "right_kind": "inclusive_envelope", "clock_qualified": False}],
             "reason_codes": ["unknown_or_incomparable_clock"]},
        "parallel_intervals": {"status": "unavailable", "clock_domains": [], "pairs": [],
                               "reason_codes": ["unknown_or_incomparable_clock"]},
        "findings": [{"code": "missing_child_capture", "severity": "warning", "count": 1, "source_refs": [ref], "node_ids": []}]}


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
    def handle_starttag(self, tag, attrs):
        self.items.append((tag, dict(attrs)))


def test_exact_source_links_epoch_accessibility_and_source_immutability():
    value = data()
    before = copy.deepcopy(value)
    markup = render_execution_evidence(value, epoch="current-epoch")
    parser = Elements()
    parser.feed(markup)
    anchors = [attributes for tag, attributes in parser.items if tag == "a"]
    assert anchors and all(item["href"] == "#tv-position-2104" for item in anchors)
    assert all(item["data-execution-epoch"] == "current-epoch" for item in anchors)
    assert any(tag == "svg" and attrs.get("role") == "img" for tag, attrs in parser.items)
    assert any(tag == "th" and attrs.get("scope") == "col" for tag, attrs in parser.items)
    assert any(tag == "caption" for tag, _attrs in parser.items)
    assert "Critical path unavailable" in markup and "Capture completeness unknown" in markup
    assert "0 ns" in markup and "20 ns" in markup
    assert "No captured terminal observation" in markup and "missing-worker" in markup
    assert "Relations omitted by the window limit" in markup
    assert value == before


def test_captured_timestamp_overlap_is_not_labelled_parallel_or_critical_path():
    value = data()
    value["relations"][0]["blocking_prerequisite"] = True
    value["nodes"][0]["blocking"] = True
    markup = render_execution_evidence(value, epoch="one")
    assert "Timestamp overlap alone does not establish parallel work." in markup
    assert "Clock comparability is not established." in markup
    assert "Parallel execution not established" in markup
    assert "Critical path unavailable" in markup
    assert "Qualified captured scope" not in markup
    assert "Supported blocking evidence" in markup


def test_overlap_section_discloses_pairs_left_out_as_recorded_containment():
    template = "Pairs in which one record contains the other are not overlap candidates: {count}"
    value = data()
    assert template.format(count=0) not in render_execution_evidence(value)
    value["recorded_timestamp_overlaps"]["excluded_nested_pairs"] = 61
    assert template.format(count=61) in render_execution_evidence(value, epoch="one")
    translated = translate(template, "zh-CN", count=61)
    assert translated != template.format(count=61) and "61" in translated


def test_owned_qualification_labels_require_the_actual_qualified_sections():
    value = data()
    value["critical_path"].update(status="qualified", duration_ns=10, qualified_scope={"profile": "supported"})
    value["recorded_timestamp_overlaps"]["clock_comparability"] = "qualified"
    value["parallel_intervals"].update(status="qualified", clock_domains=["supported"])
    markup = render_execution_evidence(value, epoch="one")
    assert "Qualified captured scope" in markup
    assert "Clock comparability is qualified for this captured scope." in markup
    assert "Qualified parallel execution" in markup
    assert "Capture completeness unknown" in markup
    value["critical_path"]["duration_ns"] = None
    assert "Critical path unavailable" in render_execution_evidence(value)


def test_source_names_args_urls_and_metadata_are_inert_literal_data():
    value = data()
    malicious = '<img src="https://example.invalid/pixel" onerror="stolen()">'
    value["nodes"][0]["label"] = malicious
    value["contexts"][0]["id"] = malicious
    value["relations"][1]["target_native_identity"] = "https://example.invalid/private"
    value["nodes"][0]["timing"]["clock_domain"] = malicious
    markup = render_execution_evidence(value, epoch='one" onclick="bad')
    parser = Elements()
    parser.feed(markup)
    assert not any(tag in {"img", "script", "iframe", "foreignobject"} for tag, _attrs in parser.items)
    assert not any(any(name.lower().startswith("on") for name in attrs) for _tag, attrs in parser.items)
    assert all(attrs["href"].startswith("#tv-position-") for _tag, attrs in parser.items if "href" in attrs)
    assert "&lt;img" in markup and "https://example.invalid/private" in markup
    assert 'data-execution-epoch="one&quot; onclick=&quot;bad"' in markup


def test_results_remain_bounded_when_given_more_rows_than_the_public_limit():
    value = data()
    long_label = "x" * 500_000
    value["nodes"] = [{**value["nodes"][0], "id": f"step:{p}", "label": long_label,
                        "source_ref": {"step_position": p}} for p in range(1000)]
    value["relations"] = [{**value["relations"][0], "id": f"r{p}"} for p in range(2000)]
    markup = render_execution_evidence(value, epoch="one")
    assert "x" * 1000 not in markup
    assert len(markup) < 2_000_000
    assert markup.count("<tbody>") < 12
    assert value["nodes"][0]["label"] == "x" * 500_000


def test_actual_tool_call_shape_directed_relations_and_scope_wording():
    value = data()
    markup = render_execution_evidence(value, epoch="one")
    parser = Elements()
    parser.feed(markup)
    assert any(tag == "rect" and attrs.get("fill") == "#1d4ed8" for tag, attrs in parser.items)
    assert any(tag in {"line", "path"} and attrs.get("marker-end", "").startswith("url(#exec-arrow-") for tag, attrs in parser.items)
    assert "Step, span or context" in markup and "Current-run evidence" in markup
    assert "Current-run evidence includes timestamps and result records; it is not summed execution time." in markup
    assert "Counted as runtime work" not in markup


def test_branch_usage_has_semantic_localizable_labels_and_explicit_status():
    value = data()
    value["branches"][0]["own_recorded_usage"] = {
        "tokens": 25, "known_steps": 2, "unknown_steps": 1,
        "cached_input": 0, "cached_known_steps": 1, "cached_unknown_steps": 2,
        "copied_steps_excluded": 1, "basis": "own_recorded_rows", "status": "partial"}
    markup = render_execution_evidence(value)
    assert "Steps with recorded token usage" in markup
    assert "Steps without recorded cache usage" in markup
    assert "Copied steps excluded" in markup and "Usage evidence" in markup
    assert "Partial" in markup and "own_recorded_rows" in markup
    assert "known_steps" not in markup and "copied_steps_excluded" not in markup


def test_missing_and_off_window_endpoints_remain_distinct():
    value = data()
    value["relations"][0]["to_node_id"] = "step:outside"
    markup = render_execution_evidence(value, epoch="one")
    assert "Outside this window" in markup and "Unresolved endpoint" in markup
    assert 'href="#tv-position-outside"' not in markup
    assert "missing-worker" in markup


def test_build_uses_public_bounded_view_and_coordinate_only_state():
    class Run:
        steps = [{}, {}]
        def view(self, name, **kwargs):
            self.called = name, kwargs
            return SimpleNamespace(data=data())
    run = Run()
    result = build_execution_outputs(run, offset=100, limit=100, epoch="one")
    assert run.called == ("execution_evidence", {"focus_position": None, "offset": 100, "limit": 100})
    assert result["navigation_state"]["next_offset"] == 2
    assert "recorded_read" not in json.dumps(result["navigation_state"])
    value = data()
    value["window"]["focus_position"] = 0
    run.view = lambda *_args, **_kwargs: SimpleNamespace(data=value)
    focused = build_execution_outputs(run, focus_position=0, epoch="one")
    assert focused["navigation_state"]["focus_position"] == 0
    assert focused["navigation_state"]["next_offset"] is None
    assert focused["navigation_state"]["previous_offset"] is None


def test_empty_data_and_invalid_source_refs_do_not_invent_position_zero():
    assert "No trajectory loaded." in build_execution_outputs(None)["execution_html"]
    value = data()
    value["nodes"][0]["source_ref"] = {"step_position": True}
    value["nodes"][1]["source_ref"] = {"step_position": 999999}
    value["relations"] = []
    value["contexts"] = []
    value["branches"] = []
    value["findings"] = []
    value["recorded_timestamp_overlaps"] = {}
    markup = render_execution_evidence(value)
    assert 'href="#tv-position-0"' not in markup
    assert "Not linked" in markup


def test_real_public_execution_view_renders_full_run_late_position():
    run = tv.Trajectory.from_steps([
        {"role": "user" if p == 0 else "assistant", "text_preview": f"recorded row {p}", "tokens": {"total": 1}}
        for p in range(2105)
    ], format="opencode")
    before = copy.deepcopy(run.steps)
    output = build_execution_outputs(run, focus_position=2104, epoch="late")
    assert 'href="#tv-position-2104"' in output["execution_html"]
    assert 'data-execution-epoch="late"' in output["execution_html"]
    assert "Critical path unavailable" in output["execution_html"]
    assert run.steps == before


@pytest.mark.parametrize("duration", [None, True, -1, float("nan"), 10**1000])
def test_invalid_duration_values_are_not_rendered_as_measured_intervals(duration):
    value = data()
    for node in value["nodes"]:
        node["timing"]["duration_ns"] = duration
    markup = render_execution_evidence(value)
    assert "Not recorded" in markup
    assert "nan ns" not in markup and "True ns" not in markup
