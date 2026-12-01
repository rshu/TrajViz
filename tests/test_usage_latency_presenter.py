"""Usage display preserves the core ledger, evidence and exact source scope."""
from __future__ import annotations

import copy
from html.parser import HTMLParser
import json
from types import SimpleNamespace

import pytest

from agent_trajviz.insight.presenters.usage_latency import (
    LATENCY_FIELDS, _quantity, build_usage_latency_outputs, render_usage_latency,
)


def _q(value=25, *, unit="tokens", status="observed", basis="recorded_fixture"):
    return {"value": value, "unit": unit, "status": status, "basis": basis,
        "population": {"eligible": 3, "known": 2, "missing": 1, "estimated": 0, "invalid": 0},
        "additive_scope": "own_recorded_rows", "clock_comparability": "not_applicable",
        "source_refs": [{"step_position": 2104, "workflow_index": None}], "numerator": None, "denominator": None}


def _usage():
    return {"ledger": {"tokens": 25, "observed": 2, "partial": 0, "missing": 1,
                       "cached_input": 0, "cached_input_observed": 2},
        "known_tokens": _q(status="partial"), "complete_tokens": _q(), "partial_lower_bound": _q(0),
        "cached_input": _q(0), "estimates": _q(None, status="unavailable"), "components_additive": False,
        "breakdown": {"input": {"tokens": 20, "observed": 2, "derived": 0, "missing": 1, "basis": "reported"}},
        "field_coverage": {"input": {"observed": 2, "derived": 0, "estimated": 0, "partial": 0,
                                     "unavailable": 1, "unknown": 0, "invalid": 0}}}


def data():
    latency = {"session_duration": _q(2500, unit="ns", status="estimated", basis="duration_only_fallback"),
        "permission_wait_duration": _q(0, unit="ns"),
        "recorded_timestamp_span": _q(1000, unit="ns", status="derived", basis="recorded_timestamp_range"),
        "output_rate": {**_q(2.5, unit="tokens/s", status="derived"), "numerator": 10, "denominator": 4}}
    field = {"field": "tokens", "session": 25, "partitioned": 25, "difference": 0, "status": "reconciled"}
    return {"schema_version": 1,
        "scope": {"identity_scope": "loaded_snapshot", "total_source_steps": 2105, "indexed_steps": 2105,
            "usage_rows": 2104, "copied_steps_excluded": 0, "deterministic_steps_excluded": 0,
            "complete_index": True, "capture_complete": None},
        "usage": _usage(), "latency": latency,
        "reconciliation": {"status": "reconciled", "basis": "eligible_row_partition",
                            "task_fields": [field], "context_fields": [field]},
        "window": {"group_by": "task", "offset": 0, "limit": 100, "returned": 1, "total": 1, "has_more": False},
        "rows": [{"id": "task-3", "group": "task", "label": "Recorded request at late position", "source_ref": {"step_position": 2104},
                  "source_refs": [{"step_position": 2104}], "source_ref_basis": "recorded_scope",
                  "usage": _usage(), "latency": latency, "coverage": {"source_steps": 100, "eligible_usage_rows": 99,
                      "context_count": 1, "copied_steps_excluded": 0, "deterministic_steps_excluded": 0},
                  "context_id": "c0", "task_id": "task-3", "operation_kind": None, "native_span": None,
                  "participates_in_runtime": True}],
        "findings": [{"code": "missing_operation_timing", "count": 1, "source_refs": [{"step_position": 2104}]}]}


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
    def handle_starttag(self, tag, attrs):
        self.items.append((tag, dict(attrs)))


def test_recorded_usage_unknowns_zero_and_nonadditive_timing_are_preserved():
    value = data()
    before = copy.deepcopy(value)
    body = render_usage_latency(value, epoch="recording")
    assert "Captured token subtotal" in body and "Partial" in body
    assert "Estimated tokens" in body and "Not recorded" in body
    assert "0 ns" in body and "1 µs" in body
    assert "Timing categories can measure the same interval more than once." in body
    assert "Cache and reasoning counts can already be included" in body
    assert "Rate numerator (output tokens)" in body and "Rate denominator (seconds)" in body
    assert "Session duration" in body and "duration_only_fallback" in body
    assert "Tasks plus unassigned usage reconcile" in body
    assert "Some operation timing is missing" in body
    assert value == before


def test_exact_epoch_links_accessible_tables_and_original_native_id_is_not_a_selector():
    value = data()
    value["rows"][0]["id"] = "https://example.invalid/not-a-selector"
    body = render_usage_latency(value, epoch="recording")
    parser = Elements()
    parser.feed(body)
    anchors = [attrs for tag, attrs in parser.items if tag == "a"]
    assert anchors and all(attrs["href"] == "#tv-position-2104" for attrs in anchors)
    assert all(attrs["data-usage-latency-epoch"] == "recording" for attrs in anchors)
    assert all(attrs.get("aria-label") == "Open Workflow position 2104" for attrs in anchors)
    assert any(tag == "caption" for tag, _attrs in parser.items)
    assert any(tag == "th" and attrs.get("scope") == "col" for tag, attrs in parser.items)


def test_untrusted_source_labels_and_metadata_cannot_become_active_markup():
    value = data()
    attack = '<img src="https://example.invalid/pixel" onerror="steal()">'
    value["rows"][0]["label"] = attack
    value["usage"]["known_tokens"]["basis"] = attack
    value["findings"][0]["code"] = attack
    body = render_usage_latency(value, epoch='a" onclick="bad')
    parser = Elements()
    parser.feed(body)
    assert "&lt;img" in body
    assert not any(tag in {"script", "img", "iframe", "object"} for tag, _attrs in parser.items)
    assert not any(any(name.lower().startswith("on") for name in attrs) for _tag, attrs in parser.items)
    assert all(attrs["href"].startswith("#tv-position-") for _tag, attrs in parser.items if "href" in attrs)
    assert 'data-usage-latency-epoch="a&quot; onclick=&quot;bad"' in body


def test_bounded_table_and_labels_leave_source_unchanged():
    value = data()
    label = "x" * 500_000
    value["rows"] = [{**value["rows"][0], "label": label} for _ in range(1000)]
    for row in value["rows"]:
        row["latency"] = {key: _q(1000, unit="ns") for key in LATENCY_FIELDS}
        row["source_refs"] = [{"step_position": position} for position in range(2101, 2105)]
    value["findings"] *= 1000
    body = render_usage_latency(value, epoch="bounded")
    assert "x" * 1000 not in body
    assert len(body.encode()) < 2_000_000
    assert "Showing 200" in body
    assert value["rows"][0]["label"] == label


@pytest.mark.parametrize("value", [None, True, -1, float("nan"), float("inf"), 10**1000, "10", {}])
def test_invalid_quantities_are_not_displayed_as_measured_time(value):
    body = _quantity(_q(value, unit="ns"), 2105, "one")
    assert "Not recorded" in body
    assert "nan ns" not in body and "True ns" not in body


@pytest.mark.parametrize("position", [None, True, -1, 2105, "2104"])
def test_bad_refs_never_fall_back_to_zero_or_legacy_index(position):
    value = data()
    bad = {"step_position": position, "workflow_index": 0}
    value["rows"][0]["source_ref"] = bad
    value["rows"][0]["source_refs"] = [bad]
    value["findings"] = []
    for usage in (value["usage"], value["rows"][0]["usage"]):
        for key in ("known_tokens", "complete_tokens", "partial_lower_bound", "cached_input", "estimates"):
            usage[key]["source_refs"] = [bad]
    for latency in (value["latency"], value["rows"][0]["latency"]):
        for quantity in latency.values():
            quantity["source_refs"] = [bad]
    body = render_usage_latency(value)
    assert "href=" not in body and "Not linked" in body


def test_public_view_is_the_only_calculator_and_paging_state_contains_no_source_content():
    value = data()
    value["window"].update(group_by="operation", offset=100, returned=100, total=300, has_more=True)
    class Run:
        steps = [{}, {}]
        def view(self, name, **kwargs):
            self.called = name, kwargs
            return SimpleNamespace(data=value)
    run = Run()
    packed = build_usage_latency_outputs(run, group_by="operation", offset=100, epoch="one")
    assert run.called == ("usage_latency", {"group_by": "operation", "offset": 100, "limit": 100})
    assert packed["navigation_state"] == {"epoch": "one", "group_by": "operation", "offset": 100,
        "previous_offset": 0, "next_offset": 200, "loaded": True}
    assert "Recorded request" not in json.dumps(packed["navigation_state"])
    assert not build_usage_latency_outputs(None)["navigation_state"]["loaded"]
