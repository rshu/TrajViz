"""Wait UI keeps observed requests/returns distinct from qualified runtime facts."""
from __future__ import annotations

import ast
import copy
from html.parser import HTMLParser
import inspect
import json
from string import Formatter
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent_trajviz.i18n import catalog
from agent_trajviz.i18n.catalog_wait_accounting import ZH_CN
from agent_trajviz.insight.presenters.wait_accounting import (
    _duration, build_wait_accounting_outputs, render_wait_accounting, wait_accounting_status,
)


def target(identity="worker-a", *, terminal=False):
    return {"native_identity": identity, "context_id": "context-1", "resolution": "resolved",
            "child_capture_status": "captured", "source_refs": [{"step_position": 2104}],
            "capture_refs": [{"step_position": 2104}], **({"status": "errored"} if terminal else {})}


def row(**overrides):
    return {"id": "wait-1", "source_node_id": "call:2104:0", "owner_context_id": "context-0",
        "source_ref": {"step_position": 2104, "workflow_index": 7}, "request_refs": [{"step_position": 2104}],
        "result_refs": [{"step_position": 2104}], "attempt_id": None, "kind": "target_wait", "join_semantics": "unknown",
        "requested_targets": [target(), target("worker-b")], "requested_target_count": 2,
        "observed_terminals": [target(terminal=True)], "observed_terminal_count": 1,
        "result_status": "observed", "outcome": "terminal_observed",
        "timing": {"start_ns": 0, "end_ns": 5_000_000_000, "duration_ns": 5_000_000_000,
            "kind": "receipt_envelope", "evidence": "derived", "clock_domain": None, "source_refs": [{"step_position": 2104}]},
        "timing_basis": "recorded_call_result_receipt", "call_elapsed_ns": 5_000_000_000, "timing_kind": "receipt_envelope",
        "blocked_ns": None, "blocked_status": "unavailable", "participates_in_runtime": True,
        "truncated": {"requested_targets": 0, "observed_terminals": 0, "source_refs": 0},
        "reason_codes": ["no_supported_blocked_time_profile"], **overrides}


def quantity(value):
    return {"value": value, "unit": "ns", "status": "derived" if value is not None else "unavailable",
        "basis": "captured_fixture_category", "population": {"eligible": 2, "known": 1, "missing": 1, "estimated": 0, "invalid": 0},
        "additive_scope": "cumulative_operations", "clock_comparability": "unknown", "source_refs": [{"step_position": 2104}]}


def data():
    return {"schema_version": 1, "scope": {"identity_scope": "loaded_snapshot", "total_source_steps": 2105,
        "indexed_steps": 2105, "index_complete": True, "capture_complete": None, "qualified_profile_scope": None},
        "waits": [row(), row(id="mailbox", kind="mailbox_wait", join_semantics="mailbox", outcome="update_available",
            requested_targets=[], requested_target_count=0, observed_terminals=[], observed_terminal_count=0),
            row(id="timeout", outcome="timed_out", observed_terminals=[], observed_terminal_count=0),
            row(id="permission", kind="permission_wait", outcome="unknown", requested_targets=[], requested_target_count=0,
                observed_terminals=[], observed_terminal_count=0, call_elapsed_ns=0, timing_kind="permission_wait")],
        "coverage": {"wait_requests": 3, "matched_call_results": 3, "terminal_observations": 1, "mailbox_updates": 1,
            "timeouts": 1, "missing_targets": 0, "ambiguous_targets": 0, "missing_timings": 0, "dropped_facts": 0, "copied_excluded": 0},
        "recorded_categories": {"execution": quantity(2_000_000_000), "permission_wait": quantity(0),
            "wait_call_envelope": quantity(5_000_000_000)},
        "parallel": {"status": "unavailable", "profile_scope": None, "elapsed_union_ns": None,
            "cumulative_execution_ns": None, "concurrent_union_ns": None, "peak_concurrency": None,
            "source_refs": [], "reason_codes": ["unknown_or_incomparable_clock"]},
        "critical_path": {"status": "unavailable", "duration_ns": None, "node_ids": [], "qualified_scope": None,
            "reason_codes": ["no_supported_blocking_dependency_profile"], "capture_complete": None},
        "window": {"offset": 0, "limit": 100, "returned": 4, "total": 4, "has_more": False, "focus_position": None},
        "findings": [{"code": "missing_result", "count": 1, "source_refs": [{"step_position": 2104}]}]}


def capture_projection():
    totals = {"execution_union_ns": 8_000_000_000, "permission_union_ns": 0,
        "execution_only_ns": 8_000_000_000, "permission_only_ns": 0, "overlap_ns": 0, "unclassified_ns": 0,
        "execution_cumulative_ns": 11_000_000_000, "permission_cumulative_ns": 0,
        "concurrent_execution_ns": 3_000_000_000, "peak_execution_concurrency": 2}
    refs = [{"step_position": 2104}]
    events = [{"id": identity, "at_ns": stamp, "source_refs": [{"step_position": position}]} for identity, stamp, position in
              (("start", 0, 0), ("fork", 1_000_000_000, 1), ("child-b-return", 6_000_000_000, 2), ("native-event-999", 8_000_000_000, 2104))]
    return {"schema_version": 1,
        "capture": {"id": "controlled-capture", "profile": "trajviz_monotonic_v1", "sha256": "a" * 64,
            "source_snapshot_sha256": "b" * 64, "step_count": 2105, "complete": True,
            "omitted": {"intervals": 0, "events": 0, "dependencies": 0}, "canonical_copied_intervals": 0},
        "scope": {"id": "recorded-response", "kind": "response", "start_ns": 0, "end_ns": 8_000_000_000,
            "source_event_id": "start", "sink_event_id": "native-event-999", "source_refs": refs,
            "clock": {"profile": "trajviz_monotonic_v1", "domain_id": "single-monotonic", "origin_id": "producer-A"}},
        "accounting": {"status": "complete", "totals": totals, "known_totals": totals, "reason_codes": [],
            "lanes": [{"owner_id": "parent", "status": "complete", "totals": {**totals, "execution_union_ns": 3_000_000_000,
                "unclassified_ns": 5_000_000_000}, "reason_codes": [], "source_refs": refs}], "total_lanes": 1},
        "blocked_waits": {"status": "complete", "cumulative_ns": 5_000_000_000, "known_cumulative_ns": 5_000_000_000,
            "union_ns": 5_000_000_000, "known_union_ns": 5_000_000_000, "waits_total": 1, "known_waits": 1, "unknown_waits": 0,
            "reason_codes": [], "owner_rows": [{"owner_id": "parent", "union_ns": 5_000_000_000,
                "known_union_ns": 5_000_000_000, "cumulative_ns": 5_000_000_000, "known_waits": 1, "unknown_waits": 0}]},
        "path": {"status": "complete", "longest_chain_ns": 8_000_000_000, "complete_elapsed_ns": 8_000_000_000,
            "source_to_sink_ns": 8_000_000_000, "unclassified_gap_ns": 0, "permission_on_representative_chain_ns": 0,
            "unique_path": True, "path_events_total": 4, "critical_events_total": 4, "reason_codes": []},
        "path_events": events, "critical_events": events, "boundary_events": {"source": events[0], "sink": events[-1]},
        "rows": [{"id": "leaf-1", "operation_id": "parent-before", "owner_id": "parent", "kind": "execution",
            "start_ns": 0, "end_ns": 1_000_000_001, "duration_ns": 1_000_000_001,
            "evidence": "observed", "exclusive": True, "copied": False, "envelope": False, "alias_of": None, "source_refs": refs}],
        "joins": [{"id": "all-children", "owner_id": "parent", "request_event_id": "fork", "resume_event_id": "child-b-return",
            "wait_start_event_id": "fork", "wait_mode": "all", "targets": ["child-a-return", "child-b-return"],
            "satisfied_by": ["child-a-return", "child-b-return"], "outcome": "satisfied", "observed_window_ns": 5_000_000_000,
            "exclusive_blocked_ns": 5_000_000_000, "blocking_status": "qualified", "blocking_reason_codes": [], "source_refs": refs}],
        "window": {"offset": 0, "limit": 100, "returned": 1, "total": 1, "has_more": False,
            "intervals_total": 1, "intervals_returned": 1, "joins_total": 1, "joins_returned": 1}}


class Elements(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
    def handle_starttag(self, tag, attrs):
        self.items.append((tag, dict(attrs)))


def test_requests_returns_and_permission_time_do_not_become_blocking_or_completion_claims():
    value = data()
    before = copy.deepcopy(value)
    body = render_wait_accounting(value, epoch="recording")
    assert "Recorded wait requests" in body and "Terminal observations" in body and "Timeouts" in body
    assert "worker-a" in body and "worker-b" in body and "Errored" in body
    assert "Update available" in body and "Timed out" in body and "0 ns" in body and "5 s" in body
    assert "does not establish blocked time" in body
    assert "Qualified blocked time unavailable" in body
    assert "Parallel execution not established" in body and "Critical path unavailable" in body
    assert "Each total sums durations within one category." in body
    assert "<span data-tv-i18n=\"Completed\"" not in body
    assert value == before


def test_source_links_keep_exact_full_run_position_epoch_and_accessibility():
    parser = Elements()
    parser.feed(render_wait_accounting(data(), epoch="recording"))
    anchors = [attributes for tag, attributes in parser.items if tag == "a"]
    assert anchors and all(item["href"] == "#tv-position-2104" for item in anchors)
    assert all(item["data-wait-accounting-epoch"] == "recording" for item in anchors)
    assert all(item["aria-label"] == "Open Workflow position 2104" for item in anchors)
    assert any(tag == "caption" for tag, _attributes in parser.items)
    assert any(tag == "th" and attributes.get("scope") == "col" for tag, attributes in parser.items)


@pytest.mark.parametrize("position", [None, True, -1, 2105, "2104"])
def test_bad_references_never_fall_back_to_native_index_or_step_zero(position):
    value = data()
    def replace(item):
        if isinstance(item, dict):
            for key, child in item.items():
                if key == "step_position":
                    item[key] = position
                else:
                    replace(child)
        elif isinstance(item, list):
            for child in item:
                replace(child)
    replace(value)
    body = render_wait_accounting(value)
    assert "href=" not in body and "Not linked" in body


def test_untrusted_source_names_codes_urls_and_epochs_are_inert():
    attack = '<img src="https://example.invalid/pixel" onerror="steal()">'
    value = data()
    value["waits"][0]["id"] = attack
    value["waits"][0]["requested_targets"][0]["native_identity"] = attack
    value["waits"][0]["timing_basis"] = attack
    value["findings"][0]["code"] = attack
    body = render_wait_accounting(value, epoch='a" onclick="bad')
    parser = Elements()
    parser.feed(body)
    assert "&lt;img" in body
    assert not any(tag in {"img", "script", "iframe", "object"} for tag, _attributes in parser.items)
    assert not any(any(key.lower().startswith("on") for key in attributes) for _tag, attributes in parser.items)
    assert all(attributes["href"].startswith("#tv-position-") for _tag, attributes in parser.items if "href" in attributes)
    assert 'data-wait-accounting-epoch="a&quot; onclick=&quot;bad"' in body


@pytest.mark.parametrize("value", [None, True, -1, 1.5, float("nan"), float("inf"), "1", 10**1000, {}])
def test_invalid_durations_are_not_displayed_as_measurements(value):
    assert "Not recorded" in _duration(value)


def test_duration_keeps_observed_zero_and_sub_millisecond_values_without_float_rounding():
    assert _duration(0) == "<code>0 ns</code>"
    assert _duration(1) == "<code>1 ns</code>"
    assert _duration(750) == "<code>750 ns</code>"
    assert _duration(1250) == "<code>1.25 µs</code>"
    assert _duration(1_000_000_001) == "<code>1 s</code>"


def test_rounding_carry_promotes_the_unit():
    assert _duration(999_999_499) == "<code>999.999 ms</code>"
    assert _duration(999_999_500) == _duration(999_999_999) == "<code>1 s</code>"
    assert _duration(999_999) == "<code>999.999 µs</code>"
    assert _duration(1_999_999_500) == "<code>2 s</code>"
    assert _duration(999_999_999_999) == "<code>1000 s</code>"  # seconds are the largest unit
    for value in (*range(999_000, 1_000_001), *range(999_999_000, 1_000_000_001)):
        amount, unit = _duration(value).removeprefix("<code>").removesuffix("</code>").split(" ")
        assert unit == "s" or float(amount) < 1000, value


def test_qualified_titles_need_actual_valid_numeric_sections_and_explicit_scope():
    value = data()
    value["parallel"].update(status="qualified", profile_scope={"profile": "controlled"}, concurrent_union_ns=3_000_000_000,
        elapsed_union_ns=8_000_000_000, cumulative_execution_ns=11_000_000_000, peak_concurrency=2)
    value["critical_path"].update(status="qualified", duration_ns=8_000_000_000, qualified_scope={"profile": "controlled"})
    value["waits"][0].update(blocked_ns=5_000_000_000, blocked_status="qualified")
    body = render_wait_accounting(value)
    assert "Qualified parallel execution" in body and "11 s" in body and "3 s" in body and "8 s" in body
    assert "These results describe only the qualified captured scope." in body
    value["parallel"]["concurrent_union_ns"] = True
    value["critical_path"]["duration_ns"] = 10**1000
    assert "Parallel execution not established" in render_wait_accounting(value)
    assert "Critical path unavailable" in render_wait_accounting(value)


def test_table_target_previews_and_literals_are_bounded_with_full_counts_preserved():
    value = data()
    value["waits"] = [row(id="x" * 500_000, requested_targets=[target()] * 1000, requested_target_count=1000,
        observed_terminals=[target(terminal=True)] * 1000, observed_terminal_count=1000)] * 1000
    value["window"]["total"] = 1000
    body = render_wait_accounting(value)
    assert "Showing 200 of 1000 rows." in body and "Showing 4 of 1000 targets." in body
    assert len(body.encode()) < 3_000_000 and "x" * 1000 not in body
    assert len(value["waits"]) == 1000 and len(value["waits"][0]["id"]) == 500_000


def test_public_view_is_only_calculator_and_ui_state_contains_only_coordinates():
    value = data()
    value["window"].update(offset=100, returned=100, total=300, has_more=True, focus_position=2104)
    class Run:
        steps = [{}, {}]
        def view(self, name, **kwargs):
            self.called = name, kwargs
            return SimpleNamespace(data=value)
    run = Run()
    result = build_wait_accounting_outputs(run, focus_position=2104, offset=100, epoch="recording")
    assert run.called == ("wait_accounting", {"focus_position": 2104, "offset": 100, "limit": 100})
    assert result["navigation_state"] == {"epoch": "recording", "offset": 100, "previous_offset": 0,
        "next_offset": 200, "focus_position": 2104, "loaded": True}
    assert "worker-a" not in json.dumps(result["navigation_state"])
    assert not build_wait_accounting_outputs(None)["navigation_state"]["loaded"]
    assert "No trajectory loaded." in build_wait_accounting_outputs(None)["wait_accounting_html"]
    value["window"]["next_offset"] = 250
    assert build_wait_accounting_outputs(run)["navigation_state"]["next_offset"] == 250
    value["window"]["next_offset"] = None
    assert build_wait_accounting_outputs(run)["navigation_state"]["next_offset"] is None


def test_rendering_has_no_file_network_provider_or_process_effects():
    value = data()
    with patch("builtins.open", side_effect=AssertionError("no files")), patch("os.open", side_effect=AssertionError("no files")), \
            patch("socket.socket", side_effect=AssertionError("no network")), patch("subprocess.Popen", side_effect=AssertionError("no process")):
        assert render_wait_accounting(value)
        assert wait_accounting_status()


def test_authored_labels_and_html_markers_have_matching_chinese_placeholders():
    from agent_trajviz.insight.presenters import wait_accounting
    translated = {**catalog(), **ZH_CN}
    source = ast.parse(inspect.getsource(wait_accounting))
    labels = set(wait_accounting.LABELS.values())
    for node in ast.walk(source):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"text", "attrs", "_table"}:
            if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                labels.add(node.args[0].value)
    for key in labels:
        assert key in translated, key
    def fields(value):
        return {field for _literal, field, _spec, _convert in Formatter().parse(value) if field is not None}
    for english, chinese in ZH_CN.items():
        assert fields(english) == fields(chinese)
    parser = Elements()
    parser.feed(render_wait_accounting(data()))
    for _tag, attributes in parser.items:
        key = attributes.get("data-tv-i18n")
        assert key is None or key in translated, key


def test_actual_controlled_otlp_view_and_lightweight_replay_keep_source_categories():
    from pathlib import Path
    import agent_trajviz as tv
    fixture = Path(__file__).parent / "fixtures" / "otlp"
    run = tv.load(fixture)
    expected = run.view("wait_accounting").data
    body = render_wait_accounting(expected, epoch="controlled")
    assert expected["recorded_categories"]["permission_wait"]["value"] == 2_000_000_000
    assert expected["recorded_categories"]["execution"]["value"] == 7_000_000_000
    assert "Permission interval recorded" in body and "2 s" in body and "7 s" in body
    assert "Qualified blocked time unavailable" in body and "Critical path unavailable" in body
    snapshot = run.to_dict(include_raw=False)
    with patch("builtins.open", side_effect=AssertionError("no source files")), patch("os.open", side_effect=AssertionError("no source files")):
        restored = tv.Trajectory.from_dict(snapshot)
        actual = restored.view("wait_accounting").data
        assert actual == expected
        assert render_wait_accounting(actual, epoch="controlled") == body


def test_actual_codex_wait_retains_requested_targets_and_only_returned_error(tmp_path):
    import agent_trajviz as tv
    from test_execution_native_evidence import _codex
    path = tmp_path / "controlled-wait.jsonl"
    path.write_text("\n".join(json.dumps(item) for item in _codex("multi_agent_v1.wait_agent",
        {"targets": ["worker-a", "worker-b"]}, {"status": {"worker-a": {"errored": "controlled"}}, "timed_out": False})))
    run = tv.load(path, format="codex")
    value = run.view("wait_accounting").data
    wait, = value["waits"]
    assert wait["requested_target_count"] == 2 and wait["observed_terminal_count"] == 1
    assert wait["blocked_ns"] is None and wait["join_semantics"] == "unknown"
    body = render_wait_accounting(value)
    assert "worker-a" in body and "worker-b" in body and "Errored" in body
    assert "Completed" not in body


def test_every_extractor_reason_is_localized_owned_prose():
    from agent_trajviz.insight.wait_observations import REASON_CODES
    from agent_trajviz.insight.presenters.wait_accounting import LABELS
    translated = {**catalog(), **ZH_CN}
    for code in (*REASON_CODES, "incomplete_join_outcome"):
        assert code in LABELS, code
        assert LABELS[code] in translated, code


def test_attached_capture_preserves_exact_ns_scope_and_distinct_blocked_permission_and_path_quantities():
    value = data()
    value["timing_capture"] = capture_projection()
    before = copy.deepcopy(value)
    body = render_wait_accounting(value, epoch="capture")
    assert "controlled-capture" in body and "trajviz_monotonic_v1" in body and "producer-A" in body
    assert "a" * 64 in body and "b" * 64 in body
    assert "Owner-exclusive permission time" in body and "Owner-exclusive blocked time" in body
    assert "5000000000 ns" in body and "1000000001 ns" in body
    assert "Concurrent execution time" in body and "3000000000 ns" in body
    assert "Longest captured prerequisite chain" in body and "Complete critical path" in body
    assert "8000000000 ns" in body and "11000000000 ns" in body
    assert "Representative longest chain" in body and "native-event-999" in body
    assert body.index("Attached timing capture") < body.index("Native wait observations")
    assert "Loaded recording completeness unknown" in body
    assert "#tv-position-2104" in body and "#tv-position-999" not in body
    assert value == before


def test_partial_path_keeps_known_chain_separate_from_complete_critical_path():
    value = data()
    projection = capture_projection()
    projection["path"].update(status="partial", longest_chain_ns=7_000_000_000, complete_elapsed_ns=None,
        unclassified_gap_ns=1_000_000_000, unique_path=False, reason_codes=["unclassified_elapsed_gap"])
    projection["accounting"].update(status="partial", known_totals=projection["accounting"]["totals"], totals=None,
                                    reason_codes=["scope_population_incomplete"])
    value["timing_capture"] = projection
    body = render_wait_accounting(value)
    assert "Known interval subset" in body and "Captured population is incomplete" in body
    assert "7000000000 ns" in body and "1000000000 ns" in body
    assert "Review path coverage and reasons" in body and "Critical path unavailable" in body
    assert "The path has an unclassified time gap" in body


def test_capture_ids_paths_owners_and_source_names_remain_inert_and_bounded():
    attack = '<img src="https://example.invalid/pixel" onerror="steal()">'
    value = data()
    projection = capture_projection()
    projection["capture"]["id"] = attack
    projection["scope"]["clock"]["origin_id"] = attack
    projection["path_events"][0]["id"] = attack
    projection["rows"][0]["owner_id"] = attack
    projection["joins"][0]["targets"] = [attack]
    projection["rows"] *= 1000
    projection["joins"] *= 1000
    projection["path_events"] *= 1000
    projection["critical_events"] *= 1000
    projection["window"].update(intervals_total=1000, joins_total=1000)
    projection["path"].update(path_events_total=4000, critical_events_total=4000)
    value["timing_capture"] = projection
    body = render_wait_accounting(value, epoch="capture")
    parser = Elements()
    parser.feed(body)
    assert "&lt;img" in body and "Showing 100 of 1000 rows." in body and "Showing 100 of 4000 path events." in body
    assert not any(tag in {"img", "script", "iframe", "object"} for tag, _attributes in parser.items)
    assert not any(any(key.lower().startswith("on") for key in attributes) for _tag, attributes in parser.items)
    assert all(attributes["href"].startswith("#tv-position-") for _tag, attributes in parser.items if "href" in attributes)
    assert len(body.encode()) < 3_000_000


def test_attached_profile_captions_are_translatable_without_translating_source_identity():
    value = data()
    value["timing_capture"] = capture_projection()
    translated = {**catalog(), **ZH_CN}
    parser = Elements()
    parser.feed(render_wait_accounting(value))
    for _tag, attributes in parser.items:
        key = attributes.get("data-tv-i18n")
        assert key is None or key in translated, key
        assert key != "trajviz_monotonic_v1" and key != "producer-A"


def timing_document(run):
    event_values = (("start", 0, 0), ("fork", 1, 0), ("a-done", 4, 1), ("b-done", 6, 2),
                    ("resume", 6, 3), ("done", 8, 3))
    interval_values = (("before", "parent", "start", "fork", 0, 1, 0),
                       ("child-a", "child-a", "fork", "a-done", 1, 4, 1),
                       ("child-b", "child-b", "fork", "b-done", 1, 6, 2),
                       ("after", "parent", "resume", "done", 6, 8, 3))
    refs = [{"step_position": 3}]
    return {"type": "trajviz-monotonic-wait-capture", "schema_version": 1, "profile": "trajviz_monotonic_v1",
        "capture_id": "controlled-all-join", "source": {"snapshot_sha256": run.wait_capture_snapshot_sha256,
            "step_count": len(run.steps), "complete": True, "omitted_intervals": 0, "omitted_events": 0, "omitted_dependencies": 0},
        "clock": {"domain_id": "single-monotonic", "origin_id": "controlled-producer", "kind": "monotonic", "unit": "ns"},
        "scope": {"id": "captured-response", "kind": "joined_workflow", "start_ns": 0, "end_ns": 8_000_000_000,
            "source_event_id": "start", "sink_event_id": "done", "source_refs": refs},
        "events": [{"id": identity, "at_ns": second * 1_000_000_000, "source_refs": [{"step_position": position}]}
                   for identity, second, position in event_values],
        "intervals": [{"id": identity, "operation_id": identity, "owner_id": owner, "kind": "execution",
            "start_ns": start * 1_000_000_000, "end_ns": end * 1_000_000_000, "evidence": "observed", "exclusive": True,
            "copied": False, "envelope": False, "alias_of": None, "source_refs": [{"step_position": position}]}
            for identity, owner, _from, _to, start, end, position in interval_values],
        "segments": [{"id": "segment-" + identity, "interval_id": identity, "from_event_id": left,
            "to_event_id": right, "source_refs": [{"step_position": position}]}
            for identity, _owner, left, right, _start, _end, position in interval_values],
        "prerequisites": [], "joins": [{"id": "all-children", "owner_id": "parent", "request_event_id": "fork",
            "wait_start_event_id": "fork", "resume_event_id": "resume", "wait_mode": "all", "targets": ["a-done", "b-done"],
            "satisfied_by": ["a-done", "b-done"], "outcome": "satisfied", "blocking_continuation": True, "source_refs": refs}]}


def test_real_attached_profile_projects_qualified_timing_paths_and_owner_waits():
    import agent_trajviz as tv
    run = tv.Trajectory.from_steps([{"role": "user", "index": 0},
        *[{"role": "assistant", "index": 7} for _ in range(3)]])
    attached = run.with_wait_capture(timing_document(run))
    value = attached.view("wait_accounting").data
    assert value["parallel"]["status"] == "qualified"
    assert value["parallel"]["concurrent_union_ns"] == 3_000_000_000
    assert value["critical_path"]["duration_ns"] == 8_000_000_000
    assert value["timing_capture"]["blocked_waits"]["union_ns"] == 5_000_000_000
    body = render_wait_accounting(value, epoch="actual-profile")
    assert "controlled-all-join" in body and "controlled-producer" in body
    assert "8000000000 ns" in body and "5000000000 ns" in body and "3000000000 ns" in body
    assert "Representative longest chain" in body and "#tv-position-3" in body and "#tv-position-7" not in body
    payload = attached.to_dict(include_raw=False)
    with patch("builtins.open", side_effect=AssertionError("no source files")), patch("os.open", side_effect=AssertionError("no source files")), \
            patch("socket.socket", side_effect=AssertionError("no network")), patch("subprocess.Popen", side_effect=AssertionError("no commands")):
        restored = tv.Trajectory.from_dict(payload)
        assert restored.view("wait_accounting").data == value
        assert render_wait_accounting(restored.view("wait_accounting").data, epoch="actual-profile") == body
