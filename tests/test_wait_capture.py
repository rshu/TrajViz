"""Strict explicit capture contract, independent oracles and inert replay."""
from __future__ import annotations

import builtins
import copy
from dataclasses import FrozenInstanceError
import json
from pathlib import Path
import socket
import subprocess
import urllib.request

import jsonschema
import pytest

from agent_trajviz.insight import wait_capture as module
from agent_trajviz.insight.wait_capture import (
    WaitCapture, WaitCaptureError, decode_wait_capture, project_wait_capture, wait_capture_schema,
)

PIN = "a" * 64


def capture_document():
    def refs(position):
        return [{"step_position": position, "workflow_index": 7}]
    def interval(identity, lo, hi, owner, position):
        return {"id": identity, "operation_id": identity, "owner_id": owner, "kind": "execution",
                "start_ns": lo, "end_ns": hi, "evidence": "observed", "exclusive": True,
                "copied": False, "envelope": False, "alias_of": None, "source_refs": refs(position)}
    def event(identity, at, position):
        return {"id": identity, "at_ns": at, "source_refs": refs(position)}
    def segment(identity, left, right, position):
        return {"id": "s-" + identity, "interval_id": identity, "from_event_id": left,
                "to_event_id": right, "source_refs": refs(position)}
    return {"type": "trajviz-monotonic-wait-capture", "schema_version": 1, "profile": "trajviz_monotonic_v1",
        "capture_id": "controlled-source", "source": {"snapshot_sha256": PIN, "step_count": 6,
            "complete": True, "omitted_intervals": 0, "omitted_events": 0, "omitted_dependencies": 0},
        "clock": {"domain_id": "single-monotonic-domain", "origin_id": "recorded-origin", "kind": "monotonic", "unit": "ns"},
        "scope": {"id": "response", "kind": "response", "start_ns": 0, "end_ns": 10,
                  "source_event_id": "source", "sink_event_id": "sink", "source_refs": refs(0)},
        "intervals": [interval("a", 0, 2, "parent", 1), interval("b", 2, 8, "b", 2),
                      interval("c", 2, 6, "c", 3), interval("d", 8, 10, "parent", 4)],
        "events": [event("source", 0, 1), event("fork", 2, 1), event("b-end", 8, 2),
                   event("c-end", 6, 3), event("join", 8, 4), event("sink", 10, 4)],
        "segments": [segment("a", "source", "fork", 1), segment("b", "fork", "b-end", 2),
                     segment("c", "fork", "c-end", 3), segment("d", "join", "sink", 4)],
        "prerequisites": [],
        "joins": [{"id": "join-all", "owner_id": "parent", "request_event_id": "fork", "wait_start_event_id": "fork",
                   "resume_event_id": "join", "wait_mode": "all", "targets": ["b-end", "c-end"],
                   "satisfied_by": ["b-end", "c-end"], "outcome": "satisfied", "blocking_continuation": True,
                   "source_refs": refs(4)}]}


def decode(document=None, **kwargs):
    return decode_wait_capture(capture_document() if document is None else document,
                               expected_snapshot_sha256=kwargs.pop("expected_snapshot_sha256", PIN),
                               step_count=kwargs.pop("step_count", 6), **kwargs)


def test_named_profile_exact_interval_wait_and_dag_oracles():
    source = capture_document()
    before = copy.deepcopy(source)
    result = project_wait_capture(decode(source))
    totals = result["accounting"]["totals"]
    assert totals["execution_cumulative_ns"] == 14
    assert totals["execution_union_ns"] == 10 and totals["concurrent_execution_ns"] == 4
    assert totals["peak_execution_concurrency"] == 2
    assert result["path"]["longest_chain_ns"] == result["path"]["complete_elapsed_ns"] == 10
    assert result["joins"][0]["observed_window_ns"] == result["joins"][0]["exclusive_blocked_ns"] == 6
    assert result["blocked_waits"]["cumulative_ns"] == result["blocked_waits"]["union_ns"] == 6
    assert result["blocked_waits"]["additive_scope"] == "cumulative_per_owner_waits"
    assert source == before and "critical_path" not in source


def test_packaged_schema_matches_profile_and_returns_defensive_json():
    schema = wait_capture_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.Draft202012Validator(schema).validate(capture_document())
    schema["properties"].clear()
    assert "profile" in wait_capture_schema()["properties"]


def test_source_pin_is_mandatory_exact_and_path_independent():
    for kwargs, code in [({"expected_snapshot_sha256": "b" * 64}, "capture_snapshot_mismatch"),
                         ({"step_count": 7}, "capture_step_count_mismatch"),
                         ({"expected_snapshot_sha256": "file:///tmp/source"}, "invalid_snapshot_pin")]:
        with pytest.raises(WaitCaptureError) as caught:
            decode(**kwargs)
        assert caught.value.code == code
    assert decode().sha256 == decode(json.loads(json.dumps(capture_document()))).sha256


def test_only_a_pin_mismatch_says_the_capture_was_recorded_for_other_steps():
    with pytest.raises(WaitCaptureError) as caught:
        decode(expected_snapshot_sha256="b" * 64)
    assert caught.value.code == "capture_snapshot_mismatch"
    # Every caller shares this text, so it names no values and gives no load-specific advice.
    assert str(caught.value) == (
        "The timing capture does not match these trajectory steps; it may belong to another recording, "
        "or the steps may have been edited or read differently by this TrajViz version.")
    # The pin covers the step count: a count that disagrees with a matching pin is the capture's own flaw.
    inconsistent = capture_document()
    inconsistent["source"]["step_count"] = 7
    for document, kwargs, code in ((inconsistent, {}, "capture_step_count_mismatch"),
                                    (None, {"expected_snapshot_sha256": "file:///tmp/source"}, "invalid_snapshot_pin")):
        with pytest.raises(WaitCaptureError) as caught:
            decode(document, **kwargs)
        assert caught.value.code == code
        assert str(caught.value) == "Invalid explicit monotonic timing capture."


def test_copy_source_is_immutable_and_projection_mutation_does_not_change_capture():
    source = capture_document()
    captured = decode(source)
    source["intervals"][0]["end_ns"] = 999
    value = project_wait_capture(captured)
    value["rows"][0]["source_refs"][0]["step_position"] = 99
    value["accounting"]["totals"]["execution_union_ns"] = 99
    assert project_wait_capture(captured)["rows"][0]["source_refs"][0]["step_position"] == 1
    assert project_wait_capture(captured)["accounting"]["totals"]["execution_union_ns"] == 10
    with pytest.raises(TypeError):
        captured.document["profile"] = "forged"
    with pytest.raises(FrozenInstanceError):
        captured.sha256 = "forged"
    assert decode(captured.to_dict()).sha256 == captured.sha256


def test_partial_source_omissions_preserve_known_subset_and_observed_wait_without_blocked_claim():
    source = capture_document()
    source["source"].update(complete=False, omitted_dependencies=1)
    result = project_wait_capture(decode(source))
    assert result["accounting"]["totals"] is None
    assert result["accounting"]["known_totals"]["execution_cumulative_ns"] == 14
    assert result["path"]["longest_chain_ns"] == 10 and result["path"]["complete_elapsed_ns"] is None
    assert result["joins"][0]["observed_window_ns"] == 6
    assert result["joins"][0]["exclusive_blocked_ns"] is None
    assert result["blocked_waits"]["cumulative_ns"] is None
    assert result["capture"]["omitted"]["dependencies"] == 1


def test_same_owner_execution_conflict_refuses_blocked_time_without_hiding_window():
    source = capture_document()
    source["intervals"][1]["owner_id"] = "parent"
    result = project_wait_capture(decode(source))
    join = result["joins"][0]
    assert join["observed_window_ns"] == 6 and join["exclusive_blocked_ns"] is None
    assert "same_owner_execution_overlaps_wait" in join["blocking_reason_codes"]
    assert result["accounting"]["totals"]["execution_cumulative_ns"] == 14


def test_same_owner_multiple_blocking_states_refuse_both_waits():
    source = capture_document()
    source["joins"].append({**copy.deepcopy(source["joins"][0]), "id": "second-wait"})
    result = project_wait_capture(decode(source))
    assert all(row["exclusive_blocked_ns"] is None for row in result["joins"])
    assert all("conflicting_owner_blocking_state" in row["blocking_reason_codes"] for row in result["joins"])


def test_copied_canonical_rows_override_attached_false_flags_and_cannot_supply_live_weights():
    result = project_wait_capture(decode(copied_positions={2}))
    assert next(row for row in result["rows"] if row["id"] == "b")["copied"] is True
    assert result["capture"]["canonical_copied_intervals"] == 1
    assert result["accounting"]["totals"]["execution_cumulative_ns"] == 8
    assert result["joins"][0]["copied"] and result["joins"][0]["exclusive_blocked_ns"] is None
    assert result["path"]["complete_elapsed_ns"] is None


def test_segment_source_copy_cannot_reintroduce_a_current_interval():
    source = capture_document()
    source["segments"][1]["source_refs"] = [{"step_position": 5}]
    result = project_wait_capture(decode(source, copied_positions={5}))
    assert next(row for row in result["rows"] if row["id"] == "b")["copied"]
    assert result["accounting"]["totals"]["execution_cumulative_ns"] == 8


def test_aliases_are_excluded_but_conflicts_are_rejected():
    source = capture_document()
    alias = {**copy.deepcopy(source["intervals"][0]), "id": "a-alias", "alias_of": "a"}
    source["intervals"].append(alias)
    assert project_wait_capture(decode(source))["accounting"]["totals"]["execution_cumulative_ns"] == 14
    alias["end_ns"] = 3
    with pytest.raises(WaitCaptureError) as caught:
        decode(source)
    assert caught.value.code == "conflicting_capture_timing"


def test_actual_any_join_uses_only_observed_satisfier_but_also_requires_caller_arrival():
    source = capture_document()
    source["joins"][0].update(wait_mode="any", satisfied_by=["b-end"])
    capture = decode(source)
    generated = [edge for edge in capture.edges if edge.to_event_id == "join"]
    assert {edge.from_event_id for edge in generated} == {"fork", "b-end"}
    assert all(edge.semantics == "all" for edge in generated)
    assert project_wait_capture(capture)["path"]["complete_elapsed_ns"] == 10


def test_completed_child_cannot_bypass_required_caller_work_before_specific_join():
    source = capture_document()
    source["intervals"][1]["end_ns"] = 6
    source["events"][2]["at_ns"] = 6
    source["intervals"][2].update(start_ns=2, end_ns=7, owner_id="parent")
    source["events"][3].update(id="caller-arrival", at_ns=7)
    source["segments"][2]["to_event_id"] = "caller-arrival"
    source["joins"][0].update(wait_mode="specific", targets=["b-end"], satisfied_by=["b-end"],
                              request_event_id="caller-arrival", wait_start_event_id="caller-arrival")
    result = project_wait_capture(decode(source))
    assert result["joins"][0]["exclusive_blocked_ns"] == 1
    # The caller's middle work is longer than the child and is mandatory.
    # Omitting caller arrival would incorrectly report8 instead of9. The final
    # one-unit handoff gap remains unknown instead of becoming compute/wait.
    captured = decode(source)
    assert {edge.from_event_id for edge in captured.edges if edge.to_event_id == "join"} == {"caller-arrival", "b-end"}
    assert result["path"]["longest_chain_ns"] == 9
    assert "caller-arrival" in result["path"]["representative_event_ids"]
    assert result["path"]["complete_elapsed_ns"] is None
    assert result["path"]["unclassified_gap_ns"] == 1


@pytest.mark.parametrize("outcome", ["timed_out", "cancelled", "unknown"])
def test_noncompletion_outcomes_never_create_child_terminal_dependencies(outcome):
    source = capture_document()
    source["joins"][0].update(outcome=outcome, satisfied_by=[])
    captured = decode(source)
    assert {edge.from_event_id for edge in captured.edges if edge.to_event_id == "join"} == {"fork"}
    value = project_wait_capture(captured)
    assert value["joins"][0]["observed_window_ns"] == 6
    assert value["path"]["complete_elapsed_ns"] is None
    if outcome == "unknown":
        assert value["joins"][0]["exclusive_blocked_ns"] is None
        assert "incomplete_join_outcome" in value["path"]["reason_codes"]


@pytest.mark.parametrize("mode,actual", [("all", ["b-end"]), ("any", ["b-end", "c-end"]),
                                        ("any", ["foreign"]), ("specific", ["b-end"])])
def test_false_or_ambiguous_actual_join_claims_are_rejected(mode, actual):
    source = capture_document()
    source["joins"][0].update(wait_mode=mode, satisfied_by=actual)
    with pytest.raises(WaitCaptureError):
        decode(source)


def test_already_completed_targets_may_predate_wait_start_but_not_resume():
    source = capture_document()
    source["joins"][0].update(wait_mode="specific", targets=["c-end"], satisfied_by=["c-end"],
                              request_event_id="b-end", wait_start_event_id="b-end")
    result = project_wait_capture(decode(source))
    assert result["joins"][0]["exclusive_blocked_ns"] == 0
    source["events"][3]["at_ns"] = 9
    source["intervals"][2]["end_ns"] = 9
    with pytest.raises(WaitCaptureError) as caught:
        decode(source)
    assert caught.value.code == "conflicting_join_time"


def test_observed_zero_window_and_missing_time_are_different():
    source = capture_document()
    source["joins"][0].update(wait_mode="specific", targets=["b-end"], satisfied_by=["b-end"],
                              request_event_id="join", wait_start_event_id="join")
    assert project_wait_capture(decode(source))["joins"][0]["exclusive_blocked_ns"] == 0
    source["events"][4]["at_ns"] = None
    source["intervals"][3]["start_ns"] = None
    value = project_wait_capture(decode(source))
    assert value["joins"][0]["observed_window_ns"] is None
    assert value["joins"][0]["exclusive_blocked_ns"] is None
    assert value["path"]["complete_elapsed_ns"] is None


def test_required_caller_request_and_wait_start_ordering_are_recorded_not_inferred():
    source = capture_document()
    source["joins"][0]["wait_start_event_id"] = "c-end"
    captured = decode(source)
    assert any(edge.from_event_id == "fork" and edge.to_event_id == "c-end" and edge.kind == "prerequisite"
               for edge in captured.edges)
    source["joins"][0].update(request_event_id="join", wait_start_event_id="fork")
    with pytest.raises(WaitCaptureError):
        decode(source)


@pytest.mark.parametrize("field,value", [("start_ns", True), ("start_ns", -1), ("start_ns", 1.0),
                                        ("end_ns", float("nan")), ("end_ns", 2**64)])
def test_invalid_numeric_wire_values_are_rejected_without_source_text(field, value):
    source = capture_document()
    source["intervals"][0][field] = value
    with pytest.raises(WaitCaptureError) as caught:
        decode(source)
    assert str(caught.value) == "Invalid explicit monotonic timing capture."


@pytest.mark.parametrize("mutation", [
    lambda value: value.update(profile="claude_code_otlp_v1"),
    lambda value: value.update(schema_version=2),
    lambda value: value["clock"].update(kind="epoch"),
    lambda value: value["clock"].update(unit="ms"),
    lambda value: value["source"].update(complete=True, omitted_events=1),
    lambda value: value["scope"].update(sink_event_id="missing"),
    lambda value: value["segments"][0].update(to_event_id="missing"),
    lambda value: value["segments"][0].update(to_event_id="b-end"),
    lambda value: value["intervals"][0].update(owner_id=None),
    lambda value: value["intervals"][0].update(exclusive="true"),
    lambda value: value["events"][0].update(source_refs=[{"step_position": 6}]),
    lambda value: value["events"][0].update(source_refs=[{"workflow_index": 0}]),
    lambda value: value["events"].append(copy.deepcopy(value["events"][0])),
    lambda value: value.update(executable="no actions"),
    lambda value: value["prerequisites"].append({"id":"bad","from_event_id":"fork","to_event_id":"join",
                                              "semantics":"source_order","source_refs":[{"step_position":0}]}),
])
def test_strict_profile_rejects_inference_extra_fields_and_conflicting_structure(mutation):
    source = capture_document()
    mutation(source)
    with pytest.raises(WaitCaptureError):
        decode(source)


@pytest.mark.parametrize("identity", [" x", "x ", "a\x01b", "a\nb", "a\x7fb"])
def test_operation_ids_follow_the_published_identity_rule(identity):
    source = capture_document()
    source["intervals"][0]["operation_id"] = identity
    assert not jsonschema.Draft202012Validator(wait_capture_schema()).is_valid(source)
    with pytest.raises(WaitCaptureError):
        decode(source)
    # Inner spaces are part of the same rule, so both sides still accept them.
    source["intervals"][0]["operation_id"] = "tool call 1"
    jsonschema.Draft202012Validator(wait_capture_schema()).validate(source)
    assert next(row for row in decode(source).rows if row["id"] == "a")["operation_id"] == "tool call 1"


def test_unpaired_surrogates_are_rejected_but_paired_text_is_kept():
    validator = jsonschema.Draft202012Validator(wait_capture_schema())
    # JSON text joins an escaped surrogate pair into one character, as a recorder writes an emoji.
    paired = capture_document()
    paired["capture_id"] = json.loads('"run-\\ud83d\\ude00"')
    assert paired["capture_id"] == "run-\U0001F600"
    validator.validate(paired)
    assert decode(paired).capture_id == "run-\U0001F600"
    # A recorder that cuts a string through that emoji leaves half of the pair.
    cut = capture_document()
    cut["capture_id"] = json.loads('"cut-\\ud83d"')
    assert not validator.is_valid(cut)
    referenced = capture_document()
    referenced["intervals"][0]["source_refs"][0]["session_id"] = "cut-\udc00"
    for document in (cut, referenced):
        with pytest.raises(WaitCaptureError) as caught:
            decode(document)
        assert caught.value.code == "invalid_capture_text"
        assert "cut" not in str(caught.value)
    # The decoder's identity rule is the published one.
    identity = jsonschema.Draft202012Validator(wait_capture_schema()["$defs"]["identity"])
    for value in ("run-\U0001F600", "cut-\ud83d", "\udc00", "a\ud800b", "😀"):
        assert module._id(value) == identity.is_valid(value), ascii(value)


def test_complete_source_cannot_omit_segments_but_partial_source_stays_honest():
    source = capture_document()
    source["segments"].pop()
    with pytest.raises(WaitCaptureError) as caught:
        decode(source)
    assert caught.value.code == "missing_capture_segment"
    source["source"].update(complete=False, omitted_dependencies=1)
    result = project_wait_capture(decode(source))
    assert result["accounting"]["totals"] is None and result["path"]["complete_elapsed_ns"] is None


def test_segment_and_prerequisite_ids_are_scoped_per_array():
    def with_prerequisite(identity, to_event_id="c-end"):
        source = capture_document()
        source["prerequisites"].append({"id": identity, "from_event_id": "fork", "to_event_id": to_event_id,
                                        "semantics": "specific", "source_refs": [{"step_position": 3}]})
        return source
    # A recorder may number each array on its own: this prerequisite reuses a segment's ID.
    shared, renamed = with_prerequisite("s-a"), with_prerequisite("p-a")
    assert shared["segments"][0]["id"] == "s-a"
    jsonschema.Draft202012Validator(wait_capture_schema()).validate(shared)
    result, expected = project_wait_capture(decode(shared)), project_wait_capture(decode(renamed))
    for key in ("accounting", "blocked_waits", "path", "rows", "joins"):
        assert result[key] == expected[key], key
    # The prerequisite stays a separate dependency instead of merging with the segment.
    assert result["path"]["coverage"]["edges"] == project_wait_capture(decode())["path"]["coverage"]["edges"] + 1
    # IDs remain unique within each array.
    same_segment = capture_document()
    same_segment["segments"][1]["id"] = same_segment["segments"][0]["id"]
    same_prerequisite = with_prerequisite("p-a")
    same_prerequisite["prerequisites"].append(with_prerequisite("p-a", "b-end")["prerequisites"][0])
    for document in (same_segment, same_prerequisite):
        with pytest.raises(WaitCaptureError) as caught:
            decode(document)
        assert caught.value.code == "conflicting_capture_identity"


def test_decode_and_projection_do_not_read_paths_start_processes_or_make_network_requests(monkeypatch):
    source = capture_document()
    source["capture_id"] = "https://example.invalid/recorded-command"
    source["scope"]["source_refs"][0]["member_id"] = "/not/a/path/to/read"
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected external action")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    result = project_wait_capture(decode(source))
    assert result["accounting"]["totals"]["execution_cumulative_ns"] == 14


def test_defensive_resource_limits_fail_before_returning_a_qualified_prefix(monkeypatch):
    monkeypatch.setattr(module, "MAX_INTERVALS", 3)
    with pytest.raises(WaitCaptureError):
        decode()
    monkeypatch.setattr(module, "MAX_INTERVALS", 10000)
    monkeypatch.setattr(module, "MAX_BYTES", 100)
    with pytest.raises(WaitCaptureError):
        decode()


def test_window_focus_and_paging_are_bounded_and_do_not_change_global_results():
    captured = decode()
    first = project_wait_capture(captured, limit=1)
    second = project_wait_capture(captured, limit=1, offset=1)
    assert first["accounting"] == second["accounting"] and first["path"] == second["path"]
    assert first["window"] == {"focus_position": None, "offset": 0, "limit": 1, "returned": 1, "total": 4,
        "has_more": True, "intervals_total": 4, "intervals_returned": 1, "joins_total": 1, "joins_returned": 1}
    focused = project_wait_capture(captured, focus_position=4)
    assert focused["window"]["intervals_total"] == 1 and focused["window"]["joins_total"] == 1
    assert focused["rows"][0]["id"] == "d"
    assert focused["boundary_events"]["sink"]["source_refs"][0]["step_position"] == 4
    assert focused["path_events"][0]["id"] == "source"
    assert project_wait_capture(captured, focus_position=1)["joins"][0]["id"] == "join-all"
    for kwargs in ({"limit": 201}, {"offset": True}, {"focus_position": 6}):
        with pytest.raises(WaitCaptureError):
            project_wait_capture(captured, **kwargs)


def test_direct_constructor_validates_instead_of_bypassing_contract():
    source = capture_document()
    source["source"]["snapshot_sha256"] = "b" * 64
    with pytest.raises(WaitCaptureError):
        WaitCapture(source, PIN, 6)
