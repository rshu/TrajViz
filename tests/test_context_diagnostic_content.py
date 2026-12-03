"""Recorded-value oracles and conservative context-content qualifications."""
from __future__ import annotations

import builtins
from collections import Counter
from copy import deepcopy
import io
import json
from pathlib import Path
import socket
import subprocess

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import context_diagnostic_content as content
from agent_trajviz.insight.context_diagnostic_content import recorded_context_content
from agent_trajviz.insight.context_lifetime import build_context_lifetime
from agent_trajviz.insight.prompt_captured import inspect_captured


def message(text, **extra):
    return {"role": "user", "content": text, **extra}


def row(identifier, position, body, previous=None, **extra):
    return {"request_id": identifier, "canonical_position": position, "body": body,
            **({"previous_request_id": previous} if previous is not None else {}), **extra}


def attached(records, *, count=145, checkpoints=(), branches=None):
    steps = [{"role": "user" if p == 0 else "assistant", "session_id": "root",
              "parts": [{"type": "text", "text": "CONTROLLED_UNSELECTED_TRANSCRIPT_" + str(p)}],
              "tokens": {"total": 0 if p == 0 else 10, "input": 0 if p == 0 else 8,
                         "output": 0 if p == 0 else 2, "cache_read": 0 if p == 0 else 6}}
             for p in range(count)]
    for p in checkpoints:
        steps[p].update(role="compaction", is_compaction_checkpoint=True)
    for p, branch in (branches or {}).items():
        steps[p]["branch_id"] = branch
    run = tv.Trajectory.from_steps(steps)
    return run.with_request_capture({
        "type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
        "capture_id": "controlled-context-content", "source": {
            "snapshot_sha256": run.request_capture_snapshot_sha256, "step_count": len(steps)}, "requests": records,
    })


def selected(run, identifier):
    return inspect_captured(run._bound_request_capture(), run.steps, identifier, detail_cache={})["selected_request"]


def counts(value):
    """Independent multiset oracle uses canonical strings, not product hashes."""
    return Counter(json.dumps(item, ensure_ascii=False, sort_keys=True, separators=(",", ":")) for item in value)


def test_exact_multiplicity_changes_and_duplicate_groups_cover_all_recorded_fields():
    before = {"system": [{"type": "text", "text": "A"}] * 2,
              "tools": [{"name": "tool"}], "messages": [message("A")] * 3 + [message("B")]}
    after = {"system": [{"type": "text", "text": "A"}] * 2 + [{"type": "text", "text": "B"}],
             "tools": [{"name": "tool"}] * 3,
             "messages": [message("A")] * 2 + [message("C")] * 2,
             "parameters": {"opaque": ["not", "components", "not"]}}
    run = attached([row("before", 10, before), row("after", 120, after, "before")])
    result = recorded_context_content(run, selected(run, "after"))
    assert result["status"] == "recorded"
    assert result["previous_position"] == 10
    for field in ("system", "tools", "messages"):
        a, b = counts(before[field]), counts(after[field])
        assert next(r for r in result["comparison"] if r["field"] == field) == {
            "field": field, "comparable": True, "before": sum(a.values()), "after": sum(b.values()),
            "retained": sum((a & b).values()), "removed": sum((a - b).values()), "added": sum((b - a).values()),
        }
    assert result["repeated"] == [
        {"field": "system", "component_groups": 1, "extra_copies": 1},
        {"field": "tools", "component_groups": 1, "extra_copies": 2},
        {"field": "messages", "component_groups": 2, "extra_copies": 2},
    ]
    serialized = json.dumps(result)
    assert not any(key in serialized for key in ("CONTROLLED_UNSELECTED", "content_hash", "request_id", "semantic_loss", "billing"))


def test_duplicate_counts_include_groups_omitted_from_lifetime_preview():
    messages = [message(str(i)) for i in range(240)] + [message("Repeated tail")] * 4
    run = attached([row("selected", 120, {"messages": messages})])
    lifetime = build_context_lifetime(run)
    assert len(lifetime["components"]) == 200 and lifetime["total_components"] == 241
    assert all(component["copies"] == 1 for component in lifetime["components"])
    result = recorded_context_content(run, selected(run, "selected"))
    assert result["previous_position"] is None
    assert result["repeated"] == [{"field": "messages", "component_groups": 1, "extra_copies": 3}]
    assert result["comparison"][2] == {"field": "messages", "comparable": False, "before": None,
                                       "after": 244, "retained": None, "removed": None, "added": None}


def test_structurally_equal_values_do_not_manufacture_name_or_id_identity():
    first = {"role": "user", "content": "Equal", "id": "same"}
    reordered = {"id": "same", "content": "Equal", "role": "user"}
    changed = {"role": "user", "content": "Different", "id": "same"}
    run = attached([row("selected", 120, {"messages": [first, reordered, changed]})])
    result = recorded_context_content(run, selected(run, "selected"))
    assert result["repeated"] == [{"field": "messages", "component_groups": 1, "extra_copies": 1}]
    assert set(result["repeated"][0]) == {"field", "component_groups", "extra_copies"}


def test_scalar_words_and_nested_blocks_are_not_invented_component_instances():
    run = attached([row("selected", 120, {
        "system": "Repeated Repeated Repeated",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "A"}] * 2}],
    })])
    result = recorded_context_content(run, selected(run, "selected"))
    assert result["repeated"] == []
    assert result["comparison"][0]["after"] == result["comparison"][2]["after"] == 1


def test_comparison_uses_explicit_predecessor_not_closest_request_or_another_branch():
    run = attached([
        row("first", 10, {"messages": [message("Retained"), message("Removed")]}),
        row("sibling", 80, {"messages": [message("Sibling")]}, "first"),
        row("selected", 120, {"messages": [message("Retained"), message("Added")]}, "first"),
    ])
    result = recorded_context_content(run, selected(run, "selected"))
    assert result["previous_position"] == 10
    assert result["comparison"][2] == {"field": "messages", "comparable": True, "before": 2, "after": 2,
                                       "retained": 1, "removed": 1, "added": 1}
    assert (result["checkpoint_status"], result["checkpoints"], result["total_checkpoints"]) == ("unmapped", [], 0)


def test_recorded_checkpoint_positions_are_attributed_not_a_semantic_loss_claim():
    run = attached([row("before", 10, {"messages": [message("A"), message("B")]}),
                    row("after", 120, {"messages": [message("Summary")]}, "before")], checkpoints=(50, 70))
    result = recorded_context_content(run, selected(run, "after"))
    assert result["checkpoints"] == [50, 70] and result["total_checkpoints"] == 2
    assert result["checkpoint_status"] == "recorded" and result["comparison"][2]["removed"] == 2
    assert result["previous_position"] == 10
    assert set(result) == {"status", "comparison", "previous_position", "checkpoints", "total_checkpoints", "checkpoint_status", "repeated", "cache_annotations"}


def test_checkpoint_preview_retains_full_count_and_has_exact_canonical_positions():
    run = attached([row("before", 10, {}), row("after", 120, {}, "before")], checkpoints=range(20, 65))
    result = recorded_context_content(run, selected(run, "after"))
    assert result["checkpoints"] == list(range(20, 60))
    assert result["total_checkpoints"] == 45 and result["checkpoint_status"] == "recorded"


def test_ambiguous_checkpoint_owner_remains_unknown_with_exact_comparison():
    run = attached([row("before", 10, {"messages": [message("A")]}),
                    row("sibling", 80, {"messages": []}, "before"),
                    row("after", 120, {"messages": []}, "before")], checkpoints=(50,))
    result = recorded_context_content(run, selected(run, "after"))
    assert result["checkpoint_status"] == "ambiguous_owner"
    assert result["checkpoints"] == [] and result["total_checkpoints"] == 0
    assert result["comparison"][2]["removed"] == 1


def test_other_context_checkpoint_and_retry_boundary_do_not_gain_attribution():
    run = attached([row("before", 10, {"messages": [message("A")]}),
                    row("after", 120, {"messages": []}, "before")], checkpoints=(50,), branches={50: "other"})
    assert recorded_context_content(run, selected(run, "after"))["checkpoint_status"] == "unmapped"
    retry = attached([row("before", 120, {"messages": [message("A")]}),
                      row("after", 120, {"messages": []}, "before")])
    result = recorded_context_content(retry, selected(retry, "after"))
    assert result["previous_position"] == 120
    assert result["comparison"][2]["removed"] == 1 and result["checkpoint_status"] == "unmapped"


def test_omitted_and_redacted_fields_are_unknown_while_recorded_empty_is_zero():
    run = attached([row("before", 10, {"messages": [message("A")]}),
                    row("after", 120, {"messages": [], "system": ""}, "before", redacted_fields=["tools"])])
    result = recorded_context_content(run, selected(run, "after"))
    assert result["comparison"][0] == {"field": "system", "comparable": False, "before": None, "after": 0,
                                       "retained": None, "removed": None, "added": None}
    assert result["comparison"][1]["after"] is None
    assert result["comparison"][2] == {"field": "messages", "comparable": True, "before": 1, "after": 0,
                                       "retained": 0, "removed": 1, "added": 0}
    assert result["repeated"] == []


@pytest.mark.parametrize("body", [
    {}, {"system": "No explicit annotation"},
    {"system": [{"type": "text", "text": "A", "cache_control": {"type": "ephemeral"}}]},
    {"messages": [message("Literal cache_control text", cache_control={"type": "ephemeral"})]},
    {"parameters": {"opaque": {"cache_control": True}}},
])
def test_generic_saved_json_has_no_protocol_cache_annotation_contract(body):
    run = attached([row("selected", 120, body, provider="opaque-client-claim")])
    result = recorded_context_content(run, selected(run, "selected"))
    assert result["cache_annotations"] == {
        "status": "unavailable", "present": None, "count": None, "protocol_support": "unknown",
        "reason": "capture_profile_has_no_cache_annotation_contract",
    }


@pytest.mark.parametrize("detail", [None, {}, [], {"evidence": "estimated", "capture_basis": "recorded_client_json"},
    {"evidence": "captured", "capture_basis": "trajectory_estimate", "id": "selected", "step_position": 120},
    {"evidence": "captured", "capture_basis": "recorded_client_json", "id": "absent", "step_position": 120},
    {"evidence": "captured", "capture_basis": "recorded_client_json", "id": "selected", "step_position": 121},
    {"evidence": "captured", "capture_basis": "recorded_client_json", "id": "selected", "step_position": True},
])
def test_transcript_inferred_or_unmatched_details_never_become_saved_content(detail):
    run = attached([row("selected", 120, {"messages": [message("A")] * 2})])
    result = recorded_context_content(run, detail)
    assert result["status"] == "unavailable" and result["comparison"] == result["checkpoints"] == result["repeated"] == []
    assert result["total_checkpoints"] == 0 and result["checkpoint_status"] == "no_predecessor"
    assert result["previous_position"] is None


def test_missing_capture_is_unavailable_even_for_captured_shaped_detail():
    run = tv.Trajectory.from_steps([{"role": "assistant", "parts": [{"type": "text", "text": "A A"}]}])
    result = recorded_context_content(run, {"id": "selected", "step_position": 0,
                                           "evidence": "captured", "capture_basis": "recorded_client_json"})
    assert result["status"] == "unavailable" and result["repeated"] == []


def test_public_inspector_detail_is_only_a_selector_and_does_not_supply_counted_bodies():
    run = attached([row("selected", 120, {"messages": [message("A")] * 2})])
    detail = run.view("prompt_construction", request_id="selected", evidence_source="captured").data["selected_request"]
    detail["messages"] = [message("Forged detail")] * 30
    assert recorded_context_content(run, detail)["repeated"] == [{"field": "messages", "component_groups": 1, "extra_copies": 1}]


def test_replay_is_source_free_and_preserves_source_and_ledgers(monkeypatch):
    run = attached([row("before", 10, {"messages": [message("A")] * 3}),
                    row("after", 120, {"messages": [message("A")] * 2}, "before")], checkpoints=(50,))
    detail = selected(run, "after")
    expected = recorded_context_content(run, detail)
    original, ledger, workflow = deepcopy(run.to_dict(include_raw=True)), deepcopy(run.view("session_tasks").data), deepcopy(run.view("workflow").data)
    documents = [run.to_dict(include_raw=raw) for raw in (True, False)]

    def forbidden(*args, **kwargs):
        raise AssertionError("No source, locator, network or command access")

    for owner, name in ((builtins, "open"), (io, "open"), (Path, "open"), (Path, "read_bytes"), (Path, "read_text"),
                        (socket, "create_connection"), (socket.socket, "connect"), (subprocess, "run"), (subprocess, "Popen")):
        monkeypatch.setattr(owner, name, forbidden)
    for document in documents:
        restored = tv.Trajectory.from_dict(document)
        result = recorded_context_content(restored, detail)
        assert result == expected and restored.view("session_tasks").data == ledger and restored.view("workflow").data == workflow
        result["comparison"][0]["after"] = 999
        result["cache_annotations"]["status"] = "changed"
        assert recorded_context_content(restored, detail) == expected
    assert run.to_dict(include_raw=True) == original and run.view("session_tasks").data == ledger


def test_changed_canonical_snapshot_fails_closed_before_reading_saved_bodies():
    run = attached([row("selected", 120, {"messages": [message("A")] * 2})])
    detail = selected(run, "selected")
    run.steps[120]["parts"] = [{"type": "text", "text": "Changed canonical source"}]
    with pytest.raises(tv.RequestCaptureError) as error:
        recorded_context_content(run, detail)
    assert error.value.code == "capture_snapshot_mismatch"


def test_internal_matching_lifetime_is_reused_without_rebuilding(monkeypatch):
    run = attached([row("before", 10, {"messages": [message("A")] * 3}),
                    row("selected", 120, {"messages": [message("A")] * 2}, "before")], checkpoints=(50,))
    detail, lifetime = selected(run, "selected"), build_context_lifetime(run, request_id="selected")
    expected = recorded_context_content(run, detail)

    def forbidden(*args, **kwargs):
        raise AssertionError("Matching fresh lifetime must not be rebuilt")

    monkeypatch.setattr(content, "build_context_lifetime", forbidden)
    result = recorded_context_content(run, detail, lifetime=lifetime)
    assert result == expected
    result["comparison"][0]["after"] = 999
    assert lifetime["comparison"][0]["after"] is None
    assert recorded_context_content(run, detail, lifetime=lifetime) == expected


@pytest.mark.parametrize("reference", [None, {}, {"request_id": "before", "step_position": 10},
    {"request_id": "selected", "step_position": 121}, {"request_id": "selected", "step_position": True},
    {"request_id": "selected", "step_position": "120"}])
def test_stale_or_inexact_lifetime_selection_recomputes_normally(monkeypatch, reference):
    run = attached([row("before", 10, {"messages": [message("A")] * 3}),
                    row("selected", 120, {"messages": [message("A")] * 2}, "before")])
    detail = selected(run, "selected")
    expected = recorded_context_content(run, detail)
    calls = []

    def counted(source, *, request_id):
        calls.append((source, request_id))
        return build_context_lifetime(source, request_id=request_id)

    monkeypatch.setattr(content, "build_context_lifetime", counted)
    assert recorded_context_content(run, detail, lifetime={"selected_request": reference}) == expected
    assert calls == [(run, "selected")]


def test_matching_internal_lifetime_never_bypasses_current_snapshot_pin():
    run = attached([row("selected", 120, {"messages": [message("A")] * 2})])
    detail, lifetime = selected(run, "selected"), build_context_lifetime(run)
    run.steps[120]["parts"] = [{"type": "text", "text": "Changed canonical source"}]
    with pytest.raises(tv.RequestCaptureError) as error:
        recorded_context_content(run, detail, lifetime=lifetime)
    assert error.value.code == "capture_snapshot_mismatch"
