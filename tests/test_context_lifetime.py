"""Exact saved-value presence, multiplicity and attributable boundary oracles."""
from __future__ import annotations

import builtins
import copy
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import urllib.request

from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.context_lifetime import build_context_lifetime
from test_view_schemas import _strict


def steps(count=12):
    return [{"index": 7, "role": "assistant", "session_id": "root", "source_path": "/controlled/root.jsonl",
             "text_preview": str(position)} for position in range(count)]


def message(text, **extra):
    return {"role": "user", "content": text, **extra}


def record(identifier, position, body, previous=None, **extra):
    return {"request_id": identifier, "canonical_position": position, "body": body,
            **({"previous_request_id": previous} if previous is not None else {}), **extra}


def attached(records, source_steps=None):
    base = tv.Trajectory.from_steps(steps() if source_steps is None else source_steps,
                                   format="opencode", sha256="b" * 64)
    capture = {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
               "capture_id": "context-example", "source": {"snapshot_sha256": base.request_capture_snapshot_sha256,
                                                           "step_count": len(base.steps)}, "requests": records}
    return base.with_request_capture(capture)


def checked(run, request_id=None):
    view = run.view("context_lifetime", **({"request_id": request_id} if request_id is not None else {}))
    document = json.loads(view.to_json())
    Draft202012Validator(_strict(tv.view_schema("context_lifetime"))).validate(document)
    assert document["data"] == build_context_lifetime(run, request_id=request_id)
    for row in document["data"]["components"]:
        assert row["present_boundaries"] + row["absent_boundaries"] + row["unknown_boundaries"] == document["data"]["history_boundaries"]
        assert row["consecutive_observed_boundaries"] <= row["present_boundaries"]
    for row in document["data"]["comparison"]:
        if row["comparable"]:
            assert row["retained"] + row["removed"] == row["before"]
            assert row["retained"] + row["added"] == row["after"]
    return document["data"]


def field_comparison(data, name):
    return next(row for row in data["comparison"] if row["field"] == name)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def test_public_schema_and_catalog_metadata_match_exact_contract():
    schema = tv.view_schema("context_lifetime")
    Draft202012Validator.check_schema(schema)
    view = tv.Trajectory.from_steps([{"role": "user"}]).view("context_lifetime")
    assert (schema["title"], schema["description"]) == (view.title, view.description)
    assert (view.id, view.kind) == ("context_lifetime", "table")
    assert schema["properties"]["schema_version"]["const"] == tv.VIEWS_SCHEMA_VERSION
    Draft202012Validator(schema).validate(view.to_dict())


def test_no_capture_is_unavailable_and_raw_private_metadata_cannot_enable_it():
    exported = tv.Trajectory.from_steps(steps()).to_dict()
    exported["raw"] = {"request_capture": {"requests": []}}
    run = tv.Trajectory.from_dict(exported)
    data = checked(run)
    assert data == {"available": False, "reason": "no_saved_client_requests", "selected_request": None,
                    "previous_request": None, "history_boundaries": 0, "earlier_history_omitted": False,
                    "components": [], "total_components": 0, "comparison": [], "checkpoints": [],
                    "total_checkpoints": 0, "checkpoint_status": "no_predecessor"}
    assert run.view("context_lifetime").availability["status"] == "unavailable"


def test_duplicate_values_have_multiplicity_without_inventing_instance_identity():
    a, b = message("A"), message("B")
    run = attached([record("one", 1, {"messages": [a, a, b]}),
                    record("two", 3, {"messages": [a, b]}, "one")])
    before = checked(run, "one")
    current = checked(run)
    assert before["total_components"] == current["total_components"] == 2
    assert sorted(row["copies"] for row in before["components"]) == [1, 2]
    assert field_comparison(current, "messages") == {"field": "messages", "comparable": True,
        "before": 3, "after": 2, "retained": 2, "removed": 1, "added": 0}
    assert all(row["present_boundaries"] == row["consecutive_observed_boundaries"] == 2 for row in current["components"])
    assert not any("logical_id" in row or "instance_id" in row for row in current["components"])


def test_equal_text_with_different_recorded_objects_is_not_collapsed():
    first, second = message("Same", id="one"), message("Same", id="two")
    data = checked(attached([record("r", 1, {"messages": [first, second]})]))
    assert data["total_components"] == 2
    assert {row["content_hash"] for row in data["components"]} == {digest(first), digest(second)}


@pytest.mark.parametrize("middle", ["omitted", "redacted", "recorded_empty"])
def test_unknown_and_recorded_absence_break_consecutive_observations_differently(middle):
    a = message("A")
    body = {"messages": []} if middle == "recorded_empty" else {}
    extra = {"redacted_fields": ["messages"]} if middle == "redacted" else {}
    run = attached([record("one", 1, {"messages": [a]}), record("two", 3, body, "one", **extra),
                    record("three", 5, {"messages": [a]}, "two")])
    data = checked(run)
    row, = data["components"]
    assert row["present_boundaries"] == 2 and row["consecutive_observed_boundaries"] == 1
    assert row["first_observed"] == {"request_id": "one", "step_position": 1}
    assert (row["absent_boundaries"], row["unknown_boundaries"]) == ((1, 0) if middle == "recorded_empty" else (0, 1))
    prior = checked(run, "two")
    assert prior["total_components"] == 0
    comparison = field_comparison(prior, "messages")
    assert comparison["after"] == (0 if middle == "recorded_empty" else None)
    assert comparison["removed"] == (1 if middle == "recorded_empty" else None)


def test_current_unknown_field_cannot_report_old_components_removed():
    run = attached([record("one", 1, {"system": "Old rules", "messages": [message("A")]}),
                    record("two", 3, {"system": "Current rules"}, "one", redacted_fields=["messages"])])
    data = checked(run)
    assert all(row["field"] != "messages" for row in data["components"])
    assert field_comparison(data, "messages") == {"field": "messages", "comparable": False,
        "before": 1, "after": None, "retained": None, "removed": None, "added": None}
    assert field_comparison(data, "system")["removed"] == field_comparison(data, "system")["added"] == 1


def test_recorded_empty_string_and_array_are_known_empty_not_missing():
    data = checked(attached([record("one", 1, {"system": "Old", "messages": [message("A")], "tools": [{"name": "read"}]}),
                             record("two", 3, {"system": "", "messages": [], "tools": []}, "one")]))
    assert data["components"] == [] and data["total_components"] == 0
    for row in data["comparison"]:
        assert row["comparable"] and row["before"] == row["removed"] == 1
        assert row["after"] == row["retained"] == row["added"] == 0


def test_json_type_differences_are_real_versions_and_order_is_not_membership_loss():
    values = [message({"flag": False}), message({"flag": 0})]
    data = checked(attached([record("one", 1, {"messages": [values[0]]}),
                             record("two", 3, {"messages": [values[1]]}, "one")]))
    assert field_comparison(data, "messages")["retained"] == 0
    assert field_comparison(data, "messages")["removed"] == field_comparison(data, "messages")["added"] == 1
    data = checked(attached([record("one", 1, {"messages": values}),
                             record("two", 3, {"messages": list(reversed(values))}, "one")]))
    assert field_comparison(data, "messages")["retained"] == 2
    assert field_comparison(data, "messages")["removed"] == field_comparison(data, "messages")["added"] == 0


def test_explicit_predecessor_fork_never_uses_sibling_body_or_catalog_neighbor():
    common, private, current = message("Common"), message("Sibling only"), message("Selected")
    run = attached([record("root", 1, {"messages": [common]}),
                    record("sibling", 3, {"messages": [common, private]}, "root"),
                    record("selected", 5, {"messages": [common, current]}, "root")])
    data = checked(run)
    assert data["history_boundaries"] == 2 and data["previous_request"] == {"request_id": "root", "step_position": 1}
    assert {row["content_hash"] for row in data["components"]} == {digest(common), digest(current)}
    assert field_comparison(data, "messages")["before"] == 1


def test_missing_predecessor_does_not_use_same_branch_neighbor_or_claim_no_checkpoints():
    source = steps()
    source[2].update(role="compaction", is_compaction_checkpoint=True)
    run = attached([record("one", 1, {"messages": [message("A")]}, branch_id="declared"),
                    record("two", 3, {"messages": [message("B")]}, branch_id="declared")], source)
    data = checked(run)
    assert data["history_boundaries"] == 1 and data["previous_request"] is None
    assert data["checkpoint_status"] == "no_predecessor" and data["total_checkpoints"] == 0
    assert all(row["retained"] is None for row in data["comparison"])


def test_repeated_calls_at_one_canonical_position_are_separate_boundaries():
    run = attached([record("attempt-one", 3, {"messages": [message("A")]}),
                    record("attempt-two", 3, {"messages": [message("A")]}, "attempt-one")])
    data = checked(run)
    assert data["history_boundaries"] == 2 and data["components"][0]["present_boundaries"] == 2
    assert data["selected_request"]["step_position"] == data["previous_request"]["step_position"] == 3
    assert data["checkpoint_status"] == "none_observed"
    assert not any(key in data for key in ("tokens", "cache_tokens", "cost", "semantic_loss"))


def test_compound_checkpoints_and_summary_body_have_literal_retention_without_semantic_loss_claim():
    source = steps()
    source[2].update(role="compaction", is_compaction_checkpoint=True)
    source[4].update(role="compaction", message_type="compaction")
    keep = message("Keep")
    run = attached([record("before", 1, {"messages": [message("Old A"), message("Old B"), keep]}),
                    record("after", 7, {"messages": [message("Recorded summary"), keep]}, "before")], source)
    data = checked(run)
    assert data["checkpoints"] == [{"step_position": 2}, {"step_position": 4}]
    assert data["total_checkpoints"] == 2 and data["checkpoint_status"] == "recorded"
    assert field_comparison(data, "messages") == {"field": "messages", "comparable": True,
        "before": 3, "after": 2, "retained": 1, "removed": 2, "added": 1}
    assert "loss" not in json.dumps(data)


def test_other_branch_child_and_copied_checkpoints_cannot_be_attributed_to_main():
    source = steps()
    source[2].update(role="compaction", is_compaction_checkpoint=True, branch_id="sibling")
    source[3].update(role="compaction", is_compaction_checkpoint=True, is_sub_agent=True, agent="child")
    source[4].update(role="compaction", is_compaction_checkpoint=True, _atif={"is_copied_context": True})
    data = checked(attached([record("before", 1, {"messages": []}), record("after", 7, {"messages": []}, "before")], source))
    assert data["checkpoints"] == [] and data["total_checkpoints"] == 0
    assert data["checkpoint_status"] == "none_observed"


@pytest.mark.parametrize("checkpoint", [False, True])
def test_indistinguishable_declared_branches_leave_only_observed_checkpoint_ownership_unknown(checkpoint):
    source = steps()
    if checkpoint:
        source[2].update(role="compaction", is_compaction_checkpoint=True)
    run = attached([record("a-before", 1, {"messages": []}, branch_id="a"),
                    record("a-after", 5, {"messages": []}, "a-before", branch_id="a"),
                    record("other", 7, {"messages": []}, branch_id="b")], source)
    data = checked(run, "a-after")
    assert data["checkpoint_status"] == ("ambiguous_owner" if checkpoint else "none_observed")
    assert data["checkpoints"] == []
    assert data["total_checkpoints"] == 0


def test_distinct_child_session_checkpoint_mode_label_does_not_hide_a_known_owner():
    source = steps()
    for position in (1, 2, 3):
        source[position].update(session_id="child", parent_session_id="root", is_sub_agent=True,
                                agent="compaction" if position == 2 else "worker", source_path="/controlled/child.jsonl")
    source[2].update(role="compaction", is_compaction_checkpoint=True)
    data = checked(attached([record("before", 1, {"messages": []}), record("after", 3, {"messages": []}, "before")], source))
    assert data["checkpoint_status"] == "recorded"
    assert data["checkpoints"] == [{"step_position": 2}]


def test_explicit_native_compaction_part_is_a_checkpoint_without_inferred_occupancy_drop():
    source = steps()
    source[2].update(role="user", parts=[{"type": "compaction", "summary": "Recorded summary"}])
    data = checked(attached([record("before", 1, {"messages": [message("Old")]}),
                             record("after", 3, {"messages": [message("Summary")]}, "before")], source))
    assert data["checkpoint_status"] == "recorded" and data["checkpoints"] == [{"step_position": 2}]


@pytest.mark.parametrize("checkpoint", [False, True])
def test_interposed_sibling_fork_makes_only_a_real_checkpoint_owner_ambiguous(checkpoint):
    source = steps()
    if checkpoint:
        source[4].update(role="compaction", is_compaction_checkpoint=True)
    run = attached([record("root", 1, {"messages": [message("A")]}),
                    record("sibling", 3, {"messages": [message("Sibling")]}, "root"),
                    record("selected", 5, {"messages": [message("Selected")]}, "root")], source)
    data = checked(run)
    assert data["history_boundaries"] == 2 and data["previous_request"]["request_id"] == "root"
    assert data["checkpoint_status"] == ("ambiguous_owner" if checkpoint else "none_observed")
    assert data["total_checkpoints"] == 0 and data["checkpoints"] == []


def test_component_history_and_checkpoint_projection_limits_are_explicit():
    records = [record(f"r{position}", position, {"messages": [message("Retained")]},
                      f"r{position-1}" if position else None) for position in range(205)]
    data = checked(attached(records, steps(205)))
    assert data["history_boundaries"] == 200 and data["earlier_history_omitted"]
    assert data["components"][0]["first_observed"] == {"request_id": "r5", "step_position": 5}
    assert data["components"][0]["present_boundaries"] == data["components"][0]["consecutive_observed_boundaries"] == 200
    data = checked(attached([record("r", 1, {"messages": [message(str(index)) for index in range(240)]})]))
    assert data["total_components"] == 240 and len(data["components"]) == 200
    source = steps(47)
    for position in range(1, 46):
        source[position].update(role="compaction", is_compaction_checkpoint=True)
    data = checked(attached([record("before", 0, {}), record("after", 46, {}, "before")], source))
    assert data["checkpoint_status"] == "recorded" and data["total_checkpoints"] == 45
    assert len(data["checkpoints"]) == 40


def test_full_and_lightweight_source_free_replay_and_return_mutation_are_isolated(monkeypatch):
    run = attached([record("first", 1, {"messages": [message("Recorded")]}),
                    record("last", 9, {"messages": [message("Recorded")]}, "first")])
    expected = checked(run)
    exports = [run.to_dict(include_raw=raw) for raw in (True, False)]
    def forbidden(*args, **kwargs):
        raise AssertionError("Unexpected source/network/process action")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    for exported in exports:
        restored = tv.Trajectory.from_dict(json.loads(json.dumps(exported)))
        assert restored.view("context_lifetime").data == expected
        changed = restored.view("context_lifetime").data
        changed["components"][0]["copies"] = 99
        assert restored.view("context_lifetime").data == expected


def test_unchanged_source_usage_and_stale_capture_fail_closed():
    run = attached([record("r", 1, {"messages": [message("Input")]})])
    before = copy.deepcopy((run.steps, run.metrics))
    checked(run)
    assert (run.steps, run.metrics) == before
    run.steps[1]["text_preview"] += " changed"
    with pytest.raises(tv.RequestCaptureError) as caught:
        run.view("context_lifetime")
    assert caught.value.code == "capture_snapshot_mismatch"


@pytest.mark.parametrize("request_id,exception", [("absent", ValueError), (True, TypeError), (1, TypeError)])
def test_invalid_selection_has_no_silent_fallback(request_id, exception):
    run = attached([record("r", 1, {"messages": []})])
    with pytest.raises(exception):
        run.view("context_lifetime", request_id=request_id)


def test_strict_schema_rejects_unknown_counts_and_invalid_checkpoint_status():
    run = attached([record("r", 1, {"messages": [message("Known")]}), record("s", 3, {"messages": []}, "r")])
    document = run.view("context_lifetime").to_dict()
    validator = Draft202012Validator(tv.view_schema("context_lifetime"))
    for mutate in (lambda value: value["data"].update(unexpected=1),
                   lambda value: value["data"].update(history_boundaries=-1),
                   lambda value: value["data"].update(checkpoint_status="guessed"),
                   lambda value: value["data"].update(checkpoint_status="recorded"),
                   lambda value: value["data"]["comparison"][0].update(comparable=True, before=None)):
        changed = copy.deepcopy(document)
        mutate(changed)
        assert not validator.is_valid(changed)
