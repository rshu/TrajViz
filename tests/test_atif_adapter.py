"""ATIF mapping keeps turns, source evidence and embedded scopes distinct."""

from __future__ import annotations

from copy import deepcopy
import json

import pytest

from agent_trajviz.insight.formats import atif
from agent_trajviz.insight.parser import complete_steps


def document(*steps, **extra):
    return {"schema_version": "ATIF-v1.8", "agent": {"name": "Fixture agent", "version": "1"},
            "steps": list(steps) or [{"step_id": 1, "source": "user", "message": "Inspect the recorded task"}], **extra}


def agent_step(position=1, *, message="Recorded response", **extra):
    return {"step_id": position, "source": "agent", "message": message, **extra}


def tool(identity="call-1"):
    return {"tool_call_id": identity, "function_name": "read_file", "arguments": {}}


def imported(value):
    converted = atif.convert_atif(value, source_path="/inert/session.json")
    assert "_error" not in converted, converted
    return converted, complete_steps(converted["_atif_parsed_steps"])


def test_one_native_turn_keeps_native_ids_zero_usage_and_source_snapshot():
    raw = document(agent_step(metrics={"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}),
                   session_id="run-shared", trajectory_id="root")
    before = deepcopy(raw)
    converted, [step] = imported(raw)
    assert raw == before and converted["_atif_document"] == before
    raw["steps"][0]["message"] = "changed after import"
    assert converted["_atif_document"] == before
    assert step["session_id"] == "run-shared" and step["thread_id"] == "atif:root"
    assert step["_atif"]["native_step_id"] == 1 and step["_atif"]["step_pointer"] == "/steps/0"
    assert step["tokens"]["total"] == 0 and step["field_evidence"]["tokens.total"]["status"] == "derived"
    assert step["field_evidence"]["tokens.input"]["status"] == "observed"
    refs = step["field_evidence"]["tokens.input"]["source_refs"]
    assert refs[0]["json_pointer"] == "/steps/0/metrics/prompt_tokens"
    assert refs[0]["session_id"] == "run-shared" and refs[0]["trajectory_id"] == "root"


def test_cache_subset_and_partial_usage_do_not_invent_totals_or_reasoning():
    _, [step] = imported(document(agent_step(metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 40})))
    assert step["tokens"]["total"] == 140 and step["tokens"]["input"] == 100
    assert step["tokens"]["cache_read"] == 40
    assert step["field_evidence"]["tokens.reasoning"]["status"] == "unavailable"
    _, [partial] = imported(document(agent_step(metrics={"prompt_tokens": 100})))
    assert partial["tokens"]["total"] == 0
    assert partial["field_evidence"]["tokens.total"]["status"] == "unavailable"
    assert partial["field_evidence"]["tokens.cache_read"]["status"] == "unavailable"


@pytest.mark.parametrize("metrics", [
    {"prompt_tokens": 10**1000}, {"prompt_tokens": 10**308, "completion_tokens": 10**308},
    {"prompt_tokens": 4, "cached_tokens": 5}, {"completion_tokens": True}, {"cached_tokens": -1},
])
def test_invalid_or_unrepresentable_usage_returns_an_explicit_error(metrics):
    converted = atif.convert_atif(document(agent_step(metrics=metrics)))
    assert converted["_error_code"] == "invalid_atif" and "_atif_parsed_steps" not in converted


def test_multiple_reordered_observations_keep_calls_and_unlinked_results():
    raw = document(agent_step(tool_calls=[tool("a"), tool("b")], observation={"results": [
        {"source_call_id": "b", "content": "second call"},
        {"source_call_id": "a", "content": "first"},
        {"source_call_id": "a", "content": "continued"},
        {"content": "unlinked environment notice"},
    ]}))
    _, [step] = imported(raw)
    a, b = step["tool_calls"]
    assert a["output"] == "first\ncontinued" and b["output"] == "second call"
    assert a["metadata"]["field_evidence"]["tool_outputs"]["status"] == "derived"
    assert b["metadata"]["field_evidence"]["tool_outputs"]["status"] == "observed"
    assert len([part for part in step["parts"] if part["type"] == "observation"]) == 4
    assert all(call["status"] == "unknown" for call in (a, b))
    assert all(call["metadata"]["field_evidence"]["tool_outcomes"]["status"] == "unavailable" for call in (a, b))


@pytest.mark.parametrize("content,status", [(None, "unavailable"), ("", "observed"), ([], "derived")])
def test_missing_empty_and_projected_empty_tool_results_are_distinct(content, status):
    _, [step] = imported(document(agent_step(tool_calls=[tool()], observation={"results": [
        {"source_call_id": "call-1", "content": content},
    ]})))
    [call] = step["tool_calls"]
    assert call["input"] == {} and call["output"] == ""
    assert call["metadata"]["field_evidence"]["tool_inputs"]["status"] == "observed"
    assert call["metadata"]["field_evidence"]["tool_outputs"]["status"] == status
    assert call["metadata"]["_atif"]["native_call_id"] == "call-1"


def test_observation_cannot_match_a_call_in_another_step_or_a_duplicate_id():
    raw = document(agent_step(tool_calls=[tool()]), agent_step(2, observation={"results": [
        {"source_call_id": "call-1", "content": "wrong step"},
    ]}))
    assert atif.convert_atif(raw)["_error_code"] == "invalid_atif"
    assert atif.convert_atif(document(agent_step(tool_calls=[tool(), tool()])))["_error_code"] == "invalid_atif"


def test_embedded_session_ids_are_not_document_ids_and_only_explicit_calls_create_ownership():
    children = [document(agent_step(), session_id="same-run", trajectory_id=identity) for identity in ("a", "b")]
    raw = document(agent_step(tool_calls=[tool()], observation={"results": [
        {"source_call_id": "call-1", "subagent_trajectory_ref": [{"trajectory_id": "b"}]},
    ]}), session_id="same-run", trajectory_id="root", subagent_trajectories=children)
    _, steps = imported(raw)
    root, b, a = steps  # The launched child follows its launching row.
    assert root["session_id"] == a["session_id"] == b["session_id"] == "same-run"
    assert a["agent"] != b["agent"] and a["thread_id"] != b["thread_id"]
    assert "parent_agent_id" in a and a["parent_agent_id"] == ""
    assert "_spawn_call_id" not in a and b["_spawn_call_id"] == "call-1"
    assert b["parent_id"] == root["id"]
    assert b["field_evidence"]["text"]["source_refs"][0]["json_pointer"] == "/subagent_trajectories/1/steps/0/message"


def test_embedded_children_follow_their_unique_launch_row():
    def launch(position, *children):
        return agent_step(position, tool_calls=[tool(f"launch-{child}") for child in children], observation={
            "results": [{"source_call_id": f"launch-{child}", "subagent_trajectory_ref": [{"trajectory_id": child}]}
                        for child in children]})

    grandchild = document(agent_step(), agent_step(2), trajectory_id="g")
    launched = document(launch(1, "g"), agent_step(2), trajectory_id="b", subagent_trajectories=[grandchild])
    raw = document({"step_id": 1, "source": "user", "message": "Delegate the review"}, launch(2, "b", "c"),
                   agent_step(3), trajectory_id="root", subagent_trajectories=[
                       document(agent_step(), agent_step(2), trajectory_id="a"), launched,
                       document(agent_step(), trajectory_id="c")])
    converted, steps = imported(raw)
    # Truncating the flattened rows must drop the latest work, not every
    # delegated document: a launched child follows its launching row.
    assert [f"{step['_atif']['trajectory_id']}:{step['_atif']['native_step_id']}" for step in steps] == [
        "root:1", "root:2", "b:1", "g:1", "g:2", "b:2", "c:1", "root:3", "a:1", "a:2"]
    assert [step["index"] for step in steps] == list(range(10))
    expected = {(entry["document_pointer"], number) for entry in converted["_atif_documents"]
                for number in range(1, entry["steps"] + 1)}
    assert sorted((step["_atif"]["document_pointer"], step["_atif"]["native_step_id"]) for step in steps) == sorted(expected)
    for step in steps:
        assert step["raw_index"] == step["_atif"]["native_step_id"] - 1
        assert step["_atif"]["step_pointer"] == f"{step['_atif']['document_pointer']}/steps/{step['raw_index']}"
    by_identity = {step["_atif"]["trajectory_id"]: step for step in steps}
    assert by_identity["b"]["parent_id"] == by_identity["c"]["parent_id"] == "atif:root:step:2"
    assert by_identity["g"]["parent_id"] == "atif:/subagent_trajectories/1:step:1"
    assert "_spawn_call_id" not in by_identity["a"]


def test_children_without_a_unique_call_link_follow_their_first_referencing_row():
    def referencing(position, child, *call_ids, linked=True):
        return agent_step(position, tool_calls=[tool(identity) for identity in call_ids], observation={"results": [
            {"subagent_trajectory_ref": [{"trajectory_id": child}], **({"source_call_id": identity} if linked else {})}
            for identity in call_ids]})

    raw = document({"step_id": 1, "source": "user", "message": "Delegate the reviews"},
                   referencing(2, "unlinked", "launch", linked=False), referencing(3, "twice", "first", "second"),
                   referencing(4, "repeated", "early"), agent_step(5), referencing(6, "repeated", "late"), agent_step(7),
                   trajectory_id="root", subagent_trajectories=[
                       document(agent_step(), trajectory_id=identity)
                       for identity in ("unreferenced", "unlinked", "twice", "repeated")])
    converted, steps = imported(raw)
    # A recorded reference places a child even when no single call owns it,
    # so a step window keeps early delegated work. Only a child its parent
    # never references has no recorded position and still trails.
    assert [f"{step['_atif']['trajectory_id']}:{step['_atif']['native_step_id']}" for step in steps] == [
        "root:1", "root:2", "unlinked:1", "root:3", "twice:1", "root:4", "repeated:1", "root:5", "root:6", "root:7",
        "unreferenced:1"]
    assert [step["index"] for step in steps] == list(range(11))
    # Placement claims no launch: ownership still needs one call-linked launch.
    children = [step for step in steps if step["is_sub_agent"]]
    assert len(children) == 4
    assert not any("_spawn_call_id" in step or step.get("parent_id") for step in children)
    assert not any("launch_parent_step_id" in step["_atif"] for step in children)
    assert any("multiple possible launch" in warning for warning in converted["_load_warnings"])


def test_a_unique_launch_places_its_child_despite_an_earlier_unlinked_reference():
    reference = {"subagent_trajectory_ref": [{"trajectory_id": "child"}]}
    raw = document(agent_step(1, observation={"results": [reference]}), agent_step(2),
                   agent_step(3, tool_calls=[tool("launch")], observation={"results": [
                       {"source_call_id": "launch", **reference}]}), agent_step(4),
                   trajectory_id="root", subagent_trajectories=[document(agent_step(), trajectory_id="child")])
    _, steps = imported(raw)
    assert [f"{step['_atif']['trajectory_id']}:{step['_atif']['native_step_id']}" for step in steps] == [
        "root:1", "root:2", "root:3", "child:1", "root:4"]
    # The child follows the row that owns it, so its launch link points back.
    assert steps[3]["parent_id"] == steps[2]["id"] and steps[3]["_spawn_call_id"] == "launch"


def test_ambiguous_child_launches_remain_unassigned_and_repeated_identical_refs_are_safe():
    refs = [{"trajectory_id": "child"}, {"trajectory_id": "child"}]
    child = document(agent_step(), trajectory_id="child")
    raw = document(agent_step(tool_calls=[tool()], observation={"results": [
        {"source_call_id": "call-1", "subagent_trajectory_ref": refs},
    ]}), subagent_trajectories=[child])
    _, [_, step] = imported(raw)
    assert step["_spawn_call_id"] == "call-1"
    raw["steps"].append(agent_step(2, tool_calls=[tool("call-2")], observation={"results": [
        {"source_call_id": "call-2", "subagent_trajectory_ref": refs},
    ]}))
    converted, steps = imported(raw)
    [step] = [step for step in steps if step["is_sub_agent"]]
    assert "_spawn_call_id" not in step and not step.get("parent_id")
    assert any("multiple possible launch" in warning for warning in converted["_load_warnings"])


def test_nested_trajectory_ids_can_repeat_in_different_document_scopes():
    grandchild = document(agent_step(), trajectory_id="repeat")
    child = document(agent_step(), trajectory_id="repeat", subagent_trajectories=[grandchild])
    _, steps = imported(document(agent_step(), trajectory_id="repeat", subagent_trajectories=[child]))
    assert len({step["thread_id"] for step in steps}) == 3
    assert all(step["_atif"]["trajectory_id"] == "repeat" for step in steps)


def test_multimodal_content_stays_ordered_and_media_or_external_refs_never_open(monkeypatch):
    def refuse_open(*_args, **_kwargs):
        raise AssertionError("ATIF references are inert")

    monkeypatch.setattr("builtins.open", refuse_open)
    monkeypatch.setattr("io.open", refuse_open)
    content = [{"type": "text", "text": "Inspect this"},
               {"type": "image", "source": {"media_type": "image/png", "path": "/never-open/image.png"}},
               {"type": "audio", "source": {"media_type": "audio/mp3", "path": "https://invalid.example/a.mp3", "duration_sec": 0}}]
    raw = document(agent_step(message=content, tool_calls=[tool()], observation={"results": [
        {"source_call_id": "call-1", "content": content, "subagent_trajectory_ref": [{"trajectory_path": "../child.json"}]},
    ]}), continued_trajectory_ref="https://invalid.example/continued.json")
    converted, [step] = imported(raw)
    assert [part["type"] for part in step["parts"][:3]] == ["text", "image", "audio"]
    [call] = step["tool_calls"]
    assert call["output"] == "Inspect this" and call["metadata"]["field_evidence"]["tool_outputs"]["status"] == "partial"
    assert converted["_atif_document"] == raw


def test_single_and_naive_timestamps_do_not_create_durations():
    _, steps = imported(document(agent_step(timestamp="2026-11-30T10:00:00Z"),
                                 agent_step(2, timestamp="2026-11-30T10:01:00")))
    assert steps[0]["time_created_ms"] is not None and steps[1]["time_created_ms"] is None
    assert all(step["duration"] is None and step["field_evidence"]["duration"]["status"] == "unavailable" for step in steps)


def test_llm_call_count_and_copied_context_are_preserved_without_splitting_steps():
    raw = document(agent_step(llm_call_count=0, tool_calls=[tool()]),
                   agent_step(2, llm_call_count=3, metrics={"prompt_tokens": 10, "completion_tokens": 4}),
                   {"step_id": 3, "source": "user", "message": "Prior context", "is_copied_context": True})
    _, steps = imported(raw)
    assert len(steps) == 3 and [step["_atif"]["llm_call_count"] for step in steps] == [0, 3, None]
    assert steps[-1]["_atif"]["is_copied_context"] is True
    raw["steps"][0]["metrics"] = {}
    assert atif.convert_atif(raw)["_error_code"] == "invalid_atif"


def test_root_and_child_aggregates_are_not_allocated_to_steps_or_added_together():
    child = document(agent_step(), trajectory_id="child", final_metrics={"total_cost_usd": 2})
    raw = document(agent_step(), final_metrics={"total_prompt_tokens": 100, "total_cost_usd": 4},
                   subagent_trajectories=[child])
    converted, steps = imported(raw)
    assert all(step["tokens"]["total"] == 0 for step in steps)
    assert converted["metadata"]["reported_final_metrics"]["total_cost_usd"] == 4
    assert converted["_atif_documents"][1]["final_metrics"]["total_cost_usd"] == 2
    assert all(step["field_evidence"]["tokens.total"]["status"] == "unavailable" for step in steps)


@pytest.mark.parametrize("version", atif.SUPPORTED_VERSIONS)
def test_supported_version_labels_import_plain_text(version):
    raw = document()
    raw["schema_version"] = version
    assert "_error" not in atif.convert_atif(raw)


def test_legacy_session_only_child_refs_are_retained_but_never_resolved_by_session():
    raw = document(agent_step(observation={"results": [{"subagent_trajectory_ref": [{"session_id": "same-run"}]}]}))
    assert atif.convert_atif(raw)["_error_code"] == "invalid_atif"
    raw["schema_version"] = "ATIF-v1.6"
    converted, [step] = imported(raw)
    assert "_spawn_call_id" not in step
    assert any("Legacy ATIF" in warning for warning in converted["_load_warnings"])


@pytest.mark.parametrize("limit", ["MAX_DOCUMENTS", "MAX_EMBEDDED_DEPTH", "MAX_STEPS", "MAX_JSON_NODES", "MAX_JSON_BYTES"])
def test_import_limits_reject_without_truncated_success(monkeypatch, limit):
    raw = document(agent_step(), subagent_trajectories=[document(agent_step(), trajectory_id="child")])
    monkeypatch.setattr(atif, limit, 0 if limit == "MAX_EMBEDDED_DEPTH" else 1)
    result = atif.convert_atif(raw)
    assert result["_error_code"] == "size_limit" and "_atif_parsed_steps" not in result


def _json_nodes(value):
    if isinstance(value, dict):
        return 1 + sum(_json_nodes(child) for child in value.values())
    if isinstance(value, list):
        return 1 + sum(_json_nodes(child) for child in value)
    return 1


def test_step_token_array_items_are_exempt_from_the_node_budget_but_all_other_nodes_count(monkeypatch):
    child = document(agent_step(metrics={"prompt_token_ids": [7] * 300}), trajectory_id="child")
    raw = document(agent_step(llm_call_count=1, metrics={
        "prompt_token_ids": list(range(500)), "completion_token_ids": [1, 2], "logprobs": [-0.5, 0.0]}),
        subagent_trajectories=[child])
    structure = _json_nodes(raw) - (500 + 2 + 2 + 300)
    monkeypatch.setattr(atif, "MAX_JSON_NODES", structure)
    converted, steps = imported(raw)
    assert converted["_atif_document"] == raw
    assert [step["_atif"]["token_array_lengths"] for step in steps] == [
        {"prompt_token_ids": 500, "completion_token_ids": 2, "logprobs": 2}, {"prompt_token_ids": 300}]
    assert all(not {"prompt_token_ids", "completion_token_ids", "logprobs"} & set(step["_atif"]["metrics"])
               for step in steps)
    monkeypatch.setattr(atif, "MAX_JSON_NODES", structure - 1)
    result = atif.convert_atif(raw)
    assert result["_error_code"] == "size_limit" and "JSON items" in result["_error"]


@pytest.mark.parametrize("placement", ["nested_in_token_array", "step_extra", "metrics_extra", "document_extra"])
def test_only_top_level_step_token_array_items_are_exempt_from_the_node_budget(monkeypatch, placement):
    items = [0] * 100
    step = agent_step()
    raw = document(step)
    if placement == "nested_in_token_array":
        step["metrics"] = {"prompt_token_ids": [items]}
    elif placement == "step_extra":
        step["extra"] = {"prompt_token_ids": items}
    elif placement == "metrics_extra":
        step["metrics"] = {"extra": {"prompt_token_ids": items}}
    else:
        raw["extra"] = {"steps": [{"metrics": {"prompt_token_ids": items}}]}
    monkeypatch.setattr(atif, "MAX_JSON_NODES", _json_nodes(raw) - len(items))
    result = atif.convert_atif(raw)
    assert result["_error_code"] == "size_limit" and "_atif_parsed_steps" not in result


def test_token_array_bytes_still_count_toward_the_exact_byte_budget(monkeypatch):
    raw = document(agent_step(metrics={"prompt_token_ids": list(range(1_000)), "logprobs": [-1.5] * 100}))
    encoded = len(json.dumps(raw))
    monkeypatch.setattr(atif, "MAX_JSON_BYTES", encoded - 1)
    result = atif.convert_atif(raw)
    assert result["_error_code"] == "size_limit" and "encoded JSON bytes" in result["_error"]
    monkeypatch.setattr(atif, "MAX_JSON_BYTES", encoded)
    imported(raw)


@pytest.mark.parametrize("key,values,position,message", [
    ("prompt_token_ids", [1, -2], 1, "expected a nonnegative integer"),
    ("prompt_token_ids", [0, 1.0], 1, "expected a nonnegative integer"),
    ("completion_token_ids", [True], 0, "expected a nonnegative integer"),
    ("completion_token_ids", [3, [4]], 1, "expected a nonnegative integer"),
    ("prompt_token_ids", [5, 10**400], 1, "expected a finite nonnegative number"),
    ("logprobs", [-0.5, "x"], 1, "expected a finite number"),
    ("logprobs", [False], 0, "expected a finite number"),
    ("logprobs", [0.0, -(10**400)], 1, "expected a finite number"),
])
def test_invalid_token_array_elements_keep_their_exact_pointer(key, values, position, message):
    result = atif.convert_atif(document(agent_step(metrics={key: values})))
    assert result["_error_code"] == "invalid_atif" and "_atif_parsed_steps" not in result
    assert result["_error"] == f"ATIF /steps/0/metrics/{key}/{position}: {message}"


def test_valid_token_arrays_keep_lengths_and_empty_or_null_arrays_stay_distinct():
    raw = document(agent_step(metrics={"prompt_token_ids": [], "completion_token_ids": None,
                                       "logprobs": [-1, 0, -0.25], "prompt_tokens": 3}))
    converted, [step] = imported(raw)
    assert step["_atif"]["token_array_lengths"] == {"prompt_token_ids": 0, "logprobs": 3}
    assert step["_atif"]["metrics"] == {"prompt_tokens": 3}
    assert converted["_atif_document"]["steps"][0]["metrics"] == raw["steps"][0]["metrics"]


def test_sidecar_claims_remain_source_data_and_unknown_field_pointers_are_escaped():
    native = agent_step()
    native["field_evidence"] = {"tokens.total": {"status": "observed", "basis": "claim"}}
    raw = document(native)
    raw["unknown/path~key"] = {"command": "never execute", "path": "/never-read"}
    converted, [step] = imported(raw)
    assert step["field_evidence"]["tokens.total"]["status"] == "unavailable"
    assert "/unknown~1path~0key" in converted["_atif_unsupported_fields"]
    assert converted["_atif_document"]["steps"][0]["field_evidence"] == native["field_evidence"]


def test_large_source_ref_sets_keep_bounded_valid_preview_and_full_text_parts():
    contents = [{"type": "text", "text": str(index)} for index in range(300)]
    _, [step] = imported(document(agent_step(message=contents)))
    fact = step["field_evidence"]["text"]
    assert fact["status"] == "observed" and len(fact["source_refs"]) == 256
    assert "preview_limited" in fact["reason"] and len(step["parts"]) == 300


def _resolve(source, pointer):
    if pointer == "":
        return source
    assert pointer.startswith("/")
    node = source
    for segment in pointer[1:].split("/"):
        key = segment.replace("~1", "/").replace("~0", "~")
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def test_every_field_reference_resolves_for_absent_null_and_empty_native_values():
    child = document(agent_step(metrics={"cached_tokens": 0}, tool_calls=[tool("child-call")]),
                     trajectory_id="child")
    raw = document(
        {"step_id": 1, "source": "user", "message": ""},
        agent_step(2, metrics=None, tool_calls=[tool("absent"), tool("null")], observation={"results": [
            {"source_call_id": "absent"}, {"source_call_id": "null", "content": None},
        ]}),
        agent_step(3, metrics={}, tool_calls=[tool("empty")], observation={"results": []}),
        agent_step(4, metrics={"prompt_tokens": 0, "completion_tokens": None, "cached_tokens": None}),
        agent_step(5, metrics={"prompt_tokens": 0, "completion_tokens": 0}),
        subagent_trajectories=[child],
    )
    converted, steps = imported(raw)
    original = converted["_atif_document"]
    for step in steps:
        facts = list(step["field_evidence"].values())
        facts.extend(fact for call in step["tool_calls"] for fact in call["metadata"]["field_evidence"].values())
        for fact in facts:
            assert fact["source_refs"]
            for reference in fact["source_refs"]:
                _resolve(original, reference["json_pointer"])
    assert steps[0]["field_evidence"]["tokens.input"]["source_refs"][0]["json_pointer"] == "/steps/0"
    assert steps[2]["field_evidence"]["tokens.input"]["source_refs"][0]["json_pointer"] == "/steps/2/metrics"
    observed = steps[-2]["field_evidence"]["tokens.input"]["source_refs"][0]["json_pointer"]
    assert observed == "/steps/4/metrics/prompt_tokens" and _resolve(original, observed) == 0


def test_tool_metadata_retains_explicit_copied_context_without_discarding_source():
    raw = document(agent_step(tool_calls=[tool()], is_copied_context=True))
    converted, [step] = imported(raw)
    assert step["tool_calls"][0]["metadata"]["_atif"]["is_copied_context"] is True
    assert converted["_atif_document"] == raw
