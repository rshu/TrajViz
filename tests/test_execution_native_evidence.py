"""Native relation facts survive normalization without inventing joins or time."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.execution_capture import execution_evidence, validate_execution_evidence
from agent_trajviz.insight.formats.codex import _convert_codex_to_internal
from agent_trajviz.insight.formats.otlp import decode_otlp_bytes
from agent_trajviz.insight.formats.otlp_claude import convert_otlp_claude
from agent_trajviz.insight.parser import parse_steps
from test_otlp_mapping_e2e import BASE, TRACE, _batch, _span


def _codex(name, arguments, output=None, *, output_present=True, duplicate=False, unmatched=False):
    records = [
        {"type": "session_meta", "payload": {"id": "native-parent"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user",
         "content": [{"type": "input_text", "text": "Inspect captured work"}]}},
    ]
    call = {"type": "response_item", "payload": {"type": "function_call", "call_id": "same-call",
            "name": name, "arguments": json.dumps(arguments)}}
    if not unmatched:
        records.append(call)
        if duplicate:
            records.append(copy.deepcopy(call))
    records.append({"type": "response_item", "payload": {"type": "function_call_output", "call_id": "same-call",
                    **({"output": output if isinstance(output, str) or output is None else json.dumps(output)}
                       if output_present else {})}})
    return [{"timestamp": f"2026-12-01T00:00:{index:02d}Z", **row} for index, row in enumerate(records)]


def _calls(records):
    return [call for step in parse_steps(_convert_codex_to_internal(records)) for call in step["tool_calls"]]


def _relations(call):
    return call.get("metadata", {}).get("_execution_evidence", {}).get("relations", [])


@pytest.mark.parametrize("status", [{"completed": None}, {"completed": "Recorded result"}, {"errored": "failure"},
                                    "interrupted", "shutdown", "not_found"])
def test_codex_terminal_wait_only_observes_returned_target_and_never_all_targets(status):
    tool, = _calls(_codex("multi_agent_v1.wait_agent", {"targets": ["worker-a", "worker-b"]},
                          {"status": {"worker-a": status}, "timed_out": False}))
    facts = _relations(tool)
    assert [row["target"]["id"] for row in facts if row["kind"] == "waits_for"] == ["worker-a", "worker-b"]
    terminal, = [row for row in facts if row["kind"] == "completion_observed"]
    assert terminal["target"] == {"kind": "agent", "id": "worker-a", "scope_id": "native-parent"}
    assert terminal["status"] == (next(iter(status)) if isinstance(status, dict) else status)
    assert [ref["raw_index"] for ref in terminal["source_refs"]] == [2, 3]
    assert all(row["blocking_prerequisite"] is False for row in facts)
    assert all(row["profile"] in {"codex_call_result_v1", "codex_multi_agent_v1_terminal_wait"} for row in facts)


@pytest.mark.parametrize("output", [
    {"status": {}, "timed_out": True},
    {"status": {"worker-a": {"completed": "old"}}, "timed_out": True},
    {"status": {"not-requested": {"completed": "foreign"}}, "timed_out": False},
    {"status": {"worker-a": "running"}, "timed_out": False},
    {"status": {"worker-a": {"completed": "text", "errored": "mixed"}}, "timed_out": False},
    {"status": {"worker-a": {"completed": "text"}}, "timed_out": "false"},
    '{"status":{},"timed_out":false,"timed_out":true}',
    "worker-a completed successfully",
])
def test_codex_timeout_malformed_or_prose_never_becomes_completion(output):
    tool, = _calls(_codex("multi_agent_v1.wait_agent", {"targets": ["worker-a"]}, output))
    assert not any(row["kind"] == "completion_observed" for row in _relations(tool))


@pytest.mark.parametrize("timed_out", [False, True])
def test_codex_mailbox_profile_retains_only_update_or_timeout(timed_out):
    tool, = _calls(_codex("wait_agent", {"timeout_ms": 30_000},
                          {"message": "worker-a completed, worker-b has a message", "timed_out": timed_out}))
    mailbox, = [row for row in _relations(tool) if row["kind"] == "mailbox_wait"]
    assert mailbox["target"] is None
    assert mailbox["status"] == ("timed_out" if timed_out else "update_available")
    assert not any(row["kind"] in {"waits_for", "completion_observed"} for row in _relations(tool))
    assert "worker-b" not in json.dumps(tool["metadata"]["_execution_evidence"])


@pytest.mark.parametrize("name,args,output,kind,status", [
    ("multi_agent_v1.close_agent", {"target": "worker"}, {"previous_status": "running"}, "previous_status", "running"),
    ("interrupt_agent", {"target": "worker"}, {"previous_status": {"completed": None}}, "previous_status", "completed"),
    ("multi_agent_v1.resume_agent", {"id": "worker"}, {"status": "running"}, "resume_status", "running"),
    ("multi_agent_v1.send_input", {"target": "worker", "message": "continue"}, {"submission_id": "submission"}, "submission", "acknowledged"),
    ("spawn_agent", {"task_name": "worker", "message": "inspect"}, {"task_name": "/root/worker"}, "spawns", "acknowledged"),
    ("send_message", {"target": "worker", "message": "note"}, {}, "message_sent", "requested"),
    ("followup_task", {"target": "worker", "message": "next"}, {}, "followup_requested", "requested"),
])
def test_codex_lifecycle_observations_remain_distinct(name, args, output, kind, status):
    tool, = _calls(_codex(name, args, output))
    facts = _relations(tool)
    observation, = [row for row in facts if row["kind"] != "call_result"]
    assert (observation["kind"], observation["status"]) == (kind, status)
    assert not any(row["kind"] == "completion_observed" for row in facts)
    assert all(row["blocking_prerequisite"] is False for row in facts)


@pytest.mark.parametrize("options", [{"output_present": False}, {"duplicate": True}, {"unmatched": True}])
def test_codex_call_result_requires_an_exact_present_unique_match(options):
    tool, = _calls(_codex("multi_agent_v1.wait_agent", {"targets": ["worker"]},
                          {"status": {"worker": {"completed": None}}, "timed_out": False}, **options))
    assert not any(row["kind"] in {"call_result", "completion_observed"} for row in _relations(tool))


def test_codex_explicit_empty_output_is_present_but_null_is_not():
    empty, = _calls(_codex("exec_command", {"cmd": "recorded only"}, ""))
    missing, = _calls(_codex("exec_command", {"cmd": "recorded only"}, None))
    assert [row["kind"] for row in _relations(empty)] == ["call_result"]
    assert not _relations(missing)


def test_codex_duplicate_input_keys_cannot_qualify_a_wait_profile():
    records = _codex("multi_agent_v1.wait_agent", {"targets": ["worker"]},
                     {"status": {"worker": {"completed": None}}, "timed_out": False})
    records[2]["payload"]["arguments"] = '{"targets":["first"],"targets":["worker"]}'
    tool, = _calls(records)
    assert [relation["kind"] for relation in _relations(tool)] == ["call_result"]


def test_codex_large_exact_native_identities_truncate_relation_preview_not_import():
    targets = [f"worker-{index}-" + "x" * 4000 for index in range(20)]
    records = _codex("multi_agent_v1.wait_agent", {"targets": targets},
                     {"status": {}, "timed_out": True})
    records[0]["payload"]["id"] = "父" * 4096
    records[2]["payload"]["call_id"] = "调" * 4096
    records[3]["payload"]["call_id"] = "调" * 4096
    tool, = _calls(records)
    sidecar = tool["metadata"]["_execution_evidence"]
    assert 0 < sidecar["truncated"]["relations"] < 22
    assert len(json.dumps(sidecar, ensure_ascii=True)) < 1_048_576
    assert sidecar["source_refs"][0]["session_id"] == "父" * 4096
    assert sidecar["source_refs"][0]["call_id"] == "调" * 4096
    retained = [row["target"]["id"] for row in sidecar["relations"] if row["kind"] == "waits_for"]
    assert retained and retained == targets[:len(retained)]
    assert validate_execution_evidence(sidecar) == sidecar


def _otlp():
    records = [
        _span(1, "session"), _span(2, "llm_request", parent=1, request_id="req", input_tokens=5,
                                  output_tokens=2, cache_read_tokens=0, cache_creation_tokens=0),
        _span(3, "tool", parent=2, request_id="req", tool_name="Bash", tool_use_id="call", tool_input={"command": "recorded only"}),
        _span(4, "tool.execution", parent=3), _span(5, "tool.blocked_on_user", parent=3),
    ]
    for index, row in enumerate(records):
        row["startTimeUnixNano"] = str(BASE + index * 1000)
        row["endTimeUnixNano"] = str(BASE + index * 1000 + 700)
    records[1]["links"] = [{"traceId": "b" * 32, "spanId": "f" * 16}]
    records[1]["droppedLinksCount"] = 3
    records[1]["droppedEventsCount"] = 2
    return _batch(records)


def _sidecars(steps):
    result = []
    for step in steps:
        if "_execution_evidence" in step:
            result.append(step["_execution_evidence"])
        result.extend(call["metadata"]["_execution_evidence"] for call in step.get("tool_calls", [])
                      if "_execution_evidence" in call.get("metadata", {}))
    return result


def test_otlp_exact_parent_links_intervals_and_dropped_counts_are_small_owned_facts():
    payload = _otlp()
    capture = decode_otlp_bytes(json.dumps(payload).encode())
    before = copy.deepcopy(payload)
    mapped = convert_otlp_claude(capture)
    sidecars = _sidecars(mapped["_otlp_parsed_steps"])
    spans = {(span["trace_id"], span["span_id"]): span for sidecar in sidecars for span in sidecar["spans"]}
    assert len(spans) == 5
    model = spans[TRACE, f"{2:016x}"]
    assert model["parent_span_id"] == f"{1:016x}"
    assert model["links"] == [{"trace_id": "b" * 32, "span_id": "f" * 16}]
    assert model["dropped_links_count"] == 3 and model["dropped_events_count"] == 2
    assert model["source_refs"] == [{"raw_index": 1}]
    assert model["timing"]["start_ns"] == BASE + 1000
    assert model["timing"]["duration_ns"] == 700 and model["timing"]["clock_domain"] is None
    assert spans[TRACE, f"{4:016x}"]["timing"]["kind"] == "execution"
    assert spans[TRACE, f"{5:016x}"]["timing"]["kind"] == "permission_wait"
    assert all(validate_execution_evidence(sidecar) == sidecar for sidecar in sidecars)
    assert "recorded only" not in json.dumps(sidecars)
    assert payload == before


def test_otlp_duplicate_conflicts_and_bounded_links_survive_without_duplicate_usage():
    payload = _otlp()
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    duplicate = copy.deepcopy(spans[1])
    duplicate["endTimeUnixNano"] = str(BASE + 9999)
    spans.append(duplicate)
    spans[1]["links"] *= 200
    capture = decode_otlp_bytes(json.dumps(payload).encode())
    mapped = convert_otlp_claude(capture)
    sidecars = _sidecars(mapped["_otlp_parsed_steps"])
    summaries = [span for bundle in sidecars for span in bundle["spans"]]
    model, = [span for span in summaries if span["span_id"] == f"{2:016x}"]
    assert model["conflicting_identity"] is True
    assert mapped["token_usage"]["total_tokens"] == 7
    assert all(len(span["links"]) <= 128 for span in summaries)


def test_otlp_multiple_executions_remain_individual_intervals_not_one_continuous_window():
    payload = _otlp()
    spans = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    another = _span(6, "tool.execution", parent=3)
    another.update(startTimeUnixNano=str(BASE + 9000), endTimeUnixNano=str(BASE + 9200))
    spans.append(another)
    mapped = convert_otlp_claude(decode_otlp_bytes(json.dumps(payload).encode()))
    tool, = [call for step in mapped["_otlp_parsed_steps"] for call in step["tool_calls"]]
    assert tool["time_start"] is None and tool["time_end"] is None and tool["duration_ms"] is None
    facts = [span for bundle in _sidecars(mapped["_otlp_parsed_steps"]) for span in bundle["spans"]
             if span["span_kind"] == "execution"]
    assert {fact["timing"]["duration_ns"] for fact in facts} == {200, 700}
    assert len(facts) == 2 and all(fact["parent_span_id"] == f"{3:016x}" for fact in facts)


def test_otlp_summary_limits_disclose_omitted_spans_and_links(monkeypatch):
    from agent_trajviz.insight.formats import otlp_claude

    payload = _otlp()
    records = payload["resourceSpans"][0]["scopeSpans"][0]["spans"]
    records[1]["links"] *= 200
    monkeypatch.setattr(otlp_claude, "MAX_SPANS", 2)
    mapped = convert_otlp_claude(decode_otlp_bytes(json.dumps(payload).encode()))
    bundles = _sidecars(mapped["_otlp_parsed_steps"])
    # Limits apply per operation: the tool call keeps two of its three spans.
    assert [bundle["truncated"]["spans"] for bundle in bundles] == [0, 1]
    assert sum(bundle["truncated"]["links"] for bundle in bundles) == 72
    assert sum(len(bundle["spans"]) for bundle in bundles) == 4
    assert mapped["token_usage"]["total_tokens"] == 7


def test_otlp_tool_child_spans_are_owned_by_their_tool_call(tmp_path):
    from agent_trajviz.insight.execution_evidence import build_execution_index
    from test_otlp_mapping_e2e import _write

    # Three spans per tool for 40 tools exceed one bundle's span limit.
    tools = range(10, 130, 3)
    records = [_span(1, "interaction", user_prompt="Read the recorded files."),
               _span(2, "llm_request", parent=1, request_id="req", input_tokens=1, output_tokens=1,
                     cache_read_tokens=0, cache_creation_tokens=0)]
    for number in tools:
        records += [_span(number, "tool", parent=1, request_id="req", tool_name="Read", tool_use_id=f"call-{number}"),
                    _span(number + 1, "tool.blocked_on_user", parent=number, decision="accept"),
                    _span(number + 2, "tool.execution", parent=number, success=True)]
    run = tv.load(_write(tmp_path, records), format="otlp")
    index = build_execution_index(run)
    children = [node for node in index.nodes if node["kind"] == "span"]
    assert sorted(node["label"] for node in children) == (
        ["Recorded execution"] * len(tools) + ["Recorded permission_wait"] * len(tools))
    assert index.scope["index_complete"] is True
    assert not any(bundle["truncated"]["spans"] for bundle in _sidecars(run.steps))
    calls = [call for step in run.steps for call in step["tool_calls"]]
    assert len(calls) == len(tools) == 40
    for call in calls:
        number = int(call["metadata"]["_otel"]["span_id"], 16)
        spans = call["metadata"]["_execution_evidence"]["spans"]
        assert sorted(int(span["span_id"], 16) for span in spans) == [number, number + 1, number + 2]
    # Each interval is stored with, and anchored to, the call that owns it.
    owners = {f"{number + offset:016x}": f"call-{number}" for number in tools for offset in (1, 2)}
    assert all(node["source_ref"]["call_id"] == owners[node["native_span"]["span_id"]] for node in children)


@pytest.mark.parametrize("include_raw", [False, True])
def test_otlp_same_record_index_in_distinct_members_retains_exact_receipt_identity(tmp_path, include_raw):
    # The same source span appears at raw index0 in two physical rotations.
    # No pathname inference or second read is needed to retain both receipts.
    payload = _batch([_span(2, "llm_request", input_tokens=5, output_tokens=2,
                           cache_read_tokens=0, cache_creation_tokens=0)])
    for name in ("rotation-a.json", "rotation-b.json"):
        (tmp_path / name).write_text(json.dumps(payload), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"type": "agent-trajviz-otlp-bundle", "schema_version": 1,
                                   "profile": "claude_code", "traces": ["rotation-a.json", "rotation-b.json"],
                                   "logs": []}), encoding="utf-8")
    run = tv.load(manifest, format="otlp")
    members = {member["id"] for member in run.import_report["members"] if member["role"] == "data"}
    assert len(members) == 2
    fact, = [span for bundle in _sidecars(run.steps) for span in bundle["spans"]]
    assert {ref["member_id"] for ref in fact["source_refs"]} == members
    assert [ref["raw_index"] for ref in fact["source_refs"]] == [0, 0]
    assert run.metrics["tokens"]["total"] == 7
    snapshot = run.to_dict(include_raw=include_raw)
    for path in tmp_path.iterdir():
        path.unlink()
    restored = tv.Trajectory.from_dict(snapshot)
    assert _sidecars(restored.steps) == _sidecars(run.steps)


def test_otlp_long_member_receipt_names_are_exact_or_explicitly_omitted():
    capture = decode_otlp_bytes(json.dumps(_batch([_span(2, "llm_request")])).encode())
    members = [f"data:rotation-{index}/" + "目录/" * 1000 for index in range(256)]
    capture.spans[0]["sources"] = [{"index": 0, "member_id": member} for member in members]
    mapped = convert_otlp_claude(capture)
    bundle, = _sidecars(mapped["_otlp_parsed_steps"])
    refs = bundle["spans"][0]["source_refs"]
    assert 0 < len(refs) < 256
    assert [ref["member_id"] for ref in refs] == members[:len(refs)]
    assert bundle["truncated"]["source_refs"] == 256 - len(refs)
    assert len(json.dumps(bundle, ensure_ascii=True)) < 1_048_576
    assert validate_execution_evidence(bundle) == bundle
    capture.spans[0]["sources"] = [{"index": 0, "member_id": "data:" + "x" * 4096}]
    invalid_bundle, = _sidecars(convert_otlp_claude(capture)["_otlp_parsed_steps"])
    assert invalid_bundle["spans"][0]["source_refs"] == []
    assert invalid_bundle["truncated"]["source_refs"] == 1


@pytest.mark.parametrize("fmt", ["codex", "otlp"])
@pytest.mark.parametrize("include_raw", [False, True])
def test_native_execution_sidecars_full_and_light_replay_without_sources(tmp_path, monkeypatch, fmt, include_raw):
    path = tmp_path / ("capture.jsonl" if fmt == "codex" else "capture.json")
    if fmt == "codex":
        path.write_text("\n".join(json.dumps(row) for row in _codex("multi_agent_v1.wait_agent", {"targets": ["worker"]},
                        {"status": {"worker": {"completed": None}}, "timed_out": False})), encoding="utf-8")
    else:
        path.write_text(json.dumps(_otlp()), encoding="utf-8")
    run = tv.load(path, format=fmt)
    expected = _sidecars(run.steps)
    assert expected
    document = run.to_dict(include_raw=include_raw)
    path.unlink()

    def no_source(*args, **kwargs):
        raise AssertionError("Portable execution facts must not reread source files")

    monkeypatch.setattr(Path, "read_bytes", no_source)
    monkeypatch.setattr(Path, "read_text", no_source)
    restored = tv.Trajectory.from_dict(document)
    assert _sidecars(restored.steps) == expected
    assert restored.metrics["tokens"] == run.metrics["tokens"]


@pytest.mark.parametrize("change", [
    lambda value: value.update(schema_version=2),
    lambda value: value.update(producer="otlp"),
    lambda value: value.update(source_refs=[{"raw_index": True}]),
    lambda value: value.update(command="never executable"),
    lambda value: value["relations"][0].update(blocking_prerequisite=True),
    lambda value: value["relations"][0].update(profile="claude_code_otlp_v1"),
    lambda value: value["relations"][0].update(status="completed"),
    lambda value: value["relations"][0]["target"].update(id="x" * 4097),
])
def test_execution_sidecar_rejects_wrong_profile_bounds_or_claimed_blocking(change):
    tool, = _calls(_codex("exec_command", {"cmd": "recorded only"}, ""))
    original = tool["metadata"]["_execution_evidence"]
    value = copy.deepcopy(original)
    change(value)
    with pytest.raises(ValueError, match="Invalid execution evidence sidecar"):
        validate_execution_evidence(value)
    assert validate_execution_evidence(original) == original


def test_execution_sidecar_factory_returns_an_independent_copy():
    refs = [{"raw_index": 0, "session_id": "native"}]
    sidecar = execution_evidence(producer="codex", profile="codex_native_v1", source_refs=refs)
    refs[0]["session_id"] = "changed"
    assert sidecar["source_refs"][0]["session_id"] == "native"


@pytest.mark.parametrize("mutation", ["blocking", "mixed_profile", "wrong_producer"])
def test_portable_loader_rejects_invalid_execution_claims_without_mutating_input(mutation):
    steps = parse_steps(_convert_codex_to_internal(_codex("exec_command", {"cmd": "recorded only"}, "")))
    # from_steps is deliberately a producer-neutral canonical construction API;
    # the saved normalized recording carries the already-stamped native facts.
    run = tv.Trajectory.from_steps(steps, format="codex")
    document = run.to_dict()
    tool = next(call for step in document["steps"] for call in step.get("tool_calls", []))
    sidecar = tool["metadata"]["_execution_evidence"]
    if mutation == "blocking":
        sidecar["relations"][0]["blocking_prerequisite"] = True
    elif mutation == "mixed_profile":
        sidecar["relations"][0]["profile"] = "claude_code_otlp_v1"
    else:
        sidecar.update(producer="otlp", profile="claude_code_otlp_v1", relations=[])
    before = copy.deepcopy(document)
    with pytest.raises(ValueError, match="execution"):
        tv.Trajectory.from_dict(document)
    assert document == before


def test_native_codex_input_cannot_replace_converter_owned_execution_facts(tmp_path):
    records = _codex("wait_agent", {"timeout_ms": 30_000}, {"message": "one update", "timed_out": False})
    forged = {"schema_version": 1, "producer": "codex", "blocking_prerequisite": True,
              "relations": [{"kind": "completion_observed", "status": "completed", "target": "foreign"}]}
    for row in records:
        row["_execution_evidence"] = copy.deepcopy(forged)
        row["payload"]["_execution_evidence"] = copy.deepcopy(forged)
    path = tmp_path / "capture.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in records), encoding="utf-8")
    run = tv.load(path)
    facts = [relation for sidecar in _sidecars(run.steps) for relation in sidecar["relations"]]
    assert {relation["kind"] for relation in facts} == {"call_result", "mailbox_wait"}
    assert all(relation["blocking_prerequisite"] is False for relation in facts)
