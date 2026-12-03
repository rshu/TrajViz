"""Independent public-import checks against Harbor's official ATIF models.

Primary references (reviewed 2026-11-30; no upstream dependency or runtime fetch):
https://github.com/harbor-framework/harbor/blob/main/rfcs/0001-trajectory-format.md
https://github.com/harbor-framework/harbor/tree/main/src/harbor/models/trajectories

Fixtures are synthetic and intentionally independent of the converter's helpers.
"""

from __future__ import annotations

import builtins
import copy
import hashlib
import io
import json
from pathlib import Path
import socket
import subprocess
import urllib.request

import jsonschema
import pytest

import agent_trajviz as tv


VERSION = "ATIF-v1.8"


def _step(step_id=1, source="agent", message="Recorded response", **fields):
    return {"step_id": step_id, "source": source, "message": message, **fields}


def _document(*steps, version=VERSION, session_id="shared-run", trajectory_id="root", **fields):
    return {
        "schema_version": version,
        "session_id": session_id,
        "trajectory_id": trajectory_id,
        "agent": {"name": "conformance-agent", "version": "synthetic-1", "model_name": "recorded-model"},
        "steps": list(steps) or [_step(1, "user", "Inspect the saved recording"), _step(2)],
        **fields,
    }


def _call(call_id, *, name="read", arguments=None):
    return {"tool_call_id": call_id, "function_name": name,
            "arguments": {} if arguments is None else arguments}


def _write(tmp_path, document, *, name="trajectory.json"):
    path = tmp_path / name
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return path


def _load(tmp_path, document, **options):
    return tv.load(_write(tmp_path, document), format="atif", **options)


def _assistant(run, *, text=None):
    matches = [step for step in run.steps if step["role"] == "assistant"
               and (text is None or step.get("text_preview") == text)]
    assert len(matches) == 1
    return matches[0]


def _fields(run, position=1):
    return run.view("field_evidence", step_position=position).data


def _resolve(document, pointer):
    assert isinstance(pointer, str) and (pointer == "" or pointer.startswith("/"))
    node = document
    for encoded in pointer.split("/")[1:]:
        key = encoded.replace("~1", "/").replace("~0", "~")
        node = node[int(key)] if isinstance(node, list) else node[key]
    return node


def _strict(schema):
    if isinstance(schema, dict):
        result = {key: _strict(value) for key, value in schema.items()}
        if "properties" in result and "additionalProperties" not in result:
            result["additionalProperties"] = False
        return result
    return [_strict(value) for value in schema] if isinstance(schema, list) else schema


@pytest.mark.parametrize("minor", range(9), ids=lambda value: f"ATIF-v1.{value}")
def test_declared_legacy_and_current_versions_load_explicitly_and_autodetect(tmp_path, minor):
    doc = _document(_step(1, "user", "Visible request"), _step(2), version=f"ATIF-v1.{minor}")
    path = _write(tmp_path, doc)
    explicit = tv.load(path, format="atif")
    detected = tv.load(path)
    assert explicit.format == detected.format == "atif"
    assert len(explicit.steps) == 2
    assert explicit.steps == detected.steps
    assert explicit.raw["_atif_document"] == doc
    assert explicit.raw["_atif_document"] is not doc


@pytest.mark.parametrize("version", ["ATIF-v1.9", "ATIF-v2.0", "ATIF-v0.9", "ATIF-v1.8+extension"])
def test_unsupported_declared_versions_fail_with_an_explicit_public_error(tmp_path, version):
    path = _write(tmp_path, _document(version=version))
    for selected in (None, "atif"):
        with pytest.raises(tv.LoadError) as captured:
            tv.load(path, format=selected)
        assert captured.value.code == "unsupported_version"
        assert "version" in str(captured.value).lower()


def test_complete_json_object_can_use_jsonl_extension_but_array_wrappers_are_rejected(tmp_path):
    document = _document()
    path = _write(tmp_path, document, name="trajectory.jsonl")
    assert tv.load(path, format="atif").format == "atif"
    for wrapped in ([document], [document, copy.deepcopy(document)]):
        path = _write(tmp_path, wrapped)
        with pytest.raises(tv.LoadError) as captured:
            tv.load(path, format="atif")
        assert captured.value.code == "invalid_atif"


def test_multiple_atif_documents_in_jsonl_are_not_silently_merged(tmp_path):
    path = tmp_path / "multiple.jsonl"
    path.write_text(json.dumps(_document()) + "\n" + json.dumps(_document(trajectory_id="other")) + "\n")
    with pytest.raises(tv.LoadError) as captured:
        tv.load(path, format="atif")
    assert captured.value.code == "invalid_atif"


def test_explicit_other_native_format_cannot_claim_an_atif_document(tmp_path):
    path = _write(tmp_path, _document())
    with pytest.raises(tv.LoadError) as captured:
        tv.load(path, format="opencode")
    assert captured.value.code == "mismatch"
    assert captured.value.detected == "atif"


def test_parallel_observations_join_by_same_step_call_id_not_array_position(tmp_path):
    calls = [_call("first", arguments={"path": "a.py"}), _call("second"), _call("missing")]
    observations = [{"source_call_id": "second", "content": "second-result"},
                    {"source_call_id": "first", "content": "first-result"},
                    {"content": "unlinked-environment-observation"}]
    run = _load(tmp_path, _document(_step(1, "user", "Inspect files"),
        _step(2, tool_calls=calls, observation={"results": observations})))
    row = _assistant(run)
    actual = {call["tool_id"]: call for call in row["tool_calls"]}
    assert actual["first"]["output"] == "first-result"
    assert actual["second"]["output"] == "second-result"
    assert actual["missing"]["output"] == ""
    assert len(actual) == 3
    assert "unlinked-environment-observation" in json.dumps(row, ensure_ascii=False)
    evidence = {item["call_id"]: item["fields"] for item in _fields(run)["tool_calls"]}
    assert evidence["first"]["tool_outputs"]["status"] == "observed"
    assert evidence["missing"]["tool_outputs"]["status"] == "unavailable"
    assert all(item["tool_outcomes"]["status"] == "unavailable" for item in evidence.values())
    assert all(call["status"] == "unknown" for call in actual.values())


def test_same_native_call_id_in_later_step_does_not_reuse_an_earlier_result(tmp_path):
    doc = _document(_step(1, "user", "Inspect twice"),
        _step(2, "agent", "First call", tool_calls=[_call("reused")],
              observation={"results": [{"source_call_id": "reused", "content": "first-only"}]}),
        _step(3, "agent", "Second call", tool_calls=[_call("reused")]))
    run = _load(tmp_path, doc)
    assert run.steps[1]["tool_calls"][0]["output"] == "first-only"
    assert run.steps[2]["tool_calls"][0]["output"] == ""
    assert _fields(run, 2)["tool_calls"][0]["fields"]["tool_outputs"]["status"] == "unavailable"


@pytest.mark.parametrize("content,expected", [("", "observed"), (None, "unavailable")])
def test_observation_empty_output_differs_from_no_output_without_inventing_success(tmp_path, content, expected):
    doc = _document(_step(1, "user", "Inspect"), _step(2, tool_calls=[_call("c")],
        observation={"results": [{"source_call_id": "c", "content": content}]}))
    run = _load(tmp_path, doc)
    fields = _fields(run)["tool_calls"][0]["fields"]
    assert fields["tool_inputs"]["status"] == "observed"
    assert fields["tool_outputs"]["status"] == expected
    assert fields["tool_outcomes"]["status"] == "unavailable"
    assert run.steps[1]["tool_calls"][0]["status"] == "unknown"


def test_multiple_results_for_one_call_are_retained_and_projection_is_derived(tmp_path):
    results = [{"source_call_id": "c", "content": "chunk-A"},
               {"source_call_id": "c", "content": "chunk-B"}]
    run = _load(tmp_path, _document(_step(1, "user", "Inspect"),
        _step(2, tool_calls=[_call("c")], observation={"results": results})))
    call = run.steps[1]["tool_calls"][0]
    assert "chunk-A" in call["output"] and "chunk-B" in call["output"]
    assert _fields(run)["tool_calls"][0]["fields"]["tool_outputs"]["status"] == "derived"
    retained = call["metadata"]["_atif_observations"]
    assert [{key: item[key] for key in ("source_call_id", "content")} for item in retained] == results
    assert all(_resolve(run.raw["_atif_document"], item["json_pointer"])["content"] == item["content"] for item in retained)


def test_cached_tokens_are_a_prompt_subset_and_final_aggregates_are_not_added(tmp_path):
    doc = _document(_step(1, "user", "Audit usage"), _step(2,
        metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 60, "cost_usd": 0.25}),
        final_metrics={"total_prompt_tokens": 9999, "total_completion_tokens": 8888,
                       "total_cached_tokens": 7777, "total_cost_usd": 123.0, "total_steps": 2},
        notes="Aggregate counters intentionally differ to test accounting separation.")
    run = _load(tmp_path, doc)
    tokens = run.steps[1]["tokens"]
    assert tokens["input"] == 100 and tokens["output"] == 40 and tokens["cache_read"] == 60
    assert tokens["total"] == run.metrics["tokens"]["total"] == 140
    assert run.metrics["tokens"]["cache_read"] == 60
    assert run.raw["_atif_document"]["final_metrics"] == doc["final_metrics"]
    assert run.raw["_atif_document"]["steps"][1]["metrics"]["cost_usd"] == 0.25
    assert _fields(run)["fields"]["tokens.total"]["status"] == "derived"
    assert _fields(run)["fields"]["tokens.cache_read"]["status"] == "observed"
    assert run.view("session_tasks").data["usage"]["tokens"] == 140


def test_observed_zero_and_missing_usage_remain_distinct(tmp_path):
    doc = _document(_step(1, "user", "Inspect usage"),
        _step(2, "agent", "Recorded zero", metrics={"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}),
        _step(3, "agent", "No usage recorded"))
    run = _load(tmp_path, doc)
    zero, absent = _fields(run, 1), _fields(run, 2)
    assert zero["fields"]["tokens.input"]["status"] == "observed"
    assert zero["values"]["tokens.input"] == 0
    assert zero["fields"]["tokens.total"]["status"] == "derived"
    assert zero["values"]["tokens.total"] == 0
    assert absent["fields"]["tokens.input"]["status"] == "unavailable"
    assert absent["fields"]["tokens.total"]["status"] == "unavailable"
    assert absent["values"]["tokens.total"] is None
    assert zero["fields"]["tokens.cache_write"]["status"] == "unavailable"


@pytest.mark.parametrize("metrics", [{"prompt_tokens": 12}, {"completion_tokens": 5}, {"cached_tokens": 3}])
def test_incomplete_usage_is_not_a_fabricated_total(tmp_path, metrics):
    run = _load(tmp_path, _document(_step(1, "user", "Inspect usage"), _step(2, metrics=metrics)))
    fields = _fields(run)
    assert fields["fields"]["tokens.total"]["status"] == "unavailable"
    assert fields["values"]["tokens.total"] is None
    if "cached_tokens" not in metrics:
        assert fields["fields"]["tokens.cache_read"]["status"] == "unavailable"


def test_deterministic_dispatch_and_aggregated_calls_do_not_create_fake_requests(tmp_path):
    doc = _document(_step(1, "user", "Coordinate work"),
        _step(2, "agent", "Deterministic dispatch", llm_call_count=0, tool_calls=[_call("dispatch", name="delegate")]),
        _step(3, "agent", "Aggregated response", llm_call_count=3,
              metrics={"prompt_tokens": 300, "completion_tokens": 30, "cached_tokens": 100}))
    run = _load(tmp_path, doc)
    assert len(run.steps) == 3
    assert run.steps[1]["_atif"]["llm_call_count"] == 0
    assert run.steps[2]["_atif"]["llm_call_count"] == 3
    assert _fields(run, 1)["values"]["tokens.total"] is None
    assert run.metrics["tokens"]["total"] == 330
    aggregate = _fields(run, 2)
    assert aggregate["fields"]["context"]["status"] == "unavailable"
    assert aggregate["values"]["context"] is None


def test_single_timestamps_do_not_imply_model_or_tool_durations(tmp_path):
    run = _load(tmp_path, _document(_step(1, "user", "Inspect", timestamp="2026-01-01T00:00:00Z"),
        _step(2, timestamp="2026-01-01T00:00:10Z", tool_calls=[_call("c")],
              observation={"results": [{"source_call_id": "c", "content": "done"}]})))
    assert run.steps[1]["time_created_ms"] == 1767225610000
    assert run.steps[1]["duration"] is None
    assert run.steps[1]["time_completed_ms"] is None
    assert _fields(run)["fields"]["duration"]["status"] == "unavailable"
    assert _fields(run)["tool_calls"][0]["fields"]["duration"]["status"] == "unavailable"


def _family():
    children = [_document(_step(1, "user", f"Request {name}"),
        _step(2, "agent", f"Response {name}", metrics={"prompt_tokens": 10, "completion_tokens": value}),
        trajectory_id=name, agent={"name": "same-worker-name", "version": "1"})
        for name, value in (("child/A", 1), ("child~B", 2))]
    refs = [{"trajectory_id": child["trajectory_id"], "session_id": "shared-run"} for child in reversed(children)]
    return _document(_step(1, "user", "Run two independent subtasks"),
        _step(2, "agent", "Parent dispatch", tool_calls=[_call("delegate", name="delegate")],
              observation={"results": [{"source_call_id": "delegate", "content": "Children completed",
                                        "subagent_trajectory_ref": refs}]}), subagent_trajectories=children)


def test_embedded_children_share_run_id_without_collapsing_document_scopes(tmp_path):
    doc = _family()
    run = _load(tmp_path, doc)
    assert len(run.steps) == 6
    assert {step["session_id"] for step in run.steps} == {"shared-run"}
    scopes = {}
    for position, step in enumerate(run.steps):
        native = step["_atif"]
        scopes.setdefault(native["trajectory_id"], set()).add(step["thread_id"])
        details = _fields(run, position)
        refs = details["fields"]["text"]["source_refs"]
        assert refs and all(ref["trajectory_id"] == native["trajectory_id"] for ref in refs)
        assert all(ref["session_id"] == "shared-run" for ref in refs)
        assert all(ref["step_position"] == position for ref in refs)
        assert all(_resolve(doc, ref["json_pointer"]) is not None for ref in refs)
    assert set(scopes) == {"root", "child/A", "child~B"}
    assert all(len(values) == 1 for values in scopes.values())
    assert len({next(iter(values)) for values in scopes.values()}) == 3
    assert run.metrics["tokens"]["total"] == 23
    assert sum(step["is_sub_agent"] for step in run.steps) == 4


def test_repeated_grandchild_ids_in_distinct_parents_are_scoped_by_json_pointer(tmp_path):
    doc = _family()
    for child in doc["subagent_trajectories"]:
        grandchild = _document(_step(1, "agent", f"Grandchild under {child['trajectory_id']}"), trajectory_id="same-grandchild")
        child["subagent_trajectories"] = [grandchild]
    run = _load(tmp_path, doc)
    rows = [step for step in run.steps if step["_atif"]["trajectory_id"] == "same-grandchild"]
    assert len(rows) == 2
    assert rows[0]["thread_id"] != rows[1]["thread_id"]
    pointers = {row["field_evidence"]["text"]["source_refs"][0]["json_pointer"] for row in rows}
    assert len(pointers) == 2
    assert all(_resolve(doc, pointer).startswith("Grandchild under") for pointer in pointers)


def test_missing_optional_session_identity_is_not_synthesized_from_another_document(tmp_path):
    doc = _family()
    del doc["subagent_trajectories"][0]["session_id"]
    run = _load(tmp_path, doc)
    rows = [step for step in run.steps if step["_atif"]["trajectory_id"] == "child/A"]
    assert rows and all(step["_atif"]["session_id"] is None for step in rows)
    refs = rows[1]["field_evidence"]["tokens.input"]["source_refs"]
    assert refs and all(ref["session_id"] is None for ref in refs)


def test_one_physical_source_member_and_exact_native_usage_pointers_cover_the_embedded_tree(tmp_path):
    doc = _family()
    path = _write(tmp_path, doc)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    run = tv.load(path, format="atif")
    report = run.import_report
    included = [member for member in report["members"] if member["status"] == "included"]
    assert len(included) == 1
    assert included[0]["sha256"] == digest
    assert report["source"]["sha256"] == digest
    assert report["record_counts"]["read"] == 1
    assert report["record_counts"]["normalized"] == 6
    assert report["capture_complete"] is report["mapping_complete"] is None
    for position, step in enumerate(run.steps):
        if step["_atif"]["trajectory_id"] == "root" or step["role"] != "assistant":
            continue
        refs = _fields(run, position)["fields"]["tokens.input"]["source_refs"]
        assert refs and all(ref["member_id"] == included[0]["id"] for ref in refs)
        assert all(_resolve(doc, ref["json_pointer"]) == 10 for ref in refs)


def test_media_and_external_trajectory_references_never_read_fetch_or_execute(tmp_path, monkeypatch):
    external = tmp_path / "external-child.json"
    external.write_text(json.dumps(_document(_step(1, metrics={"prompt_tokens": 999999, "completion_tokens": 1}))))
    image = tmp_path / "not-an-image.png"
    image.write_text("A referenced file must stay unopened.")
    marker = tmp_path / "never-created"
    refs = [{"trajectory_path": str(external)}, {"trajectory_path": "https://example.invalid/child.json"},
            {"trajectory_path": "s3://untrusted/child.json"}]
    content = [{"type": "text", "text": "Inspect the recorded references only."},
               {"type": "image", "source": {"media_type": "image/png", "path": str(image)}},
               {"type": "audio", "source": {"media_type": "audio/wav", "path": "../../unread-audio.wav", "duration_sec": 0}},
               {"type": "audio", "source": {"media_type": "audio/mp3", "path": "https://example.invalid/audio.mp3"}}]
    doc = _document(_step(1, "user", content), _step(2, tool_calls=[_call("unsafe-recorded-command", name="bash",
        arguments={"command": f"touch {marker}"})], observation={"results": [
            {"source_call_id": "unsafe-recorded-command", "content": content, "subagent_trajectory_ref": refs}]}),
        continued_trajectory_ref=str(external))
    source = _write(tmp_path, doc)
    def guarded_open(original):
        def open_file(path, *args, **kwargs):
            if isinstance(path, (str, Path)):
                assert not any(name in str(path) for name in (
                    "external-child.json", "not-an-image.png", "unread-audio.wav", "audio.mp3",
                )), "Referenced artifacts must not be opened"
            return original(path, *args, **kwargs)
        return open_file
    with monkeypatch.context() as context:
        context.setattr(builtins, "open", guarded_open(builtins.open))
        context.setattr(io, "open", guarded_open(io.open))
        context.setattr(urllib.request, "urlopen", lambda *_a, **_k: pytest.fail("No referenced URL may be fetched"))
        context.setattr(socket, "create_connection", lambda *_a, **_k: pytest.fail("No network connection is allowed"))
        context.setattr(subprocess, "run", lambda *_a, **_k: pytest.fail("Recorded commands must never execute"))
        context.setattr(subprocess, "Popen", lambda *_a, **_k: pytest.fail("Recorded commands must never execute"))
        run = tv.load(source, format="atif")
    assert len(run.steps) == 2
    assert run.raw["_atif_document"] == doc
    assert len([member for member in run.import_report["members"] if member["status"] == "included"]) == 1
    assert _fields(run)["values"]["tokens.total"] is None
    assert not marker.exists()


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_export_reloads_identical_field_sources_after_original_file_disappears(tmp_path, include_raw, monkeypatch):
    run = _load(tmp_path, _family())
    expected_fields = [run.view("field_evidence", step_position=position).to_dict() for position in range(len(run.steps))]
    expected_quality = run.view("data_quality").to_dict()
    expected_metrics = run.metrics
    expected_report = run.import_report
    snapshot = json.loads(json.dumps(run.to_dict(include_raw=include_raw), allow_nan=False))
    Path(run.source).unlink()
    with monkeypatch.context() as context:
        context.setattr(Path, "read_bytes", lambda *_a, **_k: pytest.fail("No original source may be reopened"))
        restored = tv.Trajectory.from_dict(snapshot)
        assert [restored.view("field_evidence", step_position=position).to_dict()
                for position in range(len(restored.steps))] == expected_fields
        assert restored.view("data_quality").to_dict() == expected_quality
        assert restored.metrics == expected_metrics
        assert restored.import_report == expected_report
    portable = tmp_path / "portable.json"
    portable.write_text(json.dumps(snapshot))
    assert tv.load(portable, format="atif").import_report == expected_report


def test_all_public_views_and_new_source_coordinates_validate_with_shipped_schemas(tmp_path):
    run = _load(tmp_path, _family())
    for view in run.views().values():
        jsonschema.validate(json.loads(view.to_json()), _strict(tv.view_schema(view.id)))
    for position in range(len(run.steps)):
        view = run.view("field_evidence", step_position=position)
        jsonschema.validate(json.loads(view.to_json()), _strict(tv.view_schema("field_evidence")))


@pytest.mark.parametrize("metrics", [
    {"prompt_tokens": -1}, {"completion_tokens": True}, {"cached_tokens": False},
    {"prompt_tokens": 1.5}, {"prompt_tokens": "2"}, {"prompt_tokens": float("nan")},
    {"completion_tokens": float("inf")}, {"prompt_tokens": 10**1000},
    {"prompt_tokens": 5, "cached_tokens": 6}, {"cost_usd": float("nan")}, {"cost_usd": -0.25},
])
def test_invalid_usage_never_becomes_observed_zero_or_nonfinite_output(tmp_path, metrics):
    path = _write(tmp_path, _document(_step(1, "user", "Inspect"), _step(2, metrics=metrics)))
    with pytest.raises(tv.LoadError) as captured:
        tv.load(path, format="atif")
    assert captured.value.code == "invalid_atif"


@pytest.mark.parametrize("document", [
    _document(_step(2)),
    _document(_step(1), _step(1)),
    _document(_step(1, source="tool")),
    _document({"step_id": 1, "source": "agent"}),
    _document(_step(1, "user", "Not a model response", metrics={"prompt_tokens": 1})),
    _document(_step(1, llm_call_count=0, metrics={})),
    _document(_step(1, llm_call_count=0, reasoning_content="")),
    _document(_step(1, llm_call_count=-1)),
    _document(_step(1, timestamp="not-an-ISO-timestamp")),
    _document(_step(1, tool_calls=[_call("same"), _call("same")])),
    _document(_step(1, tool_calls=[_call("actual")], observation={"results": [{"source_call_id": "orphan", "content": "not-linked"}]})),
    _document(_step(1, tool_calls=[_call("actual")], observation={"results": [{"source_call_id": "actual", "subagent_trajectory_ref": [{"session_id": "not-a-resolution-key"}]}]})),
    _document(_step(1, "user", [{"type": "image", "source": {"media_type": "audio/wav", "path": "unread.wav"}}])),
    _document(_step(1, "user", [{"type": "audio", "source": {"media_type": "image/png", "path": "unread.png"}}])),
], ids=["nonsequential-first-id", "duplicate-step-id", "invalid-source", "missing-message", "user-model-metrics",
        "dispatch-metrics", "dispatch-reasoning", "negative-call-count", "invalid-timestamp", "duplicate-call-id",
        "orphan-result", "current-unresolvable-ref", "image-audio-mismatch", "audio-image-mismatch"])
def test_invalid_structural_contracts_fail_before_normalizing_plausible_data(tmp_path, document):
    with pytest.raises(tv.LoadError) as captured:
        _load(tmp_path, copy.deepcopy(document))
    assert captured.value.code == "invalid_atif"


@pytest.mark.parametrize("invalid_children", [
    [_document(trajectory_id=None)],
    [_document(trajectory_id="duplicate"), _document(trajectory_id="duplicate")],
])
def test_embedded_trajectory_identity_is_required_and_unique_within_its_parent(tmp_path, invalid_children):
    with pytest.raises(tv.LoadError) as captured:
        _load(tmp_path, _document(subagent_trajectories=invalid_children))
    assert captured.value.code == "invalid_atif"


def test_legacy_session_only_child_reference_is_retained_without_discovery(tmp_path):
    doc = _document(_step(1, "agent", "Legacy dispatch", tool_calls=[_call("child", name="delegate")],
        observation={"results": [{"source_call_id": "child", "subagent_trajectory_ref": [{"session_id": "legacy-child"}]}]}),
        version="ATIF-v1.6")
    run = _load(tmp_path, doc)
    assert len(run.steps) == 1
    assert run.raw["_atif_document"] == doc
    assert not run.steps[0]["is_sub_agent"]


@pytest.mark.parametrize("constant,value", [
    ("MAX_DOCUMENTS", 1), ("MAX_EMBEDDED_DEPTH", 0), ("MAX_STEPS", 1),
    ("MAX_JSON_BYTES", 100), ("MAX_JSON_NODES", 5),
])
def test_resource_limits_reject_small_over_budget_inputs_before_partial_import(tmp_path, monkeypatch, constant, value):
    from agent_trajviz.insight.formats import atif

    doc = _family()
    monkeypatch.setattr(atif, constant, value)
    with pytest.raises(tv.LoadError) as captured:
        _load(tmp_path, doc)
    assert captured.value.code == "size_limit"


def test_token_id_arrays_do_not_consume_the_json_node_budget(tmp_path):
    # An RL rollout with 40 x 30,000 prompt token IDs has about 1.2M array
    # items: over the 1,000,000-item structure budget, far under 64 MiB.
    ids = list(range(30_000))
    steps = [_step(1, "user", "Run the recorded rollout")]
    steps.extend(_step(position, "agent", f"Rollout turn {position}", llm_call_count=1,
                       metrics={"prompt_tokens": len(ids), "completion_tokens": 1, "prompt_token_ids": ids})
                 for position in range(2, 42))
    steps[-1]["metrics"].update(completion_token_ids=[17], logprobs=[-0.25])
    doc = _document(*steps)
    run = _load(tmp_path, doc)
    assert len(run.steps) == 41
    assert run.raw["_atif_document"] == doc
    assert run.metrics["tokens"]["input"] == 40 * len(ids)
    for step in run.steps[1:]:
        native = step["_atif"]
        assert native["token_array_lengths"]["prompt_token_ids"] == len(ids)
        assert not {"prompt_token_ids", "completion_token_ids", "logprobs"} & set(native["metrics"])
        assert native["metrics"]["prompt_tokens"] == len(ids)
        retained = _resolve(run.raw["_atif_document"], native["step_pointer"] + "/metrics/prompt_token_ids")
        assert retained == ids
    assert run.steps[-1]["_atif"]["token_array_lengths"] == {
        "prompt_token_ids": len(ids), "completion_token_ids": 1, "logprobs": 1}
    assert "token_array_lengths" not in run.steps[0]["_atif"]


def test_selected_source_byte_limit_applies_before_native_decode(tmp_path, monkeypatch):
    from agent_trajviz.insight import loaders

    path = _write(tmp_path, _document())
    monkeypatch.setattr(loaders, "MAX_SELECTED_SOURCE_BYTES", 100)
    with pytest.raises(tv.LoadError) as captured:
        tv.load(path, format="atif")
    assert captured.value.code == "size_limit"


def test_absent_atif_usage_and_outcomes_are_null_across_metrics_health_and_charts(tmp_path):
    run = _load(tmp_path, _document(_step(1, "user", "Inspect missing telemetry"),
        _step(2, tool_calls=[_call("read")], observation={"results": [{"source_call_id": "read", "content": "Recorded output"}]})))
    metrics = run.metrics
    assert all(value is None for value in metrics["tokens"].values())
    for key in ("total_duration", "avg_duration", "avg_tokens_per_step", "tokens_per_second",
                "output_tokens_per_sec", "tool_success", "tool_fail", "tool_success_rate"):
        assert metrics[key] is None, key
    assert metrics["data_quality"]["source"] == "native"
    assert metrics["data_quality"]["profile"] == "atif"
    assert all(verdict["status"] == "unavailable" for verdict in run.health)
    token_rows = run.view("token_usage").data["steps"]
    assert token_rows[1]["total"] is token_rows[1]["fresh_input"] is token_rows[1]["cache_read"] is None
    assert run.view("steps").data[1]["tokens_total"] is None
    assert run.view("step_analytics").data[1]["tok_total"] is None
    assert run.view("step_durations").data["average_s"] is None
    assert run.view("tool_outcomes").data["calls"][0]["ok"] is None
    assert run.view("agents").data[0]["total_tokens"] is None
    assert run.view("agents").data[0]["error_count"] is None
    assert run.view("agent_tokens").data["agents"][0]["total"] is None


def test_derived_complete_token_population_is_usable_without_claiming_direct_observation(tmp_path):
    run = _load(tmp_path, _document(_step(1, "user", "Inspect known usage"),
        _step(2, llm_call_count=1, metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 60})))
    quality = run.view("data_quality").data
    total = quality["fields"]["tokens.total"]
    assert total["status"] == "partial" and total["observed"] == 0 and total["derived"] == total["total"] == 1
    assert run.metrics["tokens"] == {"total": 140, "input": 100, "output": 40, "reasoning": None,
                                      "cache_read": 60, "cache_write": None}
    assert run.metrics["avg_cache_ratio"] is not None
    assert run.metrics["output_input_ratio"] == 0.4
    cache = next(item for item in run.health if item["metric"] == "Cache Efficiency")
    assert cache["status"] != "unavailable"
    row = run.view("token_usage").data["steps"][1]
    assert row["fresh_input"] == 40 and row["cache_read"] == 60 and row["output"] == 40
    assert row["total"] == 140
    assert row["cache_write"] is row["reasoning"] is None
    assert row["availability"]["tokens.total"] == "derived"
    agent = run.view("agent_tokens").data["agents"][0]
    assert agent["segments"]["fresh"] == 40 and agent["segments"]["cache_read"] == 60


def test_partial_populations_do_not_form_confident_ratios_from_different_steps(tmp_path):
    run = _load(tmp_path, _document(_step(1, "user", "Inspect incomplete usage"),
        _step(2, metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 60}),
        _step(3, metrics={"prompt_tokens": 200})))
    assert run.metrics["tokens"]["total"] == 140
    assert run.metrics["tokens"]["input"] == 300
    for key in ("avg_cache_ratio", "output_input_ratio", "tokens_per_second"):
        assert run.metrics[key] is None
    quality = run.metrics["data_quality"]["fields"]
    assert quality["tokens.total"]["derived"] == 1 and quality["tokens.total"]["unavailable"] == 1
    assert run.view("agents").data[0]["cache_efficiency_pct"] is None
    assert run.view("agent_tokens").data["agents"][0]["segments"]["fresh"] is None
    assert run.view("token_usage").data["steps"][2]["total"] is None
    assert run.view("token_usage").data["steps"][2]["fresh_input"] is None
    assert next(item for item in run.health if item["metric"] == "Cache Efficiency")["status"] == "unavailable"


def test_copied_context_preserves_recorded_values_without_recounting_prior_usage(tmp_path):
    run = _load(tmp_path, _document(_step(1, "user", "Continue visible work"),
        _step(2, "agent", "Previous context", is_copied_context=True,
              metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 60}),
        _step(3, "agent", "Current work", llm_call_count=1,
              metrics={"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0})))
    assert _fields(run, 1)["values"]["tokens.total"] == 140
    assert run.steps[1]["_atif"]["is_copied_context"] is True
    assert run.metrics["tokens"]["total"] == 15
    assert run.view("session_tasks").data["usage"]["tokens"] == 15
    assert run.view("data_quality").data["fields"]["tokens.total"]["total"] == 1


def test_native_text_cannot_bypass_selected_byte_limit_via_portable_export_probe(tmp_path, monkeypatch):
    from agent_trajviz.insight import loaders
    from agent_trajviz.insight.formats import otlp_files

    doc = _document(_step(1, "user", "Inspect the literal agent-trajviz-trajectory marker only."), _step(2))
    source = _write(tmp_path, doc)
    monkeypatch.setattr(loaders, "MAX_SELECTED_SOURCE_BYTES", 100)
    original_open = otlp_files._open_file

    class GuardedProbe:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *arguments):
            return self.handle.__exit__(*arguments)

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            assert size >= 0, "A native source's false-positive export probe must remain bounded"
            return self.handle.read(size)

    monkeypatch.setattr(otlp_files, "_open_file", lambda path: GuardedProbe(original_open(path)))
    with pytest.raises(tv.LoadError) as captured:
        tv.load(source, format="atif")
    assert captured.value.code == "size_limit"


def test_copied_tool_calls_remain_inspectable_without_becoming_new_runtime_work(tmp_path):
    from agent_trajviz.awe import inspect_trajectory
    from agent_trajviz.insight import chart_data

    old_calls = [_call("old-write", name="write", arguments={"file_path": "src/previous.py", "content": "old work"}),
                 _call("old-test", name="bash", arguments={"command": "python -m pytest tests/test_previous.py -q"})]
    doc = _document(_step(1, "user", "Continue current work without repeating the copied steps"),
        _step(2, "agent", "Copied implementation and tests", is_copied_context=True, tool_calls=old_calls,
              observation={"results": [{"source_call_id": "old-write", "content": "File written"},
                                       {"source_call_id": "old-test", "content": "1 passed in 0.2s"}]},
              metrics={"prompt_tokens": 100, "completion_tokens": 40, "cached_tokens": 60, "cost_usd": 1.5}),
        _step(3, "agent", "Current reply only", metrics={"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0,
                                                          "cost_usd": 0.05}))
    run = _load(tmp_path, doc)
    assert len(run.steps) == 3 and len(run.steps[1]["tool_calls"]) == 2
    copied = _fields(run, 1)
    assert len(copied["tool_calls"]) == 2
    assert all(item["fields"]["tool_inputs"]["status"] == "observed" for item in copied["tool_calls"])
    assert copied["values"]["tokens.total"] == 140
    assert run.raw["_atif_document"]["steps"][1]["metrics"]["cost_usd"] == 1.5
    assert run.metrics["tokens"]["total"] == 15
    assert run.metrics["tool_call_count"] == 0 and run.metrics["tool_breakdown"] == {}
    assert run.metrics["delegated_call_count"] == 0
    assert run.view("tool_usage").data["tools"] == []
    assert run.view("tool_outcomes").data["calls"] == []
    assert run.view("tool_durations").data["tools"] == []
    quality = run.view("data_quality").data["fields"]
    assert all(quality[key]["observed"] == quality[key]["total"] == 0
               for key in ("tool_inputs", "tool_outputs", "tool_outcomes", "tool_duration"))
    assert run.view("agents").data[0]["tool_call_count"] == 0
    assert run.view("file_interactions").data["files"] == []
    assert run.view("tool_sequences").data == []
    assert run.view("repeated_searches").data == []
    assert run.view("edit_thrash").data == []
    lanes = run.view("agent_swimlane").data["lanes"]
    runtime_segments = [segment for lane in lanes if lane["id"] != "__user__" for segment in lane["segments"]]
    assert sum(segment["tool_calls"] for segment in runtime_segments) == 0
    assert sum(segment["tokens"] or 0 for segment in runtime_segments) == 15
    timelines = chart_data.run_timelines([{"run_id": "copied-check", "steps": run.steps}])
    assert sum(segment["tool_calls"] for segment in timelines["runs"][0]["segments"]) == 0
    assert sum(segment["tokens"] or 0 for segment in timelines["runs"][0]["segments"]) == 15
    inspected = inspect_trajectory(run)
    assert inspected["files"] == inspected["tests"] == []
    assert inspected["counts"]["tool_calls"] == inspected["counts"]["test_runs"] == 0
    assert run.view("session_tasks").data["usage"]["tokens"] == 15
    assert len(run.steps[1]["tool_calls"]) == 2


def test_copied_timestamps_do_not_expand_current_runtime_wall_clock(tmp_path):
    run = _load(tmp_path, _document(
        _step(1, "user", "Copied earlier request", is_copied_context=True, timestamp="2025-01-01T00:00:00Z"),
        _step(2, "agent", "Copied earlier reply", is_copied_context=True, timestamp="2025-01-01T00:01:00Z"),
        _step(3, "user", "Current request", timestamp="2026-01-01T00:00:00Z"),
        _step(4, "agent", "Current reply", timestamp="2026-01-01T00:00:10Z",
              metrics={"prompt_tokens": 10, "completion_tokens": 5, "cached_tokens": 0}),
    ))
    assert run.metrics["wall_clock"] == 10
    assert run.steps[0]["time_created_ms"] == 1735689600000
