"""An ATIF archive pointer is meaningful only with its pinned member."""

from __future__ import annotations

import json

import jsonschema

import agent_trajviz as tv
from test_atif_archive_families import _archive, _by_member, _validate_view
from test_atif_conformance import _resolve


def test_archive_task_and_graph_references_keep_their_source_member(tmp_path):
    path, _ = _archive(tmp_path)
    run = tv.load(path)
    receipts = _by_member(run)
    documents = run.raw["_atif_archive"]["members"]
    graph = _validate_view(run, "execution_evidence")
    tasks = _validate_view(run, "session_tasks")
    latency = _validate_view(run, "usage_latency", group_by="context")

    def source_value(ref):
        file = receipts[ref["member_id"]]["name"]
        return _resolve(documents[file], ref["json_pointer"])

    assert source_value(tasks["tasks"][0]["prompt_ref"])["message"] == "Root prompt"
    step_sources = [node["source_ref"] for node in graph["nodes"] if node["kind"] == "step"]
    assert len(step_sources) == len(run.steps)
    assert [source_value(ref)["message"] for ref in step_sources] == [step["text_preview"] for step in run.steps]
    assert len({ref["member_id"] for ref in step_sources}) == 3
    latency_sources = [ref for row in latency["rows"] for ref in row["source_refs"]]
    assert {ref["member_id"] for ref in latency_sources} == {ref["member_id"] for ref in step_sources}
    assert all(source_value(ref)["message"] for ref in latency_sources)

    for view in run.views().values():
        jsonschema.Draft202012Validator(tv.view_schema(view.id)).validate(view.to_dict())

    restored = tv.Trajectory.from_dict(run.to_dict(include_raw=False))
    assert restored.view("execution_evidence").data == graph
    assert restored.view("session_tasks").data == tasks
    assert restored.view("usage_latency", group_by="context").data == latency


def test_masked_clock_aliases_do_not_appear_as_source_coordinates(tmp_path):
    original = tv.load(_archive(tmp_path)[0])
    replay = tv.Trajectory.from_dict(json.loads(tv.prepare_masked_replay(original).to_json_bytes()))
    replay = tv.read_analysis_bundle(tv.prepare_analysis_bundle(replay).to_zip_bytes()).run
    assert replay.metrics["wall_clock"] is None
    graph = _validate_view(replay, "execution_evidence")
    assert all("member_id" not in node["source_ref"] for node in graph["nodes"])
    assert all("member_id" not in ref for edge in graph["relations"] for ref in edge["source_refs"])
