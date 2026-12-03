"""Explicit ATIF archive graphs retain exact offline member evidence."""
from __future__ import annotations

from hashlib import sha256
from html import unescape
import json
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.charts.gantt import build_execution_gantt_chart
from test_atif_conformance import _call, _document, _resolve, _step
from test_tasks_workflow_http import _call as call_dashboard, _load, tasks_dashboard as tasks_dashboard

_ROOT = "capture/root.json"
_NEXT = "capture/next.json"
_CHILD = "capture/subagents/child.json"
_MANIFEST = "atif-family.json"


def _fixture():
    root = _document(
        _step(1, "user", "Root prompt", timestamp="2026-12-02T12:00:00Z"),
        _step(2, message="Root action", timestamp="2026-12-02T12:01:00Z",
              metrics={"prompt_tokens": 10, "completion_tokens": 2}, tool_calls=[_call("child-launch", name="task")],
              observation={"results": [{"source_call_id": "child-launch", "content": "",
                                        "subagent_trajectory_ref": [
                                            {"trajectory_id": "child", "trajectory_path": "subagents/child.json"},
                                            {"trajectory_id": "embedded"},
                                        ]}]}),
        continued_trajectory_ref="next.json",
        final_metrics={"total_prompt_tokens": 998, "total_completion_tokens": 999, "total_cost_usd": 0.25},
        subagent_trajectories=[_document(_step(message="Embedded action", metrics={"prompt_tokens": 2, "completion_tokens": 1}),
                                        trajectory_id="embedded")],
    )
    continuation = _document(
        _step(1, message="Copied action", is_copied_context=True, metrics={"prompt_tokens": 10, "completion_tokens": 2}),
        _step(2, message="Continuation action", timestamp="2026-12-02T11:00:00Z",
              metrics={"prompt_tokens": 20, "completion_tokens": 4}),
        trajectory_id="continuation", version="ATIF-v1.7", unprojected_extension="Raw retained",
    )
    child = _document(_step(message="File-backed child action", timestamp="2026-12-02T13:00:00Z",
                            metrics={"prompt_tokens": 3, "completion_tokens": 1}),
                      trajectory_id="child", continued_trajectory_ref="https://example.invalid/inert.json")
    return {_ROOT: root, _NEXT: continuation, _CHILD: child}


def _archive(tmp_path, documents=None, *, manifest_updates=None, body_overrides=None,
             extras=(), filename="family.zip"):
    documents = documents if documents is not None else _fixture()
    bodies = {name: json.dumps(value, ensure_ascii=False).encode() for name, value in documents.items()}
    manifest = {"type": "agent-trajviz-atif-family", "schema_version": 1, "root": _ROOT,
                "members": {name: sha256(body).hexdigest() for name, body in bodies.items()}}
    manifest.update(manifest_updates or {})
    bodies.update(body_overrides or {})
    path = tmp_path / filename
    with ZipFile(path, "w", compression=ZIP_DEFLATED) as archive:
        # Physical ZIP order is independent of the documented family order.
        for member, body in sorted(bodies.items(), reverse=True):
            archive.writestr(member, body)
        archive.writestr(_MANIFEST, json.dumps(manifest))
        for item, data in extras:
            archive.writestr(item, data)
    return path, bodies


def _by_member(run):
    return {item["id"]: item for item in run.import_report["members"]}


def _validate_view(run, name, **options):
    schema = tv.view_schema(name)
    view = run.view(name, **options)
    jsonschema.Draft202012Validator(schema).validate(view.to_dict())
    return view.data


def test_qualified_members_preserve_native_sources_causal_links_and_accounting(tmp_path, monkeypatch):
    path, bodies = _archive(tmp_path)
    expected_archive_sha = sha256(path.read_bytes()).hexdigest()
    def fail_network(*_args, **_kwargs):
        pytest.fail("Import should not fetch recorded references")
    monkeypatch.setattr("urllib.request.urlopen", fail_network)
    monkeypatch.setattr("socket.create_connection", fail_network)
    run = tv.load(path)
    assert run.format == "atif" and run.sha256 == expected_archive_sha
    assert run.import_report["adapter"]["dialect"] == "ATIF-v1.8"
    assert run.import_report["source"]["container"] == "archive"
    receipts = _by_member(run)
    doc_names = [item["name"] for item in receipts.values() if item["role"] in {"parent", "data"}]
    assert set(doc_names) == set(bodies)
    assert all(recv["sha256"] == sha256(bodies[recv["name"]]).hexdigest()
               and recv["byte_size"] == len(bodies[recv["name"]])
               for recv in receipts.values() if recv["name"] in bodies)
    assert {item["role"] for item in receipts.values()} == {"container", "manifest", "parent", "data"}
    assert [step["text_preview"] for step in run.steps] == [
        "Root prompt", "Root action", "Embedded action", "Copied action", "Continuation action", "File-backed child action",
    ]
    assert [step["is_sub_agent"] for step in run.steps] == [False, False, True, False, False, True]
    assert run.raw["metadata"]["sub_agent_count"] == 2
    docs = run.raw["_atif_archive"]["members"]
    scopes = {step["_atif"]["document_pointer"] for step in run.steps}
    assert len(scopes) == 4
    child, continuation = run.steps[5], run.steps[4]
    assert child["_spawn_call_id"] == "child-launch" and child["parent_id"] == run.steps[1]["id"]
    assert "_spawn_call_id" not in continuation and not continuation.get("parent_id")
    assert continuation["_atif"]["continued_from_document_pointer"] == run.steps[0]["_atif"]["document_pointer"]
    assert len(run.raw["_atif_archive"]["links"]) == 2
    for link in run.raw["_atif_archive"]["links"]:
        source = link["source_ref"]
        selected = docs[receipts[source["member_id"]]["name"]]
        assert isinstance(_resolve(selected, source["json_pointer"]), str)
    for position in range(len(run.steps)):
        view = _validate_view(run, "field_evidence", step_position=position)
        tool_fields = [fact for call in view["tool_calls"] for fact in call["fields"].values()]
        for fact in [*view["fields"].values(), *tool_fields]:
            assert fact["source_refs"]
            for source in fact["source_refs"]:
                selected = receipts[source["member_id"]]
                assert source["step_position"] == position
                assert _resolve(docs[selected["name"]], source["json_pointer"]) is not None
    assert run.metrics["wall_clock"] is None
    assert build_execution_gantt_chart(run.steps) is None
    latency = _validate_view(run, "usage_latency")["latency"]
    assert latency["session_duration"]["value"] is None
    assert latency["recorded_timestamp_span"]["value"] is None
    assert run.metrics["tokens"]["total"] == 43
    execution = _validate_view(run, "execution_evidence")
    assert sum(link["kind"] == "spawns" and link["resolution"] == "resolved" for link in execution["relations"]) >= 2
    tasks = _validate_view(run, "session_tasks")
    assert len(tasks["tasks"]) == 1
    assert tasks["usage"]["tokens"] == 43
    assert tasks["tasks"][0]["usage"]["tokens"] == 19
    assert any("without opening paths" in warning for warning in run.warnings)
    assert any("Cross-member timing" in warning for warning in run.warnings)
    assert any("unprojected_extension" in name for name in run.import_report["unsupported_fields"])


@pytest.mark.parametrize("include_raw", [False, True])
def test_archive_provenance_and_separate_data_survive_portable_reload(tmp_path, include_raw):
    path, _ = _archive(tmp_path)
    run = tv.load(path, format="atif")
    evidence = [run.view("field_evidence", step_position=i).data for i in range(len(run.steps))]
    saved = tmp_path / "portable.json"
    saved.write_text(json.dumps(run.to_dict(include_raw=include_raw)), encoding="utf-8")
    path.unlink()
    restored = tv.load(saved)
    assert restored.import_report == run.import_report
    assert restored.metrics["wall_clock"] is None
    assert restored.metrics["tokens"] == run.metrics["tokens"]
    assert [restored.view("field_evidence", step_position=i).data for i in range(len(restored.steps))] == evidence
    assert restored.steps[-1]["_atif"]["archive_relationship_source_ref"] == run.steps[-1]["_atif"]["archive_relationship_source_ref"]


def test_masked_archive_replay_keeps_clock_domains_without_member_identities(tmp_path):
    path, _ = _archive(tmp_path)
    original = tv.load(path)
    member_ids = {step["_atif"]["archive_member_id"] for step in original.steps}
    payload = tv.prepare_masked_replay(original).to_json_bytes()
    assert all(member.encode() not in payload for member in member_ids)
    path.unlink()
    restored = tv.Trajectory.from_dict(json.loads(payload))
    aliases = {step["_atif"]["archive_member_id"] for step in restored.steps}
    assert len(aliases) == len(member_ids) == 3
    assert all(alias.startswith("replay-member-") for alias in aliases)
    assert restored.metrics["wall_clock"] is original.metrics["wall_clock"] is None
    assert restored.metrics["tokens"] == original.metrics["tokens"]
    assert build_execution_gantt_chart(restored.steps) is None
    latency = _validate_view(restored, "usage_latency")["latency"]
    assert latency["session_duration"]["value"] is None
    assert latency["recorded_timestamp_span"]["value"] is None
    portable = tv.read_analysis_bundle(tv.prepare_analysis_bundle(restored).to_zip_bytes()).run
    assert portable.metrics["wall_clock"] is None


@pytest.mark.parametrize(("mutation", "pattern"), [
    ("cycle", "cycle or competing owners"),
    ("ambiguous", "cycle or competing owners"),
    ("orphan", "without an unambiguous reference"),
    ("mismatch", "disagree on their session identity"),
    ("different_target", "disagrees with the selected archive document identity"),
    ("different_session", "disagrees with the selected archive session identity"),
    ("duplicate_id", "distinct recorded trajectory IDs"),
    ("embedded_and_file", "both an embedded and an archive document"),
    ("traversal", "simple relative POSIX paths"),
    ("missing", "does not name an explicitly listed"),
])
def test_ambiguous_and_malformed_graph_is_rejected_as_a_whole(tmp_path, mutation, pattern):
    docs = _fixture()
    root = docs[_ROOT]
    observed = root["steps"][1]["observation"]["results"][0]["subagent_trajectory_ref"]
    if mutation == "cycle":
        docs[_NEXT]["continued_trajectory_ref"] = "root.json"
    elif mutation == "ambiguous":
        docs[_NEXT]["continued_trajectory_ref"] = "subagents/child.json"
    elif mutation == "orphan":
        docs["capture/orphan.json"] = _document(trajectory_id="orphan")
    elif mutation == "mismatch":
        docs[_NEXT]["session_id"] = "unrelated"
    elif mutation == "different_target":
        observed[0]["trajectory_id"] = "different"
    elif mutation == "different_session":
        observed[0]["session_id"] = "expected-child-session"
        docs[_CHILD]["session_id"] = "different-child-session"
    elif mutation == "duplicate_id":
        docs[_CHILD]["trajectory_id"] = docs[_NEXT]["trajectory_id"]
    elif mutation == "embedded_and_file":
        observed[0]["trajectory_id"] = "embedded"
    elif mutation == "traversal":
        root["continued_trajectory_ref"] = "../next.json"
    else:
        root["continued_trajectory_ref"] = "missing.json"
    path, _ = _archive(tmp_path, docs)
    with pytest.raises(tv.LoadError, match=pattern):
        tv.load(path)


def test_manifest_hash_duplicates_and_nonregular_zip_entries_fail_closed(tmp_path):
    bad_hash, _ = _archive(tmp_path, body_overrides={_NEXT: b'{"changed":true}'}, filename="changed.zip")
    with pytest.raises(tv.LoadError) as changed:
        tv.load(bad_hash)
    assert changed.value.code == "atif_member_integrity"
    duplicate = _archive(tmp_path, filename="duplicate.zip")[0]
    with pytest.warns(UserWarning, match="Duplicate name"), ZipFile(duplicate, "a") as archive:
        archive.writestr(_MANIFEST, b"{}")
    with pytest.raises(tv.LoadError) as repeated:
        tv.load(duplicate)
    assert repeated.value.code == "unsafe_atif_member"
    symlink = ZipInfo("inert-link")
    symlink.create_system = 3
    symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
    linked, _ = _archive(tmp_path, extras=[(symlink, b"/unread")], filename="linked.zip")
    with pytest.raises(tv.LoadError) as rejected:
        tv.load(linked)
    assert rejected.value.code == "unsafe_atif_member"
    ordinary = tmp_path / "no-manifest.zip"
    with ZipFile(ordinary, "w") as archive:
        archive.writestr(_ROOT, json.dumps(_fixture()[_ROOT]))
    with pytest.raises(tv.LoadError, match="requires atif-family.json"):
        tv.load(ordinary, format="atif")
    valid, _ = _archive(tmp_path)
    with pytest.raises(tv.LoadError, match="Format mismatch"):
        tv.load(valid, format="codex")


def test_copied_document_fingerprint_cannot_attach_as_independent_work(tmp_path):
    documents = _fixture()
    child = documents[_CHILD]
    child.pop("trajectory_id")
    references = documents[_ROOT]["steps"][1]["observation"]["results"][0]["subagent_trajectory_ref"]
    references[0].pop("trajectory_id")
    references.append({"trajectory_path": "subagents/copied.json"})
    documents["capture/subagents/copied.json"] = child
    path, _ = _archive(tmp_path, documents)
    with pytest.raises(tv.LoadError, match="distinct source fingerprints"):
        tv.load(path)


def test_served_field_evidence_reads_qualified_member_after_archive_upload(tasks_dashboard, tmp_path):
    path, _ = _archive(tmp_path)
    run = tv.load(path)
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, path)
    assert json.loads(loaded["import-report-json"])["record_counts"]["normalized"] == len(run.steps)
    final = call_dashboard(tasks_dashboard, client, "inspect_evidence", {"field-evidence-position": 5})
    assert json.loads(final["field-evidence-json"]) == run.view("field_evidence", step_position=5).data
    assert _CHILD in unescape(final["field-evidence-details"])
    assert "href='#tv-position-5'" in final["field-evidence-details"]


def test_file_backed_child_continuation_does_not_copy_its_launch_or_usage(tmp_path):
    documents = _fixture()
    documents[_CHILD]["continued_trajectory_ref"] = "child-next.json"
    documents[_CHILD].pop("trajectory_id")
    documents[_ROOT]["steps"][1]["observation"]["results"][0]["subagent_trajectory_ref"][0].pop("trajectory_id")
    documents["capture/subagents/child-next.json"] = _document(
        _step(message="Continued child work", metrics={"prompt_tokens": 7, "completion_tokens": 1}),
        trajectory_id="child-next",
    )
    run = tv.load(_archive(tmp_path, documents)[0])
    earlier, successor = run.steps[-2:]
    assert earlier["_spawn_call_id"] == "child-launch"
    assert successor["is_sub_agent"] and successor["session_depth"] == earlier["session_depth"] == 1
    assert successor["_atif"]["continued_from_document_pointer"] == earlier["_atif"]["document_pointer"]
    assert successor["_atif"]["parent_document_pointer"] == earlier["_atif"]["parent_document_pointer"]
    assert "_spawn_call_id" not in successor and not successor.get("parent_id")
    tasks = run.view("session_tasks").data
    assert tasks["usage"]["tokens"] == 51
    assert tasks["tasks"][0]["usage"]["tokens"] == 19


def test_global_family_budgets_and_copied_references_do_not_attach_unread_history(tmp_path, monkeypatch):
    from agent_trajviz.insight.formats import atif_files

    path, _ = _archive(tmp_path)
    with monkeypatch.context() as context:
        context.setattr(atif_files, "MAX_STEPS", 5)
        with pytest.raises(tv.LoadError) as large:
            tv.load(path)
    assert large.value.code == "size_limit"
    documents = _fixture()
    documents[_ROOT]["steps"][1]["is_copied_context"] = True
    invalid, _ = _archive(tmp_path, documents, filename="copied-reference.zip")
    with pytest.raises(tv.LoadError, match="without an unambiguous reference"):
        tv.load(invalid)
