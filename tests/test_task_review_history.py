"""Source, provenance and replay contracts for both task review editors."""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from agent_trajviz.insight import task_review_history as history
from agent_trajviz.insight.task_definitions import project_task_groups, read_task_definitions_file
from agent_trajviz.insight.task_intents import (
    _legacy_intents_binding,
    build_task_intent_review,
    create_task_intents,
    read_task_intents,
    save_task_intent_segment,
)
from agent_trajviz.insight.tasks import build_task_usage_ledger
from test_task_intents import mixed_recording

PROVENANCE = {
    "reviewer": "本地 reviewer",
    "timestamp": "2026-12-02T01:10:11.101Z",
    "reason": "Record this correction.\nLeave <literal> reviewer text intact.",
}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode()).hexdigest()


def _edit(run, doc, *, label="Corrected 中文 task"):
    previous = history.replay_task_review_revision(run, doc)
    if doc.kind == "definitions":
        previous["groups"] = [{"id": "related", "title": label, "prompt_positions": [70, 1]}]
        return previous
    return save_task_intent_segment(run, previous, prompt_position=1, step_positions=[2, 100, 120],
                                    title=label, segment_id="correction").to_dict()


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_record_replay_and_restore_preserve_source_usage_and_provenance(kind):
    run = mixed_recording()
    original = run.to_dict(include_raw=True)
    ledger = build_task_usage_ledger(run)
    initial = history.create_task_review_history(run, kind=kind)
    changed = _edit(run, initial)
    first = history.append_task_review_revision(run, initial, result=changed,
        expected_document_sha256=initial.sha256, **PROVENANCE)
    second = history.append_task_review_revision(run, first, result=_edit(run, first, label="Refined intent"),
        expected_document_sha256=first.sha256, **{**PROVENANCE, "reviewer": "Second reviewer"})
    restored = history.restore_task_review_revision(run, second, revision=1,
        expected_document_sha256=second.sha256, **{**PROVENANCE, "reason": "Restore the first revision."})
    [a, b, c] = restored.to_dict()["revisions"]
    assert a == {"revision": 1, "parent_sha256": _digest(initial.to_dict()["baseline"]),
                 **PROVENANCE, "result": changed}
    assert b["revision"] == 2 and b["parent_sha256"] == _digest(a) and b["reviewer"] == "Second reviewer"
    assert c["revision"] == 3 and c["parent_sha256"] == _digest(b) and c["result"] == changed
    assert history.replay_task_review_revision(run, restored, revision=0) == initial.to_dict()["baseline"]
    assert history.replay_task_review_revision(run, restored, revision=2) == b["result"]
    assert history.replay_task_review_revision(run, restored) == changed
    assert not initial.document["revisions"]
    assert copy.deepcopy(restored) is restored

    data = restored.to_json_bytes()
    assert restored.sha256 == hashlib.sha256(data).hexdigest()
    assert b"PRIVATE_SOURCE_" not in data and "本地 reviewer".encode() in data
    assert history.read_task_review_history(run, data).to_json_bytes() == data
    detached = restored.to_dict()
    detached["revisions"][0]["reason"] = "Mutation attempt"
    assert restored.document["revisions"][0]["reason"] == PROVENANCE["reason"]
    with pytest.raises(TypeError):
        restored.document["revisions"][0]["result"]["source"]["step_count"] = 0

    selected = history.replay_task_review_revision(run, restored)
    if kind == "definitions":
        report = project_task_groups(run, ledger, selected)
        assert report["groups"][0]["prompt_positions"] == [1, 70]
        assert 100 in report["groups"][0]["step_positions"]
        assert report["groups"][0]["usage"]["tokens"] + ledger["unassigned_usage"]["tokens"] == ledger["usage"]["tokens"]
    else:
        report = build_task_intent_review(run, selected)
        assert report["segments"][0]["step_positions"] == [2, 100, 120]
        assert report["segments"][0]["usage"]["tokens"] == 30
        assert report["segments"][0]["usage"]["cached_input"] == 12
        assert report["usage"] == ledger["usage"]
        assert report["reconciliation"]["status"] == "reconciled"
    assert run.to_dict(include_raw=True) == original and build_task_usage_ledger(run) == ledger


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_replay_preserves_nonempty_legacy_document_and_readers(kind, tmp_path):
    run = mixed_recording()
    empty = history.create_task_review_history(run, kind=kind)
    legacy = _edit(run, empty)
    baseline = history.create_task_review_history(run, kind=kind, baseline=legacy)
    assert history.replay_task_review_revision(run, baseline, revision=0) == legacy
    payload = json.dumps(legacy, ensure_ascii=False, indent=2).encode()
    selected = tmp_path / "legacy.json"
    selected.write_bytes(payload)
    loaded = (read_task_definitions_file(selected) if kind == "definitions"
              else read_task_intents(run, payload).to_dict())
    assert loaded == legacy and selected.read_bytes() == payload
    changed = history.append_task_review_revision(run, baseline, result=empty.to_dict()["baseline"], **PROVENANCE)
    assert history.replay_task_review_revision(run, changed, revision=0) == legacy
    assert history.replay_task_review_revision(run, changed) == empty.to_dict()["baseline"]


def test_intent_revision_history_retains_a_supported_legacy_source_pin():
    run = mixed_recording()
    portable = create_task_intents(run).to_dict()
    legacy_pin = _legacy_intents_binding(run, build_task_usage_ledger(run))
    legacy = {**portable, "source": {**portable["source"], "snapshot_sha256": legacy_pin}}
    assert portable["source"]["snapshot_sha256"] != legacy_pin
    initial = history.create_task_review_history(run, kind="intents", baseline=read_task_intents(run, json.dumps(legacy).encode()))
    changed = history.append_task_review_revision(run, initial, result=_edit(run, initial), **PROVENANCE)
    assert changed.document["source"]["snapshot_sha256"] == legacy_pin
    assert history.replay_task_review_revision(run, changed, revision=0) == legacy
    read = history.read_task_review_history(run, changed.to_json_bytes())
    assert history.validate_task_review_history_import(run, read, initial).sha256 == changed.sha256
    with pytest.raises(history.TaskReviewHistoryError, match="Invalid source-bound task review history.") as err:
        history.append_task_review_revision(run, changed, result=portable, **PROVENANCE)
    assert err.value.code == "invalid_task_review_history_result"


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_import_requires_matching_editor_baseline_and_full_prefix(kind):
    run = mixed_recording()
    empty = history.create_task_review_history(run, kind=kind)
    result = _edit(run, empty)
    first = history.append_task_review_revision(run, empty, result=result, **PROVENANCE)
    second = history.append_task_review_revision(run, first, result=_edit(run, first, label="Changed"), **PROVENANCE)
    fork = history.append_task_review_revision(run, empty, result=result, **{**PROVENANCE, "reviewer": "Other reviewer"})
    different_baseline = history.create_task_review_history(run, kind=kind, baseline=result)
    assert history.validate_task_review_history_import(run, second, first, expected_kind=kind) is second
    assert history.validate_task_review_history_import(run, first, expected_kind=kind) is first
    for prior, candidate in ((second, first), (first, fork), (first, different_baseline)):
        with pytest.raises(history.TaskReviewHistoryError) as err:
            history.validate_task_review_history_import(run, candidate, prior, expected_kind=kind)
        assert err.value.code == "task_review_history_import_conflict"
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.validate_task_review_history_import(run, second, expected_kind=(
            "intents" if kind == "definitions" else "definitions"))
    assert err.value.code == "task_review_history_kind_mismatch"


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_import_revalidates_every_historical_snapshot_with_original_owner(kind):
    run = mixed_recording()
    empty = history.create_task_review_history(run, kind=kind)
    first = history.append_task_review_revision(run, empty, result=_edit(run, empty), **PROVENANCE)
    second = history.append_task_review_revision(run, first, result=_edit(run, first, label="Valid head"), **PROVENANCE)
    document = second.to_dict()
    bad_history = document["revisions"][0]["result"]
    if kind == "definitions":
        bad_history["groups"][0]["prompt_positions"] = [2]
    else:
        bad_history["segments"][0]["prompt_position"] = 70
    document["revisions"][1]["parent_sha256"] = _digest(document["revisions"][0])
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.validate_task_review_history(run, document)
    assert err.value.code == "invalid_task_review_history_result"
    other = mixed_recording()
    other.steps[100]["parent_id"] = "new parent"
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.read_task_review_history(other, second.to_json_bytes())
    assert err.value.code == "task_review_history_snapshot_mismatch"


@pytest.mark.parametrize(("kind", "field"), [("definitions", "groups"), ("intents", "segments")])
def test_direct_history_constructor_requires_closed_results_and_safe_unicode(kind, field):
    run = mixed_recording()
    empty = history.create_task_review_history(run, kind=kind)
    edited = _edit(run, empty)
    first = history.append_task_review_revision(run, empty, result=edited, **PROVENANCE)
    for target in ("baseline", "revision"):
        for invalid_text in ("PRIVATE_ONLY_PROBE", "\ud800"):
            doc = first.to_dict()
            if target == "baseline":
                doc["baseline"] = copy.deepcopy(edited)
                value = doc["baseline"]
            else:
                value = doc["revisions"][0]["result"]
            value[field][0]["raw_prompt"] = invalid_text
            if target == "baseline":
                doc["revisions"][0]["parent_sha256"] = _digest(doc["baseline"])
            with pytest.raises(history.TaskReviewHistoryError) as err:
                history.TaskReviewHistory(doc)
            assert err.value.code == "invalid_task_review_history_result"
            assert "PRIVATE_ONLY_PROBE" not in str(err.value)


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_conflicting_edits_and_invalid_metadata_do_not_change_head(kind):
    run = mixed_recording()
    empty = history.create_task_review_history(run, kind=kind)
    original = empty.to_json_bytes()
    result = _edit(run, empty)
    first = history.append_task_review_revision(run, empty, result=result, **PROVENANCE)
    assert history.append_task_review_revision(run, first, result=result, **PROVENANCE) is first
    assert history.restore_task_review_revision(run, first, revision=1, **PROVENANCE) is first
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.append_task_review_revision(run, first, result=result,
            expected_document_sha256=empty.sha256, **PROVENANCE)
    assert err.value.code == "task_review_history_revision_conflict"
    for field, value in (("reviewer", " extra space"), ("reviewer", "x\0y"), ("reason", ""), ("reason", "x" * 4097),
                         ("timestamp", "2026-12-02T01:10:11"), ("timestamp", "2026-12-02T01:10:11-00:00")):
        with pytest.raises(history.TaskReviewHistoryError) as err:
            history.append_task_review_revision(run, empty, result=result, **{**PROVENANCE, field: value})
        assert err.value.code == f"invalid_task_review_history_{field}"
    for revision in (False, -1, 2, 1.0, "1"):
        with pytest.raises(history.TaskReviewHistoryError) as err:
            history.replay_task_review_revision(run, first, revision=revision)
        assert err.value.code == "invalid_task_review_history_revision"
    assert empty.to_json_bytes() == original


@pytest.mark.parametrize("data", [b"[]", b"{\"extra\":2,\"extra\":3}", b"{\"variant\":NaN}", b"{\"extra\":\"\\ud800\"}", b"\xff"])
def test_rejects_malformed_json_and_nonobject_root(data):
    with pytest.raises(history.TaskReviewHistoryError):
        history.read_task_review_history(mixed_recording(), data)


@pytest.mark.parametrize("kind", ["definitions", "intents"])
def test_packaged_schema_is_closed_and_independent(kind):
    jsonschema = pytest.importorskip("jsonschema")
    run = mixed_recording()
    initial = history.create_task_review_history(run, kind=kind)
    document = history.append_task_review_revision(run, initial, result=_edit(run, initial), **PROVENANCE).to_dict()
    schema = history.task_review_history_schema()
    verify = jsonschema.Draft202012Validator(schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER)
    verify.check_schema(schema)
    verify.validate(document)
    corrupted = copy.deepcopy(document)
    corrupted["revisions"][0]["reviewer"] = " "
    assert not verify.is_valid(corrupted)
    corrupted = copy.deepcopy(document)
    corrupted["kind"] = "intents" if kind == "definitions" else "definitions"
    assert not verify.is_valid(corrupted)
    corrupted = copy.deepcopy(document)
    corrupted["revisions"][0]["result"]["authority"] = "not permitted"
    assert not verify.is_valid(corrupted)
    schema.clear()
    assert history.task_review_history_schema()["additionalProperties"] is False


def test_rejects_changed_parent_digest_and_bounds(monkeypatch):
    run = mixed_recording()
    baseline = history.create_task_review_history(run, kind="definitions")
    first = history.append_task_review_revision(run, baseline, result=_edit(run, baseline), **PROVENANCE)
    forged = first.to_dict()
    forged["revisions"][0]["parent_sha256"] = "0" * 64
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.validate_task_review_history(run, forged)
    assert err.value.code == "invalid_task_review_history_revision"
    monkeypatch.setattr(history, "MAX_REVISIONS", 1)
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.restore_task_review_revision(run, first, revision=0, **PROVENANCE)
    assert err.value.code == "task_review_history_limit"
    monkeypatch.setattr(history, "MAX_BYTES", 20)
    with pytest.raises(history.TaskReviewHistoryError) as err:
        history.read_task_review_history(run, first.to_json_bytes())
    assert err.value.code == "invalid_task_review_history_json"
