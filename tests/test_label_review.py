"""Human label corrections preserve source facts and immutable revision history."""
from __future__ import annotations

import copy
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
import zipfile

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import label_review as review
from agent_trajviz.insight.labels import aggregate_labels
from agent_trajviz.insight.presenters.label_ui import build_label_ui_payload_from_data, validate_labels_for_run
from agent_trajviz.insight.review_notes import review_snapshot_sha256
from agent_trajviz.labeling.taxonomy import DEFAULT_TAXONOMY, load_taxonomy

TIME = "2026-12-02T12:34:56Z"


def fixture(count=145):
    steps = [{"role": "user" if i in (0, 75) else "assistant", "session_id": "controlled-review",
              "raw_index": i, "parts": [{"type": "text", "text": "Controlled source"}],
              "tokens": {"total": 10, "input": 6, "output": 4, "cache_read": 0, "cache_write": 0}}
             for i in range(count)]
    run = tv.Trajectory.from_steps(steps, format="opencode")
    labels = {"schema_version": "trajectory_labels.v2", "taxonomy_version": "v1", "model": "controlled-classifier",
              "trajectory_file": "/inert/never-open-source.json", "metadata": {"unchanged": "中文"},
              "steps": [{"index": s["index"], "raw_index": s["raw_index"], "role": s["role"],
                         "phase": "user" if s["role"] == "user" else "understand",
                         "action": "user_prompt" if s["role"] == "user" else "code_reading",
                         "duration_s": 1.25, "tokens_total": 10, "label_source": "default" if s["role"] == "user" else "llm"}
                        for s in run.steps]}
    return run, labels


def revise(run, labels, doc=None, *, position=100, **changes):
    return review.revise_label_review(run, labels, doc if doc is not None else review.create_label_review(run, labels),
        step_position=position, reviewer="Local reviewer", timestamp=TIME,
        phase="validate", action="validation_run", rationale="The visible tool call runs checks.", **changes)


def test_static_v1_pairs_match_the_packaged_classifier_taxonomy():
    mapping, version = load_taxonomy(DEFAULT_TAXONOMY)
    assert version == "v1"
    assert frozenset((p, a) for p, actions in mapping.items() for a in actions) == review.V1_LABEL_PAIRS


def test_long_review_moves_one_label_without_changing_original_accounting_or_fields():
    run, labels = fixture()
    before_run, before_labels = copy.deepcopy(run.to_dict(include_raw=True)), copy.deepcopy(labels)
    usage = run.view("session_tasks").data["usage"]
    doc = revise(run, labels)
    applied = review.apply_label_review(run, labels, doc)
    old, new = aggregate_labels(labels, trajectory=run), aggregate_labels(applied, trajectory=run)
    assert old["phase_counts"] == {"understand": 143}
    assert new["phase_counts"] == {"understand": 142, "validate": 1}
    assert new["phase_durations"] == {"understand": 177.5, "validate": 1.25}
    expected = copy.deepcopy(labels)
    expected["steps"][100].update(phase="validate", action="validation_run")
    assert applied == expected and labels == before_labels
    assert run.to_dict(include_raw=True) == before_run and run.view("session_tasks").data["usage"] == usage


def test_document_is_closed_deterministic_immutable_and_defensive():
    run, labels = fixture()
    doc = revise(run, labels)
    assert set(doc.to_dict()) == {"type", "schema_version", "source", "corrections"}
    assert set(doc.to_dict()["source"]) == {"snapshot_sha256", "step_count", "baseline_sha256"}
    assert review.read_label_review(run, labels, doc.to_json_bytes()).sha256 == doc.sha256
    assert review.validate_label_review(run, labels, doc).to_json_bytes() == doc.to_json_bytes()
    with pytest.raises(TypeError):
        doc.document["source"]["step_count"] = 0
    exported = doc.to_dict()
    exported["corrections"][0]["revisions"][0]["rationale"] = "Mutated caller copy"
    assert doc.to_dict()["corrections"][0]["revisions"][0]["rationale"] != "Mutated caller copy"
    assert copy.deepcopy(doc) is doc


def test_withdrawal_restores_baseline_and_keeps_prior_bodies():
    run, labels = fixture()
    first = revise(run, labels)
    second = review.revise_label_review(run, labels, first, step_position=100, reviewer="另一个审核者", timestamp=TIME,
        phase="debug", action="debug_reproduction", rationale="Recorded reproduction", expected_document_sha256=first.sha256)
    withdrawn = review.revise_label_review(run, labels, second, step_position=100, reviewer="Local reviewer", timestamp=TIME,
                                         withdraw=True, expected_document_sha256=second.sha256)
    rows = withdrawn.to_dict()["corrections"][0]["revisions"]
    assert [r["revision"] for r in rows] == [1, 2, 3]
    assert rows[0]["rationale"] == "The visible tool call runs checks." and rows[1]["rationale"] == "Recorded reproduction"
    assert set(rows[2]) == {"revision", "parent_sha256", "state", "reviewer", "timestamp"}
    assert rows[0]["parent_sha256"] is None and all(r["parent_sha256"] for r in rows[1:])
    assert review.apply_label_review(run, labels, withdrawn) == labels


@pytest.mark.parametrize("pair", [("custom-phase", "custom-action"), ("unknown", "unknown"), ("validate", "validation_e2e_tests")])
def test_declared_custom_bundled_and_explicit_unknown_pairs_are_supported(pair):
    run, labels = fixture()
    labels["taxonomy_version"] = "custom-v7"
    labels["steps"][1].update(phase="custom-phase", action="custom-action")
    doc = review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=100,
        reviewer="审核者", timestamp=TIME, phase=pair[0], action=pair[1], rationale="Visible evidence reviewed.")
    assert (review.apply_label_review(run, labels, doc)["steps"][100]["phase"],
            review.apply_label_review(run, labels, doc)["steps"][100]["action"]) == pair


@pytest.mark.parametrize("pair", [("validate", "code_reading"), ("undeclared", "pair"), ("user", "user_prompt")])
def test_mismatched_undeclared_and_reserved_user_pairs_are_rejected(pair):
    run, labels = fixture()
    with pytest.raises(review.LabelReviewError, match="Invalid source-bound"):
        review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=100,
            reviewer="Local", timestamp=TIME, phase=pair[0], action=pair[1], rationale="Reviewed.")


def test_injected_path_does_not_change_the_baseline_pin_but_recorded_fields_do():
    run, labels = fixture()
    original = review.label_review_baseline(run, labels)
    labels["_labeled_path"] = "/other/local/path.json"
    assert review.label_review_baseline(run, labels) == original
    doc = revise(run, labels)
    assert "_labeled_path" not in review.apply_label_review(run, labels, doc)
    labels["trajectory_file"] = "/different/inert/declaration.json"
    with pytest.raises(review.LabelReviewError) as error:
        review.validate_label_review(run, labels, doc)
    assert error.value.code == "label_review_source_mismatch"


@pytest.mark.parametrize("changed", ["source", "phase", "model", "taxonomy", "duration", "tokens"])
def test_changed_source_or_any_baseline_assertion_cannot_reuse_review(changed):
    run, labels = fixture()
    doc = revise(run, labels)
    if changed == "source":
        run.steps[10]["parts"][0]["text"] = "Changed source with same coordinates"
    elif changed in {"model", "taxonomy"}:
        labels["model" if changed == "model" else "taxonomy_version"] += "-changed"
    else:
        labels["steps"][100][{"phase": "phase", "duration": "duration_s", "tokens": "tokens_total"}[changed]] = "Changed"
    with pytest.raises(review.LabelReviewError) as error:
        review.validate_label_review(run, labels, doc)
    assert error.value.code == "label_review_source_mismatch"


def test_duplicate_indices_require_explicit_consistent_canonical_position():
    run, labels = fixture(3)
    for step in run.steps:
        step["index"] = 7
    labels["steps"] = [{"index": 7, "phase": "understand", "action": "code_reading"}]
    baseline = review.label_review_baseline(run, labels)
    assert baseline["rows"][0]["step_position"] is None and not baseline["rows"][0]["editable"]
    labels["steps"][0]["step_position"] = 2
    baseline = review.label_review_baseline(run, labels)
    assert baseline["rows"][0]["step_position"] == 2 and baseline["rows"][0]["editable"]
    assert revise(run, labels, position=2).to_dict()["corrections"][0]["step_position"] == 2


def test_explicit_positions_render_distinct_rows_and_keep_baseline_indices():
    run, labels = fixture(3)
    for step in run.steps:
        step["index"] = 7
    labels["steps"] = [
        {"step_position": 1, "phase": "understand", "action": "code_reading", "duration_s": 1},
        {"step_position": 2, "index": 7, "phase": "understand", "action": "file_discovery", "duration_s": 1},
    ]
    baseline = copy.deepcopy(labels)
    charts = build_label_ui_payload_from_data(labels, run=run)
    assert {point for series in charts["timeline_fig"].data for point in series.y if point is not None} == {0, 1, 2}
    applied = review.apply_label_review(run, labels, revise(run, labels, position=1))
    assert applied["steps"][0]["action"] == "validation_run" and applied["steps"][1] == labels["steps"][1]
    assert labels == baseline and all(step["index"] == 7 for step in run.steps)


def test_legacy_opencode_raw_index_is_scoped_to_the_resolved_step():
    run, labels = fixture(3)
    run = replace(run, sha256="a" * 64)
    run.steps[1].update(raw_index=10, _opencode_legacy_raw_index=1)
    assert review.label_review_baseline(run, labels)["rows"][1]["editable"]
    validate_labels_for_run(labels, run)
    replay = tv.Trajectory.from_dict(run.to_dict())
    assert review.label_review_baseline(replay, labels)["rows"][1]["editable"]
    assert not review.label_review_baseline(replace(run, format="custom"), labels)["rows"][1]["editable"]
    assert not review.label_review_baseline(replace(run, sha256=None), labels)["rows"][1]["editable"]
    labels["steps"][1]["raw_index"] = labels["steps"][2]["raw_index"]
    assert not review.label_review_baseline(run, labels)["rows"][1]["editable"]
    with pytest.raises(ValueError, match="do not match"):
        validate_labels_for_run(labels, run)


def test_executor_alias_and_preview_are_checked_against_source():
    run, labels = fixture(3)
    run.steps[1].update(agent="", agent_id="compatible-fallback", text_preview="Tool call preview.")
    labels["steps"][1].update(agent="compatible-fallback", executor_id="compatible-fallback", text_preview="Tool call")
    assert review.label_review_baseline(run, labels)["rows"][1]["editable"]
    for identity, value in (("executor_id", "other executor"), ("text_preview", "Different recording.")):
        changed = copy.deepcopy(labels)
        changed["steps"][1][identity] = value
        assert not review.label_review_baseline(run, changed)["rows"][1]["editable"]
        with pytest.raises(ValueError, match="do not match"):
            validate_labels_for_run(changed, run)


@pytest.mark.parametrize("claim,value", [("index", 999), ("raw_index", 999), ("role", "user"),
    ("session_id", "foreign"), ("message_id", "foreign"), ("thread_id", "foreign"),
    ("model_id", "foreign"), ("agent", "foreign")])
def test_explicit_position_cannot_override_contradictory_identity(claim, value):
    run, labels = fixture(3)
    labels["steps"] = [{"step_position": 2, "index": 2, "phase": "understand", "action": "code_reading", claim: value}]
    assert not review.label_review_baseline(run, labels)["rows"][0]["editable"]
    with pytest.raises(review.LabelReviewError) as error:
        revise(run, labels, position=2)
    assert error.value.code == "unreviewable_label_row"


def test_boolean_raw_coordinate_is_not_equal_to_an_integer_source_identity():
    run, labels = fixture(3)
    labels["steps"][1]["raw_index"] = True
    assert run.steps[1]["raw_index"] == 1
    assert not review.label_review_baseline(run, labels)["rows"][1]["editable"]


def test_unrelated_row_cannot_declare_a_new_custom_assistant_label():
    run, labels = fixture(3)
    labels["steps"][0].update(phase="custom", action="other-session")
    with pytest.raises(review.LabelReviewError) as error:
        review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=1,
            reviewer="Local", timestamp=TIME, phase="custom", action="other-session", rationale="Reviewed.")
    assert error.value.code == "invalid_label_review_label"


def test_duplicate_label_records_do_not_have_a_first_or_last_winner():
    run, labels = fixture(3)
    labels["steps"] = [copy.deepcopy(labels["steps"][2]), copy.deepcopy(labels["steps"][2])]
    assert all(not row["editable"] and "duplicate_label_position" in row["reason_codes"]
               for row in review.label_review_baseline(run, labels)["rows"])


@pytest.mark.parametrize("reason", ["user", "system", "copied", "deterministic", "compaction", "hidden", "hidden_parts"])
def test_only_genuine_visible_assistant_rows_are_editable(reason):
    run, labels = fixture(3)
    step = run.steps[2]
    if reason in {"user", "system"}:
        step["role"] = reason
        labels["steps"][2]["role"] = reason
    elif reason == "copied":
        step["_atif"] = {"is_copied_context": True}
    elif reason == "deterministic":
        step["_atif"] = {"llm_call_count": 0}
    elif reason == "compaction":
        step["is_compaction_checkpoint"] = True
    elif reason == "hidden":
        step["hidden"] = True
    else:
        step["parts"][0]["redacted"] = True
    assert not review.label_review_baseline(run, labels)["rows"][2]["editable"]
    with pytest.raises(review.LabelReviewError):
        revise(run, labels, position=2)


@pytest.mark.parametrize("state", ["hidden", "redacted", "unknown", "unavailable", "encrypted"])
@pytest.mark.parametrize("owner", ["step", "part", "part_metadata"])
def test_explicit_nonvisible_observability_never_enters_the_editor(state, owner):
    run, labels = fixture(3)
    target = run.steps[2] if owner == "step" else run.steps[2]["parts"][0]
    if owner == "part_metadata":
        target = target.setdefault("metadata", {})
    target["observability"] = state
    assert not review.label_review_baseline(run, labels)["rows"][2]["editable"]


@pytest.mark.parametrize("kind", ["rollback", "divergent", "omitted"])
def test_import_requires_the_complete_unchanged_revision_prefix(kind):
    run, labels = fixture()
    previous = revise(run, labels)
    previous = revise(run, labels, previous, position=101)
    incoming = previous.to_dict()
    if kind == "rollback":
        current = revise(run, labels, previous)
    else:
        current = previous
        if kind == "divergent":
            incoming["corrections"][0]["revisions"][0]["rationale"] = "Divergent rationale"
        else:
            incoming["corrections"].pop()
    with pytest.raises(review.LabelReviewError) as error:
        review.validate_label_review_import(run, labels, incoming, previous=current)
    assert error.value.code == "label_review_import_conflict"
    extended = revise(run, labels, current, position=102)
    assert review.validate_label_review_import(run, labels, extended, previous=current).sha256 == extended.sha256


def test_stale_expected_digest_does_not_mutate_existing_review():
    run, labels = fixture()
    previous = revise(run, labels)
    current = revise(run, labels, previous)
    before = current.to_dict()
    with pytest.raises(review.LabelReviewError) as error:
        revise(run, labels, current, expected_document_sha256=previous.sha256)
    assert error.value.code == "label_review_revision_conflict" and current.to_dict() == before


@pytest.mark.parametrize("value", [None, "", " ", "bad\x00text", "\ud800", "a" * 4097])
def test_current_revision_requires_a_bounded_literal_rationale(value):
    run, labels = fixture()
    with pytest.raises(review.LabelReviewError):
        review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=100,
            reviewer="Local", timestamp=TIME, phase="validate", action="validation_run", rationale=value)


@pytest.mark.parametrize("value", ["", " Local ", "a" * 129, "bad\nname", "\ud800"])
def test_reviewer_alias_is_explicit_local_literal_and_bounded(value):
    run, labels = fixture()
    with pytest.raises(review.LabelReviewError):
        review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=100,
            reviewer=value, timestamp=TIME, phase="validate", action="validation_run", rationale="Reviewed")


@pytest.mark.parametrize("timestamp", ["2026-12-02", "2026-12-02T12:34:56", "2026-12-02T12:34:56-00:00",
    "2026-12-02T12:34:56+24:00", "2026-02-30T12:34:56Z"])
def test_revision_timestamps_require_valid_explicit_offsets(timestamp):
    run, labels = fixture()
    with pytest.raises(review.LabelReviewError):
        review.revise_label_review(run, labels, review.create_label_review(run, labels), step_position=100,
            reviewer="Local", timestamp=timestamp, phase="validate", action="validation_run", rationale="Reviewed")


@pytest.mark.parametrize("change", ["unknown_root", "unknown_source", "unknown_correction", "unknown_revision", "bool_position",
    "bool_revision", "bad_parent", "bad_state", "first_withdrawn", "duplicate_position"])
def test_closed_revision_document_rejects_ambiguous_or_unknown_fields(change):
    run, labels = fixture()
    value = revise(run, labels).to_dict()
    correction, revision = value["corrections"][0], value["corrections"][0]["revisions"][0]
    if change.startswith("unknown_"):
        {"unknown_root": value, "unknown_source": value["source"], "unknown_correction": correction,
         "unknown_revision": revision}[change]["unsupported"] = "inert"
    elif change == "bool_position":
        correction["step_position"] = True
    elif change == "bool_revision":
        revision["revision"] = True
    elif change == "bad_parent":
        revision["parent_sha256"] = "a" * 64
    elif change == "bad_state":
        revision["state"] = []
    elif change == "first_withdrawn":
        revision["state"] = "withdrawn"
        for field in ("phase", "action", "rationale"):
            revision.pop(field)
    else:
        value["corrections"].append(copy.deepcopy(correction))
    with pytest.raises(review.LabelReviewError):
        review.validate_label_review(run, labels, value)


@pytest.mark.parametrize("body", [b'{"type":1,"type":2}', b'{"number":NaN}', b'{"text":"\\ud800"}', b'[]', b'not json'])
def test_byte_reader_uses_strict_bounded_json(body):
    run, labels = fixture()
    with pytest.raises(review.LabelReviewError):
        review.read_label_review(run, labels, body)


def test_imported_revision_cannot_withdraw_twice():
    run, labels = fixture()
    doc = revise(run, labels)
    withdrawn = review.revise_label_review(run, labels, doc, step_position=100, reviewer="Local", timestamp=TIME,
                                          withdraw=True).to_dict()
    revisions = withdrawn["corrections"][0]["revisions"]
    revisions.append({**revisions[-1], "revision": 3, "parent_sha256": review._digest(revisions[-1])})
    with pytest.raises(review.LabelReviewError) as error:
        review.validate_label_review_import(run, labels, withdrawn, previous=doc)
    assert error.value.code == "invalid_label_review_revision"


def test_timeline_backfill_does_not_change_the_original_baseline_pin():
    run, labels = fixture(3)
    labels["steps"] = [labels["steps"][2]]
    labels["steps"][0].update(duration_s=None, time_created_ms=100)
    run.raw["timing"] = {"finished_at": "1970-01-01T00:00:02.500Z"}
    original = copy.deepcopy(labels)
    journal = revise(run, labels, position=2)
    assert aggregate_labels(labels, trajectory=run)["steps"][-1]["duration_s"] == 2.4
    build_label_ui_payload_from_data(labels, run=run)
    assert labels == original
    assert review.validate_label_review(run, labels, journal).sha256 == journal.sha256


def test_native_claude_review_reopens_from_zip_and_legacy_pin_stays_exact(tmp_path):
    source = Path(__file__).parent / "fixtures/claude_current/session-current.jsonl"
    run = tv.load(source)
    position, step = next((pos, step) for pos, step in enumerate(run.steps)
                          if step["role"] == "assistant" and step.get("text_preview"))
    labels = {"taxonomy_version": "v1", "steps": [
        {"index": step["index"], "phase": "understand", "action": "code_reading"},
    ]}
    journal = revise(run, labels, position=position)
    old_document = journal.to_dict()
    old_document["source"]["snapshot_sha256"] = review_snapshot_sha256(run)
    archive = tmp_path / "native.zip"
    with zipfile.ZipFile(archive, "w") as zipped:
        zipped.write(source, f"alternate/{source.name}")
        for child in sorted((source.parent / source.stem / "subagents").glob("*.jsonl")):
            zipped.write(child, f"alternate/{source.stem}/subagents/{child.name}")
    replay = tv.load(archive, format="claude_code")
    assert review_snapshot_sha256(run) != review_snapshot_sha256(replay)
    assert review.validate_label_review(replay, labels, journal).sha256 == journal.sha256
    assert review.validate_label_review(run, labels, old_document).to_dict() == old_document
    with pytest.raises(review.LabelReviewError) as error:
        review.validate_label_review(replay, labels, old_document)
    assert error.value.code == "label_review_source_mismatch"


def test_source_free_replay_has_no_file_network_provider_or_command_side_effects():
    run, labels = fixture()
    doc = revise(run, labels)
    expected = review.apply_label_review(run, labels, doc)
    for include_raw in (False, True):
        replay = tv.Trajectory.from_dict(run.to_dict(include_raw=include_raw))
        with patch("builtins.open", side_effect=AssertionError("No file reads")), \
             patch("io.open", side_effect=AssertionError("No file reads")), \
             patch("socket.socket", side_effect=AssertionError("No network")), \
             patch("subprocess.run", side_effect=AssertionError("No commands")):
            restored = review.read_label_review(replay, labels, doc.to_json_bytes())
            assert review.apply_label_review(replay, labels, restored) == expected


def test_limits_fail_closed_without_partial_updates(monkeypatch):
    run, labels = fixture()
    doc = revise(run, labels)
    before = doc.to_json_bytes()
    monkeypatch.setattr(review, "MAX_CORRECTION_REVISIONS", 1)
    with pytest.raises(review.LabelReviewError) as error:
        revise(run, labels, doc)
    assert error.value.code == "label_review_limit" and doc.to_json_bytes() == before
    monkeypatch.setattr(review, "MAX_CORRECTIONS", 1)
    with pytest.raises(review.LabelReviewError):
        revise(run, labels, doc, position=101)


def test_total_revision_budget_is_checked_independently(monkeypatch):
    run, labels = fixture()
    doc = revise(run, labels)
    monkeypatch.setattr(review, "MAX_REVISIONS", 1)
    with pytest.raises(review.LabelReviewError) as error:
        revise(run, labels, doc, position=101)
    assert error.value.code == "label_review_limit"


def test_baseline_limits_cycles_and_nonfinite_values_are_fixed_safe(monkeypatch):
    run, labels = fixture(3)
    labels["metadata"]["private"] = float("nan")
    with pytest.raises(review.LabelReviewError) as error:
        review.create_label_review(run, labels)
    assert "private" not in str(error.value) and "/inert" not in str(error.value)
    run, labels = fixture(3)
    labels["cycle"] = labels
    with pytest.raises(review.LabelReviewError):
        review.create_label_review(run, labels)
    run, labels = fixture(3)
    monkeypatch.setattr(review, "MAX_BASELINE_BYTES", 20)
    with pytest.raises(review.LabelReviewError) as error:
        review.create_label_review(run, labels)
    assert error.value.code == "label_baseline_limit"
