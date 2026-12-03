"""Optional label comparison attaches only uniquely identified source positions."""
from __future__ import annotations

import json

from gradio_client import Client
import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.workflow_diagnostics import render_workflow_label_comparison
from agent_trajviz.insight.workflow_label_reconciliation import (
    WorkflowLabelsError,
    read_workflow_labels_file,
)
from test_tasks_workflow_http import _load, tasks_dashboard as tasks_dashboard
from test_workflow_diagnostics_ui import _workflow
from test_workflow_finding_reviews_http import _EPOCH, _INSPECT, _queue, _skipped

_PREFIX = "workflow-label-comparison-"
_RESULT = _PREFIX + "result"
_STATUS = _PREFIX + "status"
_ATTACK = '<img src="literal" onerror="invalid()"> 原文'


def _labels(*records):
    return {"taxonomy_version": "v1", "trajectory_file": "/invalid/recorded/trajectory.json", "steps": list(records)}


def _write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    return path


def _compare(run, labels, **options):
    view = run.view("workflow_diagnostics", labels=labels, **options)
    jsonschema.Draft202012Validator(tv.view_schema(view.id)).validate(view.to_dict())
    return view.data


def test_structural_and_declared_fields_are_independent_and_exact():
    run = _workflow()
    original = run.view("workflow_diagnostics").data
    labels = _labels(
        {"index": 4, "phase": "implement", "action": _ATTACK, "label_source": "llm", "raw_index": 4},
        {"index": 0, "phase": "user", "action": "user_prompt", "role": "user"},
        {"index": 85, "phase": "validate", "action": "validation_run"},
    )
    compared = _compare(run, labels)
    projection = compared.pop("label_comparison")
    assert compared == original
    assert projection["alignment_counts"] == {"aligned": 0, "position_only": 3, "ambiguous": 0,
                                               "conflicting": 0, "unmatched": 0, "invalid": 0}
    one, four = projection["rows"][0], projection["rows"][4]
    assert (one["declared"]["phase"], one["structural"]["status"]) == ("user", "not_applicable")
    assert (four["declared"]["phase"], four["structural"]["phase"]) == ("implement", "verify")
    assert four["declared"]["json_pointer"] == "/steps/0"
    assert four["structural"]["source_refs"][0]["step_position"] == four["step_position"] == 4
    assert four["alignment"] == "position_only"
    later = _compare(run, labels, label_offset=84, label_limit=3)["label_comparison"]
    assert [row["step_position"] for row in later["rows"]] == [84, 85, 86]
    assert later["rows"][1]["structural"]["reason"] == "no_recorded_tools"
    assert later["rows"][1]["structural"]["phase"] is None and later["rows"][1]["declared"]["action"] == "validation_run"
    html = render_workflow_label_comparison(projection, epoch="valid-epoch")
    assert _ATTACK not in html and "&lt;img" in html
    assert "href='#tv-position-4' data-workflow-observations-epoch='valid-epoch'" in html
    assert "Declared phase" in html and "Structural phase" in html and "Position match only" in html
    assert translate("Label comparison", "zh-CN") == "标签对照"


def test_duplicate_conflicting_and_invalid_claims_are_withheld_without_fuzzy_alignment():
    run = _workflow()
    data = _labels(
        {"index": 1, "phase": "implement"}, {"index": 1, "phase": "validate"},
        {"index": 2, "raw_index": 500, "phase": "validate"},
        {"index": 3, "session_id": "different", "phase": "debug"},
        {"index": 4, "role": 12, "phase": "report"},
        {"index": False, "phase": "user"}, {"index": 228, "phase": "debug"},
        {"index": 5, "phase": "unknown", "action": "unknown"},
    )
    result = _compare(run, data)["label_comparison"]
    assert result["alignment_counts"] == {"aligned": 0, "position_only": 1, "ambiguous": 2,
                                          "conflicting": 3, "unmatched": 1, "invalid": 1}
    assert [row["alignment"] for row in result["rows"][:6]] == [
        "missing", "ambiguous", "conflicting", "conflicting", "conflicting", "position_only",
    ]
    assert all(row["declared"] is None for row in result["rows"][:5])
    assert result["rows"][5]["declared"]["phase"] is None
    run.steps[6]["index"] = 5
    duplicated = _compare(run, _labels({"index": 5, "phase": "implement"}))["label_comparison"]
    assert duplicated["alignment_counts"]["ambiguous"] == 1
    for row in duplicated["rows"][5:7]:
        assert row["alignment"] == "ambiguous" and row["workflow_index"] is None and row["declared"] is None


def test_explicit_positions_disambiguate_indices_and_preserve_source_conflicts():
    run = _workflow()
    run.steps[5].update(index=4, message_id="observed-message", session_id=None)
    sid = run.steps[4]["session_id"]
    assert sid
    result = _compare(run, _labels(
        {"index": 4, "phase": "position unresolved"},
        {"index": 4, "step_position": 4, "session_id": sid, "phase": "session matched"},
        {"step_position": 5, "message_id": "observed-message", "phase": "message matched"},
        {"step_position": 6, "session_id": sid, "raw_index": False, "phase": "malformed"},
        {"step_position": 7, "index": 6, "phase": "contradictory coordinate"},
    ))["label_comparison"]
    assert result["alignment_counts"] == {"aligned": 2, "position_only": 0, "ambiguous": 1,
                                          "conflicting": 2, "unmatched": 0, "invalid": 0}
    first, second, malformed, contradictory = result["rows"][4:8]
    assert first["workflow_index"] is second["workflow_index"] is None
    assert [first["declared"]["phase"], second["declared"]["phase"]] == ["session matched", "message matched"]
    assert malformed["declared"] is contradictory["declared"] is None
    missing_session = _compare(run, _labels({"step_position": 5, "session_id": sid, "phase": "legacy"}))
    assert missing_session["label_comparison"]["rows"][5]["alignment"] == "position_only"
    wrong_message = _compare(run, _labels({"step_position": 5, "message_id": "unrelated-message"}))
    assert wrong_message["label_comparison"]["rows"][5]["alignment"] == "conflicting"


def test_bounded_reader_keeps_recorded_paths_inert(tmp_path, monkeypatch):
    legacy = _write(tmp_path / "old.json", _labels({"index": 0, "phase": "user", "unrelated": "literal"}))
    assert read_workflow_labels_file(legacy) == {
        "taxonomy_version": "v1", "steps": [{"index": 0, "phase": "user", "action": None, "label_source": None}],
    }
    link = tmp_path / "link.json"
    link.symlink_to(legacy)
    with pytest.raises(WorkflowLabelsError):
        read_workflow_labels_file(link)
    broken = tmp_path / "broken.json"
    broken.write_text('{"taxonomy_version":"v1","steps":[],"steps":[]}')
    with pytest.raises(WorkflowLabelsError):
        read_workflow_labels_file(broken)
    monkeypatch.setattr("agent_trajviz.insight.workflow_label_reconciliation.MAX_LABEL_BYTES", 10)
    with pytest.raises(WorkflowLabelsError):
        read_workflow_labels_file(legacy)


def test_served_import_paging_clear_and_snapshot_isolation(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    run = _workflow()
    source = _write(tmp_path / "workflow.json", run.to_dict(include_raw=True))
    labels = _write(tmp_path / "source_labeled.json", _labels(
        {"index": 0, "phase": "user", "action": "user_prompt"},
        {"index": 4, "phase": "implement", "action": _ATTACK},
        {"index": 20, "phase": "debug", "action": "debug_reproduction"},
    ))
    broken = _write(tmp_path / "bad_labels.json", {"steps": False})
    a, b = (Client(app.local_url, verbose=False) for _ in range(2))
    assert _load(app, a, source)[_RESULT] == ""
    _load(app, b, source)
    started = _queue(app, a, _INSPECT)
    epoch = {_EPOCH: started[_EPOCH]}
    opened = _queue(app, a, _PREFIX+"upload", event="upload", values=epoch, path=labels)
    assert "3 labels match by position only." in opened[_RESULT]
    assert _ATTACK not in opened[_RESULT] and "&lt;img" in opened[_RESULT]
    assert "href='#tv-position-4'" in opened[_RESULT]
    next_rows = _queue(app, a, _PREFIX+"next", values=epoch)
    assert "href='#tv-position-20'" in next_rows[_RESULT]
    assert "href='#tv-position-4'" not in next_rows[_RESULT]
    rejected = _queue(app, a, _PREFIX+"upload", event="upload", values=epoch, path=broken)
    assert _skipped(rejected[_RESULT]) and "could not be loaded" in rejected[_STATUS]
    previous = _queue(app, a, _PREFIX+"previous", values=epoch)
    assert "href='#tv-position-4'" in previous[_RESULT]
    second = _queue(app, b, _INSPECT)
    assert second[_EPOCH] != started[_EPOCH]
    assert _skipped(_queue(app, b, _PREFIX+"upload", event="upload", values=epoch, path=labels)[_RESULT])
    assert _queue(app, a, _PREFIX+"clear", values=epoch)[_RESULT] == ""
    assert _load(app, a, source)[_RESULT] == ""
    reloaded = _queue(app, a, _INSPECT)
    assert reloaded[_EPOCH] != started[_EPOCH]
    assert _skipped(_queue(app, a, _PREFIX+"upload", event="upload", values=epoch, path=labels)[_RESULT])
