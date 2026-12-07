"""Regressions found while walking real sessions through the dashboard."""
from __future__ import annotations

import json
from unittest.mock import patch

import gradio as gr
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.insight import build_ui
from agent_trajviz.insight.presenters.label_ui import build_label_ui_payload_from_data, validate_labels_for_run
from agent_trajviz.insight.ui import upload
from agent_trajviz.insight.ui.shared import record_latest_run


def _run():
    return tv.Trajectory.from_steps([
        {"index": 0, "raw_index": 4, "role": "user", "session_id": "native-session", "parts": [], "tool_calls": []},
        {"index": 1, "raw_index": 9, "role": "assistant", "session_id": "native-session", "parts": [], "tool_calls": []},
    ])


@pytest.mark.parametrize("record", [
    {"index": 99}, {"index": True}, {"index": 1, "raw_index": 4},
    {"index": 1, "role": "user"}, {"index": 1, "session_id": "other-session"},
])
def test_contradictory_label_identity_is_rejected(record):
    with pytest.raises(ValueError):
        validate_labels_for_run({"steps": [record]}, _run())


def test_sparse_and_legacy_labels_do_not_require_full_coverage_or_new_fields():
    validate_labels_for_run({"steps": [{"index": 1, "phase": "understand", "action": "code_reading"}]}, _run())
    validate_labels_for_run({"steps": [{"index": 1, "role": "assistant", "raw_index": 9,
                                        "session_id": "native-session"}]}, _run())
    with pytest.raises(ValueError, match="duplicate"):
        validate_labels_for_run({"steps": [{"index": 1}, {"index": 1}]}, _run())


@pytest.fixture(scope="module")
def app():
    app = build_ui()
    yield app
    app.close()


def _handler(app, name):
    return next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == name)


def test_labels_callback_validates_the_actual_loaded_run(app, tmp_path):
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [{
        "index": 1, "raw_index": 500, "phase": "understand", "action": "code_reading",
    }]}))
    handler = _handler(app, "do_load_labels")
    result = handler.fn(str(labels), False, _run())
    assert "do not match" in result[1]
    assert not result[2]["visible"]
    compared_state = _handler(app, "on_run_comparison").inputs[5]
    assert compared_state in handler.inputs


def test_reference_capture_selection_reaches_the_comparison(app, tmp_path):
    from tests.test_otlp_e2e import _bundle

    _, archive = _bundle(tmp_path, partial=True)
    inspect = _handler(app, "inspect_reference_sessions")
    choices = inspect.fn(str(archive), "")
    assert choices["visible"] and choices["value"] is None
    assert {value for _, value in choices["choices"]} == {"demo-session", "second-session"}
    hidden = inspect.fn(str(archive), "claude_code")
    assert not hidden["visible"] and hidden["value"] is None and hidden["choices"] == []
    compared = _run()
    selected = tv.load(archive, session_id="second-session")
    with patch("agent_trajviz.insight.ui.comparison_tab.run_comparison", return_value={"report_html": "selected", "ok": True}) as compare:
        result = _handler(app, "on_run_comparison").fn(str(archive), None, "", None, None, compared, False, "second-session")
    assert result[0] == "selected"
    assert compare.call_args.kwargs["ref_steps"] == selected.steps
    assert compare.call_args.kwargs["ref_raw"]["_otel"]["session_id"] == "second-session"
    reference = _handler(app, "on_run_comparison").inputs[-1]
    assert reference.label == "Reference captured session"
    targets = {name for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "inspect_reference_sessions"
               for _, name in fn.targets}
    assert targets == {"change"}


def test_empty_warning_component_has_no_decorative_warning_class(app):
    refs = _handler(app, "_do_load").outputs
    banners = [component for component in refs if getattr(component, "get_block_name", lambda: "")() == "html"
               and "summary-banner" in (getattr(component, "elem_classes", []) or [])]
    assert banners == []
    empty = upload.pack_load(None)
    assert empty["summary_banner"]["value"] == ""
    assert not empty["summary_banner"]["visible"]
    warning = upload.pack_load(None, banner="Specific loading warning")
    assert 'class="summary-banner"' in warning["summary_banner"]["value"]
    assert "Specific loading warning" in warning["summary_banner"]["value"]


def test_misaligned_pairwise_labels_do_not_invent_phase_charts(app, tmp_path):
    run = _run()
    reference = tmp_path / "reference.json"
    reference.write_text(json.dumps(run.to_dict()))
    good = tmp_path / "good-labels.json"
    bad = tmp_path / "bad-labels.json"
    data = {"taxonomy_version": "v1", "steps": [{"index": 1, "phase": "understand", "action": "code_reading"}]}
    good.write_text(json.dumps(data))
    data["steps"][0]["raw_index"] = 999
    bad.write_text(json.dumps(data))
    with patch("agent_trajviz.insight.ui.comparison_tab.run_comparison", return_value={"report_html": "core comparison", "ok": True}):
        result = _handler(app, "on_run_comparison").fn(str(reference), None, "", str(bad), str(good), run, False)
    assert result[0] == "core comparison"
    assert "Label comparison unavailable" in result[3]
    for chart in result[1:3]:
        assert not chart["visible"] and chart["value"] is None


def test_pairwise_labels_keep_opencode_source_identity(app, tmp_path):
    from tests.test_concurrency_isolation import _write_opencode

    reference = tmp_path / "reference.json"
    compared = tmp_path / "compared.json"
    _write_opencode(reference, title="Reference run", assistant_steps=1, input_tokens=100)
    _write_opencode(compared, title="Compared run", assistant_steps=1, input_tokens=200)
    ref_labels = tmp_path / "reference-labels.json"
    ref_labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [
        {"index": 1, "phase": "understand", "action": "code_reading", "duration_s": 2.0},
    ]}), encoding="utf-8")
    cmp_labels = tmp_path / "compared-labels.json"
    cmp_labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [
        {"index": 1, "phase": "understand", "action": "code_reading", "duration_s": 3.0},
    ]}), encoding="utf-8")
    loaded = tv.load(compared)
    assert loaded.format == "opencode" and loaded.sha256
    handler = _handler(app, "on_run_comparison").fn
    report, counts, durations, status = handler(str(reference), None, "", str(ref_labels), str(cmp_labels), loaded, False)
    assert "Comparison complete" in status and "Label comparison unavailable" not in status
    assert "reference.json" in report and "compared.json" in report
    assert counts["visible"] and [list(trace.y) for trace in counts["value"].data] == [[1], [1]]
    assert durations["visible"] and [list(trace.y) for trace in durations["value"].data] == [[2.0], [3.0]]
    _, counts, durations, _ = handler(str(reference), None, "", None, str(cmp_labels), loaded, False)
    assert not counts["visible"] and counts["value"] is None
    assert not durations["visible"] and durations["value"] is None


def test_label_badge_stays_mounted_and_reflects_the_sidecar(app, tmp_path):
    labels = tmp_path / "sparse-labels.json"
    labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [{
        "index": 1, "phase": "understand", "action": "code_reading",
    }]}))
    handler = _handler(app, "do_load_labels")
    assert handler.outputs[0].visible is True
    loaded = handler.fn(str(labels), False, _run())
    assert "Labels loaded" in loaded[0]
    assert "overview-labels-ready" in loaded[1]
    assert handler.fn(None, False, _run())[0] == ""
    labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [{"index": 999}]}))
    failed = handler.fn(str(labels), False, _run())
    assert "Labels could not be loaded" in failed[0]
    assert "overview-labels-ready" not in failed[1]


def test_label_actions_leave_trajectory_warnings_to_the_trajectory_loader(app):
    from agent_trajviz.insight.session import session_from_run

    payload = _run().to_dict(include_raw=True)
    payload["raw"]["_load_warnings"] = ["Some records were unavailable"]
    packed = upload.pack_load(session_from_run(tv.Trajectory.from_dict(payload)))
    assert packed["summary_area"]["visible"]
    assert "Some records were unavailable" in packed["summary_banner"]["value"]
    loader = _handler(app, "_do_load")
    warning_summary = next(component for component in loader.outputs
                          if getattr(component, "elem_id", None) == "trajectory-warning-summary")
    handler = _handler(app, "do_load_labels")
    assert warning_summary not in handler.inputs
    assert warning_summary not in handler.outputs


def test_superseded_label_upload_cannot_replace_the_current_charts(app, tmp_path):
    labels = tmp_path / "old-labels.json"
    labels.write_text(json.dumps({"taxonomy_version": "v1", "steps": [{
        "index": 1, "phase": "understand", "action": "code_reading",
    }]}))
    previous, current = _run(), _run()
    request = gr.Request(session_hash="label-replacement-during-render")
    handler = _handler(app, "do_load_labels")

    def switch_after_render(*args, **kwargs):
        payload = build_label_ui_payload_from_data(*args, **kwargs)
        record_latest_run(request.session_hash, current)
        return payload

    record_latest_run(request.session_hash, previous)
    try:
        with patch("agent_trajviz.insight.ui.overview_tab.build_label_ui_payload_from_data", side_effect=switch_after_render):
            assert handler.fn(str(labels), False, previous, request) == (gr.skip(),) * len(handler.outputs)
        assert "Labels loaded" in handler.fn(str(labels), False, current, request)[0]
    finally:
        record_latest_run(request.session_hash, None)
