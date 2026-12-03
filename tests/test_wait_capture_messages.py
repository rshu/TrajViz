"""Timing-capture mismatches use the shared pin vocabulary in every surface."""
from __future__ import annotations

import json

import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import catalog
from agent_trajviz.i18n.catalog_wait_accounting import ZH_CN
from test_wait_capture_ui import make_capture, make_timing_run

MISMATCH = ("The timing capture does not match these trajectory steps; it may belong to another recording, "
            "or the steps may have been edited or read differently by this TrajViz version.")
REMOVAL_ADVICE = " Remove wait_capture to load the steps without it."


def test_attach_mismatch_uses_the_shared_vocabulary_without_load_advice():
    with pytest.raises(ValueError) as caught:
        make_timing_run("A", count=3).with_wait_capture(make_capture(make_timing_run("B", count=3)))
    assert caught.value.code == "capture_snapshot_mismatch"
    # Attaching is not loading a saved file, so the shared text carries no load advice.
    assert str(caught.value) == MISMATCH
    assert "Remove wait_capture" not in str(caught.value)


def test_edited_export_reload_adds_the_removal_advice(tmp_path):
    run = make_timing_run(count=3)
    exported = run.with_wait_capture(make_capture(run)).to_dict()
    exported["steps"][1]["parts"][0]["text"] = "REDACTED"
    path = tmp_path / "redacted-with-timing.json"
    path.write_text(json.dumps(exported), encoding="utf-8")
    with pytest.raises(tv.LoadError) as loaded:
        tv.load(str(path))
    with pytest.raises(ValueError) as rebuilt:
        tv.Trajectory.from_dict(exported)
    for message in (str(loaded.value), str(rebuilt.value)):
        # The same sentence as attaching, plus the advice that only a saved file needs.
        assert message == MISMATCH + REMOVAL_ADVICE
        assert "REDACTED" not in message and "CAPTURED" not in message


def test_panel_capture_failures_are_localized():
    from agent_trajviz.insight.ui.execution_panel import _CAPTURE_FAILURES

    # A count that contradicts a matching pin is a flaw in the capture, not another recording.
    assert "capture_step_count_mismatch" not in _CAPTURE_FAILURES
    assert "read differently by this TrajViz version" in _CAPTURE_FAILURES["capture_snapshot_mismatch"]
    shared = catalog()
    for message in (*_CAPTURE_FAILURES.values(), "Timing capture could not be attached."):
        assert message in ZH_CN, message
        # No other catalogue translates the same key differently.
        assert shared[message] == ZH_CN[message], message
