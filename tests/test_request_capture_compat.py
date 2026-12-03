"""Exact legacy request-capture compatibility after OpenCode source recovery."""

from __future__ import annotations

import pytest

import agent_trajviz as tv
from agent_trajviz._json_contracts import SnapshotDigest
from agent_trajviz.insight.request_capture import RequestCaptureError
from agent_trajviz.insight.request_capture_compat import LegacyRequestCoordinatesError, project_pre_coordinate_steps
from test_opencode_source_coordinates import _write

# Pre-coordinate main 5b624b9 with _write's exact mixed typed/wrapped/shell source.
_LEGACY_PIN = "db39d2de26d888f412124140b3e3cad801e3a541ac668c0a7bded3b08b660e63"


def _projected_pin(run):
    digest = SnapshotDigest(max_bytes=268_435_456, max_nodes=8_000_000, error_type=RequestCaptureError)
    digest.add(["trajviz_request_capture_snapshot_v1", run.format, run.sha256, run.tokens_estimated, len(run.steps)])
    for step in project_pre_coordinate_steps(run):
        digest.add({key: value for key, value in step.items() if key != "source_path"})
    return digest.hash.hexdigest()


def test_mixed_archive_recovers_exact_legacy_pin_and_keeps_new_coordinates(tmp_path):
    path = _write(tmp_path)
    run = tv.load(path)
    variants = [run, *(tv.Trajectory.from_dict(run.to_dict(include_raw=raw)) for raw in (False, True))]
    path.unlink()
    for replay in variants:
        current = replay.request_capture_snapshot_sha256
        assert current != _LEGACY_PIN
        assert _projected_pin(replay) == _LEGACY_PIN
        assert replay.request_capture_snapshot_sha256 == current
        assert [row["raw_index"] for row in replay.steps] == [0, 3, 4, 5]
        assert [row["raw_index"] for row in project_pre_coordinate_steps(replay)] == [0, 1, 9000, 3]


@pytest.mark.parametrize("mutation", ["wrong member", "malformed pointer", "duplicate row", "ambiguous tool part"])
def test_ambiguous_or_forged_source_links_do_not_recover_legacy_pin(tmp_path, mutation):
    run = tv.load(_write(tmp_path))
    doc = run.to_dict()
    step = doc["steps"][1]
    if mutation == "wrong member":
        for fact in step["field_evidence"].values():
            fact["source_refs"][0]["member_id"] = "data:other-recording.json"
    elif mutation == "malformed pointer":
        step["tool_calls"][0]["metadata"]["field_evidence"]["tool_inputs"]["source_refs"][0]["json_pointer"] = "/messages/3/content/9"
    elif mutation == "duplicate row":
        step["raw_index"] = 0
        for fact in step["field_evidence"].values():
            fact["source_refs"][0].update(raw_index=0, json_pointer="/messages/0")
    else:
        step["parts"].append(step["tool_calls"][0])
    with pytest.raises(LegacyRequestCoordinatesError):
        list(project_pre_coordinate_steps(tv.Trajectory.from_dict(doc)))
