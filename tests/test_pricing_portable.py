"""Restore only validated, scoped recorded-charge facts from portable snapshots."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import agent_trajviz as tv


def _atif(tmp_path):
    path = tmp_path / "charge-source.json"
    path.write_text(json.dumps({
        "schema_version": "ATIF-v1.8", "session_id": "recorded", "trajectory_id": "capture",
        "agent": {"name": "Worker", "version": "1"},
        "steps": [{"step_id": 1, "source": "user", "message": "Inspect the saved result."},
                  {"step_id": 2, "source": "agent", "message": "Recorded result.",
                   "metrics": {"prompt_tokens": 100, "completion_tokens": 20, "cost_usd": 0.03}}],
        "final_metrics": {"total_cost_usd": 0.03, "total_steps": 2},
    }), encoding="utf-8")
    return path


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_recorded_charge_retains_separate_step_and_aggregate_facts(tmp_path, monkeypatch, include_raw):
    source = _atif(tmp_path)
    run = tv.load(source)
    step_facts = run.steps[1]["_charge_evidence"]["facts"]
    summary_facts = run.raw["_charge_evidence"]["facts"]
    assert step_facts[0]["amount_decimal"] == summary_facts[0]["amount_decimal"] == "0.03"
    assert step_facts[0]["kind"] == "source_step_charge"
    assert summary_facts[0]["kind"] == "source_aggregate"
    assert step_facts[0]["currency"] == summary_facts[0]["currency"] == "USD"
    member_id = run.import_report["members"][0]["id"]
    assert all(ref["member_id"] == member_id for fact in [*step_facts, *summary_facts] for ref in fact["source_refs"])
    snapshot = json.loads(json.dumps(run.to_dict(include_raw=include_raw)))
    assert "_charge_evidence" not in snapshot.get("raw", {})
    source.unlink()

    def no_read(*_args, **_kwargs):
        raise AssertionError("Portable charge replay must use the saved snapshot")

    monkeypatch.setattr(Path, "read_bytes", no_read)
    monkeypatch.setattr(Path, "read_text", no_read)
    restored = tv.Trajectory.from_dict(snapshot)
    assert restored.steps[1]["_charge_evidence"]["facts"] == step_facts
    assert restored.raw["_charge_evidence"]["facts"] == summary_facts
    assert restored.metrics == run.metrics


def test_portable_charge_rejects_cross_format_and_cross_scope_claims(tmp_path):
    data = tv.load(_atif(tmp_path)).to_dict()
    envelope = data["charge_evidence"]
    with pytest.raises(ValueError, match="invalid charge evidence"):
        tv.Trajectory.from_dict({**data, "format": "opencode"})
    data["steps"][1]["_charge_evidence"] = envelope
    with pytest.raises(ValueError, match="invalid trajectory step 1: invalid charge evidence"):
        tv.Trajectory.from_dict(data)


def test_portable_charge_ignores_raw_namespace_claims(tmp_path):
    snapshot = tv.load(_atif(tmp_path)).to_dict(include_raw=True)
    snapshot["raw"]["_charge_evidence"] = snapshot.pop("charge_evidence")
    restored = tv.Trajectory.from_dict(snapshot)
    assert "_charge_evidence" not in restored.raw
    assert restored.steps[1]["_charge_evidence"]["facts"]
