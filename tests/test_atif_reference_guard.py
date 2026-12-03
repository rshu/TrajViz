"""Reference verdicts refuse embedded families while loaded inspection retains them."""
from __future__ import annotations

import copy
import io
import json

import pytest

import agent_trajviz as tv
from agent_trajviz import attribution
from agent_trajviz.awe import EvaluationSettings, inspect_trajectory, run_operation
from agent_trajviz.awe import _worker
from agent_trajviz.awe._engine import adapters


def _family():
    return {"schema_version": "ATIF-v1.8", "trajectory_id": "root",
            "agent": {"name": "recorded-agent", "version": "1"},
            "steps": [{"step_id": 1, "source": "user", "message": "Inspect the delegated file"}],
            "subagent_trajectories": [{
                "schema_version": "ATIF-v1.8", "trajectory_id": "child",
                "agent": {"name": "recorded-agent", "version": "1"},
                "steps": [{"step_id": 1, "source": "agent", "message": "Read delegated file",
                           "tool_calls": [{"tool_call_id": "read", "function_name": "read",
                                           "arguments": {"path": "delegated.py"}}],
                           "observation": {"results": [{"source_call_id": "read", "content": "code"}]}}],
            }]}


def _reference(tmp_path):
    reference = tmp_path / "reference"
    source = reference / "data/trajectory/opencode/case.json"
    source.parent.mkdir(parents=True)
    source.write_text(json.dumps(_family()), encoding="utf-8")
    requirement = reference / "data/requirements/case.json"
    requirement.parent.mkdir()
    requirement.write_text('{"problem_statement":"Inspect file"}', encoding="utf-8")
    return reference, source


def test_legacy_reference_adapter_refuses_embedded_family_before_emitting_partial_events():
    raw = _family()
    before = copy.deepcopy(raw)
    with pytest.raises(adapters.UnsupportedAtifFamilyError) as caught:
        adapters.adapt_atif(raw, "opencode", "case")
    assert str(caught.value) == adapters.UNSUPPORTED_ATIF_FAMILY_REASON
    assert raw == before


@pytest.mark.parametrize("children", [None, []])
def test_legacy_root_only_reference_layout_remains_supported(children):
    # Older AWE inputs intentionally need not meet the new public import schema.
    raw = {"schema_version": "ATIF-v1.7", "agent": {"name": "legacy"},
           "steps": [{"source": "user", "message": "Read file"}],
           "subagent_trajectories": children}
    normalized = adapters.adapt_atif(raw, "opencode", "case")
    assert len(normalized.steps) == 1
    assert normalized.steps[0].source_ref == {"pointer": "/steps/0"}


def test_old_parent_only_normalization_cache_is_not_served_for_embedded_family(tmp_path, monkeypatch):
    from agent_trajviz.awe._engine import config
    from agent_trajviz.awe._engine.trajectory import SCHEMA_VERSION

    reference, _source = _reference(tmp_path)
    monkeypatch.setattr(config, "TRAJECTORY_DIR", reference / "data/trajectory")
    monkeypatch.setattr(adapters, "_NORMTRAJ_CACHE", tmp_path / "cache")
    root = _family()
    root.pop("subagent_trajectories")
    stale = adapters.adapt_atif(root, "opencode", "case").to_dict()
    stale.update(schema_version=SCHEMA_VERSION, source_fingerprint="pre-family-guard-adapter")
    cache = tmp_path / "cache/opencode/case.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps(stale), encoding="utf-8")
    before = cache.read_bytes()
    with pytest.raises(adapters.UnsupportedAtifFamilyError):
        adapters.load_normalized("opencode", "case")
    assert cache.read_bytes() == before


def test_public_reference_diagnosis_is_unavailable_but_default_inspection_keeps_family(tmp_path, monkeypatch):
    reference, source = _reference(tmp_path)
    from agent_trajviz.insight import attribution as seam
    from agent_trajviz.awe._engine import config

    for name in ("DATA", "REQUIREMENTS_DIR", "PATCH_DIR", "TRAJECTORY_DIR", "LABELS_DIR"):
        monkeypatch.setattr(config, name, getattr(config, name))
    monkeypatch.setattr(adapters, "_NORMTRAJ_CACHE", tmp_path / "cache")
    run = tv.load(source, format="atif")
    before = copy.deepcopy(run.steps)
    result = attribution.diagnose(run, agent="opencode", instance_id="case", reference_root=reference)
    assert result["available"] is False
    assert result["reason"] == adapters.UNSUPPORTED_ATIF_FAMILY_REASON
    assert result["primary"] is None and result["faults"] == [] and result["scorecard"] == []
    inspection = inspect_trajectory(run)
    assert inspection["available"] is True and len(run.steps) == 2
    assert inspection["files"][0]["path"] == "delegated.py"
    assert run.steps == before
    seam.configure(seam._DEFAULT_ROOT)


def test_isolated_reference_worker_surfaces_fixed_scope_reason_without_verdict(tmp_path):
    reference, source = _reference(tmp_path)
    before = source.read_bytes()
    settings = EvaluationSettings(reference_root=reference, output_root=tmp_path / "jobs",
                                  agents=("opencode",))
    result = run_operation("diagnose", settings, agent="opencode", instance_id="case")
    assert result.success is False
    assert result.reason == adapters.UNSUPPORTED_ATIF_FAMILY_REASON
    assert result.data == {"available": False, "reason": adapters.UNSUPPORTED_ATIF_FAMILY_REASON}
    assert not any("faults" in name or "dossier" in name for name in result.artifacts)
    assert source.read_bytes() == before


def test_worker_does_not_forward_an_unrelated_exception_message(tmp_path, monkeypatch):
    output = tmp_path / "output"
    request = {"output": str(output)}
    monkeypatch.setattr(_worker.sys, "stdin", io.StringIO(json.dumps(request)))
    monkeypatch.setattr(_worker, "_hooks", lambda _request: None)

    def fail(_request):
        raise ValueError("private provider response")

    monkeypatch.setattr(_worker, "execute", fail)
    with pytest.raises(SystemExit) as caught:
        _worker.main()
    assert caught.value.code == 1
    saved = json.loads((output / "operation-result.json").read_text())
    assert saved == {"error_type": "ValueError"}
    assert "private provider response" not in json.dumps(saved)
