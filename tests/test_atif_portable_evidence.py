"""Saved ATIF exports with malformed field evidence degrade instead of failing analysis.

A portable export keeps each step's ``field_evidence`` sidecar as saved, so an
edited or damaged file can hold entries that are not valid annotations. The
availability rows read them through the same validation as the numeric guards.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.session import LoadedSession, load_session


def _document() -> dict:
    return {
        "schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "portable-evidence",
        "agent": {"name": "test-agent", "version": "1", "model_name": "test-model"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Inspect the repository"},
            {"step_id": 2, "source": "agent", "message": "Reviewed the files", "llm_call_count": 1,
             "metrics": {"prompt_tokens": 100, "completion_tokens": 20, "cached_tokens": 10}},
        ],
    }


def _export(tmp_path: Path) -> tuple[tv.Trajectory, dict, int]:
    """Load the native document; return the run, its portable export and the agent position."""
    native = tmp_path / "native.json"
    native.write_text(json.dumps(_document()), encoding="utf-8")
    run = tv.load(native)
    saved = json.loads(json.dumps(run.to_dict()))
    [agent] = [position for position, step in enumerate(saved["steps"]) if step["role"] == "assistant"]
    return run, saved, agent


def _save(tmp_path: Path, saved: dict) -> Path:
    path = tmp_path / "edited.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    return path


def _rows(run: tv.Trajectory, index: int) -> tuple[dict, dict]:
    """Build every default view, check its schema, and return the token_usage and steps rows of *index*."""
    views = run.views()
    for view in views.values():
        jsonschema.validate(view.to_dict(), tv.view_schema(view.id))
    [usage] = [row for row in views["token_usage"].data["steps"] if row["step"] == index]
    [step] = [row for row in views["steps"].data if row["index"] == index]
    return usage, step


@pytest.mark.parametrize("entry", [
    pytest.param("observed", id="string"),
    pytest.param(None, id="null"),
    pytest.param([], id="list"),
    pytest.param(7, id="integer"),
    pytest.param({"status": "observed"}, id="dict-without-basis"),
])
def test_malformed_saved_entry_degrades_to_unknown(tmp_path: Path, entry: Any) -> None:
    _, saved, agent = _export(tmp_path)
    index = saved["steps"][agent]["index"]
    saved["steps"][agent]["field_evidence"]["tokens.input"] = entry
    path = _save(tmp_path, saved)
    run = tv.load(path)
    usage, step = _rows(run, index)
    assert usage["availability"]["tokens.input"] == "unknown"
    assert usage["fresh_input"] is None
    assert step["availability"]["tokens.input"] == "unknown"
    # Only the damaged entry degrades; its valid neighbours keep their status.
    assert usage["availability"]["tokens.output"] == step["availability"]["tokens.output"] == "observed"
    assert usage["output"] == 20
    assert isinstance(run.metrics, dict)
    ui = load_session(str(path))
    assert isinstance(ui, LoadedSession)
    assert len(ui.agent_summaries) == 1


@pytest.mark.parametrize("sidecar", [pytest.param(None, id="null"), pytest.param([], id="list")])
def test_malformed_saved_sidecar_degrades(tmp_path: Path, sidecar: Any) -> None:
    _, saved, agent = _export(tmp_path)
    index = saved["steps"][agent]["index"]
    saved["steps"][agent]["field_evidence"] = sidecar
    path = _save(tmp_path, saved)
    run = tv.load(path)
    usage, step = _rows(run, index)
    assert usage["availability"] == {}
    assert step["availability"] == {}
    assert isinstance(run.metrics, dict)
    assert isinstance(load_session(str(path)), LoadedSession)


def test_valid_saved_evidence_keeps_its_availability(tmp_path: Path) -> None:
    run, saved, agent = _export(tmp_path)
    index = saved["steps"][agent]["index"]
    restored = tv.load(_save(tmp_path, saved))
    assert restored.view("token_usage").data == run.view("token_usage").data
    assert restored.view("steps").data == run.view("steps").data
    usage, step = _rows(restored, index)
    assert usage["availability"]["tokens.input"] == step["availability"]["tokens.input"] == "observed"
