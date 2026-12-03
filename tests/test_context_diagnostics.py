"""Context diagnostics joins only qualified recorded facts in views and UI."""

from __future__ import annotations

import json

from jsonschema import Draft202012Validator
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.ui import prompt_tab
from test_context_diagnostic_content import attached, message, row
from test_view_schemas import _strict


def _view(run, **options):
    view = run.view("context_diagnostics", **options)
    schema = tv.view_schema(view.id)
    assert (schema["title"], schema["description"]) == (view.title, view.description)
    Draft202012Validator(_strict(schema)).validate(view.to_dict())
    return view.data


@pytest.mark.parametrize("checkpoints,positions", [((70,), [10, 70, 120]), ((50, 70), [10, 120])])
def test_captured_findings_qualify_exact_content_and_link_its_sources(checkpoints, positions):
    run = attached([
        row("before", 10, {"messages": [message("CONTROLLED_UNDISCLOSED_ORIGINAL"), message("Shared")]}),
        row("after", 120, {"messages": [message("Shared"), message("Shared")]}, "before"),
    ], checkpoints=checkpoints)
    result = _view(run)
    assert result["available"] and result["evidence_source"] == "captured"
    assert result["metrics"]["selected"] is None
    assert result["content"]["checkpoint_status"] == "recorded"
    assert result["findings"] == [
        {"kind": "exact_content_repeated", "positions": [120], "field": "messages", "amount": 1},
        {"kind": "exact_content_removed_across_checkpoint", "positions": positions, "field": "messages", "amount": 1},
    ]
    assert "CONTROLLED_UNDISCLOSED_ORIGINAL" not in json.dumps(result)
    changes = prompt_tab.outputs(run, "after")[4]
    assert "Context and cache diagnostics" in changes and "Recorded content lifetime" in changes
    assert "Additional identical copies (1)" in changes
    assert "href='#tv-position-120'" in changes
    assert translate("Context and cache diagnostics", "zh-CN") == "上下文与缓存诊断"
    validate_catalog()


def test_ambiguous_checkpoint_and_redacted_component_emit_no_removal_finding():
    run = attached([
        row("before", 10, {"messages": [message("A")], "tools": [{"name": "private"}]}),
        row("fork", 80, {"messages": []}, "before"),
        row("after", 120, {"messages": []}, "before", redacted_fields=["tools"]),
    ], checkpoints=(50,))
    result = _view(run, request_id="after")
    assert result["content"]["checkpoint_status"] == "ambiguous_owner"
    assert result["findings"] == []
    assert not result["content"]["comparison"][1]["comparable"]


def test_unmapped_checkpoint_coverage_is_valid_without_attributing_content_removal():
    run = attached([
        row("before", 10, {"messages": [message("Original")]}),
        row("after", 120, {"messages": []}, "before"),
    ])
    result = _view(run, request_id="after")
    content = result["content"]
    assert content["checkpoint_status"] == "unmapped"
    assert content["checkpoints"] == [] and content["total_checkpoints"] == 0
    assert content["comparison"][2]["removed"] == 1
    assert result["findings"] == []


def test_missing_prompt_and_estimated_transcript_produce_no_content_facts():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Recorded"}])
    value = _view(run)
    assert not value["available"] and value["findings"] == []
    assert value["content"]["status"] == "unavailable" and value["metrics"]["selected"] is None
    capture = attached([row("one", 1, {"messages": [message("Saved only")]})])
    assert _view(capture, evidence_source="trajectory")["content"]["status"] == "unavailable"
    assert _view(capture, evidence_source="captured")["content"]["status"] == "recorded"
