"""Timeline measurements stay distinct from recorded prompt-change events."""

import pytest

from agent_trajviz.insight.ui.prompt_evolution import evolution_chart
from agent_trajviz.insight.ui.prompt_tab import _changes


def _data(tokens):
    return {"evolution": [{"id": f"r{i}", "order": i + 1, "session_id": "s", "agent_id": "",
                           "model": "test", "observed_prompt_tokens": value,
                           "prompt_events": ([{"kind": "compaction", "count": 1}] if i == 2
                                             else [{"kind": "system_section_updated", "target_id": "rules"}])}
                          for i, value in enumerate(tokens)]}


def test_prompt_evidence_exposes_each_view_through_native_selection():
    import gradio as gr
    from agent_trajviz.insight.ui.prompt_tab import layout

    with gr.Blocks(analytics_enabled=False) as app, gr.Tabs():
        layout()
    selector = next(block for block in app.blocks.values() if block.elem_id == "prompt-evidence-view")
    assert isinstance(selector, gr.Radio)
    assert selector.value == "Changes"
    assert selector.interactive is True
    assert selector.choices == [(label, label) for label in ("Changes", "Prompt snapshot", "Evidence JSON")]
    mounted_classes = {css_class for pane in app.blocks.values() if isinstance(pane, gr.Column) and pane.visible
                       for css_class in pane.elem_classes}
    assert {"pc-changes-view", "pc-snapshot-view", "pc-json-view"} <= mounted_classes


def test_prompt_evolution_preserves_measured_growth_and_compaction_events():
    chart = evolution_chart(_data([100, 500, 200]), "r2")
    assert list(chart.data[0].y) == [100, 500, 200]
    assert any("Context compacted" in str(trace.customdata) for trace in chart.data)
    assert all(row[0].startswith("r") for trace in chart.data for row in trace.customdata)


def test_missing_sizes_have_event_markers_without_a_fake_zero_token_series():
    chart = evolution_chart(_data([None, None]), "r0", "zh-CN")
    assert all(all(isinstance(value, str) for value in trace.y) for trace in chart.data)
    assert "工作流响应边界" in chart.layout.xaxis.title.text


def test_prompt_chart_marks_axis_labels_while_retaining_literal_lane_coordinates():
    localized = evolution_chart(_data([100, 200]), "r1", "zh-CN")
    owned = localized.layout.meta["tv_i18n"]["layout_labels"]
    assert owned["xaxis2.title.text"] == "Workflow response boundary"
    assert owned["yaxis.title.text"] == "Observed prompt tokens"
    assert owned["yaxis2.ticktext"][-1] == "Context edits / compaction"
    assert localized.layout.xaxis2.title.text == "工作流响应边界"
    assert "Request sequence" in localized.layout.yaxis2.tickvals
    assert "请求序列" in localized.layout.yaxis2.ticktext
    assert list(localized.data[0].y) == [100, 200]


def test_transcript_only_chart_does_not_suggest_unrecorded_instruction_events():
    data = _data([100, 200])
    for row in data["evolution"]:
        row["prompt_events"] = []
    chart = evolution_chart(data, "r1")
    assert list(chart.layout.yaxis2.categoryarray) == ["Context edits / compaction", "Tools", "Instructions", "Request sequence"]
    assert sum(annotation.text == "Not recorded" for annotation in chart.layout.annotations) == 3
    assert all(trace.name not in {"Instructions", "Tools", "Context edits / compaction"} for trace in chart.data)


def test_transcript_events_have_separate_lanes_and_explicit_evidence_labels():
    data = _data([100, 200])
    data["evolution"][0].update(scope="trajectory_estimate", prompt_events=[
        {"kind": "transcript_user_message", "evidence": "observed_transcript", "count": 1}])
    data["evolution"][1].update(scope="trajectory_estimate", prompt_events=[
        {"kind": "transcript_tool_result", "evidence": "observed_transcript", "count": 2, "tool_name": "read",
         "source_refs": [{"step_index": 12}]}])
    chart = evolution_chart(data, "r1")
    assert any(trace.name == "Instructions" and list(trace.x) == [1] for trace in chart.data)
    assert any(trace.name == "Tools" and list(trace.x) == [2] for trace in chart.data)
    assert any("Tool result recorded (transcript)" in str(trace.customdata) for trace in chart.data)
    assert any("Source steps: #12" in str(trace.customdata) for trace in chart.data)
    assert any("prompt membership unverified" in annotation.text for annotation in chart.layout.annotations)
    localized = evolution_chart(data, "r1", "zh-CN")
    assert any("事件来自对话记录" in annotation.text for annotation in localized.layout.annotations)
    assert any("已记录用户提示" in str(trace.customdata) for trace in localized.data)
    rendered = _changes({"prompt_events": data["evolution"][1]["prompt_events"]})
    assert "Observed transcript events before this boundary" in rendered


def test_prompt_growth_lines_do_not_mix_child_ownership_or_distinct_branches():
    data = _data([100, 900, 150, 300])
    for row, context, branch in zip(data["evolution"], ("main", "unknown", "main", "branch-b"),
                                    ("a", "a", "a", "b"), strict=True):
        row.update(context_id=context, branch_id=branch)
    data["evolution"][1]["actor_kind"] = "unknown_child"
    chart = evolution_chart(data, "r3")
    measured = [trace for trace in chart.data if trace.mode == "lines+markers"]
    assert [list(trace.y) for trace in measured] == [[100, 150], [900], [300]]
    assert "Unidentified subagent" in measured[1].name


def test_proven_rewrites_expose_escaped_before_and_after_but_not_invented_lineage():
    detail = {"prompt_events": [{"kind": "context_edit", "target_id": "earlier"}],
              "changes": {"available": True, "previous_request_id": "before", "added": [], "removed": [],
                          "retained": 0, "rewritten_components": [{"identity": "message:earlier", "label": "earlier",
                            "before": "long <script>output</script>", "after": "short result"}]}}
    rendered = _changes(detail)
    assert "Before" in rendered and "After" in rendered and "Rewritten components" in rendered
    assert "long &lt;script&gt;" in rendered and "long <script>" not in rendered
    assert "short result" in rendered and "Context edited" in rendered


def test_generated_message_role_labels_are_translatable_outside_literal_code():
    from agent_trajviz.i18n import translate
    from agent_trajviz.insight.ui.prompt_tab import _component_label_html

    label = _component_label_html({"kind": "message", "role": "toolResult", "label": "toolResult 3"})
    assert 'data-tv-i18n="Tool result"' in label and "<code>" not in label
    rewritten = _component_label_html({"kind": "message", "label": "toolResult 3",
                                       "after": {"role": "toolResult", "content": "literal User"}})
    assert rewritten == label
    literal = _component_label_html({"kind": "tool", "label": "User <script>"})
    assert literal == "<code>User &lt;script&gt;</code>"
    assert translate("Before rewrite", "zh-CN") == "改写前"


@pytest.mark.parametrize("measured,composed,multiple_contexts", [
    (False, False, False), (True, False, False), (False, True, False), (True, True, True),
])
def test_long_prompt_workflow_bounds_axis_ticks_without_dropping_points_or_selection(
        measured, composed, multiple_contexts):
    count = 2105
    data = _data([100 + index if measured else None for index in range(count)])
    # Missing/contradictory timestamps keep the source-order chart; composition
    # with multiple contexts uses its separate, already bounded label array.
    data["request_order"] = {"chronological": False}
    for position, row in enumerate(data["evolution"]):
        if composed:
            row["composition"] = {"categories": [{"category": "conversation", "estimated_tokens": 10}],
                                  "component_count": 1, "basis": "recorded text", "partial": False}
        if multiple_contexts:
            row.update(context_id="child" if position % 2 else "main", actor_kind="subagent" if position % 2 else "main")
    selected = f"r{count - 1}"
    chart = evolution_chart(data, selected)
    for key in chart.layout:
        if not key.startswith("xaxis"):
            continue
        axis = chart.layout[key]
        if axis.tickmode == "array":
            assert len(axis.tickvals) <= 12
            assert axis.tickvals[-1] == count
        else:
            assert axis.tickmode == "auto" and axis.nticks == 12 and axis.dtick is None
    sequence = next(trace for trace in chart.data if trace.name == "Request sequence")
    assert list(sequence.x) == list(range(1, count + 1))
    assert [item[0] for item in sequence.customdata] == [f"r{index}" for index in range(count)]
    assert list(sequence.marker.line.width)[-1] == 2
    assert all(shape.x0 == shape.x1 == count for shape in chart.layout.shapes)
    assert any("Source order; chronology unavailable" in note.text for note in chart.layout.annotations)


def test_sparse_workflow_orders_are_bounded_even_with_few_requests_and_short_axes_stay_unit_ticks():
    sparse = _data([100, 200])
    sparse["evolution"][1]["order"] = 10000
    chart = evolution_chart(sparse, "r1")
    assert chart.layout.xaxis.tickmode == "auto" and chart.layout.xaxis.dtick is None
    assert chart.layout.xaxis2.nticks == 12
    assert list(chart.data[0].x) == [1, 10000]
    short = evolution_chart(_data([100, 200, 300]), "r2")
    assert short.layout.xaxis.dtick == short.layout.xaxis2.dtick == 1
