"""Only authored chart chrome can change language; plotted identities cannot."""

import copy
import html
import json
import re

import plotly.graph_objects as go
import pytest

from agent_trajviz.i18n import localize_figure, translate
from agent_trajviz.insight.charts.activity import build_context_pressure_chart
from agent_trajviz.insight.charts.usage import build_agent_token_chart, draw_tool_usage


_AGENT = 'Input/<img src=x>{agent} & "quoted"'
_TITLE = "Context Window Pressure — {agent}"


def test_dynamic_title_parameters_are_escaped_without_modifying_data():
    series = {
        "window_limit": 200_000,
        "events": [],
        "agents": [{"agent_id": "literal-agent", "label": _AGENT, "points": [{
            "step": 7, "local_turn": 1, "fresh": 600, "cache_read": 400, "occupancy": 1000,
        }]}],
    }
    before = copy.deepcopy(series)
    figure = build_context_pressure_chart([], series=series)
    assert series == before
    occupancy = next(trace for trace in figure.data if trace.name == "Occupancy")
    assert list(occupancy.x) == [7]
    assert list(occupancy.y) == [1000]
    # The hover template names the agent from the trace meta, escaped there once.
    assert occupancy.hovertemplate.startswith("%{meta[0]}<br>")
    assert list(occupancy.meta) == [html.escape(_AGENT)]
    assert [list(point) for point in occupancy.customdata] == [[1, 0.5]]
    chrome = figure.layout.meta["tv_i18n"]["layout"]["title.text"]
    assert chrome == {"template": _TITLE, "params": {"agent": html.escape(_AGENT)}}
    assert figure.layout.title.text == "Context Window Pressure — " + html.escape(_AGENT)
    assert translate(chrome["template"], "zh-CN", **chrome["params"]) == (
        "上下文窗口压力 — " + html.escape(_AGENT)
    )
    assert translate(chrome["template"], "en", **chrome["params"]) == (
        "Context Window Pressure — " + html.escape(_AGENT)
    )


_PLOTLY_FIELD = re.compile(r"%\{([^}:]+)(?::([^}]*))?\}")
# Plotly's own hover label for an axis value abbreviates it from 9,773 up
# (9.773k, 1.234567M), so the synthetic runs end past that threshold.
_LONG_RUN_STEPS = (9_772, 9_773, 10_000, 12_345, 1_234_567)


def _pressure_points(count, unknown_turn):
    steps = [3 * turn for turn in range(1, count + 1 - len(_LONG_RUN_STEPS))] + list(_LONG_RUN_STEPS)
    return [{"step": step, "local_turn": turn,
             "fresh": None if turn == unknown_turn else 1_000 + turn,
             "cache_read": None if turn == unknown_turn else 40_000 + 17 * turn,
             "occupancy": 41_000 + 18 * turn} for turn, step in enumerate(steps, start=1)]


def _rendered_hover(trace, point, template, text, hovertext):
    """Fill one point's hover template the way Plotly substitutes its fields.

    Plotly fills an unformatted %{x} or %{y} with the axis hover label, which
    abbreviates large values, unless the trace pins x/yhoverformat.
    """
    fields = {"x": trace.x[point], "y": trace.y[point], "text": text[point], "hovertext": hovertext[point]}
    axis_formats = {"x": trace.xhoverformat, "y": trace.yhoverformat}

    def value(match):
        name, spec = match.groups()
        item = re.fullmatch(r"(customdata|meta)\[(\d+)\]", name)
        if item:
            source = trace.customdata[point] if item[1] == "customdata" else trace.meta
            return format(source[int(item[2])], spec or "")
        if name in axis_formats:
            spec = spec or axis_formats[name]
            assert spec, f"%{{{name}}} would show Plotly's abbreviated axis label, e.g. 9.773k"
        return format(fields[name], spec or "")

    return _PLOTLY_FIELD.sub(value, template).removesuffix("<extra></extra>")


@pytest.mark.parametrize("window_limit", [200_000, None])
@pytest.mark.parametrize("overlay", [False, True])
def test_pressure_hover_localization_is_per_trace_not_per_point(overlay, window_limit):
    agents = [{"agent_id": "", "label": _AGENT, "points": _pressure_points(500, unknown_turn=250)}]
    if overlay:
        agents.append({"agent_id": "child", "label": "child", "points": _pressure_points(60, unknown_turn=7)})
    series = {"window_limit": window_limit, "events": [], "agents": agents}
    figure = build_context_pressure_chart([], series=series)
    meta = figure.layout.meta["tv_i18n"]
    # Localization metadata must not grow by a full template per plotted point,
    # and the whole figure stays near its pre-localization size (~157 B/point).
    count = sum(len(agent["points"]) for agent in agents)
    assert len(json.dumps(meta)) <= 64 * count
    assert len(figure.to_json()) <= 160 * count
    # Every step hover shows the whole step number, as the Python-built hover
    # text did; Plotly's axis label would read 9.773k or 1.234567M.
    unpinned = [trace.name for trace in figure.data
                if "%{x}" in (trace.hovertemplate or "") and trace.xhoverformat != "d"]
    assert unpinned == []
    names = [agent["label"] for agent in agents] if overlay else ["Occupancy"]
    occupancy = [index for index, trace in enumerate(figure.data) if trace.name in names]
    assert len(occupancy) == len(agents)
    for index, agent in zip(occupancy, agents, strict=True):
        trace, labels = figure.data[index], meta["trace_labels"][str(index)]
        assert set(labels) == {"hovertemplate", "text", "hovertext"}
        template = labels["hovertemplate"]
        assert isinstance(template, str) and template == trace.hovertemplate
        chinese = translate(template, "zh-CN")
        assert chinese != template
        assert sorted(_PLOTLY_FIELD.findall(chinese)) == sorted(_PLOTLY_FIELD.findall(template))
        for field in ("text", "hovertext"):
            assert len(labels[field]) == len(agent["points"])
            assert "Not recorded" in labels[field]
            assert all(item == "Not recorded" or (isinstance(item, dict) and set(item) == {"literal"}
                                                  and isinstance(item["literal"], str))
                       for item in labels[field])
        # The per-trace template still renders every point's own recorded values.
        label = html.escape(agent["label"])
        for position, point in enumerate(agent["points"]):
            fresh, cache = (("Not recorded" if value is None else f"{value:,}")
                            for value in (point["fresh"], point["cache_read"]))
            pressure = (f"<br>Pressure: {100.0 * point['occupancy'] / window_limit:.1f}%"
                        if window_limit else "")
            assert _rendered_hover(trace, position, template, trace.text, trace.hovertext) == (
                f"{label}<br>Step {point['step']}<br>Turn {point['local_turn']}"
                f"<br>Occupancy: {point['occupancy']:,}<br>Fresh: {fresh}<br>Cache read: {cache}{pressure}"
            )
        unknown = next(position for position, point in enumerate(agent["points"]) if point["fresh"] is None)
        text, hovertext = ([translate(item, "zh-CN") if isinstance(item, str) else item["literal"]
                            for item in labels[field]] for field in ("text", "hovertext"))
        # zh-CN: the unrecorded split, and the longest step of the run.
        for position in (unknown, len(agent["points"]) - 1):
            point = agent["points"][position]
            fresh, cache = (("未记录" if value is None else f"{value:,}")
                            for value in (point["fresh"], point["cache_read"]))
            pressure = (f"<br>使用率：{100.0 * point['occupancy'] / window_limit:.1f}%" if window_limit else "")
            assert _rendered_hover(trace, position, chinese, text, hovertext) == (
                f"{label}<br>步骤 {point['step']}<br>轮次 {point['local_turn']}"
                f"<br>上下文占用：{point['occupancy']:,}<br>新增输入：{fresh}<br>缓存读取：{cache}{pressure}"
            )


def test_repeated_chrome_capture_keeps_explicit_templates_and_existing_metadata():
    figure = go.Figure(go.Scatter(x=[1, 2], y=[3.5, 4.5], name="Input", customdata=[_AGENT, _AGENT]))
    figure.update_layout(title=_TITLE.format(agent=_AGENT), meta={"tv_chart_height": 400})
    original = copy.deepcopy(figure.to_plotly_json()["data"])
    localize_figure(figure, layout_text={"title.text": (_TITLE, {"agent": _AGENT})})
    captured = copy.deepcopy(figure.layout.meta["tv_i18n"])
    localize_figure(figure)
    assert figure.layout.meta["tv_i18n"] == captured
    assert figure.layout.meta["tv_chart_height"] == 400
    assert figure.to_plotly_json()["data"] == original
    assert "traces" not in figure.layout.meta["tv_i18n"]
    figure.update_layout(title="Changed authored title")
    localize_figure(figure)
    assert figure.layout.meta["tv_i18n"]["layout"]["title.text"] == "Changed authored title"
    assert figure.to_plotly_json()["data"] == original


def test_tool_and_agent_names_matching_ui_words_are_never_legend_translations():
    data = {
        "agents": [{"id": "one", "label": "Input"}, {"id": "two", "label": _AGENT}],
        "tools": [
            {"tool": "Output", "calls": 3, "by_agent": {"one": 2, "two": 1}},
            {"tool": "Input", "calls": 4, "by_agent": {"one": 1, "two": 3}},
        ],
    }
    before = copy.deepcopy(data)
    figure = draw_tool_usage(data)
    assert data == before
    assert [trace.name for trace in figure.data] == ["Input", _AGENT]
    assert [list(trace.x) for trace in figure.data] == [[2, 1], [1, 3]]
    assert all(list(trace.y) == ["Output", "Input"] for trace in figure.data)
    assert "traces" not in figure.layout.meta["tv_i18n"]


def test_agent_token_categories_localize_but_agent_labels_remain_categories():
    summaries = [{"label": label, "total_tokens": 100, "input_tokens": 80,
                  "output_tokens": 20, "reasoning_tokens": 5, "cache_read_tokens": 10}
                 for label in ("Input", _AGENT)]
    before = copy.deepcopy(summaries)
    figure = build_agent_token_chart(summaries)
    assert summaries == before
    assert all(list(trace.x) == ["Input", _AGENT] for trace in figure.data)
    owned = figure.layout.meta["tv_i18n"]["traces"]
    assert set(owned.values()) == {"Fresh Input", "Cache Read", "Output", "Reasoning"}
    assert _AGENT not in owned.values() and "Input" not in owned.values()
    # Stack/legend order matches context-window occupancy: cache base, then fresh,
    # then reasoning / output (see ``_add_token_bar_traces``).
    assert [list(trace.y) for trace in figure.data] == [[10, 10], [70, 70], [5, 5], [15, 15]]
