"""Windowed Workflow controls expose bounded, localized native semantics."""
from __future__ import annotations

import copy
import json
from html.parser import HTMLParser

import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.workflow import build_workflow_page
from agent_trajviz.insight.rendering import render_filter_chips, render_toc_sidebar, render_workflow_html


class Markup(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.nodes = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        self.nodes.append((tag, dict(attrs)))

    def by_class(self, name):
        return [(tag, attrs) for tag, attrs in self.nodes if name in attrs.get("class", "").split()]

    def by_id(self, identity):
        return [(tag, attrs) for tag, attrs in self.nodes if attrs.get("id") == identity]


def run_steps(count=145):
    return tv.Trajectory.from_steps([
        {"role": "user" if position == 0 else "assistant", "session_id": "controlled",
         "parts": [{"type": "text", "text": f"Recorded source body {position}"}],
         "tokens": {"total": 10}} for position in range(count)
    ]).steps


@pytest.mark.parametrize("count", [145, 2105])
def test_coordinate_window_has_one_native_selector_per_noninteractive_card(count):
    steps = run_steps(count)
    before = copy.deepcopy(steps)
    selected = count - 1
    page = build_workflow_page(steps, epoch="controlled", filter_csv="User,Assistant,All",
                               selected_position=selected, center_selection=True)
    cards = Markup(page["workflow_html"])
    containers = cards.by_class("wf-card")
    controls = cards.by_class("wf-select-step")
    assert len(containers) == len(controls) == 100
    assert all("role" not in attrs and "tabindex" not in attrs for _, attrs in containers)
    assert all(tag == "button" and attrs["type"] == "button" for tag, attrs in controls)
    assert all(attrs["aria-controls"] == "wf-detail-panel" and "onclick" not in attrs for _, attrs in controls)
    assert [int(attrs["data-step-position"]) for _, attrs in controls if attrs["tabindex"] == "0"] == [selected]
    assert [int(attrs["data-step-position"]) for _, attrs in controls if attrs["aria-pressed"] == "true"] == [selected]
    assert all(attrs["tabindex"] in {"0", "-1"} and attrs["aria-pressed"] in {"true", "false"} for _, attrs in controls)
    assert all(attrs["aria-label"] == "Inspect Workflow position " + attrs["data-step-position"] for _, attrs in controls)
    assert all("Recorded source body" not in json.dumps(attrs) for _, attrs in controls)
    toc = Markup(page["toc_html"])
    entries = toc.by_class("toc-entry")
    assert len(entries) == 100 and all(tag == "button" and "onclick" not in attrs for tag, attrs in entries)
    assert [int(attrs["data-step-position"]) for _, attrs in entries if attrs["tabindex"] == "0"] == [selected]
    assert [int(attrs["data-step-position"]) for _, attrs in entries if attrs.get("aria-current") == "step"] == [selected]
    assert all(attrs["aria-label"] == "Jump to Workflow position " + attrs["data-step-position"] for _, attrs in entries)
    assert toc.by_id("wf-toc-sidebar")[0][1]["aria-label"] == "Steps"
    heading = Markup(page["detail_html"]).by_id("wf-selected-step-heading")
    assert len(heading) == 1 and heading[0][0] == "h3" and heading[0][1]["tabindex"] == "-1"
    assert page["detail_html"].count(f"Recorded source body {selected}") == 1
    assert steps == before


@pytest.mark.parametrize("hidden", [False, True])
def test_hidden_or_off_page_selection_gives_first_visible_control_without_false_selection(hidden):
    steps = run_steps()
    page = build_workflow_page(steps, epoch="controlled", filter_csv="User,All" if hidden else "User,Assistant,All",
                               selected_position=144)
    for key, class_name in (("workflow_html", "wf-select-step"), ("toc_html", "toc-entry")):
        controls = Markup(page[key]).by_class(class_name)
        assert [int(attrs["data-step-position"]) for _, attrs in controls if attrs["tabindex"] == "0"] == [0]
        assert not any(attrs.get("aria-pressed") == "true" or attrs.get("aria-current") == "step" for _, attrs in controls)
    assert Markup(page["detail_html"]).by_id("wf-selected-step-heading")
    assert page["navigation_state"]["selected_position"] == 144
    if hidden:
        assert "Recorded source body 144" not in page["detail_html"]
        assert "Selected Workflow position 144 is hidden by the current filters." in page["wf_count_html"]
    else:
        assert "Recorded source body 144" in page["detail_html"]
        assert "Selected Workflow position 144." in page["wf_count_html"]


def test_only_existing_polite_status_region_announces_owned_selection():
    steps = run_steps()
    steps[144]["parts"][0]["text"] = 'SOURCE_CANARY <img src=x onerror="bad()">'
    page = build_workflow_page(steps, epoch="controlled", filter_csv="User,Assistant,All", selected_position=144)
    status = Markup(page["wf_count_html"])
    live = [(tag, attrs) for tag, attrs in status.nodes if attrs.get("role") == "status"]
    assert len(live) == 1 and live[0][1]["aria-live"] == "polite"
    assert len(status.by_id("wf-selected-step-announcement")) == 1
    assert "SOURCE_CANARY" not in page["wf_count_html"]
    assert "role='alert'" not in page["wf_count_html"]
    assert "<img src=x" not in page["detail_html"]


def test_static_no_position_rendering_keeps_existing_pointer_and_card_contract():
    steps = run_steps(2)
    cards = Markup(render_workflow_html(steps))
    assert not cards.by_class("wf-select-step")
    assert all(attrs.get("role") == "button" and attrs.get("tabindex") == "0"
               for _, attrs in cards.by_class("wf-card"))
    toc = Markup(render_toc_sidebar(steps))
    assert all(tag == "div" and "onclick" in attrs for tag, attrs in toc.by_class("toc-entry"))


def test_filter_groups_have_owned_programmatic_labels_and_hints():
    source = render_filter_chips(agent_options=[("agent:controlled", '<img src="invalid" onerror="bad()">', 0)])
    markup = Markup(source)
    groups = markup.by_class("filter-group")
    assert len(groups) == 3
    for _, group in groups:
        key = group["data-filter-group-container"]
        assert group["role"] == "group"
        assert group["aria-labelledby"] == f"wf-filter-group-label-{key}"
        assert group["aria-describedby"] == f"wf-filter-group-hint-{key}"
        assert len(markup.by_id(group["aria-labelledby"])) == len(markup.by_id(group["aria-describedby"])) == 1
    assert '<img src="invalid"' not in source
    agent = next(attrs for _, attrs in markup.by_class("filter-chip") if attrs["data-filter"] == "agent:controlled")
    assert "data-tv-i18n" not in agent


def test_new_owned_accessible_labels_and_announcements_translate_without_recorded_text():
    steps = run_steps(145)
    steps[144]["parts"][0]["text"] = 'ORIGINAL_ENGLISH_AND_中文 <script>bad()</script>'
    page = build_workflow_page(steps, epoch="controlled", filter_csv="User,Assistant,All",
                               selected_position=144, center_selection=True)
    selector = next(attrs for _, attrs in Markup(page["workflow_html"]).by_class("wf-select-step")
                    if attrs["aria-pressed"] == "true")
    template, params = selector["data-tv-i18n"], json.loads(selector["data-tv-i18n-args"])
    assert translate(template, "en", **params) == "Inspect Workflow position 144"
    assert translate(template, "zh-CN", **params) == "检查工作流位置 144"
    assert selector["data-tv-i18n-attr"] == "aria-label" and params == {"position": 144}
    for source, expected in ((page["detail_html"], "工作流位置 144"),
                             (page["wf_count_html"], "已选择工作流位置 144。")):
        authored = [attrs for _, attrs in Markup(source).nodes if "data-tv-i18n" in attrs]
        translated = [translate(attrs["data-tv-i18n"], "zh-CN", **json.loads(attrs["data-tv-i18n-args"])) for attrs in authored]
        assert expected in translated
    assert "ORIGINAL_ENGLISH_AND_中文" in page["detail_html"]
    assert "<script>bad()" not in page["detail_html"]
