"""Windowed Workflow controls expose bounded, localized native semantics."""
from __future__ import annotations

import copy
import json
import re
from html.parser import HTMLParser
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate
from agent_trajviz.insight.presenters.workflow import build_workflow_page
from agent_trajviz.insight.rendering import render_filter_chips, render_toc_sidebar, render_workflow_html
from agent_trajviz.insight.styles import APP_CSS

_ASTROPY = Path(__file__).resolve().parent / "fixtures" / "native_claude_code" / "astropy__astropy-13033.jsonl"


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


class ControlNames(HTMLParser):
    """Read each step control's text content, which is its accessible name.

    Text is joined with spaces, and owned i18n markers read in ``language``
    the way ui.js replaces them. ``visible`` leaves out ``wf-sr-only`` text.
    """

    def __init__(self, source, language="en"):
        super().__init__()
        self.language, self.controls = language, []
        self._depth = self._marker = self._hidden = 0
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        classes = set(attrs.get("class", "").split())
        if not self._depth:
            if tag == "button" and classes & {"toc-entry", "wf-select-step"}:
                self.controls.append({"attrs": attrs, "name": [], "visible": []})
                self._depth = 1
            return
        self._depth += 1
        if not self._hidden and "wf-sr-only" in classes:
            self._hidden = self._depth
        if not self._marker and "data-tv-i18n" in attrs and "data-tv-i18n-attr" not in attrs:
            self._marker = self._depth
            self._text(translate(attrs["data-tv-i18n"], self.language,
                                 **json.loads(attrs.get("data-tv-i18n-args") or "{}")))

    def handle_endtag(self, tag):
        if not self._depth:
            return
        self._marker = 0 if self._marker == self._depth else self._marker
        self._hidden = 0 if self._hidden == self._depth else self._hidden
        self._depth -= 1

    def handle_data(self, data):
        if self._depth and not self._marker:
            self._text(data)

    def _text(self, value):
        self.controls[-1]["name"].append(value)
        if not self._hidden:
            self.controls[-1]["visible"].append(value)

    def rows(self):
        def joined(parts):
            return " ".join(" ".join(parts).split())
        return [(row["attrs"], joined(row["visible"]), joined(row["name"])) for row in self.controls]


def run_steps(count=145):
    return tv.Trajectory.from_steps([
        {"role": "user" if position == 0 else "assistant", "session_id": "controlled",
         "parts": [{"type": "text", "text": f"Recorded source body {position}"}],
         "tokens": {"total": 10}} for position in range(count)
    ]).steps


@pytest.mark.parametrize("language, assistant, suffix", [
    ("en", "Assistant", "Workflow position {}"),
    ("zh-CN", "助手", "工作流位置 {}"),
])
def test_step_control_names_start_with_visible_label_and_add_exact_position(language, assistant, suffix):
    steps = run_steps(2105)
    # A late row keeping its native index label shows the same "#3" as position 3.
    steps[2104]["index"] = 3
    for position in (3, 2104):
        steps[position]["text_preview"] += " shared label"
    late = build_workflow_page(steps, epoch="controlled", filter_csv="User,Assistant,All",
                               selected_position=2104, center_selection=True)
    shared = build_workflow_page(steps, epoch="controlled", filter_csv="User,Assistant,All",
                                 keyword="shared label", selected_position=2104, center_selection=True)
    for page, count in ((late, 100), (shared, 2)):
        for key, role in (("toc_html", " " + assistant), ("workflow_html", "")):
            rows = ControlNames(page[key], language).rows()
            assert len(rows) == count
            names = {}
            for attrs, visible, name in rows:
                position = int(attrs["data-step-position"])
                assert "aria-label" not in attrs and "aria-labelledby" not in attrs
                assert visible == f"#{steps[position]['index']}{role}"
                # WCAG 2.5.3: the name starts with the visible label, then tells repeats apart.
                assert name.startswith(visible + " ") and name.endswith(suffix.format(position))
                names[position] = (visible, name)
            if page is shared:
                assert names[3][0] == names[2104][0] and names[3][1] != names[2104][1]
    rule = re.search(r"\.wf-sr-only\s*\{([^}]*)\}", APP_CSS)
    assert rule and all(value in rule.group(1) for value in (
        "position: absolute", "width: 1px", "height: 1px", "overflow: hidden", "clip"))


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
    # The client marks the selected card (see the unchanged-window test below).
    first = page["navigation_state"]["first_position"]
    assert first != selected
    assert [int(attrs["data-step-position"]) for _, attrs in controls if attrs["tabindex"] == "0"] == [first]
    assert all(attrs["tabindex"] in {"0", "-1"} and attrs["aria-pressed"] == "false" for _, attrs in controls)
    assert all("aria-label" not in attrs and name.endswith("Workflow position " + attrs["data-step-position"])
               for attrs, _, name in ControlNames(page["workflow_html"]).rows())
    assert all("Recorded source body" not in json.dumps(attrs) for _, attrs in controls)
    toc = Markup(page["toc_html"])
    entries = toc.by_class("toc-entry")
    assert len(entries) == 100 and all(tag == "button" and "onclick" not in attrs for tag, attrs in entries)
    assert [int(attrs["data-step-position"]) for _, attrs in entries if attrs["tabindex"] == "0"] == [selected]
    assert [int(attrs["data-step-position"]) for _, attrs in entries if attrs.get("aria-current") == "step"] == [selected]
    assert all("aria-label" not in attrs and name.endswith("Workflow position " + attrs["data-step-position"])
               for attrs, _, name in ControlNames(page["toc_html"]).rows())
    assert toc.by_id("wf-toc-sidebar")[0][1]["aria-label"] == "Steps"
    heading = Markup(page["detail_html"]).by_id("wf-selected-step-heading")
    assert len(heading) == 1 and heading[0][0] == "h3" and heading[0][1]["tabindex"] == "-1"
    assert page["detail_html"].count(f"Recorded source body {selected}") == 1
    assert steps == before


def reasoning_steps(count):
    """Steps whose Expanded cards hold a collapsible reasoning section."""
    return tv.Trajectory.from_steps([
        {"role": "user" if position == 0 else "assistant", "session_id": "controlled",
         "parts": [{"type": "reasoning", "text": f"Recorded reasoning {position}"},
                   {"type": "text", "text": f"Recorded source body {position}"}],
         "tokens": {"total": 10}} for position in range(count)
    ]).steps


@pytest.mark.parametrize("source, keyword, selections", [
    ("astropy", "", range(30)),  # every step of a short run fits one window
    ("long", "reasoning 1", (1, 19, 144)),  # and so do 56 search matches in a long run
    ("long", "", (0, 25, 50)),  # the window stays pinned at the start of a long run
    ("long", "", (95, 120, 144)),  # and at its end
])
def test_selection_inside_unchanged_window_keeps_window_markup_identical(source, keyword, selections):
    # Gradio 6.20 skips a gr.HTML update only for an identical string. It patches any other
    # string into the mounted nodes in place, removing attributes the new HTML lacks, such as
    # ``open`` on the Expanded sections a reader opened. So only the client marks the selection.
    steps = tv.load(_ASTROPY).steps if source == "astropy" else reasoning_steps(145)
    pages = {position: build_workflow_page(
        steps, epoch="controlled", filter_csv="User,Assistant,All", keyword=keyword, selected_position=position,
        center_selection=True, expanded=True, request_id=request, action="navigate", render_revision=request,
    ) for request, position in enumerate(selections, 1)}
    windows = {page["workflow_html"] for page in pages.values()}
    assert len(windows) == 1
    window = windows.pop()
    assert "<details" in window
    bounds = {(state["offset"], state["stop"], state["first_position"])
              for state in (page["navigation_state"] for page in pages.values())}
    assert len(bounds) == 1
    offset, stop, first = bounds.pop()
    controls = Markup(window).by_class("wf-select-step")
    assert len(controls) == stop - offset
    assert [int(attrs["data-step-position"]) for _, attrs in controls if attrs["tabindex"] == "0"] == [first]
    assert {attrs["aria-pressed"] for _, attrs in controls} == {"false"}
    # The TOC has no sections to lose and keeps marking the selection itself.
    for position, page in pages.items():
        assert page["navigation_state"]["selected_position"] == position
        entries = Markup(page["toc_html"]).by_class("toc-entry")
        assert [int(attrs["data-step-position"]) for _, attrs in entries if attrs["tabindex"] == "0"] == [position]
        assert [int(attrs["data-step-position"]) for _, attrs in entries
                if attrs.get("aria-current") == "step"] == [position]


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
    nodes = Markup(page["workflow_html"]).nodes
    start = next(ordinal for ordinal, (_, attrs) in enumerate(nodes)
                 if "wf-select-step" in attrs.get("class", "").split() and attrs["data-step-position"] == "144")
    suffix = next(attrs for _, attrs in nodes[start + 1:] if "data-tv-i18n" in attrs)
    template, params = suffix["data-tv-i18n"], json.loads(suffix["data-tv-i18n-args"])
    assert translate(template, "en", **params) == "Workflow position 144"
    assert translate(template, "zh-CN", **params) == "工作流位置 144"
    assert "aria-label" not in nodes[start][1] and "data-tv-i18n-attr" not in suffix and params == {"position": 144}
    for source, expected in ((page["detail_html"], "工作流位置 144"),
                             (page["wf_count_html"], "已选择工作流位置 144。")):
        authored = [attrs for _, attrs in Markup(source).nodes if "data-tv-i18n" in attrs]
        translated = [translate(attrs["data-tv-i18n"], "zh-CN", **json.loads(attrs["data-tv-i18n-args"])) for attrs in authored]
        assert expected in translated
    assert "ORIGINAL_ENGLISH_AND_中文" in page["detail_html"]
    assert "<script>bad()" not in page["detail_html"]
