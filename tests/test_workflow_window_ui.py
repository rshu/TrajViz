"""Exact full-run Workflow navigation never depends on currently mounted cards."""

from __future__ import annotations

import copy
import html
import json
import shutil
import subprocess
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import pytest
from gradio_client import Client

import agent_trajviz as tv
from agent_trajviz.insight.presenters.workflow import build_workflow_page, bounded_display_step
from agent_trajviz.insight.ui import workflow_tab
from agent_trajviz.insight.ui.shared import SharedState, record_latest_run
from test_tasks_workflow_http import _call, _load as _http_load, tasks_dashboard as tasks_dashboard
from test_workflow_keyboard_js import navigation_js as navigation_js


def make_run(count=2105):
    return tv.Trajectory.from_steps([
        {"index": position, "role": "user" if position == 0 else "assistant",
         "parts": [{"type": "text", "text": f"Recorded content {position}"}],
         "tokens": {"total": 10}, "session_id": "main"}
        for position in range(count)
    ], format="opencode")


@pytest.fixture(scope="module")
def controls():
    with gr.Blocks() as app:
        shared = SharedState(*[gr.State(None) for _ in range(7)])
        refs = workflow_tab.layout(workflow_tab.new_load_record())
        workflow_tab.bind(refs, shared)
    functions = {fn.api_name: fn.fn for fn in app.fns.values()}
    try:
        yield SimpleNamespace(app=app, shared=shared, refs=refs, navigate=functions["workflow_navigate"])
    finally:
        app.close()


def _load(run):
    return workflow_tab.pack_load(SimpleNamespace(run=run, steps=run._analysis.steps[:2000]))


def _intent(controls, run, state, *, kind="position", value=2104, seq=1, epoch=None, filters="Assistant,User,All", keyword="", session=None):
    message = json.dumps({"epoch": epoch or state["epoch"], "kind": kind, "value": value, "request_id": seq})
    return controls.navigate(run, state, filters, keyword, "", "Cards", message,
                             SimpleNamespace(session_hash=session))


def test_initial_pack_is_full_run_but_only_one_detail_and_one_window():
    run = make_run()
    from agent_trajviz.insight.presenters import workflow
    with patch.object(workflow, "format_step_detail", wraps=workflow.format_step_detail) as render:
        loaded = _load(run)
    assert render.call_count == 1
    assert loaded["workflow_html"].count('class="wf-card"') == 100
    assert loaded["toc_html"].count("class='toc-entry'") == 100
    assert "2105 recorded steps" in loaded["wf_count_html"]
    assert "data-b64" not in loaded["detail_store"] and len(loaded["detail_store"]) < 2500
    assert "Recorded content 1" in loaded["detail_html"]
    assert "Recorded content 2104" not in json.dumps(loaded, default=str)
    assert len(run.steps) == 2105


def test_exact_late_position_loads_its_actual_row(controls):
    run = make_run()
    initial = _load(run)
    result = _intent(controls, run, initial["navigation_state"])
    cards, count, toc, detail, response, state = result[:6]
    assert state["selected_position"] == 2104
    assert 'data-step-position="2104"' in cards and 'data-step-position="1"' not in cards
    assert cards.count('class="wf-card"') == 100
    assert "Recorded content 2104" in detail and "Recorded content 1</" not in detail
    assert "2105 recorded steps" in count and "data-wf-navigation" in response
    assert "2104" in toc and state["next_position"] is None
    assert state["previous_position"] == 2103


def _click_handler(controls, button):
    """The bound click handler of a Workflow button; only the navigation request has an api_name."""
    return next(fn.fn for fn in controls.app.fns.values() if (button._id, "click") in fn.targets)


@pytest.mark.parametrize("view_mode", ["Cards", "Expanded"])
def test_selecting_a_mounted_card_keeps_the_window(controls, view_mode):
    # A card click or j/k (navigate intents), the step buttons and Go to step all select a card already
    # on screen without moving the window. The mounted cards, match count and TOC stay stable,
    # and the status region announces the new selection. A target outside the window centers it.
    run = make_run(139)
    request = SimpleNamespace(session_hash=None)
    filters = "Assistant,User,All"

    def window_markup(result):
        cards, count, toc = result[:3]
        cards = cards.replace('aria-pressed="true"', 'aria-pressed="false"').replace('tabindex="0"', 'tabindex="-1"')
        matches, _, _ = count.partition(" <span id='wf-selected-step-announcement'>")
        toc = toc.replace('tabindex="0"', 'tabindex="-1"').replace(" aria-current='step'", "")
        return cards, matches, toc

    def navigate(state, value, seq):
        message = json.dumps({"epoch": state["epoch"], "kind": "position", "value": value, "request_id": seq})
        return controls.navigate(run, state, filters, "", "", view_mode, message, request)

    def press(button, state, *position):
        return _click_handler(controls, button)(run, state, filters, "", "", view_mode, *position, request)

    late = navigate(_load(run)["navigation_state"], 138, 1)
    assert (late[5]["offset"], late[5]["first_position"], late[5]["last_position"]) == (39, 39, 138)
    clicked = navigate(late[5], 45, 2)
    assert clicked[5]["selected_position"] == 45 and clicked[5]["offset"] == 39
    assert window_markup(clicked) == window_markup(late)
    assert "Selected Workflow position 45." in clicked[1]
    assert "Recorded content 45" in clicked[3]
    stepped = press(controls.refs.next_step, clicked[5])
    assert stepped[5]["selected_position"] == 46 and stepped[5]["offset"] == 39
    assert window_markup(stepped) == window_markup(late)
    assert "Selected Workflow position 46." in stepped[1]
    stepped_back = press(controls.refs.previous_step, stepped[5])
    assert stepped_back[5]["selected_position"] == 45 and stepped_back[5]["offset"] == 39
    assert window_markup(stepped_back) == window_markup(late)
    gone = press(controls.refs.go, stepped_back[5], 60)  # centering 60 would start the window at 10
    assert gone[5]["selected_position"] == 60 and gone[5]["offset"] == 39
    assert window_markup(gone) == window_markup(late)
    outside = navigate(gone[5], 10, 3)
    assert outside[5]["selected_position"] == 10 and outside[5]["offset"] == 0
    assert 'data-step-position="0"' in outside[0] and 'data-step-position="99"' in outside[0]
    assert 'data-step-position="100"' not in outside[0]


def test_served_navigation_reuses_page_query_and_isolates_replacements(tasks_dashboard, tmp_path):
    from agent_trajviz.insight.presenters import workflow

    def save(name, size, prefix):
        path = tmp_path / name
        run = make_run(size)
        for position, row in enumerate(run._analysis.steps):
            row["text_preview"] = f"{prefix} {position}"
        path.write_text(json.dumps(run.to_dict()), encoding="utf-8")
        return path

    def metadata(rendered):
        encoded = rendered["wf-detail-store"].split("data-wf-navigation='", 1)[1].split("'", 1)[0]
        state = json.loads(html.unescape(encoded))
        assert "_workflow_page_query" not in state
        return state

    def navigate(client, epoch, seq, value, *, kind="position", keyword="", **options):
        return _call(tasks_dashboard, client, "navigate", {
            "wf-navigation-request": json.dumps({
                "epoch": epoch, "kind": kind, "value": value, "request_id": seq, **options,
            }),
            "Search": keyword,
            "wf-filter-hidden": "Assistant,User,All",
        })

    first = save("first.json", 205, "FIRST")
    second = save("replacement.json", 119, "REPLACEMENT")
    a, b = [Client(tasks_dashboard.local_url, verbose=False) for _ in range(2)]
    a_epoch = metadata(_http_load(tasks_dashboard, a, first))["epoch"]
    b_epoch = metadata(_http_load(tasks_dashboard, b, second))["epoch"]
    with (
        patch.object(workflow, "filter_workflow_steps", wraps=workflow.filter_workflow_steps) as scan,
        patch.object(workflow, "build_workflow_render_context", wraps=workflow.build_workflow_render_context) as bind,
    ):
        assert metadata(navigate(a, a_epoch, 1, 204))["selected_position"] == 204
        assert (scan.call_count, bind.call_count) == (1, 1)
        assert metadata(navigate(a, a_epoch, 2, 203, kind="index"))["selected_position"] == 203
        playback = navigate(a, a_epoch, 3, 0, kind="playback_config", playback_order="recorded")
        assert metadata(playback)["playback"]["cursor"]["step_position"] == 203
        assert (scan.call_count, bind.call_count) == (1, 1)

        filtered = navigate(a, a_epoch, 4, 203, keyword="FIRST 200")
        assert metadata(filtered)["selected_hidden"] is True
        assert metadata(navigate(a, a_epoch, 5, 200, keyword="FIRST 200"))["selected_hidden"] is False
        assert (scan.call_count, bind.call_count) == (2, 1)
        assert metadata(navigate(b, b_epoch, 1, 118))["total_steps"] == 119
        assert (scan.call_count, bind.call_count) == (3, 2)
        assert metadata(navigate(a, a_epoch, 6, 200, keyword="FIRST 200"))["total_steps"] == 205
        assert (scan.call_count, bind.call_count) == (3, 2)

    replaced = metadata(_http_load(tasks_dashboard, a, second))
    assert replaced["epoch"] != a_epoch
    assert navigate(a, a_epoch, 7, 204)["wf-detail-store"].get("__type__") == "update"
    assert metadata(navigate(a, replaced["epoch"], 1, 118))["selected_position"] == 118


@pytest.mark.parametrize("bad", [True, 1.0, -1, 2105, "1", None])
def test_invalid_coordinates_keep_selection_and_explain_unavailable(controls, bad):
    run = make_run()
    initial = _load(run)
    result = _intent(controls, run, initial["navigation_state"], value=bad)
    assert result[5]["selected_position"] == 1
    assert result[5]["error"] is True
    assert "unavailable or ambiguous" in result[1]


def test_duplicate_workflow_indices_do_not_shadow_source_positions(controls):
    run = make_run(4)
    run.steps[1]["index"] = run.steps[2]["index"] = 55
    initial = _load(run)
    assert 'id="wf-card-position-1"' in initial["workflow_html"]
    assert 'id="wf-card-position-2"' in initial["workflow_html"]
    failed = _intent(controls, run, initial["navigation_state"], kind="index", value=55)
    assert failed[5]["error"] is True and failed[5]["selected_position"] == 1
    exact = _intent(controls, run, initial["navigation_state"], value=2)
    assert "Recorded content 2" in exact[3]
    assert exact[5]["location_kind"] == "position"
    assert exact[5]["location_value"] == 2


def test_filters_hide_exact_selection_without_substituting_another_row():
    run = make_run(205)
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="User,All", selected_position=204)
    assert page["navigation_state"]["selected_position"] == 204
    assert page["navigation_state"]["selected_hidden"] is True
    assert "Selected step is hidden" in page["detail_html"]
    assert "Recorded content 0" not in page["detail_html"]
    visible = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=204, center_selection=True)
    assert visible["navigation_state"]["selected_hidden"] is False
    assert 'data-step-position="204"' in visible["workflow_html"]
    assert "Recorded content 204" in visible["detail_html"]


def test_stale_epoch_sequence_or_replaced_run_cannot_change_display(controls):
    run = make_run(4)
    state = _load(run)["navigation_state"]
    for kwargs in ({"epoch": "old"}, {"seq": 0}):
        assert all(value == gr.skip() for value in _intent(controls, run, state, value=2, **kwargs))
    record_latest_run("controlled", make_run(2))
    assert all(value == gr.skip() for value in _intent(controls, run, state, value=2, session="controlled"))
    record_latest_run("controlled", None)
    # A replacement during rendering is rechecked before outputs are returned.
    record_latest_run("controlled", run)
    original = workflow_tab.build_workflow_page
    def replace_during_render(*args, **kwargs):
        page = original(*args, **kwargs)
        record_latest_run("controlled", None)
        return page
    with patch.object(workflow_tab, "build_workflow_page", side_effect=replace_during_render):
        result = _intent(controls, run, state, value=2, session="controlled")
    assert all(value == gr.skip() for value in result)


def test_clear_discards_detail_and_epoch_but_keeps_structured_empty_state():
    loaded = _load(make_run(4))
    cleared = workflow_tab.pack_load()
    assert loaded["navigation_state"]["epoch"] != cleared["navigation_state"]["epoch"]
    assert cleared["navigation_state"]["total_steps"] == 0
    assert cleared["navigation_state"]["selected_position"] is None
    assert "Recorded content" not in json.dumps(cleared, default=str)
    assert "data-wf-detail-placeholder" in cleared["detail_html"]


def test_display_bounds_escape_content_and_never_modify_source():
    run = make_run(4)
    step = run._analysis.steps[1]
    step["parts"] = [{"type": "text", "text": '<img src="https://example.invalid/pixel" onerror="steal()">' + "x" * 100_000}]
    original = copy.deepcopy(step)
    bounded, shortened = bounded_display_step(step)
    assert shortened and len(json.dumps(bounded)) < 40000
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=1)
    assert "Displayed content is shortened" in page["detail_html"]
    assert '<img src="https://example.invalid' not in page["detail_html"]
    assert step == original
    assert json.loads(html.unescape(page["navigation_response"].split("data-wf-navigation='", 1)[1].split("'", 1)[0]))["selected_position"] == 1


def test_window_keeps_offscreen_scoped_spawn_and_agent_context(tmp_path):
    from test_atif_workflow_spawn import _family
    run = _family(tmp_path)
    child = next(i for i, row in enumerate(run.steps) if row.get("_atif", {}).get("document_pointer") == "/subagent_trajectories/0")
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,Task,All", selected_position=child, offset=child, limit=1)
    assert f'data-step-position="{child}"' in page["workflow_html"]
    assert "spawned by #1" in page["workflow_html"]
    assert "spawned by #3" not in page["workflow_html"]


_SELECTION_BRIDGE = r"""
const assert = require('node:assert/strict');
let current = {epoch:'empty',request_id:0,total_steps:0,selected_position:null,location_kind:'position',location_value:null};
let observer, activeTab='Workflow', restored=0, restoredFirstEpoch, recorded=[], focused=[], dispatched=[], messages=[], activated=0;
const cards = [0,1,2104].map(position => ({dataset:{stepPosition:String(position)},
  classList:{toggle(){activated++;}},setAttribute(){},scrollIntoView(){}}));
const node = {get dataset(){return {wfNavigation:JSON.stringify(current)};}};
const root = {};
const window = {location:{hash:initialHash,pathname:'/proxy/app',search:'?capture=fixture'},
  __tvWorkflowRequest:7, tvActiveMainTab:()=>activeTab,
  tvSetGradioText:(selector,text)=>messages.push(JSON.parse(text)),
  tvRestoreWorkflowLocation:()=>{restored++;restoredFirstEpoch=window.__wfFirstEpoch;},
  tvRecordWorkflowLocation:(kind,value,opts)=>recorded.push({kind,value,opts}),
  tvFocusWorkflowCard:(card,opts)=>focused.push({position:card.dataset.stepPosition,opts})};
const document = {addEventListener(){},dispatchEvent:event=>dispatched.push(event),
  getElementById:()=>root,
  querySelector:selector=>selector.includes('data-wf-navigation')?node:selector.startsWith('.wf-card[data-step-position=')?
    cards.find(card=>selector.includes('"'+card.dataset.stepPosition+'"')):null,
  querySelectorAll:()=>cards};
const history = {state:{tvTab:'Workflow'},replaceState(state,unused,url){this.state=state;window.location.hash='';}};
class MutationObserver {constructor(callback){observer=callback;}observe(){}}
class CustomEvent {constructor(type,options){this.type=type;this.detail=options.detail;}}
function setTimeout(){}
"""


def _run_selection_bridge(initial_hash, scenario):
    source = workflow_tab.WORKFLOW_JS.split("/* Server-owned selection:", 1)[1]
    source = source[source.index("window.__wfPendingNavigation"):]
    script = f"const initialHash = {json.dumps(initial_hash)};\n" + _SELECTION_BRIDGE + source + scenario
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped selection bridge")
def test_shipped_bridge_retains_initial_hash_then_rejects_stale_capture_and_late_history():
    _run_selection_bridge("#position-2104", r"""
assert.equal(restored,0);assert.equal(window.location.hash,'#position-2104');
current={...current,epoch:'alpha',total_steps:2105,selected_position:1,location_kind:'index',location_value:1};observer();
assert.equal(restored,1);assert.equal(recorded.length,0);
assert.equal(window.tvNavigateWorkflow('position',2104,{generation:7}),true);
assert.equal(messages.at(-1).value,2104);assert.equal(messages.at(-1).epoch,'alpha');
current={...current,request_id:1,action:'navigate',selected_position:2104,location_value:2104};observer();
assert.equal(recorded.length,1);assert.equal(recorded[0].opts.epoch,'alpha');
assert.equal(focused[0].position,'2104');assert.equal(focused[0].opts.select,false);
window.tvNavigateWorkflow('position',0,{generation:7});window.__tvWorkflowRequest=8;activeTab='Overview';
current={...current,request_id:2,selected_position:0,location_value:0};observer();
assert.equal(recorded.length,1);assert.equal(focused.length,1);
activeTab='Workflow';current={...current,epoch:'beta',request_id:0,total_steps:4,selected_position:1,location_value:1,action:'load'};observer();
assert.equal(window.location.hash,'');assert.equal(restored,1);
assert.equal(window.__wfNavigation.epoch,'beta');
const beforeFilter=activated;current={...current,render_revision:1,action:'filter'};observer();
assert.ok(activated>beforeFilter);assert.equal(recorded.length,1);
current={...current,epoch:'alpha',request_id:3,selected_position:2104};observer();
assert.equal(window.__wfNavigation.epoch,'beta');
for(let i=0;i<100;i++) window.tvNavigateWorkflow('position',1);
assert.ok(Object.keys(window.__wfPendingNavigation).length<=33);
assert.equal(window.tvNavigateWorkflow('position',true),false);
assert.equal(window.tvNavigateWorkflow('index',1.2),false);
assert.equal(window.tvNavigateWorkflow('url',1),false);
""")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped selection bridge")
@pytest.mark.parametrize("initial_hash", ["#position-3", ""], ids=["opened_by_a_jump", "opened_by_hand"])
def test_shipped_bridge_leaves_the_page_first_recording_to_the_load_record(initial_hash):
    # Recordings alpha and beta both loaded before Workflow first rendered, so the always-mounted load record
    # kept alpha. Workflow then renders on beta: a jump keeps the page's link hash, opening it by hand drops it.
    _run_selection_bridge(initial_hash, r"""
window.__wfFirstEpoch='alpha';
current={...current,epoch:'beta',total_steps:4,selected_position:1,location_kind:'index',location_value:1};observer();
assert.equal(window.__wfNavigation.epoch,'beta');
assert.equal(restored,initialHash?1:0);
if(initialHash) assert.equal(restoredFirstEpoch,'alpha');
assert.equal(window.__wfFirstEpoch,'alpha');
""")


class _ElementTree(HTMLParser):
    """Tags and attributes of rendered markup, for the Node DOM stand-in below."""

    _VOID = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr"})

    def __init__(self, markup):
        super().__init__(convert_charrefs=True)
        self.root = {"tag": "body", "attrs": {}, "children": []}
        self._open = [self.root]
        self.feed(markup)
        self.close()

    def handle_starttag(self, tag, attrs):
        node = {"tag": tag, "attrs": {name: value or "" for name, value in attrs}, "children": []}
        self._open[-1]["children"].append(node)
        if tag not in self._VOID:
            self._open.append(node)

    def handle_endtag(self, tag):
        for depth in range(len(self._open) - 1, 0, -1):
            if self._open[depth]["tag"] == tag:
                del self._open[depth:]
                return


# Elements built from _ElementTree with closest/querySelector over simple
# selectors (tag, #id, .class, [attr], [attr="value"], [attr^="prefix"], descendants, comma lists).
# Anything else throws, so a guard the stand-in cannot evaluate fails loudly.
_NODE_DOM = r"""
function compound(text) {
  const parsed = {tag: null, id: null, classes: [], attributes: []};
  const token = /([a-z][\w-]*)|#([\w-]+)|\.([\w-]+)|\[([\w-]+)(?:(\^?=)(?:"([^"]*)"|'([^']*)'))?\]/giy;
  let match;
  while (token.lastIndex < text.length && (match = token.exec(text))) {
    if (match[1]) parsed.tag = match[1].toLowerCase();
    else if (match[2]) parsed.id = match[2];
    else if (match[3]) parsed.classes.push(match[3]);
    else parsed.attributes.push([match[4], match[5], match[6] ?? match[7]]);
  }
  if (!text || token.lastIndex !== text.length) throw new Error('Unsupported selector: ' + text);
  return parsed;
}
function matchesCompound(element, part) {
  const classes = (element.getAttribute('class') || '').split(/\s+/);
  return (!part.tag || element.tag === part.tag) && (!part.id || element.getAttribute('id') === part.id)
    && part.classes.every(name => classes.includes(name))
    && part.attributes.every(([name, operator, value]) => {
      const actual = element.getAttribute(name);
      if (operator === '=') return actual === value;
      if (operator === '^=') return actual !== null && actual.startsWith(value);
      return actual !== null;
    });
}
function matchesSelector(element, selector) {
  return selector.split(',').some(alternative => {
    const parts = alternative.trim().split(/\s+/).map(compound);
    if (!matchesCompound(element, parts.at(-1))) return false;
    let ancestor = element.parentElement;
    for (let i = parts.length - 2; i >= 0; i--) {
      while (ancestor && !matchesCompound(ancestor, parts[i])) ancestor = ancestor.parentElement;
      if (!ancestor) return false;
      ancestor = ancestor.parentElement;
    }
    return true;
  });
}
class Element {
  constructor(node, parentElement = null) {
    this.tag = node.tag; this.attributes = {...node.attrs}; this.parentElement = parentElement;
    this.children = node.children.map(child => new Element(child, this));
  }
  get tagName() { return this.tag.toUpperCase(); }
  get dataset() {
    return Object.fromEntries(Object.entries(this.attributes).filter(([name]) => name.startsWith('data-'))
      .map(([name, value]) => [name.slice(5).replace(/-([a-z])/g, (_, letter) => letter.toUpperCase()), value]));
  }
  get classList() {
    const element = this;
    const names = () => (element.attributes.class || '').split(/\s+/).filter(Boolean);
    return {
      contains: name => names().includes(name),
      toggle(name, force) {
        const on = force ?? !names().includes(name);
        element.attributes.class = names().filter(other => other !== name).concat(on ? [name] : []).join(' ');
        return on;
      },
      add(name) { this.toggle(name, true); },
      remove(name) { this.toggle(name, false); },
    };
  }
  getAttribute(name) { return this.attributes[name] ?? null; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  matches(selector) { return matchesSelector(this, selector); }
  closest(selector) {
    for (let node = this; node; node = node.parentElement) if (node.matches(selector)) return node;
    return null;
  }
  querySelectorAll(selector) {
    return this.children.flatMap(child => (child.matches(selector) ? [child] : []).concat(child.querySelectorAll(selector)));
  }
  querySelector(selector) { return this.querySelectorAll(selector)[0] || null; }
  scrollIntoView() {}
}
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped selection bridge")
def test_spawn_chip_click_does_not_select_its_card(navigation_js):
    """The in-card "spawned by #N" chip opens the spawning step, not the sub-agent card around it."""
    run = tv.load(Path(__file__).parent / "fixtures/claude_current/session-current.jsonl")
    loaded = _load(run)
    tree = _ElementTree(f"<div id='wf-detail-store'>{loaded['detail_store']}</div>{loaded['workflow_html']}").root
    source = workflow_tab.WORKFLOW_JS.split("/* Server-owned selection:", 1)[1]
    source = source[source.index("window.__wfPendingNavigation"):]
    links = navigation_js.split("if (!window.__tvStepLinkHandler)", 1)[1].split("/* __TV_MAIN_TAB_KEYS_BEGIN__ */", 1)[0]
    links = "if (!window.__tvStepLinkHandler)" + links
    script = r"""
const assert = require('node:assert/strict');
""" + _NODE_DOM + "const body = new Element(" + json.dumps(tree) + r""");
const clickListeners = [], messages = [];
const document = {
  addEventListener(type, listener) { if (type === 'click') clickListeners.push(listener); },
  dispatchEvent() {},
  getElementById: id => body.querySelector('#' + id),
  querySelector: selector => body.querySelector(selector),
  querySelectorAll: selector => body.querySelectorAll(selector),
};
const history = {state: null, pushState() {}, replaceState() {}};
const window = {location: {hash: '', pathname: '/', search: ''}, tvActiveMainTab: () => 'Workflow',
  tvSetGradioText: (selector, text) => messages.push(JSON.parse(text)),
  // For an open Workflow, the dashboard link request reaches the mounted bridge.
  tvRequestWorkflowNavigation: (kind, value, options) => window.tvNavigateWorkflow(kind, value, options)};
class MutationObserver { observe() {} }
class CustomEvent { constructor(type, options) { this.type = type; this.detail = options.detail; } }
function setTimeout() {}
""" + source + links + r"""
function click(target) {
  // Target and bubble phases: inline handlers from the target up, then document listeners.
  const event = {target, detail: 1, stopped: false, stopPropagation() { this.stopped = true; }, preventDefault() {}};
  for (let node = target; node && !event.stopped; node = node.parentElement) {
    const handler = node.getAttribute('onclick');
    if (handler) new Function('event', handler).call(node, event);
  }
  if (!event.stopped) clickListeners.forEach(listener => listener(event));
}
const sent = () => messages.splice(0).map(message => [message.kind, message.value]);
const card = body.querySelector('.wf-card[data-step-position="2"]');
const chip = card.querySelector('.insight-step-link');
assert.equal(chip.getAttribute('href'), '#tv-position-1');
click(chip);
assert.deepEqual(sent(), [['position', 1]]);
click(card.querySelector('.wf-preview'));
assert.deepEqual(sent(), [['position', 2]]);
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_expanded_page_is_bounded_and_marks_shortened_content():
    run = make_run(4)
    run.steps[1]["parts"] = [{"type": "text", "text": "A" * 100_000}]
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=1, expanded=True)
    assert "Displayed content is shortened" in page["workflow_html"]
    assert "A" * 3000 not in page["workflow_html"]
    assert len(run.steps[1]["parts"][0]["text"]) == 100_000


@pytest.mark.parametrize("field", ["role", "tokens", "has_reasoning"])
def test_display_does_not_restore_unbounded_essential_source_containers(field):
    payload = make_run(2).to_dict()
    row = payload["steps"][1]
    if field == "role":
        row["role"] = "z" * 500_000
    elif field == "tokens":
        row["tokens"]["extension"] = "z" * 500_000
    else:
        row["has_reasoning"] = {"extension": "z" * 500_000}
    run = tv.Trajectory.from_dict(payload)
    projected, shortened = bounded_display_step(run._analysis.steps[1], budget=2_000)
    assert shortened and len(json.dumps(projected)) < 10_000
    detail = build_workflow_page(run._analysis.steps, epoch="bounded", filter_csv="Assistant,User,All", selected_position=1)["detail_html"]
    assert len(detail) < 100_000
    assert len(json.dumps(run.steps[1])) > 500_000


def test_large_body_cannot_drop_atif_availability_guards():
    run = make_run(2)
    row = run._analysis.steps[1]
    row["parts"] = [{"type": "text", "text": "x"} for _ in range(1000)]
    row["_atif"] = {"llm_call_count": 0, "is_copied_context": True}
    row["field_evidence"] = {"tokens.total": {"status": "unavailable", "basis": "not_recorded", "source_refs": []}}
    projected, shortened = bounded_display_step(row, budget=2_000)
    from agent_trajviz.insight.telemetry_quality import field_observed
    assert shortened and projected["_atif"]["llm_call_count"] == 0
    assert projected["_atif"]["is_copied_context"] is True
    assert field_observed(projected, "tokens.total") is False


_FAILED_GREP = {"type": "tool_call", "tool_name": "Grep", "tool_id": "call_grep", "status": "error",
                "input": {"pattern": "needle"}, "output": "", "error": "No such file"}
# Recorded content that precedes a step's other values in the loader's key order: message text
# that spends the whole card budget, many small parts that spend the element allowance, and one
# large recorded value (OpenCode keeps each turn's file diffs, full contents included, in `summary`).
_LARGE_VALUES = {
    "long_text": {"parts": [{"type": "text", "text": "x" * 2_500}]},
    "many_parts": {"parts": [{"type": "text", "text": f"part {n}"} for n in range(900)]},
    "large_value": {"parts": [{"type": "text", "text": "B" * 1_500}], "summary": {"diffs": [
        {"file": f"src/f{n}.py", "before": "b" * 5_000, "after": "a" * 5_000} for n in range(300)]}},
}


def _card_after(large, *, failed_grep=False, expanded=False, **facts):
    """Card markup of a step that records *facts* after one of the large values above."""
    row = {"index": 1, "role": "assistant", **copy.deepcopy(_LARGE_VALUES[large]),
           "text_preview": "Short recorded preview", **facts, "tokens": {"total": 10}, "session_id": "main"}
    if failed_grep:
        call = copy.deepcopy(_FAILED_GREP)
        row["parts"].append(call)
        row["tool_calls"] = [call]
    run = tv.Trajectory.from_steps([
        {"index": 0, "role": "user", "parts": [{"type": "text", "text": "hi"}], "tokens": {"total": 1}, "session_id": "main"},
        row,
    ], format="opencode")
    page = build_workflow_page(run._analysis.steps, epoch="facts", filter_csv="Assistant,User,All",
                               selected_position=1, expanded=expanded)
    return page["workflow_html"].split('data-step-position="1"', 1)[1]


def test_card_preview_and_final_survive_long_message_body():
    card = _card_after("long_text", finish="stop")
    assert "<div class='wf-preview'>Short recorded preview</div>" in card
    assert "var(--wf-border-final)" in card and ">Final</span>" in card


@pytest.mark.parametrize("large", sorted(_LARGE_VALUES))
def test_card_facts_survive_large_recorded_values(large):
    card = _card_after(large, finish="stop", is_sub_agent=True,
                       _otel={"kind": "model_request", "success": False, "error_class": "RateLimitError"})
    assert "<div class='wf-preview'>Short recorded preview</div>" in card
    assert ">Final</span>" in card and ">sub-agent</span>" in card
    assert "class='wf-model-error'" in card and "Model request failed:" in card and "RateLimitError</div>" in card
    failed = _card_after(large, failed_grep=True)
    assert ">System Error</span>" in failed and "var(--wf-border-system-error)" in failed


def test_large_recorded_value_cannot_crowd_out_the_message_body():
    # The recorded values other than the message parts have an allowance of their own.
    assert "B" * 1_500 in _card_after("large_value", expanded=True)


def test_card_error_kind_counts_calls_past_the_header_cap():
    # The only failure is the 301st call, past both the element allowance and the copied call headers.
    calls = [{"type": "tool_call", "tool_name": "Read", "tool_id": f"read_{n}", "status": "completed",
              "input": {"file_path": f"src/f{n}.py"}, "output": "ok"} for n in range(300)]
    calls.append(copy.deepcopy(_FAILED_GREP))
    run = tv.Trajectory.from_steps([{"index": 0, "role": "assistant", "parts": calls, "tool_calls": calls,
                                     "tokens": {"total": 1}, "session_id": "main"}], format="opencode")
    page = build_workflow_page(run._analysis.steps, epoch="calls", filter_csv="Assistant,User,All", selected_position=0)
    assert ">System Error</span>" in page["workflow_html"]
    projected, _ = bounded_display_step(run._analysis.steps[0], budget=2_000)
    assert len(projected["tool_calls"]) < 300


@pytest.mark.parametrize("fixture", [
    "native_claude_code/astropy__astropy-13033.jsonl", "native_claude_code/django__django-11477.jsonl",
    "claude_current/session-current.jsonl", "codex_current/root.jsonl", "otlp_claude_2_1_310", "dsh_native_v4/root",
])
def test_bounded_cards_classify_recorded_rows_like_the_filters(fixture):
    from agent_trajviz.insight.chart_data import step_category, workflow_step_filters
    from agent_trajviz.insight.rendering import _model_error_text
    from agent_trajviz.insight.workflow_role import workflow_role

    steps = tv.load(Path(__file__).parent / "fixtures" / fixture)._analysis.steps
    page = build_workflow_page(steps, epoch="fixture", filter_csv="Assistant,User,All", selected_position=0)
    assert "<div class='wf-preview'>…</div>" not in page["workflow_html"]
    for row in steps:
        card, _ = bounded_display_step(row, budget=2_000)
        assert (step_category(card), workflow_role(card), workflow_step_filters(card)) == (
            step_category(row), workflow_role(row), workflow_step_filters(row))
        assert (bool(card.get("is_sub_agent")), _model_error_text(card)) == (
            bool(row.get("is_sub_agent")), _model_error_text(row))
        preview = row["text_preview"]
        assert card["text_preview"] == (preview if len(preview) <= 2_000 else preview[:2_000] + "…")


@pytest.mark.parametrize("budget", [2_000, 32_000])
def test_short_values_stay_whole_within_a_fixed_projection_size(budget):
    # Short strings are never elided, but the element allowances still cap how many are copied.
    run = make_run(2)
    row = run._analysis.steps[1]
    row["parts"] = [{"type": "text", "text": "z", "metadata": {"lines": ["z" * 200] * 5_000}}]
    row["summary"] = ["y" * 200] * 5_000
    projected, shortened = bounded_display_step(row, budget=budget)
    assert shortened and len(json.dumps(projected)) < 400_000
    assert projected["parts"][0]["metadata"]["lines"][-1] == "z" * 200
