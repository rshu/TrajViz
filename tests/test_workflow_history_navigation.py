"""Execute the dashboard's shipped navigation JS against browser history semantics."""

from __future__ import annotations

import html
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import patch

import pytest

_FIXTURE = Path(__file__).parent / "fixtures" / "icode_minimal.json"


@pytest.fixture(scope="module")
def dashboard():
    from agent_trajviz.insight import insight

    with patch.object(insight, "load_env_files"):
        app = insight.build_ui()
    try:
        yield app
    finally:
        app.close()


@pytest.fixture(scope="module")
def navigation_js(dashboard):
    scripts = [fn.js for fn in dashboard.fns.values() if fn.js and "window.tvGotoWorkflowStep = function" in fn.js]
    assert len(scripts) == 1
    source = scripts[0]
    return source[source.index("window.tvMainTabButtons = function") : source.index("/* Test contract")]


_BROWSER = r"""
const assert = require('node:assert/strict');
let activeTab = 'Patterns';
let entries = [];
let position = 0;
let selected = [];
const captureClicks = [];
const popstates = [];
const window = {
  location: new URL('https://fixture.invalid/proxy/dashboard?capture=public'),
  addEventListener: (name, callback) => { if (name === 'popstate') popstates.push(callback); },
  tvNavigateWorkflow(kind, value, options) {
    assert.equal(activeTab, 'Workflow');
    if (kind === 'index' && value === 99) return;
    selected.push(value);
    window.tvRecordWorkflowLocation(kind, value, options);
  }
};
const wrapper = {querySelectorAll: selector => {
  assert.ok(selector.includes('.overflow-dropdown button'));
  return tabs.concat(measurement, nestedTab);
}};
const mainTabsRoot = {querySelector: selector => {
  assert.equal(selector, ':scope > .tab-wrapper');
  return wrapper;
}};
const tabs = ['Overview', 'Patterns', 'Comparison', 'Workflow'].map(label => ({
  textContent: label,
  overflow: false,
  getAttribute(name) { return name === 'aria-selected' && !this.overflow ? String(activeTab === label) : null; },
  classList: {contains: name => name === 'selected' && activeTab === label},
  closest(selector) {
    if (selector === '.tab-wrapper') return wrapper;
    if (selector === '[aria-hidden="true"]') return null;
    return this;
  },
  click() {
    // Browser capture listeners run BEFORE Gradio changes aria-selected.
    captureClicks.forEach(callback => callback({target: this}));
    if (this.fail) throw new Error('fixture tab click failed');
    activeTab = label;
  }
}));
const measurement = {
  textContent: 'Workflow', classList: {contains: () => true},
  getAttribute: () => 'true',
  closest: selector => selector === '[aria-hidden="true"]' ? {} : wrapper,
  click() { throw new Error('measurement clone clicked'); }
};
const nestedTab = {
  textContent: 'Workflow', classList: {contains: () => true},
  getAttribute: () => 'true',
  closest(selector) { return selector === 'button' ? this : {}; },
  click() { captureClicks.forEach(callback => callback({target: this})); }
};
const document = {
  querySelectorAll: () => [],
  querySelector: () => null,
  getElementById: id => {
    if (id === 'main-tabs') return mainTabsRoot;
    // Workflow cards mount only after the real Gradio tab changes.
    if (activeTab !== 'Workflow') return null;
    return {index: Number(id.replace('wf-card-', '')),
      classList: {add() {}, remove() {}}, scrollIntoView() {}};
  },
  addEventListener: (name, callback, capture) => {
    if (name === 'click') {
      assert.equal(capture, true);
      captureClicks.push(callback);
    }
  }
};
const history = {
  get state() { return entries[position].state; },
  pushState(state, unused, url) {
    entries = entries.slice(0, position + 1);
    entries.push({state, url: new URL(url, window.location).href});
    position += 1;
    window.location = new URL(entries[position].url);
  },
  replaceState(state, unused, url) {
    entries[position] = {state, url: new URL(url, window.location).href};
    window.location = new URL(entries[position].url);
  },
  go(delta) {
    position += delta;
    assert.ok(position >= 0 && position < entries.length);
    window.location = new URL(entries[position].url);
    popstates.forEach(callback => callback({state: this.state}));
  }
};
function reset(tab, hash = '', state = null) {
  activeTab = tab;
  window.location = new URL('https://fixture.invalid/proxy/dashboard?capture=public' + hash);
  entries = [{state, url: window.location.href}];
  position = 0;
  selected = [];
}
function setTimeout(callback) { callback(); return 1; }
function clearTimeout() {}
reset('Patterns');
"""

_SCENARIOS = {
    "pattern_back_forward": r"""
window.tvGotoWorkflowStep(2);
assert.equal(activeTab, 'Workflow');
assert.equal(history.state.tvTab, 'Workflow');
assert.deepEqual(entries.slice(-2).map(entry => entry.state.tvTab), ['Patterns', 'Workflow']);
assert.equal(new URL(entries[position - 1].url).hash, '');
const length = entries.length;
history.go(-1);
assert.equal(activeTab, 'Patterns');
assert.equal(window.location.hash, '');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(window.location.hash, '#step-2');
assert.equal(entries.length, length);
assert.equal(selected.at(-1), 2);
assert.equal(window.location.pathname, '/proxy/dashboard');
assert.equal(window.location.search, '?capture=public');
""",
    "stale_step_hash_is_not_a_non_workflow_return_point": r"""
reset('Comparison', '#step-19', {tvTab: 'Workflow'});
window.tvGotoWorkflowStep(5);
assert.equal(new URL(entries[position - 1].url).hash, '');
assert.equal(entries[position - 1].state.tvTab, 'Comparison');
history.go(-1);
assert.equal(activeTab, 'Comparison');
assert.equal(window.location.hash, '');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(window.location.hash, '#step-5');
""",
    "step_navigation_and_repeat_do_not_insert_extra_history": r"""
reset('Workflow', '#step-2', {tvTab: 'Workflow'});
window.tvGotoWorkflowStep(7);
assert.equal(entries.length, 2);
window.tvGotoWorkflowStep(7);
assert.equal(entries.length, 2);
history.go(-1);
assert.equal(window.location.hash, '#step-2');
assert.equal(selected.at(-1), 2);
history.go(1);
assert.equal(window.location.hash, '#step-7');
assert.equal(selected.at(-1), 7);
""",
    "manual_workflow_click_keeps_return_and_restore_never_pushes": r"""
reset('Overview', '#step-8', {tvTab: 'Workflow'});
tabs.find(tab => tab.textContent === 'Workflow').click();
assert.equal(activeTab, 'Workflow');
assert.equal(history.state.tvTab, 'Overview');
assert.equal(window.location.hash, '');
// Workflow card selection normally records the selected step after mounting.
history.pushState({tvTab: 'Workflow'}, '', window.tvWorkflowStepUrl(0));
const length = entries.length;
history.go(-1);
assert.equal(activeTab, 'Overview');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(entries.length, length);
activeTab = 'Patterns';
window.tvGotoWorkflowStep(0, {restore: true});
assert.equal(activeTab, 'Workflow');
assert.equal(entries.length, length);
assert.equal(history.state.tvTab, 'Workflow');
""",
    "mobile_overflow_jump_and_history_use_real_main_tab": r"""
const workflow = tabs.find(tab => tab.textContent === 'Workflow');
workflow.overflow = true;
const comparison = tabs.find(tab => tab.textContent === 'Comparison');
comparison.overflow = true;
assert.deepEqual(window.tvMainTabButtons(), tabs);
window.tvGotoWorkflowStep(7);
assert.equal(activeTab, 'Workflow');
assert.equal(window.tvActiveMainTab(), 'Workflow');
assert.equal(selected.at(-1), 7);
const length = entries.length;
history.go(-1);
assert.equal(activeTab, 'Patterns');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(selected.at(-1), 7);
assert.equal(entries.length, length);
reset('Comparison');
workflow.click();
assert.equal(history.state.tvTab, 'Comparison');
history.pushState({tvTab: 'Workflow'}, '', window.tvWorkflowStepUrl(3));
history.go(-1);
assert.equal(activeTab, 'Comparison');
assert.equal(window.tvActiveMainTab(), 'Comparison');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(selected.at(-1), 3);
""",
    "nested_tabs_do_not_change_main_history": r"""
nestedTab.click();
assert.equal(entries.length, 1);
assert.equal(history.state, null);
assert.equal(activeTab, 'Patterns');
""",
    "exact_positions_restore_without_guessing_duplicate_legacy_indexes": r"""
window.tvRequestWorkflowNavigation('position', 2104);
assert.equal(window.location.hash, '#position-2104');
assert.equal(selected.at(-1), 2104);
const length = entries.length;
window.tvGotoWorkflowStep(99);
assert.equal(entries.length, length);
assert.equal(window.location.hash, '#position-2104');
history.go(-1);
assert.equal(activeTab, 'Patterns');
history.go(1);
assert.equal(activeTab, 'Workflow');
assert.equal(selected.at(-1), 2104);
assert.equal(entries.length, length);
""",
    "history_selection_from_replaced_recording_does_not_resolve": r"""
window.__wfNavigation = {epoch: 'first-recording'};
window.tvRequestWorkflowNavigation('position', 12);
assert.equal(history.state.tvWorkflowEpoch, 'first-recording');
history.go(-1);
window.__wfNavigation = {epoch: 'replacement'};
selected = [];
history.go(1);
assert.equal(window.location.hash, '');
assert.deepEqual(selected, []);
""",
    "source_link_waits_for_workflow_mount_and_current_epoch": r"""
reset('Overview');
window.__wfNavigation = {epoch: 'unmounted-previous-recording'};
let retries = 0;
setTimeout = function(callback) {
  retries += 1;
  window.__wfNavigation = {epoch: 'current-recording'};
  callback();
};
const navigate = window.tvNavigateWorkflow;
let bridgeAttempts = 0;
window.tvNavigateWorkflow = function(kind, value, options) {
  if (++bridgeAttempts === 1) return false;
  return navigate(kind, value, options);
};
window.tvRequestWorkflowNavigation('position', 2104, {sourceEpoch: 'current-recording'});
assert.equal(activeTab, 'Workflow');
assert.equal(retries, 2);
assert.deepEqual(selected, [2104]);
assert.equal(history.state.tvWorkflowEpoch, 'current-recording');
""",
    "retired_source_link_does_not_navigate": r"""
reset('Overview');
window.__wfNavigation = {epoch: 'current-recording'};
window.__wfRetiredEpochs = ['replaced-recording'];
window.tvRequestWorkflowNavigation('position', 4, {sourceEpoch: 'replaced-recording'});
assert.equal(activeTab, 'Overview');
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""",
    "programmatic_suppression_resets_when_click_throws": r"""
const workflow = tabs.find(tab => tab.textContent === 'Workflow');
workflow.fail = true;
assert.throws(() => window.tvGotoWorkflowStep(4), /fixture tab click failed/);
assert.equal(window.__tvProgrammaticWorkflowTab, undefined);
workflow.fail = false;
reset('Comparison');
workflow.click();
assert.equal(history.state.tvTab, 'Comparison');
assert.equal(activeTab, 'Workflow');
""",
    "deep_link_restore_is_scoped_to_first_recording": r"""
// Opened from a #position-50 link. A popstate before any recording loads leaves the link unclaimed.
window.__wfNavigation = {epoch: 'empty', total_steps: 0};
window.tvRestoreWorkflowLocation();
// Recording A loads and restores the link, as applyWorkflowNavigation does on the first load.
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
selected = [];
assert.equal(window.tvRestoreWorkflowLocation(), true);
assert.deepEqual(selected, [50]);
window.tvRequestWorkflowNavigation('position', 7);
history.go(-1);
assert.equal(window.location.hash, '#position-50');
assert.deepEqual(selected, [50, 7, 50]);
history.go(1);
// Loading recording B drops the current entry's hash and epoch, as applyWorkflowNavigation does.
const cleared = {...history.state};
delete cleared.tvWorkflowEpoch;
history.replaceState(cleared, '', window.location.pathname + window.location.search);
window.__wfNavigation = {epoch: 'B', total_steps: 100};
selected = [];
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""",
    "deep_link_opened_by_hand_is_scoped_to_first_recording": r"""
// Opened from a #position-50 link. Recording A loads while Overview shows, and opening Workflow by hand
// records an Overview return point without the hash, so the first load never restores the link.
tabs.find(tab => tab.textContent === 'Workflow').click();
assert.equal(history.state.tvTab, 'Overview');
assert.equal(window.location.hash, '');
// Workflow mounts on recording A, which the always-mounted load record keeps as the page's first.
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
window.tvRequestWorkflowNavigation('position', 7);
// Loading recording B drops the current entry's hash and epoch, as applyWorkflowNavigation does.
const cleared = {...history.state};
delete cleared.tvWorkflowEpoch;
history.replaceState(cleared, '', window.location.pathname + window.location.search);
window.__wfNavigation = {epoch: 'B', total_steps: 100};
selected = [];
history.go(-1);
assert.equal(activeTab, 'Overview');
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""",
    "typed_hash_belongs_to_the_recording_it_opens_in": r"""
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
// Typing a hash adds an entry without state and fires popstate.
history.pushState(null, '', '#position-9');
popstates.forEach(callback => callback({state: null}));
assert.deepEqual(selected, [9]);
assert.equal(history.state?.tvWorkflowEpoch, 'A');
window.tvRequestWorkflowNavigation('position', 7);
// Loading recording B drops the current entry's hash and epoch, as applyWorkflowNavigation does.
const cleared = {...history.state};
delete cleared.tvWorkflowEpoch;
history.replaceState(cleared, '', window.location.pathname + window.location.search);
window.__wfNavigation = {epoch: 'B', total_steps: 100};
selected = [];
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""",
    "deep_link_is_stale_when_workflow_first_opens_on_a_later_recording": r"""
// Opened from #position-50. Recordings A and B both load before Workflow first renders, and the
// always-mounted load record keeps A as the page's first recording.
window.__wfFirstEpoch = 'A';
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'B', total_steps: 100};
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""",
}

# Scenarios whose page opened at a Workflow link, so the history bootstrap sees it.
_OPENED_AT = {
    "deep_link_restore_is_scoped_to_first_recording": "#position-50",
    "deep_link_opened_by_hand_is_scoped_to_first_recording": "#position-50",
    "deep_link_is_stale_when_workflow_first_opens_on_a_later_recording": "#position-50",
}


def _opened_at(hash_):
    return f"reset('Overview', {json.dumps(hash_)});\n"


def _reloaded(kept_history):
    """A reload keeps the history entries but starts a new page, which loads recordings under new epochs."""
    return f"({{entries, position}} = {kept_history});\nwindow.location = new URL(entries[position].url);\nactiveTab = 'Overview';\n"


def _run_node(script):
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    return result.stdout.strip()


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to execute browser navigation behavior")
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_browser_history_navigation(navigation_js, scenario):
    opening = _opened_at(_OPENED_AT[scenario]) if scenario in _OPENED_AT else ""
    _run_node(_BROWSER + opening + navigation_js + _SCENARIOS[scenario])


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to execute browser navigation behavior")
def test_deep_link_restores_again_after_reload(navigation_js):
    # Opened from #position-50: recording A loads, Workflow is opened by hand, and Back restores the link.
    kept_history = _run_node(_BROWSER + _opened_at("#position-50") + navigation_js + r"""
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
history.go(-1);
assert.deepEqual(selected, [50]);
console.log(JSON.stringify({entries, position}));
""")
    # Reloaded at the link itself: the new page opens at it, so the same file loaded under a new epoch owns it.
    _run_node(_BROWSER + _reloaded(kept_history) + navigation_js + r"""
assert.equal(window.location.hash, '#position-50');
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'A reloaded', total_steps: 100};
window.__wfFirstEpoch = 'A reloaded';
history.go(-1);
assert.deepEqual(selected, [50]);
assert.equal(window.location.hash, '#position-50');
""")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to execute browser navigation behavior")
def test_deep_link_is_stale_in_a_page_reloaded_on_a_later_entry(navigation_js):
    # Opened from #position-50: recording A loads, Workflow is opened by hand, Back restores the link in A,
    # and card 4 is selected, so the page is reloaded on card 4's entry rather than on the link.
    kept_history = _run_node(_BROWSER + _opened_at("#position-50") + navigation_js + r"""
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
history.go(-1);
assert.deepEqual(selected, [50]);
window.tvRequestWorkflowNavigation('position', 4);
assert.equal(window.location.hash, '#position-4');
console.log(JSON.stringify({entries, position}));
""")
    # The reloaded page did not open at the link, so its first recording B must not claim it.
    _run_node(_BROWSER + _reloaded(kept_history) + navigation_js + r"""
assert.equal(window.location.hash, '#position-4');
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'B', total_steps: 100};
window.__wfFirstEpoch = 'B';
history.go(-1);
assert.deepEqual(selected, []);
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""")


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to execute browser navigation behavior")
def test_deep_link_is_stale_in_a_page_reloaded_on_its_return_point(navigation_js):
    # Opened from #position-50: Workflow is opened by hand and recording A loads, but the link is never
    # restored, and the page is reloaded on the Overview return point that opening Workflow recorded.
    kept_history = _run_node(_BROWSER + _opened_at("#position-50") + navigation_js + r"""
tabs.find(tab => tab.textContent === 'Workflow').click();
window.__wfNavigation = {epoch: 'A', total_steps: 100};
window.__wfFirstEpoch = 'A';
assert.equal(history.state.tvTab, 'Overview');
console.log(JSON.stringify({entries, position}));
""")
    _run_node(_BROWSER + _reloaded(kept_history) + navigation_js + r"""
assert.equal(window.location.hash, '');
window.__wfNavigation = {epoch: 'C', total_steps: 100};
window.__wfFirstEpoch = 'C';
history.go(-1);
assert.deepEqual(selected, []);
assert.equal(window.location.hash, '');
""")


# Runs a load record's js_on_load against its rendered markup. Gradio renders each value into `element`
# and keeps one MutationObserver callback per observer, so `render` stands in for a value update.
_LOAD_RECORD = r"""
const assert = require('node:assert/strict');
const vm = require('node:vm');
const observers = [];
class MutationObserver {
  constructor(callback) { this.callback = callback; this.active = false; observers.push(this); }
  observe() { this.active = true; }
  disconnect() { this.active = false; }
}
const camel = name => name.replace(/-(\w)/g, (unused, letter) => letter.toUpperCase());
let markup = initial;
const element = {querySelector(selector) {
  const wanted = /^\[data-([\w-]+)\]$/.exec(selector);
  assert.ok(wanted, 'unsupported selector ' + selector);
  for (const [, attributes] of markup.matchAll(/<\w+([^>]*)>/g)) {
    const dataset = Object.fromEntries(Array.from(attributes.matchAll(/\bdata-([\w-]+)=(['"])(.*?)\2/g),
      ([, name, , value]) => [camel(name), value]));
    if (camel(wanted[1]) in dataset) return {dataset};
  }
  return null;
}};
const window = {};
function render(value) {
  markup = value;
  observers.filter(observer => observer.active).forEach(observer => observer.callback([]));
}
vm.runInNewContext('(function (element) {' + source + '\n})(element)', {element, window, MutationObserver});
"""


def _paths(node, target, ancestors=()):
    current = (*ancestors, node.get("id"))
    if node.get("id") == target:
        yield current
    for child in node.get("children", []):
        yield from _paths(child, target, current)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to execute browser navigation behavior")
@pytest.mark.skipif(not _FIXTURE.is_file(), reason="vendored fixture trajectory not present")
def test_loads_reach_an_always_mounted_record_of_the_pages_first_recording(dashboard):
    # Workflow content renders lazily, so loads made before the tab first opens never reach its script.
    # The page's first loaded recording, which owns the page's opening link, must be kept outside the tab.
    load = next(fn.fn for fn in dashboard.fns.values() if getattr(fn.fn, "__name__", "") == "_do_load")
    layout = dashboard.get_config_file()["layout"]
    main_tabs = next(block for block in dashboard.blocks.values() if getattr(block, "elem_id", None) == "main-tabs")

    def text(value):
        return str(value.get("value", "") if isinstance(value, dict) else value or "")

    def mounted_outside_main_tabs(component):
        paths = list(_paths(layout, component._id))
        return bool(paths) and all(main_tabs._id not in path for path in paths)

    def loaded(path):
        outputs = load(path, False, "", None)
        store = next(text(value) for component, value in outputs.items()
                     if getattr(component, "elem_id", None) == "wf-detail-store")
        meta = json.loads(html.unescape(store.split("data-wf-navigation='", 1)[1].split("'", 1)[0]))
        return meta["epoch"], outputs

    first_epoch, first = loaded(str(_FIXTURE))
    second_epoch, second = loaded(str(_FIXTURE))
    _, cleared = loaded("")
    assert first_epoch != second_epoch
    records = [component for component, value in first.items()
               if first_epoch in text(value) and mounted_outside_main_tabs(component)]
    assert len(records) == 1, "no always-mounted element learns which recording a load shows"
    record = records[0]
    assert record.visible is not False
    _run_node(
        f"const source = {json.dumps(record.js_on_load)};\nconst initial = {json.dumps(text(record.value))};\n"
        + _LOAD_RECORD
        + f"""
assert.equal(window.__wfFirstEpoch, undefined);
render({json.dumps(text(cleared[record]))});
assert.equal(window.__wfFirstEpoch, undefined);
render({json.dumps(text(first[record]))});
assert.equal(window.__wfFirstEpoch, {json.dumps(first_epoch)});
render({json.dumps(text(second[record]))});
assert.equal(window.__wfFirstEpoch, {json.dumps(first_epoch)});
"""
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required for dashboard keyboard behavior")
def test_primary_tab_arrow_keys_and_overflow_focus_return():
    import inspect

    from agent_trajviz.insight import insight

    source = inspect.getsource(insight.build_ui)
    keys = source.split("/* __TV_MAIN_TAB_KEYS_BEGIN__ */", 1)[1].split("/* __TV_MAIN_TAB_KEYS_END__ */", 1)[0]
    fixture = r"""
const assert = require('node:assert/strict');
const events = {}, frames = [];
const document = {body: {}, documentElement: {}, activeElement: null, querySelector: () => tabBar};
function button(role, active = false) {
    const attrs = {role, 'aria-selected': String(active)};
    return {attrs, visible: true, tabIndex: 0,
        getAttribute: (name) => attrs[name], setAttribute: (name, value) => attrs[name] = value,
        getClientRects() { return this.visible ? [{}] : []; },
        closest(selector) { return selector === 'button' || this.option && selector === '.overflow-dropdown button' ? this : null; },
        focus() { document.activeElement = this; events.focusin(); }};
}
const first = button('tab', true), second = button('tab'), disabled = button('tab'), third = button('tab');
disabled.disabled = true;
const trigger = button(null), option = button(null);
option.option = true;
const popup = {visible: false, contains: (node) => node === option,
    getClientRects() { return this.visible ? [{}] : []; }};
const menu = {querySelector: (selector) => selector === ':scope > button' ? trigger : popup};
const tabBar = {querySelector: () => menu, addEventListener: (name, callback) => events[name] = callback};
let synchronize;
class MutationObserver { constructor(callback) { synchronize = callback; } observe() {} }
function requestAnimationFrame(callback) { frames.push(callback); }
trigger.click = () => { popup.visible = !popup.visible; synchronize(); };
const window = {tvMainTabButtons: () => [first, second, disabled, third, option]};
function key(target, key, extra = {}) {
    let prevented = false;
    events.keydown({target, key, preventDefault: () => prevented = true, stopPropagation() {}, ...extra});
    return prevented;
}
"""
    assertions = r"""
assert.deepEqual([first.tabIndex, second.tabIndex, third.tabIndex], [0, -1, -1]);
assert.equal(trigger.attrs['aria-controls'], popup.id);
assert.equal(trigger.attrs['aria-expanded'], 'false');
first.focus();
assert.ok(key(first, 'ArrowRight'));
assert.equal(document.activeElement, second);
assert.equal(first.attrs['aria-selected'], 'true');
assert.ok(key(second, 'ArrowRight'));
assert.equal(document.activeElement, third);
assert.ok(key(third, 'ArrowRight'));
assert.equal(document.activeElement, first);
assert.ok(key(first, 'End'));
assert.equal(document.activeElement, third);
assert.ok(key(third, 'Home'));
assert.equal(document.activeElement, first);
assert.equal(key(first, 'ArrowRight', {altKey: true}), false);
trigger.click();
assert.equal(trigger.attrs['aria-expanded'], 'true');
option.focus();
assert.ok(key(option, 'Escape'));
assert.equal(trigger.attrs['aria-expanded'], 'false');
assert.equal(document.activeElement, trigger);
trigger.click();
option.focus();
events.click({target: option, detail: 0});
trigger.click();
document.activeElement = document.body;
frames.shift()();
assert.equal(document.activeElement, trigger);
option.focus();
events.click({target: option, detail: 0});
second.focus();
frames.shift()();
assert.equal(document.activeElement, second);
"""
    result = subprocess.run(["node", "-e", fixture + keys + assertions], capture_output=True,
                            text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
