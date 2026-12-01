"""Execute the shipped playback controller with explicit transport and timers.

The fixture supplies the existing navigation bridge's defer/sequence contract.
It does not simulate Gradio's DOM application or certify network ordering;
served/browser checks cover those integration boundaries separately.
"""
from __future__ import annotations

import shutil
import subprocess

import pytest

from agent_trajviz.insight.ui.playback_panel import PLAYBACK_JS


_DOM = r"""
const assert = require('node:assert/strict');
const timers = new Map(), requests = [], attempts = [];
let timerId = 0, activeTab = 'Workflow', sendEnabled = true;
class Target {
  constructor() { this.listeners = new Map(); this.dataset = {}; this.disabled = false;
    this.value = ''; this.max = '0'; this.textContent = ''; this.options = []; }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, []);
    this.listeners.get(type).push(callback);
  }
  emit(type, extra = {}) {
    const event = {type, target: this, defaultPrevented: false, stopped: false,
      preventDefault() { this.defaultPrevented = true; },
      stopImmediatePropagation() { this.stopped = true; }, ...extra};
    for (const callback of this.listeners.get(type) || []) {
      callback(event); if (event.stopped) break;
    }
    return event;
  }
  click() { if (!this.disabled) this.emit('click'); }
  replaceChildren(...children) { this.options = children; }
  add(child) { this.options.push(child); }
  closest() { return null; }
}
class Option {
  constructor(text, value) { this.textContent = text; this.value = value; this.disabled = false; }
}
const ids = ['start', 'pause', 'seek', 'position', 'order', 'rate', 'status', 'timing',
  'chapter', 'previous-chapters', 'next-chapters'];
const controls = Object.fromEntries(ids.map(id => [id, new Target()]));
controls.rate.value = '1';
controls.order.options = [new Option('Source order', 'recorded'), new Option('Recorded timestamp order', 'timestamp')];
controls.chapter.options = [new Option('', '')];
const panel = new Target(); panel.open = true;
panel.querySelector = selector => controls[selector.replace('#wf-playback-', '')] || null;
const document = new Target(); document.hidden = false;
document.getElementById = id => id === 'wf-playback-controls' ? panel : null;
const window = new Target();
window.__wfNavigationSequence = 0;
window.__tvWorkflowRequest = 7;
window.tvTranslate = value => value;
window.tvActiveMainTab = () => activeTab;
function setTimeout(callback, delay) { const id = ++timerId; timers.set(id, {callback, delay}); return id; }
function clearTimeout(id) { timers.delete(id); }
function tick() {
  assert.ok(timers.size > 0, 'a timer must be scheduled');
  const [id, timer] = timers.entries().next().value;
  timers.delete(id); timer.callback();
}
function exhaustTimers(limit = 10) {
  let count = 0;
  while (timers.size && count++ < limit) tick();
  assert.ok(count < limit, 'timer backlog or automatic retry loop');
}
function frame(ordinal = 0, count = 4, extra = {}) {
  return {scope: {matching_steps: count}, cursor: {ordinal,
      next_ordinal: ordinal + 1 < count ? ordinal + 1 : null, at_end: ordinal === count - 1},
    order: {applied: 'recorded'}, coverage: {timestamp_order_available: false},
    chapters: [{number: 1, start_position: 0, start_ordinal: 0}],
    window: {offset: 0, limit: 100, has_more: false}, ...extra};
}
window.__wfNavigation = {epoch: 'alpha', request_id: 0, total_steps: 2105, error: false, playback: frame()};
window.tvNavigateWorkflow = (kind, value, opts = {}) => {
  if (window.tvPlaybackDeferManual?.(kind, value, opts)) return true;
  const row = {kind, value, opts, epoch: window.__wfNavigation.epoch,
    request_id: ++window.__wfNavigationSequence};
  attempts.push(row);
  if (!sendEnabled) return false;
  requests.push(row); return true;
};
function accept(request, ordinal, extra = {}) {
  const meta = {...window.__wfNavigation, epoch: request.epoch, request_id: request.request_id,
    error: false, playback: frame(ordinal), ...extra};
  window.__wfNavigation = meta;
  window.tvPlaybackAcceptNavigation(meta);
}
function settle(request, extra = {}) {
  window.tvPlaybackTransportSettled(JSON.stringify({epoch: request.epoch,
    request_id: request.request_id, ...extra}));
}
function load(epoch) {
  window.__wfNavigation = {epoch, request_id: 0, total_steps: 2105, error: false, playback: frame()};
  window.tvPlaybackAcceptNavigation(window.__wfNavigation);
}
function startPending() {
  controls.start.click(); assert.equal(controls.status.textContent, 'Playing');
  assert.equal(timers.size, 1); tick();
  assert.equal(timers.size, 0); return requests.at(-1);
}
"""


_CASES = {
    "remount_does_not_duplicate_browser_handlers_or_timers": r"""
bindPlayback();
controls.start.click(); assert.equal(timers.size, 1);
controls.pause.click(); assert.equal(timers.size, 0);
assert.equal(requests.length, 0);
""",
    "one_tick_is_in_flight_until_transport_settles": r"""
const first = startPending();
assert.equal(requests.length, 1);
assert.equal(first.kind, 'playback_seek'); assert.equal(first.value, 1);
assert.equal(first.opts.playbackControl, true); assert.equal(first.opts.playbackTick, true);
assert.equal(first.opts.replace, true); assert.equal(first.opts.focusTarget, undefined);
exhaustTimers(); assert.equal(requests.length, 1);
accept(first, 1); assert.equal(timers.size, 0);
assert.equal(controls.start.disabled, true);
settle(first); assert.equal(timers.size, 1);
tick(); assert.equal(requests.length, 2); assert.equal(requests.at(-1).value, 2);
""",
    "pause_before_tick_removes_timer_without_request": r"""
controls.start.click(); assert.equal(timers.size, 1);
controls.pause.click(); assert.equal(controls.status.textContent, 'Paused');
assert.equal(timers.size, 0); exhaustTimers(); assert.equal(requests.length, 0);
assert.equal(controls.start.disabled, false);
""",
    "pending_pause_waits_for_matching_acknowledgement_and_applied_frame": r"""
const first = startPending(); controls.pause.click();
assert.equal(controls.status.textContent, 'Pausing…');
assert.equal(controls.start.disabled, true); assert.equal(timers.size, 0);
settle(first, {request_id: first.request_id + 1});
settle(first, {epoch: 'other'});
assert.equal(controls.status.textContent, 'Pausing…');
accept(first, 1); assert.equal(controls.status.textContent, 'Pausing…');
assert.equal(controls.position.textContent, '2 / 4');
settle(first); assert.equal(controls.status.textContent, 'Paused');
assert.equal(controls.start.disabled, false); assert.equal(timers.size, 0);
exhaustTimers(); assert.equal(requests.length, 1);
""",
    "latest_manual_seek_is_released_once_only_after_drain": r"""
const first = startPending();
window.tvNavigateWorkflow('position', 99, {generation: 7});
window.tvNavigateWorkflow('position', 2104, {generation: 7});
assert.equal(requests.length, 1); assert.equal(controls.status.textContent, 'Pausing…');
accept(first, 1); assert.equal(requests.length, 1);
settle(first); assert.equal(requests.length, 2);
assert.equal(requests[1].kind, 'position'); assert.equal(requests[1].value, 2104);
assert.ok(requests[1].request_id > first.request_id);
assert.equal(requests[1].opts.playbackTick, undefined); assert.equal(timers.size, 0);
settle(first); assert.equal(requests.length, 2);
accept(requests[1], 3); exhaustTimers(); assert.equal(requests.length, 2);
""",
    "callback_failure_without_metadata_still_drains_and_stops": r"""
const first = startPending(); controls.pause.click();
// The navigation meta stays on request0, modeling a failed callback with no outputs.
assert.equal(window.__wfNavigation.request_id, 0);
settle(first); assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(timers.size, 0); assert.equal(controls.start.disabled, false);
exhaustTimers(); assert.equal(requests.length, 1);
""",
    "send_failure_stops_without_retry_timer": r"""
sendEnabled = false; controls.start.click(); tick();
assert.equal(attempts.length, 1); assert.equal(requests.length, 0);
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(timers.size, 0); exhaustTimers(); assert.equal(attempts.length, 1);
""",
    "old_epoch_ack_cannot_clear_new_pending_or_release_old_manual": r"""
const old = startPending();
window.tvNavigateWorkflow('position', 99, {generation: 7});
load('beta'); assert.equal(controls.status.textContent, 'Paused');
const current = startPending(); assert.equal(current.epoch, 'beta');
settle(old); assert.equal(controls.start.disabled, true);
assert.equal(timers.size, 0); assert.equal(requests.length, 2);
accept(current, 1); settle(current); assert.equal(timers.size, 1);
controls.pause.click(); assert.equal(timers.size, 0);
assert.equal(requests.filter(row => row.kind === 'position').length, 0);
""",
    "stale_manual_generation_is_not_released_after_drain": r"""
const first = startPending();
window.tvNavigateWorkflow('position', 2104, {generation: 7});
window.__tvWorkflowRequest = 8;
accept(first, 1); settle(first);
assert.equal(requests.length, 1, 'superseded manual intent must be discarded');
assert.equal(timers.size, 0);
""",
    "hidden_document_stops_timer_and_does_not_resume_on_return": r"""
controls.start.click(); document.hidden = true; document.emit('visibilitychange');
assert.equal(timers.size, 0); assert.equal(controls.status.textContent, 'Paused');
document.hidden = false; document.emit('visibilitychange');
exhaustTimers(); assert.equal(requests.length, 0);
""",
    "hidden_document_during_drain_discards_deferred_manual_seek": r"""
const first = startPending(); window.tvNavigateWorkflow('position', 2104, {generation: 7});
document.hidden = true; document.emit('visibilitychange');
accept(first, 1); settle(first);
assert.equal(requests.length, 1, 'hidden document must not release a deferred navigation');
assert.equal(timers.size, 0);
document.hidden = false; document.emit('visibilitychange');
exhaustTimers(); assert.equal(requests.length, 1);
""",
    "tab_departure_during_drain_discards_deferred_manual_seek": r"""
const first = startPending(); window.tvNavigateWorkflow('position', 2104, {generation: 7});
activeTab = 'Overview';
const tab = new Target(); tab.closest = selector => selector.includes('[role=tab]') ? tab : null;
document.emit('click', {target: tab});
accept(first, 1); settle(first);
assert.equal(requests.length, 1, 'leaving Workflow must discard deferred navigation');
assert.equal(timers.size, 0);
activeTab = 'Workflow'; exhaustTimers(); assert.equal(requests.length, 1);
""",
    "source_replacement_click_waits_for_current_tick_drain": r"""
const first = startPending(); let loads = 0;
const source = new Target(); source.isConnected = true;
source.matches = selector => selector === 'button';
source.closest = selector => selector.includes('#tv-load-btn') ? source : null;
source.addEventListener('click', () => { loads++; load('beta'); });
const event = document.emit('click', {target: source});
assert.equal(event.defaultPrevented, true); assert.equal(event.stopped, true);
assert.equal(loads, 0); assert.equal(controls.status.textContent, 'Pausing…');
accept(first, 1); assert.equal(loads, 0);
settle(first); assert.equal(loads, 1); assert.equal(window.__wfNavigation.epoch, 'beta');
assert.equal(controls.status.textContent, 'Paused'); assert.equal(timers.size, 0);
settle(first); assert.equal(loads, 1);
""",
    "removed_source_button_is_not_replayed_after_drain": r"""
const first = startPending(); let loads = 0;
const source = new Target(); source.isConnected = true;
source.matches = selector => selector === 'button';
source.closest = selector => selector.includes('#tv-load-btn') ? source : null;
source.addEventListener('click', () => loads++);
document.emit('click', {target: source}); source.isConnected = false;
accept(first, 1); settle(first);
assert.equal(loads, 0); assert.equal(timers.size, 0);
""",
    "native_pagehide_stops_browser_cadence": r"""
controls.start.click(); assert.equal(timers.size, 1);
// pagehide is delivered on Window, not a bubbling Document event.
window.emit('pagehide'); assert.equal(timers.size, 0);
exhaustTimers(); assert.equal(requests.length, 0);
""",
    "panel_close_pauses_and_cannot_restart_automatically": r"""
controls.start.click(); panel.open = false; panel.emit('toggle');
assert.equal(controls.status.textContent, 'Paused'); assert.equal(timers.size, 0);
panel.open = true; panel.emit('toggle'); exhaustTimers(); assert.equal(requests.length, 0);
""",
    "end_of_recording_stops_then_explicit_play_restarts": r"""
const first = startPending(); accept(first, 3); settle(first);
assert.equal(controls.status.textContent, 'Playback reached the end.');
assert.equal(timers.size, 0);
controls.start.click(); assert.equal(requests.length, 2);
assert.equal(requests.at(-1).kind, 'playback_seek'); assert.equal(requests.at(-1).value, 0);
assert.equal(timers.size, 0);
""",
    "rate_changes_keep_one_future_timer_and_never_queue_while_pending": r"""
controls.start.click(); controls.rate.value = '2'; controls.rate.emit('change');
assert.equal(timers.size, 1); assert.equal([...timers.values()][0].delay, 500);
tick(); controls.rate.value = '0.5'; controls.rate.emit('change');
assert.equal(timers.size, 0); assert.equal(requests.length, 1);
accept(requests[0], 1); settle(requests[0]);
assert.equal(timers.size, 1); assert.equal([...timers.values()][0].delay, 2000);
""",
    "config_then_seek_and_language_refresh_are_bounded": r"""
load('beta');
window.__wfNavigation = {...window.__wfNavigation, playback: null};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
assert.equal(requests.length, 1); assert.equal(requests[0].kind, 'playback_config');
assert.equal(controls.start.disabled, true);
accept(requests[0], 0); settle(requests[0]);
window.tvTranslate = key => ({Paused: '已暂停', Playing: '播放中'})[key] || key;
document.emit('trajviz:language'); assert.equal(controls.status.textContent, '已暂停');
controls.seek.value = '2'; controls.seek.emit('change');
assert.equal(requests.length, 2); assert.equal(requests[1].kind, 'playback_seek');
assert.equal(requests[1].value, 2); assert.equal(timers.size, 0);
""",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped playback controller")
@pytest.mark.parametrize("scenario", _CASES)
def test_shipped_workflow_playback_controller(scenario):
    source = _DOM + "\nconst bindPlayback = (" + PLAYBACK_JS + "); bindPlayback();\n" + _CASES[scenario]
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr
