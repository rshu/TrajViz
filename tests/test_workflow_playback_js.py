"""Execute the shipped playback controller with explicit transport and timers.

The fixture supplies the existing navigation bridge's defer/sequence contract.
It does not simulate Gradio's DOM application or certify network ordering;
served/browser checks cover those integration boundaries separately.
"""
from __future__ import annotations

from html import unescape
import json
import re
import shutil
import subprocess
from unittest.mock import patch

import pytest

from agent_trajviz.i18n import catalog
from agent_trajviz.i18n.catalog_workflow_playback import ZH_CN
from agent_trajviz.insight.ui.playback_panel import PLAYBACK_JS, layout


_DOM = r"""
const assert = require('node:assert/strict');
const timers = new Map(), requests = [], attempts = [];
let timerId = 0, activeTab = 'Workflow', sendEnabled = true;
class Target {
  constructor() { this.listeners = new Map(); this.dataset = {}; this.attributes = {}; this.disabled = false;
    this.value = ''; this.max = '0'; this.textContent = ''; this.options = []; }
  // As in a browser, disabling the focused control drops keyboard focus to the body.
  get disabled() { return this._disabled; }
  set disabled(value) {
    this._disabled = Boolean(value);
    if (this._disabled && document.activeElement === this) document.activeElement = document.body;
  }
  focus() { if (!this.disabled) document.activeElement = this; }
  setAttribute(name, value) { this.attributes[name] = String(value); }
  getAttribute(name) { return this.attributes[name] ?? null; }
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
document.body = new Target(); document.activeElement = document.body;
document.getElementById = id => id === 'wf-playback-controls' ? panel : null;
// A control that cannot act now, whether disabled or only marked aria-disabled.
const blocked = control => control.disabled || control.getAttribute('aria-disabled') === 'true';
const window = new Target();
window.__wfNavigationSequence = 0;
window.__tvWorkflowRequest = 7;
window.tvTranslate = value => value;
window.tvActiveMainTab = () => activeTab;
function setTimeout(callback, delay) { const id = ++timerId; timers.set(id, {callback, delay}); return id; }
function clearTimeout(id) { timers.delete(id); }
// A clock that moves only when a case advances it keeps timer delays exact.
let clock = 50000;
const performance = {now: () => clock};
const delay = () => { assert.equal(timers.size, 1); return [...timers.values()][0].delay; };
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
assert.equal(blocked(controls.start), true);
settle(first); assert.equal(timers.size, 1);
tick(); assert.equal(requests.length, 2); assert.equal(requests.at(-1).value, 2);
""",
    "pause_before_tick_removes_timer_without_request": r"""
controls.start.click(); assert.equal(timers.size, 1);
controls.pause.click(); assert.equal(controls.status.textContent, 'Paused');
assert.equal(timers.size, 0); exhaustTimers(); assert.equal(requests.length, 0);
assert.equal(blocked(controls.start), false);
""",
    "pending_pause_waits_for_matching_acknowledgement_and_applied_frame": r"""
const first = startPending(); controls.pause.click();
assert.equal(controls.status.textContent, 'Pausing…');
assert.equal(blocked(controls.start), true); assert.equal(timers.size, 0);
settle(first, {request_id: first.request_id + 1});
settle(first, {epoch: 'other'});
assert.equal(controls.status.textContent, 'Pausing…');
accept(first, 1); assert.equal(controls.status.textContent, 'Pausing…');
assert.equal(controls.position.textContent, '2 / 4');
settle(first); assert.equal(controls.status.textContent, 'Paused');
assert.equal(blocked(controls.start), false); assert.equal(timers.size, 0);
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
    "completed_run_without_its_response_still_drains_and_stops": r"""
const first = startPending(); controls.pause.click();
// The run completed, so .then settles it, but the navigation meta stays on
// request 0: no response for this request was applied (its outputs were skipped).
assert.equal(window.__wfNavigation.request_id, 0);
settle(first); assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(timers.size, 0); assert.equal(blocked(controls.start), false);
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
settle(old); assert.equal(blocked(controls.start), true);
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
    "turn_paging_during_playback_waits_and_rearms": r"""
const page = (ordinal, offset, has_more) => frame(ordinal, 4, {window: {offset, limit: 20, has_more}});
window.__wfNavigation = {...window.__wfNavigation, playback: page(0, 0, true)};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
controls.start.click(); assert.equal(timers.size, 1);
controls['next-chapters'].click();
assert.equal(requests.length, 1); assert.equal(requests[0].kind, 'playback_chapters');
assert.equal(requests[0].value, 20);
// The tick falls due while the turn page is still in flight: it waits, not fails.
tick(); assert.equal(controls.status.textContent, 'Playing');
assert.equal(requests.length, 1); assert.equal(attempts.length, 1); assert.equal(timers.size, 0);
accept(requests[0], 0, {playback: page(0, 20, false)}); settle(requests[0]);
assert.equal(controls.status.textContent, 'Playing'); assert.equal(timers.size, 1);
tick(); assert.equal(requests.length, 2);
assert.equal(requests[1].kind, 'playback_seek'); assert.equal(requests[1].value, 1);
assert.equal(requests[1].opts.playbackTick, true);
accept(requests[1], 1, {playback: page(1, 20, false)}); settle(requests[1]);
assert.equal(timers.size, 1);
controls['previous-chapters'].click();
assert.equal(requests.length, 3); assert.equal(requests[2].kind, 'playback_chapters');
assert.equal(requests[2].value, 0);
tick(); assert.equal(controls.status.textContent, 'Playing'); assert.equal(requests.length, 3);
accept(requests[2], 1, {playback: page(1, 0, true)}); settle(requests[2]);
assert.equal(timers.size, 1);
tick(); assert.equal(requests.length, 4); assert.equal(requests[3].value, 2);
assert.equal(controls.status.textContent, 'Playing');
""",
    "timestamp_note_explains_recording_format_refusal": r"""
const note = (reason_codes, available = false) => {
  window.__wfNavigation = {...window.__wfNavigation, playback: frame(0, 4, {
    order: {applied: 'recorded', reason_codes}, coverage: {timestamp_order_available: available}})};
  window.tvPlaybackAcceptNavigation(window.__wfNavigation);
  return controls.timing.textContent;
};
const format = 'Recorded timestamp order is not supported for this recording format.';
const recording = 'Recorded timestamp order is unavailable for this recording.';
const selection = 'Comparable recorded timestamps are unavailable for this selection.';
// Claude Code and Codex recordings report known timestamps but an unsupported clock.
assert.equal(note(['unsupported_native_clock_profile']), format);
assert.equal(note(['unsupported_native_clock_profile', 'missing_recorded_timestamps']), format);
assert.equal(note(['native_source_provenance_unavailable']), recording);
assert.equal(note(['multiple_or_missing_source_members', 'empty_playback_population']), recording);
assert.equal(note(['missing_recorded_timestamps']), selection);
assert.equal(note(['invalid_recorded_timestamps', 'unsupported_clock_declaration',
  'incomplete_clock_declaration', 'conflicting_clock_declarations', 'inherited_timestamp_semantics']), selection);
assert.equal(note(['empty_playback_population']), selection);
assert.equal(note(['some_future_reason']), selection);
assert.equal(note(undefined), selection);
assert.equal(note([], true), '');
note(['unsupported_native_clock_profile']);
window.tvTranslate = key => key === format ? '格式说明' : key;
document.emit('trajviz:language'); assert.equal(controls.timing.textContent, '格式说明');
""",
    "tick_cadence_subtracts_round_trip": r"""
controls.start.click(); assert.equal(delay(), 1000, 'the first tick waits one full interval');
clock += 1000; tick(); const first = requests.at(-1);
clock += 700; accept(first, 1); settle(first);
assert.equal(delay(), 300, 'the next tick is due one interval after the previous send');
clock += 100; controls.rate.value = '0.5'; controls.rate.emit('change');
assert.equal(delay(), 1200, 'a rate change re-paces from the previous send');
controls.rate.value = '2'; controls.rate.emit('change');
assert.equal(delay(), 0, 'a round trip longer than the interval sends at once');
tick(); const second = requests.at(-1); assert.equal(second.value, 2);
clock += 400; accept(second, 2); settle(second); assert.equal(delay(), 100);
controls.pause.click(); clock += 5000;
controls.start.click(); assert.equal(delay(), 500, 'Play waits one full interval again');
controls.pause.click();
// Play from the end sends its first tick at once; the following tick is paced from it.
accept(second, 3); controls.start.click(); const restart = requests.at(-1);
assert.equal(restart.value, 0); assert.equal(restart.opts.playbackTick, true);
clock += 200; accept(restart, 0); settle(restart); assert.equal(delay(), 300);
""",
    "config_then_seek_and_language_refresh_are_bounded": r"""
load('beta');
window.__wfNavigation = {...window.__wfNavigation, playback: null};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
assert.equal(requests.length, 1); assert.equal(requests[0].kind, 'playback_config');
assert.equal(blocked(controls.start), true);
accept(requests[0], 0); settle(requests[0]);
window.tvTranslate = key => ({Paused: '已暂停', Playing: '播放中'})[key] || key;
document.emit('trajviz:language'); assert.equal(controls.status.textContent, '已暂停');
controls.seek.value = '2'; controls.seek.emit('change');
assert.equal(requests.length, 2); assert.equal(requests[1].kind, 'playback_seek');
assert.equal(requests[1].value, 2); assert.equal(timers.size, 0);
""",
    "keyboard_scrub_keeps_slider_focus_and_sends_the_latest_step": r"""
// Each arrow key on a focused range input fires one change event.
const scrub = value => { controls.seek.value = String(value); controls.seek.emit('change'); };
const at = ordinal => ({playback: frame(ordinal, 8)});
window.__wfNavigation = {...window.__wfNavigation, playback: frame(0, 8)};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
controls.seek.focus(); scrub(1);
assert.equal(requests.length, 1); const first = requests[0];
assert.equal(first.kind, 'playback_seek'); assert.equal(first.value, 1);
assert.equal(document.activeElement, controls.seek, 'a scrub in flight must keep focus on the slider');
assert.equal(blocked(controls.seek), false, 'the slider keeps taking keys while its own seek is in flight');
// Play waits for the seek: it neither acts nor starts a timer.
controls.start.click(); assert.equal(controls.status.textContent, 'Paused'); assert.equal(timers.size, 0);
scrub(2); scrub(3);
assert.equal(requests.length, 1, 'one scrub is in flight at a time');
accept(first, 1, at(1));
assert.equal(controls.seek.value, '3', 'an applied frame does not pull the thumb back');
assert.equal(controls.position.textContent, '4 / 8');
settle(first);
assert.equal(requests.length, 2, 'the latest waiting step follows the settle');
assert.equal(requests[1].kind, 'playback_seek'); assert.equal(requests[1].value, 3);
assert.equal(requests[1].opts.playbackTick, undefined);
accept(requests[1], 3, at(3)); settle(requests[1]);
assert.equal(requests.length, 2); assert.equal(controls.status.textContent, 'Paused');
assert.equal(controls.seek.value, '3'); assert.equal(document.activeElement, controls.seek);
// A waiting step that returns to the step in flight sends nothing more.
scrub(4); scrub(5); scrub(4); accept(requests[2], 4, at(4)); settle(requests[2]);
assert.equal(requests.length, 3); assert.equal(controls.seek.value, '4');
// A failed scrub drops the waiting step and returns the thumb to the applied one.
scrub(5); scrub(6); settle(requests[3]);
assert.equal(requests.length, 4); assert.equal(controls.seek.value, '4');
assert.equal(controls.status.textContent, 'Playback could not continue.');
// While playing, the slider keeps focus but ignores keys.
controls.start.click(); controls.seek.focus(); scrub(6);
assert.equal(controls.status.textContent, 'Playing'); assert.equal(blocked(controls.seek), true);
assert.equal(document.activeElement, controls.seek);
assert.equal(controls.seek.value, '4'); assert.equal(requests.length, 4);
""",
    "play_and_pause_hand_keyboard_focus_across_the_transport": r"""
// Enter or Space on Play, then on Pause, toggles playback without leaving the transport.
controls.start.focus(); controls.start.click();
assert.equal(controls.status.textContent, 'Playing');
assert.equal(document.activeElement, controls.pause, 'Play hands focus to Pause');
assert.equal(controls.start.disabled, false); assert.equal(blocked(controls.start), true);
controls.pause.click(); assert.equal(controls.status.textContent, 'Paused');
assert.equal(document.activeElement, controls.start, 'Pause hands focus back to Play');
assert.equal(controls.pause.disabled, false); assert.equal(blocked(controls.pause), true);
assert.equal(blocked(controls.start), false);
// Pausing an in-flight tick leaves focus on Play, which ignores input until the drain.
const first = startPending(); assert.equal(document.activeElement, controls.pause);
controls.pause.click(); assert.equal(controls.status.textContent, 'Pausing…');
assert.equal(document.activeElement, controls.start);
controls.start.click(); assert.equal(controls.status.textContent, 'Pausing…'); assert.equal(timers.size, 0);
accept(first, 1); settle(first);
assert.equal(controls.status.textContent, 'Paused'); assert.equal(blocked(controls.start), false);
assert.equal(document.activeElement, controls.start);
// Ticks never move focus, so Shift+Tab can leave the transport while playing.
controls.start.click(); controls.start.focus(); tick();
const second = requests.at(-1); accept(second, 2); settle(second);
assert.equal(document.activeElement, controls.start);
// Playback that stops at the end returns focus from Pause to Play.
controls.pause.focus(); tick(); const last = requests.at(-1); accept(last, 3); settle(last);
assert.equal(controls.status.textContent, 'Playback reached the end.');
assert.equal(document.activeElement, controls.start); assert.equal(requests.length, 3);
""",
    "pending_requests_keep_focus_on_selects_and_turn_paging": r"""
const page = (offset, has_more, applied = 'recorded') => frame(0, 4, {
  order: {applied}, coverage: {timestamp_order_available: true}, window: {offset, limit: 20, has_more},
  chapters: [{number: offset + 1, start_position: 0, start_ordinal: 0},
    {number: offset + 2, start_position: 2, start_ordinal: 2}]});
window.__wfNavigation = {...window.__wfNavigation, playback: page(0, true)};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
// The order select keeps focus and shows the requested order while it is applied.
controls.order.focus(); controls.order.value = 'timestamp'; controls.order.emit('change');
assert.equal(requests.length, 1); assert.equal(requests[0].kind, 'playback_config');
assert.equal(requests[0].opts.playbackOrder, 'timestamp');
assert.equal(document.activeElement, controls.order, 'a pending order change must keep focus on the select');
assert.equal(controls.order.value, 'timestamp'); assert.equal(blocked(controls.order), true);
controls.order.value = 'recorded'; controls.order.emit('change');
assert.equal(requests.length, 1); assert.equal(controls.order.value, 'timestamp', 'blocked input is undone');
// The turn select and turn paging keep focus but ignore input until the request settles.
controls.chapter.focus(); controls.chapter.value = '2'; controls.chapter.emit('change');
assert.equal(document.activeElement, controls.chapter); assert.equal(controls.chapter.value, '');
controls['next-chapters'].focus(); controls['next-chapters'].click();
assert.equal(document.activeElement, controls['next-chapters']); assert.equal(requests.length, 1);
accept(requests[0], 0, {playback: page(0, true, 'timestamp')}); settle(requests[0]);
assert.equal(controls.order.value, 'timestamp'); assert.equal(blocked(controls['next-chapters']), false);
controls['next-chapters'].click();
assert.equal(requests.length, 2); assert.equal(requests[1].kind, 'playback_chapters');
assert.equal(requests[1].value, 20);
assert.equal(document.activeElement, controls['next-chapters'], 'paging keeps focus while its page loads');
// At either end of the turn pages, focus moves to the paging button that can still act.
accept(requests[1], 0, {playback: page(20, false, 'timestamp')}); settle(requests[1]);
assert.equal(controls['next-chapters'].disabled, true);
assert.equal(document.activeElement, controls['previous-chapters']);
controls['previous-chapters'].click(); assert.equal(requests[2].value, 0);
accept(requests[2], 0, {playback: page(0, true, 'timestamp')}); settle(requests[2]);
assert.equal(controls['previous-chapters'].disabled, true);
assert.equal(document.activeElement, controls['next-chapters']);
// A ready turn select sends its jump and keeps focus.
controls.chapter.focus(); controls.chapter.value = '2'; controls.chapter.emit('change');
assert.equal(requests.length, 4); assert.equal(requests[3].kind, 'position'); assert.equal(requests[3].value, 2);
assert.equal(document.activeElement, controls.chapter); assert.equal(controls.chapter.value, '');
accept(requests[3], 0, {playback: page(0, true, 'timestamp')}); settle(requests[3]);
// While playing, the selects keep focus but ignore input.
controls.start.click(); assert.equal(controls.status.textContent, 'Playing');
controls.order.focus(); controls.order.value = 'recorded'; controls.order.emit('change');
assert.equal(controls.order.value, 'timestamp');
controls.chapter.focus(); controls.chapter.value = '2'; controls.chapter.emit('change');
assert.equal(controls.chapter.value, ''); assert.equal(document.activeElement, controls.chapter);
assert.equal(requests.length, 4, 'the selects ignore input while playing');
""",
    "reopening_retries_a_failed_initial_setup_for_the_same_recording": r"""
window.__wfNavigation = {...window.__wfNavigation, playback: null};
window.tvPlaybackAcceptNavigation(window.__wfNavigation);
const first = requests.at(-1);
assert.equal(first.kind, 'playback_config');
window.tvPlaybackTransportSettled(JSON.stringify(first), {failed: true});
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(requests.length, 1);
panel.open = false; panel.emit('toggle');
panel.open = true; panel.emit('toggle');
assert.equal(requests.length, 2, 'reopening allows the user to retry without reloading');
const retry = requests.at(-1);
assert.equal(retry.kind, 'playback_config'); assert.equal(retry.epoch, first.epoch);
accept(retry, 0); settle(retry);
assert.equal(controls.status.textContent, 'Paused'); assert.equal(blocked(controls.start), false);
""",
    "play_waits_for_latest_manual_navigation_and_starts_from_its_selection": r"""
const earlier = 101, latest = 102;
window.tvPlaybackManualSent('alpha', earlier);
window.tvPlaybackManualSent('alpha', latest);
controls.start.click();
assert.equal(controls.status.textContent, 'Playing');
assert.equal(timers.size, 0, 'manual selection must land before a playback tick is scheduled');
accept({epoch:'alpha', request_id:earlier}, 1);
settle({epoch:'alpha', request_id:earlier});
assert.equal(timers.size, 0, 'an earlier receipt leaves the most recent manual intent blocked');
accept({epoch:'alpha', request_id:latest}, 2);
settle({epoch:'alpha', request_id:latest});
tick();
assert.equal(requests.at(-1).value, 3, 'play advances from the new cursor');
""",
    "queued_scrub_waits_for_the_manual_reply_and_keeps_only_the_latest_value": r"""
const manual = {epoch:'alpha', request_id:101};
window.tvPlaybackManualSent('alpha', manual.request_id);
controls.seek.value = '1'; controls.seek.emit('change');
controls.seek.value = '3'; controls.seek.emit('change');
assert.equal(requests.length, 0);
assert.equal(controls.seek.value, '3');
accept(manual, 2); settle(manual);
assert.equal(requests.length, 1);
assert.equal(requests[0].kind, 'playback_seek');
assert.equal(requests[0].value, 3);
accept(requests[0], 3); settle(requests[0]);
assert.equal(controls.status.textContent, 'Playback reached the end.');
""",
    "play_waits_for_the_go_button_backend_navigation": r"""
window.tvPlaybackToolbarStarted('go');
controls.start.click();
assert.equal(timers.size, 0);
accept({epoch:'alpha', request_id:0}, 2);
window.tvPlaybackToolbarSettled('go');
tick();
assert.equal(requests.at(-1).value, 3);
""",
    "failed_manual_dispatch_releases_dropped_manual_intent_after_toolbar_settles": r"""
const first = {epoch:'alpha', request_id:11};
window.tvPlaybackManualSent('alpha', 11);
window.tvPlaybackNavigationDispatched(JSON.stringify(first));
window.tvPlaybackManualSent('alpha', 12);
window.tvPlaybackToolbarStarted('go');
controls.start.click();
window.tvPlaybackNavigationFinished({failed: true});
tick();
assert.equal(timers.size, 0, 'the separate toolbar request is still pending');
accept(first, 2);
window.tvPlaybackToolbarSettled('go');
tick();
assert.equal(requests.at(-1).value, 3, 'the dropped queued request must not keep playback busy');
""",
    "old_epoch_completion_does_not_release_new_manual_navigation": r"""
window.tvPlaybackManualSent('alpha', 11);
window.tvPlaybackNavigationDispatched(JSON.stringify({epoch:'alpha', request_id:11}));
window.tvPlaybackToolbarStarted('go');
load('beta');
window.tvPlaybackManualSent('beta', 12);
controls.start.click();
window.tvPlaybackNavigationFinished({failed: true});
tick();
window.tvPlaybackToolbarSettled('go');
assert.equal(timers.size, 0);
const current = {epoch:'beta', request_id:12};
window.tvPlaybackNavigationDispatched(JSON.stringify(current));
accept(current, 2);
window.tvPlaybackNavigationFinished();
tick(); tick();
assert.equal(requests.at(-1).value, 3);
assert.equal(requests.at(-1).epoch, 'beta');
""",
    "an_unanswered_manual_request_cannot_permanently_hold_playback": r"""
window.tvPlaybackManualSent('alpha', 11);
window.tvPlaybackToolbarStarted('go');
controls.start.click();
assert.equal(timers.size, 0);
clock += 60000;
panel.emit('keydown');
assert.equal(controls.status.textContent, 'Paused');
controls.start.click();
tick();
assert.equal(requests.at(-1).value, 1);
""",
    "failure_report_settles_only_its_request_and_always_stops": r"""
const first = startPending();
const report = (extra = {}) => window.tvPlaybackTransportSettled(JSON.stringify({epoch: first.epoch,
  request_id: first.request_id, ...extra}), {failed: true});
// .failure reads the request textbox, so a report for another request settles nothing.
report({request_id: first.request_id + 1}); report({epoch: 'other'});
assert.equal(controls.status.textContent, 'Playing'); assert.equal(blocked(controls.start), true);
// A failure stops playback even if a response for the request is shown.
accept(first, 1); report();
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(blocked(controls.start), false); assert.equal(timers.size, 0);
""",
    "lost_request_gives_way_to_manual_navigation_after_a_minute": r"""
const first = startPending();
window.tvNavigateWorkflow('position', 99, {generation: 7});
assert.equal(requests.length, 1); assert.equal(controls.status.textContent, 'Pausing…');
// A slow request still holds navigation.
clock += 59999; window.tvNavigateWorkflow('position', 100, {generation: 7});
assert.equal(requests.length, 1); assert.equal(controls.status.textContent, 'Pausing…');
// A request a minute old was lost. The navigation that finds it is sent at
// once, in place of the one that was waiting, and no timer is involved.
clock += 1; window.tvNavigateWorkflow('position', 2104, {generation: 7});
assert.equal(requests.length, 2); assert.equal(requests[1].kind, 'position'); assert.equal(requests[1].value, 2104);
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(blocked(controls.start), false); assert.equal(timers.size, 0);
// The lost request settling late changes nothing.
accept(first, 1); settle(first); assert.equal(requests.length, 2); assert.equal(timers.size, 0);
""",
    "lost_request_lets_a_source_change_through": r"""
const first = startPending(); let loads = 0;
const source = new Target(); source.isConnected = true;
source.matches = selector => selector === 'button';
source.closest = selector => selector.includes('#tv-load-btn') ? source : null;
source.addEventListener('click', () => loads++);
assert.equal(document.emit('click', {target: source}).defaultPrevented, true);
clock += 60000;
// The click that finds the request lost goes ahead in place of the waiting one.
const event = document.emit('click', {target: source});
assert.equal(event.defaultPrevented, false); assert.equal(event.stopped, false);
assert.equal(loads, 0, 'the waiting click must not be replayed as well');
assert.equal(controls.status.textContent, 'Playback could not continue.'); assert.equal(timers.size, 0);
accept(first, 1); settle(first); assert.equal(loads, 0);
""",
    "lost_request_frees_the_transport_on_input": r"""
const first = startPending(); controls.pause.click();
assert.equal(controls.status.textContent, 'Pausing…'); assert.equal(blocked(controls.start), true);
clock += 60000;
// A waiting control ignores the pointer, so a press anywhere in the panel checks first.
panel.emit('pointerdown');
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(blocked(controls.start), false); assert.equal(timers.size, 0);
controls.start.click(); assert.equal(controls.status.textContent, 'Playing');
tick(); assert.equal(requests.at(-1).value, 1);
// A key does the same, here for a tick that never settled.
clock += 60000; panel.emit('keydown');
assert.equal(controls.status.textContent, 'Playback could not continue.');
assert.equal(blocked(controls.seek), false); assert.equal(timers.size, 0);
""",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped playback controller")
@pytest.mark.parametrize("scenario", _CASES)
def test_shipped_workflow_playback_controller(scenario):
    source = _DOM + "\nconst bindPlayback = (" + PLAYBACK_JS + "); bindPlayback();\n" + _CASES[scenario]
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.fixture(scope="module")
def navigation_hooks():
    """The scripts the app runs once a Workflow navigation run ends, by outcome."""
    from agent_trajviz.insight import insight

    with patch.object(insight, "load_env_files"):
        app = insight.build_ui()
    try:
        dependencies = app.get_config_file()["dependencies"]
    finally:
        app.close()
    navigation = next(item for item in dependencies if item.get("api_name") == "workflow_navigate")
    navigate = navigation["id"]
    hooks = {"start": navigation["js"], "success": [], "failure": []}
    for item in dependencies:
        if item.get("trigger_after") == navigate:
            # Gradio 6's frontend runs .then and .success dependents only after
            # a run succeeds, and only .failure dependents after a run raises.
            hooks["failure" if item["trigger_only_on_failure"] else "success"].append(item["js"])
    return hooks


# Evaluate the actual scripts from the served app config.
_FINISH_RUN = r"""
function dispatchRun(request) {
  const raw = JSON.stringify({epoch: request.epoch, request_id: request.request_id});
  assert.deepEqual(eval(hooks.start)(null, null, raw), [null, null, raw]);
}
function finishRun(request, outcome) {
  const raw = JSON.stringify({epoch: request.epoch, request_id: request.request_id});
  dispatchRun(request);
  for (const script of hooks[outcome]) eval(script)(raw);
}
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped playback controller")
def test_failed_navigation_run_settles_through_its_failure_hook(navigation_hooks):
    case = r"""
const first = startPending(); let loads = 0;
const source = new Target(); source.isConnected = true;
source.matches = selector => selector === 'button';
source.closest = selector => selector.includes('#tv-load-btn') ? source : null;
source.addEventListener('click', () => loads++);
assert.equal(document.emit('click', {target: source}).defaultPrevented, true);
assert.equal(controls.status.textContent, 'Pausing…');
// The callback raised, so Gradio runs only the .failure dependents.
finishRun(first, 'failure'); exhaustTimers();
assert.equal(controls.status.textContent, 'Playback could not continue.', 'a failed run must settle its request');
assert.equal(loads, 1, 'the Load that waited for the request follows once');
assert.equal(blocked(controls.start), false); assert.equal(blocked(controls.seek), false);
assert.equal(timers.size, 0);
window.tvNavigateWorkflow('position', 3, {generation: 7});
assert.equal(requests.length, 2, 'manual navigation is sent, not deferred');
// Playback resumes, and a run that succeeds settles through .then as before.
controls.start.click(); tick(); const second = requests.at(-1);
assert.equal(second.opts.playbackTick, true);
accept(second, 2); finishRun(second, 'success'); tick();
assert.equal(controls.status.textContent, 'Playing'); assert.equal(timers.size, 1);
"""
    source = (_DOM + "\nconst hooks = " + json.dumps(navigation_hooks) + ";\n" + _FINISH_RUN
              + "\nconst bindPlayback = (" + PLAYBACK_JS + "); bindPlayback();\n" + case)
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped playback controller")
def test_completion_hook_uses_the_backend_intent_even_when_the_textbox_has_changed(navigation_hooks):
    case = r"""
const earlier = {epoch: 'alpha', request_id: 0};
dispatchRun(earlier);
const tickRequest = startPending();
const newer = JSON.stringify({epoch: tickRequest.epoch, request_id: tickRequest.request_id});
// A later intent already occupies the shared input when the earlier run completes.
for (const script of hooks.success) eval(script)(newer);
tick();
assert.equal(controls.status.textContent, 'Playing');
assert.equal(timers.size, 0, 'the later request is still waiting for its own receipt');
accept(tickRequest, 1);
finishRun(tickRequest, 'success');
tick();
assert.equal(controls.status.textContent, 'Playing');
assert.equal(timers.size, 1);
"""
    source = (_DOM + "\nconst hooks = " + json.dumps(navigation_hooks) + ";\n" + _FINISH_RUN
              + "\nconst bindPlayback = (" + PLAYBACK_JS + "); bindPlayback();\n" + case)
    result = subprocess.run(["node", "-e", source], capture_output=True, text=True, timeout=20)
    assert result.returncode == 0, result.stderr


def test_playback_text_has_chinese_translations_owned_by_its_catalog():
    authored = set(re.findall(r"tr\('([^']+)'\)", PLAYBACK_JS))
    authored.update(unescape(key) for key in re.findall(r'data-tv-i18n="([^"]+)"', layout().value))
    assert "Recorded timestamp order is not supported for this recording format." in authored
    translations = catalog()
    assert not [key for key in authored if key not in translations]
    # catalog() keeps the first translation of a key, so an earlier catalogue
    # must not silently replace this panel's wording.
    assert not [key for key, value in ZH_CN.items() if translations[key] != value]


def test_rate_control_names_a_target_pace_not_a_fixed_speed():
    # Each tick waits for one served round trip, so a high rate is an upper bound.
    markup = layout().value
    assert '<select id="wf-playback-rate" aria-label="Target steps per second"' in markup
    assert ">Scrub through recorded steps or play them at up to the selected pace.<" in markup
    assert "fixed review speed" not in markup and ">Steps per second<" not in markup
