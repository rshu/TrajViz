"""Browser cadence and bounded Workflow playback controls."""
from __future__ import annotations

import gradio as gr

from ...i18n import attrs, text

CSS = """
#wf-playback-controls{max-width:100%;overflow-wrap:anywhere;padding:8px 14px;background:var(--ov-card,#ffffff);border:1px solid var(--ov-border,#dce3ef);border-radius:10px;box-shadow:0 1px 2px rgba(15,23,42,0.03)}
#wf-playback-controls summary{font-size:13px;font-weight:600;color:var(--ov-text,#0f172a);cursor:pointer;user-select:none}
#wf-playback-controls p{margin:6px 0 0;font-size:12px;color:var(--ov-muted,#5b6473)}
.wf-playback-row{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;margin-top:8px}
.wf-playback-row label{display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;font-size:12px;color:var(--ov-muted,#5b6473)}
.wf-playback-row input[type=range]{min-width:92px;flex:1 1 160px;accent-color:var(--ov-accent,#1d4ed8)}
.wf-playback-row select{min-width:100px;max-width:100%;padding:4px 8px;border:1px solid var(--ov-border,#dce3ef);border-radius:6px;background:var(--ov-card,#ffffff);color:var(--ov-text,#0f172a);font-size:12px}
.wf-playback-row button{min-height:32px;padding:4px 10px;border:1px solid var(--ov-border,#dce3ef);border-radius:6px;background:var(--ov-card,#ffffff);color:var(--ov-text,#0f172a);font-size:12px;font-weight:600;cursor:pointer}
.wf-playback-row button:hover:not(:disabled){border-color:var(--ov-accent,#1d4ed8);color:var(--ov-accent,#1d4ed8)}
.wf-playback-row button:disabled{opacity:.5;cursor:not-allowed}
.wf-playback-row [aria-disabled=true]{opacity:.5;pointer-events:none}
.wf-playback-row :focus-visible{outline:2px solid var(--ov-accent);outline-offset:2px}
"""

# The next timer is scheduled only after one Workflow navigation has settled.
# During a drain one already-started navigation may commit before Paused.
# Its delay counts from the previous tick's send, so the round trip uses up
# part of the interval; a round trip longer than the interval caps the rate.
PLAYBACK_JS = """
() => {
    const panel = document.getElementById('wf-playback-controls');
    if (!panel || panel.dataset.bound) return;
    panel.dataset.bound = 'true';
    const get = (id) => panel.querySelector('#wf-playback-' + id);
    const tr = (message) => window.tvTranslate?.(message) ?? message;
    const newState = (epoch) => ({
        epoch, frame: null, pending: null, manual: null, manualSeek: null,
        deferred: null, timer: null, mode: 'paused', error: false, lastTickAt: null,
    });
    let state = newState(null);
    // Gradio always_last submits one request per event at a time. Each
    // toolbar button owns one slot, and the navigation textbox owns one.
    const toolbar = new Map();
    let dispatched = null;
    // The mode render() last showed, so a focused Play or Pause can follow a change of mode.
    let shownMode = state.mode;

    function setText(node, value) {
        if (node.textContent !== value) node.textContent = value;
    }

    // Recording-level refusals (workflow_playback._native_profile) cannot change
    // with the filter; every other reason describes the selected steps.
    function timingNote(reasons) {
        if (reasons.includes('unsupported_native_clock_profile')) {
            return tr('Recorded timestamp order is not supported for this recording format.');
        }
        if (reasons.includes('native_source_provenance_unavailable') ||
                reasons.includes('multiple_or_missing_source_members')) {
            return tr('Recorded timestamp order is unavailable for this recording.');
        }
        return tr('Comparable recorded timestamps are unavailable for this selection.');
    }

    // [available, ready] per control. A control with nothing to act on is
    // disabled. One that is only waiting, for the play mode or a request in
    // flight, is marked aria-disabled instead: disabling it would drop keyboard
    // focus to the page, so it keeps focus and its handler ignores input.
    function access() {
        const frame = state.frame;
        const playable = Boolean(frame && (frame.scope?.matching_steps ?? 0) > 1);
        const idle = state.mode === 'paused' && !state.pending;
        const settled = !manualInFlight();
        return {
            start: [playable, idle],
            pause: [playable, state.mode === 'playing'],
            // The slider stays ready while its own seek is in flight (see its change handler).
            seek: [playable, state.mode === 'paused' && (!state.pending || state.pending.seek != null)],
            order: [Boolean(frame), idle && settled],
            chapter: [Boolean(frame?.chapters?.length), idle && settled],
            'previous-chapters': [Boolean(frame?.window?.offset), !state.pending && settled],
            'next-chapters': [Boolean(frame?.window?.has_more), !state.pending && settled],
        };
    }
    const canAct = (id) => access()[id].every(Boolean);

    function render() {
        const focused = document.activeElement;
        const frame = state.frame;
        // While a scrub is in flight or waiting, the slider shows where it was moved.
        const position = state.manualSeek ?? state.deferred?.seek ?? state.pending?.seek ?? frame?.cursor?.ordinal;
        const count = frame?.scope?.matching_steps ?? 0;
        for (const [id, [available, ready]] of Object.entries(access())) {
            get(id).disabled = !available;
            get(id).setAttribute('aria-disabled', String(!(available && ready)));
        }
        get('seek').max = String(Math.max(0, count - 1));
        get('seek').value = String(position ?? 0);
        setText(get('position'), position == null ? '—' : (position + 1) + ' / ' + count);
        get('order').options[0].textContent = tr('Source order');
        get('order').options[1].textContent = tr('Recorded timestamp order');
        get('order').options[1].disabled = !frame?.coverage?.timestamp_order_available;
        get('order').value = state.pending?.order ?? frame?.order?.applied ?? 'recorded';
        setText(get('timing'), frame && !frame.coverage.timestamp_order_available
            ? timingNote(frame.order?.reason_codes ?? []) : '');
        setText(get('status'), tr(state.error ? 'Playback could not continue.' :
          state.mode === 'playing' ? 'Playing' : state.mode === 'draining' ? 'Pausing…'
          : frame?.cursor?.at_end ? 'Playback reached the end.' : frame ? 'Paused' : 'Waiting for a recording'));
        const chapter = get('chapter');
        const chapterKeys = (frame?.chapters ?? []).map(c => [c.start_position, c.start_ordinal == null]).join(',');
        const labels = tr('Recorded user turns');
        if (chapter.dataset.keys !== chapterKeys || chapter.options[0]?.textContent !== labels) {
            chapter.dataset.keys = chapterKeys;
            chapter.replaceChildren(new Option(labels, ''));
            for (const row of frame?.chapters ?? []) {
                const option = new Option(tr('Turn {turn} · Workflow position {position}')
                    .replace('{turn}', row.number).replace('{position}', row.start_position), String(row.start_position));
                option.disabled = row.start_ordinal == null;
                chapter.add(option);
            }
        }
        // Focus stays on the transport: starting playback hands it from Play to
        // Pause and stopping hands it back, so Enter or Space toggles playback.
        // Turn paging moves focus to the other direction at either end.
        const was = shownMode;
        shownMode = state.mode;
        if (focused === get('start') && was !== 'playing' && state.mode === 'playing') get('pause').focus();
        else if (focused === get('pause') && was === 'playing' && state.mode !== 'playing') get('start').focus();
        else if (focused?.disabled && (focused === get('previous-chapters') || focused === get('next-chapters'))) {
            get(focused === get('next-chapters') ? 'previous-chapters' : 'next-chapters').focus();
        }
    }

    function cancelTimer() {
        if (state.timer !== null) clearTimeout(state.timer);
        state.timer = null;
    }

    function pause() {
        if (state.mode !== 'playing') return;
        cancelTimer();
        state.mode = state.pending?.tick ? 'draining' : 'paused';
        render();
    }

    function manualInFlight() {
        return Boolean(state.manual || [...toolbar.values()].some(request => request.epoch === state.epoch));
    }

    function send(kind, value, extra = {}) {
        if (state.pending || manualInFlight() || !state.epoch) return false;
        const request = (window.__wfNavigationSequence || 0) + 1;
        // The slider and the order select show their own request until it settles.
        state.pending = {id: request, tick: Boolean(extra.playbackTick), epoch: state.epoch,
                         seek: kind === 'playback_seek' && !extra.playbackTick ? value : null,
                         order: extra.playbackOrder ?? null, sentAt: performance.now()};
        const sent = window.tvNavigateWorkflow?.(kind, value, {playbackControl: true, ...extra});
        if (!sent) state.pending = null;
        else if (extra.playbackTick) state.lastTickAt = performance.now();
        render();
        return Boolean(sent);
    }

    function schedule() {
        cancelTimer();
        if (state.mode !== 'playing' || state.pending || manualInFlight()) return;
        if (!panel.open || document.hidden || window.tvActiveMainTab?.() !== 'Workflow' ||
                state.frame?.cursor?.next_ordinal == null) {
            pause();
            return;
        }
        state.timer = setTimeout(() => {
            state.timer = null;
            if (!panel.open || document.hidden || window.tvActiveMainTab?.() !== 'Workflow') {
                pause();
                return;
            }
            // A turn page sent while playing may still be in flight. Its
            // settle calls schedule() again, re-arming from the latest frame.
            if (state.pending || manualInFlight()) return;
            const next = state.frame?.cursor?.next_ordinal;
            if (next == null) {
                pause();
                return;
            }
            if (!send('playback_seek', next, {playbackTick: true, replace: true})) {
                state.error = true;
                pause();
            }
        }, Math.max(0, 1000 / Number(get('rate').value) -
            (state.lastTickAt == null ? 0 : performance.now() - state.lastTickAt)));
    }

    window.tvPlaybackDeferManual = (kind, value, opts) => {
        if (opts.playbackControl) return false;
        expireLostRequest();
        pause();
        if (!state.pending) return false;
        state.deferred = {kind, value, opts, epoch: state.epoch};
        return true;
    };

    window.tvPlaybackManualSent = (epoch, request) => {
        if (state.epoch !== epoch) return;
        state.manual = {id: request, sentAt: performance.now()};
        state.manualSeek = null;
        render();
    };

    window.tvPlaybackToolbarStarted = (action) => {
        toolbar.set(action, {epoch: state.epoch, sentAt: performance.now()});
        state.manualSeek = null;
        cancelTimer();
        render();
    };

    window.tvPlaybackToolbarSettled = (action) => {
        const request = toolbar.get(action);
        toolbar.delete(action);
        if (request?.epoch === state.epoch) finishManual();
    };

    function initialize() {
        if (panel.open && !state.frame && !state.pending && !manualInFlight() && !state.error &&
                window.__wfNavigation?.total_steps > 0) {
            send('playback_config', 0, {playbackOrder: 'recorded'});
        }
    }

    function startAtCursor() {
        if (manualInFlight()) return;
        if (!panel.open || document.hidden || window.tvActiveMainTab?.() !== 'Workflow') {
            pause();
        } else if (state.frame?.cursor?.at_end || state.frame?.cursor?.ordinal == null) {
            if (!send('playback_seek', 0, {playbackTick: true, replace: true})) pause();
        } else schedule();
    }

    function finishManual() {
        if (manualInFlight()) return;
        const seek = state.manualSeek;
        state.manualSeek = null;
        render();
        if (seek != null && panel.open && !document.hidden &&
                window.tvActiveMainTab?.() === 'Workflow' && (state.mode === 'playing' || canAct('seek'))) {
            send('playback_seek', seek);
        } else if (state.mode === 'playing') startAtCursor();
        else initialize();
    }

    window.tvPlaybackAcceptNavigation = (meta) => {
        if (state.epoch !== meta.epoch) {
            cancelTimer();
            state = newState(meta.epoch);
        }
        state.frame = meta.playback ?? null;
        render();
        initialize();
    };

    // Ends the request in flight. One whose response was not applied stops
    // playback with the error shown. Either way the action that waited for it
    // follows, though a waiting scrub follows only a seek that landed.
    function endRequest(accepted) {
        state.pending = null;
        if (!accepted) state.error = true;
        if (state.mode === 'draining' || !accepted) state.mode = 'paused';
        const deferred = state.deferred;
        state.deferred = null;
        render();
        if (deferred && deferred.epoch === state.epoch && !document.hidden) {
            if (deferred.replaceSource) {
                if (deferred.replaceSource.isConnected && !deferred.replaceSource.disabled) deferred.replaceSource.click();
            } else if (deferred.seek != null) {
                // A waiting scrub follows only a seek that landed, and only to a different step.
                if (accepted && canAct('seek') && deferred.seek !== state.frame?.cursor?.ordinal &&
                        window.tvActiveMainTab?.() === 'Workflow') {
                    send('playback_seek', deferred.seek);
                }
            } else if (window.tvActiveMainTab?.() === 'Workflow' &&
                    (deferred.opts.generation == null || deferred.opts.generation === window.__tvWorkflowRequest)) {
                window.tvNavigateWorkflow?.(deferred.kind, deferred.value, deferred.opts);
            }
        }
        schedule();
    }

    // Every run Gradio starts ends in .then or .failure, but a lost connection
    // or a run that never returns ends in neither. Instead of a timer, the next
    // action held up by a request over a minute old ends it as failed, then
    // goes ahead in place of any action that was waiting for it.
    const LOST_REQUEST_MS = 60000;
    function expireLostRequest() {
        const now = performance.now();
        const expiredManual = state.manual && now - state.manual.sentAt >= LOST_REQUEST_MS;
        if (expiredManual) state.manual = null;
        let expiredToolbar = false;
        for (const [action, request] of toolbar) {
            if (now - request.sentAt < LOST_REQUEST_MS) continue;
            expiredToolbar ||= request.epoch === state.epoch;
            toolbar.delete(action);
        }
        if (expiredManual || expiredToolbar) {
            state.manualSeek = null;
            pause();
            render();
        }
        if (state.pending && now - state.pending.sentAt >= LOST_REQUEST_MS) {
            state.deferred = null;
            endRequest(false);
        }
    }

    window.tvPlaybackNavigationDispatched = raw => { dispatched = raw; };
    window.tvPlaybackNavigationFinished = outcome => {
        const raw = dispatched;
        dispatched = null;
        const canceledManual = outcome?.failed ? state.manual : null;
        setTimeout(() => window.tvPlaybackTransportSettled(raw, outcome, canceledManual), 0);
    };

    // Settle the backend request captured at dispatch, independent of any
    // more recent value in the shared input textbox.
    window.tvPlaybackTransportSettled = (raw, outcome, canceledManual) => {
        let intent;
        try { intent = JSON.parse(raw); }
        catch (_) { return; }
        if (intent?.epoch !== state.epoch) return;
        const applied = window.__wfNavigation;
        if (state.pending?.id === intent.request_id) {
            endRequest(!outcome?.failed && applied?.epoch === state.epoch &&
                applied?.request_id === intent.request_id && !applied?.error);
        } else if (state.manual && (state.manual.id === intent.request_id ||
                   state.manual === canceledManual && state.manual.id > intent.request_id)) {
            // A failed request also drops the manual intent queued behind it.
            state.manual = null;
            finishManual();
        }
    };

    panel.addEventListener('toggle', () => {
        if (!panel.open) pause();
        else if (window.__wfNavigation) {
            // Reopening gives a failed initial setup an explicit retry.
            state.error = false;
            window.tvPlaybackAcceptNavigation(window.__wfNavigation);
        }
    });
    // A waiting control ignores the pointer (see CSS), so any press or key in
    // the panel first checks whether the request it waits for was lost.
    for (const type of ['pointerdown', 'keydown']) panel.addEventListener(type, expireLostRequest, true);
    get('start').addEventListener('click', () => {
        if (!canAct('start')) return;
        state.error = false;
        state.mode = 'playing';
        state.lastTickAt = null;
        startAtCursor();
        render();
    });
    get('pause').addEventListener('click', pause);
    // Input on a waiting control is undone. While its own seek is in flight the
    // slider keeps the latest value instead and sends it once that seek lands,
    // so held or repeated arrow keys keep scrubbing.
    get('seek').addEventListener('change', () => {
        const value = Number(get('seek').value);
        if (!canAct('seek')) render();
        else if (manualInFlight()) {
            state.manualSeek = value;
            render();
        } else if (!state.pending) send('playback_seek', value);
        else {
            state.deferred = {seek: value, epoch: state.epoch};
            render();
        }
    });
    get('order').addEventListener('change', () => {
        if (canAct('order')) send('playback_config', 0, {playbackOrder: get('order').value});
        else render();
    });
    get('rate').addEventListener('change', () => { if (state.mode === 'playing') schedule(); });
    get('chapter').addEventListener('change', () => {
        if (get('chapter').value !== '' && canAct('chapter')) send('position', Number(get('chapter').value));
        get('chapter').value = '';
    });
    get('previous-chapters').addEventListener('click', () => {
        if (canAct('previous-chapters')) {
            send('playback_chapters', Math.max(0, state.frame.window.offset - state.frame.window.limit));
        }
    });
    get('next-chapters').addEventListener('click', () => {
        if (canAct('next-chapters')) send('playback_chapters', state.frame.window.offset + state.frame.window.limit);
    });
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    window.addEventListener('pagehide', pause);
    document.addEventListener('trajviz:language', render);
    document.addEventListener('click', (event) => {
        const replaceSource = event.target.closest?.(
            '#tv-load-btn, #analysis-bundle-open, #library-open-session, #live-source-refresh, #live-source-accept');
        if (replaceSource) {
            expireLostRequest();
            pause();
            const button = replaceSource.matches('button') ? replaceSource : replaceSource.querySelector('button');
            if (state.pending && button && !button.disabled) {
                event.preventDefault();
                event.stopImmediatePropagation();
                state.deferred = {replaceSource: button, epoch: state.epoch};
            }
            return;
        }
        const target = event.target.closest?.('.wf-navigation-controls, .wf-toolbar, [role=tab]');
        if (target) pause();
    }, true);
    document.addEventListener('input', (event) => {
        if (event.target.closest?.('.wf-toolbar-search, #wf-filter-hidden')) pause();
    }, true);
    if (window.__wfNavigation) window.tvPlaybackAcceptNavigation(window.__wfNavigation);
    else render();
}
"""


def _labelled(element: str, template: str) -> str:
    return element + " " + attrs(template, attribute="aria-label")


def layout() -> gr.HTML:
    html = (
        f'<style>{CSS}</style><details id="wf-playback-controls"><summary>{text("Recorded playback")}</summary>'
        f'<p>{text("Scrub through recorded steps or play them at up to the selected pace.")}</p>'
        f'<div class="wf-playback-row"><button type="button" id="wf-playback-start" disabled>{text("Play")}</button>'
        f'<button type="button" id="wf-playback-pause" disabled>{text("Pause")}</button>'
        f'<label>{text("Playback order")}'
        + _labelled('<select id="wf-playback-order"', "Playback order")
        + ' disabled><option value="recorded">Source order</option>'
          '<option value="timestamp">Recorded timestamp order</option></select></label>'
        + f'<label>{text("Target steps per second")}'
        + _labelled('<select id="wf-playback-rate"', "Target steps per second")
        + '><option value="0.5">0.5</option><option value="1" selected>1</option><option value="2">2</option></select></label>'
          '</div><div class="wf-playback-row">'
        + _labelled('<input type="range" min="0" max="0" id="wf-playback-seek"', "Playback position")
        + ' disabled><output id="wf-playback-position" aria-live="off">—</output></div>'
          '<div class="wf-playback-row">'
        + _labelled('<select id="wf-playback-chapter"', "Recorded user turns")
        + ' disabled><option value=""></option></select>'
        + f'<button type="button" id="wf-playback-previous-chapters" disabled>{text("Previous turns")}</button>'
        + f'<button type="button" id="wf-playback-next-chapters" disabled>{text("Next turns")}</button></div>'
        + '<p id="wf-playback-timing"></p><p id="wf-playback-status" role="status" aria-live="polite"></p></details>'
    )
    return gr.HTML(html, elem_id="wf-recorded-playback", js_on_load=f"({PLAYBACK_JS})();")


def project(run, steps, state, filter_csv, keyword, selected, kind, intent, *, matching_positions=None):
    """Resolve an ordinal intent and expose one small browser projection."""
    from ..presenters.workflow import filter_workflow_steps
    from ..workflow_playback import (
        WorkflowPlaybackError, build_workflow_playback, build_workflow_playback_index,
        build_workflow_playback_sequence, playback_ordinal_for_position, playback_position_at,
    )

    order = state.get("_playback_order")
    error = False
    offset = state.get("_playback_chapter_offset", 0)
    if kind == "playback_config":
        requested = intent.get("playback_order")
        if requested in ("recorded", "timestamp"):
            order = requested
        else:
            error = True
    if order is None:
        return None, {}, kind, None, kind is not None

    key = (order, filter_csv, keyword)
    try:
        index = state.get("_playback_index")
        if index is None:
            index = build_workflow_playback_index(run)
        sequence = state.get("_playback_sequence")
        if sequence is None or key != state.get("_playback_key"):
            matches = matching_positions
            if matches is None:
                active = [value.strip() for value in (filter_csv or "").split(",") if value.strip()]
                matches = filter_workflow_steps(steps, active, keyword)
            sequence = build_workflow_playback_sequence(index, order=order,
                                                        filter_positions=None if len(matches) == len(steps) else matches)
            offset = 0

        target = None
        if kind == "playback_seek":
            try:
                target = playback_position_at(sequence, intent.get("value"))
            except WorkflowPlaybackError:
                pass
            error = target is None
            if target is not None:
                selected = target
        elif kind == "playback_chapters":
            wanted = intent.get("value")
            if type(wanted) is int and 0 <= wanted <= len(steps):
                offset = wanted
            else:
                error = True

        ordinal = playback_ordinal_for_position(sequence, selected) if selected is not None else None
        report = build_workflow_playback(run, order=order, ordinal=ordinal or 0, offset=offset, limit=20,
                                         index=index, sequence=sequence)
        frame = {name: report[name] for name in ("scope", "order", "cursor", "coverage", "chapters", "window")}
        if ordinal is None:
            frame["cursor"] = {**frame["cursor"], "ordinal": None, "step_position": None,
                               "next_ordinal": None, "previous_ordinal": None,
                               "previous_position": None, "next_position": None,
                               "recorded_timestamp_ms": None, "at_start": False, "at_end": False}
        updated = {"_playback_order": order, "_playback_index": index, "_playback_sequence": sequence,
                   "_playback_key": key, "_playback_chapter_offset": offset}
        action = "playback_tick" if kind == "playback_seek" and intent.get("playback_tick") is True else kind
        return frame, updated, action, target, error
    except WorkflowPlaybackError:
        return None, {}, kind, None, kind is not None
