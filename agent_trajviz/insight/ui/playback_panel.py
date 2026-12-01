"""Browser cadence and bounded Workflow playback controls."""
from __future__ import annotations

import gradio as gr

from ...i18n import attrs, text

CSS = """
#wf-playback-controls{max-width:100%;overflow-wrap:anywhere;padding:8px 12px}
#wf-playback-controls summary{font-weight:650;cursor:pointer}
.wf-playback-row{display:flex;align-items:center;gap:8px 14px;flex-wrap:wrap;margin-top:8px}
.wf-playback-row label{display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap}
.wf-playback-row input[type=range]{min-width:92px;flex:1 1 160px}
.wf-playback-row select{min-width:100px;max-width:100%}
.wf-playback-row button{min-height:32px;padding:3px 9px}
.wf-playback-row button:disabled{opacity:.55}
.wf-playback-row :focus-visible{outline:2px solid var(--ov-accent);outline-offset:2px}
"""

# The next timer is scheduled only after one Workflow navigation has settled.
# During a drain one already-started navigation may commit before Paused.
PLAYBACK_JS = """
() => {
    const panel = document.getElementById('wf-playback-controls');
    if (!panel || panel.dataset.bound) return;
    panel.dataset.bound = 'true';
    const get = (id) => panel.querySelector('#wf-playback-' + id);
    const tr = (message) => window.tvTranslate?.(message) ?? message;
    let state = {epoch: null, frame: null, pending: null, deferred: null, timer: null, mode: 'paused', error: false};

    function setText(node, value) {
        if (node.textContent !== value) node.textContent = value;
    }

    function render() {
        const frame = state.frame;
        const position = frame?.cursor?.ordinal;
        const count = frame?.scope?.matching_steps ?? 0;
        const playable = Boolean(frame && count > 1);
        get('start').disabled = !playable || state.mode !== 'paused' || Boolean(state.pending);
        get('pause').disabled = state.mode !== 'playing';
        get('seek').disabled = !playable || state.mode !== 'paused' || Boolean(state.pending);
        get('seek').max = String(Math.max(0, count - 1));
        get('seek').value = String(position ?? 0);
        setText(get('position'), position == null ? '—' : (position + 1) + ' / ' + count);
        get('order').disabled = !frame || state.mode !== 'paused' || Boolean(state.pending);
        get('order').options[0].textContent = tr('Source order');
        get('order').options[1].textContent = tr('Recorded timestamp order');
        get('order').options[1].disabled = !frame?.coverage?.timestamp_order_available;
        get('order').value = frame?.order?.applied ?? 'recorded';
        setText(get('timing'), frame && !frame.coverage.timestamp_order_available
            ? tr('Comparable recorded timestamps are unavailable for this selection.') : '');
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
        chapter.disabled = !frame?.chapters?.length || state.mode !== 'paused' || Boolean(state.pending);
        get('previous-chapters').disabled = !frame?.window?.offset || Boolean(state.pending);
        get('next-chapters').disabled = !frame?.window?.has_more || Boolean(state.pending);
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

    function send(kind, value, extra = {}) {
        if (state.pending || !state.epoch) return false;
        const request = (window.__wfNavigationSequence || 0) + 1;
        state.pending = {id: request, tick: Boolean(extra.playbackTick), epoch: state.epoch};
        const sent = window.tvNavigateWorkflow?.(kind, value, {playbackControl: true, ...extra});
        if (!sent) state.pending = null;
        render();
        return Boolean(sent);
    }

    function schedule() {
        cancelTimer();
        const next = state.frame?.cursor?.next_ordinal;
        if (state.mode !== 'playing' || state.pending) return;
        if (!panel.open || document.hidden || window.tvActiveMainTab?.() !== 'Workflow' || next == null) {
            pause();
            return;
        }
        state.timer = setTimeout(() => {
            state.timer = null;
            if (!panel.open || document.hidden || window.tvActiveMainTab?.() !== 'Workflow') {
                pause();
                return;
            }
            if (!send('playback_seek', next, {playbackTick: true, replace: true})) {
                state.error = true;
                pause();
            }
        }, 1000 / Number(get('rate').value));
    }

    window.tvPlaybackDeferManual = (kind, value, opts) => {
        if (opts.playbackControl) return false;
        pause();
        if (!state.pending) return false;
        state.deferred = {kind, value, opts, epoch: state.epoch};
        return true;
    };

    window.tvPlaybackAcceptNavigation = (meta) => {
        if (state.epoch !== meta.epoch) {
            cancelTimer();
            state = {epoch: meta.epoch, frame: null, pending: null, deferred: null,
                     timer: null, mode: 'paused', error: false};
        }
        state.frame = meta.playback ?? null;
        render();
        if (panel.open && !state.frame && !state.pending && !state.error && meta.total_steps > 0) {
            send('playback_config', 0, {playbackOrder: 'recorded'});
        }
    };

    window.tvPlaybackTransportSettled = (raw) => {
        let intent;
        try { intent = JSON.parse(raw); }
        catch (_) { return; }
        if (!state.pending || state.pending.id !== intent?.request_id || intent?.epoch !== state.epoch) return;
        const accepted = window.__wfNavigation?.epoch === state.epoch &&
            window.__wfNavigation?.request_id === state.pending.id && !window.__wfNavigation?.error;
        state.pending = null;
        if (!accepted) state.error = true;
        if (state.mode === 'draining' || !accepted) state.mode = 'paused';
        const deferred = state.deferred;
        state.deferred = null;
        render();
        if (deferred && deferred.epoch === state.epoch && !document.hidden) {
            if (deferred.replaceSource) {
                if (deferred.replaceSource.isConnected && !deferred.replaceSource.disabled) deferred.replaceSource.click();
            } else if (window.tvActiveMainTab?.() === 'Workflow' &&
                    (deferred.opts.generation == null || deferred.opts.generation === window.__tvWorkflowRequest)) {
                window.tvNavigateWorkflow?.(deferred.kind, deferred.value, deferred.opts);
            }
        }
        schedule();
    };

    panel.addEventListener('toggle', () => {
        if (!panel.open) pause();
        else if (window.__wfNavigation) window.tvPlaybackAcceptNavigation(window.__wfNavigation);
    });
    get('start').addEventListener('click', () => {
        state.error = false;
        state.mode = 'playing';
        if (state.frame?.cursor?.at_end || state.frame?.cursor?.ordinal == null) {
            if (!send('playback_seek', 0, {playbackTick: true, replace: true})) pause();
        } else schedule();
        render();
    });
    get('pause').addEventListener('click', pause);
    get('seek').addEventListener('change', () => send('playback_seek', Number(get('seek').value)));
    get('order').addEventListener('change', () => send('playback_config', 0, {playbackOrder: get('order').value}));
    get('rate').addEventListener('change', () => { if (state.mode === 'playing') schedule(); });
    get('chapter').addEventListener('change', () => {
        if (get('chapter').value !== '') send('position', Number(get('chapter').value));
        get('chapter').value = '';
    });
    get('previous-chapters').addEventListener('click', () =>
        send('playback_chapters', Math.max(0, state.frame.window.offset - state.frame.window.limit)));
    get('next-chapters').addEventListener('click', () =>
        send('playback_chapters', state.frame.window.offset + state.frame.window.limit));
    document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
    window.addEventListener('pagehide', pause);
    document.addEventListener('trajviz:language', render);
    document.addEventListener('click', (event) => {
        const replaceSource = event.target.closest?.(
            '#tv-load-btn, #analysis-bundle-open, #library-open-session, #live-source-refresh, #live-source-accept');
        if (replaceSource) {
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
        f'<p>{text("Scrub through recorded steps or play them at a fixed review speed.")}</p>'
        f'<div class="wf-playback-row"><button type="button" id="wf-playback-start" disabled>{text("Play")}</button>'
        f'<button type="button" id="wf-playback-pause" disabled>{text("Pause")}</button>'
        f'<label>{text("Playback order")}'
        + _labelled('<select id="wf-playback-order"', "Playback order")
        + ' disabled><option value="recorded">Source order</option>'
          '<option value="timestamp">Recorded timestamp order</option></select></label>'
        + f'<label>{text("Steps per second")}'
        + _labelled('<select id="wf-playback-rate"', "Steps per second")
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


def project(run, steps, state, filter_csv, keyword, selected, kind, intent):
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
