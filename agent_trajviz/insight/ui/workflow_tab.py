"""Workflow tab: filter chips, TOC, step cards, and client JS."""

from __future__ import annotations

from dataclasses import dataclass
import json
from uuid import uuid4

import gradio as gr

from ..presenters.workflow import (
    DETAIL_PLACEHOLDER,
    FILTER_CHIPS_DEFAULT,
    build_workflow_page,
    prepare_workflow_page,
)
from ..rendering import AGENT_ALL_FILTER, render_filter_chips, workflow_agent_chip_options
from ..session import LoadedSession
from . import artifacts_panel, bookmarks_panel, execution_panel, playback_panel, review_extract_panel, review_notes_panel
from .shared import SharedState, is_latest_run, safe_callback

WORKFLOW_JS = r"""
                            /* Filter chip click handler (delegated, survives re-renders) */
                            window.__syncWorkflowFilters = function(bar) {
                                if (!bar) return;
                                var active = Array.from(bar.querySelectorAll('.filter-chip.chip-active'))
                                    .map(function(c) { return c.dataset.filter; });
                                if (typeof window.tvSetGradioText === 'function') {
                                    window.tvSetGradioText('#wf-filter-hidden', active.join(','));
                                }
                            };
                            window.__setWorkflowChipActive = function(chip, active) {
                                if (!chip) return;
                                chip.classList.toggle('chip-active', active);
                                chip.setAttribute('aria-pressed', active ? 'true' : 'false');
                            };
                            window.__updateWorkflowFilterQuery = function(root) {
                                if (!root) return;
                                var roles = Array.from(root.querySelectorAll(
                                    '[data-filter-group="role"].chip-active'
                                )).map(function(c) {
                                    return window.tvTranslate?.(c.dataset.filter) || c.dataset.filter;
                                });
                                var features = Array.from(root.querySelectorAll(
                                    '[data-filter-group="feature"].chip-active'
                                )).map(function(c) { return c.dataset.filter; });
                                var query = root.querySelector('#wf-filter-query');
                                if (!query) return;
                                var tr = window.tvTranslate || function(value) { return value; };
                                var featureText = features.indexOf('All') >= 0
                                    ? tr('All')
                                    : features.map(function(value) { return tr(value); }).join(tr(' or '));
                                var parts = [
                                    tr('Role') + ': ' + roles.join(tr(' or ')),
                                    tr('Step feature') + ': ' + featureText
                                ];
                                var agents = Array.from(root.querySelectorAll(
                                    '[data-filter-group="agent"].chip-active'
                                ));
                                if (root.querySelector('[data-filter-group="agent"]')) {
                                    var agentAll = agents.some(function(c) {
                                        return c.dataset.filter === 'agent:All';
                                    });
                                    var agentText = agentAll
                                        ? tr('All')
                                        : agents.map(function(c) { return c.textContent; }).join(tr(' or '));
                                    parts.push(tr('Agent') + ': ' + agentText);
                                }
                                query.textContent = parts.join(' · ');
                            };
                            if (!window.__tvWorkflowLanguageBound) {
                                window.__tvWorkflowLanguageBound = true;
                                document.addEventListener('trajviz:language', function() {
                                    document.querySelectorAll('#wf-filter-bar').forEach(function(root) {
                                        window.__updateWorkflowFilterQuery(root.parentElement || root);
                                    });
                                });
                            }
                            var initialFilterBar = document.getElementById('wf-filter-bar');
                            if (initialFilterBar) {
                                window.__updateWorkflowFilterQuery(initialFilterBar.parentElement || initialFilterBar);
                            }
                            /* Pure chip state machine, unit-tested in
                               tests/test_workflow_filtering.py by executing this
                               exact source in Node. Keep it DOM-free. */
                            /* __WF_CHIP_STATE_BEGIN__ */
                            window.__wfComputeChipState = function(state, action) {
                                var cloneFlags = function(src) {
                                    var out = {};
                                    Object.keys(src).forEach(function(k) { out[k] = !!src[k]; });
                                    return out;
                                };
                                var roles = cloneFlags(state.roles);
                                var features = cloneFlags(state.features);
                                var agents = cloneFlags(state.agents);
                                var rejected = false;
                                var toggleExclusiveAll = function(group, allKey, name) {
                                    if (name === allKey) {
                                        Object.keys(group).forEach(function(k) { group[k] = (k === allKey); });
                                        return;
                                    }
                                    group[name] = !group[name];
                                    group[allKey] = false;
                                    var anySpecific = Object.keys(group).some(function(k) {
                                        return k !== allKey && group[k];
                                    });
                                    if (!anySpecific) {
                                        group[allKey] = true;
                                    }
                                };
                                if (action.type === 'reset') {
                                    Object.keys(roles).forEach(function(k) { roles[k] = true; });
                                    Object.keys(features).forEach(function(k) { features[k] = (k === 'All'); });
                                    Object.keys(agents).forEach(function(k) { agents[k] = (k === 'agent:All'); });
                                } else if (action.group === 'role') {
                                    var activeRoles = Object.keys(roles).filter(function(k) { return roles[k]; });
                                    if (roles[action.name] && activeRoles.length === 1) {
                                        /* Refuse to deselect the last active role. */
                                        rejected = true;
                                    } else {
                                        roles[action.name] = !roles[action.name];
                                    }
                                } else if (action.group === 'feature') {
                                    toggleExclusiveAll(features, 'All', action.name);
                                } else if (action.group === 'agent') {
                                    toggleExclusiveAll(agents, 'agent:All', action.name);
                                }
                                return {roles: roles, features: features, agents: agents, rejected: rejected};
                            };
                            /* __WF_CHIP_STATE_END__ */
                            window.__wfChipGroups = [
                                ['role', 'roles'],
                                ['feature', 'features'],
                                ['agent', 'agents']
                            ];
                            window.__wfReadChipState = function(bar) {
                                var state = {roles: {}, features: {}, agents: {}};
                                window.__wfChipGroups.forEach(function(pair) {
                                    var group = pair[0];
                                    var key = pair[1];
                                    bar.querySelectorAll('[data-filter-group="' + group + '"]').forEach(function(c) {
                                        state[key][c.dataset.filter] = c.classList.contains('chip-active');
                                    });
                                });
                                return state;
                            };
                            window.__wfApplyChipState = function(bar, state) {
                                window.__wfChipGroups.forEach(function(pair) {
                                    var group = pair[0];
                                    var key = pair[1];
                                    bar.querySelectorAll('[data-filter-group="' + group + '"]').forEach(function(c) {
                                        window.__setWorkflowChipActive(c, !!state[key][c.dataset.filter]);
                                    });
                                });
                            };
                            if (!window.__wfChipHandlerAttached) {
                                window.__wfChipHandlerAttached = true;
                                document.addEventListener('click', function(e) {
                                    var chip = e.target.closest('.filter-chip');
                                    var reset = e.target.closest('[data-wf-action="reset-filters"]');
                                    if (!chip && !reset) return;
                                    var root = (chip || reset).closest('#wf-filter-chips');
                                    if (!root) return;
                                    var bar = root.querySelector('#wf-filter-bar');
                                    if (!bar) return;
                                    var action = reset
                                        ? {type: 'reset'}
                                        : {type: 'toggle', group: chip.dataset.filterGroup, name: chip.dataset.filter};
                                    var next = window.__wfComputeChipState(
                                        window.__wfReadChipState(bar), action
                                    );
                                    if (next.rejected) {
                                        var roleGroup = chip.closest('.filter-group');
                                        if (roleGroup) {
                                            roleGroup.classList.remove('filter-group-attention');
                                            void roleGroup.offsetWidth;
                                            roleGroup.classList.add('filter-group-attention');
                                            window.setTimeout(function() {
                                                roleGroup.classList.remove('filter-group-attention');
                                            }, 900);
                                        }
                                        return;
                                    }
                                    window.__wfApplyChipState(bar, next);
                                    window.__updateWorkflowFilterQuery(root);
                                    window.__syncWorkflowFilters(bar);
                                });
                            }

                            /* Detail tab click handler (delegated, survives detail HTML replacement) */
                            if (!window.__dpTabHandlerAttached) {
                                window.__dpTabHandlerAttached = true;
                                document.addEventListener('click', function(e) {
                                    var tab = e.target.closest('.dp-tab');
                                    if (!tab) return;
                                    var panel = tab.closest('.dp-panel');
                                    if (!panel) return;
                                    panel.querySelectorAll('.dp-tab').forEach(function(x) {
                                        x.classList.remove('dp-tab-active');
                                    });
                                    panel.querySelectorAll('.dp-tab-content').forEach(function(x) {
                                        x.classList.remove('dp-tab-visible');
                                    });
                                    tab.classList.add('dp-tab-active');
                                    var content = panel.querySelector(
                                        '[data-tab-content="' + tab.dataset.tab + '"]'
                                    );
                                    if (content) content.classList.add('dp-tab-visible');
                                });
                            }

                            /* Server-owned selection: source coordinates never depend on mounted cards. */
                            window.__wfPendingNavigation = window.__wfPendingNavigation || {};
                            window.__wfNavigationSequence = window.__wfNavigationSequence || 0;
                            window.tvNavigateWorkflow = function(kind, value, opts) {
                                if (!['position', 'index', 'playback_config', 'playback_seek', 'playback_chapters'].includes(kind)) return false;
                                if (!Number.isSafeInteger(value) || value < 0) return false;
                                var meta = window.__wfNavigation;
                                if (!meta || !meta.epoch) return false;
                                opts = opts || {};
                                if (window.tvPlaybackDeferManual?.(kind, value, opts)) return true;
                                var seq = ++window.__wfNavigationSequence;
                                window.__wfPendingNavigation[seq] = opts;
                                Object.keys(window.__wfPendingNavigation).forEach(function(key) {
                                    if (Number(key) < seq - 32) delete window.__wfPendingNavigation[key];
                                });
                                var sent = window.tvSetGradioText('#wf-navigation-request', JSON.stringify({
                                    epoch: meta.epoch, kind: kind, value: value, request_id: seq,
                                    playback_order: opts.playbackOrder, playback_tick: opts.playbackTick === true || undefined
                                }));
                                if (!sent) delete window.__wfPendingNavigation[seq];
                                else if (!opts.playbackControl) window.tvPlaybackManualSent?.(meta.epoch, seq);
                                return Boolean(sent);
                            };
                            function selectCard(card, opts) {
                                if (!card) return false;
                                var position = Number(card.dataset.stepPosition);
                                if (!Number.isSafeInteger(position)) return false;
                                return window.tvNavigateWorkflow('position', position, opts || {});
                            }
                            window.tvSelectWorkflowCard = selectCard;
                            /* Playback scrolls only the card list. scrollIntoView would also scroll
                               the page and carry the playback controls, Pause included, out of view.
                               A card shows only in the part of the list that is on screen. */
                            window.tvRevealWorkflowCardInScroller = function(card, scroller) {
                                var list = card && card.closest(scroller || '.wf-scroll');
                                if (!list) return false;
                                var box = list.getBoundingClientRect(), rect = card.getBoundingClientRect();
                                var top = box.top + (list.clientTop || 0);
                                var shownTop = Math.max(top, 0);
                                var shownBottom = Math.min(top + list.clientHeight, window.innerHeight);
                                if (rect.top >= shownTop && rect.bottom <= shownBottom) return false;
                                list.scrollTop += rect.top - (shownTop < shownBottom ? shownTop : top) - 8;
                                return true;
                            };
                            var stepControl = '.wf-select-step, .toc-entry[data-step-position]';
                            function stepControlGroup(control) {
                                return control.matches('.wf-select-step')
                                    ? '#wf-window .wf-select-step'
                                    : '#wf-toc-container .toc-entry[data-step-position]';
                            }
                            function moveStepControl(control, key) {
                                var buttons = Array.from(document.querySelectorAll(stepControlGroup(control)));
                                var index = buttons.indexOf(control);
                                if (index < 0) return false;
                                var next = {ArrowUp:index - 1, ArrowDown:index + 1, Home:0, End:buttons.length - 1}[key];
                                if (!Number.isInteger(next)) return false;
                                var target = buttons[Math.max(0, Math.min(next, buttons.length - 1))];
                                buttons.forEach(function(button) { button.tabIndex = button === target ? 0 : -1; });
                                target.focus();
                                return true;
                            }
                            /* Gradio patches a changed window in place, node by node, and a selection recentres the
                               window, so a reply can leave focus on a control that now shows another step. Return
                               focus to the step it showed when focused, or to the selection once that step has left
                               the window. This repairs focus; it is no new intent and keeps pending restorations.
                               Focusing the node that already has focus fires no focusin, so a restore or a fallback
                               onto that node records its step directly. */
                            function rememberStepControl(control) {
                                if (!control || !control.matches?.(stepControl)) return;
                                control.__wfFocusedStep = {epoch: window.__wfNavigation?.epoch,
                                    group: stepControlGroup(control), position: Number(control.dataset.stepPosition)};
                            }
                            function realignFocusedStepControl(meta) {
                                var control = document.activeElement;
                                var focused = control && control.__wfFocusedStep;
                                if (!focused || focused.epoch !== meta.epoch || (control.matches(focused.group) &&
                                    Number(control.dataset.stepPosition) === focused.position)) return;
                                var target = [focused.position, meta.selected_position].map(function(position) {
                                    return document.querySelector(focused.group + '[data-step-position="' + position + '"]');
                                }).find(Boolean);
                                if (!target) return;
                                document.querySelectorAll(focused.group).forEach(function(button) {
                                    button.tabIndex = button === target ? 0 : -1;
                                });
                                if (target === control) { rememberStepControl(control); return; }
                                window.__wfSilentFocus = true;
                                try { target.focus({preventScroll: true}); } finally { window.__wfSilentFocus = false; }
                            }
                            if (!window.__wfSelectionEventsAttached) {
                                window.__wfSelectionEventsAttached = true;
                                document.addEventListener('focusin', function(e) { rememberStepControl(e.target); });
                                document.addEventListener('click', function(e) {
                                    var control = e.target.closest(stepControl);
                                    if (control) {
                                        var mode = control.matches('.wf-select-step') ? 'card' : 'toc';
                                        var intent = e.detail === 0 ? window.tvWorkflowFocusIntent?.(mode) : undefined;
                                        selectCard(control, intent);
                                        return;
                                    }
                                    var card = e.target.closest('.wf-card[data-step-position]');
                                    /* In-card controls act alone: a later card request would override the "spawned by #N" chip. */
                                    if (!card || e.target.closest('a,button,input,textarea,summary,.wf-card [onclick]')) return;
                                    selectCard(card);
                                });
                                document.addEventListener('keydown', function(e) {
                                    if (e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey || e.shiftKey) return;
                                    if (typeof window.tvActiveMainTab === 'function' && window.tvActiveMainTab() !== 'Workflow') return;
                                    var control = e.target.matches?.(stepControl) ? e.target : null;
                                    if (control && moveStepControl(control, e.key)) {
                                        e.preventDefault(); return;
                                    }
                                    if (e.key !== 'j' && e.key !== 'k') return;
                                    /* A clicked or keyboard-activated tab keeps focus; j/k mean nothing to it. */
                                    if (e.target.isContentEditable ||
                                        (!control && !e.target.matches?.('[role="tab"]') &&
                                         e.target.closest?.('a,button,input,textarea,select,summary,[contenteditable]'))) return;
                                    var meta = window.__wfNavigation;
                                    if (!meta) return;
                                    var target = e.key === 'j' ? meta.next_position : meta.previous_position;
                                    if (target == null) return;
                                    var mode = control && (control.matches('.wf-select-step') ? 'card' : 'toc');
                                    e.preventDefault();
                                    window.tvNavigateWorkflow('position', target, mode ? window.tvWorkflowFocusIntent?.(mode) : undefined);
                                });
                            }
                            function applyWorkflowNavigation() {
                                var node = document.querySelector('#wf-detail-store [data-wf-navigation]');
                                if (!node) return;
                                var raw = node.dataset.wfNavigation;
                                if (window.__wfAppliedNavigation === raw) return;
                                var meta;
                                try { meta = JSON.parse(raw); } catch (_) { return; }
                                var previous = window.__wfNavigation;
                                window.__wfRetiredEpochs = window.__wfRetiredEpochs || [];
                                if (window.__wfRetiredEpochs.indexOf(meta.epoch) >= 0) return;
                                var newLoad = !previous || previous.epoch !== meta.epoch;
                                if (newLoad && previous) {
                                    window.__wfRetiredEpochs.push(previous.epoch);
                                    window.__wfRetiredEpochs = window.__wfRetiredEpochs.slice(-32);
                                }
                                if (!newLoad && (meta.request_id < previous.request_id ||
                                    (meta.request_id === previous.request_id && meta.render_revision < previous.render_revision))) return;
                                window.__wfAppliedNavigation = raw;
                                window.__wfNavigation = meta;
                                window.__wfNavigationSequence = Math.max(window.__wfNavigationSequence, meta.request_id);
                                window.__wfSelectedPosition = meta.selected_position;
                                window.__wfSelectedStep = meta.location_kind === 'index' ? String(meta.location_value) : null;
                                queueMicrotask(() => window.tvPlaybackAcceptNavigation?.(meta));
                                document.querySelectorAll('.wf-card[data-step-position]').forEach(function(card) {
                                    var active = Number(card.dataset.stepPosition) === meta.selected_position;
                                    card.classList.toggle('wf-active', active);
                                });
                                /* The window HTML leaves the selection out, so Gradio keeps an unchanged window
                                   mounted with its opened sections: mark the selection and move the one stop here. */
                                var controls = Array.from(document.querySelectorAll('#wf-window .wf-select-step'));
                                var selectedControl = controls.find(function(button) {
                                    return Number(button.dataset.stepPosition) === meta.selected_position;
                                });
                                controls.forEach(function(button) {
                                    button.setAttribute('aria-pressed', String(button === selectedControl));
                                    if (selectedControl) button.tabIndex = button === selectedControl ? 0 : -1;
                                });
                                var options = window.__wfPendingNavigation[meta.request_id];
                                delete window.__wfPendingNavigation[meta.request_id];
                                if (newLoad) {
                                    window.__wfPendingNavigation = {};
                                    var stepHash = /^#(?:step|position)-\d+$/.test(window.location.hash);
                                    var priorCapture = !!window.__wfHasLoadedTrajectory;
                                    if (priorCapture && stepHash) {
                                        var clearedState = Object.assign({}, history.state || {});
                                        delete clearedState.tvWorkflowEpoch;
                                        history.replaceState(clearedState, '', window.location.pathname + window.location.search);
                                    } else if (!priorCapture && meta.total_steps > 0 && stepHash) {
                                        /* Deep link: initial empty state preserves a standalone URL for the first loaded run.
                                           This tab may first render on a later run; the restore checks which run owns it. */
                                        window.tvRestoreWorkflowLocation?.();
                                    }
                                    if (meta.total_steps > 0) window.__wfHasLoadedTrajectory = true;
                                } else if (!meta.error && meta.selected_position != null &&
                                    (options || meta.action === 'step' || meta.action === 'go') &&
                                    !['playback_config', 'playback_chapters'].includes(meta.action)) {
                                    var staleOptions = options && options.generation != null && options.generation !== window.__tvWorkflowRequest;
                                    var workflowActive = typeof window.tvActiveMainTab !== 'function' || window.tvActiveMainTab() === 'Workflow';
                                    if (staleOptions || !workflowActive) { realignFocusedStepControl(meta); return; }
                                    options = Object.assign({}, options || {}, {epoch:meta.epoch});
                                    window.tvRecordWorkflowLocation?.(meta.location_kind, meta.location_value, options);
                                    var card = document.querySelector('.wf-card[data-step-position="' + meta.selected_position + '"]');
                                    if (card && !meta.selected_hidden) {
                                        // Follow jumps and playback within the step list without moving page focus.
                                        var entry = document.querySelector('#wf-toc-container .toc-entry[data-step-position="' +
                                            meta.selected_position + '"]');
                                        window.tvRevealWorkflowCardInScroller(entry, '.wf-toc-sidebar');
                                        if (options.playbackControl) window.tvRevealWorkflowCardInScroller(card);
                                        else if (window.tvFocusWorkflowCard) window.tvFocusWorkflowCard(card, {select:false, focusTarget:options.focusTarget});
                                        else card.scrollIntoView({block:'nearest', behavior:'auto'});
                                    }
                                    var detailPanel = document.querySelector('#wf-detail-panel')?.closest('.detail-panel');
                                    if (detailPanel) detailPanel.scrollTop = 0;
                                    var newerPending = Object.keys(window.__wfPendingNavigation).some(
                                        function(key) { return Number(key) > meta.request_id; }
                                    );
                                    if (!newerPending) rememberStepControl(window.tvRestoreWorkflowFocus?.(options, card));
                                }
                                realignFocusedStepControl(meta);
                                if (newLoad || previous.selected_position !== meta.selected_position) {
                                    document.dispatchEvent(new CustomEvent('trajviz:selection', {detail:{
                                        epoch:meta.epoch, step_position:meta.selected_position,
                                        workflow_index:meta.location_kind === 'index' ? meta.location_value : null
                                    }}));
                                }
                            }
                            /* Observe only the small response slot; never walk every card/detail on body mutations. */
                            (function attachWorkflowResponseObserver(attempt) {
                                var root = document.getElementById('wf-detail-store');
                                if (!root) {
                                    if (attempt < 40) setTimeout(function() {attachWorkflowResponseObserver(attempt+1);}, 100);
                                    return;
                                }
                                if (!root.__wfNavigationObserver) {
                                    root.__wfNavigationObserver = new MutationObserver(applyWorkflowNavigation);
                                    root.__wfNavigationObserver.observe(root, {childList:true, subtree:true, attributes:true});
                                }
                                applyWorkflowNavigation();
                            })(0);
                            """

# The Workflow tab renders lazily, so WORKFLOW_JS misses loads made before the tab first
# opens. This record stays mounted, sees every load, and keeps the page's first loaded
# recording, which owns the page's opening #position/#step link (tvRestoreWorkflowLocation).
LOAD_RECORD_JS = r"""
var observer = new MutationObserver(record);
function record() {
    var node = element.querySelector('[data-wf-loaded-epoch]');
    if (node && !window.__wfFirstEpoch) window.__wfFirstEpoch = node.dataset.wfLoadedEpoch;
    if (window.__wfFirstEpoch) observer.disconnect();
}
observer.observe(element, {childList: true, subtree: true, attributes: true});
record();
"""


def new_load_record() -> gr.HTML:
    """Hidden record of each load's Workflow epoch. Mount it outside the lazily rendered tab."""
    return gr.HTML("", elem_id="wf-load-record", js_on_load=LOAD_RECORD_JS)


@dataclass
class WorkflowRefs:
    wf_toc_toggle: gr.Button
    wf_view_mode: gr.Radio
    wf_filter_chips_html: gr.HTML
    wf_search: gr.Textbox
    wf_filter_hidden: gr.Textbox
    wf_count_html: gr.HTML
    toc_html: gr.HTML
    workflow_html: gr.HTML
    detail_html: gr.HTML
    detail_store: gr.HTML
    navigation_state: gr.State
    navigation_request: gr.Textbox
    previous_window: gr.Button
    next_window: gr.Button
    previous_step: gr.Button
    next_step: gr.Button
    reveal_step: gr.Button
    position: gr.Number
    go: gr.Button
    wf_load_record: gr.HTML
    execution: execution_panel.ExecutionRefs
    review_notes: review_notes_panel.NotesRefs
    artifacts: artifacts_panel.ArtifactRefs
    review_extract: review_extract_panel.ExtractRefs
    bookmarks: bookmarks_panel.BookmarkRefs


def layout(wf_load_record: gr.HTML) -> WorkflowRefs:
    """Workflow tab components; *wf_load_record* comes from `new_load_record`, mounted outside the tab."""
    with gr.TabItem("Workflow"):
        with gr.Row(equal_height=False, elem_classes=["wf-toolbar"]):
            wf_toc_toggle = gr.Button("TOC", variant="secondary", size="sm", scale=0, min_width=56, elem_classes=["wf-toc-btn"])
            wf_view_mode = gr.Radio(
                ["Cards", "Expanded"], value="Cards", label="View", scale=0, min_width=168,
                info="Expanded shows bounded step content inline",
                elem_classes=["wf-view-mode"],
            )
            wf_filter_chips_html = gr.HTML(render_filter_chips(), elem_id="wf-filter-chips")
            wf_search = gr.Textbox(
                label="Search", placeholder="Filter by keyword...", scale=1, min_width=0,
                elem_classes=["wf-toolbar-search"],
            )
        # Mounted bridges are hidden with local CSS, so JS can dispatch input events.
        wf_filter_hidden = gr.Textbox(
            value=",".join(FILTER_CHIPS_DEFAULT), visible=True, elem_id="wf-filter-hidden",
        )
        navigation_request = gr.Textbox(value="", label="Workflow navigation request", visible=True, elem_id="wf-navigation-request")
        navigation_state = gr.State(None)
        wf_count_html = gr.HTML("", elem_id="wf-window-count")
        with gr.Row(equal_height=False, elem_classes=["wf-navigation-controls"]):
            previous_window = gr.Button("Previous window", size="sm", interactive=False, scale=0, min_width=110)
            next_window = gr.Button("Next window", size="sm", interactive=False, scale=0, min_width=96)
            previous_step = gr.Button("Previous step", size="sm", interactive=False, scale=0, min_width=100)
            next_step = gr.Button("Next step", size="sm", interactive=False, scale=0, min_width=88)
            reveal_step = gr.Button("Reveal selected step", size="sm", interactive=False, scale=0, min_width=136)
            position = gr.Number(
                label="Workflow position", show_label=False, value=0, precision=0, minimum=0,
                scale=0, min_width=88, container=False, elem_classes=["wf-position-input"],
            )
            go = gr.Button("Go to step", size="sm", variant="secondary", scale=0, min_width=90)
        playback_panel.layout()
        with gr.Row(equal_height=False, elem_id="wf-window-layout"):
            with gr.Column(scale=0, min_width=178):
                toc_html = gr.HTML("", elem_id="wf-toc-container")
            with gr.Column(scale=3, min_width=400):
                workflow_html = gr.HTML("<div></div>", elem_id="wf-window", js_on_load=WORKFLOW_JS)
            with gr.Column(scale=2, min_width=300, elem_classes=["detail-panel"]):
                detail_html = gr.HTML(DETAIL_PLACEHOLDER, elem_id="wf-detail-panel")
        # Small navigation response only; no hidden all-step content or source data.
        detail_store = gr.HTML("", elem_id="wf-detail-store")
        with gr.Column(elem_classes=["wf-secondary-tools"]):
            gr.HTML(
                "<div class='tv-sub-section-heading'>Investigation &amp; review tools</div>",
                elem_id="wf-tools-heading",
            )
            execution = execution_panel.layout()
            bookmarks = bookmarks_panel.layout()
            review_notes = review_notes_panel.layout()
            artifacts = artifacts_panel.layout()
            review_extract = review_extract_panel.layout()
    return WorkflowRefs(
        wf_toc_toggle, wf_view_mode, wf_filter_chips_html, wf_search, wf_filter_hidden,
        wf_count_html, toc_html, workflow_html, detail_html, detail_store,
        navigation_state, navigation_request, previous_window, next_window,
        previous_step, next_step, reveal_step, position, go, wf_load_record,
        execution, review_notes, artifacts, review_extract, bookmarks,
    )


def load_slots(refs: WorkflowRefs) -> dict:
    """Named components filled atomically with each new load or clear."""
    return {
        **execution_panel.load_slots(refs.execution),
        **review_notes_panel.load_slots(refs.review_notes),
        **artifacts_panel.load_slots(refs.artifacts),
        **review_extract_panel.load_slots(refs.review_extract),
        **bookmarks_panel.load_slots(refs.bookmarks),
        **{key: getattr(refs, key) for key in (
            "wf_view_mode", "wf_filter_chips_html", "wf_filter_hidden", "wf_search",
            "wf_count_html", "toc_html", "workflow_html", "detail_store", "detail_html",
            "navigation_state", "navigation_request", "previous_window", "next_window",
            "previous_step", "next_step", "reveal_step", "position", "wf_load_record",
        )},
    }


def _page_outputs(page: dict) -> dict:
    state = page["navigation_state"]
    return {
        "workflow_html": page["workflow_html"], "wf_count_html": page["wf_count_html"],
        "toc_html": page["toc_html"], "detail_html": page["detail_html"],
        "detail_store": page["navigation_response"], "navigation_state": state,
        "previous_window": gr.update(interactive=state["previous_offset"] is not None),
        "next_window": gr.update(interactive=state["next_offset"] is not None),
        "previous_step": gr.update(interactive=state["previous_position"] is not None),
        "next_step": gr.update(interactive=state["next_position"] is not None),
        "reveal_step": gr.update(interactive=state["selected_hidden"]),
        "position": state["selected_position"] if state["selected_position"] is not None else 0,
    }


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    """Initial bounded Workflow window over the complete loaded trajectory."""
    del dark, banner
    steps = session.run._analysis.steps if session and session.run else session.steps if session else []
    options = workflow_agent_chip_options(steps)
    active = list(FILTER_CHIPS_DEFAULT) + ([AGENT_ALL_FILTER] if options else [])
    selected = next((i for i, step in enumerate(steps) if step.get("role") == "assistant"), 0 if steps else None)
    epoch = uuid4().hex
    page = build_workflow_page(
        steps, epoch=epoch, filter_csv=",".join(active), selected_position=selected,
        center_selection=True,
    )
    return {
        **execution_panel.pack_load(session),
        **review_notes_panel.pack_load(session.run if session else None, page["navigation_state"]),
        **artifacts_panel.pack_load(session.run if session else None),
        **review_extract_panel.pack_load(session.run if session else None),
        **bookmarks_panel.pack_load(session.run if session else None),
        **_page_outputs(page), "wf_view_mode": "Cards", "wf_filter_chips_html": render_filter_chips(active, agent_options=options),
        "wf_filter_hidden": ",".join(active), "wf_search": "", "navigation_request": "",
        # A cleared or empty load shows no recording, so it never becomes the page's first.
        "wf_load_record": f'<div data-wf-loaded-epoch="{epoch}" hidden></div>' if steps else "",
    }


def bind(refs: WorkflowRefs, shared: SharedState, *, language=None, load_events=()) -> None:
    """Bind server-owned navigation; browser values are only validated intents."""
    output_names = [
        "workflow_html", "wf_count_html", "toc_html", "detail_html", "detail_store",
        "navigation_state", "previous_window", "next_window", "previous_step", "next_step", "reveal_step", "position",
    ]
    outputs = [getattr(refs, name) for name in output_names]
    inputs = [shared.state_run, refs.navigation_state, refs.wf_filter_hidden, refs.wf_search, refs.toc_html, refs.wf_view_mode]

    def update(run, state, filter_csv, keyword, current_toc, view_mode, *, intent=None, action="filter", request=None):
        if run is None or not isinstance(state, dict) or not is_latest_run(getattr(request, "session_hash", None), run):
            return tuple(gr.skip() for _ in outputs)
        state = dict(state)
        steps = run._analysis.steps
        selected, offset = state.get("selected_position"), state.get("offset", 0)
        center, error = action == "filter", False
        request_id = state.get("request_id", 0)
        playback_kind = None
        if action == "navigate":
            if not isinstance(intent, dict) or intent.get("epoch") != state.get("epoch"):
                return tuple(gr.skip() for _ in outputs)
            seq = intent.get("request_id")
            if type(seq) is not int or seq <= request_id:
                return tuple(gr.skip() for _ in outputs)
            request_id = seq
        query = prepare_workflow_page(steps, filter_csv, keyword, state.get("_workflow_page_query"))
        if action == "navigate":
            kind = intent.get("kind")
            if kind in ("playback_config", "playback_seek", "playback_chapters"):
                playback_kind = kind
            else:
                target = query.resolve(kind, intent.get("value"))
                if target is None:
                    error = True
                else:
                    selected, center = target, True
        elif action in {"previous_window", "next_window"}:
            offset = state.get("previous_offset" if action == "previous_window" else "next_offset")
            if offset is None:
                return tuple(gr.skip() for _ in outputs)
        elif action in {"previous_step", "next_step"}:
            selected = state.get("previous_position" if action == "previous_step" else "next_position")
            if selected is None:
                return tuple(gr.skip() for _ in outputs)
            center, action = True, "step"
        elif action == "go":
            selected_target = query.resolve("position", intent)
            if selected_target is None:
                error = True
            else:
                selected, center = selected_target, True
        elif action == "reveal":
            center = True
        projection, playback_state, playback_action, target, playback_error = playback_panel.project(
            run, steps, state, filter_csv, keyword, selected, playback_kind, intent, matching_positions=query.positions,
        )
        if playback_action:
            action = playback_action
            error = playback_error
            if target is not None:
                selected, center = target, True
        page = build_workflow_page(
            steps, epoch=state["epoch"], filter_csv=filter_csv, keyword=keyword,
            selected_position=selected, offset=offset, center_selection=center,
            # Selecting a row the window already shows keeps the window, so unchanged card and TOC
            # markup leaves the mounted list, its scroll position and opened Expanded details alone.
            keep_window=action in {"navigate", "step", "go"},
            expanded=str(view_mode) == "Expanded", current_toc=current_toc,
            request_id=request_id, action=action, error=error, render_revision=state.get("render_revision", 0) + 1,
            query=query,
        )
        if not is_latest_run(getattr(request, "session_hash", None), run):
            return tuple(gr.skip() for _ in outputs)
        if projection is not None:
            from ..presenters.workflow import render_navigation_response

            meta = {**page["navigation_state"], "playback": projection}
            page["navigation_response"] = render_navigation_response(meta)
            page["navigation_state"] = {**meta, **playback_state}
        packed = _page_outputs(page)
        packed["navigation_state"]["_workflow_page_query"] = query
        return tuple(packed[name] for name in output_names)

    @safe_callback("Workflow navigation")
    def navigate(run, state, filter_csv, keyword, current_toc, view_mode, message, request: gr.Request):
        try:
            intent = json.loads(message) if isinstance(message, str) and len(message) <= 2_000 else None
        except (ValueError, TypeError):
            intent = None
        return update(run, state, filter_csv, keyword, current_toc, view_mode, intent=intent, action="navigate", request=request)

    @safe_callback("Workflow filter")
    def do_filter_workflow(run, state, filter_csv, keyword, current_toc, view_mode, request: gr.Request):
        return update(run, state, filter_csv, keyword, current_toc, view_mode, request=request)

    @safe_callback("Workflow contents")
    def on_toc_toggle(current_toc):
        if not current_toc:
            return current_toc
        if "toc-hidden" in current_toc:
            return current_toc.replace("toc-hidden", "").strip()
        return current_toc.replace("wf-toc-sidebar", "wf-toc-sidebar toc-hidden")

    refs.wf_toc_toggle.click(fn=on_toc_toggle, inputs=[refs.toc_html], outputs=[refs.toc_html])
    event_options = {"concurrency_id": "workflow-navigation", "concurrency_limit": 1, "trigger_mode": "always_last"}
    navigation_event = refs.navigation_request.change(
        fn=navigate, inputs=[*inputs, refs.navigation_request], outputs=outputs,
        api_name="workflow_navigate", **event_options, js=(
            "(...inputs) => { window.tvPlaybackNavigationDispatched?.(inputs.at(-1)); return inputs; }"
        ),
    )
    # Gradio 6's frontend runs .then dependents only after a run succeeds. After
    # a run raises it runs only .failure dependents, and it drops any run that
    # always_last deferred behind the failed one. Each outcome settles playback.
    # Gradio 6.14 requires an explicit None to register a JavaScript-only hook.
    navigation_event.then(fn=None, outputs=None, api_name=False, queue=False, js=(
        "() => { window.tvPlaybackNavigationFinished?.(); return []; }"
    ))
    navigation_event.failure(fn=None, outputs=None, api_name=False, queue=False, js=(
        "() => { window.tvPlaybackNavigationFinished?.({failed: true}); return []; }"
    ))
    for component in (refs.wf_view_mode, refs.wf_filter_hidden, refs.wf_search):
        component.change(fn=do_filter_workflow, inputs=inputs, outputs=outputs, **event_options)

    def toolbar_navigation(button, action, fn, *, action_inputs=inputs, action_outputs=outputs):
        name = json.dumps(action)
        event = button.click(
            fn=fn, inputs=action_inputs, outputs=action_outputs, **event_options,
            js=f"(...inputs) => {{ window.tvPlaybackToolbarStarted?.({name}); return inputs; }}",
        )
        settled = f"() => {{ setTimeout(() => window.tvPlaybackToolbarSettled?.({name}), 0); return []; }}"
        for hook in (event.then, event.failure):
            hook(fn=None, outputs=None, api_name=False, queue=False, js=settled)

    def bind_action(button, action):
        @safe_callback("Workflow navigation")
        def move(run, state, filter_csv, keyword, current_toc, view_mode, request: gr.Request):
            return update(run, state, filter_csv, keyword, current_toc, view_mode, action=action, request=request)
        toolbar_navigation(button, action, move)

    for button, action in ((refs.previous_window, "previous_window"), (refs.next_window, "next_window"),
                           (refs.previous_step, "previous_step"), (refs.next_step, "next_step")):
        bind_action(button, action)

    @safe_callback("Workflow navigation")
    def go(run, state, filter_csv, keyword, current_toc, view_mode, position, request: gr.Request):
        return update(run, state, filter_csv, keyword, current_toc, view_mode, intent=position, action="go", request=request)
    toolbar_navigation(refs.go, "go", go, action_inputs=[*inputs, refs.position])

    @safe_callback("Workflow navigation")
    def reveal(run, state, filter_csv, keyword, current_toc, view_mode, request: gr.Request):
        if run is None or not isinstance(state, dict) or not is_latest_run(getattr(request, "session_hash", None), run):
            return tuple(gr.skip() for _ in range(len(outputs) + 3))
        steps = run._analysis.steps
        options = workflow_agent_chip_options(steps)
        active = list(FILTER_CHIPS_DEFAULT) + ([AGENT_ALL_FILTER] if options else [])
        result = update(run, state, ",".join(active), "", current_toc, view_mode, action="reveal", request=request)
        return (*result, ",".join(active), "", render_filter_chips(active, agent_options=options))
    toolbar_navigation(
        refs.reveal_step, "reveal", reveal,
        action_outputs=[*outputs, refs.wf_filter_hidden, refs.wf_search, refs.wf_filter_chips_html],
    )
    review_notes_panel.bind(refs.review_notes, shared, refs.navigation_state, language=language, load_events=load_events)
    field_language = language if language is not None else gr.State("en")
    artifacts_panel.bind(refs.artifacts, shared, refs.navigation_state, field_language)
    review_extract_panel.bind(refs.review_extract, shared, refs.navigation_state, field_language, load_events)
    bookmarks_panel.bind(refs.bookmarks, shared, refs.navigation_state, field_language, load_events)
