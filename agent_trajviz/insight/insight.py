"""Gradio UI for TrajViz — Blocks composer."""

from __future__ import annotations

from typing import TYPE_CHECKING

import gradio as gr

from ..i18n.ui import bind_language, presentation

from .llm_config import load_env_files
from .charts.activity import (
    FILE_INTERACTION_CHROME_PX,
    FILE_INTERACTION_MIN_HEIGHT,
    FILE_INTERACTION_ROW_PX,
)
from .styles import APP_CSS
from .ui import (
    analysis_bundle_panel,
    attribution_tab,
    awe_tab,
    charges_panel,
    comparison_tab,
    execution_panel,
    live,
    overview_tab,
    patterns_tab,
    prompt_tab,
    raw_tab,
    sidebar,
    settings,
    tasks_tab,
    trajectory_inspection,
    upload,
    usage_latency_panel,
    views_tab,
    workflow_tab,
)
from .ui.load import bind_load, merge_load_slots
from .ui.shared import SharedState

if TYPE_CHECKING:
    from .live_source import LiveSource

# Gradio 6 moved `css`/`head` from the Blocks constructor to `launch()` (passing
# them to gr.Blocks is warned about and silently dropped), so `build_ui()` is
# deliberately unstyled and every embedder must spread this at launch — without
# it the page is served bare, including the light-mode pinning below.
LAUNCH_PRESENTATION = presentation({
    "css": APP_CSS + overview_tab.CSS + awe_tab.CSS + prompt_tab.CSS + live.CSS,
    "head": '<meta name="color-scheme" content="light">',
    # The application has its own Settings panel; avoid a second settings menu.
    "footer_links": ["gradio"],
})


def build_ui(*, allow_server_paths: bool = True, library_path: str | None = None,
             live_source: LiveSource | None = None) -> gr.Blocks:
    """Build the full Gradio Blocks UI.

    ``allow_server_paths=False`` removes every input that names a path on the
    serving machine (the AWE attribution view's reference-data root), and the
    callbacks ignore such a value even if a client sends one. Launch with it
    whenever the app is reachable from other machines.
    ``library_path`` is an operator-supplied existing local catalog, never a
    browser-provided path. It is disabled when server paths are disallowed.
    ``live_source`` is an optional fixed local read capability. Its
    refresh controls are omitted without inspecting it when server paths are
    disallowed.
    """
    load_env_files()

    # analytics_enabled=False: Gradio otherwise fetches a version check and
    # reports launches to its servers; nothing leaves the machine unasked.
    with gr.Blocks(title="TrajViz", elem_classes=["trajectory-viz"], analytics_enabled=False) as app:
        shared = SharedState(
            state_steps=gr.State([]),
            # Light-only by design: the app.load handler below is the single
            # writer of this State and pins it False, and APP_CSS declares
            # `color-scheme: light`. `dark=` stays threaded through so the
            # `--report --dark` CLI keeps working, and this State is where a
            # future toggle would write (every chart would have to re-render).
            state_dark=gr.State(False),
            state_raw=gr.State({}),
            state_analysis_brief=gr.State(""),
            state_run=gr.State(None),
            state_overview_issues=gr.State([]),
            state_settings=gr.State(None),
        )

        sidebar_refs = sidebar.layout()
        settings_refs = sidebar_refs.settings
        # AWE's saved workspace is hidden on startup. Restore its browser
        # preferences from a component that mounts with the dashboard.
        awe_preferences = awe_tab.preferences_browser_state() if allow_server_paths else None
        configured_library = library_path if allow_server_paths else None
        upload_refs = upload.layout(library_path=configured_library) if configured_library else upload.layout()
        with upload_refs.source_accordion:
            bundle_refs = analysis_bundle_panel.layout()
        live_refs = None
        if live_source is not None and allow_server_paths:
            with upload_refs.upload_accordion:
                live_refs = live.layout(include_family=live_source.includes_family)
        state_awe_mode = gr.State("inspection")
        # Global health strip stays above the main navigation.
        overview_kpi_html = gr.HTML(
            "",
            visible=False,
            elem_classes=["overview-kpi-strip"],
        )
        # Always mounted: the Workflow tab renders lazily and would miss earlier loads.
        workflow_load_record = workflow_tab.new_load_record()
        with gr.Tabs(visible=True, elem_id="main-tabs") as main_tabs:
            overview = overview_tab.layout(overview_kpi_html)
            tasks = tasks_tab.layout()
            patterns = patterns_tab.layout()
            with gr.Tab("AWE", elem_id="awe-workspace"):
                with gr.Row(equal_height=False, elem_classes=["awe-workspace-header"]):
                    # Gradio 6.14 can loop while measuring nested tab buttons.
                    # The native radio keeps both evidence sources accessible by keyboard.
                    awe_source = gr.Radio(
                        [("Trajectory", "inspection"), ("Saved runs & evaluation", "saved")],
                        value="inspection", label="AWE source", show_label=False,
                        container=False, scale=0, min_width=280, elem_id="awe-workspace-source",
                        elem_classes=["awe-source-segmented"],
                    )
                    gr.Markdown(
                        "Inspect the loaded trajectory locally or explore saved evaluation results.",
                        elem_classes=["awe-workspace-subtitle"],
                    )
                with gr.Column(elem_id="awe-trajectory-workspace") as trajectory_workspace:
                    inspection = trajectory_inspection.layout()
                    with (
                        inspection.optional_controls,
                        gr.Accordion("Reference-based attribution (optional)", open=False,
                                     elem_id="awe-reference-attribution"),
                    ):
                        attribution = attribution_tab.layout(allow_server_paths=allow_server_paths, embedded=True)
                with gr.Column(visible=False, elem_id="awe-saved-workspace") as saved_workspace:
                    awe = awe_tab.layout(allow_server_paths=allow_server_paths, embedded=True,
                                         browser_state=awe_preferences)
            comparison = comparison_tab.layout()
            workflow = workflow_tab.layout(workflow_load_record)
            prompt = prompt_tab.layout()
            raw = raw_tab.layout()
            # Only when views were registered (by the application or a plugin).
            views = views_tab.layout()

        sidebar_classes = sidebar_refs.analysis_sidebar.elem_classes

        def _workspace_visibility(run, mode="inspection", is_awe=False):
            native = not (is_awe and mode == "saved")
            loaded = bool(run is not None and run.steps)
            # Keep the chat mounted while saved evaluation hides the sidebar.
            # Remounting an empty Gradio 6.14 chat can lose its message list.
            classes = sidebar_classes if native else [*sidebar_classes, "awe-sidebar-hidden"]
            return (gr.update(visible=native), gr.update(elem_classes=classes),
                    gr.update(visible=native and loaded), gr.update(visible=native and loaded))

        def on_main_tab_select(run, awe_mode, *, tab_label):
            mode = "saved" if awe_mode == "saved" else "inspection"
            visibility = _workspace_visibility(run, mode, is_awe=tab_label == "AWE")
            selection = gr.update(value=mode) if tab_label == "AWE" else gr.skip()
            return (*visibility, selection)

        def on_awe_workspace_select(run, mode):
            mode = "saved" if mode == "saved" else "inspection"
            # A preceding tab selection may still return the old radio value.
            # Reaffirm this event's selection along with its workspace update.
            return (
                mode, *_workspace_visibility(run, mode, is_awe=True),
                gr.update(visible=mode == "inspection"), gr.update(visible=mode == "saved"),
                gr.update(value=mode),
            )

        # The two AWE views retain their own data. Only the saved-run view hides
        # native-session controls; returning to AWE restores the selected view.
        from functools import partial
        workspace_outputs = [upload_refs.upload_accordion, sidebar_refs.analysis_sidebar,
                             overview_kpi_html, upload_refs.summary_area]
        # Re-entry must read the AWE mode after any queued source change.
        workspace_events = {"concurrency_id": "insight-workspace", "concurrency_limit": 1}
        for tab in main_tabs.children:
            if isinstance(tab, gr.Tab):
                tab.select(fn=partial(on_main_tab_select, tab_label=tab.label),
                           inputs=[shared.state_run, state_awe_mode],
                           outputs=[*workspace_outputs, awe_source], api_name=False, **workspace_events)
        awe_source.input(
            fn=on_awe_workspace_select, inputs=[shared.state_run, awe_source],
            outputs=[state_awe_mode, *workspace_outputs, trajectory_workspace, saved_workspace, awe_source],
            api_name=False,
            trigger_mode="always_last", **workspace_events,
        )

        slots = merge_load_slots(
            main_tabs=main_tabs,
            shared=shared,
            refs={
                upload: upload_refs,
                overview_tab: overview,
                tasks_tab: tasks,
                patterns_tab: patterns,
                workflow_tab: workflow,
                raw_tab: raw,
            },
        )
        # One Python load path; picking a file re-clicks Load in the browser.
        # Everything chained off these events (export writer, sidebar hook,
        # AWE trajectory inspection) therefore runs once per gesture.
        load_events = bind_load(
            file_upload=upload_refs.file_upload,
            load_btn=upload_refs.load_btn,
            format_selector=upload_refs.format_selector,
            session_selector=upload_refs.session_selector,
            state_dark=shared.state_dark,
            slots=slots,
        )
        if upload_refs.library is not None and configured_library is not None:
            from .ui import library
            load_events += library.bind(upload_refs.library, db_path=configured_library,
                                        slots=slots, state_dark=shared.state_dark)
        if live_refs is not None and live_source is not None:
            load_events += live.bind(live_refs, source=live_source, shared=shared,
                                     slots=slots, load_events=load_events)
        bundle_opened = analysis_bundle_panel.bind(bundle_refs, shared, workflow, slots=slots,
                                                   language=upload_refs.language, prior_load_events=load_events)
        if live_refs is not None:
            live.bind_other_loads(live_refs, shared, (bundle_opened,))
        load_events += (bundle_opened,)
        upload.bind_export(upload_refs, shared, load_events)

        sidebar_events = sidebar.bind(sidebar_refs, shared, load_events, language=upload_refs.language,
                                      reply_language=settings_refs.language)
        judge_events = overview_tab.bind(overview, shared, upload_refs, load_events, language=upload_refs.language,
                                        reply_language=settings_refs.language, navigation=workflow.navigation_state)
        settings.bind(settings_refs, shared, sidebar_refs, overview, app,
                      model_events=sidebar_events + judge_events, language=upload_refs.language)
        attribution_tab.bind(attribution, shared, upload_refs, load_events,
                             allow_server_paths=allow_server_paths, auto_diagnose=False)
        trajectory_inspection.bind(inspection, shared, load_events)
        awe_tab.bind(awe, app, allow_server_paths=allow_server_paths, language=upload_refs.language)
        comparison_tab.bind(comparison, shared, upload_refs, load_events=load_events)
        workflow_tab.bind(workflow, shared, language=upload_refs.language, load_events=load_events)
        execution_panel.bind(workflow.execution, shared, workflow.navigation_state, load_events)
        usage_latency_panel.bind(overview.usage_latency, shared, workflow.navigation_state, load_events)
        charges_panel.bind(overview.usage_latency.charges, shared, workflow.navigation_state, overview.usage_latency.group_by)
        tasks_tab.bind(tasks, shared, load_events, language=upload_refs.language, navigation=workflow.navigation_state)
        raw_tab.bind(raw, shared, load_events)
        views_tab.bind(views, shared, load_events)
        prompt_tab.bind(prompt, shared, load_events, language=upload_refs.language, navigation=workflow.navigation_state)
        # Gradio 6.14 can enter a render loop when changed tab labels
        # invalidate its measuring buttons. Localize the rendered text.
        tab_groups = tuple(group for group in app.blocks.values() if isinstance(group, gr.Tabs))
        bind_language(
            app, upload_refs.language,
            fixed_choices=(overview.gantt_axis_mode, workflow.wf_view_mode, awe_source),
            client_tab_groups=tab_groups,
        )

        app.load(
            fn=lambda _dark=False: False,
            outputs=[shared.state_dark],
            js="""() => {
                document.documentElement.style.colorScheme = 'light';
                document.documentElement.classList.remove('dark');
                if (document.body) document.body.classList.remove('dark');
                const btn = document.querySelector('#analysis-sidebar .toggle-button');
                if (btn) {
                    btn.setAttribute('aria-label', 'AI Trajectory Analysis');
                    btn.setAttribute('title', 'AI Trajectory Analysis');
                }
                window.tvSetGradioText = function (rootSel, value) {
                    const el = document.querySelector(
                        rootSel + ' textarea, ' + rootSel + ' input'
                    );
                    if (!el) return false;
                    const proto = el.tagName === 'TEXTAREA'
                        ? window.HTMLTextAreaElement.prototype
                        : window.HTMLInputElement.prototype;
                    const descriptor = Object.getOwnPropertyDescriptor(proto, 'value');
                    if (descriptor && descriptor.set) {
                        descriptor.set.call(el, value);
                    } else {
                        el.value = value;
                    }
                    el.dispatchEvent(new InputEvent('input', {
                        bubbles: true, composed: true, inputType: 'insertText', data: null
                    }));
                    el.dispatchEvent(new Event('change', { bubbles: true, composed: true }));
                    return true;
                };
                // Single consumer: the hidden #tv-issue-ask-btn. Cards pass a
                // 1-based issue index; the server rebuilds the focused question.
                window.tvAnalyzeIssue = function (issueIndex) {
                    if (issueIndex == null || issueIndex === '') return;
                    const sidebar = document.querySelector('#analysis-sidebar');
                    if (sidebar && !sidebar.classList.contains('open')) {
                        sidebar.querySelector('.toggle-button')?.click();
                    }
                    document.getElementById('analysis-chat-tab-button')?.click();
                    window.requestAnimationFrame(function () {
                        const askBtn = document.querySelector(
                            'button#tv-issue-ask-btn, #tv-issue-ask-btn button'
                        );
                        if (askBtn && window.tvSetGradioText('#tv-issue-ask', String(issueIndex))) {
                            queueMicrotask(() => askBtn.click());
                        }
                    });
                };
                // OpenUI FollowUp & starter chip bridge: populate #analysis-input and submit.
                window.tvAskAnalysis = function (question) {
                    const text = String(question || '').trim();
                    if (!text) return;
                    const sidebar = document.querySelector('#analysis-sidebar');
                    if (sidebar && !sidebar.classList.contains('open')) {
                        sidebar.querySelector('.toggle-button')?.click();
                    }
                    document.getElementById('analysis-chat-tab-button')?.click();
                    window.requestAnimationFrame(function () {
                        if (!window.tvSetGradioText('#analysis-input', text)) return;
                        const submitBtn = document.querySelector(
                            '#analysis-input button.submit-button, #analysis-input button[aria-label="Submit"]'
                        );
                        if (submitBtn) {
                            queueMicrotask(() => submitBtn.click());
                        } else {
                            const inp = document.querySelector('#analysis-input textarea, #analysis-input input');
                            inp?.dispatchEvent(new KeyboardEvent('keydown', {
                                key: 'Enter', code: 'Enter', bubbles: true, cancelable: true
                            }));
                        }
                    });
                };
                if (!window.__tvAskLinkHandler) {
                    window.__tvAskLinkHandler = function (e) {
                        const a = e.target && e.target.closest
                            ? e.target.closest("a[href^='#tv-ask-']") : null;
                        if (!a) return;
                        e.preventDefault();
                        let prompt = '';
                        if (a.getAttribute('data-tv-use-label') === '1') {
                            const span = a.querySelector('span');
                            prompt = (span ? span.textContent : a.textContent || '').trim();
                        } else {
                            const raw = (a.getAttribute('href') || '').slice('#tv-ask-'.length);
                            try { prompt = decodeURIComponent(raw); } catch (_err) { prompt = raw; }
                        }
                        if (prompt) window.tvAskAnalysis(prompt);
                    };
                    document.addEventListener('click', window.__tvAskLinkHandler);
                }
                if (!window.__tvChartUiBound) {
                    window.__tvChartUiBound = true;
                    const ROW = __TV_ROW__, CHROME = __TV_CHROME__, MIN = __TV_MIN__;
                    window.tvExpandFileTimeline = function () {
                        document.querySelectorAll('.resizable-chart').forEach((root) => {
                            const gd = root.querySelector('.js-plotly-plot')
                                || root.querySelector('[data-testid="plotly"]');
                            if (!gd || !gd.layout) return;
                            const meta = gd.layout.meta || {};
                            const cats = (gd.layout.yaxis && gd.layout.yaxis.categoryarray)
                                || (gd._fullLayout && gd._fullLayout.yaxis
                                    && gd._fullLayout.yaxis._categories)
                                || [];
                            const n = Array.isArray(cats) ? cats.length : 0;
                            const h = Number(meta.tv_chart_height)
                                || (n ? Math.max(MIN, ROW * n + CHROME) : 0);
                            if (!h) return;
                            const plot = gd.classList.contains('js-plotly-plot')
                                ? gd
                                : (gd.querySelector('.js-plotly-plot') || gd);
                            if (plot.style.height === h + 'px'
                                && Math.abs(plot.clientHeight - h) < 4) return;
                            plot.style.height = h + 'px';
                            plot.style.minHeight = h + 'px';
                            root.style.height = 'auto';
                            root.style.maxHeight = 'none';
                            if (window.Plotly && window.Plotly.Plots) {
                                window.Plotly.Plots.resize(plot);
                            }
                        });
                    };
                    const chartResizes = new WeakSet();
                    window.tvResizeVisibleCharts = function () {
                        if (!window.Plotly || !window.Plotly.Plots) return;
                        document.querySelectorAll('.js-plotly-plot').forEach((plot) => {
                            /* Hidden sections initially render at Plotly's 700px
                               default. Gradio does not always resize them when
                               revealed into a half-width row. Reconcile width
                               only once visible; keep each chart's own height. */
                            if (!plot.layout || !plot._fullLayout
                                    || plot.layout.autosize === false
                                    || !plot.getClientRects().length
                                    || chartResizes.has(plot)) return;
                            const width = plot.clientWidth;
                            if (!width || Math.abs(plot._fullLayout.width - width) < 2) return;
                            chartResizes.add(plot);
                            try {
                                Promise.resolve(window.Plotly.Plots.resize(plot))
                                    .catch(() => {})
                                    .finally(() => chartResizes.delete(plot));
                            } catch (_) {
                                /* The section may disappear while resize starts. */
                                chartResizes.delete(plot);
                            }
                        });
                    };
                    window.tvMainTabButtons = function () {
                        const root = document.getElementById('main-tabs');
                        const wrapper = root && root.querySelector(':scope > .tab-wrapper');
                        if (!wrapper) return [];
                        /* Gradio moves narrow-screen tabs into real dropdown
                           buttons. Measurement clones and nested tab groups
                           must never receive navigation or history clicks. */
                        return Array.from(wrapper.querySelectorAll(
                            '.tab-container[role="tablist"] button[role="tab"], '
                                + '.overflow-dropdown button'
                        )).filter((tab) => tab.closest('.tab-wrapper') === wrapper
                            && !tab.closest('[aria-hidden="true"]'));
                    };
                    window.tvClickMainTab = function (label) {
                        const tabs = window.tvMainTabButtons();
                        for (let ti = 0; ti < tabs.length; ti++) {
                            const canonical = window.tvCanonicalText?.(tabs[ti].textContent.trim())
                                || tabs[ti].textContent.trim();
                            if (canonical === label) {
                                tabs[ti].click();
                                return true;
                            }
                        }
                        return false;
                    };
                    window.tvActiveMainTab = function () {
                        const tabs = window.tvMainTabButtons();
                        for (let ti = 0; ti < tabs.length; ti++) {
                            if (tabs[ti].getAttribute('aria-selected') === 'true'
                                    || tabs[ti].classList.contains('selected')) {
                                return window.tvCanonicalText?.(tabs[ti].textContent.trim())
                                    || tabs[ti].textContent.trim();
                            }
                        }
                        return '';
                    };
                    window.tvWorkflowStepUrl = function (idx) {
                        return window.location.pathname
                            + window.location.search
                            + '#step-' + idx;
                    };
                    window.tvPushTabReturnPoint = function (tabLabel) {
                        if (!tabLabel || tabLabel === 'Workflow') return;
                        const cur = history.state || {};
                        if (cur.tvTab === tabLabel && window.tvWorkflowLocation() === null) {
                            return;
                        }
                        history.pushState(
                            { tvTab: tabLabel },
                            '',
                            window.location.pathname + window.location.search
                                + (window.tvWorkflowLocation() !== null ? '' : window.location.hash)
                        );
                    };
                    if (!window.__wfFocusEventsAttached) {
                        window.__wfFocusEventsAttached = true;
                        // __wfSilentFocus marks the Workflow bridge returning focus that Gradio left on
                        // a reused node: a repair, not a new intent, so pending restorations stay valid.
                        const changedFocus = () => {
                            if (!window.__wfSilentFocus) window.__wfFocusRevision = (window.__wfFocusRevision || 0) + 1;
                        };
                        document.addEventListener('focusin', changedFocus);
                        document.addEventListener('pointerdown', changedFocus);
                    }
                    window.tvWorkflowFocusIntent = function (focusTarget) {
                        return {focusTarget, focusRevision: window.__wfFocusRevision || 0};
                    };
                    window.tvRestoreWorkflowFocus = function (options, card) {
                        if (options.focusRevision !== (window.__wfFocusRevision || 0)) return;
                        let control;
                        if (options.focusTarget === 'detail') {
                            control = document.getElementById('wf-selected-step-heading');
                        } else if (options.focusTarget === 'toc' && card) {
                            control = document.querySelector('#wf-toc-container .toc-entry[data-step-position="' +
                                card.dataset.stepPosition + '"]');
                        } else if (options.focusTarget === 'card') {
                            control = card?.querySelector('.wf-select-step');
                        }
                        if (!control) return;
                        control.focus({preventScroll: true});
                        // tvFocusWorkflowCard already scrolled to the card holding a card
                        // control; an instant scroll here would cut its smooth scroll short.
                        if (options.focusTarget !== 'card') {
                            control.scrollIntoView({behavior: 'auto', block: 'nearest'});
                        }
                        // Gradio may have reused the focused node for this control, and
                        // focusing it again fires no focusin: the caller records its step.
                        return control;
                    };
                    window.tvFocusWorkflowCard = function (card, opts) {
                        if (!card) return;
                        opts = opts || {};
                        const flash = opts.flash !== false;
                        document.querySelectorAll('.wf-card.wf-flash').forEach((el) => {
                            el.classList.remove('wf-flash');
                        });
                        const narrow = window.matchMedia?.('(max-width: 768px)').matches;
                        const reducedMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches;
                        // Narrow layouts stack the details above the steps; only selections
                        // without a focus target (pointer, toolbar) scroll there. A keyboard
                        // selection scrolls to the control it will focus: a card control's
                        // card here, or a TOC entry or the heading in tvRestoreWorkflowFocus.
                        let target = card;
                        if (narrow && opts.select === false && opts.focusTarget !== 'card') {
                            target = opts.focusTarget ? null : document.getElementById('wf-detail-panel') || card;
                        }
                        // A focused card control sits in the card's header, which centring
                        // a card taller than its list would scroll out of view.
                        const list = card.closest('.wf-scroll');
                        const tall = opts.focusTarget === 'card' && list && card.offsetHeight > list.clientHeight;
                        target?.scrollIntoView({
                            behavior: reducedMotion ? 'auto' : 'smooth', block: tall ? 'start' : 'center',
                        });
                        if (opts.select === false) {
                            // The server already committed the selection.
                        } else if (typeof window.tvSelectWorkflowCard === 'function') {
                            window.tvSelectWorkflowCard(card, {
                                pushHistory: opts.pushHistory !== false,
                            });
                        } else {
                            card.click();
                        }
                        if (!flash || reducedMotion) return;
                        card.classList.add('wf-flash');
                        if (card.__tvFlashTimer) clearTimeout(card.__tvFlashTimer);
                        card.__tvFlashTimer = setTimeout(() => {
                            card.classList.remove('wf-flash');
                            card.__tvFlashTimer = null;
                        }, 2000);
                    };
                    window.tvWorkflowLocation = function () {
                        const match = /^#(step|position)-(\\d+)$/.exec(window.location.hash);
                        if (!match) return null;
                        const value = Number(match[2]);
                        return Number.isSafeInteger(value)
                            ? { kind: match[1] === 'step' ? 'index' : 'position', value } : null;
                    };
                    window.tvOpenWorkflowTab = function () {
                        const priorTab = window.tvActiveMainTab();
                        if (priorTab !== 'Workflow') {
                            const previous = window.__tvProgrammaticWorkflowTab;
                            window.__tvProgrammaticWorkflowTab = true;
                            try {
                                window.tvClickMainTab('Workflow');
                            } finally {
                                window.__tvProgrammaticWorkflowTab = previous;
                            }
                        }
                        return priorTab;
                    };
                    window.tvRecordWorkflowLocation = function (kind, value, opts) {
                        opts = opts || {};
                        if (opts.restore || !Number.isSafeInteger(value) || value < 0) return;
                        if (opts.generation != null && opts.generation !== window.__tvWorkflowRequest) return;
                        if (opts.priorTab) window.tvPushTabReturnPoint(opts.priorTab);
                        const hash = (kind === 'position' ? '#position-' : '#step-') + value;
                        const url = window.location.pathname + window.location.search + hash;
                        const state = { tvTab: 'Workflow', tvWorkflowEpoch: opts.epoch ?? window.__wfNavigation?.epoch };
                        if (opts.replace || window.location.hash === hash) {
                            history.replaceState(state, '', url);
                        } else {
                            history.pushState(state, '', url);
                        }
                    };
                    window.tvRequestWorkflowNavigation = function (kind, value, options) {
                        if ((kind !== 'position' && kind !== 'index') || !Number.isSafeInteger(value) || value < 0) return;
                        const sourceEpoch = options?.sourceEpoch;
                        if (sourceEpoch != null && (!sourceEpoch || window.__wfRetiredEpochs?.includes(sourceEpoch))) return;
                        const priorTab = window.tvOpenWorkflowTab();
                        const generation = (window.__tvWorkflowRequest || 0) + 1;
                        window.__tvWorkflowRequest = generation;
                        const opts = { priorTab, ...options, generation };
                        let attempts = 0;
                        function dispatch() {
                            if (generation !== window.__tvWorkflowRequest) return;
                            if (window.tvActiveMainTab() === 'Workflow'
                                    && typeof window.tvNavigateWorkflow === 'function'
                                    && (sourceEpoch == null || sourceEpoch === window.__wfNavigation?.epoch)
                                    && window.tvNavigateWorkflow(kind, value, opts) !== false) return;
                            if (sourceEpoch != null && window.__wfRetiredEpochs?.includes(sourceEpoch)) return;
                            if (++attempts < 60) setTimeout(dispatch, 50);
                        }
                        dispatch();
                    };
                    window.tvGotoWorkflowStep = function (idx, opts) {
                        window.tvRequestWorkflowNavigation('index', idx, opts);
                    };
                    window.tvRestoreWorkflowLocation = function () {
                        const target = window.tvWorkflowLocation();
                        if (!target) return false;
                        const state = history.state || {};
                        const current = window.__wfNavigation;
                        /* A page's opening link belongs to the first recording loaded in that
                           page, even if that recording never restored it; the Workflow load
                           record keeps its epoch. A link another page marked is stale. */
                        const ownLink = state.tvDeepLink === window.__tvPageId;
                        const epoch = state.tvWorkflowEpoch
                            || (ownLink ? window.__wfFirstEpoch : null);
                        if ((epoch && current?.epoch !== epoch) || (state.tvDeepLink && !ownLink)) {
                            history.replaceState(null, '', window.location.pathname + window.location.search);
                            return false;
                        }
                        if (!epoch && !state.tvDeepLink && current?.epoch && current.total_steps > 0) {
                            /* A typed hash belongs to the recording it opens in,
                               so Back after another load cannot move that recording. */
                            history.replaceState(
                                { ...state, tvTab: 'Workflow', tvWorkflowEpoch: current.epoch }, '',
                                window.location.pathname + window.location.search + window.location.hash
                            );
                        }
                        window.tvRequestWorkflowNavigation(target.kind, target.value, { restore: true });
                        return true;
                    };
                    if (!window.__tvHistoryBound) {
                        window.__tvHistoryBound = true;
                        /* Names this page, so a link marked before a reload elsewhere is stale here. */
                        window.__tvPageId = Date.now().toString(36) + Math.random().toString(36).slice(2);
                        if (window.tvWorkflowLocation() && !history.state?.tvWorkflowEpoch) {
                            /* Opened (or reloaded) at a #position/#step link, so mark it as this page's now:
                               opening Workflow by hand drops the hash before a recording restores it. */
                            history.replaceState(
                                { ...history.state, tvDeepLink: window.__tvPageId }, '',
                                window.location.pathname + window.location.search + window.location.hash
                            );
                        }
                        window.addEventListener('popstate', function () {
                            const state = history.state || {};
                            if (state.tvTab && state.tvTab !== 'Workflow') {
                                window.__tvWorkflowRequest = (window.__tvWorkflowRequest || 0) + 1;
                                window.tvClickMainTab(state.tvTab);
                                return;
                            }
                            window.tvRestoreWorkflowLocation();
                        });
                        /* Capture phase: read the prior tab before Gradio switches. */
                        document.addEventListener('click', function (e) {
                            const tab = e.target && e.target.closest && e.target.closest('button');
                            const canonical = tab && (window.tvCanonicalText?.(tab.textContent.trim())
                                || tab.textContent.trim());
                            if (!tab || !window.tvMainTabButtons().includes(tab)
                                    || window.__tvProgrammaticWorkflowTab) return;
                            if (canonical !== 'Workflow') {
                                window.__tvWorkflowRequest = (window.__tvWorkflowRequest || 0) + 1;
                                return;
                            }
                            window.tvPushTabReturnPoint(window.tvActiveMainTab());
                        }, true);
                    };
                    /* Test contract, not just a note: tests/test_workflow_detail_ui.py
                       slices inspect.getsource(build_ui) between the __TV_BIND_JUMPS_*
                       markers and runs the slice under Node (and tests/test_ui_resets.py
                       checks the slice without Node). Keep both markers, keep exactly
                       one top-level function between them, and let nothing follow its
                       closing `};` — the slice is taken up to its LAST `};`. */
                    /* __TV_BIND_JUMPS_BEGIN__ */
                    window.tvBindChartWorkflowJumps = function () {
                        /* Rebind on every schedule: Gradio Plotly.react / newPlot
                           reuses the graph div and drops .on() listeners, which
                           a one-shot bind flag would miss. */
                        ['duration-chart', 'tool-outcome-chart', 'tool-duration-chart', 'agent-swimlane-chart', 'gantt-chart'].forEach((id) => {
                            const root = document.getElementById(id);
                            if (!root) return;
                            const gd = root.querySelector('.js-plotly-plot')
                                || root.querySelector('[data-testid="plotly"]');
                            if (!gd || typeof gd.on !== 'function') return;
                            if (gd.__tvJumpHandler && typeof gd.removeListener === 'function') {
                                gd.removeListener('plotly_click', gd.__tvJumpHandler);
                            }
                            const handler = function (data) {
                                const pt = data && data.points && data.points[0];
                                if (!pt) return;
                                const position = pt.customdata?.step_position;
                                if (Number.isSafeInteger(position) && position >= 0) {
                                    window.tvRequestWorkflowNavigation('position', position);
                                    return;
                                }
                                let idx = pt.customdata;
                                if (Array.isArray(idx)) idx = idx[0];
                                if (typeof idx !== 'number' && (typeof idx !== 'string' || !idx.trim())) return;
                                const n = Number(idx);
                                if (!Number.isFinite(n)) return;
                                window.tvGotoWorkflowStep(Math.trunc(n));
                            };
                            gd.__tvJumpHandler = handler;
                            gd.on('plotly_click', handler);
                            if (gd.style.cursor !== 'pointer') gd.style.cursor = 'pointer';
                        });
                    };
                    /* __TV_BIND_JUMPS_END__ */
                    window.tvBindPromptEvolution = function () {
                        const root = document.getElementById('prompt-evolution-chart');
                        const gd = root && root.querySelector('.js-plotly-plot');
                        if (!gd || typeof gd.on !== 'function') return;
                        if (gd.__tvPromptHandler && typeof gd.removeListener === 'function') {
                            gd.removeListener('plotly_click', gd.__tvPromptHandler);
                        }
                        const handler = function (data) {
                            const point = data && data.points && data.points[0];
                            const id = point && Array.isArray(point.customdata) && point.customdata[0];
                            if (typeof id !== 'string' || !id) return;
                            const button = document.querySelector('#pc-select-request button, button#pc-select-request');
                            if (button && window.tvSetGradioText('#pc-request-bridge', id)) {
                                queueMicrotask(() => button.click());
                            }
                        };
                        gd.__tvPromptHandler = handler;
                        gd.on('plotly_click', handler);
                        if (gd.style.cursor !== 'pointer') gd.style.cursor = 'pointer';
                    };
                    /* Click a Token Usage bar -> reveal that step's pre-rendered
                       token decomposition (one hidden div per step). */
                    window.tvBindTokenStepExplain = function () {
                        const root = document.getElementById('token-chart');
                        if (!root) return;
                        const gd = root.querySelector('.js-plotly-plot')
                            || root.querySelector('[data-testid="plotly"]');
                        if (!gd || typeof gd.on !== 'function') return;
                        if (gd.__tvTokenExplainHandler && typeof gd.removeListener === 'function') {
                            gd.removeListener('plotly_click', gd.__tvTokenExplainHandler);
                        }
                        const handler = function (data) {
                            const pt = data && data.points && data.points[0];
                            if (!pt) return;
                            const n = Number(pt.x);
                            if (!Number.isFinite(n)) return;
                            const panel = document.querySelector('.token-step-explain');
                            if (!panel) return;
                            if (panel.__tvShown) panel.__tvShown.style.display = 'none';
                            const hint = panel.querySelector('.tv-token-hint');
                            if (hint) hint.style.display = 'none';
                            const target = panel.querySelector(
                                '[data-step="' + Math.trunc(n) + '"]'
                            );
                            if (target) {
                                target.style.display = '';
                                panel.__tvShown = target;
                            } else {
                                panel.__tvShown = null;
                            }
                        };
                        gd.__tvTokenExplainHandler = handler;
                        gd.on('plotly_click', handler);
                        if (gd.style.cursor !== 'pointer') gd.style.cursor = 'pointer';
                    };
                    // Evidence links survive Markdown sanitization. Exact positions
                    // and legacy Workflow indexes use distinct URL namespaces.
                    if (!window.__tvStepLinkHandler) {
                        window.__tvStepLinkHandler = function (e) {
                            const a = e.target && e.target.closest
                                ? e.target.closest("a[href^='#tv-step-'],a[href^='#tv-position-']") : null;
                            if (!a) return;
                            const match = /^#tv-(step|position)-(\\d+)$/.exec(a.getAttribute('href') || '');
                            if (!match) return;
                            e.preventDefault();
                            const sourceEpoch = a.getAttribute('data-execution-epoch') ??
                                a.getAttribute('data-usage-latency-epoch') ?? a.getAttribute('data-charges-epoch') ??
                                a.getAttribute('data-wait-accounting-epoch') ?? a.getAttribute('data-review-notes-epoch') ??
                                a.getAttribute('data-artifact-epoch') ?? a.getAttribute('data-workflow-bookmark-epoch') ??
                                a.getAttribute('data-task-intent-epoch') ?? a.getAttribute('data-repository-lineage-epoch') ??
                                a.getAttribute('data-prompt-source-epoch') ?? a.getAttribute('data-workflow-observations-epoch');
                            const focus = e.detail === 0 ? window.tvWorkflowFocusIntent('detail') : undefined;
                            window.tvRequestWorkflowNavigation(
                                match[1] === 'step' ? 'index' : 'position', Number(match[2]), {...focus, sourceEpoch}
                            );
                        };
                        document.addEventListener('click', window.__tvStepLinkHandler);
                    }
                    /* __TV_MAIN_TAB_KEYS_BEGIN__ */
                    (function bindMainTabKeys() {
                        const tabs = document.querySelector('#main-tabs > .tab-wrapper');
                        if (!tabs || tabs.__tvKeysBound) return;
                        tabs.__tvKeysBound = true;
                        const visible = (element) => !!element?.getClientRects().length;
                        const tabButtons = () => window.tvMainTabButtons().filter(
                            (button) => button.getAttribute('role') === 'tab' && !button.disabled && visible(button)
                        );
                        const selected = (buttons) => buttons.find((button) => button.getAttribute('aria-selected') === 'true');
                        const overflow = () => tabs.querySelector(':scope > .overflow-menu');
                        const trigger = () => overflow()?.querySelector(':scope > button');
                        const popup = () => overflow()?.querySelector(':scope > .overflow-dropdown');
                        function sync() {
                            const buttons = tabButtons();
                            const current = buttons.includes(document.activeElement) ? document.activeElement
                                : selected(buttons) || buttons[0];
                            for (const button of buttons) {
                                const index = button === current ? 0 : -1;
                                if (button.tabIndex !== index) button.tabIndex = index;
                            }
                            const toggle = trigger(), list = popup();
                            if (toggle && list) {
                                if (!list.id) list.id = 'tv-more-dashboard-tabs';
                                toggle.setAttribute('aria-controls', list.id);
                                toggle.setAttribute('aria-expanded', String(visible(list)));
                            }
                        }
                        tabs.addEventListener('keydown', (event) => {
                            if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
                            const button = event.target.closest?.('button');
                            if (!button) return;
                            const toggle = trigger(), list = popup();
                            if (event.key === 'Escape' && toggle && visible(list)
                                    && (button === toggle || list.contains(button))) {
                                event.preventDefault();
                                event.stopPropagation();
                                toggle.click();
                                toggle.focus();
                                return;
                            }
                            const buttons = tabButtons();
                            const index = buttons.indexOf(button), length = buttons.length;
                            if (index < 0) return;
                            let next;
                            if (event.key === 'ArrowRight') next = (index + 1) % length;
                            else if (event.key === 'ArrowLeft') next = (index + length - 1) % length;
                            else if (event.key === 'Home') next = 0;
                            else if (event.key === 'End') next = length - 1;
                            else return;
                            event.preventDefault();
                            buttons[next].focus();
                        });
                        // After keyboard activation, Gradio hides the focused overflow item.
                        tabs.addEventListener('click', (event) => {
                            const item = event.target.closest?.('.overflow-dropdown button');
                            if (event.detail !== 0 || !item || item !== document.activeElement) return;
                            requestAnimationFrame(() => {
                                const active = document.activeElement;
                                if (active !== item && active !== document.body && active !== document.documentElement) return;
                                const toggle = trigger(), buttons = tabButtons();
                                const target = visible(toggle) ? toggle : selected(buttons) || buttons[0];
                                target?.focus({preventScroll: true});
                            });
                        }, true);
                        tabs.addEventListener('focusin', sync);
                        tabs.addEventListener('focusout', () => queueMicrotask(sync));
                        new MutationObserver(sync).observe(tabs, {
                            subtree: true, childList: true, attributes: true,
                            attributeFilter: ['class', 'hidden', 'style', 'aria-selected'],
                        });
                        sync();
                    })();
                    /* __TV_MAIN_TAB_KEYS_END__ */
                    let timer = null;
                    const schedule = () => {
                        // Loading indicators can mutate continuously. Keep the
                        // first scheduled pass so they cannot starve bindings.
                        if (timer) return;
                        timer = setTimeout(() => {
                            timer = null;
                            window.tvExpandFileTimeline();
                            window.tvResizeVisibleCharts();
                            window.tvBindChartWorkflowJumps();
                            window.tvBindPromptEvolution();
                            window.tvBindTokenStepExplain();
                        }, 60);
                    };
                    new MutationObserver(schedule).observe(document.documentElement, {
                        childList: true,
                        subtree: true,
                        attributes: true,
                        attributeFilter: ['style', 'class', 'hidden'],
                    });
                    // Keep the full label beside the header. After scrolling,
                    // leave room for controls at the right edge of the page.
                    const header = document.querySelector('.tv-header');
                    if (header && window.IntersectionObserver) {
                        new IntersectionObserver(([entry]) => {
                            document.getElementById('analysis-sidebar')?.toggleAttribute('data-tv-compact', !entry.isIntersecting);
                        }).observe(header);
                    }
                    window.addEventListener('resize', schedule);
                    [0, 80, 250, 600].forEach((ms) => setTimeout(schedule, ms));
                }
                return [false];
            }"""
            # Single-sourced from charts.activity so the JS expander and the
            # figure it resizes can never disagree. `.replace` rather than an
            # f-string or .format(): this literal is full of JS braces.
            .replace("__TV_ROW__", str(FILE_INTERACTION_ROW_PX))
            .replace("__TV_CHROME__", str(FILE_INTERACTION_CHROME_PX))
            .replace("__TV_MIN__", str(FILE_INTERACTION_MIN_HEIGHT)),
        )

        app.unload(upload.cleanup_session_export)

    return app
