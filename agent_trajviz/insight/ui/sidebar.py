"""Analysis sidebar layout and chat callbacks."""

from __future__ import annotations

from dataclasses import dataclass

import gradio as gr

from ...i18n import paired_text
from ..assistant import analyze_loaded_trajectory, answer_question
from ..formatting import safe_chat_markdown
from ..llm_config import AnalysisSettings, config_status_html, request_reply_language, resolve_session_settings
from ..openui_genui import render_assistant_message, restore_raw_history
from ..presenters.issues import issue_analysis_question_from_payload
from . import settings as settings_ui
from .shared import SharedState, is_latest_run


@dataclass
class SidebarRefs:
    analysis_sidebar: gr.Sidebar
    analysis_status: gr.HTML
    analysis_chatbot: gr.Chatbot
    analysis_input: gr.Textbox
    analysis_clear: gr.Button
    analysis_run: gr.Button
    settings: settings_ui.SettingsRefs
    issue_ask_box: gr.Textbox
    issue_ask_btn: gr.Button


def _brief_text(brief: object) -> str:
    return brief if isinstance(brief, str) else ""


def _display_history(history) -> list:
    """Chat history as shown: allowlisted OpenUI cards or sanitized Markdown.

    User turns always pass through :func:`safe_chat_markdown`. Assistant turns
    compile valid OpenUI Lang blocks into strictly allowlisted HTML (with every
    text leaf escaped) and fall back to :func:`safe_chat_markdown` otherwise.
    """
    out = []
    for message in history or []:
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            rendered = (
                render_assistant_message(message["content"])
                if message.get("role") == "assistant"
                else safe_chat_markdown(message["content"])
            )
            out.append({**message, "content": rendered})
        else:
            out.append(message)
    return out


_STARTER_PROMPTS: tuple[tuple[str, str], ...] = (
    ("Summarize main bottlenecks", "总结主要性能瓶颈"),
    ("Explain tool errors & recovery", "分析工具报错与恢复过程"),
    ("Audit token & cache efficiency", "诊断 Token 与缓存效率"),
    ("Review agent handoffs & waste", "审查智能体协作与无效步骤"),
)


def _starters_html() -> str:
    """Compact OpenUI-style quick-start chips hidden via CSS once chat starts."""
    chips = "".join(
        "<a href='#tv-ask-label' class='analysis-starter-chip' data-tv-use-label='1'>"
        f"<span>{paired_text(en, zh)}</span>"
        "<span class='analysis-starter-arrow' aria-hidden='true'>&#8599;</span></a>"
        for en, zh in _STARTER_PROMPTS
    )
    return (
        "<div class='analysis-starters-wrap'>"
        f"<div class='analysis-starters-label'>{paired_text('Quick prompts', '快捷提问')}</div>"
        f"<div class='analysis-starters-grid'>{chips}</div>"
        "</div>"
    )


def layout() -> SidebarRefs:
    # The preference component must mount before the page-load callback,
    # even when the analysis panel is closed and Settings is inactive.
    settings_preferences = settings_ui.preferences_browser_state()
    with gr.Sidebar(
        label="AI Trajectory Analysis",
        position="right",
        width="min(560px, calc(100vw - 40px))",
        open=False,
        elem_id="analysis-sidebar",
        elem_classes=["analysis-sidebar"],
    ) as analysis_sidebar:
        gr.HTML(
            "<div class='analysis-panel-title'>🤖 AI Trajectory Analysis</div>"
        )
        # Keep the issue bridge mounted independently of the selected sidebar tab.
        issue_ask_box = gr.Textbox(
            value="", elem_id="tv-issue-ask", show_label=False, container=False,
        )
        issue_ask_btn = gr.Button("Analyze issue", elem_id="tv-issue-ask-btn")
        with gr.Tabs(elem_id="analysis-tabs"):
            with gr.Tab("Analysis", elem_id="analysis-chat-tab"):
                analysis_status = gr.HTML(config_status_html(loaded_steps=0))
                with gr.Row(elem_classes=["analysis-action-bar"]):
                    analysis_run = gr.Button(
                        "Analyze trajectory", size="sm", variant="primary",
                        elem_id="analysis-run", scale=3,
                    )
                    analysis_clear = gr.Button(
                        "Clear chat", size="sm", variant="secondary",
                        elem_id="analysis-clear", scale=0, min_width=92,
                    )
                analysis_chatbot = gr.Chatbot(
                    value=[],
                    label="Analysis",
                    show_label=False,
                    height=460,
                    resizable=False,
                    layout="panel",
                    placeholder=(
                        "Load a trajectory and choose Analyze trajectory, or ask a question below. "
                        "Requests send trajectory excerpts to the configured provider."
                    ),
                    buttons=["copy"],
                    feedback_options=None,
                    elem_classes=["analysis-chatbot"],
                )
                gr.HTML(
                    _starters_html(),
                    elem_id="analysis-starters",
                    elem_classes=["analysis-starters"],
                )
                with gr.Row(elem_classes=["analysis-composer-row"]):
                    analysis_input = gr.Textbox(
                        label="Question",
                        placeholder="e.g. What is the biggest performance bottleneck?",
                        scale=4,
                        container=False,
                        submit_btn=True,
                        elem_id="analysis-input",
                    )
            with gr.Tab("Settings", elem_id="analysis-settings-tab"):
                settings_refs = settings_ui.layout(settings_preferences)
    return SidebarRefs(
        analysis_sidebar=analysis_sidebar,
        analysis_status=analysis_status,
        analysis_chatbot=analysis_chatbot,
        analysis_input=analysis_input,
        analysis_clear=analysis_clear,
        analysis_run=analysis_run,
        settings=settings_refs,
        issue_ask_box=issue_ask_box,
        issue_ask_btn=issue_ask_btn,
    )


def _run_analysis(steps, brief, settings: AnalysisSettings | None = None, ui_language=None, reply_language=None):
    """First LLM pass using this session's settings and packed trajectory brief."""
    active = resolve_session_settings(settings)
    if not steps:
        return "", [], config_status_html(loaded_steps=0, config=active.config)
    packed = _brief_text(brief)
    brief, history = analyze_loaded_trajectory(
        steps, brief=packed, config=active.config,
        language=request_reply_language(active.language, ui_language, reply_language),
    )
    return brief, _display_history(history), config_status_html(loaded_steps=len(steps), config=active.config)


def bind(refs: SidebarRefs, shared: SharedState, load_events, *, language: gr.Radio | None = None,
         reply_language: gr.Dropdown | None = None) -> tuple:
    """Bind chat and return model event handles so settings can cancel stale work."""
    state_analysis_brief = shared.state_analysis_brief
    settings_inputs = [shared.state_settings] if shared.state_settings is not None else []
    # An optional locale input must not occupy the settings argument's slot in
    # an embedder that has no session overrides.
    if (language is not None or reply_language is not None) and not settings_inputs:
        settings_inputs = [gr.State(None)]
    language_inputs = [language] if language is not None else []
    if reply_language is not None:
        if language is None:
            language_inputs = [gr.State(None)]
        language_inputs.append(reply_language)
    model_events = []

    def current(run, request):
        return is_latest_run(getattr(request, "session_hash", None), run)

    def skip(count):
        return tuple(gr.skip() for _ in range(count))

    def on_trajectory_loaded(steps, brief, settings=None):
        """Refresh local evidence and status without requesting a model."""
        active = resolve_session_settings(settings)
        if not steps:
            return "", [], config_status_html(loaded_steps=0, config=active.config)
        packed = _brief_text(brief)
        status = config_status_html(loaded_steps=len(steps), config=active.config)
        return packed, [], status

    for _ev in load_events:
        _ev.then(
            fn=on_trajectory_loaded,
            inputs=[shared.state_steps, state_analysis_brief, *settings_inputs],
            outputs=[state_analysis_brief, refs.analysis_chatbot, refs.analysis_status],
        )

    def on_sidebar_expand(steps, brief, history, settings=None):
        active = resolve_session_settings(settings)
        # Opening the panel also exposes Settings, so it must never start analysis.
        # Pending issue asks are handled by issue_ask_btn.
        return (
            _brief_text(brief),
            history or [],
            config_status_html(loaded_steps=len(steps or []), config=active.config),
        )

    refs.analysis_sidebar.expand(
        fn=on_sidebar_expand,
        inputs=[
            shared.state_steps,
            state_analysis_brief,
            refs.analysis_chatbot,
            *settings_inputs,
        ],
        outputs=[
            state_analysis_brief,
            refs.analysis_chatbot,
            refs.analysis_status,
        ],
    )

    def on_analyze_trajectory(run, steps, brief, settings=None, ui_language=None, reply_language=None,
                              request: gr.Request | None = None):
        if not current(run, request):
            return skip(3)
        result = _run_analysis(steps, brief, settings, ui_language, reply_language)
        return result if current(run, request) else skip(3)

    model_events.append(refs.analysis_run.click(
        fn=on_analyze_trajectory,
        inputs=[shared.state_run, shared.state_steps, state_analysis_brief, *settings_inputs, *language_inputs],
        outputs=[state_analysis_brief, refs.analysis_chatbot, refs.analysis_status],
    ))

    def on_analysis_ask(run, question, history, brief, settings=None, ui_language=None, reply_language=None,
                        request: gr.Request | None = None):
        if not current(run, request):
            return skip(2)
        active = resolve_session_settings(settings)
        raw_history = restore_raw_history(history)
        result = _display_history(answer_question(
            question, raw_history, brief, config=active.config,
            language=request_reply_language(active.language, ui_language, reply_language),
        ))
        return (result, "") if current(run, request) else skip(2)

    model_events.append(refs.analysis_input.submit(
        fn=on_analysis_ask,
        inputs=[shared.state_run, refs.analysis_input, refs.analysis_chatbot, state_analysis_brief,
                *settings_inputs, *language_inputs],
        outputs=[refs.analysis_chatbot, refs.analysis_input],
    ))
    refs.analysis_clear.click(fn=lambda: [], outputs=[refs.analysis_chatbot])

    def on_issue_ask(run, pending_q, history, brief, steps, issue_rows, settings=None, ui_language=None,
                     reply_language=None, request: gr.Request | None = None):
        if not current(run, request):
            return skip(4)
        active = resolve_session_settings(settings)
        packed = _brief_text(brief)
        hist = list(history or [])
        status = config_status_html(
            loaded_steps=len(steps) if steps else 0, config=active.config,
        )
        raw = (pending_q or "").strip()
        try:
            number = int(raw)
        except ValueError:
            number = 0
        rows = issue_rows if isinstance(issue_rows, list) else []
        question = issue_analysis_question_from_payload(rows, number)
        if question:
            hist = _display_history(answer_question(
                question, restore_raw_history(hist), packed, config=active.config,
                language=request_reply_language(active.language, ui_language, reply_language),
            ))
        return (hist, packed, status, "") if current(run, request) else skip(4)

    model_events.append(refs.issue_ask_btn.click(
        fn=on_issue_ask,
        inputs=[
            shared.state_run,
            refs.issue_ask_box,
            refs.analysis_chatbot,
            state_analysis_brief,
            shared.state_steps,
            shared.state_overview_issues,
            *settings_inputs,
            *language_inputs,
        ],
        outputs=[
            refs.analysis_chatbot,
            state_analysis_brief,
            refs.analysis_status,
            refs.issue_ask_box,
        ],
        api_name=False,
        api_visibility="private",
    ))
    return tuple(model_events)
