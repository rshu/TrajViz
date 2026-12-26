"""Task inspection of the loaded session and its private JSON download."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from weakref import WeakValueDictionary

import gradio as gr

from ..._fileio import write_json_atomic
from ...i18n import paired_text
from ..session import LoadedSession
from .shared import SharedState, is_latest_run
from . import repository_evidence_panel, task_intents_panel, task_review
from .upload import (
    _TEMP_TASKS_EXPORT_PREFIX,
    _export_off,
    clear_staged_download,
    stage_gradio_download,
)

logger = logging.getLogger(__name__)


def _status(english: str, chinese: str) -> str:
    return f"<div class='attr-banner' role='status'>{paired_text(english, chinese)}</div>"


_EMPTY = _status(
    "Load a session to review task units, recorded token use, and visible follow-up work.",
    "加载会话后可查看任务单元、已记录的令牌用量以及会话中提到的后续工作。",
)
# Serialize replacement and cleanup only within one browser. A slow old export
# must not replace/delete a newer session snapshot's private download. Weak
# values release idle sessions without requiring another app-unload hook.
_export_locks: WeakValueDictionary[str | None, Lock] = WeakValueDictionary()
_export_locks_guard = Lock()


def _session_lock(session_hash: str | None):
    with _export_locks_guard:
        lock = _export_locks.get(session_hash)
        if lock is None:
            lock = Lock()
            _export_locks[session_hash] = lock
        return lock


@dataclass
class TasksRefs:
    result_html: gr.HTML
    export_btn: gr.DownloadButton
    review: task_review.ReviewRefs | None = None
    repository: repository_evidence_panel.RepositoryEvidenceRefs | None = None
    intents: task_intents_panel.IntentRefs | None = None


def layout() -> TasksRefs:
    with gr.Tab("Tasks", elem_id="session-tasks"):
        with gr.Row(equal_height=False, elem_classes=["tv-tab-action-bar"]):
            export = gr.DownloadButton(
                label="Download task evidence JSON", interactive=False, size="sm", scale=0,
                elem_id="session-tasks-export",
            )
        result = gr.HTML(_EMPTY, elem_id="session-tasks-report")
        with gr.Column(elem_classes=["tv-secondary-tools"]):
            gr.HTML(
                "<div class='tv-sub-section-heading'>Review &amp; configuration</div>",
                elem_id="tasks-tools-heading",
            )
            review = task_review.layout()
            intents = task_intents_panel.layout()
            repository = repository_evidence_panel.layout()
    return TasksRefs(result, export, review, repository, intents)


def load_slots(refs: TasksRefs) -> dict:
    return {"session_tasks_html": refs.result_html, "session_tasks_export": refs.export_btn,
            **(task_review.load_slots(refs.review) if refs.review is not None else {}),
            **(task_intents_panel.load_slots(refs.intents) if refs.intents is not None else {}),
            **(repository_evidence_panel.load_slots(refs.repository) if refs.repository is not None else {})}


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    del dark, banner
    result = {"session_tasks_html": _EMPTY, "session_tasks_export": _export_off(), **task_review.pack_load(),
              **repository_evidence_panel.pack_load(enabled=bool(session and session.run and session.run.steps)),
              **task_intents_panel.pack_load(enabled=bool(session and session.run and session.run.steps))}
    if session is None or session.run is None:
        return result
    from ..presenters.tasks import build_tasks_html

    try:
        report = session.run.view("session_tasks").data
        result["session_tasks_html"] = build_tasks_html(session.run, report)
        result.update(task_review.pack_load(session.run, report))
    except Exception:  # noqa: BLE001 -- a malformed plugin must not retain old task evidence
        logger.exception("Session task inspection failed")
        result["session_tasks_html"] = _status(
            "Task inspection is unavailable for this session.", "无法检查此会话中的任务。",
        )
    return result


def prepare_tasks_download(run, request: gr.Request | None = None, *, definitions=None):
    """Stage the canonical task view only while the browser still displays it."""
    session_hash = getattr(request, "session_hash", None)
    with _session_lock(session_hash):
        if not is_latest_run(session_hash, run):
            return gr.skip()
        if run is None or not getattr(run, "steps", None):
            clear_staged_download(prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
            return _export_off() if is_latest_run(session_hash, run) else gr.skip()

        def write(directory):
            target = Path(directory) / "tasks.json"
            view = run.view("session_tasks", definitions=definitions) if definitions is not None else run.view("session_tasks")
            write_json_atomic(target, view.to_dict())
            return str(target)

        clear_staged_download(prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
        result = stage_gradio_download(write, prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
        if not is_latest_run(session_hash, run):
            clear_staged_download(prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
            return gr.skip()
        return result


_stage_tasks_download = prepare_tasks_download


def bind(refs: TasksRefs, shared: SharedState, load_events, *, language=None, navigation=None) -> None:
    download = _stage_tasks_download
    if refs.repository is not None:
        repository_evidence_panel.bind(refs.repository, shared, navigation)
    if refs.intents is not None and navigation is not None and language is not None:
        task_intents_panel.bind(refs.intents, shared, navigation, language, load_events)
    if refs.review is not None:
        task_review.bind(refs.review, shared, refs, export=download, load_events=load_events, language=language)

    def prepare_tasks_download(run, review_state=None, request: gr.Request | None = None):
        definitions = (review_state.get("applied") if isinstance(review_state, dict)
                       and review_state.get("base") is run else None)
        return download(run, request, definitions=definitions)

    for index, event in enumerate(load_events):
        event.success(
            fn=prepare_tasks_download, inputs=[shared.state_run, refs.review.state] if refs.review is not None else [shared.state_run],
            outputs=[refs.export_btn], concurrency_id="task-review",
            api_name="prepare_tasks_download" if index == 0 else False, show_progress="hidden",
        )
