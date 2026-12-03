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


def layout() -> TasksRefs:
    with gr.Tab("Tasks", elem_id="session-tasks"):
        export = gr.DownloadButton(
            label="Download task evidence JSON", interactive=False, size="sm", scale=0,
            elem_id="session-tasks-export",
        )
        result = gr.HTML(_EMPTY, elem_id="session-tasks-report")
    return TasksRefs(result, export)


def load_slots(refs: TasksRefs) -> dict:
    return {"session_tasks_html": refs.result_html, "session_tasks_export": refs.export_btn}


def pack_load(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict:
    del dark, banner
    result = {"session_tasks_html": _EMPTY, "session_tasks_export": _export_off()}
    if session is None or session.run is None:
        return result
    from ..presenters.tasks import build_tasks_html

    try:
        result["session_tasks_html"] = build_tasks_html(session.run, session.run.view("session_tasks").data)
    except Exception:  # noqa: BLE001 -- a malformed plugin must not retain old task evidence
        logger.exception("Session task inspection failed")
        result["session_tasks_html"] = _status(
            "Task inspection is unavailable for this session.", "无法检查此会话中的任务。",
        )
    return result


def prepare_tasks_download(run, request: gr.Request | None = None):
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
            write_json_atomic(target, run.view("session_tasks").to_dict())
            return str(target)

        clear_staged_download(prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
        result = stage_gradio_download(write, prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
        if not is_latest_run(session_hash, run):
            clear_staged_download(prefix=_TEMP_TASKS_EXPORT_PREFIX, request=request)
            return gr.skip()
        return result


def bind(refs: TasksRefs, shared: SharedState, load_events) -> None:
    for index, event in enumerate(load_events):
        event.success(
            fn=prepare_tasks_download, inputs=[shared.state_run], outputs=[refs.export_btn],
            api_name="prepare_tasks_download" if index == 0 else False, show_progress="hidden",
        )
