"""Shared revision controls for task groups and intent segments."""

from __future__ import annotations

from dataclasses import dataclass, fields
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text, translate
from ..pricing_terms import _load_local_bytes
from ..task_review_history import (
    MAX_BYTES,
    TaskReviewHistory,
    TaskReviewHistoryError,
    append_task_review_revision,
    create_task_review_history,
    read_task_review_history,
    replay_task_review_revision,
    restore_task_review_revision,
    validate_task_review_history_import,
)
from .local_artifact_upload import LocalArtifactUpload
from .upload import _export_off, stage_gradio_download


@dataclass(frozen=True)
class HistoryRefs:
    reviewer: Any
    reason: Any
    history: Any
    revision: Any
    inspect: Any
    revision_preview: Any
    restore: Any
    prepare: Any
    download: Any
    upload: Any
    preview_file: Any
    apply_file: Any
    file_status: Any


def author_fields(prefix: str) -> tuple[Any, Any]:
    """Build the reviewer inputs next to the editor's apply controls."""
    with gr.Row():
        reviewer = gr.Textbox(label="Reviewer name", interactive=False, elem_id=f"{prefix}-reviewer")
        reason = gr.Textbox(label="Reason for change", lines=1, max_lines=3,
                            interactive=False, elem_id=f"{prefix}-reason")
    return reviewer, reason


def layout(prefix: str, reviewer: Any, reason: Any) -> HistoryRefs:
    with gr.Accordion("Task revision history", open=False, elem_id=f"{prefix}-history-panel"):
        history = gr.HTML("", elem_id=f"{prefix}-history")
        with gr.Row():
            revision = gr.Dropdown(label="Revision to inspect", interactive=False, elem_id=f"{prefix}-revision")
            inspect = gr.Button("Inspect task revision", size="sm", interactive=False, elem_id=f"{prefix}-inspect")
        revision_preview = gr.HTML("", elem_id=f"{prefix}-revision-preview")
        with gr.Row():
            restore = gr.Button("Restore as new revision", size="sm", interactive=False, elem_id=f"{prefix}-restore")
            prepare = gr.Button("Prepare task history download", size="sm", interactive=False, elem_id=f"{prefix}-prepare")
            download = gr.DownloadButton("Download task history", size="sm", interactive=False, elem_id=f"{prefix}-download")
        with gr.Accordion("Open task history file", open=False):
            upload = LocalArtifactUpload(label="Task history JSON", type="filepath", file_types=[".json"],
                                         interactive=False, elem_id=f"{prefix}-upload")
            with gr.Row():
                preview_file = gr.Button("Preview task history file", size="sm", interactive=False, elem_id=f"{prefix}-preview-file")
                apply_file = gr.Button("Apply task history file", size="sm", interactive=False, elem_id=f"{prefix}-apply-file")
            file_status = gr.HTML("", elem_id=f"{prefix}-file-status")
    return HistoryRefs(reviewer, reason, history, revision, inspect, revision_preview, restore, prepare,
                       download, upload, preview_file, apply_file, file_status)


def components(refs: HistoryRefs) -> dict[str, Any]:
    """Provide stable slot names for both shared load events and editor callbacks."""
    return {f"history_{item.name}": getattr(refs, item.name) for item in fields(refs)}


def reset(enabled: bool) -> dict[str, Any]:
    return {
        "history_reviewer": gr.update(value="", interactive=enabled),
        "history_reason": gr.update(value="", interactive=enabled),
        "history_history": "",
        "history_revision": gr.update(choices=[], value=None, interactive=False),
        "history_inspect": gr.update(interactive=False),
        "history_revision_preview": "",
        "history_restore": gr.update(interactive=False),
        "history_prepare": gr.update(interactive=False),
        "history_download": _export_off(),
        "history_upload": gr.update(value=None, interactive=enabled),
        "history_preview_file": gr.update(interactive=enabled),
        "history_apply_file": gr.update(interactive=False),
        "history_file_status": "",
    }


def notice(message: str, **params: Any) -> str:
    return "<p role='status'>" + text(message, **params) + "</p>"


def _timestamp() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds").replace("+00:00", "Z")


def _attribution(reviewer: str, reason: str) -> dict[str, str]:
    reviewer, reason = (reviewer or "").strip(), (reason or "").strip()
    if not reviewer:
        raise TaskReviewHistoryError("invalid_task_review_history_reviewer")
    if not reason:
        raise TaskReviewHistoryError("invalid_task_review_history_reason")
    return {"reviewer": reviewer, "reason": reason, "timestamp": _timestamp()}


def append(run, history, *, kind, result, reviewer, reason):
    """Record the exact applied v1 state with the provided local attribution."""
    history = history or create_task_review_history(run, kind=kind)
    return append_task_review_revision(run, history, result=result, expected_document_sha256=history.sha256,
                                       **_attribution(reviewer, reason))


def restore(run, history, selection, *, reviewer, reason):
    """Restore an inspected revision by adding a new attributed revision."""
    if history is None or selection is None or selection[0] != history.sha256:
        raise TaskReviewHistoryError("task_review_revision_preview_required")
    return restore_task_review_revision(run, history, revision=selection[1],
                                        expected_document_sha256=selection[0], **_attribution(reviewer, reason))


def revision_choices(history: TaskReviewHistory | None, locale: str) -> list[tuple[str, int]]:
    if history is None:
        return []
    revisions = history.document["revisions"]
    baseline = history.document["baseline"]
    if not (revisions or baseline.get("groups") or baseline.get("segments")):
        return []
    return [(translate("Original review", locale), 0),
            *((translate("Revision {number}", locale, number=row["revision"]), row["revision"]) for row in revisions)]


def show(history: TaskReviewHistory | None, locale: str) -> dict[str, Any]:
    """Render an applied history summary and invalidate any staged revision."""
    revisions = history.document["revisions"] if history is not None else ()
    choices = revision_choices(history, locale)
    rows = []
    for row in reversed(revisions[-10:]):
        heading = text("Revision {number}", number=row["revision"])
        author = escape(row["reviewer"])
        when = escape(row["timestamp"])
        reason = escape(row["reason"])
        rows.append(f"<li>{heading} · {author} · {when}<p>{reason}</p></li>")
    summary = notice("{count} saved task revisions.", count=len(revisions))
    if rows:
        summary += "<ol>" + "".join(rows) + "</ol>"
    return {"history_history": summary,
            "history_revision": gr.update(choices=choices, value=None, interactive=bool(choices)),
            "history_inspect": gr.update(interactive=bool(choices)),
            "history_revision_preview": "", "history_restore": gr.update(interactive=False),
            "history_prepare": gr.update(interactive=bool(choices)), "history_download": _export_off(),
            "history_apply_file": gr.update(interactive=False), "history_file_status": ""}


def inspect_revision(run, history: TaskReviewHistory, revision: int) -> str:
    """Describe the selected revision with its exact recorded positions."""
    document = replay_task_review_revision(run, history, revision=revision)
    records = document["groups"] if history.kind == "definitions" else document["segments"]
    content = notice("Revision contains {count} entries.", count=len(records))
    if not records:
        return content
    parts = []
    for record in records[:20]:
        positions = record["prompt_positions"] if history.kind == "definitions" else record["step_positions"]
        visible = [*positions[:3], positions[-1]] if len(positions) > 4 else positions
        refs = [f"<a href='#tv-position-{pos}'>#{pos}</a>" for pos in visible]
        if len(positions) > len(visible):
            refs.insert(-1, "…")
        count = text("{count} Workflow positions", count=len(positions))
        parts.append(f"<li>{escape(record['title'])} · {count} · {', '.join(refs)}</li>")
    if len(records) > len(parts):
        content += notice("Showing the first {count} entries.", count=len(parts))
    return content + "<ul>" + "".join(parts) + "</ul>"


def read_upload(run, value, history, kind):
    """Read a user-selected local JSON file and validate it against the editor."""
    if not isinstance(value, (str, Path)):
        raise ValueError("task_review_history_upload_required")
    path = Path(value)
    resolved = path.resolve()
    if (path.is_symlink() or resolved.suffix.casefold() != ".json"
            or not resolved.is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
        raise ValueError("task_review_history_upload_invalid")
    selected = read_task_review_history(run, _load_local_bytes(resolved, max_bytes=MAX_BYTES))
    return validate_task_review_history_import(run, selected, previous=history, expected_kind=kind)


def prepare_download(history: TaskReviewHistory, prefix: str, request: gr.Request):
    """Stage a history download through the dashboard's private file area."""
    body = history.to_json_bytes()

    def write(directory):
        file = Path(directory) / f"task-{history.kind}-history.json"
        file.write_bytes(body)
        return str(file)

    return stage_gradio_download(write, prefix=prefix, request=request)
