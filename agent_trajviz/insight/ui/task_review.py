"""Local staged grouping of whole genuine recorded request units."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
from uuid import uuid4

import gradio as gr

from ...i18n import normalize_language, text, translate
from ..presenters.task_review import render_reviewed_groups
from ..task_review_history import TaskReviewHistoryError, replay_task_review_revision, validate_task_review_history_import
from . import task_history_panel as history_panel
from .shared import is_latest_run
from .upload import _TEMP_TASK_GROUP_HISTORY_PREFIX, clear_staged_download

_PAGE = 100
_DOWNLOAD_DEFINITIONS = """(payload) => {
    if (typeof payload !== 'string' || !payload) return;
    const url = URL.createObjectURL(new Blob([payload], {type: 'application/json;charset=utf-8'}));
    const link = document.createElement('a');
    link.href = url; link.download = 'task-definitions.json';
    document.body.appendChild(link); link.click(); link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}"""
CSS = """
#tasks-review-controls,#tasks-review-member-controls{gap:8px;min-width:0;align-items:flex-end}
#tasks-review-controls>* ,#tasks-review-member-controls>*{min-width:0;max-width:100%}
#tasks-review-panel{min-width:0;overflow-wrap:anywhere}
#tasks-review-panel button{min-height:38px;white-space:normal;line-height:1.25}
.tasks-review-status{font-size:13px;color:#475569;overflow-wrap:anywhere}
@media(max-width:640px){#tasks-review-controls,#tasks-review-member-controls{flex-wrap:wrap}}
"""


@dataclass
class ReviewRefs:
    upload: Any
    group: Any
    title: Any
    query: Any
    members: Any
    previous: Any
    following: Any
    membership: Any
    stage: Any
    split: Any
    preview: Any
    apply: Any
    reset: Any
    status: Any
    result: Any
    state: Any
    download: Any
    payload: Any
    history: history_panel.HistoryRefs


def status(message: str) -> str:
    return "<div class='tasks-review-status' role='status'>" + text(message) + "</div>"


def layout() -> ReviewRefs:
    with gr.Accordion("Review task definitions", open=False, elem_id="tasks-review-panel"):
        gr.HTML("<style>" + CSS + "</style>" + status(
            "Group whole recorded requests locally. Preview edits before applying them."))
        upload = gr.UploadButton("Upload task definitions JSON", type="filepath", file_types=[".json"],
                                 interactive=False, size="sm", elem_id="tasks-review-upload")
        with gr.Row(elem_id="tasks-review-controls"):
            group = gr.Dropdown(label="Draft group", choices=[("New group", "")], value="", interactive=False,
                                elem_id="tasks-review-group", min_width=180)
            title = gr.Textbox(label="Group title", max_lines=2, interactive=False, elem_id="tasks-review-title")
        query = gr.Textbox(label="Find request previews", info="Search a prompt preview or an exact Workflow position.",
                           interactive=False, elem_id="tasks-review-query")
        members = gr.Dropdown(label="Original request units", choices=[], value=[], multiselect=True, interactive=False,
                              elem_id="tasks-review-members")
        with gr.Row(elem_id="tasks-review-member-controls"):
            previous = gr.Button("Previous requests", size="sm", interactive=False)
            following = gr.Button("Next requests", size="sm", interactive=False)
        membership = gr.HTML("", elem_id="tasks-review-membership")
        reviewer, reason = history_panel.author_fields("tasks-review-history")
        with gr.Row():
            stage = gr.Button("Stage group", size="sm", interactive=False)
            split = gr.Button("Split group into request units", size="sm", interactive=False)
            preview = gr.Button("Preview changes", size="sm", interactive=False)
            apply = gr.Button("Apply review", size="sm", interactive=False)
            reset = gr.Button("Reset review", size="sm", interactive=False)
        note = gr.HTML("", elem_id="tasks-review-status")
        result = gr.HTML("", elem_id="tasks-review-preview")
        state = gr.State({})
        download = gr.Button("Download applied definitions JSON", size="sm", interactive=False,
                             elem_id="tasks-review-download")
        payload = gr.Textbox(value="", visible=False, interactive=False, elem_id="tasks-review-definition-payload")
        history = history_panel.layout("tasks-review-history", reviewer, reason)
    return ReviewRefs(upload, group, title, query, members, previous, following, membership,
                      stage, split, preview, apply, reset, note, result, state, download, payload, history)


def controls(refs: ReviewRefs) -> dict:
    """Return editor and revision components in a stable callback order."""
    return {**{key: getattr(refs, key) for key in ReviewRefs.__dataclass_fields__ if key != "history"},
            **history_panel.components(refs.history)}


def load_slots(refs: ReviewRefs) -> dict:
    return {"tasks_review_" + key: component for key, component in controls(refs).items()}


def _empty(run=None, report=None) -> dict:
    units = [{"position": task["prompt_ref"]["step_position"],
              "label": str(task.get("prompt", ""))[:180]}
             for task in (report or {}).get("tasks", [])]
    return {"base": run, "units": units, "draft": None, "applied": None, "group": None,
            "selected": [], "query": "", "offset": 0, "visible": [], "validated": None,
            "locale": "en", "editor_dirty": False, "history": None, "revision_selection": None, "staged_history": None}


def _page(state):
    state = dict(state)
    query = state["query"].casefold()
    units = [unit for unit in state["units"] if query in unit["label"].casefold()
             or query == str(unit["position"])]
    offset = min(max(0, state["offset"]), max(0, ((len(units) - 1) // _PAGE) * _PAGE))
    shown = units[offset:offset + _PAGE]
    state.update(offset=offset, visible=[unit["position"] for unit in shown])
    selected = set(state["selected"])
    return state, {
        "members": gr.update(choices=[(f"#{unit['position']} · {unit['label']}", unit["position"]) for unit in shown],
                             value=[unit["position"] for unit in shown if unit["position"] in selected], interactive=state["base"] is not None),
        "previous": gr.update(interactive=offset > 0),
        "following": gr.update(interactive=offset + _PAGE < len(units)),
        "membership": ("<p class='tasks-review-status'>" + text("Selected {count} request units.", count=len(selected))
            + " " + text("Showing {shown} of {total} matching requests.", shown=len(shown), total=len(units)) + "</p>"),
    }


def pack_load(run=None, report=None) -> dict:
    state, page = _page(_empty(run, report))
    enabled = run is not None
    values = {"upload": gr.update(value=None, interactive=enabled),
        "group": gr.update(choices=[("New group", "")], value="", interactive=enabled), "title": gr.update(value="", interactive=enabled),
        "query": gr.update(value="", interactive=enabled), **page,
        "stage": gr.update(interactive=enabled), "split": gr.update(interactive=False),
        "preview": gr.update(interactive=enabled), "apply": gr.update(interactive=False),
        "reset": gr.update(interactive=enabled), "status": "", "result": "", "state": state,
        "download": gr.update(interactive=False), "payload": "", **history_panel.reset(enabled)}
    return {"tasks_review_" + key: value for key, value in values.items()}


def _document(run, state):
    return state.get("draft") or {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": run.task_definitions_snapshot_sha256, "step_count": len(run.steps)}, "groups": []}


def _selection(state, values):
    if not isinstance(values, list) or any(type(value) is not int or value not in state["visible"] for value in values):
        raise ValueError("invalid_members")
    return sorted((set(state["selected"]) - set(state["visible"])) | set(values))


def _check_draft(run, state, document) -> None:
    """Check the edit against the starting draft pin and loaded request units.

    Preview and apply validate the source again against the current ownership.
    """
    from ..task_definitions import validate_task_definitions

    validate_task_definitions(document, snapshot_sha256=state["draft"]["source"]["snapshot_sha256"],
                              step_count=len(run.steps), prompt_positions={unit["position"] for unit in state["units"]})


_EDITOR_FAILURE = "The review could not be updated. Check the group title and request membership."
_FAILURES = {
    "task_definitions_snapshot_mismatch": "Task definitions do not match this trajectory.",
    "unsupported_task_definitions": "This task definitions file uses an unsupported type or schema version.",
    "snapshot_limit": "This trajectory is too large to pin reviewed task definitions.",
    "invalid_snapshot": "This trajectory contains values that cannot be pinned for reviewed task definitions.",
    "preview_required": "Preview the current draft before applying it.",
    "stage_required": "Stage the edited group before previewing.",
    "invalid_query": "Search text can be at most 256 characters.",
    "invalid_task_review_history_reviewer": "Enter a reviewer name and reason for the change.",
    "invalid_task_review_history_reason": "Enter a reviewer name and reason for the change.",
    "task_review_revision_preview_required": "Inspect the revision before restoring it.",
    "task_review_history_preview_required": "Preview a matching task history first.",
}
# A validation code blames the chosen file on upload but the edited group on stage.
_ACTION_FAILURES = {
    "upload": {
        **dict.fromkeys(("invalid_upload", "not_local_path", "source_unavailable", "source_changed", "size_limit",
                         "invalid_json", "duplicate_key"),
                        "The task definitions file could not be read. Choose a UTF-8 JSON file of at most 512 KiB."),
        **dict.fromkeys(("invalid_task_definitions", "duplicate_task_group", "invalid_task_group_prompt",
                         "overlapping_task_groups"), "This file is not a valid task definitions document."),
    },
    "stage": {"overlapping_task_groups": "A request unit can belong to only one group."},
}


def _error_message(action: str, exc: Exception) -> str:
    """Name a failure's cause in fixed text, never with a path or uploaded value."""
    from ..task_definitions import TaskDefinitionsError

    code = (exc.code if isinstance(exc, (TaskDefinitionsError, TaskReviewHistoryError))
            else exc.args[0] if type(exc) is ValueError and exc.args else None)
    if not isinstance(code, str):
        return _EDITOR_FAILURE
    return _ACTION_FAILURES.get(action, {}).get(code) or _FAILURES.get(code, _EDITOR_FAILURE)


def _read_upload(value, request):
    from ..task_definitions import read_task_definitions_file

    if not isinstance(value, (str, Path)):
        raise ValueError("invalid_upload")
    path = Path(value)
    if getattr(request, "session_hash", None) is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
        raise ValueError("invalid_upload")
    return read_task_definitions_file(path)


def bind(refs: ReviewRefs, shared, task_refs, *, export, load_events=(), language=None) -> None:
    components = controls(refs)
    fields = list(components)
    outputs = [*components.values(), task_refs.result_html, task_refs.export_btn]

    def pack(updates):
        return tuple(updates.get(key, gr.skip()) for key in fields + ["task_result", "task_export"])

    def bound(run, state, request):
        return (run is not None and isinstance(state, dict) and state.get("base") is run
                and is_latest_run(getattr(request, "session_hash", None), run))

    def sync_history(state, journal):
        state.update(history=journal, revision_selection=None, staged_history=None)
        return {**history_panel.show(journal, state["locale"]), "history_reason": ""}

    def project(run, document, request, *, report=None, explicit=False, imported_history=False):
        from ..presenters.tasks import build_tasks_html

        reviewed = bool(document["groups"]) or explicit
        definitions = document if reviewed else None
        if report is None:
            report = run.view("session_tasks", definitions=document).data if reviewed else run.view("session_tasks").data
        has_document = reviewed or imported_history
        return {"task_result": build_tasks_html(run, report),
                "task_export": export(run, request, definitions=definitions),
                "download": gr.update(interactive=has_document),
                "payload": json.dumps(document, ensure_ascii=False, separators=(",", ":")) if has_document else ""}

    def handle(run, state, request, *, action, value=None, members=None, title=None, reviewer=None, reason=None):
        if not bound(run, state, request):
            return pack({})
        state = dict(state)
        updates = {}
        try:
            if state["draft"] is None:
                state["draft"] = _document(run, state)
            if action == "query":
                if not isinstance(value, str) or len(value) > 256:
                    raise ValueError("invalid_query")
                state.update(query=value, offset=0)
            elif action in {"previous", "following"}:
                state["offset"] += -_PAGE if action == "previous" else _PAGE
            elif action == "members":
                state["selected"] = _selection(state, members)
                state.update(editor_dirty=True, validated=None)
                updates.update(apply=gr.update(interactive=False), status=status("Stage the edited group before previewing."))
            elif action == "title":
                state.update(editor_dirty=True, validated=None)
                updates.update(apply=gr.update(interactive=False), status=status("Stage the edited group before previewing."))
            elif action == "group":
                value = value or None
                group = next((group for group in _document(run, state)["groups"] if group["id"] == value), None)
                if value is not None and group is None:
                    raise ValueError("invalid_group")
                state.update(group=value, selected=list(group["prompt_positions"]) if group else [],
                             query="", offset=0, editor_dirty=False)
                updates.update(title=group["title"] if group else "", query="")
            elif action in {"stage", "split", "upload"}:
                document = _document(run, state)
                document = {**document, "groups": [dict(group) for group in document["groups"]]}
                if action == "upload":
                    document = _read_upload(value, request)
                    state.update(group=None, selected=[], query="", offset=0)
                    updates.update(upload=None, title="", query="")
                elif action == "split":
                    if state["group"] is None:
                        raise ValueError("choose_group")
                    document["groups"] = [group for group in document["groups"] if group["id"] != state["group"]]
                    state.update(group=None, selected=[])
                    updates["title"] = ""
                else:
                    selected = _selection(state, members)
                    identifier = state["group"] or "review-" + uuid4().hex
                    edited = {"id": identifier, "title": title, "prompt_positions": selected}
                    # Replace an edited group where it is, so its order stays stable.
                    ids = [group["id"] for group in document["groups"]]
                    if identifier in ids:
                        document["groups"][ids.index(identifier)] = edited
                    else:
                        document["groups"].append(edited)
                    state.update(group=identifier, selected=selected)
                _check_draft(run, state, document)
                state.update(draft=document, validated=None, editor_dirty=False)
                updates.update(status=status("Draft changes are not applied."), result="", apply=gr.update(interactive=False))
            elif action in {"preview", "apply"}:
                if state.get("editor_dirty"):
                    raise ValueError("stage_required")
                document = _document(run, state)
                report = run.view("session_tasks", definitions=document).data
                digest = report["reviewed"]["definitions_sha256"]
                if action == "preview":
                    state.update(draft=document, validated=digest)
                    updates.update(result=render_reviewed_groups(run, report, preview=True),
                                   status=status("Preview ready. Apply to update the Tasks view."), apply=gr.update(interactive=True))
                else:
                    if state["validated"] != digest:
                        raise ValueError("preview_required")
                    journal = history_panel.append(run, state["history"], kind="definitions", result=document,
                                                   reviewer=reviewer, reason=reason)
                    state["applied"] = document
                    updates.update(project(run, document, request, report=report, explicit=True), **sync_history(state, journal),
                                   status=status("Reviewed task groups applied."), result="", apply=gr.update(interactive=False))
            elif action in {"reset", "restore_revision", "apply_history"}:
                journal = state["history"]
                if action == "restore_revision":
                    selection = state["revision_selection"]
                    if selection is None or value != selection[1]:
                        raise ValueError("task_review_revision_preview_required")
                    restored = history_panel.restore(run, journal, selection, reviewer=reviewer, reason=reason)
                    message = "The selected revision is already applied." if restored is journal else "Task revision restored."
                    journal = restored
                elif action == "apply_history":
                    staged = state["staged_history"]
                    if staged is None or value != staged[0]:
                        raise ValueError("task_review_history_preview_required")
                    journal = validate_task_review_history_import(run, staged[1], previous=journal, expected_kind="definitions")
                    message = "Task history applied."
                else:
                    if (state["applied"] or {}).get("groups"):
                        empty = _document(run, {})
                        journal = history_panel.append(run, journal, kind="definitions", result=empty,
                                                       reviewer=reviewer, reason=reason)
                    message = "Automatic request units restored."
                document = replay_task_review_revision(run, journal) if journal else _document(run, {})
                state.update(draft=document, applied=document if document["groups"] else None,
                             group=None, selected=[], query="", offset=0, validated=None, editor_dirty=False)
                updates.update(project(run, document, request, imported_history=action == "apply_history"),
                               **sync_history(state, journal),
                               status=status(message), result="", title="", query="", apply=gr.update(interactive=False), upload=None)
            if "history_download" in updates and bound(run, state, request):
                clear_staged_download(prefix=_TEMP_TASK_GROUP_HISTORY_PREFIX, request=request)
            state, page = _page(state)
            choices = [(translate("New group", state.get("locale", "en")), ""),
                       *((group["title"], group["id"]) for group in _document(run, state)["groups"])]
            updates.update(page, state=state, group=gr.update(choices=choices, value=state["group"] or ""),
                           split=gr.update(interactive=state["group"] is not None))
        except Exception as exc:  # noqa: BLE001 -- no path, prompt or uploaded value in errors
            message = _error_message(action, exc)
            updates = {"status": status(message), "upload": None} if action == "upload" else {"status": status(message)}
        return pack(updates) if bound(run, state, request) else pack({})

    def review_query(run, state, value, request: gr.Request):
        return handle(run, state, request, action="query", value=value)
    def review_previous(run, state, request: gr.Request):
        return handle(run, state, request, action="previous")
    def review_following(run, state, request: gr.Request):
        return handle(run, state, request, action="following")
    def review_members(run, state, members, request: gr.Request):
        return handle(run, state, request, action="members", members=members)
    def review_title(run, state, value, request: gr.Request):
        return handle(run, state, request, action="title", value=value)
    def review_group(run, state, value, request: gr.Request):
        return handle(run, state, request, action="group", value=value)
    def review_stage(run, state, members, title, request: gr.Request):
        return handle(run, state, request, action="stage", members=members, title=title)
    def review_split(run, state, request: gr.Request):
        return handle(run, state, request, action="split")
    def review_preview(run, state, request: gr.Request):
        return handle(run, state, request, action="preview")
    def review_apply(run, state, reviewer, reason, request: gr.Request):
        return handle(run, state, request, action="apply", reviewer=reviewer, reason=reason)
    def review_reset(run, state, reviewer, reason, request: gr.Request):
        return handle(run, state, request, action="reset", reviewer=reviewer, reason=reason)
    def review_restore_revision(run, state, revision, reviewer, reason, request: gr.Request):
        return handle(run, state, request, action="restore_revision", value=revision, reviewer=reviewer, reason=reason)
    def review_apply_history(run, state, value, request: gr.Request):
        return handle(run, state, request, action="apply_history", value=value)
    def review_upload(run, state, value, request: gr.Request):
        return handle(run, state, request, action="upload", value=value)

    def review_clear_revision(run, state, request: gr.Request):
        if not bound(run, state, request):
            return pack({})
        return pack({"state": {**state, "revision_selection": None}, "history_revision_preview": "",
                     "history_restore": gr.update(interactive=False)})

    def review_inspect_revision(run, state, revision, request: gr.Request):
        if not bound(run, state, request):
            return pack({})
        journal = state["history"]
        try:
            if journal is None or type(revision) is not int:
                raise TaskReviewHistoryError("task_review_revision_required")
            preview = history_panel.inspect_revision(run, journal, revision)
            result = {"state": {**state, "revision_selection": (journal.sha256, revision)},
                      "history_restore": gr.update(interactive=True), "history_revision_preview": preview}
        except ValueError:
            result = {"state": {**state, "revision_selection": None}, "history_restore": gr.update(interactive=False),
                      "history_revision_preview": history_panel.notice("Choose a saved revision to inspect.")}
        return pack(result) if bound(run, state, request) else pack({})

    def review_history_file_changed(run, state, value, request: gr.Request):
        if not bound(run, state, request):
            return pack({})
        staged = state.get("staged_history")
        preview = gr.update(interactive=value is not None)
        if staged is not None and value == staged[0]:
            return pack({"history_preview_file": preview})
        return pack({"state": {**state, "staged_history": None}, "history_file_status": "",
                     "history_preview_file": preview, "history_apply_file": gr.update(interactive=False)})

    def review_preview_history_file(run, state, value, request: gr.Request):
        if not bound(run, state, request):
            return pack({})
        try:
            journal = history_panel.read_upload(run, value, state["history"], "definitions")
            notice = history_panel.notice("Verified {count} task revisions. Apply to open this history.",
                                          count=len(journal.document["revisions"]))
        except (OSError, ValueError):
            journal = None
            notice = history_panel.notice("The task history could not be verified for this recording.")
        result = {"state": {**state, "staged_history": (value, journal) if journal is not None else None}, "history_file_status": notice,
                  "history_apply_file": gr.update(interactive=journal is not None)}
        return pack(result) if bound(run, state, request) else pack({})

    def review_prepare_history(run, state, request: gr.Request):
        if not bound(run, state, request) or state["history"] is None:
            return pack({})
        download = history_panel.prepare_download(state["history"], _TEMP_TASK_GROUP_HISTORY_PREFIX, request)
        if not bound(run, state, request):
            clear_staged_download(prefix=_TEMP_TASK_GROUP_HISTORY_PREFIX, request=request)
            return pack({})
        message = "Task history download ready." if download.get("interactive") else "The task history download could not be prepared."
        return pack({"history_download": download, "status": status(message)})

    def review_clear_history_download(run, request: gr.Request):
        if is_latest_run(getattr(request, "session_hash", None), run):
            clear_staged_download(prefix=_TEMP_TASK_GROUP_HISTORY_PREFIX, request=request)

    common = {"outputs": outputs, "concurrency_id": "task-review", "trigger_mode": "always_last", "api_name": False}
    inputs = [shared.state_run, refs.state]
    refs.query.input(fn=review_query, inputs=[*inputs, refs.query], **common)
    refs.members.input(fn=review_members, inputs=[*inputs, refs.members], **common)
    refs.title.input(fn=review_title, inputs=[*inputs, refs.title], **common)
    refs.group.input(fn=review_group, inputs=[*inputs, refs.group], **common)
    refs.stage.click(fn=review_stage, inputs=[*inputs, refs.members, refs.title], **common)
    refs.upload.upload(fn=review_upload, inputs=[*inputs, refs.upload], **common)
    for control, fn in ((refs.previous, review_previous), (refs.following, review_following), (refs.split, review_split),
                        (refs.preview, review_preview), (refs.history.prepare, review_prepare_history)):
        control.click(fn=fn, inputs=inputs, **common)
    authors = [*inputs, refs.history.reviewer, refs.history.reason]
    refs.apply.click(review_apply, inputs=authors, **common)
    refs.reset.click(review_reset, inputs=authors, **common)
    refs.history.restore.click(review_restore_revision, inputs=[*inputs, refs.history.revision, *authors[2:]], **common)
    refs.history.revision.input(review_clear_revision, inputs=inputs, **common)
    refs.history.inspect.click(review_inspect_revision, inputs=[*inputs, refs.history.revision], **common)
    refs.history.upload.change(review_history_file_changed, inputs=[*inputs, refs.history.upload], **common)
    refs.history.preview_file.click(review_preview_history_file, inputs=[*inputs, refs.history.upload], **common)
    refs.history.apply_file.click(review_apply_history, inputs=[*inputs, refs.history.upload], **common)
    for loaded in load_events:
        loaded.success(review_clear_history_download, inputs=shared.state_run, api_name=False, concurrency_id="task-review")
    refs.download.click(fn=None, inputs=[refs.payload], outputs=None, js=_DOWNLOAD_DEFINITIONS, api_name=False)

    def review_locale(run, state, locale, revision, request: gr.Request):
        if not isinstance(state, dict) or state.get("base") is not run or not is_latest_run(getattr(request, "session_hash", None), run):
            return gr.skip(), gr.skip(), gr.skip()
        locale = normalize_language(locale)
        if run is None:
            # A restored language arrives before any load. There is no review
            # to update, but the disabled editor still shows its only choice.
            return gr.skip(), gr.update(choices=[(translate("New group", locale), "")], value=""), gr.skip()
        state = {**state, "locale": locale}
        groups = (state.get("draft") or {}).get("groups", [])
        choices = [(translate("New group", locale), ""), *((group["title"], group["id"]) for group in groups)]
        revisions = history_panel.revision_choices(state.get("history"), locale)
        selected = revision if any(value == revision for _, value in revisions) else None
        return state, gr.update(choices=choices, value=state.get("group") or ""), gr.update(choices=revisions, value=selected)

    if language is not None:
        locale_event = {"fn": review_locale, "inputs": [*inputs, language, refs.history.revision],
                        "outputs": [refs.state, refs.group, refs.history.revision],
                        "concurrency_id": "task-review", "api_name": False, "preprocess": False}
        language.change(**locale_event)
        for event in load_events:
            event.success(**locale_event)
