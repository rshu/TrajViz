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
from .shared import is_latest_run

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
    return ReviewRefs(upload, group, title, query, members, previous, following, membership,
                      stage, split, preview, apply, reset, note, result, state, download, payload)


def load_slots(refs: ReviewRefs) -> dict:
    return {"tasks_review_" + key: getattr(refs, key) for key in ReviewRefs.__dataclass_fields__}


def _empty(run=None, report=None) -> dict:
    units = [{"position": task["prompt_ref"]["step_position"],
              "label": str(task.get("prompt", ""))[:180]}
             for task in (report or {}).get("tasks", [])]
    return {"base": run, "units": units, "draft": None, "applied": None, "group": None,
            "selected": [], "query": "", "offset": 0, "visible": [], "validated": None,
            "locale": "en", "editor_dirty": False}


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
        "download": gr.update(interactive=False), "payload": ""}
    return {"tasks_review_" + key: value for key, value in values.items()}


def _document(run, state):
    return state.get("draft") or {"type": "agent-trajviz-task-definitions", "schema_version": 1,
        "source": {"snapshot_sha256": run.task_definitions_snapshot_sha256, "step_count": len(run.steps)}, "groups": []}


def _selection(state, values):
    if not isinstance(values, list) or any(type(value) is not int or value not in state["visible"] for value in values):
        raise ValueError("invalid_members")
    return sorted((set(state["selected"]) - set(state["visible"])) | set(values))


def _read_upload(value, request):
    from ..task_definitions import read_task_definitions_file

    if not isinstance(value, (str, Path)):
        raise ValueError("invalid_upload")
    path = Path(value)
    if getattr(request, "session_hash", None) is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
        raise ValueError("invalid_upload")
    return read_task_definitions_file(path)


def bind(refs: ReviewRefs, shared, task_refs, *, export, load_events=(), language=None) -> None:
    fields = list(ReviewRefs.__dataclass_fields__)
    outputs = [getattr(refs, key) for key in fields] + [task_refs.result_html, task_refs.export_btn]

    def pack(updates):
        return tuple(updates.get(key, gr.skip()) for key in fields + ["task_result", "task_export"])

    def handle(run, state, request, *, action, value=None, members=None, title=None):
        session_hash = getattr(request, "session_hash", None)
        if run is None or not is_latest_run(session_hash, run) or not isinstance(state, dict) or state.get("base") is not run:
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
                    document["groups"] = [group for group in document["groups"] if group["id"] != identifier]
                    document["groups"].append({"id": identifier, "title": title, "prompt_positions": selected})
                    state.update(group=identifier, selected=selected)
                run.view("session_tasks", definitions=document)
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
                    from ..presenters.tasks import build_tasks_html

                    state["applied"] = document
                    updates.update(task_result=build_tasks_html(run, report), task_export=export(run, request, definitions=document),
                        status=status("Reviewed task groups applied."), result="", apply=gr.update(interactive=False),
                        download=gr.update(interactive=True), payload=json.dumps(document, ensure_ascii=False, separators=(",", ":")))
            elif action == "reset":
                from ..presenters.tasks import build_tasks_html

                report = run.view("session_tasks").data
                locale = state.get("locale", "en")
                state = {**_empty(run, report), "locale": locale}
                updates.update(task_result=build_tasks_html(run, report), task_export=export(run, request),
                    status=status("Automatic request units restored."), result="", title="", query="",
                    apply=gr.update(interactive=False), upload=None, download=gr.update(interactive=False), payload="")
            state, page = _page(state)
            choices = [(translate("New group", state.get("locale", "en")), ""),
                       *((group["title"], group["id"]) for group in _document(run, state)["groups"])]
            updates.update(page, state=state, group=gr.update(choices=choices, value=state["group"] or ""),
                           split=gr.update(interactive=state["group"] is not None))
        except Exception as exc:  # noqa: BLE001 -- no path, prompt or uploaded value in errors
            message = ("Task definitions do not match this trajectory." if getattr(exc, "code", None) == "task_definitions_snapshot_mismatch"
                       else "Preview the current draft before applying it." if exc.args == ("preview_required",)
                       else "Stage the edited group before previewing." if exc.args == ("stage_required",)
                       else "The review could not be updated. Check the group title and request membership.")
            updates = {"status": status(message), "upload": None} if action == "upload" else {"status": status(message)}
        return pack(updates) if is_latest_run(session_hash, run) else pack({})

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
    def review_apply(run, state, request: gr.Request):
        return handle(run, state, request, action="apply")
    def review_reset(run, state, request: gr.Request):
        return handle(run, state, request, action="reset")
    def review_upload(run, state, value, request: gr.Request):
        return handle(run, state, request, action="upload", value=value)

    common = {"outputs": outputs, "concurrency_id": "task-review", "trigger_mode": "always_last", "api_name": False}
    inputs = [shared.state_run, refs.state]
    refs.query.input(fn=review_query, inputs=[*inputs, refs.query], **common)
    refs.members.input(fn=review_members, inputs=[*inputs, refs.members], **common)
    refs.title.input(fn=review_title, inputs=[*inputs, refs.title], **common)
    refs.group.input(fn=review_group, inputs=[*inputs, refs.group], **common)
    refs.stage.click(fn=review_stage, inputs=[*inputs, refs.members, refs.title], **common)
    refs.upload.upload(fn=review_upload, inputs=[*inputs, refs.upload], **common)
    for control, fn in ((refs.previous, review_previous), (refs.following, review_following), (refs.split, review_split),
                        (refs.preview, review_preview), (refs.apply, review_apply), (refs.reset, review_reset)):
        control.click(fn=fn, inputs=inputs, **common)
    refs.download.click(fn=None, inputs=[refs.payload], outputs=None, js=_DOWNLOAD_DEFINITIONS, api_name=False)

    def review_locale(run, state, locale, request: gr.Request):
        if not isinstance(state, dict) or state.get("base") is not run or not is_latest_run(getattr(request, "session_hash", None), run):
            return gr.skip(), gr.skip()
        state = {**state, "locale": normalize_language(locale)}
        groups = (state.get("draft") or {}).get("groups", [])
        choices = [(translate("New group", state["locale"]), ""), *((group["title"], group["id"]) for group in groups)]
        return state, gr.update(choices=choices, value=state["group"] or "")

    if language is not None:
        locale_event = {"fn": review_locale, "inputs": [*inputs, language], "outputs": [refs.state, refs.group],
                        "concurrency_id": "task-review", "api_name": False}
        language.change(**locale_event)
        for event in load_events:
            event.success(**locale_event)
