"""On-demand workflow observations and per-browser offline review."""
from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from pathlib import Path

import gradio as gr

from ...i18n import text, translate
from ..presenters.workflow_diagnostics import REVIEW_LABELS, finding_choice, render_workflow_diagnostics
from ..workflow_finding_reviews import (WorkflowFindingReviewsError, read_workflow_finding_reviews_file,
                                        record_workflow_finding_review)
from .local_artifact_upload import LocalArtifactUpload, is_client_upload
from .shared import SharedState, is_latest_run
from . import workflow_labels_panel

logger = logging.getLogger(__name__)
_PAGE = 20
_DOWNLOAD_JS = """(payload, viewEpoch) => {
    const scope = document.querySelector('#workflow-observations-result [data-workflow-observations-epoch]');
    const epoch = scope?.getAttribute('data-workflow-observations-epoch');
    // The Workflow tab's navigation observer initializes when that tab mounts.
    // A user may review and download entirely within Overview.
    if (!epoch || epoch !== viewEpoch || window.__wfRetiredEpochs?.includes(epoch)) return;
    if (typeof payload !== 'string' || !payload) return;
    const url = URL.createObjectURL(new Blob([payload], {type:'application/json;charset=utf-8'}));
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'workflow-finding-reviews.json';
    document.body.appendChild(anchor);
    anchor.click();
    anchor.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}"""
_VIEW_FIELDS = ("result", "state", "previous", "following", "finding", "decision", "reason",
                "reviewer", "save", "status", "download", "payload", "epoch", "upload")


@dataclass
class WorkflowDiagnosticsRefs:
    inspect: gr.Button
    result: gr.HTML
    previous: gr.Button
    following: gr.Button
    state: gr.State
    finding: gr.Dropdown
    decision: gr.Dropdown
    reviewer: gr.Textbox
    reason: gr.Textbox
    save: gr.Button
    upload: LocalArtifactUpload
    status: gr.HTML
    download: gr.Button
    payload: gr.Textbox
    epoch: gr.Textbox
    labels: workflow_labels_panel.WorkflowLabelsRefs


def _decision_choices(locale):
    return [(translate(label, locale), key) for key, label in REVIEW_LABELS.items()]


def layout() -> WorkflowDiagnosticsRefs:
    with gr.Accordion("Workflow observations", open=False, elem_id="workflow-observations-panel"):
        inspect = gr.Button("Inspect workflow observations", interactive=False, size="sm",
                            elem_id="workflow-observations-inspect")
        with gr.Accordion("Review a finding", open=False, elem_id="workflow-finding-reviews"):
            gr.HTML("<p>" + text("Reviewer aliases are local assertions. Decisions do not change the recorded evidence.") + "</p>")
            with gr.Row():
                finding = gr.Dropdown(label="Finding on this page", choices=[], interactive=False, elem_id="workflow-finding-review-finding")
                decision = gr.Dropdown(label="Reviewer decision", choices=_decision_choices("en"), interactive=False,
                                       elem_id="workflow-finding-review-decision")
                reviewer = gr.Textbox(label="Local reviewer alias", max_lines=1, interactive=False,
                                      elem_id="workflow-finding-review-reviewer")
            reason = gr.Textbox(label="Reason for decision", lines=2, max_lines=5, interactive=False, elem_id="workflow-finding-review-reason")
            with gr.Row():
                save = gr.Button("Save finding review", variant="primary", interactive=False, elem_id="workflow-finding-review-save")
                upload = LocalArtifactUpload(label="Open finding reviews JSON", type="filepath", file_types=[".json"],
                                             interactive=False, elem_id="workflow-finding-review-upload")
                download = gr.Button("Download finding reviews JSON", interactive=False,
                                     elem_id="workflow-finding-review-download")
            gr.HTML("<p>" + text("Opening a review file replaces current decisions for this recording in this browser.") + "</p>")
            status = gr.HTML("", elem_id="workflow-finding-review-status")
        labels = workflow_labels_panel.layout()
        result = gr.HTML("", elem_id="workflow-observations-result")
        with gr.Row():
            previous = gr.Button("Previous observations", interactive=False, size="sm",
                                 elem_id="workflow-observations-previous")
            following = gr.Button("Next observations", interactive=False, size="sm",
                                  elem_id="workflow-observations-next")
        state = gr.State(None)
        payload = gr.Textbox(value="", visible=False, interactive=False, elem_id="workflow-finding-review-payload")
        epoch = gr.Textbox(value="", visible=False, interactive=False, elem_id="workflow-finding-review-epoch")
    return WorkflowDiagnosticsRefs(inspect, result, previous, following, state, finding, decision, reviewer,
                                   reason, save, upload, status, download, payload, epoch, labels)


def load_slots(refs: WorkflowDiagnosticsRefs) -> dict:
    return {**{"workflow_diagnostics_" + key: getattr(refs, key) for key in ("inspect", *_VIEW_FIELDS)},
            **workflow_labels_panel.load_slots(refs.labels)}


def _reset() -> dict:
    return {
        "result": "", "state": None,
        "previous": gr.update(interactive=False), "following": gr.update(interactive=False),
        "finding": gr.update(choices=[], value=None, interactive=False),
        "decision": gr.update(value=None, interactive=False), "reason": gr.update(value="", interactive=False),
        "reviewer": gr.update(value="", interactive=False), "status": "", "save": gr.update(interactive=False),
        "download": gr.update(interactive=False), "payload": "", "epoch": "",
        "upload": gr.update(value=None, interactive=False),
    }


def pack_load(enabled: bool = False) -> dict:
    values = {"inspect": gr.update(interactive=enabled), **_reset()}
    return {**{"workflow_diagnostics_" + key: value for key, value in values.items()},
            **workflow_labels_panel.pack_load()}


def _status(message):
    return "<p role='status'>" + text(message) + "</p>" if message else ""


def _pack(**values):
    return tuple(values[key] if key in values else gr.skip() for key in _VIEW_FIELDS)


def bind(refs: WorkflowDiagnosticsRefs, shared: SharedState, navigation: gr.State | None = None,
         language: gr.Radio | None = None) -> None:
    if navigation is None:
        navigation = gr.State({})
    if language is None:
        language = gr.State("en")

    def handle(run, state, nav, locale, request, *, action, view_epoch=None, value=None, decision=None, reviewer=None, reason=None):
        session = getattr(request, "session_hash", None)
        if run is None or not is_latest_run(session, run):
            return _pack()
        epoch = nav.get("epoch") if isinstance(nav, dict) else None
        current = isinstance(state, dict) and state.get("run") is run and state.get("epoch") == epoch
        if action != "inspect" and not current:
            return _pack()
        if action in {"select", "save", "upload"} and (not epoch or view_epoch != epoch):
            return _pack()
        state = dict(state) if current else {"run": run, "epoch": epoch, "offset": 0, "document": None}
        document = state["document"]
        offset = state["offset"]
        message = ""
        selected = None
        try:
            if action == "previous":
                offset = max(0, offset - _PAGE)
            elif action == "next":
                offset = state["next_offset"]
                if offset is None:
                    return _pack()
            elif action == "inspect":
                offset = 0
            elif action == "select":
                if not isinstance(value, str) or value not in state["visible"]:
                    return _pack(decision=gr.update(choices=_decision_choices(locale), value=None), reason="")
                item = state["visible"][value].get("review")
                return _pack(decision=gr.update(choices=_decision_choices(locale), value=item["decision"] if item else None),
                             reason=item["reason"] if item else "")
            elif action == "save":
                if not isinstance(value, str) or value not in state["visible"]:
                    raise WorkflowFindingReviewsError("finding_off_page")
                document = record_workflow_finding_review(run, value, decision=decision, reviewer=reviewer,
                                                         reason=reason, reviews=document)
                message = "Saved the local finding review."
                selected = value
            elif action == "upload":
                if not isinstance(value, (str, Path)) or not is_client_upload(value):
                    raise WorkflowFindingReviewsError("invalid_upload")
                path = Path(value)
                if (path.suffix.casefold() != ".json" or path.is_symlink()
                        or not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
                    raise WorkflowFindingReviewsError("invalid_upload")
                document = read_workflow_finding_reviews_file(path)
                message = "Opened local finding reviews."
            report = run.view("workflow_diagnostics", offset=offset, limit=_PAGE, reviews=document).data
            result = render_workflow_diagnostics(report, epoch=epoch)
            window = report["window"]
        except WorkflowFindingReviewsError:
            return _pack(status=_status("Review unavailable. Check the recording, finding, decision, alias and reason."),
                         **({"upload": None} if action == "upload" else {})) if is_latest_run(session, run) else _pack()
        except Exception:  # noqa: BLE001 -- keep malformed evidence from leaving stale observations
            logger.exception("Workflow observations failed")
            if not is_latest_run(session, run):
                return _pack()
            return _pack(**{**_reset(), "result": _status("Workflow observations are unavailable for this session.")})
        if not is_latest_run(session, run):
            return _pack()
        visible = {row["id"]: row for row in report["rows"]}
        state.update(offset=window["offset"], next_offset=window["next_offset"], document=document, visible=visible)
        payload = json.dumps(document.to_dict(), ensure_ascii=False, indent=2) + "\n" if document else ""
        enabled = bool(visible)
        fields = {}
        if action != "save":
            fields.update(decision=gr.update(choices=_decision_choices(locale), value=None, interactive=enabled),
                          reason=gr.update(value="", interactive=enabled))
        return _pack(result=result, state=state, previous=gr.update(interactive=offset > 0),
                     following=gr.update(interactive=window["has_more"]),
                     finding=gr.update(choices=[finding_choice(row, locale) for row in visible.values()],
                                       value=selected, interactive=enabled),
                     reviewer=gr.update(interactive=enabled), save=gr.update(interactive=enabled),
                     status=_status(message), download=gr.update(interactive=bool(payload)), payload=payload, epoch=epoch or "",
                     upload=gr.update(value=None, interactive=enabled), **fields)

    inputs = [shared.state_run, refs.state, navigation, language]
    common = {"outputs": [getattr(refs, attr) for attr in _VIEW_FIELDS], "api_name": False,
              "concurrency_id": "workflow-observations", "show_progress": "minimal"}

    def inspect_workflow_diagnostics(run, state, nav, locale, request: gr.Request):
        return handle(run, state, nav, locale, request, action="inspect")

    def previous_workflow_diagnostics(run, state, nav, locale, request: gr.Request):
        return handle(run, state, nav, locale, request, action="previous")

    def next_workflow_diagnostics(run, state, nav, locale, request: gr.Request):
        return handle(run, state, nav, locale, request, action="next")

    def select_workflow_finding(run, state, nav, locale, view_epoch, value, request: gr.Request):
        return handle(run, state, nav, locale, request, action="select", view_epoch=view_epoch, value=value)

    def save_workflow_finding_review(run, state, nav, locale, view_epoch, value, decision, reviewer, reason, request: gr.Request):
        return handle(run, state, nav, locale, request, action="save", view_epoch=view_epoch, value=value, decision=decision,
                      reviewer=reviewer, reason=reason)

    def open_workflow_finding_reviews(run, state, nav, locale, view_epoch, value, request: gr.Request):
        return handle(run, state, nav, locale, request, action="upload", view_epoch=view_epoch, value=value)

    def localize_workflow_finding_reviews(run, state, nav, locale, selected, decision, request: gr.Request):
        if (run is None or not is_latest_run(getattr(request, "session_hash", None), run)
                or not isinstance(state, dict) or state.get("run") is not run or state.get("epoch") != (nav or {}).get("epoch")):
            return gr.skip(), gr.skip()
        visible = state["visible"]
        choices = [finding_choice(row, locale) for row in visible.values()]
        return (gr.update(choices=choices, value=selected if isinstance(selected, str) and selected in visible else None),
                gr.update(choices=_decision_choices(locale), value=decision if isinstance(decision, str) and decision in REVIEW_LABELS else None))

    for button, callback in ((refs.inspect, inspect_workflow_diagnostics), (refs.previous, previous_workflow_diagnostics),
                             (refs.following, next_workflow_diagnostics)):
        event = button.click(callback, inputs=inputs, trigger_mode="always_last", **common)
        if button is refs.inspect:
            event.success(lambda epoch: gr.update(interactive=bool(epoch)), inputs=refs.epoch,
                          outputs=refs.labels.upload, api_name=False)
    workflow_labels_panel.bind(refs.labels, shared, navigation, refs.epoch)
    # Check page membership after the epoch guard so stale dropdown values fail quietly.
    refs.finding.input(select_workflow_finding, inputs=[*inputs, refs.epoch, refs.finding], preprocess=False, **common)
    refs.save.click(save_workflow_finding_review, inputs=[*inputs, refs.epoch, refs.finding, refs.decision, refs.reviewer, refs.reason],
                    preprocess=False, **common)
    refs.upload.upload(open_workflow_finding_reviews, inputs=[*inputs, refs.epoch, refs.upload], **common)
    refs.download.click(fn=None, inputs=[refs.payload, refs.epoch], outputs=None, js=_DOWNLOAD_JS, api_name=False)
    language.change(localize_workflow_finding_reviews, inputs=[*inputs, refs.finding, refs.decision],
                    outputs=[refs.finding, refs.decision], preprocess=False, api_name=False, concurrency_id="workflow-observations")
