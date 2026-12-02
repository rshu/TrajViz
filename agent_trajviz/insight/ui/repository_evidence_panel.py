"""On-demand inspection of recorded changes and tests in Tasks."""
from __future__ import annotations

from dataclasses import dataclass
import logging

import gradio as gr

from ...i18n import text
from ..presenters.repository_evidence import render_repository_evidence
from ..presenters.repository_lineage import render_repository_lineage
from . import evaluator_panel
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)
_PAGE = 25


@dataclass
class RepositoryEvidenceRefs:
    inspect: gr.Button
    result: gr.HTML
    previous: gr.Button
    following: gr.Button
    state: gr.State
    evaluator: evaluator_panel.EvaluatorRefs
    lineage_inspect: gr.Button
    lineage_result: gr.HTML
    lineage_previous: gr.Button
    lineage_following: gr.Button
    lineage_state: gr.State


def layout() -> RepositoryEvidenceRefs:
    with gr.Accordion("Repository and verification", open=False, elem_id="repository-evidence-panel"):
        inspect = gr.Button("Inspect recorded changes and tests", interactive=False, size="sm",
                            elem_id="repository-evidence-inspect")
        result = gr.HTML("", elem_id="repository-evidence-result")
        with gr.Row():
            previous = gr.Button("Previous evidence", interactive=False, size="sm",
                                 elem_id="repository-evidence-previous")
            following = gr.Button("Next evidence", interactive=False, size="sm",
                                  elem_id="repository-evidence-next")
        state = gr.State(None)
        with gr.Accordion("Repository lineage", open=False, elem_id="repository-lineage-panel"):
            lineage_inspect = gr.Button("Inspect repository lineage", interactive=False, size="sm",
                                        elem_id="repository-lineage-inspect")
            lineage_result = gr.HTML("", elem_id="repository-lineage-result")
            with gr.Row():
                lineage_previous = gr.Button("Previous observations", interactive=False, size="sm",
                                             elem_id="repository-lineage-prev")
                lineage_following = gr.Button("Next observations", interactive=False, size="sm",
                                              elem_id="repository-lineage-next")
            lineage_state = gr.State(None)
        evaluator = evaluator_panel.layout()
    return RepositoryEvidenceRefs(inspect, result, previous, following, state, evaluator, lineage_inspect,
                                  lineage_result, lineage_previous, lineage_following, lineage_state)


def load_slots(refs: RepositoryEvidenceRefs) -> dict:
    return {**{"repository_evidence_" + key: getattr(refs, key) for key in RepositoryEvidenceRefs.__dataclass_fields__
               if key != "evaluator"}, **evaluator_panel.load_slots(refs.evaluator)}


def pack_load(enabled: bool = False) -> dict:
    return {
        "repository_evidence_inspect": gr.update(interactive=enabled),
        "repository_evidence_result": "",
        "repository_evidence_previous": gr.update(interactive=False),
        "repository_evidence_following": gr.update(interactive=False),
        "repository_evidence_state": None,
        "repository_evidence_lineage_inspect": gr.update(interactive=enabled),
        "repository_evidence_lineage_result": "",
        "repository_evidence_lineage_previous": gr.update(interactive=False),
        "repository_evidence_lineage_following": gr.update(interactive=False),
        "repository_evidence_lineage_state": None,
        **evaluator_panel.pack_load(enabled),
    }


def bind(refs: RepositoryEvidenceRefs, shared: SharedState, navigation: gr.State | None = None) -> None:
    evaluator_panel.bind(refs.evaluator, shared)
    navigation = navigation if navigation is not None else gr.State({})

    def show(run, state, request, direction, *, lineage=False, navigation_state=None):
        session_hash = getattr(request, "session_hash", None)
        unchanged = (gr.skip(),) * 4
        if run is None or not is_latest_run(session_hash, run):
            return unchanged
        epoch = navigation_state.get("epoch") if isinstance(navigation_state, dict) else None
        offset = 0
        if direction:
            if (not isinstance(state, dict) or state.get("run") is not run
                    or lineage and state.get("epoch") != epoch):
                return unchanged
            offset = max(0, state["offset"] - _PAGE) if direction < 0 else state["next_offset"]
            if offset is None:
                return unchanged
        try:
            view_id = "repository_lineage" if lineage else "repository_evidence"
            report = run.view(view_id, offset=offset, limit=_PAGE).data
            window = report["window"]
            result = render_repository_lineage(report, epoch=epoch) if lineage else render_repository_evidence(report)
        except Exception:  # noqa: BLE001 -- imported evidence must not retain old rows on failure
            logger.exception("Repository evidence failed")
            rendered_error = "<p role='status'>" + text("Repository evidence is unavailable for this session.") + "</p>"
            return ((rendered_error, None, gr.update(interactive=False), gr.update(interactive=False))
                    if is_latest_run(session_hash, run) else unchanged)
        if not is_latest_run(session_hash, run):
            return unchanged
        page = {"run": run, "offset": window["offset"], "next_offset": window["next_offset"]}
        if lineage:
            page["epoch"] = epoch
        return (result, page,
                gr.update(interactive=window["offset"] > 0),
                gr.update(interactive=window["next_offset"] is not None))

    def inspect_repository_evidence(run, state, request: gr.Request):
        return show(run, state, request, 0)

    def previous_repository_evidence(run, state, request: gr.Request):
        return show(run, state, request, -1)

    def next_repository_evidence(run, state, request: gr.Request):
        return show(run, state, request, 1)

    for button, callback in ((refs.inspect, inspect_repository_evidence), (refs.previous, previous_repository_evidence),
                             (refs.following, next_repository_evidence)):
        button.click(callback, [shared.state_run, refs.state], [refs.result, refs.state, refs.previous, refs.following],
                     api_name=False, concurrency_id="repository-evidence", trigger_mode="always_last",
                     show_progress="minimal")

    def inspect_repository_lineage(run, state, navigation_state, request: gr.Request):
        return show(run, state, request, 0, lineage=True, navigation_state=navigation_state)

    def previous_repository_lineage(run, state, navigation_state, request: gr.Request):
        return show(run, state, request, -1, lineage=True, navigation_state=navigation_state)

    def next_repository_lineage(run, state, navigation_state, request: gr.Request):
        return show(run, state, request, 1, lineage=True, navigation_state=navigation_state)

    for button, callback in ((refs.lineage_inspect, inspect_repository_lineage),
                             (refs.lineage_previous, previous_repository_lineage),
                             (refs.lineage_following, next_repository_lineage)):
        button.click(callback, [shared.state_run, refs.lineage_state, navigation],
                     [refs.lineage_result, refs.lineage_state, refs.lineage_previous, refs.lineage_following],
                     api_name=False, concurrency_id="repository-lineage", trigger_mode="always_last",
                     show_progress="minimal")
