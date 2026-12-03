"""Browse inert proposals and explicitly link a recorded check in this browser."""
from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import gradio as gr

from ...errors import TrajVizError
from ...i18n import text, translate
from ..presenters.recommendations import ACTION_TITLES, render_recommendations
from ..recommendation_validation import RecommendationValidationError
from ..workflow_diagnostics import WorkflowDiagnosticsError
from .local_artifact_upload import LocalArtifactUpload, is_client_upload
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)
_PAGE = 12
_UNPINNABLE = "Suggested checks cannot pin this recording. It is too large or contains unsupported values."
_LINK_FAILURES = {"validation_snapshot_unavailable": _UNPINNABLE,
                  "verification_precedes_finding": "Choose a recorded check made after this finding."}
_EXPERIMENT_FAILURES = {
    "snapshot_mismatch": "Choose two distinct recorded runs.",
    "ambiguous_check_position": "Choose a position with exactly one recorded check in each trajectory.",
    "check_outcome_unavailable": "Choose a check with a recorded result in each trajectory.",
    "check_command_mismatch": "Choose the same recorded command in both trajectories.",
    "check_context_mismatch": "Choose checks with compatible recorded repository context.",
    "check_source_mismatch": "Choose checks with source references that match the recorded tool actions.",
    "intervention_step_unavailable": "Choose a candidate assistant step with recorded text or tool input.",
    "request_text_mismatch": "Choose two recordings of the same user request.",
    "request_ownership_unavailable": "Choose positions from one recorded request in each trajectory.",
    "request_text_unavailable": "Choose trajectories with the full user request recorded.",
    "recorded_order_mismatch": "Choose checks that follow the finding and candidate intervention.",
}


@dataclass
class RecommendationRefs:
    inspect: gr.Button
    previous: gr.Button
    following: gr.Button
    finding: gr.Dropdown
    position: gr.Number
    find: gr.Button
    check: gr.Dropdown
    link: gr.Button
    reset: gr.Button
    candidate: LocalArtifactUpload
    intervention: gr.Number
    followup_check: gr.Number
    compare: gr.Button
    result: gr.HTML
    status: gr.HTML
    state: gr.State


def _note(message: str) -> str:
    return "<p role='status'>" + text(message) + "</p>"


def layout() -> RecommendationRefs:
    with gr.Accordion("Suggested checks", open=False, elem_id="suggested-checks-panel"):
        inspect = gr.Button("Review suggested checks", interactive=False, size="sm", elem_id="suggested-checks-inspect")
        result = gr.HTML("", elem_id="suggested-checks-result")
        with gr.Row():
            previous = gr.Button("Previous suggestions", interactive=False, size="sm", elem_id="suggested-checks-previous")
            following = gr.Button("Next suggestions", interactive=False, size="sm", elem_id="suggested-checks-next")
        with gr.Row():
            finding = gr.Dropdown(label="Finding to review", choices=[], interactive=False, elem_id="suggested-checks-finding")
            position = gr.Number(label="Recorded check position", value=None, minimum=0, precision=0,
                                 interactive=False, elem_id="suggested-checks-position", min_width=160)
            find = gr.Button("Find recorded checks", interactive=False, size="sm", elem_id="suggested-checks-find")
        with gr.Row():
            check = gr.Dropdown(label="Recorded check at that position", choices=[], interactive=False,
                                elem_id="suggested-checks-choice")
            link = gr.Button("Link recorded check", interactive=False, size="sm", elem_id="suggested-checks-link")
            reset = gr.Button("Clear related checks", interactive=False, size="sm", elem_id="suggested-checks-clear")
        with gr.Accordion("Compare recorded experiment", open=False):
            gr.HTML("<p>" + text(
                "Choose a finding and baseline check position above. Use the same user request and check command in both trajectories.",
            ) + "</p>")
            candidate = LocalArtifactUpload(label="Candidate trajectory", type="filepath",
                                            file_types=[".json", ".jsonl", ".zip", ".zstd"],
                                            elem_id="suggested-checks-candidate")
            with gr.Row():
                intervention = gr.Number(label="Candidate intervention position", value=None, minimum=0, precision=0,
                                         elem_id="suggested-checks-intervention", min_width=150)
                followup_check = gr.Number(label="Candidate check position", value=None, minimum=0, precision=0,
                                           elem_id="suggested-checks-followup", min_width=150)
            compare = gr.Button("Compare recorded checks", interactive=False, elem_id="suggested-checks-compare")
        status = gr.HTML("", elem_id="suggested-checks-status")
        state = gr.State(None)
    return RecommendationRefs(inspect, previous, following, finding, position, find, check, link, reset,
                              candidate, intervention, followup_check, compare, result, status, state)


def load_slots(refs: RecommendationRefs) -> dict:
    return {"recommendation_" + key: getattr(refs, key) for key in RecommendationRefs.__dataclass_fields__}


def pack_load(enabled: bool = False) -> dict:
    # Clear selections on upload. Inspect refreshes the choices after Gradio
    # finishes closing the disabled menus.
    return {
        "recommendation_inspect": gr.update(interactive=enabled),
        "recommendation_previous": gr.update(interactive=False),
        "recommendation_following": gr.update(interactive=False),
        "recommendation_finding": gr.update(value=None, interactive=False),
        "recommendation_position": gr.update(value=None, interactive=False),
        "recommendation_find": gr.update(interactive=False),
        "recommendation_check": gr.update(value=None, interactive=False),
        "recommendation_link": gr.update(interactive=False),
        "recommendation_reset": gr.update(interactive=False),
        "recommendation_candidate": None,
        "recommendation_intervention": None,
        "recommendation_followup_check": None,
        "recommendation_compare": gr.update(interactive=False),
        "recommendation_result": "",
        "recommendation_status": "",
        "recommendation_state": None,
    }


def _hint(preview: str, limit: int = 60) -> str:
    """The recorded input preview on one short line. Recorded data is never translated."""
    words = " ".join(preview.split())
    return words if len(words) <= limit else words[:limit - 1] + "…"


def _proposal_choices(proposals, language):
    choices, labels = [], set()
    for row in proposals:
        parts = (f"#{row['source_ref']['step_position']}", translate(ACTION_TITLES[row["action_code"]], language),
                 _hint(row["recorded_preview"]))
        label = base = " · ".join(part for part in parts if part)
        number = 1
        while label in labels:  # Identical previews at one position stay distinct, in card order.
            number += 1
            label = f"{base} ({number})"
        labels.add(label)
        choices.append((label, row["finding_ids"][0]))
    return choices


def bind(refs: RecommendationRefs, shared: SharedState, *, language=None, navigation=None) -> None:
    fields = tuple(key for key in RecommendationRefs.__dataclass_fields__ if key != "inspect")
    outputs = [getattr(refs, key) for key in fields]
    locale = language if language is not None else gr.State("en")
    navigation = navigation if navigation is not None else gr.State(None)
    inputs = [shared.state_run, refs.state, locale, navigation]

    def pack(updates):
        return tuple(updates.get(key, gr.skip()) for key in fields)

    def show(run, state, locale, nav, offset, *, selected=None):
        receipt = state.get("receipt")
        report = run.view("diagnostic_recommendations", offset=offset, limit=_PAGE, validation_links=receipt,
                          candidate=state.get("candidate"), experiment=state.get("experiment")).data
        window = report["window"]
        choices = _proposal_choices(report["rows"], locale)
        if receipt is None:
            receipt = {"type": "agent-trajviz-recommendation-validation-links", "schema_version": 1,
                       "source": {"snapshot_sha256": report["scope"]["snapshot_sha256"], "step_count": len(run.steps)},
                       "links": []}
        identifiers = {identifier for _, identifier in choices}
        return {
            "state": {**state, "run": run, "receipt": receipt, "offset": window["offset"],
                      "next_offset": window["next_offset"], "proposals": report["rows"], "findings": identifiers},
            "finding": gr.update(choices=choices, value=selected if selected in identifiers else None, interactive=bool(choices)),
            "position": gr.update(interactive=bool(choices)),
            "find": gr.update(interactive=bool(choices)),
            "compare": gr.update(interactive=bool(choices)),
            "previous": gr.update(interactive=window["offset"] > 0),
            "following": gr.update(interactive=window["next_offset"] is not None),
            "reset": gr.update(interactive=bool(receipt["links"] or state.get("experiment"))),
            "result": render_recommendations(report, epoch=nav.get("epoch") if isinstance(nav, dict) else None),
        }

    def without_experiment(run, state, locale, nav):
        if not state.get("experiment"):
            return {}
        updates = show(run, {**state, "candidate": None, "experiment": None}, locale, nav, state["offset"])
        return {key: updates[key] for key in ("state", "result", "reset")}

    def handle(run, state, locale, nav, request, *, action, position=None, finding=None, check=None):
        session_hash = getattr(request, "session_hash", None)
        if run is None or not is_latest_run(session_hash, run):
            return pack({})
        if not isinstance(state, dict) or state.get("run") is not run:
            if action != "inspect":
                return pack({})
            state = {}
        try:
            if action in {"inspect", "previous", "next", "reset"}:
                offset = max(0, state["offset"] - _PAGE) if action == "previous" else state["next_offset"] if action == "next" else 0
                if offset is None:
                    return pack({})
                if action == "reset":
                    state = {**state, "receipt": {**state["receipt"], "links": []}}
                state = {**state, "checks": set(), "check_position": None, "candidate": None, "experiment": None}
                updates = show(run, state, locale, nav, offset)
                updates.update(check=gr.update(choices=[], value=None, interactive=False), link=gr.update(interactive=False),
                               status=_note("Related checks cleared.") if action == "reset" else "")
            elif action == "find":
                from ..verification_lineage import build_verification_lineage

                valid = (type(position) in {int, float} and 0 <= position < len(run.steps) and int(position) == position)
                rows = build_verification_lineage(run)["rows"] if valid else []
                choices = [(f"#{int(position)} · {row['command'][:120]}", row["id"]) for row in rows
                           if row["source_ref"] and row["source_ref"]["step_position"] == position]
                updates = {"state": {**state, "checks": {identifier for _, identifier in choices},
                                     "check_position": int(position) if valid else None},
                           "check": gr.update(choices=choices, value=None, interactive=bool(choices)),
                           "link": gr.update(interactive=bool(choices)),
                           "status": "" if choices else _note("Choose a Workflow position with a recorded test or verification attempt.")}
            elif action == "link":
                if position != state["check_position"]:
                    return pack({"status": _note("Find a recorded check at the current Workflow position.")})
                if not isinstance(finding, str) or finding not in state["findings"] or not isinstance(check, str) or check not in state["checks"]:
                    return pack({"status": _note("Choose a finding and a recorded check to link.")})
                association = {"finding_id": finding, "verification_id": check}
                receipt = state["receipt"]
                if association in receipt["links"]:
                    return pack({"status": _note("That recorded check is already linked.")})
                draft = {**state, "receipt": {**receipt, "links": [*receipt["links"], association]}}
                updates = show(run, draft, locale, nav, state["offset"], selected=finding)
                updates["status"] = _note("Linked the recorded check to this finding.")
            else:
                return pack({})
        except WorkflowDiagnosticsError:  # The recording exceeds the snapshot budget or holds a non-JSON value.
            updates = {"status": _note(_UNPINNABLE)}
        except RecommendationValidationError as error:
            message = _LINK_FAILURES.get(error.code, "The selected check could not be linked to this recording.")
            updates = {"status": _note(message)}
        except Exception:  # noqa: BLE001 -- unsupported evidence stays local to the server log
            logger.exception("Suggested checks failed")
            updates = {"status": _note("Suggested checks are unavailable for this session.")}
        return pack(updates) if is_latest_run(session_hash, run) else pack({})

    def inspect_recommendations(run, state, locale, nav, request: gr.Request):
        return handle(run, state, locale, nav, request, action="inspect")

    def previous_recommendations(run, state, locale, nav, request: gr.Request):
        return handle(run, state, locale, nav, request, action="previous")

    def next_recommendations(run, state, locale, nav, request: gr.Request):
        return handle(run, state, locale, nav, request, action="next")

    def reset_recommendations(run, state, locale, nav, request: gr.Request):
        return handle(run, state, locale, nav, request, action="reset")

    def find_recorded_checks(run, state, locale, nav, position, request: gr.Request):
        return handle(run, state, locale, nav, request, action="find", position=position)

    def link_recorded_check(run, state, locale, nav, finding, check, position, request: gr.Request):
        return handle(run, state, locale, nav, request, action="link", finding=finding, check=check, position=position)

    common = {"outputs": outputs, "api_name": False, "concurrency_id": "suggested-checks", "trigger_mode": "always_last",
              "show_progress": "minimal"}
    for control, fn in ((refs.inspect, inspect_recommendations), (refs.previous, previous_recommendations),
                        (refs.following, next_recommendations), (refs.reset, reset_recommendations)):
        control.click(fn=fn, inputs=inputs, **common)
    refs.find.click(fn=find_recorded_checks, inputs=[*inputs, refs.position], **common)
    refs.link.click(fn=link_recorded_check, inputs=[*inputs, refs.finding, refs.check, refs.position], **common)

    def compare_recorded_checks(run, state, locale, nav, finding, position, upload, action_position, check_position,
                                request: gr.Request):
        from ..._fileio import SourceReadScope
        from ...api import _load
        from ..recommendation_experiments import RecommendationExperimentError, recommendation_experiment_receipt

        session_hash = getattr(request, "session_hash", None)
        if (run is None or not isinstance(state, dict) or state.get("run") is not run
                or not is_latest_run(session_hash, run)):
            return pack({})
        proposal = next((row for row in state["proposals"] if row["finding_ids"][0] == finding), None)
        positions = (position, action_position, check_position)
        if proposal is None or not isinstance(upload, str) or any(
            type(value) not in {float, int} or not 0 <= value < 2**53 or int(value) != value for value in positions
        ):
            updates = without_experiment(run, state, locale, nav)
            updates["status"] = _note("Choose a finding, a candidate file and three recorded positions.")
            return pack(updates) if is_latest_run(session_hash, run) else pack({})
        try:
            path = Path(upload)
            if (not is_client_upload(upload) or path.is_symlink()
                    or not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve())):
                raise ValueError("invalid_upload")
            with SourceReadScope(path):
                candidate = _load(path, allow_plugins=False)
            experiment = recommendation_experiment_receipt(
                run, candidate, proposal_id=proposal["id"], baseline_check=int(position),
                candidate_check=int(check_position), intervention=int(action_position),
            )
            updates = show(run, {**state, "candidate": candidate, "experiment": experiment},
                           locale, nav, state["offset"], selected=finding)
            updates["status"] = _note("Linked both observed verification results.")
        except RecommendationExperimentError as error:
            updates = without_experiment(run, state, locale, nav)
            updates["status"] = _note(_EXPERIMENT_FAILURES.get(
                error.code, "The selected recordings and positions could not form a matched check pair.",
            ))
        except (TrajVizError, ValueError, OSError):
            updates = without_experiment(run, state, locale, nav)
            updates["status"] = _note("The selected recordings and positions could not form a matched check pair.")
        except Exception:  # noqa: BLE001 -- malformed input stays inside the selected local file
            logger.exception("Recorded experiment comparison failed")
            updates = without_experiment(run, state, locale, nav)
            updates["status"] = _note("Recorded experiment comparison is unavailable.")
        return pack(updates) if is_latest_run(session_hash, run) else pack({})

    refs.compare.click(fn=compare_recorded_checks,
                       inputs=[*inputs, refs.finding, refs.position, refs.candidate, refs.intervention, refs.followup_check], **common)

    def clear_experiment_draft(run, state, locale, nav, request: gr.Request):
        session_hash = getattr(request, "session_hash", None)
        if (run is None or not isinstance(state, dict) or state.get("run") is not run
                or not is_latest_run(session_hash, run)):
            return pack({})
        updates = without_experiment(run, state, locale, nav)
        if updates:
            updates["status"] = ""
        return pack(updates) if is_latest_run(session_hash, run) else pack({})

    for event in (refs.finding.input, refs.position.input, refs.candidate.upload, refs.candidate.clear,
                  refs.intervention.input, refs.followup_check.input):
        event(fn=clear_experiment_draft, inputs=inputs, **common)

    def localize_suggestions(run, state, locale, finding, request: gr.Request):
        if not isinstance(state, dict) or state.get("run") is not run or not is_latest_run(getattr(request, "session_hash", None), run):
            return gr.skip()
        selected = finding if isinstance(finding, str) and finding in state["findings"] else None
        return gr.update(choices=_proposal_choices(state["proposals"], locale), value=selected)

    if language is not None:
        language.change(fn=localize_suggestions, inputs=[shared.state_run, refs.state, locale, refs.finding],
                        outputs=refs.finding, api_name=False, preprocess=False, concurrency_id="suggested-checks")
