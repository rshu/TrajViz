"""Explicit matched-cohort inspection through one configured local catalog."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import gradio as gr

from ..presenters import library_trials as present
from ..session import session_from_run
from .load import empty_load_outputs, pack_load_outputs
from .shared import record_latest_run

_PAGE = 10
_GROUPS = 200


@dataclass
class TrialRefs:
    refresh: Any
    cohort: Any
    baseline: Any
    candidate: Any
    analyze: Any
    previous: Any
    following: Any
    pair: Any
    open_baseline: Any
    open_candidate: Any
    inspect_strategy: Any
    inspect_edits: Any
    inspect_tests: Any
    evidence_previous: Any
    evidence_next: Any
    evidence: Any
    report: Any
    status: Any
    state: Any


def layout() -> TrialRefs:
    with gr.Accordion("Matched trials", open=False, elem_id="library-trials-panel"):
        gr.Markdown("Compare saved trial groups using their declared matching metadata and pinned source revisions.")
        with gr.Row():
            cohort = gr.Dropdown(label="Saved trial group", choices=[], interactive=True, elem_id="library-trials-cohort")
            refresh = gr.Button("Load saved groups", size="sm", scale=0, elem_id="library-trials-refresh")
        with gr.Row(elem_id="library-trials-controls"):
            baseline = gr.Dropdown(label="Baseline variant", choices=[], interactive=False, elem_id="library-trials-baseline")
            candidate = gr.Dropdown(label="Candidate variant", choices=[], interactive=False, elem_id="library-trials-candidate")
            analyze = gr.Button("Compare matched trials", variant="primary", interactive=False, scale=0, elem_id="library-trials-analyze")
        status = gr.HTML(present.status("Load saved groups and choose two declared variants."), elem_id="library-trials-status")
        report = gr.HTML("", elem_id="library-trials-report")
        with gr.Row():
            previous = gr.Button("Previous trial page", interactive=False, size="sm", elem_id="library-trials-previous")
            following = gr.Button("Next trial page", interactive=False, size="sm", elem_id="library-trials-next")
        with gr.Row(elem_id="library-trials-open-controls"):
            # An Open queued behind a page change still carries the pair shown when
            # it was clicked. Custom values let that stale pair reach the handler,
            # which opens only pairs on the page held in server state.
            pair = gr.Dropdown(label="Matched pair on this page", choices=[], interactive=False,
                               allow_custom_value=True, elem_id="library-trials-pair")
            open_baseline = gr.Button("Open baseline recording", interactive=False, scale=0, elem_id="library-trials-open-baseline")
            open_candidate = gr.Button("Open candidate recording", interactive=False, scale=0, elem_id="library-trials-open-candidate")
        with gr.Row():
            inspect_strategy = gr.Button("Inspect trial strategy", interactive=False, size="sm", elem_id="library-trials-inspect-strategy")
            inspect_edits = gr.Button("Inspect recorded edits", interactive=False, size="sm", elem_id="library-trials-inspect-edits")
            inspect_tests = gr.Button("Inspect recorded tests", interactive=False, size="sm", elem_id="library-trials-inspect-tests")
        evidence = gr.HTML("", elem_id="library-trials-evidence")
        with gr.Row():
            evidence_previous = gr.Button("Previous evidence page", visible=False, size="sm", elem_id="library-trials-evidence-previous")
            evidence_next = gr.Button("Next evidence page", visible=False, size="sm", elem_id="library-trials-evidence-next")
        state = gr.State({})
    return TrialRefs(refresh, cohort, baseline, candidate, analyze, previous, following, pair,
                     open_baseline, open_candidate, inspect_strategy, inspect_edits, inspect_tests, evidence_previous,
                     evidence_next, evidence, report, status, state)


def _newest_first(group: Mapping[str, Any]) -> tuple[bool, float, str, str]:
    """Order saved groups by creation time; an unreadable time sorts last."""
    try:
        created = datetime.fromisoformat(str(group.get("created_at")))
        moment = created.timestamp() if created.tzinfo is not None else None
    except (ValueError, OverflowError):
        moment = None
    return moment is None, -(moment or 0.0), str(group.get("name", "")), str(group.get("id", ""))


def _pair_id(row: Mapping[str, Any]) -> str:
    """Name a matched pair by its pinned entries, never by its position on a page."""
    return f"{row['baseline']['pin']['entry_id']}:{row['candidate']['pin']['entry_id']}"


class _PairNotOnPage(ValueError):
    """The chosen pair is not on the page held in server state, so nothing opens."""

    code = "pair_not_on_page"


def _error(exc) -> str:
    code = getattr(exc, "code", "")
    if code in {"changed_since_index", "stale_revision", "changed_during_read", "source_changed", "revision_mismatch"}:
        return present.status("The pinned source changed. Review a refreshed recording before saving a new trial group.")
    if code == "invalid_variant":
        return present.status("Choose two different variants declared in the saved group.")
    if code == "pair_not_on_page":
        return present.status("The selected pair is not on this page. Choose a matched pair again.")
    return present.status("The trial comparison or pinned recording is unavailable.")


def bind(refs: TrialRefs, *, catalog, slots: dict[str, Any], state_dark) -> tuple:
    """Accept only saved IDs and pins held in this browser's server-side state."""
    output_names = ("cohort", "baseline", "candidate", "analyze", "previous", "following", "pair",
                    "open_baseline", "open_candidate", "inspect_strategy", "inspect_edits", "inspect_tests",
                    "evidence_previous", "evidence_next", "evidence", "report", "status", "state")
    outputs = [getattr(refs, key) for key in output_names]

    def pack(values):
        return tuple(values.get(key, gr.skip()) for key in output_names)

    def clear_evidence(state, *, enabled=False):
        retained = {key: value for key, value in (state or {}).items() if key != "evidence_page"}
        return {"inspect_strategy": gr.update(interactive=enabled), "inspect_edits": gr.update(interactive=enabled),
                "inspect_tests": gr.update(interactive=enabled),
                "evidence": "", "evidence_previous": gr.update(visible=False),
                "evidence_next": gr.update(visible=False), "state": retained}

    def pair_ready(row):
        return bool(row) and all(row[side]["status"] == "ready" for side in ("baseline", "candidate"))

    def clear(state, message):
        return {"previous": gr.update(interactive=False), "following": gr.update(interactive=False),
                "pair": gr.update(choices=[], value=None, interactive=False), "open_baseline": gr.update(interactive=False),
                "open_candidate": gr.update(interactive=False), "report": "", "status": present.status(message),
                **clear_evidence(state)}

    def list_trial_groups():
        try:
            groups = sorted(catalog().list_cohorts(), key=_newest_first)
            choices = [(str(group["name"])[:160], group["id"]) for group in groups[:_GROUPS]]
            message = ("Showing the newest 200 saved groups." if len(groups) > _GROUPS else
                       "Choose a saved group to inspect its declared variants." if choices else "No saved trial groups in this catalog.")
            values = clear({"groups": {identifier for _, identifier in choices}}, message)
            values.update(cohort=gr.update(choices=choices, value=None), baseline=gr.update(choices=[], value=None, interactive=False),
                          candidate=gr.update(choices=[], value=None, interactive=False), analyze=gr.update(interactive=False))
            return pack(values)
        except Exception as exc:
            values = clear({}, "The trial comparison or pinned recording is unavailable.")
            values.update(cohort=gr.update(choices=[], value=None), baseline=gr.update(choices=[], value=None, interactive=False),
                          candidate=gr.update(choices=[], value=None, interactive=False), analyze=gr.update(interactive=False))
            values["status"] = _error(exc)
            return pack(values)

    def select_trial_group(selected, state):
        try:
            if selected not in (state or {}).get("groups", set()):
                return pack(clear({"groups": (state or {}).get("groups", set())}, "Choose a saved trial group."))
            manifest = catalog().get_cohort(selected)
            variants = sorted({member["metadata"]["variant_id"] for member in manifest["members"]
                               if member["metadata"].get("variant_id")})
            values = clear({"groups": state["groups"], "cohort_id": selected, "variants": set(variants)},
                           "Choose two different variants declared in the saved group." if len(variants) >= 2
                           else "This saved group needs at least two declared variants.")
            values.update(baseline=gr.update(choices=variants, value=None, interactive=bool(variants)),
                          candidate=gr.update(choices=variants, value=None, interactive=bool(variants)),
                          analyze=gr.update(interactive=False))
            return pack(values)
        except Exception as exc:
            values = clear({}, "The trial comparison or pinned recording is unavailable.")
            values.update(baseline=gr.update(choices=[], value=None, interactive=False),
                          candidate=gr.update(choices=[], value=None, interactive=False), analyze=gr.update(interactive=False))
            values["status"] = _error(exc)
            return pack(values)

    def selection_matches(cohort, baseline, candidate, state):
        return (isinstance(state, dict) and cohort == state.get("cohort_id") and baseline != candidate
                and baseline in state.get("variants", set()) and candidate in state.get("variants", set()))

    def show(cohort, baseline, candidate, state, *, offset):
        if not selection_matches(cohort, baseline, candidate, state):
            values = clear(state, "Choose two different variants declared in the saved group.")
            values["analyze"] = gr.update(interactive=False)
            return pack(values)
        try:
            report = catalog().compare_trials(cohort, baseline=baseline, candidate=candidate, offset=offset, limit=_PAGE)
            window, rows = report["window"], report["rows"]
            choices = [(f"{window['offset'] + number + 1} · {str(row['keys']['task_id'])[:100]} · {str(row['keys']['trial_id'])[:80]}", _pair_id(row))
                       for number, row in enumerate(rows)]
            first = rows[0] if rows else {}
            return pack({"report": present.render_matched_trials(report), "status": "",
                "previous": gr.update(interactive=window["offset"] > 0), "following": gr.update(interactive=window["next_offset"] is not None),
                "pair": gr.update(choices=choices, value=choices[0][1] if choices else None, interactive=bool(rows)),
                "open_baseline": gr.update(interactive=bool(first) and first["baseline"]["status"] == "ready"),
                "open_candidate": gr.update(interactive=bool(first) and first["candidate"]["status"] == "ready"),
                **clear_evidence({**state, "report": report, "baseline": baseline, "candidate": candidate},
                                 enabled=pair_ready(first))})
        except Exception as exc:
            values = clear({key: value for key, value in state.items() if key != "report"},
                           "The trial comparison or pinned recording is unavailable.")
            values["status"] = _error(exc)
            return pack(values)

    def analyze_matched_trials(cohort, baseline, candidate, state):
        return show(cohort, baseline, candidate, state, offset=0)

    def page(cohort, baseline, candidate, state, *, following):
        report = (state or {}).get("report")
        if (not report or not selection_matches(cohort, baseline, candidate, state)
                or baseline != state.get("baseline") or candidate != state.get("candidate")):
            return pack(clear(state, "Compare again after changing the group or variants."))
        offset = report["window"]["next_offset"] if following else max(0, report["window"]["offset"] - _PAGE)
        return show(cohort, baseline, candidate, state, offset=offset) if offset is not None else pack({})

    def previous_matched_trials(cohort, baseline, candidate, state):
        return page(cohort, baseline, candidate, state, following=False)

    def next_matched_trials(cohort, baseline, candidate, state):
        return page(cohort, baseline, candidate, state, following=True)

    def change_trial_variants(cohort, baseline, candidate, state):
        retained = {key: value for key, value in (state or {}).items() if key not in {"report", "baseline", "candidate"}}
        values = clear(retained, "Compare again after changing the group or variants.")
        values["analyze"] = gr.update(interactive=selection_matches(cohort, baseline, candidate, retained))
        return pack(values)

    def row_for(selected, state):
        report = (state or {}).get("report") or {}
        return next((row for row in report.get("rows", []) if _pair_id(row) == selected), None)

    def choose_trial_pair(selected, state):
        row = row_for(selected, state)
        return pack({**clear_evidence(state, enabled=pair_ready(row)),
                     "open_baseline": gr.update(interactive=bool(row) and row["baseline"]["status"] == "ready"),
                     "open_candidate": gr.update(interactive=bool(row) and row["candidate"]["status"] == "ready")})

    def show_evidence(cohort, baseline, candidate, selected, state, *, kind, offset):
        row = row_for(selected, state)
        if (not selection_matches(cohort, baseline, candidate, state) or baseline != state.get("baseline")
                or candidate != state.get("candidate") or not pair_ready(row)):
            return pack(clear_evidence(state))
        values = clear_evidence(state, enabled=True)
        try:
            report = state["report"]
            pair_index = report["window"]["offset"] + report["rows"].index(row)
            library = catalog()
            if kind == "strategy":
                result = library.inspect_trial_strategy(cohort, baseline=baseline, candidate=candidate,
                                                        pair_index=pair_index, offset=offset)
            else:
                result = library.inspect_trial_evidence(cohort, baseline=baseline, candidate=candidate,
                                                        pair_index=pair_index, kind=kind, offset=offset)
            if any(result[side]["pin"] != row[side]["pin"] for side in ("baseline", "candidate")):
                raise ValueError("stale_trial_pin")
            if result["status"] != "available":
                values["evidence"] = present.status("Refresh the trial comparison to inspect both pinned recordings.")
            else:
                window = result["actions"]["window"] if kind == "strategy" else result["window"]
                render = present.render_trial_strategy if kind == "strategy" else present.render_trial_evidence
                values.update(evidence=render(result),
                    evidence_previous=gr.update(visible=True, interactive=window["offset"] > 0),
                    evidence_next=gr.update(visible=True, interactive=window["next_offset"] is not None),
                    state={**values["state"], "evidence_page": {"selection": selected, "kind": kind, **window}})
        except Exception:
            values["evidence"] = present.status("Refresh the trial comparison to inspect both pinned recordings.")
        return pack(values)

    def inspect_trial_strategy(cohort, baseline, candidate, selected, state):
        return show_evidence(cohort, baseline, candidate, selected, state, kind="strategy", offset=0)

    def inspect_trial_edits(cohort, baseline, candidate, selected, state):
        return show_evidence(cohort, baseline, candidate, selected, state, kind="edits", offset=0)

    def inspect_trial_tests(cohort, baseline, candidate, selected, state):
        return show_evidence(cohort, baseline, candidate, selected, state, kind="tests", offset=0)

    def evidence_page(cohort, baseline, candidate, selected, state, *, following):
        page = (state or {}).get("evidence_page")
        if not page or selected != page["selection"]:
            return pack(clear_evidence(state))
        offset = page["next_offset"] if following else max(0, page["offset"] - page["limit"])
        return (show_evidence(cohort, baseline, candidate, selected, state, kind=page["kind"], offset=offset)
                if offset is not None else pack({}))

    def previous_trial_evidence(cohort, baseline, candidate, selected, state):
        return evidence_page(cohort, baseline, candidate, selected, state, following=False)

    def next_trial_evidence(cohort, baseline, candidate, selected, state):
        return evidence_page(cohort, baseline, candidate, selected, state, following=True)

    def open_pin(cohort, baseline, candidate, selected, state, dark, request, *, side):
        try:
            if (not selection_matches(cohort, baseline, candidate, state) or baseline != state.get("baseline")
                    or candidate != state.get("candidate")):
                raise ValueError("stale_trial_selection")
            row = row_for(selected, state)
            if row is None:
                raise _PairNotOnPage("pair_not_on_page")
            if row[side]["status"] != "ready":
                raise ValueError("unavailable_trial_selection")
            pin = row[side]["pin"]
            run = catalog().open(pin["entry_id"], expected_revision=pin["revision"])
            packed = pack_load_outputs(session_from_run(run), dark=bool(dark))
            note = present.status("Opened the exact pinned trial recording.")
        except Exception as exc:
            packed, note = empty_load_outputs(), _error(exc)
        record_latest_run(getattr(request, "session_hash", None), packed.get("state_run"))
        return {**{slots[key]: packed[key] for key in slots}, refs.status: note}

    def open_trial_baseline(cohort, baseline, candidate, selected, state, dark=False, request: gr.Request | None = None):
        return open_pin(cohort, baseline, candidate, selected, state, dark, request, side="baseline")

    def open_trial_candidate(cohort, baseline, candidate, selected, state, dark=False, request: gr.Request | None = None):
        return open_pin(cohort, baseline, candidate, selected, state, dark, request, side="candidate")

    common = {"outputs": outputs, "concurrency_id": "library-trials", "trigger_mode": "always_last"}
    refs.refresh.click(list_trial_groups, **common)
    refs.cohort.input(select_trial_group, inputs=[refs.cohort, refs.state], **common)
    inputs = [refs.cohort, refs.baseline, refs.candidate, refs.state]
    for control, callback in ((refs.analyze, analyze_matched_trials), (refs.previous, previous_matched_trials),
                              (refs.following, next_matched_trials)):
        control.click(callback, inputs=inputs, **common)
    for control in (refs.baseline, refs.candidate):
        control.input(change_trial_variants, inputs=inputs, **common)
    refs.pair.input(choose_trial_pair, inputs=[refs.pair, refs.state], **common)
    evidence_inputs = [refs.cohort, refs.baseline, refs.candidate, refs.pair, refs.state]
    for control, callback in ((refs.inspect_strategy, inspect_trial_strategy),
                              (refs.inspect_edits, inspect_trial_edits), (refs.inspect_tests, inspect_trial_tests),
                              (refs.evidence_previous, previous_trial_evidence), (refs.evidence_next, next_trial_evidence)):
        control.click(callback, inputs=evidence_inputs, **common)
    open_inputs = [refs.cohort, refs.baseline, refs.candidate, refs.pair, refs.state, state_dark]
    open_outputs = [*slots.values(), refs.status]
    return tuple(control.click(callback, inputs=open_inputs, outputs=open_outputs, concurrency_id="library-trials")
                 for control, callback in ((refs.open_baseline, open_trial_baseline), (refs.open_candidate, open_trial_candidate)))
