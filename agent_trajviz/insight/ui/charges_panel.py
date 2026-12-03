"""Inspect saved charges and apply local pricing in the current browser session."""
from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
import logging
from pathlib import Path
import re
from typing import Any

import gradio as gr

from ..presenters.charges import (
    charges_status, render_charges, render_pricing_bindings_discovery,
    render_pricing_selections, render_pricing_terms_preview,
)
from ..pricing_bindings import MAX_POSITION, MAX_SELECTED_POSITIONS, PricingBindingsError, resolve_pricing_bindings, validate_pricing_bindings
from ..pricing_receipts import PricingReceipt, load_pricing_input
from ..pricing_terms import PricingTermsError, ensure_pricing_revision_compatible, validate_pricing_terms
from .shared import SharedState, is_latest_run

logger = logging.getLogger(__name__)
_LIMIT = 100
_GROUPS = {"task", "context", "operation"}
_RANGE = re.compile(r"([0-9]{1,16})(?:\s*[-–]\s*([0-9]{1,16}))?\Z")
_DOWNLOAD_RECEIPT = """(payload) => {
    if (typeof payload !== 'string' || !payload) return [];
    const url = URL.createObjectURL(new Blob([payload], {type: 'application/json'}));
    const link = document.createElement('a');
    link.href = url;
    link.download = 'trajviz-pricing-receipt.json';
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
    return [];
}"""


@dataclass
class ChargesRefs:
    accordion: gr.Accordion
    inspect: gr.Button
    previous: gr.Button
    following: gr.Button
    result: gr.HTML
    upload: gr.UploadButton
    status: gr.HTML
    preview: gr.HTML
    discovery: gr.HTML
    selections: gr.HTML
    rule: gr.Dropdown
    positions: gr.Textbox
    scenario: gr.Checkbox
    add: gr.Button
    remove: gr.Button
    apply: gr.Button
    clear: gr.Button
    export: gr.Button
    receipt_payload: gr.Textbox
    state: gr.State


def _empty_state() -> dict[str, Any]:
    return {"epoch": "", "group_by": "task", "loaded": False, "offset": 0,
            "next_offset": None, "terms": None, "selections": [], "active": None}


def layout() -> ChargesRefs:
    """Mount controls without inspecting or pricing a trajectory."""
    with gr.Accordion("Charges", open=False, elem_id="charges-panel") as accordion:
        with gr.Row(elem_id="charges-controls"):
            inspect = gr.Button("Inspect charges", size="sm", variant="secondary")
            previous = gr.Button("Previous charge window", size="sm", interactive=False)
            following = gr.Button("Next charge window", size="sm", interactive=False)
        with gr.Accordion("Pricing JSON or saved receipt", open=False, elem_id="charges-pricing-controls"):
            upload = gr.UploadButton("Load pricing JSON", file_types=[".json"], type="filepath", size="sm")
            status = gr.HTML(charges_status("No pricing terms loaded."), elem_id="charges-pricing-status")
            preview = gr.HTML(render_pricing_terms_preview(None), elem_id="charges-pricing-preview")
            with gr.Row(elem_classes=["charges-form-row"]):
                rule = gr.Dropdown([], label="Pricing rule", interactive=False, elem_id="charges-rule")
                positions = gr.Textbox(label="Model response positions", max_lines=1, elem_id="charges-positions",
                    info="For example, 1, 4–8. Leave blank to match exact recorded identities only.")
            scenario = gr.Checkbox(label="Allow out-of-period or undated rows", value=False, elem_id="charges-scenario")
            with gr.Row(elem_classes=["charges-form-row"]):
                add = gr.Button("Add rule selection", size="sm", interactive=False)
                remove = gr.Button("Remove rule selections", size="sm", interactive=False)
                apply = gr.Button("Apply pricing", size="sm", variant="primary", interactive=False)
                clear = gr.Button("Clear pricing", size="sm", interactive=False)
            selections = gr.HTML("", elem_id="charges-pricing-selections")
            discovery = gr.HTML("", elem_id="charges-pricing-discovery")
        export = gr.Button("Export pricing receipt", size="sm", interactive=False, elem_id="charges-export")
        receipt_payload = gr.Textbox(visible=False)
        result = gr.HTML(charges_status(), elem_id="charges-result")
        state = gr.State(_empty_state())
    return ChargesRefs(accordion, inspect, previous, following, result, upload, status, preview, discovery, selections,
                       rule, positions, scenario, add, remove, apply, clear, export, receipt_payload, state)


def _reset() -> dict[str, Any]:
    off = gr.update(interactive=False)
    return {"previous": off, "following": off, "result": charges_status(), "upload": None,
            "status": charges_status("No pricing terms loaded."), "preview": render_pricing_terms_preview(None),
            "discovery": "", "selections": "", "rule": gr.update(choices=[], value=None, interactive=False),
            "positions": "", "scenario": False, "add": off, "remove": off, "apply": off, "clear": off,
            "export": off, "receipt_payload": "", "state": _empty_state()}


def load_slots(refs: ChargesRefs) -> dict[str, Any]:
    return {"charges_" + key: getattr(refs, key) for key in _reset()}


def pack_load() -> dict[str, Any]:
    return {"charges_" + key: value for key, value in _reset().items()}


def _selected_positions(value: str, eligible: frozenset[int]) -> list[int]:
    """Resolve inclusive user-entered ranges to the model responses inside them.

    A range may cross user turns and tool rows; it selects only eligible
    positions. A part that holds none, or repeats a response selected by an
    earlier part, is rejected. Spans are sliced, never materialized.
    """
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 16_384:
        raise PricingBindingsError("invalid_selection")
    ordered = sorted(eligible)
    positions: set[int] = set()
    for part in value.split(","):
        match = _RANGE.fullmatch(part.strip())
        if match is None:
            raise PricingBindingsError("invalid_position")
        first = int(match[1])
        last = int(match[2]) if match[2] is not None else first
        if not first <= last <= MAX_POSITION:
            raise PricingBindingsError("invalid_position")
        start, stop = bisect_left(ordered, first), bisect_right(ordered, last)
        if start == stop:
            raise PricingBindingsError("invalid_position")
        if len(positions) + stop - start > MAX_SELECTED_POSITIONS:
            raise PricingBindingsError("position_limit")
        selected = ordered[start:stop]
        if not positions.isdisjoint(selected):
            raise PricingBindingsError("conflicting_positions")
        positions.update(selected)
    return sorted(positions)


def _receipt(index, terms, selections) -> PricingReceipt:
    bindings = None
    if selections:
        bindings = validate_pricing_bindings({"schema_version": 1, "usage_snapshot_sha256": index.usage_snapshot_sha256,
            "pricing_id": terms.pricing_id, "pricing_version": terms.pricing_version, "terms_sha256": terms.sha256,
            "selections": selections})
        resolve_pricing_bindings(bindings, terms, index.usage_snapshot_sha256, index.eligible_positions)
    return PricingReceipt(index.usage_snapshot_sha256, terms, bindings)


def _pricing_upload(value, request):
    if not isinstance(value, (str, Path)):
        raise PricingTermsError("not_local_path")
    path = Path(value)
    if getattr(request, "session_hash", None) is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
        raise PricingTermsError("not_local_path")
    return load_pricing_input(path)


def bind(refs: ChargesRefs, shared: SharedState, workflow_state: gr.State, group_by: gr.Dropdown) -> None:
    inputs = [shared.state_run, workflow_state, refs.state, group_by]
    keys = tuple(_reset())
    outputs = [getattr(refs, key) for key in keys]

    def pack(updates):
        return tuple(updates.get(key, gr.skip()) for key in keys)

    def show(run, state, grouping, offset):
        view = run.view("charges", group_by=grouping, offset=offset, limit=_LIMIT, receipt=state["active"])
        data = view.data
        window = data["window"]
        state.update(loaded=True, group_by=grouping, offset=window["offset"],
                     next_offset=window["offset"] + window["returned"] if window["has_more"] else None)
        return {"result": render_charges(data, epoch=state["epoch"]),
                "discovery": render_pricing_bindings_discovery(data, epoch=state["epoch"]),
                "previous": gr.update(interactive=state["offset"] > 0),
                "following": gr.update(interactive=state["next_offset"] is not None)}

    def handle(run, navigation, state, grouping, request, *, action, value=None, rule=None, positions=None, scenario=False):
        session_hash = getattr(request, "session_hash", None)
        if not is_latest_run(session_hash, run):
            return pack({})
        if run is None or not run.steps:
            return pack({**_reset(), "result": charges_status("No trajectory loaded.")})
        epoch = navigation.get("epoch") if isinstance(navigation, dict) else None
        if not isinstance(epoch, str) or not epoch or len(epoch) > 128:
            return pack({**_reset(), "result": charges_status("Workflow navigation is not ready.")})
        if not isinstance(grouping, str) or grouping not in _GROUPS:
            return pack({"status": charges_status("Choose a supported usage grouping.")})
        if not isinstance(state, dict) or state.get("epoch") != epoch:
            if action not in {"inspect", "load"}:
                return pack({})
            state = {**_empty_state(), "epoch": epoch}
        else:
            state = dict(state)
        updates: dict[str, Any] = {}
        error = "Charges are unavailable for this session."
        try:
            if action in {"inspect", "group", "previous", "next"}:
                if action != "inspect" and not state["loaded"]:
                    return pack({})
                if action in {"previous", "next"} and state["group_by"] != grouping:
                    return pack({})
                offset = (max(0, state["offset"] - _LIMIT) if action == "previous" else
                          state["next_offset"] if action == "next" else 0)
                if offset is None:
                    return pack({})
                updates.update(show(run, state, grouping, offset))
            elif action == "load":
                error = "Pricing terms could not be loaded."
                selected = _pricing_upload(value, request)
                terms = selected.terms if isinstance(selected, PricingReceipt) else selected
                selections = []
                if state["terms"] is not None:
                    ensure_pricing_revision_compatible(validate_pricing_terms(state["terms"]), terms)
                if state["active"] is not None:
                    ensure_pricing_revision_compatible(PricingReceipt.from_dict(state["active"]).terms, terms)
                if isinstance(selected, PricingReceipt):
                    index = run._charges_index
                    if selected.usage_snapshot_sha256 != index.usage_snapshot_sha256:
                        raise PricingBindingsError("stale_usage_snapshot")
                    if selected.bindings is not None:
                        resolve_pricing_bindings(selected.bindings, terms, index.usage_snapshot_sha256, index.eligible_positions)
                        selections = selected.bindings.to_dict()["selections"]
                state.update(terms=terms.to_dict(), selections=selections)
                updates.update(show(run, state, grouping, 0))
                updates.update(status=charges_status("Pricing preview is ready. Apply to calculate modeled charges."),
                    preview=render_pricing_terms_preview(terms), selections=render_pricing_selections(selections),
                    rule=gr.update(choices=[(f"{item.rule_id} · {item.provider_id}/{item.model_id}", item.rule_id) for item in terms.rules],
                                   value=None, interactive=True), positions="", scenario=False,
                    add=gr.update(interactive=True), remove=gr.update(interactive=bool(selections)),
                    apply=gr.update(interactive=True), clear=gr.update(interactive=True), upload=None)
            elif action == "clear":
                state.update(terms=None, selections=[], active=None)
                updates.update(_reset())
                updates.update(show(run, state, grouping, 0))
            elif state["terms"] is not None:
                terms = validate_pricing_terms(state["terms"])
                if action == "add":
                    if not isinstance(rule, str) or terms.rule(rule) is None or not isinstance(positions, str) or not positions.strip():
                        return pack({"status": charges_status("Choose a pricing rule and enter response positions.")})
                    error = "The selected positions are invalid or already assigned."
                    index = run._charges_index
                    selected_positions = _selected_positions(positions, index.eligible_positions)
                    proposed = [*state["selections"], {"rule_id": rule, "positions": selected_positions, "allow_outside_period": scenario}]
                    bindings = _receipt(index, terms, proposed).bindings
                    state["selections"] = bindings.to_dict()["selections"]
                    updates.update(positions="", scenario=False)
                elif action == "remove":
                    state["selections"] = []
                elif action == "apply":
                    error = "Pricing could not be applied. Review the terms and selections."
                    receipt = _receipt(run._charges_index, terms, state["selections"])
                    state["active"] = receipt.to_dict()
                    updates.update(show(run, state, grouping, 0))
                    updates.update(receipt_payload=receipt.to_json(), export=gr.update(interactive=True))
                updates.update(selections=render_pricing_selections(state["selections"]),
                               remove=gr.update(interactive=bool(state["selections"])),
                               status=charges_status("Pricing applied." if action == "apply" else
                                   "Pricing preview is ready. Apply to calculate modeled charges."))
        except (PricingTermsError, PricingBindingsError, OSError):
            updates = {"status": charges_status(error), **({"upload": None} if action == "load" else {})}
            return pack(updates if is_latest_run(session_hash, run) else {})
        except Exception:  # noqa: BLE001 -- render a safe error without clearing valid applied inputs
            logger.exception("Charges panel action failed")
            return pack({"status": charges_status(error), "result": charges_status(error)} if is_latest_run(session_hash, run) else {})
        return pack({**updates, "state": state} if is_latest_run(session_hash, run) else {})

    def inspect(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="inspect")

    def previous(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="previous")

    def following(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="next")

    def grouped(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="group")

    def load(run, navigation, state, grouping, value, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="load", value=value)

    def add(run, navigation, state, grouping, rule, positions, scenario, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="add", rule=rule, positions=positions, scenario=scenario)

    def remove(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="remove")

    def apply(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="apply")

    def clear(run, navigation, state, grouping, request: gr.Request):
        return handle(run, navigation, state, grouping, request, action="clear")

    common = {"outputs": outputs, "concurrency_id": "charges", "trigger_mode": "multiple", "show_progress": "hidden"}
    for event, callback in ((refs.inspect.click, inspect), (refs.previous.click, previous), (refs.following.click, following),
                            (group_by.change, grouped), (refs.remove.click, remove), (refs.apply.click, apply), (refs.clear.click, clear)):
        event(fn=callback, inputs=inputs, api_name="charges_" + callback.__name__, **common)
    refs.accordion.expand(fn=inspect, inputs=inputs, api_name=False, **common)
    refs.upload.upload(fn=load, inputs=[*inputs, refs.upload], api_name="charges_load", **common)
    refs.add.click(fn=add, inputs=[*inputs, refs.rule, refs.positions, refs.scenario], api_name="charges_add", **common)
    refs.export.click(fn=None, inputs=[refs.receipt_payload], outputs=None, js=_DOWNLOAD_RECEIPT, api_name=False)
