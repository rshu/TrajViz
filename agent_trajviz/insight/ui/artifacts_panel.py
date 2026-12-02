"""Inspect inert source references and explicitly selected local file previews."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import translate
from ..presenters import artifact_inventory as present
from .local_artifact_upload import LocalArtifactUpload
from .shared import is_latest_run

_PAGE = 20
_CSS = """
#artifact-panel{min-width:0;overflow-wrap:anywhere}
.artifact-reference-scroll{max-width:100%;overflow:auto}
.artifact-reference-scroll table{width:100%;min-width:460px;text-align:left;border-collapse:collapse}
.artifact-reference-scroll th,.artifact-reference-scroll td{padding:7px;border-bottom:1px solid #e2e8f0}
.artifact-selected img,.artifact-selected video{max-width:100%;height:auto;max-height:520px;object-fit:contain}
.artifact-selected audio{width:100%;max-width:420px}
.artifact-selected pre{max-width:100%;overflow:auto;white-space:pre-wrap}
"""


@dataclass
class ArtifactRefs:
    position: Any
    follow: Any
    inspect: Any
    previous: Any
    following: Any
    results: Any
    status: Any
    reference: Any
    upload: Any
    preview: Any
    selected: Any
    state: Any
    bundled: Any
    preview_bundled: Any


def layout() -> ArtifactRefs:
    with gr.Accordion("Artifacts", open=False, elem_id="artifact-panel"):
        gr.HTML('<style>' + _CSS + '</style><p>' + present.instructions() + '</p>')
        with gr.Row():
            position = gr.Number(label="Filter by Workflow position", minimum=0, precision=0,
                                 elem_id="artifact-position", interactive=False)
            inspect = gr.Button("Inspect recorded references", size="sm", interactive=False, elem_id="artifact-inspect")
        follow = gr.Checkbox(label="Follow selected Workflow step", value=False, interactive=False,
                             elem_id="artifact-follow-selected")
        status = gr.HTML("", elem_id="artifact-status")
        results = gr.HTML("", elem_id="artifact-results")
        with gr.Row():
            previous = gr.Button("Previous artifact references", size="sm", interactive=False, elem_id="artifact-previous")
            following = gr.Button("Next artifact references", size="sm", interactive=False, elem_id="artifact-next")
        with gr.Row():
            reference = gr.Dropdown(label="Artifact reference", choices=[], interactive=False, elem_id="artifact-reference")
            upload = LocalArtifactUpload(label="Choose a local PNG, JPEG, WAV, MP4, or UTF-8 text file", type="filepath", height=85,
                             interactive=False, elem_id="artifact-upload")
        preview = gr.Button("Preview selected file", size="sm", interactive=False, elem_id="artifact-preview")
        preview_bundled = gr.Button("Preview bundled artifact", size="sm", visible=False, interactive=False,
                                    elem_id="artifact-preview-bundled")
        selected = gr.HTML("", elem_id="artifact-selected")
        state = gr.State({})
        bundled = gr.State(None)
    return ArtifactRefs(position, follow, inspect, previous, following, results, status, reference, upload, preview, selected,
                        state, bundled, preview_bundled)


def load_slots(refs: ArtifactRefs) -> dict:
    return {"artifact_" + key: getattr(refs, key) for key in ArtifactRefs.__dataclass_fields__}


def pack_load(run=None, *, bundled=None) -> dict:
    values = {key: gr.update(interactive=False) for key in ("previous", "following", "preview")}
    values.update(position=gr.update(value=None, interactive=run is not None), inspect=gr.update(interactive=run is not None),
        reference=gr.update(choices=[], value=None, interactive=False), upload=gr.update(value=None, interactive=False),
        follow=gr.update(value=False, interactive=run is not None),
        results="", status="", selected="", state={}, bundled=bundled,
        preview_bundled=gr.update(visible=bundled is not None, interactive=False))
    return {"artifact_" + key: value for key, value in values.items()}


def _selected_bytes(value):
    from ..artifact_preview import MAX_ARTIFACT_BYTES
    from ..pricing_terms import _load_local_bytes

    if not isinstance(value, (str, Path)):
        raise ValueError("file_missing")
    path = Path(value)
    resolved = path.resolve()
    cache = Path(gr.utils.get_upload_folder()).resolve()
    if path.is_symlink() or not resolved.is_relative_to(cache):
        raise ValueError("file_unavailable")
    return _load_local_bytes(resolved, max_bytes=MAX_ARTIFACT_BYTES)


def _choices(rows, locale):
    choices = []
    for row in rows:
        source = row["source_ref"]
        kind = translate(present._KINDS.get(row["kind"], "File"), locale)
        label = translate("{kind} at position {position}", locale, kind=kind, position=source["step_position"])
        if source.get("part_index") is not None:
            label += " · " + translate("Part {part}", locale, part=source["part_index"] + 1)
        if row.get("content_index") is not None:
            label += " · " + translate("Content {item}", locale, item=row["content_index"] + 1)
        choices.append((label, row["id"]))
    return choices


def bind(refs: ArtifactRefs, shared, navigation, language):
    fields = ("position", "previous", "following", "results", "status", "reference", "upload", "preview", "selected", "state",
              "preview_bundled")
    outputs = [getattr(refs, key) for key in fields]
    concurrency = {"concurrency_id": "artifact-inspection", "api_name": False}

    def valid_run(run, nav, request):
        return (run is not None and isinstance(nav, dict) and isinstance(nav.get("epoch"), str)
                and is_latest_run(getattr(request, "session_hash", None), run))

    def pack(values):
        return tuple(values.get(key, gr.skip()) for key in fields)

    def result_page(run, nav, value, locale, request, *, offset, state, follow):
        if not valid_run(run, nav, request):
            return pack({})
        from ..artifact_inventory import ArtifactInventoryError, build_artifact_inventory, build_artifact_inventory_index

        previous_state = state if bound(run, nav, state, request) else {}
        index = previous_state.get("index")
        manual_position = previous_state.get("manual_position")
        if follow:
            value = nav.get("selected_position")
            if value is None:
                return pack({"position": gr.update(value=None, interactive=False),
                    "previous": gr.update(interactive=False), "following": gr.update(interactive=False),
                    "results": "", "status": present.status("Select a Workflow step to see its artifact references."),
                    "reference": gr.update(choices=[], value=None, interactive=False),
                    "upload": gr.update(value=None, interactive=False), "preview": gr.update(interactive=False),
                    "preview_bundled": gr.update(interactive=False), "selected": "",
                    "state": {"run_id": id(run), "epoch": nav["epoch"], "index": index, "manual_position": manual_position,
                              "position": None, "follow": True, "references": {}, "offset": 0, "next_offset": None}})
        try:
            if value is not None and (type(value) not in (int, float) or not 0 <= value < len(run.steps) or int(value) != value):
                raise ValueError("invalid_position")
            position = int(value) if value is not None else None
            if index is None:
                index = build_artifact_inventory_index(run)
            report = build_artifact_inventory(run, step_position=position, offset=offset, limit=_PAGE, index=index)
            if not valid_run(run, nav, request):
                return pack({})
        except (ArtifactInventoryError, ValueError) as exc:
            message = ("Some references could not be indexed within the configured limits."
                       if isinstance(exc, ArtifactInventoryError) and exc.code != "invalid_position"
                       else "Choose a valid Workflow position or clear the filter.")
            if not valid_run(run, nav, request):
                return pack({})
            return pack({"position": gr.update(interactive=not follow),
                "previous": gr.update(interactive=False), "following": gr.update(interactive=False),
                "reference": gr.update(choices=[], value=None, interactive=False), "upload": gr.update(value=None, interactive=False),
                "preview": gr.update(interactive=False), "preview_bundled": gr.update(interactive=False),
                "results": "", "selected": "", "state": {},
                "status": present.status(message)})
        window, rows = report["window"], report["rows"]
        choices = _choices(rows, locale)
        state = {"run_id": id(run), "epoch": nav["epoch"], "offset": window["offset"], "next_offset": window["next_offset"],
                 "position": position, "manual_position": manual_position if follow else position, "follow": follow,
                 "index": index, "references": {row["id"]: row for row in rows}}
        available = bool(rows) and not present.unavailable_reference(rows[0])
        return pack({"position": gr.update(value=position, interactive=not follow),
            "previous": gr.update(interactive=window["offset"] > 0), "following": gr.update(interactive=window["has_more"]),
            "results": present.render_references(rows, epoch=nav["epoch"]),
            "status": "" if report["scope"]["index_complete"] else present.status("The reference index reached its limit."),
            "reference": gr.update(choices=choices, value=choices[0][1] if choices else None, interactive=bool(choices)),
            "upload": gr.update(value=None, interactive=available), "preview": gr.update(interactive=available),
            "selected": present.reference_status(rows[0]) if rows else "",
            "state": state, "preview_bundled": gr.update(interactive=available)})

    def inspect_artifacts(run, nav, state, position, follow, locale, request: gr.Request):
        return result_page(run, nav, position, locale, request, offset=0, state=state, follow=follow is True)

    def change_artifact_follow(run, nav, state, position, follow, locale, request: gr.Request):
        if not follow and bound(run, nav, state, request) and state["follow"]:
            position = state["manual_position"]
        return inspect_artifacts(run, nav, state, position, follow, locale, request)

    def follow_artifact_selection(run, nav, state, follow, locale, request: gr.Request):
        if follow is not True or not valid_run(run, nav, request):
            return pack({})
        if bound(run, nav, state, request) and state["follow"] and nav.get("selected_position") == state["position"]:
            return pack({})
        return result_page(run, nav, None, locale, request, offset=0, state=state, follow=True)

    def bound(run, nav, state, request):
        return (valid_run(run, nav, request) and isinstance(state, dict) and state.get("run_id") == id(run)
                and state.get("epoch") == nav.get("epoch"))

    def move_page(run, nav, state, locale, request: gr.Request, *, later):
        if not bound(run, nav, state, request):
            return pack({})
        offset = state["next_offset"] if later else max(0, state["offset"] - _PAGE)
        return (result_page(run, nav, state["position"], locale, request, offset=offset, state=state, follow=state["follow"])
                if offset is not None else pack({}))

    def previous_artifacts(run, nav, state, locale, request: gr.Request):
        return move_page(run, nav, state, locale, request, later=False)

    def next_artifacts(run, nav, state, locale, request: gr.Request):
        return move_page(run, nav, state, locale, request, later=True)

    def preview_local_artifact(run, nav, state, reference, value, request: gr.Request):
        if not bound(run, nav, state, request) or reference not in state["references"]:
            return gr.skip()
        from ..artifact_preview import build_artifact_preview
        from ..pricing_terms import PricingTermsError

        row = state["references"][reference]
        if present.unavailable_reference(row):
            return present.reference_status(row)
        if value is None:
            return present.reference_status(row) or present.status("Choose a local file to preview.")
        try:
            mime = row.get("declared_mime") if "declared_mime" not in row.get("truncated_fields", {}) else None
            preview = build_artifact_preview(_selected_bytes(value), expected_mime=mime, expected_kind=row["kind"], allow_media=True)
            rendered = present.render_selected(preview, row=row, epoch=nav["epoch"], follow=state["follow"])
            return rendered if bound(run, nav, state, request) else gr.skip()
        except PricingTermsError as exc:
            message = "The selected file exceeds the preview limits." if exc.code == "size_limit" else "The selected file is unavailable."
        except (OSError, ValueError):
            message = "The selected file is unavailable."
        return present.status(message) if bound(run, nav, state, request) else gr.skip()

    def preview_bundled_artifact(run, nav, state, reference, bundled, request: gr.Request):
        if not bound(run, nav, state, request) or reference not in state["references"] or not isinstance(bundled, dict):
            return gr.skip()
        if bundled.get("run_id") != id(run):
            return gr.skip()
        preview = bundled["artifacts"].previews.get(reference)
        row = state["references"][reference]
        rendered = (present.status("No bundled preview is available for this reference.") if preview is None
                    else present.render_selected(preview, bundled=True, row=row, epoch=nav["epoch"], follow=state["follow"]))
        return rendered if bound(run, nav, state, request) else gr.skip()

    def localize_references(run, nav, state, reference, locale, request: gr.Request):
        if not bound(run, nav, state, request):
            return gr.skip()
        return gr.update(choices=_choices(state["references"].values(), locale), value=reference)

    def select_artifact_reference(run, nav, state, reference, request: gr.Request):
        if not bound(run, nav, state, request) or reference not in state["references"]:
            return pack({})
        row = state["references"][reference]
        available = not present.unavailable_reference(row)
        return pack({"upload": gr.update(value=None, interactive=available), "preview": gr.update(interactive=available),
                     "preview_bundled": gr.update(interactive=available), "selected": present.reference_status(row)})

    def clear_artifact_preview(run, nav, state, reference, request: gr.Request):
        if not bound(run, nav, state, request) or reference not in state["references"]:
            return gr.skip()
        return present.reference_status(state["references"][reference])

    source = [shared.state_run, navigation]
    inspect_inputs = [*source, refs.state, refs.position, refs.follow, language]
    refs.inspect.click(inspect_artifacts, inputs=inspect_inputs, outputs=outputs, **concurrency)
    refs.follow.input(change_artifact_follow, inputs=inspect_inputs, outputs=outputs, **concurrency)
    navigation.change(follow_artifact_selection, inputs=[*source, refs.state, refs.follow, language],
                      outputs=outputs, trigger_mode="always_last", show_progress="hidden", **concurrency)
    for button, callback in ((refs.previous, previous_artifacts), (refs.following, next_artifacts)):
        button.click(callback, inputs=[*source, refs.state, language], outputs=outputs, **concurrency)
    refs.preview.click(preview_local_artifact, inputs=[*source, refs.state, refs.reference, refs.upload],
                       outputs=refs.selected, **concurrency)
    refs.preview_bundled.click(preview_bundled_artifact, inputs=[*source, refs.state, refs.reference, refs.bundled],
                               outputs=refs.selected, **concurrency)
    language.change(localize_references, inputs=[*source, refs.state, refs.reference, language],
                    outputs=refs.reference, **concurrency)
    reference_inputs = [*source, refs.state, refs.reference]
    refs.reference.input(select_artifact_reference, inputs=reference_inputs, outputs=outputs, **concurrency)
    refs.upload.upload(clear_artifact_preview, inputs=reference_inputs, outputs=refs.selected, **concurrency)
    refs.upload.clear(clear_artifact_preview, inputs=reference_inputs, outputs=refs.selected, **concurrency)
