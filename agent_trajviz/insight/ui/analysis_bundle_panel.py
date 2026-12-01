"""Preview and exchange offline bundles with explicit user selections."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import gradio as gr

from ...analysis_bundle import BundleError, prepare_analysis_bundle, read_analysis_bundle
from ...i18n import normalize_language, translate
from ..presenters.analysis_bundle import render_preview, status
from ..session import session_from_run
from . import artifacts_panel, review_notes_panel
from .local_artifact_upload import LocalArtifactUpload
from .load import pack_load_outputs
from .shared import is_latest_run, record_latest_run
from .upload import _TEMP_ANALYSIS_BUNDLE_PREFIX, _export_off, clear_staged_download, stage_gradio_download

CSS = """
#analysis-bundle-panel{min-width:0;overflow-wrap:anywhere}
#analysis-bundle-panel code{white-space:break-spaces}
.analysis-bundle-preview{font-size:13px;color:#1f2937;line-height:1.5}
.analysis-bundle-preview ul{padding-inline-start:18px}
.analysis-bundle-preview details{margin-top:8px}
.analysis-bundle-status{font-size:13px;color:#475569}
"""


@dataclass
class BundleRefs:
    upload: Any
    inspect: Any
    opened: Any
    import_preview: Any
    import_status: Any
    import_state: Any
    raw: Any
    request_capture: Any
    wait_capture: Any
    review_notes: Any
    artifact_preview: Any
    prepare: Any
    export_preview: Any
    export_status: Any
    download: Any
    export_state: Any


def layout() -> BundleRefs:
    with gr.Accordion("Analysis bundles", open=False, elem_id="analysis-bundle-panel"):
        gr.HTML("<style>" + CSS + "</style>")
        with gr.Accordion("Open an analysis bundle", open=True):
            upload = LocalArtifactUpload(label="Analysis bundle ZIP", file_types=[".zip"], type="filepath", height=92,
                                         elem_id="analysis-bundle-upload")
            with gr.Row():
                inspect = gr.Button("Preview bundle", size="sm", elem_id="analysis-bundle-inspect")
                opened = gr.Button("Open verified bundle", size="sm", variant="primary", interactive=False,
                                   elem_id="analysis-bundle-open")
            import_status = gr.HTML("", elem_id="analysis-bundle-import-status")
            import_preview = gr.HTML("", elem_id="analysis-bundle-import-preview")
            import_state = gr.State({})
        with gr.Accordion("Export an analysis bundle", open=False):
            gr.Markdown("Review the data included in the ZIP before downloading. The recording retains message text and tool data.")
            with gr.Row():
                raw = gr.Checkbox(label="Include native metadata", elem_id="analysis-bundle-raw")
                request_capture = gr.Checkbox(label="Include saved requests", elem_id="analysis-bundle-requests")
                wait_capture = gr.Checkbox(label="Include saved timing capture", elem_id="analysis-bundle-timing")
                review_notes = gr.Checkbox(label="Include applied review notes", elem_id="analysis-bundle-notes")
            artifact_preview = gr.Checkbox(label="Include the selected Workflow artifact preview",
                                           elem_id="analysis-bundle-artifact")
            with gr.Row():
                prepare = gr.Button("Preview bundle export", size="sm", interactive=False, elem_id="analysis-bundle-prepare")
                download = gr.DownloadButton("Download bundle ZIP", size="sm", interactive=False, elem_id="analysis-bundle-download")
            export_status = gr.HTML("", elem_id="analysis-bundle-export-status")
            export_preview = gr.HTML("", elem_id="analysis-bundle-export-preview")
            export_state = gr.State({})
    return BundleRefs(upload, inspect, opened, import_preview, import_status, import_state, raw, request_capture,
                      wait_capture, review_notes, artifact_preview, prepare, export_preview, export_status, download, export_state)


def _uploaded_path(value: object) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError("bundle_upload_missing")
    path = Path(value)
    cache = Path(gr.utils.get_upload_folder()).resolve()
    resolved = path.resolve()
    if path.is_symlink() or path.suffix.casefold() != ".zip" or not resolved.is_relative_to(cache):
        raise ValueError("bundle_upload_invalid")
    return resolved


def _notes_sha(document: dict | None) -> str | None:
    if document is None:
        return None
    content = json.dumps(document, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def bind(refs: BundleRefs, shared, workflow, *, slots, language, prior_load_events):
    export_fields = (refs.export_preview, refs.export_status, refs.download, refs.export_state)
    import_fields = (refs.import_preview, refs.import_status, refs.opened, refs.import_state)
    options = (refs.raw, refs.request_capture, refs.wait_capture, refs.review_notes, refs.artifact_preview)
    concurrency = {"concurrency_id": "analysis-bundle", "api_name": False}

    def clear_export(request: gr.Request, message=""):
        clear_staged_download(prefix=_TEMP_ANALYSIS_BUNDLE_PREFIX, request=request)
        return "", status(message) if message else "", _export_off(), {}

    def clear_import():
        return "", "", gr.update(interactive=False), {}

    def inspect_bundle_upload(value, run, request: gr.Request):
        session = getattr(request, "session_hash", None)
        try:
            path = _uploaded_path(value)
            bundle = read_analysis_bundle(path)
            if not is_latest_run(session, run):
                return (gr.skip(),) * len(import_fields)
            snapshot = {"path": str(path), "sha256": bundle.physical_report["sha256"], "previous_run": id(run)}
            return (render_preview(bundle.preview()), status("Bundle verified. Open it to replace the displayed recording."),
                    gr.update(interactive=True), snapshot)
        except (BundleError, ValueError, OSError):
            return "", status("The bundle could not be verified."), gr.update(interactive=False), {}

    def preview_bundle_export(run, review_state, raw, requests, waits, notes, artifact,
                              artifact_state, reference, value, request: gr.Request):
        session = getattr(request, "session_hash", None)
        if run is None or not is_latest_run(session, run):
            return (gr.skip(),) * len(export_fields)
        document = (review_state or {}).get("document") if notes and (review_state or {}).get("base") == id(run) else None
        if notes and document is None:
            return clear_export(request, "Apply review notes before including them.")
        if artifact and (not artifact_state or artifact_state.get("run_id") != id(run)
                         or reference not in artifact_state.get("references", {}) or value is None):
            return clear_export(request, "Choose a recorded reference and a local file in Workflow Artifacts.")
        try:
            assets = {reference: artifacts_panel._selected_bytes(value)} if artifact else None
            plan = prepare_analysis_bundle(run, profile="recorded" if raw else "canonical", notes=document,
                                           include_request_capture=bool(requests), include_wait_capture=bool(waits), artifacts=assets)
            content = plan.to_zip_bytes()

            def write_bundle(directory):
                path = Path(directory) / "trajectory-analysis.zip"
                path.write_bytes(content)
                return str(path)

            prepared = stage_gradio_download(write_bundle, prefix=_TEMP_ANALYSIS_BUNDLE_PREFIX, request=request)
            if not is_latest_run(session, run):
                return clear_export(request)
            if not prepared.get("interactive"):
                return clear_export(request, "The bundle could not be prepared.")
            return (render_preview(plan.preview()), status("Review these contents before downloading."), prepared,
                    {"notes_sha256": _notes_sha(document), "includes_artifact": bool(artifact)})
        except (BundleError, ValueError, OSError):
            return clear_export(request, "The bundle could not be prepared.")

    def bundle_options_changed(request: gr.Request):
        return clear_export(request)

    def applied_notes_changed(notes, export_state, request: gr.Request):
        previous = (export_state or {}).get("notes_sha256")
        if previous is not None and _notes_sha((notes or {}).get("document")) != previous:
            return clear_export(request, "The applied notes changed. Preview the bundle again.")
        return (gr.skip(),) * len(export_fields)

    def artifact_selection_changed(export_state, request: gr.Request):
        if (export_state or {}).get("includes_artifact"):
            return clear_export(request, "The selected artifact changed. Preview the bundle again.")
        return (gr.skip(),) * len(export_fields)

    def loaded_source_changed(run, request: gr.Request):
        if not is_latest_run(getattr(request, "session_hash", None), run):
            return (gr.skip(),) * (len(export_fields) + len(import_fields) + len(options) + 1)
        return (*clear_export(request), *clear_import(), *(False for _ in options), gr.update(interactive=run is not None))

    bundle_load_outputs = (*slots.values(), refs.import_status, refs.opened, refs.import_state,
                           *export_fields, *options, refs.prepare)

    def open_verified_analysis_bundle(value, state, old_run, dark, locale, request: gr.Request):
        session = getattr(request, "session_hash", None)
        try:
            path = _uploaded_path(value)
            if (not state or state.get("path") != str(path) or state.get("previous_run") != id(old_run)
                    or not is_latest_run(session, old_run)):
                raise ValueError("bundle_preview_stale")
            bundle = read_analysis_bundle(path)
            if bundle.physical_report["sha256"] != state["sha256"]:
                raise ValueError("bundle_preview_stale")
            run = bundle.run
            packed = pack_load_outputs(session_from_run(run), dark=bool(dark))
            packed.update(review_notes_panel.pack_load(run, packed["navigation_state"], notes=bundle.notes,
                                                      locale=normalize_language(locale)))
            if bundle._artifacts.previews:
                packed.update(artifacts_panel.pack_load(run, bundled={"run_id": id(run), "artifacts": bundle._artifacts}))
            if not is_latest_run(session, old_run):
                raise ValueError("bundle_preview_stale")
            record_latest_run(session, run)
            reset_export = dict(zip(export_fields, clear_export(request), strict=True))
            return {**{slots[key]: packed[key] for key in slots}, **reset_export, **dict.fromkeys(options, False),
                    refs.import_status: status("Opened the verified recording and its included components."),
                    refs.opened: gr.update(interactive=False), refs.import_state: {}, refs.prepare: gr.update(interactive=True)}
        except (BundleError, ValueError, OSError, KeyError):
            raise gr.Error(translate("The bundle changed or could not be opened. Preview it again.", normalize_language(locale))) from None

    refs.upload.change(clear_import, outputs=import_fields, **concurrency)
    refs.inspect.click(inspect_bundle_upload, inputs=[refs.upload, shared.state_run], outputs=import_fields, **concurrency)
    refs.prepare.click(preview_bundle_export, inputs=[shared.state_run, workflow.review_notes.state, *options,
                       workflow.artifacts.state, workflow.artifacts.reference, workflow.artifacts.upload],
                       outputs=export_fields, **concurrency)
    for option in options:
        option.input(bundle_options_changed, outputs=export_fields, **concurrency)
    workflow.review_notes.state.change(applied_notes_changed, inputs=[workflow.review_notes.state, refs.export_state],
                                       outputs=export_fields, **concurrency)
    for component in (workflow.artifacts.reference, workflow.artifacts.upload):
        component.change(artifact_selection_changed, inputs=refs.export_state, outputs=export_fields, **concurrency)
    for event in prior_load_events:
        event.success(loaded_source_changed, inputs=shared.state_run,
                      outputs=[*export_fields, *import_fields, *options, refs.prepare], **concurrency)
    return refs.opened.click(open_verified_analysis_bundle,
        inputs=[refs.upload, refs.import_state, shared.state_run, shared.state_dark, language],
        outputs=bundle_load_outputs, **concurrency)
