"""Preview and exchange offline bundles with explicit user selections."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import logging
from pathlib import Path
from threading import Lock
from typing import Any

import gradio as gr

from ...analysis_bundle import BundleError, _open_verified_bundle, prepare_analysis_bundle, read_analysis_bundle
from ...i18n import normalize_language, translate
from ..presenters.analysis_bundle import render_preview, status
from ..session import session_from_run
from . import artifacts_panel, review_notes_panel
from .local_artifact_upload import LocalArtifactUpload, is_client_upload
from .load import pack_load_outputs
from .shared import is_latest_run, record_latest_run
from .upload import _TEMP_ANALYSIS_BUNDLE_PREFIX, _export_off, clear_staged_download, stage_gradio_download

logger = logging.getLogger(__name__)

CSS = """
#analysis-bundle-panel{min-width:0;overflow-wrap:anywhere}
#analysis-bundle-panel code{white-space:break-spaces}
.analysis-bundle-preview{font-size:13px;color:#1f2937;line-height:1.5}
.analysis-bundle-preview ul{padding-inline-start:18px}
.analysis-bundle-preview details{margin-top:8px}
.analysis-bundle-status{font-size:13px;color:#475569}
"""
_SAVED_CAPTURES = ("Uses only captures saved in the loaded trajectory. Captures attached or cleared in "
                   "Workflow or Prompt Evolution do not change the bundle.")


_DOWNLOAD_GUARD = """
() => {
    if (window.__tvBundleDownloadGuard) return;
    window.__tvBundleDownloadGuard = true;
    const download = '#analysis-bundle-download';
    const checkboxes = '#analysis-bundle-options input[type="checkbox"]';
    let revision = 0;
    let artifactRevision = 0;
    const choices = () => Array.from(document.querySelectorAll(checkboxes), box => box.checked);
    window.tvBundleExportSelection = () => [...choices(), String(revision), String(artifactRevision)];
    window.tvBundleArtifactRevision = () => String(artifactRevision);
    const staleSelection = () => {
        const preview = document.querySelector('#analysis-bundle-export-preview [data-bundle-choices]');
        if (!preview || preview.dataset.bundleChoices !== choices().map(Number).join('')) return true;
        return preview.hasAttribute('data-bundle-artifact-edit') && Number(preview.dataset.bundleArtifactEdit) !== artifactRevision;
    };
    const disableStaleButton = () => {
        if (!staleSelection()) return;
        const element = document.querySelector(download);
        const button = element?.matches('button') ? element : element?.querySelector('button');
        if (button) button.disabled = true;
    };
    document.addEventListener('input', (event) => {
        if (event.target.matches?.(checkboxes)) {
            revision += 1;
            disableStaleButton();
        } else if (event.target.matches?.('#artifact-upload input[type="file"], #artifact-reference input')) {
            artifactRevision += 1;
            disableStaleButton();
        }
    }, true);
    document.addEventListener('click', (event) => {
        if (event.target.closest?.('#artifact-reference [role="option"], #artifact-upload button')) {
            artifactRevision += 1;
            disableStaleButton();
        }
        if (!event.target.closest?.(download) || !staleSelection()) return;
        event.preventDefault();
        event.stopImmediatePropagation();
    }, true);
}
"""
_SELECTION_JS = """(...values) => {
    const selection = window.tvBundleExportSelection?.();
    return selection?.length === 7 ? [...values.slice(0, -7), ...selection] : values;
}"""
_ARTIFACT_REVISION_JS = """(...values) => window.tvBundleArtifactRevision
    ? [...values.slice(0, -1), window.tvBundleArtifactRevision()] : values"""


def _browser_revision(value: object) -> int | None:
    if isinstance(value, str) and 1 <= len(value) <= 12 and value.isascii() and value.isdecimal():
        return int(value)
    return None


def _artifact_choice(reference, value) -> tuple[str | None, str | None]:
    return (reference if isinstance(reference, str) else None,
            str(value) if isinstance(value, (str, Path)) else None)


class _BundleExportState:
    def __init__(self) -> None:
        self.revision = 0
        self.browser_revision = -1
        self.choices: tuple[bool, bool, bool, bool, bool] | None = None
        self.notes_sha256: str | None = None
        self.artifact_revision = -1
        self.latest_artifact: tuple[str | None, str | None] | None = None
        self.bundled_artifact: tuple[str | None, str | None] | None = None
        self.lock = Lock()

    def __deepcopy__(self, memo):
        # Gradio copies the default once per browser. Each browser owns its
        # export revision and lock, including these callbacks' overlapping work.
        return type(self)()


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
    export_revision: Any
    artifact_revision: Any


def layout() -> BundleRefs:
    with gr.Accordion("Analysis bundles", open=False, elem_id="analysis-bundle-panel"):
        gr.HTML("<style>" + CSS + "</style>", js_on_load=f"({_DOWNLOAD_GUARD})();")
        with gr.Accordion("Open an analysis bundle", open=True):
            upload = LocalArtifactUpload(label="Analysis bundle ZIP", file_types=[".zip"], type="filepath", height=92,
                                         elem_id="analysis-bundle-upload")
            with gr.Row():
                inspect = gr.Button("Preview bundle", size="sm", interactive=False, elem_id="analysis-bundle-inspect")
                opened = gr.Button("Open verified bundle", size="sm", variant="primary", interactive=False,
                                   elem_id="analysis-bundle-open")
            import_status = gr.HTML("", elem_id="analysis-bundle-import-status")
            import_preview = gr.HTML("", elem_id="analysis-bundle-import-preview")
            import_state = gr.State({})
        with gr.Accordion("Export an analysis bundle", open=False):
            gr.Markdown("Review the data included in the ZIP before downloading. The recording retains message text and tool data.")
            with gr.Row(elem_id="analysis-bundle-options"):
                raw = gr.Checkbox(label="Include native metadata", elem_id="analysis-bundle-raw")
                request_capture = gr.Checkbox(label="Include saved requests", info=_SAVED_CAPTURES,
                                              elem_id="analysis-bundle-requests")
                wait_capture = gr.Checkbox(label="Include saved timing capture", info=_SAVED_CAPTURES,
                                           elem_id="analysis-bundle-timing")
                review_notes = gr.Checkbox(label="Include applied review notes", elem_id="analysis-bundle-notes")
                artifact_preview = gr.Checkbox(label="Include the selected Workflow artifact preview",
                                               elem_id="analysis-bundle-artifact")
            with gr.Row():
                prepare = gr.Button("Preview bundle export", size="sm", interactive=False, elem_id="analysis-bundle-prepare")
                download = gr.DownloadButton("Download bundle ZIP", size="sm", interactive=False, elem_id="analysis-bundle-download")
            export_status = gr.HTML("", elem_id="analysis-bundle-export-status")
            export_preview = gr.HTML("", elem_id="analysis-bundle-export-preview")
            export_state = gr.State(_BundleExportState())
            export_revision = gr.Textbox(value="", visible=False, elem_id="analysis-bundle-revision")
            artifact_revision = gr.Textbox(value="", visible=False, elem_id="analysis-bundle-artifact-revision")
    return BundleRefs(upload, inspect, opened, import_preview, import_status, import_state, raw, request_capture,
                      wait_capture, review_notes, artifact_preview, prepare, export_preview, export_status, download,
                      export_state, export_revision, artifact_revision)


def _uploaded_path(value: object) -> Path:
    if not isinstance(value, (str, Path)):
        raise ValueError("bundle_upload_missing")
    path = Path(value)
    cache = Path(gr.utils.get_upload_folder()).resolve()
    resolved = path.resolve()
    if (path.is_symlink() or path.suffix.casefold() != ".zip" or not resolved.is_relative_to(cache)
            or not is_client_upload(value)):
        raise ValueError("bundle_upload_invalid")
    return resolved


def _notes_sha(document: dict | None) -> str | None:
    if document is None:
        return None
    content = json.dumps(document, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def bind(refs: BundleRefs, shared, workflow, *, slots, language, prior_load_events):
    export_fields = (refs.export_preview, refs.export_status, refs.download)
    import_fields = (refs.import_preview, refs.import_status, refs.opened, refs.import_state)
    options = (refs.raw, refs.request_capture, refs.wait_capture, refs.review_notes, refs.artifact_preview)
    concurrency = {"concurrency_id": "analysis-bundle", "api_name": False}
    immediate = {"queue": False, "show_progress": "hidden", "api_name": False}
    unchanged = (gr.skip(),) * len(export_fields)

    def clear_export(selection, request: gr.Request, message=""):
        # The caller holds this browser's lock, including during publication.
        selection.revision += 1
        selection.notes_sha256 = None
        selection.bundled_artifact = None
        clear_staged_download(prefix=_TEMP_ANALYSIS_BUNDLE_PREFIX, request=request)
        return "", status(message) if message else "", _export_off()

    def clear_import():
        return "", "", gr.update(interactive=False), {}

    def bundle_upload_changed(value, state, run, request: gr.Request):
        session = getattr(request, "session_hash", None)
        skipped = (gr.skip(),) * len(import_fields)
        if not is_latest_run(session, run):
            return (*skipped, gr.skip())
        try:
            path = _uploaded_path(value)
        except (ValueError, OSError):
            return (*clear_import(), gr.update(interactive=False))
        if state and state.get("path") == str(path) and state.get("previous_run") == id(run):
            # A preview can reach Gradio before the change event for the same upload.
            return (*skipped, gr.update(interactive=True))
        return (*clear_import(), gr.update(interactive=True))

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

    def preview_bundle_export(run, review_state, artifact_state, reference, value, selection, raw, requests, waits,
                              notes, artifact, revision_value, artifact_revision_value, request: gr.Request):
        session = getattr(request, "session_hash", None)
        choices = bool(raw), bool(requests), bool(waits), bool(notes), bool(artifact)
        browser_revision = _browser_revision(revision_value)
        artifact_revision = _browser_revision(artifact_revision_value)
        chosen_artifact = _artifact_choice(reference, value)
        document = (review_state or {}).get("document") if notes and (review_state or {}).get("base") == id(run) else None
        with selection.lock:
            if run is None or not is_latest_run(session, run):
                return unchanged
            if browser_revision is not None:
                if browser_revision < selection.browser_revision:
                    return unchanged
                selection.browser_revision, selection.choices = browser_revision, choices
            elif selection.choices is not None and selection.choices != choices:
                return unchanged
            if artifact:
                if artifact_revision is not None and artifact_revision < selection.artifact_revision:
                    return unchanged
                if (selection.latest_artifact is not None and selection.latest_artifact != chosen_artifact
                        and (artifact_revision is None or artifact_revision == selection.artifact_revision)):
                    return unchanged
            clear_export(selection, request)
            if notes and document is None:
                return "", status("Apply review notes before including them."), _export_off()
            if artifact:
                if (not artifact_state or artifact_state.get("run_id") != id(run)
                        or reference not in artifact_state.get("references", {}) or value is None):
                    return "", status("Choose a recorded reference and a local file in Workflow Artifacts."), _export_off()
                selection.latest_artifact = selection.bundled_artifact = chosen_artifact
                if artifact_revision is not None:
                    selection.artifact_revision = artifact_revision
            selection.notes_sha256 = _notes_sha(document)
            revision = selection.revision

        def current():
            return selection.revision == revision and is_latest_run(session, run)

        @contextmanager
        def publish_guard():
            with selection.lock:
                yield current()

        try:
            assets = {reference: artifacts_panel._selected_bytes(value)} if artifact else None
            plan = prepare_analysis_bundle(run, profile="recorded" if raw else "canonical", notes=document,
                                           include_request_capture=bool(requests), include_wait_capture=bool(waits), artifacts=assets)
            content = plan.to_zip_bytes()
            signature = "".join("1" if option else "0" for option in choices)
            artifact_marker = f' data-bundle-artifact-edit="{artifact_revision}"' if artifact and artifact_revision is not None else ""
            preview = f'<div data-bundle-choices="{signature}"{artifact_marker}>{render_preview(plan.preview(), exporting=True)}</div>'
            with selection.lock:
                if not current():
                    return unchanged

            def write_bundle(directory):
                path = Path(directory) / "trajectory-analysis.zip"
                path.write_bytes(content)
                return str(path)

            prepared = stage_gradio_download(write_bundle, prefix=_TEMP_ANALYSIS_BUNDLE_PREFIX, request=request,
                                             publish_guard=publish_guard)
            with selection.lock:
                if not current():
                    return unchanged
                if not prepared.get("interactive"):
                    return clear_export(selection, request, "The bundle could not be prepared.")
                return preview, status("Review these contents before downloading."), prepared
        except (BundleError, ValueError, OSError):
            with selection.lock:
                if not current():
                    return unchanged
                return clear_export(selection, request, "The bundle could not be prepared.")

    def bundle_options_changed(selection, raw, requests, waits, notes, artifact, revision_value,
                               _artifact_revision, request: gr.Request):
        browser_revision = _browser_revision(revision_value)
        with selection.lock:
            if browser_revision is not None:
                if browser_revision <= selection.browser_revision:
                    return unchanged
                selection.browser_revision = browser_revision
            selection.choices = bool(raw), bool(requests), bool(waits), bool(notes), bool(artifact)
            return clear_export(selection, request)

    def applied_notes_changed(notes, selection, request: gr.Request):
        with selection.lock:
            previous = selection.notes_sha256
            if previous is not None and _notes_sha((notes or {}).get("document")) != previous:
                return clear_export(selection, request, "The applied notes changed. Preview the bundle again.")
            return unchanged

    def artifact_selection_changed(selection, reference, value, revision_value, request: gr.Request):
        artifact_revision = _browser_revision(revision_value)
        chosen = _artifact_choice(reference, value)
        with selection.lock:
            if artifact_revision is not None:
                if artifact_revision < selection.artifact_revision:
                    return unchanged
                selection.artifact_revision = artifact_revision
            selection.latest_artifact = chosen
            if selection.bundled_artifact is not None and chosen != selection.bundled_artifact:
                return clear_export(selection, request, "The selected artifact changed. Preview the bundle again.")
            return unchanged

    def loaded_source_changed(run, selection, request: gr.Request):
        with selection.lock:
            if not is_latest_run(getattr(request, "session_hash", None), run):
                return (gr.skip(),) * (len(export_fields) + len(import_fields) + len(options) + 1)
            selection.choices = selection.latest_artifact = None
            return (*clear_export(selection, request), *clear_import(), *(False for _ in options), gr.update(interactive=run is not None))

    bundle_load_outputs = (*slots.values(), refs.import_status, refs.opened, refs.import_state,
                           *export_fields, *options, refs.prepare)

    def open_verified_analysis_bundle(value, state, old_run, dark, locale, selection, request: gr.Request):
        session = getattr(request, "session_hash", None)
        try:
            path = _uploaded_path(value)
            if (not state or state.get("path") != str(path) or state.get("previous_run") != id(old_run)
                    or not is_latest_run(session, old_run)):
                raise ValueError("bundle_preview_stale")
            # The preview verified these exact bytes; reread and hash them, but
            # decode once and skip its privacy scan in this shared slot.
            run, notes, artifacts = _open_verified_bundle(path, archive_sha256=state["sha256"])
            packed = pack_load_outputs(session_from_run(run), dark=bool(dark))
            packed.update(review_notes_panel.pack_load(run, packed["navigation_state"], notes=notes,
                                                      locale=normalize_language(locale)))
            if artifacts.previews:
                packed.update(artifacts_panel.pack_load(run, bundled={"run_id": id(run), "artifacts": artifacts}))
            if not is_latest_run(session, old_run):
                raise ValueError("bundle_preview_stale")
            record_latest_run(session, run)
            with selection.lock:
                selection.choices = selection.latest_artifact = None
                reset_export = dict(zip(export_fields, clear_export(selection, request), strict=True))
            return {**{slots[key]: packed[key] for key in slots}, **reset_export, **dict.fromkeys(options, False),
                    refs.import_status: status("Opened the verified recording and its included components."),
                    refs.opened: gr.update(interactive=False), refs.import_state: {}, refs.prepare: gr.update(interactive=True)}
        except Exception as exc:  # noqa: BLE001 -- the displayed run stays; the browser gets only the fixed message
            if not isinstance(exc, (BundleError, ValueError, OSError, KeyError)):
                logger.warning("Opening the verified analysis bundle failed.")
            raise gr.Error(translate("The bundle changed or could not be opened. Preview it again.", normalize_language(locale))) from None

    refs.upload.change(bundle_upload_changed, inputs=[refs.upload, refs.import_state, shared.state_run],
                       outputs=(*import_fields, refs.inspect), **concurrency)
    refs.inspect.click(inspect_bundle_upload, inputs=[refs.upload, shared.state_run], outputs=import_fields, **concurrency)
    selection_inputs = [refs.export_state, *options, refs.export_revision, refs.artifact_revision]
    artifact_inputs = [workflow.artifacts.reference, workflow.artifacts.upload]
    refs.prepare.click(preview_bundle_export, inputs=[shared.state_run, workflow.review_notes.state, workflow.artifacts.state,
                       *artifact_inputs, *selection_inputs],
                       outputs=export_fields, js=_SELECTION_JS, **concurrency)
    # Read the visible controls and their edit number directly. Rapid edits
    # can arrive at the server out of order or before Gradio's values settle.
    gr.on([option.input for option in options], bundle_options_changed, inputs=selection_inputs,
          outputs=export_fields, trigger_mode="always_last", js=_SELECTION_JS, **immediate)
    workflow.review_notes.state.change(applied_notes_changed, inputs=[workflow.review_notes.state, refs.export_state],
                                       outputs=export_fields, **immediate)
    gr.on([component.change for component in artifact_inputs], artifact_selection_changed,
          inputs=[refs.export_state, *artifact_inputs, refs.artifact_revision], outputs=export_fields,
          trigger_mode="always_last", js=_ARTIFACT_REVISION_JS, **immediate)
    for event in prior_load_events:
        event.success(loaded_source_changed, inputs=[shared.state_run, refs.export_state],
                      outputs=[*export_fields, *import_fields, *options, refs.prepare], **immediate)
    return refs.opened.click(open_verified_analysis_bundle,
        inputs=[refs.upload, refs.import_state, shared.state_run, shared.state_dark, language, refs.export_state],
        outputs=bundle_load_outputs, **concurrency)
