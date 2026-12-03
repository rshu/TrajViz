"""Local request-capture controls and inert, bounded request metadata."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import html
from itertools import islice
import json
import math
from pathlib import Path
from typing import Any

import gradio as gr

from ...i18n import text, translate

SOURCES = frozenset({"auto", "captured", "trajectory"})
CSS = """
#prompt-capture-controls{align-items:flex-end;gap:8px;min-width:0}
#prompt-capture-controls>*{min-width:0;max-width:100%}
#prompt-capture-controls button{min-height:38px;line-height:1.25;white-space:normal}
.pc-client-meta{font-size:12px;color:#475569;overflow-wrap:anywhere;margin:8px 0}
.pc-client-meta dl{margin:8px 0}.pc-client-meta dt{font-weight:600}.pc-client-meta dd{margin:0 0 6px}
.pc-client-meta code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.pc-client-meta pre{max-height:240px;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere;background:#f8fafc!important;color:#0f172a!important;padding:10px;border-radius:6px}
.pc-parameter-scroll{max-width:100%;overflow:auto;max-height:28rem;border:1px solid #dce3ef;border-radius:7px;margin:8px 0}
.pc-parameter-scroll table{border-collapse:collapse;width:100%;font-size:12px}
.pc-parameter-scroll th,.pc-parameter-scroll td{padding:7px 9px;text-align:left;vertical-align:top;border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere}
.pc-parameter-scroll th{background:#f1f5f9}
.pc-parameter-scroll caption{padding:8px;text-align:left;font-weight:600}
@media(max-width:640px){#prompt-capture-controls{flex-wrap:wrap}.pc-parameter-scroll th,.pc-parameter-scroll td{padding:6px}}
"""


@dataclass(frozen=True)
class CaptureRefs:
    upload: gr.UploadButton
    detach: gr.Button
    source: gr.Dropdown
    status: gr.HTML
    state: gr.State


def source_choices(language: str = "en") -> list[tuple[str, str]]:
    return [(translate(label, language), value) for label, value in
            (("Automatic", "auto"), ("Captured client requests", "captured"), ("Trajectory evidence", "trajectory"))]


def initial_state(run: Any = None) -> dict[str, Any]:
    has_capture = run is not None and (getattr(run, "_request_capture", None) is not None
        if hasattr(run, "_request_capture") else getattr(run, "request_capture", None) is not None)
    return {"base": run, "shown": None, "source": "auto", "has_capture": has_capture,
            "message": "Request capture saved with the recording." if has_capture else ""}


def selected_state(run: Any, state: Any) -> dict[str, Any]:
    return dict(state) if isinstance(state, dict) and state.get("base") is run else initial_state(run)


def selected_run(run: Any, state: Mapping[str, Any]) -> Any:
    return state.get("shown") if state.get("shown") is not None else run


def status_html(message: str) -> str:
    return "<div class='pc-client-meta' role='status'>" + text(message) + "</div>" if message else ""


def layout() -> CaptureRefs:
    with gr.Accordion("Recorded client requests", open=False, elem_id="prompt-capture-panel"):
        gr.Markdown("Attach recorded client request JSON. Inspection is local.")
        with gr.Row(elem_id="prompt-capture-controls"):
            upload = gr.UploadButton("Attach request capture", type="filepath", file_types=[".json"], size="sm", min_width=160,
                                     elem_id="prompt-capture-upload")
            detach = gr.Button("Clear request capture", size="sm", interactive=False, min_width=160, elem_id="prompt-capture-detach")
            source = gr.Dropdown(source_choices(), value="auto", label="Prompt evidence source", interactive=False, min_width=160,
                                 elem_id="prompt-evidence-source")
        status = gr.HTML("", elem_id="prompt-capture-status")
        state = gr.State(initial_state())
    return CaptureRefs(upload, detach, source, status, state)


def read_upload(value: Any, request: Any) -> Mapping[str, Any]:
    from ..request_capture import RequestCaptureError, read_request_capture_file

    if not isinstance(value, (str, Path)):
        raise RequestCaptureError("invalid_capture_upload")
    path = Path(value)
    if getattr(request, "session_hash", None) is not None and not path.resolve().is_relative_to(Path(gr.utils.get_upload_folder()).resolve()):
        raise RequestCaptureError("invalid_capture_upload")
    return read_request_capture_file(path)


def error_message(error: Exception) -> str:
    code = getattr(error, "code", "")
    if code == "size_limit":
        return "Request capture is too large to attach."
    return ("Request capture does not match this trajectory." if isinstance(code, str) and code in {"capture_snapshot_mismatch", "capture_step_count_mismatch", "request_context_mismatch"}
            else "Request capture could not be attached.")


def _json_preview(value: Any, *, chars: int = 1200) -> tuple[str, bool]:
    """Render a bounded original-value preview without copying large containers."""
    shortened = False
    nodes, remaining = 80, chars
    def walk(item: Any, depth: int = 0) -> Any:
        nonlocal shortened, nodes, remaining
        nodes -= 1
        if nodes < 0 or depth > 4 or remaining <= 0:
            shortened = True
            return "…"
        if isinstance(item, str):
            limit = min(remaining, 512)
            remaining -= min(len(item), limit)
            shortened |= len(item) > limit
            return item[:limit] + ("…" if len(item) > limit else "")
        if item is None or type(item) is bool:
            return item
        if type(item) is int and item.bit_length() <= 256:
            return item
        if type(item) is float and math.isfinite(item):
            return item
        if isinstance(item, Mapping):
            shortened |= len(item) > 12
            return {str(key)[:128]: walk(child, depth + 1) for key, child in islice(item.items(), 12)}
        if isinstance(item, (list, tuple)):
            shortened |= len(item) > 12
            return [walk(child, depth + 1) for child in item[:12]]
        shortened = True
        return "…"
    rendered = json.dumps(walk(value), ensure_ascii=False, indent=2, allow_nan=False)
    return html.escape(rendered[:chars], quote=True), shortened or len(rendered) > chars


def _fields(values: Any, *, empty: str = "Not recorded") -> str:
    """Name the listed fields; ``empty`` describes a recorded empty list."""
    labels = {"system": "Instructions", "tools": "Tool definitions", "messages": "Messages", "parameters": "Request parameters"}
    if not isinstance(values, (list, tuple)):
        return text("Not recorded")
    return " · ".join(text(labels[value]) if isinstance(value, str) and value in labels else
                      "<code>" + html.escape(str(value)[:96]) + "</code>" for value in values[:16]) or text(empty)


def _source_bindings(detail: Mapping[str, Any], workflow_epoch: str | None) -> str:
    bindings = detail.get("source_bindings")
    if not isinstance(bindings, list) or not bindings:
        return ""
    items = []
    for item in bindings[:40]:
        if not isinstance(item, Mapping) or type(item.get("step_position")) is not int or item["step_position"] < 0:
            continue
        position = item["step_position"]
        target, source = (html.escape(str(item.get(name, ""))[:512]) for name in ("request_pointer", "source_pointer"))
        label = text("Workflow position {position}", position=position)
        if workflow_epoch:
            epoch = html.escape(workflow_epoch, quote=True)
            label = f"<a href='#tv-position-{position}' data-prompt-source-epoch='{epoch}'>{label}</a>"
        items.append(f"<li><code>{target}</code> · {label} <code>{source}</code></li>")
    extra = "<p>" + text("Evidence JSON lists all source links.") + "</p>" if len(bindings) > 40 else ""
    return ("<details><summary>" + text("Recorded source links") + "</summary><p>"
            + text("The capture declares these source locations. Their recorded values match the saved request.")
            + "</p><ul>" + "".join(items) + "</ul>" + extra + "</details>")


def provenance_html(detail: Mapping[str, Any], *, workflow_epoch: str | None = None) -> str:
    if detail.get("capture_basis") != "recorded_client_json":
        return ""
    parts = ["<div class='pc-client-meta'><strong>" + text("Recorded client JSON") + "</strong> · "
             + text("Provider processing is not recorded.") + "<details><summary>" + text("Client request provenance") + "</summary><dl>"]
    sources = detail.get("sources")
    source = sources[0] if isinstance(sources, (list, tuple)) and sources and isinstance(sources[0], Mapping) else {}
    response = detail.get("response")
    response = response if isinstance(response, Mapping) else {}
    for value, label in ((source.get("capture_id"), "Capture ID"), (detail.get("id"), "Request ID"),
                         (response.get("response_id"), "Response ID"), (response.get("status"), "Recorded response status"),
                         (response.get("finish_reason"), "Recorded finish reason"),
                         (source.get("capture_sha256"), "Request capture SHA-256"), (detail.get("provider"), "Recorded provider")):
        if isinstance(value, str):
            parts.append("<dt>" + text(label) + "</dt><dd><code>" + html.escape(value[:512]) + "</code></dd>")
    for key, label, empty in (("known_fields", "Known request fields", "Not recorded"),
                              ("omitted_fields", "Omitted request fields", "No fields omitted")):
        parts.append("<dt>" + text(label) + "</dt><dd>" + _fields(detail.get(key), empty=empty) + "</dd>")
    parts.append("</dl>")
    if "parameters" in detail and "parameters" in detail.get("known_fields", ()):
        preview, shortened = _json_preview(detail["parameters"], chars=6000)
        parts.append("<strong>" + text("Recorded request parameters") + "</strong><pre>" + preview + "</pre>")
        if shortened:
            parts.append("<p>" + text("Parameter preview shortened.") + "</p>")
    return "".join(parts) + "</details>" + _source_bindings(detail, workflow_epoch) + "</div>"


def parameter_changes_html(detail: Mapping[str, Any]) -> str:
    changes = detail.get("changes")
    entries = changes.get("parameter_changes") if isinstance(changes, Mapping) else None
    if not isinstance(entries, (list, tuple)) or not entries:
        return ""
    rows = []
    shortened = len(entries) > 40
    for entry in entries[:40]:
        if not isinstance(entry, Mapping):
            continue
        values = []
        for side in ("before", "after"):
            if entry.get(side + "_known") is True:
                preview, clipped = _json_preview(entry.get(side), chars=1200)
                shortened |= clipped
                values.append("<pre>" + preview + "</pre>")
            else:
                values.append(text("Absent from request"))
        name = html.escape(str(entry.get("name") or "")[:160])
        rows.append("<tr><th scope='row'><code>" + name + "</code></th><td>" + values[0] + "</td><td>" + values[1] + "</td></tr>")
    return ("<div class='pc-client-meta pc-parameter-scroll' tabindex='0'><table><caption>" + text("Request parameter changes")
            + "</caption><thead><tr>" + "".join("<th scope='col'>" + text(label) + "</th>" for label in ("Parameter", "Previous request", "This request"))
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table>"
            + ("<p>" + text("Parameter preview shortened.") + "</p>" if shortened else "") + "</div>")
