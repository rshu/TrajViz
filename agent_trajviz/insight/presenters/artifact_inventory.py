"""Workflow artifact references and separately selected local preview data."""
from __future__ import annotations

import base64
import html
from typing import TYPE_CHECKING, Any

from ...i18n import attrs, text

if TYPE_CHECKING:
    from ..artifact_preview import ArtifactPreview

_KINDS = {"image": "Image", "audio": "Audio", "video": "Video", "file": "File"}
_STATES = {"reference_only": "Recorded reference only", "redacted": "Redacted in the recording",
           "hidden": "Hidden in the recording", "unknown": "Availability unknown"}


def instructions() -> str:
    return text("Recorded references are shown as text. Choose a local file to preview it alongside a reference.")


def status(message: str) -> str:
    return '<p class="artifact-status" role="status">' + text(message) + '</p>'


def render_references(rows: list[dict[str, Any]], *, epoch: str) -> str:
    if not rows:
        return status("No recorded artifact references in this view.")
    parts = ['<div class="artifact-reference-scroll" tabindex="0"><table><thead><tr>']
    parts.extend('<th scope="col">' + text(label) + '</th>' for label in
                 ("Workflow position", "Artifact type", "Recorded availability", "Recorded reference"))
    parts.append('</tr></thead><tbody>')
    for row in rows:
        position = row["source_ref"]["step_position"]
        link = (f'<a href="#tv-position-{position}" data-artifact-epoch="{html.escape(epoch, quote=True)}">'
                + text("Workflow position {position}", position=position) + '</a>')
        details = [html.escape(str(row[key])) for key in ("declared_mime", "declared_locator") if row.get(key)]
        parts.extend(('<tr><td>', link, '</td><td>', text(_KINDS.get(row["kind"], "File")), '</td><td>',
                      text(_STATES.get(row["availability"], "Availability unknown")), '</td><td><code>',
                      '<br>'.join(details) if details else '—', '</code></td></tr>'))
    parts.append('</tbody></table></div>')
    return ''.join(parts)


def unavailable_reference(row: dict[str, Any]) -> bool:
    return row["availability"] in {"hidden", "redacted"}


def reference_status(row: dict[str, Any]) -> str:
    if unavailable_reference(row):
        return status(_STATES[row["availability"]])
    if row["reference_detail"] == "not_retained":
        return status("The recording kept the reference without the media bytes.")
    if row["availability"] == "unknown":
        return status("The recording does not say whether media is available.")
    if row["reference_detail"] == "presence_only":
        return status("The recording marked an artifact without keeping its bytes.")
    return ""


def render_selected(preview: ArtifactPreview, *, bundled: bool = False, row: dict[str, Any] | None = None,
                    epoch: str = "", follow: bool = False) -> str:
    if preview.status != "ready":
        if preview.reason_code == "video_decoder_unavailable":
            return status("MP4 previews require a compatible local FFmpeg and FFprobe.")
        message = {"unsupported_preview": "This file type has no local preview.",
                   "invalid_bytes": "The selected file could not be decoded.",
                   "size_limited": "The selected file exceeds the preview limits.",
                   "type_mismatch": "The selected file has a different media type."}.get(
                       preview.status, "The selected file could not be previewed.")
        return status(message)
    label = "Bundled artifact preview" if bundled else "Selected local file"
    association = "Preview included in this bundle." if bundled else "This selection is associated with the reference in this browser."
    checksum = "Original file checksum recorded in bundle" if bundled else "Selected file checksum"
    size = preview.original_byte_size
    if bundled:
        size = len(preview.preview_bytes or (preview.text or "").encode("utf-8"))
    parts = ['<section class="artifact-selected">', '<p>', text(label), ' · <code>',
             html.escape((preview.preview_mime if bundled else preview.sniffed_mime) or ""), '</code> · ',
             text("{size} bytes", size=size), '</p><p>',
             text(association), '</p><p>',
             text(checksum), ' <code>', html.escape(preview.original_sha256 or ""), '</code></p>']
    if preview.preview_mime == "image/png" and preview.preview_bytes is not None:
        data = base64.b64encode(preview.preview_bytes).decode("ascii")
        parts.extend(('<img src="data:image/png;base64,', data, '" ',
                      attrs("Selected artifact image", attribute="aria-label"), ' alt="Selected artifact image"/>'))
    if row is not None:
        source = row["source_ref"]
        position = source["step_position"]
        escaped_epoch = html.escape(epoch, quote=True)
        source_link = f'<a href="#tv-position-{position}" data-artifact-epoch="{escaped_epoch}">'
        parts.extend(('<p>', source_link, text("Workflow position {position}", position=position), '</a>'))
        if source.get("part_index") is not None:
            parts.extend((' · ', text("Part {part}", part=source["part_index"] + 1)))
        if row.get("content_index") is not None:
            parts.extend((' · ', text("Content {item}", item=row["content_index"] + 1)))
        parts.append('</p>')
        media_tag = {"audio/wav": "audio", "video/mp4": "video"}.get(preview.preview_mime or "")
        if media_tag and preview.preview_bytes is not None:
            data = base64.b64encode(preview.preview_bytes).decode("ascii")
            label = "Selected artifact audio" if media_tag == "audio" else "Selected artifact video"
            parts.extend((f'<div data-artifact-media-epoch="{escaped_epoch}" data-artifact-media-position="{position}"'
                          f' data-artifact-media-follow="{str(follow).lower()}">',
                          f'<{media_tag} controls preload="metadata" ', attrs(label, attribute="aria-label"),
                          f' src="data:{preview.preview_mime};base64,{data}"></{media_tag}>',
                          '<p data-artifact-media-error hidden role="status">',
                          text("This browser could not play the media preview."), '</p></div>'))
    if preview.text is not None:
        parts.extend(('<pre>', html.escape(preview.text), '</pre>'))
        if preview.text_truncated:
            parts.extend(('<p>', text("The text preview is truncated."), '</p>'))
    parts.append('</section>')
    return ''.join(parts)
