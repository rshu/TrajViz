"""Render the bounded privacy preview for an explicit local bundle operation."""
from __future__ import annotations

import html
from typing import Any

from ...i18n import attrs, text

_CLASSES = {
    "recorded_text": "Recorded message and reasoning text", "tool_io": "Tool inputs and outputs",
    "recorded_paths_and_source_labels": "Recorded paths and source labels", "native_raw_metadata": "Native metadata",
    "captured_client_requests": "Saved client requests", "attached_timing": "Saved timing capture",
    "recorded_charges": "Recorded charges", "review_note_history_and_aliases": "Review history and aliases",
    "recorded_identifiers": "Recorded identifiers", "media_references": "Media references",
    "retained_text_fields": "Retained text fields",
}
# Panel attachments stay local to their panel. A bundle reads the capture
# saved in the loaded trajectory, which an exporter may not expect.
_ATTACHED_CAPTURES = ("Captures attached in Workflow or Prompt Evolution are not included. "
                      "Load a trajectory saved with the capture to include it.")


def status(message: str) -> str:
    return '<p class="analysis-bundle-status" role="status">' + text(message) + "</p>"


def render_preview(preview: dict[str, Any], *, exporting: bool = False) -> str:
    """``exporting`` adds the exporter's hint when a requested capture is unavailable."""
    def escaped(value: object) -> str:
        return html.escape(str(value))

    source, archive = preview["source"], preview["archive"]
    privacy = preview["privacy"]
    parts = ['<section class="analysis-bundle-preview">', '<p>',
             text("{steps} recorded steps · {size} archive bytes", steps=source["step_count"], size=archive["byte_size"]),
             '</p><p>', text("Archive checksum"), ' <code>', escaped(archive["sha256"]), '</code></p>',
             '<ul ', attrs("Bundle members", attribute="aria-label"), '>']
    for member in preview["members"]:
        parts.extend(('<li><code>', escaped(member["name"]), '</code> · ', str(member["byte_size"]),
                      ' ', text("bytes"), '<br><code>', escaped(member["sha256"]), '</code></li>'))
    parts.append('</ul>')
    selection = preview["selection"]
    if previews := preview.get("artifact_previews"):
        parts.extend(("<p>", text("Bundled artifact previews ({count})", count=len(previews)), "</p><ul>"))
        for asset in previews:
            detail = (text("Metadata-free PNG preview. Visible pixels are retained.")
                      if asset["transform"] == "metadata_free_png"
                      else text("Text preview. Credential-shaped matches masked before clipping ({count}).", count=asset["masked_matches"]))
            parts.extend(("<li>", text("Workflow position {position}", position=asset["step_position"]), " · ", detail))
            if asset["text_truncated"]:
                parts.extend((" ", text("The text preview was clipped.")))
            parts.append("</li>")
        parts.append("</ul>")
    parts.extend(('<p>', text("Native metadata included" if selection["raw"] else "Native metadata omitted"), '</p>'))
    omissions = {item["component"]: item["reason"] for item in preview["omissions"]}
    if selection["request_capture"] or omissions.get("request_capture") == "not_available":
        parts.extend(('<p>', text("Saved client requests included" if selection["request_capture"] else "No saved client requests are available"), '</p>'))
    if selection["wait_capture"] or omissions.get("wait_capture") == "not_available":
        parts.extend(('<p>', text("Saved timing capture included" if selection["wait_capture"] else "No saved timing capture is available"), '</p>'))
    if exporting and "not_available" in (omissions.get("request_capture"), omissions.get("wait_capture")):
        parts.extend(('<p>', text(_ATTACHED_CAPTURES), '</p>'))
    if privacy["notes"] is not None:
        notes = privacy["notes"]
        parts.extend(('<p>', text("Review notes · Notes {notes} · Revisions {revisions} · Retained bodies {bodies}",
            notes=notes["total_notes"], revisions=notes["total_revisions"], bodies=notes["retained_bodies"]),
            ' ', text("Withdrawal keeps prior note revisions."), '</p>'))
    scan = privacy["scan"]
    parts.extend(('<p>', text("Credential-shaped matches: {count}.", count=scan["candidate_matches"]),
                  ' ', text("This scan is heuristic."), '</p>'))
    if not scan["complete"]:
        parts.extend(('<p>', text("The scan stopped at its configured bounds."), '</p>'))
    parts.extend(('<details><summary>', text("Included data and scan details"), '</summary><ul>'))
    for category in privacy["classes"]:
        label = _CLASSES.get(category["id"])
        parts.extend(('<li>', text(label) if label else escaped(category["id"]), ' · ', str(category["fields"]), ' ', text("fields"), '</li>'))
    for match in scan["match_fields"]:
        parts.extend(('<li><code>', escaped(match["path"]), '</code> · ', str(match["count"]), ' ', text("matches"), '</li>'))
    if scan["match_fields_truncated"]:
        parts.extend(('<li>', text("Additional match locations omitted."), '</li>'))
    parts.append('</ul></details></section>')
    return ''.join(parts)
