"""Present recorded repository lineage with exact Workflow links."""
from __future__ import annotations

from html import escape
from typing import Any

from ...i18n import attrs, text

_BASIS = {
    "claude_code_complete_read": "Complete recorded read",
    "claude_code_original_file": "Recorded file before edit",
    "opencode_completed_write_payload": "Payload of a completed write",
    "claude_code_structured_patch": "Recorded structured hunk",
    "recorded_patch_input": "Hunk in patch input",
    "recorded_edit_pair": "Recorded old and new text",
    "recorded_git_rename_header": "Rename in Git patch",
    "recorded_patch_move": "Move in patch input",
    "recorded_inverse_fragment": "Inverse edit fragment",
    "recorded_git_head_result": "HEAD at recorded query",
    "recorded_git_commit_receipt": "Commit reported by Git",
    "recorded_git_revert_receipt": "Revert commit reported by Git",
    "recorded_git_revert_request": "Requested Git revert",
}
_KINDS = {"file_version": "File version", "hunk": "Patch hunk", "rename": "Rename",
          "revert": "Revert evidence", "commit": "Commit identity"}
_STYLE = """<style>
.repository-lineage-scroll{max-width:100%;overflow:auto}
.repository-lineage-scroll:focus-visible{outline:2px solid var(--color-accent,#2563eb)}
.repository-lineage-scroll table{width:100%;min-width:600px;text-align:left;border-collapse:collapse}
.repository-lineage-scroll td,.repository-lineage-scroll th{vertical-align:top;padding:8px;border-bottom:1px solid var(--border-color-primary)}
.repository-lineage-scroll pre{max-height:16rem;overflow:auto;white-space:pre-wrap;overflow-wrap:anywhere}
.repository-lineage-scroll code{overflow-wrap:anywhere}
</style>"""


def _literal(value: str | None) -> str:
    return f"<code>{escape(value)}</code>" if value is not None else "—"


def _link(reference: dict[str, Any] | None, label: str, epoch: str | None) -> str:
    position = reference.get("step_position") if reference else None
    if type(position) is not int or position < 0:
        return ""
    source = f' data-repository-lineage-epoch="{escape(epoch, quote=True)}"' if epoch is not None else ""
    return f'<a href="#tv-position-{position}"{source}>' + text(label, position=position) + "</a>"


def _preview(value: str) -> str:
    # The first newline after <pre> is stripped by HTML parsers, and raw
    # carriage returns are normalized. Keep both in the recorded preview.
    escaped = escape(value).replace("\r", "&#13;")
    return f"<pre><code>{escaped}</code></pre>"


def _range(start: int | None, count: int | None) -> str:
    if start is None or count is None:
        return text("Line range unavailable")
    return text("Starts at line {start} · {count} lines", start=start, count=count)


def _detail(row: dict[str, Any], epoch: str | None) -> str:
    kind = row["kind"]
    value = row[kind if kind != "file_version" else "version"]
    if kind == "file_version":
        return (text("{size} bytes", size=value["byte_size"]) + " · " + _literal(value["sha256"])
                + "<details><summary>" + text("View recorded file text") + "</summary>"
                + _preview(value["text_preview"])
                + ("<p>" + text("The text preview is truncated.") + "</p>" if value["preview_truncated"] else "")
                + "</details>")
    if kind == "hunk":
        sections = []
        for side, label in (("old", "Before"), ("new", "After")):
            fragment = value.get(side + "_text")
            sections.extend(("<h5>", text(label), "</h5><p>",
                             _range(value.get(side + "_start"), value.get(side + "_count")), "</p>"))
            if isinstance(fragment, str):
                sections.append(_preview(fragment))
        if value["before_version_id"] is not None:
            sections.extend(("<p>", text("The old range matches the recorded file before the edit."), "</p>"))
        return "<details><summary>" + text("View hunk ranges and text") + "</summary>" + "".join(sections) + "</details>"
    if kind == "rename":
        return _literal(value["from_path"]) + " → " + _literal(value["to_path"])
    if kind == "commit":
        pieces = [_literal(value["oid"])]
        if value.get("identity_basis") == "abbreviated_receipt":
            pieces.append(text("Abbreviated commit identity"))
        head = _link(value.get("head_result_source_ref"), "Exact HEAD result at position {position}", epoch)
        if head:
            pieces.append(head)
        if value.get("reverted_oid"):
            pieces.append(text("Requested revert target") + " " + _literal(value["reverted_oid"]))
        return "<br>".join(pieces)
    return (_literal(value["requested_commit_oid"]) if value["requested_commit_oid"] is not None
            else _link(value["inverse_source_ref"], "Inverse of edit at position {position}", epoch))


def render_repository_lineage(report: dict[str, Any], *, epoch: str | None = None) -> str:
    rows, window = report["rows"], report["window"]
    if not rows:
        return '<p role="status">' + text("No recorded repository lineage is available.") + "</p>"
    parts = [_STYLE, '<p role="status">',
             text("Showing observations {first}–{last} of {total}.", first=window["offset"] + 1,
                  last=window["offset"] + len(rows), total=window["total"]), "</p>"]
    if report["coverage"]["rows_truncated"]:
        parts.extend(("<p>", text("Repository lineage reached the observation limit."), "</p>"))
    parts.extend(('<div class="repository-lineage-scroll" role="region" tabindex="0" ',
                  attrs("Repository lineage", attribute="aria-label"), "><table><thead><tr>"))
    for label in ("Repository observation", "Recorded path", "Workflow and task", "Details"):
        parts.extend(('<th scope="col">', text(label), "</th>"))
    parts.append("</tr></thead><tbody>")
    for row in rows:
        owner = row["task"]
        result = _link(row["result_source_ref"], "Result at position {position}", epoch)
        refs = (_link(row["source_ref"], "Call at position {position}", epoch), result,
                _link(owner["prompt_ref"], "Task request at position {position}", epoch) if owner else "")
        parts.extend(("<tr><td><strong>", text(_KINDS[row["kind"]]), "</strong><br>",
                      text(_BASIS.get(row["basis"], "Recorded repository evidence")), "</td><td>",
                      _literal(row["path"]), "</td><td>", "<br>".join(filter(None, refs)),
                      "</td><td>", _detail(row, epoch), "</td></tr>"))
    parts.append("</tbody></table></div>")
    return "".join(parts)
