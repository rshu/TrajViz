"""Escaped, bilingual presentation of a local catalog and its pinned evidence."""

from __future__ import annotations

import html
import json

from ...i18n import paired_text

STYLE = """<style>
.tv-library {color:var(--ov-text,#1f2937);font-size:13px;min-width:0;max-width:100%}
.tv-library p {margin:6px 0;overflow-wrap:anywhere}
.tv-library .library-scroll {overflow:auto;max-height:28rem;border:1px solid #dbe3ed;border-radius:8px}
.tv-library table {width:100%;border-collapse:collapse;min-width:560px}
.tv-library th,.tv-library td {padding:9px 10px;vertical-align:top;text-align:left;border-bottom:1px solid #e2e8f0}
.tv-library th {background:#f1f5f9;white-space:nowrap}
.tv-library code,.tv-library pre {color:inherit;white-space:pre-wrap;overflow-wrap:anywhere}
.tv-library .library-muted {color:var(--ov-muted,#64748b)}
#session-library-panel {min-width:0}
#library-search-controls,#library-actions {align-items:flex-end;gap:12px}
@media(max-width:520px){
 #library-search-controls>.form {flex-basis:100%!important}
 #library-actions>button {flex-basis:100%!important}
}
</style>"""

_STATES = {
    "ready": ("Ready", "可用"), "changed_since_index": ("Changed since index", "索引后已变化"),
    "source_missing": ("Source missing", "源记录缺失"), "source_unreadable": ("Source unreadable", "源记录无法读取"),
    "scope_unavailable": ("Scope unavailable", "源范围不可用"), "parse_failed": ("Parse failed", "解析失败"),
    "size_limited": ("Size limited", "超过大小限制"), "not_checked": ("Not checked", "未检查"),
}
_FACETS = {"format": ("Format", "格式"), "model": ("Models", "模型"), "provider": ("Providers", "提供商"),
           "agent": ("Agents", "智能体"), "project": ("Projects", "项目"), "status": ("Source state", "源状态")}


def literal(value, *, limit=500) -> str:
    text = str(value) if not isinstance(value, (dict, list)) else json.dumps(value, ensure_ascii=False)
    return html.escape(text[:limit]) + ("…" if len(text) > limit else "")


def status(english: str, chinese: str) -> str:
    return STYLE + "<section class='tv-library' role='status'><p>" + paired_text(english, chinese) + "</p></section>"


def results(page: dict) -> str:
    total = page.get("total_matches")
    complete = page.get("complete") is True
    text = (paired_text(f"{total:,} matching sessions" if isinstance(total, int) else "Match count unavailable",
                        f"匹配 {total:,} 个会话" if isinstance(total, int) else "匹配数量不可用")
            + " · " + paired_text("Complete query" if complete else "Incomplete query",
                                   "查询完整" if complete else "查询未完成"))
    rows = []
    for item in page.get("items", []):
        entry = item.get("entry") or {}
        title = entry.get("title") or entry.get("relative_source") or item.get("entry_id") or ""
        hits = item.get("hits") or []
        excerpts = "<br>".join(literal(hit.get("excerpt", ""), limit=240) for hit in hits[:2])
        rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in (
            "<strong>" + literal(title, limit=160) + "</strong><br><code>" + literal(entry.get("relative_source", "")) + "</code>",
            literal(entry["format"]) if entry.get("format") else paired_text("Unknown", "未知"),
            literal(", ".join(str(model) for model in entry.get("models", [])) or "—"),
            paired_text(*_STATES.get(item.get("status") or entry.get("status"), ("Unknown", "未知"))), excerpts or "—",
        )) + "</tr>")
    headers = [paired_text("Session", "会话"), paired_text("Format", "格式"), paired_text("Models", "模型"),
               paired_text("Source state", "源状态"), paired_text("Matching text", "匹配文本")]
    facets = page.get("facets") or {}
    facet_html = ""
    for key, values in facets.items():
        labels = []
        for value in values if isinstance(values, list) else []:
            label = value.get("value")
            name = (paired_text("Unknown", "未知") if label is None else
                    paired_text(*_STATES[label]) if key == "status" and label in _STATES else literal(label))
            labels.append(name + " (" + literal(value.get("count", "—")) + ")")
        facet_html += "<p><b>" + paired_text(*_FACETS.get(key, (key, key))) + ":</b> " + " · ".join(labels) + "</p>"
    coverage = page.get("coverage") or {}
    return (STYLE + "<section class='tv-library'><p>" + text + "</p><div class='library-scroll'><table><thead><tr>"
            + "".join("<th scope='col'>" + label + "</th>" for label in headers)
            + "</tr></thead><tbody>" + "".join(rows) + "</tbody></table></div><details><summary>"
            + paired_text("Facets and index coverage", "筛选统计与索引覆盖情况") + "</summary>" + facet_html
            + "<p>" + paired_text(
                "Message search covers opted-in visible text. Hidden text, tool output and omitted text are outside this index.",
                "消息搜索仅覆盖明确选择索引的可见文本，隐藏文本、工具输出和省略的文本不在该索引中。",
            ) + "</p><details><summary>" + paired_text("Raw coverage counters", "原始覆盖计数")
            + "</summary><pre>" + literal(coverage, limit=5000) + "</pre></details></details></section>")


def pinned(entries: list[dict]) -> str:
    rows = "".join("<li>" + literal(item.get("title") or item.get("relative_source") or item["entry_id"])
                   + " <code>" + literal(item["revision"], limit=12) + "</code></li>" for item in entries)
    return "<section class='tv-library'><p>" + paired_text(
        f"{len(entries)} pinned revisions in your selection", f"当前选择固定了 {len(entries)} 个修订版本",
    ) + "</p><ul>" + rows + "</ul></section>"


def hit_detail(run, hit: dict | None, rendered_count: int) -> str:
    if hit is None:
        return status("Opened the complete recording. Select a matching step to inspect its saved text.",
                      "已打开完整记录。可选择匹配步骤来检查其保存的文本。")
    position = hit.get("step_position")
    if type(position) is not int or not 0 <= position < len(run.steps):
        return status("The recorded hit no longer resolves; refresh the library.", "记录中的匹配位置已无法定位，请刷新会话库。")
    step = run.steps[position]
    part_index = hit.get("part_index")
    parts = step.get("parts") or []
    part = parts[part_index] if type(part_index) is int and 0 <= part_index < len(parts) else {}
    text = part.get("text") if isinstance(part, dict) else None
    text = text if isinstance(text, str) else str(hit.get("excerpt") or "")
    label = paired_text(f"Saved hit · step position {position}", f"保存的匹配文本 · 步骤位置 {position}")
    index = step.get("index")
    indices = [row.get("index") for row in run.steps[:rendered_count]]
    if position < rendered_count and type(index) is int and indices.count(index) == 1:
        navigation = f"<a href='#tv-step-{index}'>" + paired_text("Open Workflow step", "打开工作流步骤") + "</a>"
    else:
        navigation = paired_text(
            "This hit is outside the rendered Workflow window. The text below is from the exact full-recording step; session totals still include it.",
            "此匹配项位于工作流渲染窗口之外。下方文本来自完整记录中的准确步骤，会话总量仍包含该步骤。",
        )
    return (STYLE + "<section class='tv-library'><h4>" + label + "</h4><p>" + navigation + "</p><pre>"
            + literal(hit.get("excerpt") or "", limit=3000) + "</pre><details><summary>"
            + paired_text("Recorded message text", "记录中的消息文本") + "</summary><pre>" + literal(text, limit=20000)
            + "</pre></details><details><summary>" + paired_text("Source coordinates", "源坐标")
            + "</summary><pre>" + literal(hit.get("source_ref") or {}, limit=5000) + "</pre></details></section>")
