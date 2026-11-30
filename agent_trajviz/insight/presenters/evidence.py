"""Escaped bilingual tables for recorded field provenance."""

from __future__ import annotations

import html
import json

from ...i18n import paired_text

_LABELS = {
    "observed": ("Observed", "已记录"), "derived": ("Derived", "推导值"),
    "estimated": ("Estimated", "估算值"), "partial": ("Partial", "部分可用"),
    "unavailable": ("Unavailable", "未记录"), "unknown": ("Unknown", "未知"),
}
_FIELDS = {
    "tokens.total": ("Total tokens", "总令牌数"), "tokens.input": ("Input tokens", "输入令牌"),
    "tokens.output": ("Output tokens", "输出令牌"), "tokens.reasoning": ("Reasoning tokens", "推理令牌"),
    "tokens.cache_read": ("Cached input", "缓存读取"), "tokens.cache_write": ("Cache writes", "缓存写入"),
    "duration": ("Duration", "耗时"), "tool_duration": ("Tool duration", "工具耗时"),
    "text": ("Text", "文本"), "context": ("Context", "上下文"),
    "tool_inputs": ("Tool input", "工具输入"), "tool_outputs": ("Tool output", "工具输出"),
    "tool_outcomes": ("Tool outcome", "工具结果"),
}
_STYLE = """<style>.field-evidence{color:#1f2937;font-size:13px}.field-evidence p{color:#4b5563}
.field-evidence .fe-scroll{overflow:auto;max-height:32rem;border:1px solid #dbe3ed;border-radius:6px}
.field-evidence table{border-collapse:collapse;width:100%}.field-evidence th,.field-evidence td{padding:7px 9px;border-bottom:1px solid #dbe3ed;text-align:left;vertical-align:top}
.field-evidence th{background:#f1f5f9}.field-evidence code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.field-evidence summary{cursor:pointer}.field-evidence .fe-observed{color:#065f46}.field-evidence .fe-derived{color:#1e40af}.field-evidence .fe-estimated{color:#92400e}
#field-evidence-controls{align-items:flex-end;gap:16px}
#field-evidence-position{padding:0;border:0;background:transparent}
#field-evidence-inspect{align-self:flex-end;min-height:40px}
</style>"""


def _literal(value) -> str:
    if value is None:
        return paired_text("Not available", "不可用")
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
    return "<code>" + html.escape(text[:1000], quote=True) + ("…" if len(text) > 1000 else "") + "</code>"


def evidence_status(english="Load a session to inspect field evidence.", chinese="加载会话后可检查字段依据。") -> str:
    return "<div class='field-evidence' role='status'>" + paired_text(english, chinese) + "</div>"


def quality_summary_html(quality: dict) -> str:
    headings = [paired_text("Field", "字段"), *[paired_text(*_LABELS[key]) for key in _LABELS], paired_text("Total", "总数")]
    rows = []
    for key, item in quality.get("fields", {}).items():
        cells = [paired_text(*_FIELDS[key]) if key in _FIELDS else _literal(key)]
        cells.extend(_literal(item.get(state, 0)) for state in _LABELS)
        cells.append(_literal(item.get("total", 0)))
        rows.append("<tr>" + "".join(f"<td>{value}</td>" for value in cells) + "</tr>")
    note = paired_text(
        "Coverage counts fields in the loaded recording. Derived values use recorded inputs; estimates use heuristics. Missing fields are not measured zeros. Capture completeness remains unknown.",
        "覆盖率统计已加载记录中的字段。推导值基于已记录的输入；估算值使用启发式方法。缺失字段不等于测得的零。捕获完整性仍然未知。",
    )
    return f"{_STYLE}<section class='field-evidence'><p>{note}</p><div class='fe-scroll'><table><thead><tr>" + "".join(
        f"<th scope='col'>{label}</th>" for label in headings
    ) + f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"


def step_evidence_html(data: dict) -> str:
    if data.get("step_position") is None:
        return evidence_status()
    rows = []

    def append_rows(fields, values, prefix=""):
        for key, entry in fields.items():
            state = entry.get("status", "unknown")
            label = paired_text(*_FIELDS[key]) if key in _FIELDS else _literal(key)
            state_label = paired_text(*_LABELS[state]) if state in _LABELS else _literal(state)
            basis = _literal(entry.get("basis"))
            if entry.get("reason"):
                basis += "<br>" + _literal(entry["reason"])
            refs = entry.get("source_refs") or []
            if refs:
                basis += "<details><summary>" + paired_text("Source coordinates", "来源坐标") + "</summary>" + _literal(refs) + "</details>"
            value = _literal(values.get(key)) if key in values else "—"
            rows.append(f"<tr><th scope='row'>{prefix}{label}</th><td class='fe-{state if state in _LABELS else 'unknown'}'>{state_label}</td><td>{value}</td><td>{basis}</td></tr>")

    append_rows(data.get("fields", {}), data.get("values", {}))
    for call in data.get("tool_calls", [])[:100]:
        append_rows(call["fields"], {}, _literal(f"{call['tool_call_index']}: {call['tool_name']}") + " · ")
    headings = (("Field", "字段"), ("Evidence", "依据"), ("Normalized value", "规范化数值"), ("Basis and source", "方法和来源"))
    title = paired_text(f"Step position {data['step_position']}", f"步骤位置 {data['step_position']}")
    index = data.get("workflow_index")
    if isinstance(index, int) and not isinstance(index, bool):
        title += f" · <a href='#tv-step-{index}'>" + paired_text("Open Workflow", "打开工作流") + "</a>"
    note = paired_text(
        "Values use the normalized display model; text is a preview. Source coordinates point to the original saved evidence.",
        "数值使用规范化显示模型；文本为预览。来源坐标指向原始保存记录。",
    )
    return (f"{_STYLE}<section class='field-evidence'><h4>{title}</h4><p>{note}</p><div class='fe-scroll'><table><thead><tr>"
            + "".join(f"<th scope='col'>{paired_text(en, zh)}</th>" for en, zh in headings)
            + f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>")
