"""Compact, inert presentation of the canonical import report.

Recorded member names, adapter declarations and warnings stay literal. This
renderer never resolves a path, opens a source or re-inspects a trajectory.
"""

from __future__ import annotations

import html
from collections.abc import Mapping

from ...i18n import attrs, paired_text, text

_ROW_LIMIT = 100
_NOTE_LIMIT = 20
_LIMITATION_ZH = {
    "This report describes the loaded snapshot; saved fingerprints are not freshly verified against disk.":
        "此报告描述已加载的快照，保存的指纹并未重新与磁盘内容核对。",
    "Member names and adapter declarations are provenance, not permission to open files or discover sessions.":
        "成员名称和适配器声明仅用于记录来源，不构成打开文件或发现会话的授权。",
    "An empty unsupported-fields list does not establish that every source field was mapped.":
        "不支持字段列表为空，并不代表全部源字段均已映射。",
    "Source records can merge into steps or supply metadata; read and normalized counts are not a subtraction rule for skipped records.":
        "源记录可能合并为步骤或提供元数据，不能用读取数减去规范化数来计算跳过的记录数。",
    "The read count covers included source members, not every rejected candidate inspected during selection.":
        "读取数仅包含已纳入的源成员，不包括选择过程中检查过的全部未纳入候选项。",
    "Capture completeness and mapping completeness are not established by this report.":
        "此报告不能确认捕获或映射是否完整。",
    "Portable reports are limited to 8 MiB and 100,000 JSON nodes; each metadata or provenance declaration is limited to 1 MiB and 10,000 nodes.":
        "可移植报告最多为 8 MiB 和 100,000 个 JSON 节点；每项元数据或来源声明最多为 1 MiB 和 10,000 个节点。",
}
_STYLE = """<style>
.import-report{color:var(--body-text-color,#192331);font-size:14px}
.import-report .import-facts{display:flex;gap:8px 24px;flex-wrap:wrap;margin:8px 0}
.import-report .import-facts>div{min-width:150px}
.import-report .import-facts strong{font-weight:600}
.import-report .import-table-wrap{overflow:auto;max-width:100%;max-height:32rem;border:1px solid var(--border-color-primary,#dbe3ed);border-radius:6px;margin:12px 0}
.import-report .import-table-wrap:focus-visible{outline:2px solid var(--color-accent,#2563eb);outline-offset:2px}
.import-report table{border-collapse:collapse;min-width:540px;width:100%;font-size:13px}
.import-report th,.import-report td{padding:8px 10px;text-align:left;vertical-align:top;border-bottom:1px solid var(--border-color-primary,#dbe3ed)}
.import-report th{font-weight:600;background:var(--background-fill-secondary,#f7f9fc)}
.import-report code{white-space:normal;overflow-wrap:anywhere;word-break:break-word;color:inherit;font-size:12px}
.import-report .import-digest{min-width:140px;max-width:220px}
.import-report .import-note{font-size:12px;color:inherit;margin:5px 0}
.import-report h4{font-size:14px;margin:12px 0 5px}
.import-report ul{padding-left:20px}
.import-report li{margin:4px 0;overflow-wrap:anywhere}
@media(max-width:600px){.import-report .import-facts{gap:7px 16px}.import-report th,.import-report td{padding:7px}.import-report .import-digest{min-width:110px}}
</style>"""


def _literal(value: object) -> str:
    return f"<code>{html.escape(str(value), quote=True)}</code>"


def _unknown() -> str:
    return paired_text("Unknown", "未知")


def _count(value: object) -> str:
    return f"{value:,}" if type(value) is int and value >= 0 else _unknown()


def _known_text(value: object) -> str:
    return _literal(value) if isinstance(value, str) and value else _unknown()


def _fact(english: str, chinese: str, value: str) -> str:
    return f"<div><strong>{paired_text(english, chinese)}</strong>: {value}</div>"


def _note_list(english: str, chinese: str, values: list, *, translate_limitations: bool = False) -> str:
    if not values:
        return ""
    rows = "".join(
        "<li>" + (paired_text(value, _LIMITATION_ZH[value])
                   if translate_limitations and isinstance(value, str) and value in _LIMITATION_ZH
                   else _literal(value)) + "</li>"
        for value in values[:_NOTE_LIMIT]
    )
    extra = ""
    if len(values) > _NOTE_LIMIT:
        extra = "<p class='import-note'>" + paired_text(
            f"Showing {_NOTE_LIMIT:,} of {len(values):,} entries. The full report JSON retains all entries.",
            f"显示 {len(values):,} 条中的 {_NOTE_LIMIT:,} 条。完整报告 JSON 保留全部条目。",
        ) + "</p>"
    return f"<h4>{paired_text(english, chinese)} ({len(values):,})</h4><ul>{rows}</ul>{extra}"


def import_report_status(*, unavailable: bool = False) -> str:
    """A load-safe empty or unavailable state without old report content."""
    message = (paired_text("Import details are unavailable for this session.", "无法查看此会话的导入详情。")
               if unavailable else paired_text("Load a session to inspect its import details.", "加载会话后可查看导入详情。"))
    return f"<div class='import-report' role='status'>{message}</div>"


def import_member_page_count(report: Mapping) -> int:
    """Return the number of bounded member pages, including a single empty page."""
    return max(1, (len(report.get("members") or ()) + _ROW_LIMIT - 1) // _ROW_LIMIT)


def build_import_report_html(report: Mapping, *, page: int = 1) -> str:
    """Render one member page with report-wide totals and provenance."""
    if type(page) is not int or not 1 <= page <= import_member_page_count(report):
        raise ValueError("invalid_import_member_page")
    start = (page - 1) * _ROW_LIMIT
    adapter = report.get("adapter") or {}
    source = report.get("source") or {}
    counts = report.get("record_counts") or {}
    members = report.get("members") or []
    # A very large import lists some member rows and counts the rest.
    omitted = report.get("members_omitted")
    omitted = omitted if isinstance(omitted, Mapping) else {}
    hidden_included, hidden_skipped = (value if type(value) is int and value > 0 else 0
                                       for value in (omitted.get("included"), omitted.get("skipped")))
    included = sum(member.get("status") == "included" for member in members) + hidden_included
    skipped = sum(member.get("status") == "skipped" for member in members) + hidden_skipped
    facts = "".join((
        _fact("Adapter", "适配器", _known_text(adapter.get("id"))),
        _fact("Adapter version", "适配器版本", _known_text(adapter.get("version"))),
        _fact("Adapter API", "适配器 API", _count(adapter.get("api_version"))),
        _fact("Dialect", "日志方言", _known_text(adapter.get("dialect"))),
        _fact("Format", "格式", _known_text(source.get("format"))),
        _fact("Container", "容器类型", _known_text(source.get("container"))),
    ))
    totals = "".join((
        _fact("Included members", "已纳入的成员", f"{included:,}"),
        _fact("Skipped members", "已跳过的成员", f"{skipped:,}"),
        _fact("Source records read", "读取的源记录", _count(counts.get("read"))),
        _fact("Normalized steps", "规范化步骤", _count(counts.get("normalized"))),
        _fact("Source records skipped", "跳过的源记录", _count(counts.get("skipped"))),
    ))
    labels = (("Member", "成员"), ("Role", "角色"), ("Status", "状态"),
              ("Source records", "源记录"), ("Bytes", "字节数"), ("SHA-256", "SHA-256"))
    headings = "".join(f"<th scope='col'>{paired_text(en, zh)}</th>" for en, zh in labels)
    roles = {"parent": ("Parent", "主日志"), "child": ("Child", "子日志"),
             "manifest": ("Manifest", "清单"), "data": ("Data", "数据"), "container": ("Container", "容器")}
    statuses = {"included": ("Included", "已纳入"), "skipped": ("Skipped", "已跳过")}
    rows = []
    for member in members[start:start + _ROW_LIMIT]:
        role, status = member.get("role"), member.get("status")
        role = paired_text(*roles[role]) if role in roles else _known_text(role)
        status = paired_text(*statuses[status]) if status in statuses else _known_text(status)
        if member.get("reason") is not None:
            status += f"<div class='import-note'>{_literal(member['reason'])}</div>"
        rows.append(
            f"<tr><td>{_known_text(member.get('name'))}</td><td>{role}</td><td>{status}</td>"
            f"<td>{_count(member.get('records'))}</td><td>{_count(member.get('byte_size'))}</td>"
            f"<td class='import-digest'>{_known_text(member.get('sha256'))}</td></tr>"
        )
    region_label = attrs("Recorded source members", attribute="aria-label")
    table = (f"<div class='import-table-wrap' role='region' tabindex='0' {region_label}>"
             f"<table><thead><tr>{headings}</tr></thead><tbody>{''.join(rows)}</tbody></table></div>") if members else (
        "<p class='import-note'>" + paired_text("No source-member details were retained.", "未保留源成员详情。") + "</p>"
    )
    if len(members) > _ROW_LIMIT:
        table += "<p class='import-note' role='status'>" + text(
            "Showing members {first}–{last} of {total}. Counts include every member.",
            first=f"{start + 1:,}", last=f"{start + len(rows):,}", total=f"{len(members):,}",
        ) + "</p>"
    if omitted_count := hidden_included + hidden_skipped:
        listed, total = len(members), len(members) + omitted_count
        table += "<p class='import-note'>" + paired_text(
            f"The report retains {listed:,} of {total:,} member rows within its size limit. Counts include every member.",
            f"受大小限制，报告保留 {total:,} 个成员中的 {listed:,} 行。统计包含全部成员。",
        ) + "</p>"
    declarations = report.get("declarations") or {}
    declared = _note_list("Adapter-declared capabilities", "适配器声明的能力", declarations.get("capabilities") or [])
    notes = "".join((
        _note_list("Import warnings", "导入警告", report.get("warnings") or []),
        _note_list("Known unsupported fields", "已知不支持的字段", report.get("unsupported_fields") or []),
        _note_list("Import limitations", "导入限制", report.get("limitations") or [], translate_limitations=True),
    ))
    explanation = paired_text(
        "Source records may merge into steps or supply metadata. Their difference is not a count of discarded work.",
        "源记录可能合并成步骤，也可能提供元数据。两者之差不代表丢弃的工作数量。",
    )
    completeness = paired_text(
        "Capture and mapping completeness are unknown. Stored hashes describe the loaded snapshot; they are not a fresh file-integrity check. Adapter declarations are not observed runtime evidence.",
        "捕获和映射的完整性未知。保存的哈希描述已加载的快照，不代表刚刚进行了文件完整性检查。适配器声明不等于观测到的运行时证据。",
    )
    return (f"{_STYLE}<section class='import-report'><div class='import-facts'>{facts}</div>"
            f"<div class='import-facts'>{totals}</div><p class='import-note'>{explanation}</p>{table}"
            f"{declared}{notes}<p class='import-note'>{completeness}</p></section>")
