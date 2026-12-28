"""Render task usage and recorded evidence without reinterpreting the session."""

from __future__ import annotations

import html
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from ...awe._engine.trajectory import EDIT, WRITE
from ...awe.inspection_render import _STYLE
from ...i18n import attrs, paired_text, text
from ..parser import cache_read_share

_DETAIL_LIMIT = 30
_TASK_LIMIT = 100
_STATUS = {
    "candidate": ("Overnight candidate", "可考虑夜间运行", "Review the recorded local checks before scheduling.", "安排运行前，请确认记录中的本地检查。"),
    "review": ("Needs review", "需要人工确认", "Confirm the scope and prerequisites before scheduling.", "安排运行前，请确认范围和前置条件。"),
    "blocked": ("Blocked", "受阻", "Resolve the recorded blocker before scheduling.", "安排运行前，请解决记录中的阻碍。"),
    "none": ("No recorded remaining work", "未记录剩余工作", "The session has no explicit follow-up to schedule.", "会话中没有明确可安排的后续工作。"),
}
_CSS = """<style>
.session-tasks .task-nav{display:flex;flex-wrap:wrap;gap:6px;margin:14px 0}
.session-tasks .task-nav a{display:inline-flex;align-items:center;gap:6px;padding:5px 12px;border:1px solid var(--ov-border,#cbd5e1);border-radius:999px;font-size:12.5px;font-weight:550;font-variant-numeric:tabular-nums;color:var(--ov-text,#192331);background:var(--ov-card,#ffffff);text-decoration:none;transition:background-color 0.15s ease,border-color 0.15s ease,color 0.15s ease}
.session-tasks .task-nav a:hover,.session-tasks .task-nav a:focus-visible{border-color:var(--ov-accent,#1d4ed8);background:color-mix(in srgb,var(--ov-accent,#1d4ed8) 6%,var(--ov-card,#ffffff));outline:2px solid transparent;color:var(--ov-accent,#1d4ed8)}
.session-tasks article{scroll-margin-top:72px}
.session-tasks .task-prompt{white-space:pre-wrap;font-weight:500;line-height:1.55}
.session-tasks .task-ledger{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,240px),1fr));gap:0;background:var(--ov-card,#ffffff);border:1px solid var(--ov-border,#dbe3ed);border-radius:14px;overflow:hidden;box-shadow:0 3px 8px -3px rgba(15,23,42,0.04)}
.session-tasks .task-ledger>div{position:relative;border:0;border-radius:0;padding:13px 16px;background:transparent}
.session-tasks .task-ledger>div+div::before{content:"";position:absolute;left:0;top:14px;bottom:14px;border-left:1px dotted color-mix(in srgb,var(--ov-text,#0f172a) 16%,transparent);pointer-events:none}
.session-tasks .task-outcomes{padding:10px 14px;border:1px solid var(--ov-border,#dbe3ed);border-left:2.5px solid #64748b;background:color-mix(in srgb,var(--ov-text,#0f172a) 2%,var(--ov-card,#ffffff));border-radius:12px;margin:10px 0}
.session-tasks .task-outcomes p{margin:3px 0}
.session-tasks .task-evidence-row{margin:7px 0}
.session-tasks .task-file-outcomes{display:block;font-size:12px;color:var(--ov-muted,#5b6473)}
.session-tasks .task-topline{display:flex;align-items:baseline;justify-content:space-between;gap:8px;flex-wrap:wrap}
.session-tasks .task-topline a{font-size:12px;font-weight:550;color:var(--ov-accent,#1d4ed8)}
.session-tasks .task-coverage{font-size:12px;color:var(--ov-muted,#5b6473);font-variant-numeric:tabular-nums}
.session-tasks .task-usage{margin:8px 0}
@media(max-width:600px){.session-tasks .task-ledger{grid-template-columns:1fr}.session-tasks .task-ledger>div+div::before{display:none}.session-tasks .task-ledger>div+div{border-top:1px dotted color-mix(in srgb,var(--ov-text,#0f172a) 16%,transparent)}.session-tasks .task-nav{gap:5px}.session-tasks .task-nav a{padding:6px 11px}}
</style>"""


def _quote(value: object, limit: int = 600) -> str:
    value = str(value) if value is not None else ""
    return html.escape(value if len(value) <= limit else value[:limit].rstrip() + "…", quote=True)


def _usage(usage: dict) -> str:
    observed, missing, partial = usage["observed"], usage["missing"], usage.get("partial", 0)
    if partial:
        total = paired_text(f"At least {usage['tokens']:,} tokens recorded", f"至少记录了 {usage['tokens']:,} 个令牌")
        total += " · " + paired_text("1 partial usage record" if partial == 1 else f"{partial:,} partial usage records", f"{partial:,} 条用量记录不完整")
    elif not observed:
        total = paired_text("Token usage unavailable", "暂无令牌用量") if missing else paired_text("No usage records", "没有用量记录")
    else:
        total = paired_text(f"{usage['tokens']:,} observed tokens", f"已记录 {usage['tokens']:,} 个令牌")
    if missing:
        total += " · " + paired_text("1 missing usage record" if missing == 1 else f"{missing:,} missing usage records", f"缺少 {missing:,} 条用量记录")
    cache_records = usage.get("cached_input_observed", 0)
    if cache_records:
        cached = usage["cached_input"]
        if cache_records < observed + partial + missing:
            detail = paired_text(f"At least {cached:,} cached input tokens", f"至少记录了 {cached:,} 个缓存命中输入令牌")
        else:
            detail = paired_text(f"{cached:,} cached input tokens", f"{cached:,} 个缓存命中输入令牌")
            share = cache_read_share(cached, usage["tokens"]) if not partial and not missing else None
            if share is not None:
                detail += " " + paired_text(f"({share:.1%} of total)", f"（占总量 {share:.1%}）")
        total += " · " + detail
    elif observed or partial or missing:
        total += " · " + paired_text("Cached input unavailable", "暂无缓存命中输入用量")
    return total


def _breakdown(value: object) -> str:
    if not isinstance(value, Mapping):
        return ""
    parts = []
    for key, english, chinese in (
        ("input", "Recorded input", "记录中的输入"),
        ("fresh_input", "Derived fresh input", "推导出的新增输入"),
        ("cached_input", "Cached input", "缓存命中输入"),
        ("cache_write", "Cache write", "写入缓存"),
        ("output", "Output", "输出"),
        ("reasoning", "Reasoning", "推理"),
        ("unclassified", "Usage without full breakdown", "缺少完整分项的用量"),
    ):
        row = value.get(key)
        if not isinstance(row, Mapping):
            continue
        count = row.get("tokens")
        amount = f"{count:,}" if type(count) is int else paired_text("Unavailable", "暂无数据")
        known = row.get("observed", 0) + row.get("derived", 0)
        missing = row.get("missing", 0)
        coverage = paired_text(f"{known:,} known records", f"{known:,} 条已知记录")
        if missing:
            coverage += " · " + paired_text(f"{missing:,} missing", f"{missing:,} 条缺失")
        parts.append(f"<div class='ai-stat'><strong>{amount}</strong>{paired_text(english, chinese)}"
                     f"<div class='task-coverage'>{coverage}</div></div>")
    if not parts:
        return ""
    note = paired_text(
        "These source counters can overlap; they are not added again to the total.",
        "这些源计数可能相互重叠，不会再次累加到总量中。",
    )
    return ("<details class='task-usage'><summary>" + paired_text("Usage breakdown", "用量明细")
            + "</summary><div class='ai-stats'>" + "".join(parts)
            + f"</div><p class='task-coverage'>{note}</p></details>")


def _list(english: str, chinese: str, rows: list[str]) -> str:
    if not rows:
        return ""
    shown = rows[:_DETAIL_LIMIT]
    heading = f"<h4>{paired_text(english, chinese)} ({len(rows):,})</h4>"
    body = "".join(f"<li class='task-evidence-row'>{row}</li>" for row in shown[:8])
    if len(shown) > 8:
        rest = "".join(f"<li class='task-evidence-row'>{row}</li>" for row in shown[8:])
        body += ("<li><details><summary>" + paired_text(f"{len(shown) - 8:,} more", f"另外 {len(shown) - 8:,} 条")
                 + f"</summary><ul>{rest}</ul></details></li>")
    if len(rows) > len(shown):
        body += ("<li class='ai-muted'>" + paired_text(
            f"Showing {len(shown):,} of {len(rows):,} rows. All report rows are retained in JSON exports.",
            f"显示 {len(rows):,} 条中的 {len(shown):,} 条。JSON 导出保留全部报告行。",
        ) + "</li>")
    return f"{heading}<ul>{body}</ul>"


@dataclass(frozen=True)
class _TaskLinks:
    count: int
    unique_indices: dict[int, int]


def _source_step(ref: Mapping, links: _TaskLinks) -> str:
    position = ref.get("step_position")
    if position is None:
        index = ref.get("workflow_index")
        position = links.unique_indices.get(index) if type(index) is int else None
    valid = type(position) is int and 0 <= position < links.count
    label_index = position if valid else ref.get("workflow_index")
    if type(label_index) is not int or label_index < 0:
        return ""
    label = text("Step {index}", index=label_index)
    if valid:
        return (f"<a class='ai-step' href='#tv-position-{position}' "
                + attrs("Open Workflow step {index}", attribute="aria-label", index=position) + f">{label}</a>")
    return f"<span class='ai-step'>{label}</span>"


def _ref(row: Mapping | None, links: _TaskLinks) -> str:
    if not isinstance(row, Mapping):
        return ""
    ref = row.get("source_ref")
    return _source_step(ref if isinstance(ref, Mapping) else row, links)


def _check_result(row: dict) -> str:
    code = row.get("exit_code")
    result = paired_text(f"Exit code {code}", f"退出码 {code}") if type(code) is int else paired_text("Exit code not recorded", "未记录退出码")
    counts = row.get("counts") or {}
    if row.get("status") == "output_summary_only":
        result += " · " + paired_text("Summary text only; result not attributed", "仅有摘要文本，未关联到测试结果")
    for key, english, chinese in (("passed", "passed", "通过"), ("failed", "failed", "失败"),
                                  ("errors", "errors", "错误"), ("skipped", "skipped", "跳过")):
        count = counts.get(key)
        if type(count) is int and count >= 0:
            result += " · " + paired_text(f"{count} {english}", f"{count} 项{chinese}")
    if not counts and row.get("status") != "output_summary_only":
        result += " · " + paired_text("Test summary not established", "尚未确认测试摘要")
    return result


def _outcomes(evidence: dict) -> str:
    outcome = evidence.get("outcome") or {}
    tests = outcome.get("tests") or {}
    official = outcome.get("official_result") or {}
    # These labels describe separate evidence dimensions. A zero exit or an
    # agent's reply never becomes a verified task-completion badge here.
    task = paired_text("Task outcome not independently established", "任务结果尚未经过独立确认")
    if official.get("status") not in (None, "not_recorded", "unknown"):
        task += " · " + _quote(official["status"])
    rows = [f"<p><strong>{task}</strong></p>"]
    if tests.get("runs"):
        rows.append("<p>" + paired_text(
            f"Recorded tests: {tests.get('passed_summaries', 0):,} passing summaries, "
            f"{tests.get('failed_summaries', 0):,} failing summaries, "
            f"{tests.get('unknown_summaries', 0):,} without an attributed summary.",
            f"记录中的测试：{tests.get('passed_summaries', 0):,} 条通过摘要、"
            f"{tests.get('failed_summaries', 0):,} 条失败摘要、"
            f"{tests.get('unknown_summaries', 0):,} 条没有可归属的摘要。",
        ) + "</p>")
        if tests.get("contradictory_runs"):
            rows.append("<p>" + paired_text("Some test summaries and process results conflict; inspect the evidence below.",
                                            "部分测试摘要与进程结果相互矛盾，请检查下方证据。") + "</p>")
    else:
        rows.append("<p>" + paired_text("No recognized test invocation recorded.", "未记录可识别的测试调用。") + "</p>")
    return "<div class='task-outcomes'>" + "".join(rows) + "</div>"


def _file_row(row: dict, links: _TaskLinks) -> str:
    refs = [event["source_ref"] for event in row.get("events", [])
            if isinstance(event, Mapping) and isinstance(event.get("source_ref"), Mapping)]
    if not refs and "step_positions" in row:
        refs = [{"step_position": position} for position in row["step_positions"]]
    if not refs:
        refs = [{"workflow_index": index} for index in row.get("step_indices") or []]
    shown = []
    seen = set()
    for ref in refs:
        identity = tuple(value if type(value) is int else None for value in (ref.get("step_position"), ref.get("workflow_index")))
        if identity not in seen:
            seen.add(identity)
            shown.append(_source_step(ref, links))
    chips = "".join(shown[:8])
    result = f"<code>{_quote(row['path'])}</code> {chips}"
    # File events describe tool-reported attempts, not an independently read
    # filesystem snapshot or proof that all requested edits were applied.
    if "attempts" in row:
        result += "<span class='task-file-outcomes'>" + paired_text(
            f"Tool outcomes: {row.get('succeeded', 0):,} success, {row.get('failed', 0):,} failed, {row.get('unknown', 0):,} unknown.",
            f"工具结果：{row.get('succeeded', 0):,} 次成功、{row.get('failed', 0):,} 次失败、{row.get('unknown', 0):,} 次未知。",
        ) + "</span>"
    related = []
    for test in (row.get("related_tests") or [])[:8]:
        label = paired_text("Named test target", "命名的测试目标") if test.get("relation") == "named_test_target" else paired_text("Later task test", "任务中后续的测试")
        related.append(label + " " + _ref(test, links))
    if related:
        result += "<div class='task-coverage'>" + " · ".join(related) + "</div>"
    return result


def _test_lineage(row: dict, links: _TaskLinks) -> str:
    parts = []
    targets = row.get("test_targets") or []
    if targets:
        parts.append("<div>" + paired_text("Recorded test targets", "记录中的测试目标") + ": "
                     + ", ".join(f"<code>{_quote(path)}</code>" for path in targets[:8]) + "</div>")
    writes = row.get("preceding_writes") or []
    if writes:
        statuses = {
            "succeeded": ("tool-reported success", "工具报告成功"),
            "failed": ("tool-reported failure", "工具报告失败"),
            "unknown": ("outcome unknown", "结果未知"),
        }
        items = []
        for write in writes[:8]:
            label = statuses.get(write.get("recorded_outcome"), statuses["unknown"])
            items.append(f"<li><code>{_quote(write.get('path'))}</code> · {paired_text(*label)} {_ref(write, links)}</li>")
        parts.append("<details><summary>" + paired_text("Earlier recorded task writes", "任务中较早记录的写入")
                     + "</summary><ul>" + "".join(items) + "</ul></details>")
    if parts:
        parts.append("<div class='task-coverage'>" + paired_text(
            "These links follow recorded targets or task order. The tested code revision is not recorded.",
            "这些关联依据记录的目标或任务顺序建立，未记录实际接受测试的代码版本。",
        ) + "</div>")
    return "".join(parts)


def _coverage(evidence: dict) -> str:
    coverage = evidence.get("coverage") or {}
    parts = []
    for key, english, chinese in (
        ("tool_inputs", "tool inputs", "工具输入"),
        ("tool_outputs", "tool outputs", "工具输出"),
        ("tool_outcomes", "tool outcomes", "工具结果"),
        ("test_summaries", "test summaries", "测试摘要"),
    ):
        row = coverage.get(key)
        if isinstance(row, Mapping) and row.get("total"):
            parts.append(paired_text(
                f"{row['observed']:,}/{row['total']:,} {english}",
                f"{row['observed']:,}/{row['total']:,} 项{chinese}",
            ))
    if not parts:
        return ""
    return "<p class='task-coverage'>" + paired_text("Captured fields", "已捕获字段") + ": " + " · ".join(parts) + "</p>"


def _nav_usage(usage: dict) -> str:
    if not usage.get("observed") and not usage.get("partial"):
        return "—" if usage.get("missing") else "0"
    prefix = "≥ " if usage.get("missing") or usage.get("partial") else ""
    return f"{prefix}{usage['tokens']:,}"


def _task_html(task: dict, number: int, links: _TaskLinks) -> str:
    evidence = task["evidence"]
    writes, others = [], []
    for row in evidence.get("files") or []:
        (writes if {EDIT, WRITE}.intersection(row["actions"]) else others).append(_file_row(row, links))
    tests = []
    for row in evidence.get("tests") or []:
        item = f"<code>{_quote(row['command'])}</code> · {_check_result(row)} {_ref(row, links)}"
        result_ref = row.get("result_source_ref")
        if result_ref and result_ref != row.get("source_ref"):
            item += " · " + paired_text("Result", "结果") + " " + _ref({"source_ref": result_ref}, links)
        item += _test_lineage(row, links)
        if row.get("output_excerpt"):
            item += f"<details><summary>{paired_text('Recorded output excerpt', '记录中的输出片段')}</summary><pre>{_quote(row['output_excerpt'], 1800)}</pre></details>"
        tests.append(item)
    failures = []
    for row in evidence.get("failures") or []:
        item = f"<code>{_quote(row.get('command') or row.get('tool_name'))}</code> {_ref(row, links)}"
        if row.get("output_excerpt"):
            item += f"<pre>{_quote(row['output_excerpt'], 700)}</pre>"
        failures.append(item)
    recovery = []
    for row in evidence.get("recovery") or []:
        item = f"<code>{_quote(row.get('command') or row.get('tool_name'))}</code> {_ref(row, links)}"
        recovered = row.get("recovery_source_ref")
        if not isinstance(recovered, Mapping):
            recovered = {"workflow_index": row.get("recovery_workflow_index")}
        if type(recovered.get("step_position")) is int or type(recovered.get("workflow_index")) is int:
            item += " · " + paired_text("Later successful call recorded", "已记录后续成功调用") + " " + _source_step(recovered, links)
        else:
            item += " · " + paired_text("Successful recovery not recorded", "未记录成功恢复")
        recovery.append(item)
    details = (_list("Recorded write/edit targets", "记录中的写入或编辑目标", writes)
               + _list("Other recorded file targets", "记录中的其他文件目标", others)
               + _list("Recorded test invocations", "记录中的测试调用", tests)
               + _list("Recorded tool failures", "记录中的工具失败", failures)
               + _list("Recorded recovery evidence", "记录中的恢复证据", recovery))
    reply = evidence.get("latest_reply")
    if reply:
        details += (f"<h4>{paired_text('Latest recorded agent reply', '最近记录的智能体回复')} {_ref(reply, links)}</h4>"
                    f"<pre>{_quote(reply['text'], 1800)}</pre>")
    summary = evidence.get("summary") or {}
    work = paired_text("Recorded work", "记录中的工作")
    for count, english, chinese in ((summary.get("tool_calls", 0), "tool calls", "次工具调用"),
                                    (len(writes), "write/edit targets", "个写入或编辑目标"),
                                    (len(tests), "test calls", "次测试调用"),
                                    (len(failures), "tool failures", "次工具失败")):
        if count:
            work += " · " + paired_text(f"{count:,} {english}", f"{count:,} {chinese}")
    if details:
        details = f"<details class='task-work'><summary>{work}</summary>{details}</details>"
    else:
        details = f"<p class='ai-muted'>{work} · {paired_text('No file, test, failure, or reply evidence recorded.', '未记录文件、测试、失败或回复。')}</p>"
    advisory = evidence.get("advisory") or {}
    title, title_zh, reason, reason_zh = _STATUS.get(advisory.get("status"), _STATUS["review"])
    if advisory.get("reason_code") == "incomplete_response":
        reason = "The last response ended early. Check what remains before scheduling."
        reason_zh = "最后一次回复提前结束。安排运行前，请确认剩余工作。"
    followup = _list("Recorded follow-up", "记录中的后续工作", [
        f"{_quote(row['text'])} {_ref(row, links)}" for row in evidence.get("followup") or []
    ])
    prompt = _quote(task["prompt"]) if task["prompt"] else paired_text("Prompt text unavailable", "暂无提示文本")
    prompt_ref = task.get("prompt_ref") or {"workflow_index": task.get("prompt_step")}
    return (
        f"<article class='ai-panel' id='session-task-{number}' data-task-id='{_quote(task['id'])}'>"
        f"<div class='task-topline'><h3>{paired_text(f'Task {number}', f'任务 {number}')} {_ref({'source_ref': prompt_ref}, links)}</h3>"
        f"<a href='#session-tasks-start'>{paired_text('All tasks', '全部任务')}</a></div>"
        f"<p class='task-prompt'>{prompt}</p><p>{_usage(task['usage'])}</p>{_breakdown(task.get('usage_breakdown'))}"
        f"{_outcomes(evidence)}{_coverage(evidence)}{details}"
        f"<div class='ai-next'><strong>{paired_text(title, title_zh)}</strong> · {paired_text(reason, reason_zh)}{followup}</div>"
        "</article>"
    )


def build_tasks_html(run, report: dict) -> str:
    """Render the same immutable task report exposed by the public JSON view."""
    from .task_review import render_reviewed_groups

    indices = Counter(step.get("index") for step in run.steps if type(step.get("index")) is int)
    links = _TaskLinks(len(run.steps), {step["index"]: position for position, step in enumerate(run.steps)
                                      if type(step.get("index")) is int and indices[step["index"]] == 1})
    tasks = report["tasks"]
    shown = tasks[:_TASK_LIMIT]
    navigation = "".join(
        f"<a href='#session-task-{number}'>{paired_text(f'Task {number}', f'任务 {number}')}"
        f"<span class='ai-small'>{_nav_usage(task['usage'])}</span></a>"
        for number, task in enumerate(shown, 1)
    )
    task_html = "".join(_task_html(task, number, links) for number, task in enumerate(shown, 1))
    if not tasks:
        task_html = f"<p>{paired_text('No user prompts identified in this session.', '此会话中未识别到用户提示。')}</p>"
    elif len(shown) < len(tasks):
        task_html += "<p class='task-coverage'>" + paired_text(
            f"Showing {len(shown):,} of {len(tasks):,} task cards. Session totals include every task; JSON exports retain the full task report.",
            f"显示 {len(tasks):,} 项任务中的 {len(shown):,} 张任务卡。会话总量包含全部任务，JSON 导出保留完整任务报告。",
        ) + "</p>"
    intro = paired_text(
        "Each task starts at a user prompt and includes the recorded agent work that follows. "
        "Overnight guidance covers explicit follow-up in this session. Recorded actions and replies are evidence for review.",
        "每项任务从用户提示开始，包含随后记录的智能体工作。夜间运行建议仅依据本会话中明确记录的后续事项。记录中的操作和回复可供核查。",
    )
    ledger = (
        "<div><strong>" + paired_text("Session usage", "会话用量") + "</strong><p>" + _usage(report['usage']) + "</p></div>"
        "<div><strong>" + paired_text("Usage outside tasks", "任务外用量") + "</strong><p>" + _usage(report['unassigned_usage']) + "</p></div>"
    )
    note = paired_text(
        "Task usage plus usage outside tasks reconciles to the captured session usage. "
        "Cached input is shown separately; do not add it again to complete reported totals. Partial totals remain lower bounds.",
        "任务用量加上任务外用量与已捕获的会话用量相符。缓存命中输入单独显示，请勿再次加到完整报告总量中。不完整总量仍是下限。",
    )
    return (f"{_STYLE}{_CSS}<section class='awe-inspection session-tasks' id='session-tasks-start' data-task-count='{len(tasks)}'>"
            f"<p>{intro}</p><div class='task-ledger'>{ledger}</div>{_breakdown(report.get('usage_breakdown'))}"
            + render_reviewed_groups(run, report)
            + ("<h2>" + text("Original request units") + "</h2>" if report.get("reviewed") is not None else "")
            + f"<p class='task-coverage'>{note}</p>"
            f"<nav class='task-nav' {attrs('Tasks', attribute='aria-label')}>{navigation}</nav>{task_html}</section>")
