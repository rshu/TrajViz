"""Safe, offline OpenUI Lang parser and allowlisted HTML renderer for AI chat.

Implements a compact, forgiving subset of OpenUI Lang (line-oriented component
bindings with hoisted references, positional arguments, arrays, and objects)
backed by an allowlisted TrajViz component library. Every string value from
model output is HTML-escaped and only safe structural tags plus local fragment
anchors (``#tv-step-N`` and ``#tv-ask-...``) are emitted.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import html
import re
import threading
from typing import Any
from urllib.parse import quote

from .formatting import safe_chat_markdown

_MAX_SOURCE_CHARS = 48_000
_MAX_DEPTH = 16
_MAX_NODES = 200
_CACHE_LIMIT = 256

# Unforgeable map from server-rendered OpenUI HTML back to compact OpenUI Lang
# source so multi-turn follow-ups send compact syntax rather than rendered HTML.
_RENDERED_TO_RAW: OrderedDict[str, str] = OrderedDict()
_CACHE_LOCK = threading.Lock()

_FENCE_OPENUI_RE = re.compile(
    r"(?ms)^```(?:openui(?:-lang)?)\s*\n(.*?)\n```[ \t]*$",
)
_ROOT_LINE_RE = re.compile(r"^\s*root\s*=\s*[A-Z][A-Za-z0-9_]*\s*\(")
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$", re.DOTALL)
_STEP_CITE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:Step\s+|步骤\s*|#)(\d{1,6})\b")

_ALLOWED_COMPONENTS = frozenset({
    "Stack",
    "Col",
    "Row",
    "Card",
    "Kpis",
    "Kpi",
    "Callout",
    "Bottleneck",
    "Table",
    "Recommendation",
    "TagBlock",
    "Tag",
    "FollowUps",
    "Text",
    "Markdown",
})

_VALID_TONES = frozenset({"good", "success", "warn", "warning", "bad", "danger", "info", "neutral"})

OPENUI_PROMPT_GUIDE = """
Structured UI (OpenUI Lang — preferred when answering in the dashboard):
- Wrap structured answers in a single ```openui fenced block using compact, line-oriented bindings (`name = Component(arg1, arg2, ...)`, `root` first, hoisted references allowed).
- Available components (positional arguments):
  - `Stack([children...])` — vertical layout root
  - `Card(title, [children...], subtitle?)` — grouped section card
  - `Kpis([Kpi(label, value, delta?, tone?)...])` — compact metric strip (`tone`: "good"|"warn"|"bad"|"info"|"neutral")
  - `Callout(title, body, tone?)` — key takeaway or root cause (`tone`: "info"|"success"|"warning"|"danger")
  - `Bottleneck(step, stage, severity, duration, summary, analysis?)` — step card with clickable Workflow jump (`step` is integer index)
  - `Table([headers...], [[cells...]...])` — compact table (step citations like `Step 12` become clickable links)
  - `Recommendation(title, detail, priority?)` — actionable optimization (`priority`: "high"|"medium"|"low")
  - `TagBlock([Tag(label, tone?)...])` — compact status tags
  - `FollowUps(["short next question", ...])` — 2–3 clickable follow-up prompts
  - `Text(content)` — short explanatory paragraph
- Keep all labels, titles, prose, and follow-ups in {LANGUAGE}; keep tool names, file paths, metric keys, and step numbers intact.
- If you prefer plain Markdown instead of ```openui, follow the exact headings above.
"""

OPENUI_PROMPT_GUIDE_ZH = """
结构化界面输出（OpenUI Lang — 在仪表盘中优先使用）：
- 将结构化分析放入单个 ```openui 代码块，采用逐行声明语法（`name = Component(arg1, arg2, ...)`，`root` 置顶，支持先引用后定义）。
- 可用组件（按位置传参）：
  - `Stack([children...])` — 纵向布局根节点
  - `Card(title, [children...], subtitle?)` — 分组卡片
  - `Kpis([Kpi(label, value, delta?, tone?)...])` — 紧凑指标条（`tone`："good"|"warn"|"bad"|"info"|"neutral"）
  - `Callout(title, body, tone?)` — 核心结论或根因高亮（`tone`："info"|"success"|"warning"|"danger"）
  - `Bottleneck(step, stage, severity, duration, summary, analysis?)` — 性能瓶颈卡片（`step` 为整数步骤号，自动生成可点击跳转按钮）
  - `Table([headers...], [[cells...]...])` — 紧凑表格（如 `步骤 12` / `Step 12` 自动可点击跳转）
  - `Recommendation(title, detail, priority?)` — 可落地优化建议（`priority`："high"|"medium"|"low"）
  - `TagBlock([Tag(label, tone?)...])` — 状态标签组
  - `FollowUps(["后续追问", ...])` — 2–3 个一键追问建议
  - `Text(content)` — 简短说明段落
- 所有标题、说明与追问使用简体中文，工具名、文件路径、指标键名和步骤编号保持原样。
- 如需输出普通 Markdown，请遵循上方的标准标题结构。
"""


@dataclass(frozen=True)
class _CallNode:
    name: str
    args: list[Any]
    kwargs: dict[str, Any]


@dataclass(frozen=True)
class _RefNode:
    name: str


class _ParseError(Exception):
    pass


class _ExprParser:
    """Small recursive-descent parser for OpenUI Lang expressions."""

    def __init__(self, source: str) -> None:
        self.src = source
        self.n = len(source)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.src[self.pos] in " \t\r\n":
            self.pos += 1

    def parse(self) -> Any:
        self._skip_ws()
        val = self._parse_value(0)
        self._skip_ws()
        return val

    def _parse_value(self, depth: int) -> Any:
        if depth > _MAX_DEPTH:
            raise _ParseError("max nesting exceeded")
        self._skip_ws()
        if self.pos >= self.n:
            return None
        ch = self.src[self.pos]
        if ch in ('"', "'"):
            return self._parse_string(ch)
        if ch == "[":
            return self._parse_array(depth + 1)
        if ch == "{":
            return self._parse_object(depth + 1)
        if ch == "-" or ch.isdigit():
            return self._parse_number()
        if ch.isalpha() or ch == "_":
            return self._parse_ident_or_call(depth + 1)
        raise _ParseError(f"unexpected character {ch!r}")

    def _parse_string(self, quote_char: str) -> str:
        self.pos += 1  # consume opening quote
        out: list[str] = []
        while self.pos < self.n:
            ch = self.src[self.pos]
            if ch == "\\":
                self.pos += 1
                if self.pos >= self.n:
                    break
                esc = self.src[self.pos]
                self.pos += 1
                if esc == "n":
                    out.append("\n")
                elif esc == "t":
                    out.append("\t")
                elif esc == "r":
                    out.append("\r")
                elif esc == "u" and self.pos + 4 <= self.n:
                    hex_str = self.src[self.pos : self.pos + 4]
                    try:
                        out.append(chr(int(hex_str, 16)))
                        self.pos += 4
                    except ValueError:
                        out.append("\\u")
                else:
                    out.append(esc)
            elif ch == quote_char:
                self.pos += 1
                return "".join(out)
            else:
                out.append(ch)
                self.pos += 1
        # Forgiving EOF close for truncated streams.
        return "".join(out)

    def _parse_number(self) -> int | float:
        start = self.pos
        if self.src[self.pos] == "-":
            self.pos += 1
        while self.pos < self.n and self.src[self.pos].isdigit():
            self.pos += 1
        is_float = False
        if self.pos < self.n and self.src[self.pos] == ".":
            is_float = True
            self.pos += 1
            while self.pos < self.n and self.src[self.pos].isdigit():
                self.pos += 1
        raw = self.src[start : self.pos]
        if raw in {"", "-"}:
            raise _ParseError("invalid number")
        return float(raw) if is_float else int(raw)

    def _parse_array(self, depth: int) -> list[Any]:
        self.pos += 1  # '['
        items: list[Any] = []
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.src[self.pos] == "]":
                self.pos += 1
                break
            items.append(self._parse_value(depth))
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.src[self.pos] == "]":
                self.pos += 1
                break
            break
        return items

    def _parse_object(self, depth: int) -> dict[str, Any]:
        self.pos += 1  # '{'
        obj: dict[str, Any] = {}
        while self.pos < self.n:
            self._skip_ws()
            if self.pos >= self.n:
                break
            if self.src[self.pos] == "}":
                self.pos += 1
                break
            if self.src[self.pos] in ('"', "'"):
                key = self._parse_string(self.src[self.pos])
            else:
                key = self._read_ident()
            if not key:
                break
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == ":":
                self.pos += 1
            obj[key] = self._parse_value(depth)
            self._skip_ws()
            if self.pos < self.n and self.src[self.pos] == ",":
                self.pos += 1
                continue
            if self.pos < self.n and self.src[self.pos] == "}":
                self.pos += 1
                break
            break
        return obj

    def _read_ident(self) -> str:
        start = self.pos
        while self.pos < self.n and (self.src[self.pos].isalnum() or self.src[self.pos] == "_"):
            self.pos += 1
        return self.src[start : self.pos]

    def _parse_ident_or_call(self, depth: int) -> Any:
        ident = self._read_ident()
        if ident == "true":
            return True
        if ident == "false":
            return False
        if ident == "null":
            return None
        self._skip_ws()
        if self.pos < self.n and self.src[self.pos] == "(":
            self.pos += 1  # '('
            args: list[Any] = []
            kwargs: dict[str, Any] = {}
            while self.pos < self.n:
                self._skip_ws()
                if self.pos >= self.n:
                    break
                if self.src[self.pos] == ")":
                    self.pos += 1
                    break
                # Support forgiving named arguments (`label: "..."` or `label="..."`)
                saved = self.pos
                maybe_key = self._read_ident()
                self._skip_ws()
                if maybe_key and self.pos < self.n and self.src[self.pos] in (":", "="):
                    self.pos += 1
                    kwargs[maybe_key] = self._parse_value(depth)
                else:
                    self.pos = saved
                    args.append(self._parse_value(depth))
                self._skip_ws()
                if self.pos < self.n and self.src[self.pos] == ",":
                    self.pos += 1
                    continue
                if self.pos < self.n and self.src[self.pos] == ")":
                    self.pos += 1
                    break
                break
            return _CallNode(name=ident, args=args, kwargs=kwargs)
        return _RefNode(name=ident)


def _split_statements(program: str) -> list[str]:
    """Split an OpenUI Lang program into logical statements (respecting brackets/strings)."""
    statements: list[str] = []
    buf: list[str] = []
    depth = 0
    in_quote: str | None = None
    escaped = False

    for raw_line in program.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("//") or stripped.startswith("#")):
            continue
        buf.append(raw_line)
        for ch in raw_line:
            if escaped:
                escaped = False
                continue
            if in_quote:
                if ch == "\\":
                    escaped = True
                elif ch == in_quote:
                    in_quote = None
            else:
                if ch in ('"', "'"):
                    in_quote = ch
                elif ch in "([{":
                    depth += 1
                elif ch in ")]}":
                    depth = max(0, depth - 1)
        if depth == 0 and in_quote is None:
            statements.append("\n".join(buf).strip())
            buf = []
    if buf:
        statements.append("\n".join(buf).strip())
    return statements


def parse_openui_program(program: str) -> tuple[dict[str, Any], str | None]:
    """Parse OpenUI Lang statements into ``(bindings, entry_name)``."""
    if not program or len(program) > _MAX_SOURCE_CHARS:
        return {}, None
    bindings: dict[str, Any] = {}
    first_component_binding: str | None = None
    for stmt in _split_statements(program):
        match = _ASSIGN_RE.match(stmt)
        if not match:
            continue
        name, rhs = match.group(1), match.group(2)
        try:
            node = _ExprParser(rhs).parse()
        except _ParseError:
            continue
        bindings[name] = node
        if first_component_binding is None and isinstance(node, _CallNode) and node.name in _ALLOWED_COMPONENTS:
            first_component_binding = name
    entry = "root" if "root" in bindings else first_component_binding
    return bindings, entry


def _tone_class(tone: Any, default: str = "neutral") -> str:
    raw = str(tone or "").strip().lower()
    if raw not in _VALID_TONES:
        return default
    return {
        "success": "good",
        "warning": "warn",
        "danger": "bad",
    }.get(raw, raw)


def _severity_tone(severity: Any) -> str:
    raw = str(severity or "").strip().lower()
    if any(tok in raw for tok in ("high", "crit", "severe", "高", "严重")):
        return "bad"
    if any(tok in raw for tok in ("med", "warn", "moderate", "中")):
        return "warn"
    if any(tok in raw for tok in ("low", "minor", "低")):
        return "info"
    return "neutral"


def _linkify_step_citations(raw: str) -> str:
    """Escape *raw* and turn safe step citations (``Step 12``, ``#12``, ``步骤 12``) into jump links."""
    escaped = html.escape(raw)

    def _replace(match: re.Match[str]) -> str:
        num = match.group(1)
        return (
            f"<a href='#tv-step-{num}' class='insight-step-link tv-oui-inline-step'>"
            f"{match.group(0)}</a>"
        )

    return _STEP_CITE_RE.sub(_replace, escaped)


def _arg(node: _CallNode, index: int, key: str, default: Any = None) -> Any:
    if key in node.kwargs:
        return node.kwargs[key]
    if index < len(node.args):
        return node.args[index]
    return default


class _Renderer:
    """Resolves hoisted references and emits strictly allowlisted HTML."""

    def __init__(self, bindings: dict[str, Any]) -> None:
        self.bindings = bindings
        self.nodes_rendered = 0

    def _resolve(self, value: Any, visiting: frozenset[str], depth: int) -> Any:
        if depth > _MAX_DEPTH:
            return None
        if isinstance(value, _RefNode):
            if value.name in visiting or value.name not in self.bindings:
                return None
            return self._resolve(self.bindings[value.name], visiting | {value.name}, depth + 1)
        return value

    def _resolve_list(self, value: Any, visiting: frozenset[str], depth: int) -> list[Any]:
        resolved = self._resolve(value, visiting, depth)
        if isinstance(resolved, list):
            return [self._resolve(item, visiting, depth + 1) for item in resolved]
        if resolved is None:
            return []
        return [resolved]

    def _scalar(self, value: Any, visiting: frozenset[str], depth: int) -> str:
        resolved = self._resolve(value, visiting, depth)
        if resolved is None or isinstance(resolved, (_CallNode, list, dict)):
            return ""
        if isinstance(resolved, bool):
            return "true" if resolved else "false"
        return str(resolved).strip()

    def render_node(self, raw_node: Any, visiting: frozenset[str], depth: int) -> str:
        if depth > _MAX_DEPTH or self.nodes_rendered >= _MAX_NODES:
            return ""
        node = self._resolve(raw_node, visiting, depth)
        if not isinstance(node, _CallNode) or node.name not in _ALLOWED_COMPONENTS:
            return ""
        self.nodes_rendered += 1
        name = node.name
        if name in {"Stack", "Col"}:
            children = self._render_children(_arg(node, 0, "children", []), visiting, depth + 1)
            return f"<div class='tv-oui-stack'>{children}</div>" if children else ""
        if name == "Row":
            children = self._render_children(_arg(node, 0, "children", []), visiting, depth + 1)
            return f"<div class='tv-oui-row'>{children}</div>" if children else ""
        if name == "Card":
            return self._render_card(node, visiting, depth)
        if name == "Kpis":
            return self._render_kpis(node, visiting, depth)
        if name == "Kpi":
            return self._render_kpi(node, visiting, depth)
        if name == "Callout":
            return self._render_callout(node, visiting, depth)
        if name == "Bottleneck":
            return self._render_bottleneck(node, visiting, depth)
        if name == "Table":
            return self._render_table(node, visiting, depth)
        if name == "Recommendation":
            return self._render_recommendation(node, visiting, depth)
        if name == "TagBlock":
            return self._render_tag_block(node, visiting, depth)
        if name == "Tag":
            return self._render_tag(node, visiting, depth)
        if name == "FollowUps":
            return self._render_followups(node, visiting, depth)
        if name in {"Text", "Markdown"}:
            return self._render_text(node, visiting, depth)
        return ""

    def _render_children(self, raw: Any, visiting: frozenset[str], depth: int) -> str:
        parts = []
        for item in self._resolve_list(raw, visiting, depth):
            rendered = self.render_node(item, visiting, depth + 1)
            if rendered:
                parts.append(rendered)
        return "".join(parts)

    def _render_card(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        # Support both Card(title, [children], subtitle?) and Card([children])
        first = self._resolve(_arg(node, 0, "title"), visiting, depth + 1)
        if isinstance(first, list):
            title = ""
            children = self._render_children(first, visiting, depth + 1)
            subtitle = ""
        else:
            title = self._scalar(first, visiting, depth + 1)
            children = self._render_children(_arg(node, 1, "children", []), visiting, depth + 1)
            subtitle = self._scalar(_arg(node, 2, "subtitle"), visiting, depth + 1)
        if not title and not children:
            return ""
        head = ""
        if title or subtitle:
            sub_html = f"<div class='tv-oui-card-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
            head = f"<div class='tv-oui-card-head'><div class='tv-oui-card-title'>{html.escape(title)}</div>{sub_html}</div>"
        return f"<div class='tv-oui-card'>{head}<div class='tv-oui-card-body'>{children}</div></div>"

    def _render_kpis(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        items = self._resolve_list(_arg(node, 0, "items", []), visiting, depth + 1)
        rendered = [self._render_kpi(item, visiting, depth + 1) for item in items if isinstance(item, _CallNode) and item.name == "Kpi"]
        rendered = [r for r in rendered if r]
        if not rendered:
            return ""
        return f"<div class='tv-oui-kpis'>{''.join(rendered)}</div>"

    def _render_kpi(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        label = self._scalar(_arg(node, 0, "label"), visiting, depth + 1)
        value = self._scalar(_arg(node, 1, "value"), visiting, depth + 1)
        delta = self._scalar(_arg(node, 2, "delta"), visiting, depth + 1)
        tone = _tone_class(_arg(node, 3, "tone"), default="neutral")
        if not label and not value:
            return ""
        delta_html = ""
        if delta:
            delta_html = f"<span class='tv-oui-kpi-delta tv-oui-tone-{tone}'>{_linkify_step_citations(delta)}</span>"
        shape = (
            f"<span class='tv-oui-status-dot tv-oui-tone-{tone}' aria-hidden='true'></span>"
            if tone in {"good", "warn", "bad"}
            else ""
        )
        return (
            "<div class='tv-oui-kpi'>"
            f"<div class='tv-oui-kpi-head'><span class='tv-oui-kpi-label'>{html.escape(label)}</span>{shape}</div>"
            f"<div class='tv-oui-kpi-val'>{html.escape(value)}</div>"
            f"{delta_html}"
            "</div>"
        )

    def _render_callout(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        title = self._scalar(_arg(node, 0, "title"), visiting, depth + 1)
        body = self._scalar(_arg(node, 1, "body"), visiting, depth + 1)
        tone = _tone_class(_arg(node, 2, "tone"), default="info")
        if not title and not body:
            return ""
        title_html = f"<div class='tv-oui-callout-title'>{html.escape(title)}</div>" if title else ""
        body_html = f"<div class='tv-oui-callout-body'>{_linkify_step_citations(body)}</div>" if body else ""
        return f"<div class='tv-oui-callout tv-oui-tone-{tone}'>{title_html}{body_html}</div>"

    def _render_bottleneck(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        raw_step = self._resolve(_arg(node, 0, "step"), visiting, depth + 1)
        stage = self._scalar(_arg(node, 1, "stage"), visiting, depth + 1)
        severity = self._scalar(_arg(node, 2, "severity"), visiting, depth + 1)
        duration = self._scalar(_arg(node, 3, "duration"), visiting, depth + 1)
        summary = self._scalar(_arg(node, 4, "summary"), visiting, depth + 1)
        analysis = self._scalar(_arg(node, 5, "analysis"), visiting, depth + 1)
        step_num: int | None = None
        if isinstance(raw_step, int) and not isinstance(raw_step, bool) and raw_step >= 0:
            step_num = raw_step
        elif isinstance(raw_step, str):
            m = re.search(r"(\d{1,6})", raw_step)
            if m:
                step_num = int(m.group(1))
        tone = _severity_tone(severity)
        step_chip = (
            f"<a href='#tv-step-{step_num}' class='tv-oui-step-btn'>Step {step_num} &#8599;</a>"
            if step_num is not None
            else ""
        )
        stage_html = f"<span class='tv-oui-tag tv-oui-tone-neutral'>{html.escape(stage)}</span>" if stage else ""
        sev_html = f"<span class='tv-oui-tag tv-oui-tone-{tone}'>{html.escape(severity)}</span>" if severity else ""
        dur_html = f"<span class='tv-oui-bn-dur'>{html.escape(duration)}</span>" if duration else ""
        sum_html = f"<div class='tv-oui-bn-summary'>{_linkify_step_citations(summary)}</div>" if summary else ""
        ana_html = f"<div class='tv-oui-bn-analysis'>{_linkify_step_citations(analysis)}</div>" if analysis else ""
        return (
            f"<div class='tv-oui-bottleneck tv-oui-tone-{tone}'>"
            f"<div class='tv-oui-bn-head'>{step_chip}{stage_html}{sev_html}{dur_html}</div>"
            f"{sum_html}{ana_html}"
            "</div>"
        )

    def _render_table(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        headers = [self._scalar(h, visiting, depth + 1) for h in self._resolve_list(_arg(node, 0, "columns", []), visiting, depth + 1)]
        raw_rows = self._resolve_list(_arg(node, 1, "rows", []), visiting, depth + 1)
        if not headers:
            return ""
        th = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
        tr_list: list[str] = []
        for row in raw_rows[:40]:
            if isinstance(row, list):
                cells = [self._scalar(c, visiting, depth + 2) for c in row]
            else:
                cells = [self._scalar(row, visiting, depth + 2)]
            padded = cells + [""] * max(0, len(headers) - len(cells))
            tds = "".join(f"<td>{_linkify_step_citations(c)}</td>" for c in padded[: len(headers)])
            tr_list.append(f"<tr>{tds}</tr>")
        return (
            "<div class='tv-oui-table-wrap'><table class='tv-oui-table'>"
            f"<thead><tr>{th}</tr></thead><tbody>{''.join(tr_list)}</tbody></table></div>"
        )

    def _render_recommendation(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        title = self._scalar(_arg(node, 0, "title"), visiting, depth + 1)
        detail = self._scalar(_arg(node, 1, "detail"), visiting, depth + 1)
        priority = self._scalar(_arg(node, 2, "priority"), visiting, depth + 1)
        if not title and not detail:
            return ""
        tone = _severity_tone(priority)
        badge = f"<span class='tv-oui-tag tv-oui-tone-{tone}'>{html.escape(priority)}</span>" if priority else ""
        detail_html = f"<div class='tv-oui-rec-detail'>{_linkify_step_citations(detail)}</div>" if detail else ""
        return (
            "<div class='tv-oui-rec'>"
            f"<div class='tv-oui-rec-head'><span class='tv-oui-rec-title'>{html.escape(title)}</span>{badge}</div>"
            f"{detail_html}"
            "</div>"
        )

    def _render_tag_block(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        items = self._resolve_list(_arg(node, 0, "tags", []), visiting, depth + 1)
        tags: list[str] = []
        for item in items[:20]:
            if isinstance(item, _CallNode) and item.name == "Tag":
                t = self._render_tag(item, visiting, depth + 1)
                if t:
                    tags.append(t)
            else:
                label = self._scalar(item, visiting, depth + 1)
                if label:
                    tags.append(f"<span class='tv-oui-tag tv-oui-tone-neutral'>{html.escape(label)}</span>")
        return f"<div class='tv-oui-tags'>{''.join(tags)}</div>" if tags else ""

    def _render_tag(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        label = self._scalar(_arg(node, 0, "label"), visiting, depth + 1)
        tone = _tone_class(_arg(node, 1, "tone"), default="neutral")
        if not label:
            return ""
        return f"<span class='tv-oui-tag tv-oui-tone-{tone}'>{html.escape(label)}</span>"

    def _render_followups(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        prompts = [
            self._scalar(p, visiting, depth + 1)
            for p in self._resolve_list(_arg(node, 0, "prompts", []), visiting, depth + 1)
        ]
        prompts = [p for p in prompts if p][:6]
        if not prompts:
            return ""
        links = "".join(
            f"<a href='#tv-ask-{quote(p, safe='')}' class='tv-oui-followup'>"
            f"<span>{html.escape(p)}</span><span class='tv-oui-followup-arrow' aria-hidden='true'>&#8594;</span></a>"
            for p in prompts
        )
        return f"<div class='tv-oui-followups'>{links}</div>"

    def _render_text(self, node: _CallNode, visiting: frozenset[str], depth: int) -> str:
        content = self._scalar(_arg(node, 0, "content"), visiting, depth + 1)
        if not content:
            return ""
        paragraphs = [
            f"<p class='tv-oui-text'>{_linkify_step_citations(para.strip())}</p>"
            for para in content.split("\n\n")
            if para.strip()
        ]
        return "".join(paragraphs)


def compile_openui_to_html(program: str) -> str | None:
    """Compile an OpenUI Lang program string into safe allowlisted HTML, or ``None``."""
    bindings, entry = parse_openui_program(program)
    if not bindings or entry is None:
        return None
    renderer = _Renderer(bindings)
    inner = renderer.render_node(_RefNode(entry), frozenset(), 0)
    if not inner:
        return None
    # Emit compact single-line HTML so CommonMark never splits the block on blank lines.
    compact = inner.replace("\r", " ").replace("\n", " ")
    return f"<div class='tv-openui-root'>{compact}</div>"


def _remember_rendered(rendered: str, raw: str) -> None:
    with _CACHE_LOCK:
        _RENDERED_TO_RAW[rendered] = raw
        _RENDERED_TO_RAW.move_to_end(rendered)
        while len(_RENDERED_TO_RAW) > _CACHE_LIMIT:
            _RENDERED_TO_RAW.popitem(last=False)


def render_assistant_message(raw_text: str) -> str:
    """Render an assistant message: compile valid OpenUI Lang blocks or sanitize Markdown.

    Plain text and standard Markdown pass through :func:`safe_chat_markdown`
    unchanged. Valid OpenUI Lang blocks (fenced `` ```openui `` or standalone
    ``root = ...`` programs) compile to strictly allowlisted interactive HTML
    and are recorded in the server cache so subsequent turns send compact OpenUI
    Lang back to the model.
    """
    if not isinstance(raw_text, str) or not raw_text:
        return safe_chat_markdown(raw_text or "")

    # Case 1: One or more fenced ```openui / ```openui-lang blocks (possibly with prose).
    matches = list(_FENCE_OPENUI_RE.finditer(raw_text))
    if matches:
        parts: list[str] = []
        last = 0
        compiled_any = False
        for match in matches:
            before = raw_text[last : match.start()]
            if before.strip():
                parts.append(safe_chat_markdown(before.strip()))
            compiled = compile_openui_to_html(match.group(1))
            if compiled is not None:
                compiled_any = True
                parts.append(compiled)
            else:
                parts.append(safe_chat_markdown(match.group(0)))
            last = match.end()
        after = raw_text[last:]
        if after.strip():
            parts.append(safe_chat_markdown(after.strip()))
        if compiled_any:
            rendered = "\n\n".join(parts)
            _remember_rendered(rendered, raw_text)
            return rendered

    # Case 2: Standalone unfenced OpenUI Lang starting with `root = Component(...)`.
    first_nonempty = next((ln for ln in raw_text.splitlines() if ln.strip()), "")
    if _ROOT_LINE_RE.match(first_nonempty):
        compiled = compile_openui_to_html(raw_text)
        if compiled is not None:
            _remember_rendered(compiled, raw_text)
            return compiled

    return safe_chat_markdown(raw_text)


def restore_raw_history(history: list[Any] | None) -> list[Any]:
    """Replace server-rendered OpenUI HTML entries in *history* with their compact raw source."""
    if not history:
        return []
    restored: list[Any] = []
    for message in history:
        if (
            isinstance(message, dict)
            and message.get("role") == "assistant"
            and isinstance(message.get("content"), str)
        ):
            with _CACHE_LOCK:
                raw = _RENDERED_TO_RAW.get(message["content"])
            if raw is not None:
                restored.append({**message, "content": raw})
                continue
        restored.append(message)
    return restored
