"""Bounded, inert presentation of an already loaded execution-evidence view."""
from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import html
import math
from typing import Any

from ...i18n import attrs, text

MAX_NODES = 200
MAX_RELATIONS = 400
MAX_ROWS = 200

LABELS = {
    "context": "Context", "step": "Step", "call": "Tool call", "tool_call": "Tool call", "result": "Recorded result",
    "execution": "Execution interval", "permission_wait": "Permission wait", "span": "Recorded span",
    "instant": "Timestamp observation", "inclusive_envelope": "Inclusive envelope",
    "receipt_envelope": "Receipt envelope", "unknown": "Unknown", "unavailable": "Unavailable",
    "observed": "Observed", "derived": "Derived", "estimated": "Estimated", "partial": "Partial",
    "source_order": "Recorded source order", "message_parent": "Message ancestry", "spawns": "Recorded launch",
    "call_result": "Call/result association", "span_parent": "Span ancestry", "span_link": "Span link",
    "contains_execution": "Contains execution", "contains_permission_wait": "Contains permission wait",
    "waits_for": "Recorded wait request", "completion_observed": "Completion observation",
    "mailbox_wait": "Mailbox wait", "send_input": "Input submission", "close_agent": "Close status observation",
    "resume_agent": "Resume status observation", "resolved": "Resolved", "unresolved": "Unresolved",
    "ambiguous": "Ambiguous", "ambiguous_target": "Ambiguous target", "missing_target": "Missing target",
    "missing": "Missing", "captured": "Captured", "completed": "Completed", "failed": "Failed",
    "running": "Running", "pending": "Pending", "interrupted": "Interrupted", "shutdown": "Shutdown",
    "not_found": "Not found", "none": "Not recorded", "not_recorded": "Not recorded",
    "no_supported_blocking_dependency_profile": "No supported blocking-dependency profile",
    "missing_dependency_target": "A dependency target is missing",
    "ambiguous_dependency_target": "A dependency target is ambiguous",
    "missing_child_capture": "A child capture is missing", "missing_result": "A recorded result is missing",
    "incomplete_relation_capture": "Relation capture is incomplete",
    "unknown_or_incomparable_clock": "Clock comparability is not established.",
    "missing_positioned_execution_time": "Positioned execution timing is missing",
    "inclusive_envelope_only": "Only inclusive timing envelopes are recorded",
    "estimated_timing": "Timing includes estimates", "partial_timing": "Timing is partial",
    "conflicting_span_identity": "Recorded span identities conflict", "dependency_cycle": "Dependency cycle recorded",
    "scope_truncated": "The selected scope is truncated", "no_timestamp_ranges": "No positioned timestamp ranges",
    "longest_captured_operation": "Longest captured operation", "longest_execution_interval": "Longest captured execution interval",
    "ambiguous_launch": "A launch association is ambiguous", "recorded_execution_overlap": "Recorded timestamp overlap",
    "overlapping_recorded_timestamp_ranges": "Recorded timestamp overlap", "errored": "Errored",
    "recorded": "Recorded", "not_an_operation": "Not an operation", "external": "External target",
}

USAGE_LABELS = {
    "tokens": "Recorded tokens", "known_steps": "Steps with recorded token usage",
    "unknown_steps": "Steps without recorded token usage", "cached_input": "Recorded cached input",
    "cached_known_steps": "Steps with recorded cache usage", "cached_unknown_steps": "Steps without recorded cache usage",
    "copied_steps_excluded": "Copied steps excluded", "basis": "Basis", "status": "Usage evidence",
}

STYLE = """<style>
.execution-evidence{color:#1f2937;font-size:13px;max-width:100%;min-width:0}
.execution-evidence *{box-sizing:border-box}.execution-evidence p{color:#475569;overflow-wrap:anywhere}
.execution-evidence .exec-grid{display:flex;flex-wrap:wrap;gap:8px;margin:8px 0}
.execution-evidence .exec-stat{padding:7px 10px;border:1px solid #dbe3ed;border-radius:7px;background:#f8fafc}
.execution-evidence .exec-badge{display:inline-block;padding:2px 6px;border-radius:4px;border:1px solid #cbd5e1;background:#f1f5f9;color:#334155;margin:2px}
.execution-evidence .exec-warning{color:#92400e;background:#fffbeb;border:1px solid #fcd34d;padding:8px;border-radius:6px}
.execution-evidence .exec-scroll{overflow:auto;max-width:100%;max-height:28rem;border:1px solid #dbe3ed;border-radius:7px;margin:8px 0}
.execution-evidence table{border-collapse:collapse;width:100%;font-size:12px}
.execution-evidence caption{text-align:left;font-weight:600;padding:8px;color:#1f2937}
.execution-evidence th,.execution-evidence td{padding:7px 9px;text-align:left;vertical-align:top;border-bottom:1px solid #e2e8f0;overflow-wrap:anywhere}
.execution-evidence th{background:#f1f5f9}.execution-evidence code{white-space:normal;overflow-wrap:anywhere;color:inherit}
.execution-evidence a{color:#1d4ed8;text-decoration:underline}.execution-evidence a:focus-visible{outline:3px solid #1d4ed8;outline-offset:2px}
.execution-evidence summary{cursor:pointer;font-weight:600}.execution-evidence dl{margin:6px 0}.execution-evidence dt{font-weight:600}.execution-evidence dd{margin:0 0 6px}
.execution-evidence .exec-legend{display:flex;flex-wrap:wrap;gap:10px;font-size:12px;margin:8px 0}
.execution-evidence .exec-line{display:inline-block;width:25px;border-top:2px solid #475569;vertical-align:middle;margin-right:5px}
.execution-evidence .exec-line-order{border-top-style:dashed}.execution-evidence .exec-line-launch{border-top:3px solid #1d4ed8}
.execution-evidence .exec-line-link{border-top:2px dotted #7c3aed}.execution-evidence svg{display:block;min-width:900px;background:#fff}
.execution-evidence .exec-shape{display:inline-block;width:10px;height:10px;margin-right:6px;background:#475569;border-radius:50%}
.execution-evidence .exec-shape-call{background:#1d4ed8;border-radius:1px}.execution-evidence .exec-shape-result{background:#047857;border-radius:0;transform:rotate(45deg)}
.execution-evidence svg a:focus-visible circle,.execution-evidence svg a:focus-visible rect,.execution-evidence svg a:focus-visible polygon{stroke:#111827;stroke-width:4}
#execution-controls{align-items:center;gap:8px;min-width:0}#execution-controls>*{min-width:0;max-width:100%}
#execution-controls button{min-height:38px;white-space:nowrap;line-height:1.25}
@media(max-width:600px){.execution-evidence th,.execution-evidence td{padding:6px}.execution-evidence .exec-stat{flex:1 1 40%}#execution-controls{flex-wrap:wrap}}
</style>"""


def _map(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _rows(value: Any, limit: int) -> list[Mapping[str, Any]]:
    return [row for row in value[:limit] if isinstance(row, Mapping)] if isinstance(value, (list, tuple)) else []


def _literal(value: Any, maximum: int = 160) -> str:
    if value is None:
        return text("Not recorded")
    if not isinstance(value, (str, int, float, bool)):
        return text("Unknown")
    if type(value) is int and value.bit_length() > 128:
        return text("Unknown")
    raw = str(value)
    return "<code>" + html.escape(raw[:maximum], quote=True) + ("…" if len(raw) > maximum else "") + "</code>"


def _label(value: Any) -> str:
    return text(LABELS[value]) if isinstance(value, str) and value in LABELS else _literal(value, 96)


def _integer(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 and value.bit_length() <= 128 else None


def _duration(value: Any) -> str:
    count = _integer(value)
    if count is None:
        return text("Not recorded")
    for divisor, unit in ((1_000_000_000, "s"), (1_000_000, "ms"), (1_000, "µs")):
        if count >= divisor:
            amount = format(Decimal(count) / Decimal(divisor), ".3f").rstrip("0").rstrip(".")
            return f"<code>{amount} {unit}</code>"
    return f"<code>{count} ns</code>"


def execution_status(message: str = "Expand this panel to inspect recorded execution and delegation.") -> str:
    return STYLE + "<section class='execution-evidence'><p role='status'>" + text(message) + "</p></section>"


def _position(ref: Any, total_steps: int) -> int | None:
    value = _map(ref).get("step_position")
    return value if type(value) is int and 0 <= value < total_steps else None


def _source_link(ref: Any, total_steps: int, epoch: str) -> str:
    position = _position(ref, total_steps)
    if position is None:
        return text("Not linked")
    return (f'<a class="insight-step-link execution-step-link" href="#tv-position-{position}" '
            f'data-execution-epoch="{html.escape(epoch, quote=True)}" '
            + attrs("Open Workflow position {position}", attribute="aria-label", position=position)
            + f">#{position}</a>")


def _refs(refs: Any, total_steps: int, epoch: str) -> str:
    values, seen = [], set()
    for ref in _rows(refs, 16):
        position = _position(ref, total_steps)
        if position is not None and position not in seen:
            seen.add(position)
            values.append(_source_link(ref, total_steps, epoch))
        if len(values) == 4:
            break
    return " · ".join(values) if values else text("Not linked")


def _table(title: str, headers: list[str], rows: list[list[str]]) -> str:
    if not rows:
        return "<p>" + text("No recorded entries in this window.") + "</p>"
    return ("<div class='exec-scroll' tabindex='0'><table><caption>" + text(title) + "</caption><thead><tr>"
            + "".join("<th scope='col'>" + text(header) + "</th>" for header in headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join("<td>" + cell + "</td>" for cell in row) + "</tr>" for row in rows)
            + "</tbody></table></div>")


def _reasons(codes: Any) -> str:
    values = codes[:20] if isinstance(codes, (list, tuple)) else []
    return "<ul>" + "".join("<li>" + _label(value) + "</li>" for value in values) + "</ul>" if values else ""


def _timing(value: Any, total_steps: int, epoch: str) -> str:
    timing = _map(value)
    detail = "".join("<dt>" + text(label) + "</dt><dd>" + _literal(timing.get(key)) + "</dd>"
                     for key, label in (("start_ns", "Start (ns)"), ("end_ns", "End (ns)"), ("clock_domain", "Clock domain")))
    return ("<details><summary>" + _label(timing.get("kind", "unknown")) + " · " + _duration(timing.get("duration_ns"))
            + "</summary><dl>" + detail + "<dt>" + text("Evidence") + "</dt><dd>" + _label(timing.get("evidence", "unknown"))
            + "</dd><dt>" + text("Source") + "</dt><dd>" + _refs(timing.get("source_refs"), total_steps, epoch)
            + "</dd></dl></details>")


def _graph(nodes: list[Mapping[str, Any]], relations: list[Mapping[str, Any]], total_steps: int, epoch: str) -> str:
    if not nodes:
        return ""
    lane_ids = list(dict.fromkeys(str(node.get("context_id") or "") for node in nodes))
    lanes = {identity: number for number, identity in enumerate(lane_ids)}
    ordered = sorted(range(len(nodes)), key=lambda ordinal: (
        _position(nodes[ordinal].get("source_ref"), total_steps)
        if _position(nodes[ordinal].get("source_ref"), total_steps) is not None else total_steps, ordinal))
    ranks = {ordinal: number for number, ordinal in enumerate(ordered)}
    width, height = max(900, len(nodes) * 24 + 180), max(130, len(lanes) * 54 + 60)
    points = {}
    for ordinal, node in enumerate(nodes):
        position = _position(node.get("source_ref"), total_steps)
        x = 170 + (width - 205) * ranks[ordinal] / max(len(nodes) - 1, 1)
        y = 40 + lanes[str(node.get("context_id") or "")] * 54
        points[str(node.get("id"))] = (x, y, ordinal)
    fragments = ["<defs>" + "".join(
        f'<marker id="exec-arrow-{name}" viewBox="0 0 7 7" refX="6" refY="3.5" markerWidth="7" markerHeight="7" orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L7,3.5 L0,7 Z" fill="{color}"/></marker>'
        for name, color in (("normal", "#64748b"), ("launch", "#1d4ed8"), ("link", "#7c3aed"))) + "</defs>"]
    for identity, lane in lanes.items():
        y = 40 + lane * 54
        fragments.append(f'<line x1="155" y1="{y}" x2="{width-20}" y2="{y}" stroke="#e2e8f0"/>')
        fragments.append(f'<text x="8" y="{y+4}" font-size="11" fill="#334155"><title>{html.escape(identity[:240])}</title>{html.escape(identity[:22])}</text>')
    for relation in sorted(relations, key=lambda row: 2 if row.get("kind") == "spawns" else 0 if row.get("kind") == "source_order" else 1):
        source, target = points.get(str(relation.get("from_node_id"))), points.get(str(relation.get("to_node_id")))
        if not source or not target:
            continue
        kind = relation.get("kind")
        color = "#1d4ed8" if kind == "spawns" else "#7c3aed" if kind in {"span_link", "waits_for", "completion_observed"} else "#64748b"
        dash = "5 4" if kind == "source_order" else "2 4" if kind in {"span_link", "waits_for", "completion_observed"} else "none"
        marker = "launch" if kind == "spawns" else "link" if color == "#7c3aed" else "normal"
        dx, dy = target[0] - source[0], target[1] - source[1]
        distance = math.hypot(dx, dy)
        if distance < 1:
            fragments.append(f'<path d="M{source[0]:.2f},{source[1]-7} C{source[0]+24:.2f},{source[1]-34} {source[0]-24:.2f},{source[1]-34} {source[0]:.2f},{source[1]-7}" fill="none" stroke="{color}" stroke-width="1.6" stroke-dasharray="{dash}" marker-end="url(#exec-arrow-{marker})"/>')
        else:
            start_x, start_y = source[0] + dx / distance * 6, source[1] + dy / distance * 6
            end_x, end_y = target[0] - dx / distance * 8, target[1] - dy / distance * 8
            fragments.append(f'<line x1="{start_x:.2f}" y1="{start_y:.2f}" x2="{end_x:.2f}" y2="{end_y:.2f}" stroke="{color}" stroke-width="2.4" stroke-dasharray="{dash}" marker-end="url(#exec-arrow-{marker})"/>')
    label_every = max(1, (len(nodes) + 19) // 20)
    for node in nodes:
        x, y, ordinal = points[str(node.get("id"))]
        position = _position(node.get("source_ref"), total_steps)
        kind = node.get("kind")
        shape = (f'<rect x="{x-5:.2f}" y="{y-5}" width="10" height="10" rx="1" fill="#1d4ed8"/>' if kind in {"call", "tool_call"} else
                 f'<polygon points="{x:.2f},{y-6} {x+6:.2f},{y} {x:.2f},{y+6} {x-6:.2f},{y}" fill="#047857"/>' if kind == "result" else
                 f'<circle cx="{x:.2f}" cy="{y}" r="4.5" fill="#475569"/>')
        title = html.escape(str(node.get("id") or "")[:160] + " · " + str(node.get("label") or kind or "")[:160])
        if position is not None:
            shape = (f'<a class="insight-step-link execution-step-link" href="#tv-position-{position}" '
                     f'data-execution-epoch="{html.escape(epoch, quote=True)}" tabindex="0" '
                     + attrs("Open Workflow position {position}", attribute="aria-label", position=position)
                     + "><title>" + title + "</title>" + shape + "</a>")
        else:
            shape = "<g><title>" + title + "</title>" + shape + "</g>"
        fragments.append(shape)
        if position is not None and ranks[ordinal] % label_every == 0:
            fragments.append(f'<text x="{x:.2f}" y="{y+19}" text-anchor="middle" font-size="10" fill="#334155">{position}</text>')
    return ("<p>" + text("Horizontal position follows recorded step order, not elapsed time.") + "</p>"
            + "<div class='exec-scroll' tabindex='0'><svg xmlns='http://www.w3.org/2000/svg' width='" + str(width)
            + "' height='" + str(height) + "' viewBox='0 0 " + str(width) + " " + str(height) + "' role='img' "
            + attrs("Recorded execution relationships", attribute="aria-label") + ">" + "".join(fragments) + "</svg></div>"
            + "<div class='exec-legend'><span><i class='exec-line exec-line-order'></i>" + text("Recorded source order")
            + "</span><span><i class='exec-line'></i>" + text("Ancestry and association")
            + "</span><span><i class='exec-line exec-line-launch'></i>" + text("Recorded launch")
            + "</span><span><i class='exec-line exec-line-link'></i>" + text("Link and lifecycle observations") + "</span></div>"
            + "<div class='exec-legend'><span><i class='exec-shape'></i>" + text("Step, span or context")
            + "</span><span><i class='exec-shape exec-shape-call'></i>" + text("Tool call")
            + "</span><span><i class='exec-shape exec-shape-result'></i>" + text("Recorded result") + "</span></div>")


def render_execution_evidence(data: Mapping[str, Any], *, epoch: str = "") -> str:
    """Render bounded source-linked facts; no labels or claims are inferred."""
    if not isinstance(data, Mapping):
        raise ValueError("Invalid execution evidence data.")
    scope, window = _map(data.get("scope")), _map(data.get("window"))
    total_steps = _integer(scope.get("total_steps")) or 0
    epoch = epoch if isinstance(epoch, str) and len(epoch) <= 128 else ""
    nodes, relations = _rows(data.get("nodes"), MAX_NODES), _rows(data.get("relations"), MAX_RELATIONS)
    contexts, branches = _rows(data.get("contexts"), MAX_ROWS), _rows(data.get("branches"), MAX_ROWS)
    node_map = {str(node.get("id")): node for node in nodes}
    stats = "".join("<div class='exec-stat'>" + text(label) + ": " + _literal(scope.get(key)) + "</div>"
                    for key, label in (("total_steps", "Recorded steps"), ("total_contexts", "Captured contexts"),
                                       ("total_relations", "Recorded relations"), ("runtime_rows", "Current-run rows"),
                                       ("copied_context_rows", "Copied-context rows")))
    critical = _map(data.get("critical_path"))
    qualified = critical.get("status") == "qualified" and _integer(critical.get("duration_ns")) is not None and isinstance(critical.get("qualified_scope"), Mapping)
    critical_html = ("<div class='exec-warning'><strong>" + text("Qualified captured scope" if qualified else "Critical path unavailable")
                     + "</strong>" + (" · " + _duration(critical.get("duration_ns")) if qualified else "")
                     + _reasons(critical.get("reason_codes")) + "</div>")
    node_rows = [[_literal(node.get("label") or node.get("id")), _label(node.get("kind")), _literal(node.get("context_id")),
                  _source_link(node.get("source_ref"), total_steps, epoch), _timing(node.get("timing"), total_steps, epoch),
                  _label(node.get("operation_status")), text("Current-run evidence" if node.get("participates_in_runtime") is True else "Copied or structural evidence")]
                 for node in nodes]
    def endpoint(identity, native_target=None):
        node = node_map.get(str(identity))
        if node:
            return _literal(identity, 64) + " · " + _source_link(node.get("source_ref"), total_steps, epoch)
        if identity is not None:
            return _literal(identity, 64) + " · " + text("Outside this window")
        return _literal(native_target, 96) + " · " + text("Unresolved endpoint") if native_target is not None else text("Unresolved endpoint")
    relation_rows = [[_label(row.get("kind")), endpoint(row.get("from_node_id")), endpoint(row.get("to_node_id"), row.get("target_native_identity")),
                      _label(row.get("resolution")), _literal(row.get("basis")),
                      text("Supported blocking evidence" if row.get("blocking_prerequisite") is True else "Not established"),
                      text("Current-run evidence" if row.get("participates_in_runtime") is True else "Copied or structural evidence"),
                      _refs(row.get("source_refs"), total_steps, epoch)] for row in relations]
    context_rows = [[_literal(row.get("id")), _literal(row.get("parent_context_id")), _label(row.get("identity_status")),
                     _literal(row.get("resolution_basis")), _label(row.get("child_capture_status")),
                     _refs(row.get("source_refs"), total_steps, epoch)] for row in contexts]
    branch_rows = []
    for branch in branches:
        completion = _rows(branch.get("completion_observations"), 12)
        statuses = " · ".join(_label(row.get("status") or row.get("outcome")) + " " + _refs(row.get("source_refs"), total_steps, epoch) for row in completion) or text("No captured terminal observation")
        usage = _map(branch.get("own_recorded_usage"))
        own_usage = "<dl>" + "".join(
            "<dt>" + (text(USAGE_LABELS[key]) if key in USAGE_LABELS else _literal(key, 64))
            + "</dt><dd>" + (_label(value) if key == "status" else _literal(value)) + "</dd>"
            for key, value in list(usage.items())[:12]) + "</dl>" if usage else text("Not recorded")
        branch_rows.append([_literal(branch.get("context_id") or branch.get("target_native_identity")) + " · " + _label(branch.get("child_capture_status")), _source_link(branch.get("launch_ref"), total_steps, epoch),
                            _label(branch.get("launch_resolution")), statuses,
                            _literal(branch.get("missing_or_ambiguous_refs")), own_usage])
    overlap = _map(data.get("recorded_timestamp_overlaps"))
    parallel = _map(data.get("parallel_intervals"))
    overlap_rows = [[endpoint(row.get("left_node_id")), endpoint(row.get("right_node_id")),
                     _duration(row.get("duration_ns")), _label(row.get("left_kind")), _label(row.get("right_kind"))]
                    for row in _rows(overlap.get("pairs"), 40)]
    clock_note = ("Clock comparability is qualified for this captured scope." if overlap.get("clock_comparability") == "qualified"
                  else "Clock comparability is not established.")
    nested_pairs = _integer(overlap.get("excluded_nested_pairs"))
    nested_note = ("<p>" + text("Pairs in which one record contains the other are not overlap candidates: {count}",
                                count=nested_pairs) + "</p>" if nested_pairs else "")
    overlap_html = ("<details><summary>" + text("Recorded timestamp overlap") + "</summary><p>"
                    + text("Timestamp overlap alone does not establish parallel work.") + " "
                    + text(clock_note) + "</p>"
                    + _table("Recorded overlap candidates", ["Left record", "Right record", "Overlap", "Left timing", "Right timing"], overlap_rows)
                    + "<p>" + text("Showing {shown} of {returned} returned overlap candidates.", shown=len(overlap_rows), returned=_integer(overlap.get("returned_pairs")) or 0) + "</p>"
                    + nested_note + _reasons(overlap.get("reason_codes")) + "<p>"
                    + text("Qualified parallel execution" if parallel.get("status") == "qualified" else "Parallel execution not established")
                    + "</p>" + _reasons(parallel.get("reason_codes")) + "</details>")
    findings = _rows(data.get("findings"), 20)
    findings_html = "<ul>" + "".join("<li>" + _label(row.get("code")) + " · " + _literal(row.get("count"))
                                     + " · " + _refs(row.get("source_refs"), total_steps, epoch) + "</li>" for row in findings) + "</ul>"
    coverage = _map(data.get("coverage"))
    reason_rows = [[_label(row.get("code")), _literal(row.get("count"))] for row in _rows(coverage.get("incomplete_reasons"), 40)]
    coverage_rows = []
    def coverage_counts(value, path, depth=0):
        if len(coverage_rows) >= 60:
            return
        if isinstance(value, Mapping) and depth < 3:
            for key, item in list(value.items())[:30]:
                coverage_counts(item, [*path, key], depth + 1)
        elif _integer(value) is not None:
            coverage_rows.append([" · ".join(_label(key) for key in path), _literal(value)])
    for key in ("identity", "relations", "relation_resolution", "timing", "timing_evidence", "clock_domains", "truncated"):
        coverage_counts(coverage.get(key), [key])
    indexed = _integer(scope.get("indexed_steps"))
    index_note = "<p>" + text("Index covers {indexed} of {total} recorded steps.", indexed=indexed, total=total_steps) + "</p>" if indexed is not None else ""
    omitted = _integer(window.get("omitted_relation_count")) or 0
    window_note = "<p>" + text("Relations omitted by the window limit: {count}", count=omitted) + "</p>" if omitted else ""
    body = ("<div class='exec-grid'>" + stats + "</div><p>" + text("Capture completeness unknown") + "</p>"
            + "<p role='status'>" + text("Showing {nodes} of {total} nodes and {relations} relations.", nodes=len(nodes), total=_integer(scope.get("total_nodes")) if _integer(scope.get("total_nodes")) is not None else "?", relations=len(relations)) + "</p>"
            + index_note + critical_html + "<p>" + text("Source order is not a blocking dependency.") + " "
            + text("Operation status describes the captured operation, not task success.") + "</p><p>"
            + text("Current-run evidence includes timestamps and result records; it is not summed execution time.") + "</p>" + findings_html
            + _graph(nodes, relations, total_steps, epoch)
            + _table("Recorded operations", ["Record", "Kind", "Context", "Workflow position", "Recorded interval", "Operation status", "Evidence scope"], node_rows)
            + "<details><summary>" + text("Recorded relationships") + "</summary>"
            + _table("Relations in this window", ["Relation", "From", "To", "Resolution", "Basis", "Blocking evidence", "Evidence scope", "Source"], relation_rows)
            + window_note + "<p>" + text("Missing or off-window targets are not invented records.") + "</p></details>"
            + "<details><summary>" + text("Captured contexts") + "</summary>"
            + _table("Context identity evidence", ["Context", "Parent context", "Identity", "Basis", "Child capture", "Source"], context_rows) + "</details>"
            + "<details><summary>" + text("Delegation branches") + "</summary>"
            + _table("Captured branch evidence", ["Context", "Launch", "Resolution", "Completion observations", "Missing or ambiguous references", "Own recorded usage"], branch_rows)
            + "<p>" + text("Captured terminal status does not establish task success.") + "</p></details>"
            + overlap_html + "<details><summary>" + text("Coverage and limitations") + "</summary>"
            + _table("Recorded field coverage", ["Field", "Count"], coverage_rows)
            + _table("Capture limitations", ["Reason", "Count"], reason_rows) + "</details>")
    return STYLE + "<section class='execution-evidence'>" + body + "</section>"


def build_execution_outputs(run: Any, *, focus_position: int | None = None, offset: int = 0,
                            limit: int = 100, epoch: str = "") -> dict[str, Any]:
    """Build one bounded public-view window, without source reads or model calls."""
    if run is None or not getattr(run, "steps", None):
        return {"execution_html": execution_status("No trajectory loaded."),
                "navigation_state": {"epoch": epoch, "offset": 0, "previous_offset": None,
                                     "next_offset": None, "focus_position": None, "loaded": False}}
    data = run.view("execution_evidence", focus_position=focus_position, offset=offset, limit=limit).data
    window = _map(data.get("window"))
    current = _integer(window.get("offset")) or 0
    count = min(_integer(window.get("returned_nodes")) or 0, MAX_NODES)
    focused = window.get("focus_position")
    state = {"epoch": epoch, "offset": current, "previous_offset": max(0, current - limit) if current and focused is None else None,
             "next_offset": current + count if window.get("has_more") is True and count and focused is None else None,
             "focus_position": focused, "loaded": True}
    return {"execution_html": render_execution_evidence(data, epoch=epoch), "navigation_state": state}
