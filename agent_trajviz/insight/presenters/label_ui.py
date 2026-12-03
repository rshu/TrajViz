"""Labels section payload: phase/action charts and the upload badge."""

from __future__ import annotations

import html
from types import SimpleNamespace

from ...i18n import text as ui_text
from ...i18n.label_names import label_attrs, label_text
from ..charts import (
    build_label_action_count_chart,
    build_label_action_duration_chart,
    build_label_phase_count_chart,
    build_label_phase_duration_chart,
    build_label_timeline_chart,
)
from ..labels import _label_identity_conflict, _label_position, _step_positions, aggregate_labels, load_labeled_json
from ..palette import LABEL_PHASE_COLORS
from ..review_notes import _use_opencode_review_coordinates


def _phase_chip_foreground(phase: str) -> str:
    """Keep small taxonomy captions readable on their existing phase fills."""
    return "#ffffff" if phase == "debug" or phase not in LABEL_PHASE_COLORS else "#000000"


def validate_labels_for_run(data: dict, run) -> None:
    """Reject contradictory identity evidence; sparse and legacy sidecars remain valid."""
    if run is not None:
        _label_positions_for_run(data, run, _step_positions(run.steps))


def _label_positions_for_run(data, run, indices) -> list[int]:
    positions: list[int] = []
    seen: set[int] = set()
    partial_source = getattr(run, "format", None) is None
    opencode_coordinates = not partial_source and _use_opencode_review_coordinates(run)
    for record in data.get("steps", []):
        if not isinstance(record, dict):
            raise ValueError("Label records must be objects.")
        position, error = _label_position(record, run.steps, indices)
        if position is None or error is not None:
            raise ValueError("Label coordinates do not match a unique step in the loaded trajectory.")
        if position in seen:
            raise ValueError("Labels contain duplicate step positions.")
        if _label_identity_conflict(record, run.steps[position], opencode_coordinates=opencode_coordinates,
                                    partial_source=partial_source):
            raise ValueError("Label source identities do not match the loaded trajectory.")
        seen.add(position)
        positions.append(position)
    return positions


def _label_chart_inputs(data: dict, run):
    if run is None:
        return data, None
    indices = _step_positions(run.steps)
    positions = _label_positions_for_run(data, run, indices)
    steps = run.steps
    if len(indices) != len(steps):
        # The timeline needs unique row coordinates, even for recordings with
        # repeated source indices. Use positions for all rows in that case.
        steps = [{**step, "index": position} for position, step in enumerate(steps)]
        run = SimpleNamespace(steps=steps, raw=getattr(run, "raw", {}))
    rows = [{**row, "index": steps[position]["index"], "role": steps[position]["role"]}
            for row, position in zip(data.get("steps", []), positions, strict=True)]
    return {**data, "steps": rows}, run


def _label_provenance_html(data: dict) -> str:
    """Show recorded label origin without inferring how labels were produced."""
    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    rows = [("Model", data.get("model")), ("Taxonomy", data.get("taxonomy_version")),
            ("Source note", data.get("source_note") or metadata.get("source_note"))]
    entries = "".join(
        f"<dt style='font-weight:600;'>{ui_text(label)}</dt>"
        f"<dd style='margin:0;overflow-wrap:anywhere;'>{html.escape(str(value))}</dd>"
        for label, value in rows if value is not None and str(value).strip()
    )
    if not entries:
        return ""
    return (
        "<details class='label-provenance' open style='font-size:12px;margin:6px 0;color:var(--ov-muted);'>"
        f"<summary style='cursor:pointer;'>{ui_text('Label provenance')}</summary>"
        "<dl style='display:grid;grid-template-columns:auto minmax(0,1fr);gap:4px 12px;margin:6px 0;'>"
        f"{entries}</dl></details>"
    )


def _label_coverage(data: dict, agg: dict, run=None, *, marked: bool = False) -> tuple[str, str]:
    """Separate sidecar coverage, assistant classification and timeline rows."""
    records = data.get("steps", [])

    def classified(record):
        return isinstance(record, dict) and all(
            isinstance(record.get(key), str) and record[key] and record[key] != "unknown" for key in ("phase", "action")
        )

    labeled = sum(classified(record) for record in records)
    unknown = len(records) - labeled
    total = len(run.steps) if run is not None else len(records)
    missing = total - len(records)
    summary = f"{labeled}/{total} steps labeled; {unknown} unknown"
    if missing > 0:
        summary += f"; {missing} without label records"
    assistants = [
        record for record in records if isinstance(record, dict) and record.get("role", "assistant") == "assistant"
    ]
    users = [record for record in records if isinstance(record, dict) and record.get("role") == "user"]
    defaults = sum(record.get("label_source") == "default" for record in users)
    default_note = f" ({defaults} default labels)" if defaults else ""
    other = len(records) - len(assistants) - len(users)
    charted = sum(agg.get("phase_counts", {}).values())
    timeline = agg.get("steps", [])
    timeline_users = sum(record.get("role") == "user" for record in timeline)
    details = (
        f"Sidecar — assistant: {sum(classified(record) for record in assistants)}/{len(assistants)} classified; "
        f"user records: {len(users)}{default_note}; other roles: {other}. "
        f"Phase/action charts: {charted} classified assistant steps across {len(agg.get('phase_counts', {}))} phases. "
        f"Timeline: {len(timeline)} steps, including {timeline_users} user prompts. "
        "Unknown assistant labels remain in the sidecar and are excluded from these charts."
    )
    if marked:
        summary = ui_text("Labels loaded — {labeled}/{total} steps labeled; {unknown} unknown",
                          labeled=labeled, total=total, unknown=unknown)
        if missing > 0:
            summary += ui_text("; {missing} without label records", missing=missing)
        details = ui_text(
            "Sidecar — assistant: {classified}/{assistants} classified; user records: {users}",
            classified=sum(classified(record) for record in assistants), assistants=len(assistants), users=len(users),
        )
        if defaults:
            details += ui_text(" ({count} default labels)", count=defaults)
        details += ui_text(
            "; other roles: {other}. Phase/action charts: {charted} classified assistant steps across {phases} phases. "
            "Timeline: {timeline} steps, including {user_prompts} user prompts. "
            "Unknown assistant labels remain in the sidecar and are excluded from these charts.",
            other=other, charted=charted, phases=len(agg.get('phase_counts', {})),
            timeline=len(timeline), user_prompts=timeline_users,
        )
    return summary, details


def build_label_ui_payload(file_path: str, dark: bool = False, *, run=None) -> dict:
    """Build UI-facing label payload for a *_labeled.json label file."""
    return build_label_ui_payload_from_data(load_labeled_json(file_path), dark, run=run)


def build_label_ui_payload_from_data(data: dict, dark: bool = False, *, run=None) -> dict:
    """Render a loaded original or reviewed label document."""
    data, run = _label_chart_inputs(data, run)
    # The sidecar is an upload: take user turns from the loaded run, never from
    # a ``trajectory_file`` path it names on this server.
    agg = aggregate_labels(data, trajectory=run)
    pc_fig = build_label_phase_count_chart(agg["phase_counts"], dark=dark)
    ac_fig = build_label_action_count_chart(agg["action_counts"], agg["action_to_phase"], dark=dark)
    pd_fig = build_label_phase_duration_chart(agg["phase_durations"], dark=dark)
    ad_fig = build_label_action_duration_chart(agg["action_durations"], agg["action_to_phase"], dark=dark)
    tl_fig = build_label_timeline_chart(agg["steps"], dark=dark)

    coverage, coverage_details = _label_coverage(data, agg, run, marked=True)
    phase_counts = agg.get("phase_counts", {})

    bar_segments = "".join(
        f"<span style='flex:{count};background:{LABEL_PHASE_COLORS.get(phase, '#6b7280')};height:8px;'"
        f" {label_attrs('phase', phase, count=count)}></span>"
        for phase, count in phase_counts.items()
        if count > 0
    )
    phase_bar = (
        (
            "<div style='display:flex;border-radius:4px;overflow:hidden;width:200px;margin-top:4px;'>"
            f"{bar_segments}</div>"
        )
        if bar_segments
        else ""
    )

    phase_chips = "".join(
        f"<span style='display:inline-block;padding:2px 8px;border-radius:10px;font-size:11px;"
        f"background:{LABEL_PHASE_COLORS.get(phase, '#6b7280')};color:{_phase_chip_foreground(phase)};'>"
        f"{label_text('phase', phase)}: {count}</span>"
        for phase, count in phase_counts.items()
        if count > 0
    )

    badge = (
        "<div style='display:flex;flex-direction:column;gap:6px;margin:6px 0;'>"
        "<div style='display:flex;align-items:center;gap:8px;flex-wrap:wrap;'>"
        "<span style='background:#059669;color:#0f172a;"
        "padding:4px 12px;border-radius:12px;font-size:13px;'>"
        f"{coverage}</span>"
        "<a href='#overview-labels-section' onclick=\""
        "if(window.tvActiveMainTab?.()!=='Overview')window.tvClickMainTab?.('Overview');"
        "requestAnimationFrame(()=>{"
        "var r=document.querySelector(&quot;.overview-section-radio input[value='Labels']&quot;);"
        "if(!r)return;"
        "if(!r.checked)r.click();"
        "r.focus({preventScroll:true});"
        "r.closest('label')?.scrollIntoView({block:'center',inline:'nearest'});"
        "});return false;\" style='font-size:12px;color:#047857;text-decoration:underline;cursor:pointer;'>"
        f"{ui_text('Jump to Labels')}</a>"
        "</div>"
        "<div class='label-coverage' style='font-size:11px;line-height:1.45;color:var(--ov-muted);max-width:64rem;'>"
        f"{coverage_details}</div>"
        f"<div style='display:flex;gap:4px;flex-wrap:wrap;'>{phase_chips}</div>"
        f"{phase_bar}"
        "</div>"
    )
    return {
        "badge_html": badge,
        "status_html": _label_provenance_html(data),
        "phase_count_fig": pc_fig,
        "action_count_fig": ac_fig,
        "phase_duration_fig": pd_fig,
        "action_duration_fig": ad_fig,
        "timeline_fig": tl_fig,
    }
