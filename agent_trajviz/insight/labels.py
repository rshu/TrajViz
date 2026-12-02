"""Label file loading and aggregation."""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any


def validate_labeled_json(data) -> None:
    """Check the shared shape of the label files produced by the labeler."""
    if not isinstance(data, Mapping) or not isinstance(data.get("steps"), list):
        raise ValueError("Labeled JSON missing 'steps' array")
    if not data.get("taxonomy_version"):
        raise ValueError("Labeled JSON missing 'taxonomy_version'")


def load_labeled_json(path: str) -> dict:
    """Load and validate a *_labeled.json file.

    Returns the parsed dict.  Raises ValueError on invalid structure.
    """
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    validate_labeled_json(data)
    # Remember where we loaded from so aggregate_labels can resolve a sibling
    # trajectory file if the baked-in trajectory_file path is stale.
    data["_labeled_path"] = os.path.abspath(path)
    return data


def _step_positions(steps: Sequence[Mapping[str, Any]]) -> dict[int, list[int]]:
    positions: dict[int, list[int]] = {}
    for position, step in enumerate(steps):
        index = step.get("index")
        if type(index) is int:
            positions.setdefault(index, []).append(position)
    return positions


def _label_position(record, steps, positions) -> tuple[int | None, str | None]:
    index = record.get("index")
    if "step_position" in record:
        position = record["step_position"]
        if type(position) is not int or not 0 <= position < len(steps):
            return None, "invalid_step_position"
        source_index = steps[position].get("index")
        if "index" in record and (type(index) is not int or type(source_index) is not int or index != source_index):
            return position, "step_index_conflict"
        return position, None
    matches = positions.get(index, ()) if type(index) is int else ()
    if len(matches) == 1:
        return matches[0], None
    return None, "ambiguous_step_index" if matches else "invalid_step_index"


def _label_identity_conflict(record, step, *, opencode_coordinates: bool, partial_source: bool = False) -> bool:
    for key in ("role", "session_id", "message_id", "thread_id", "model_id"):
        if (record.get(key) not in (None, "") and (not partial_source or key in step)
                and record[key] != step.get(key)):
            return True
    executor = step.get("agent") or step.get("agent_id")
    if not partial_source or "agent" in step or "agent_id" in step:
        if any(record.get(key) not in (None, "") and record[key] != executor for key in ("agent", "executor_id")):
            return True
    raw_index = record.get("raw_index")
    if raw_index is not None and (not partial_source or "raw_index" in step):
        if type(raw_index) is not int:
            return True
        legacy = step.get("_opencode_legacy_raw_index") if opencode_coordinates else None
        if not any(type(value) is int and value == raw_index for value in (step.get("raw_index"), legacy)):
            return True
    preview = record.get("text_preview")
    if preview not in (None, "") and (not partial_source or "text_preview" in step):
        source_text = step.get("text_preview")
        if not (isinstance(preview, str) and isinstance(source_text, str) and source_text.startswith(preview)):
            return True
    return False


# Default for ``aggregate_labels(trajectory=...)``: recover a v1 sidecar's user
# turns from the ``trajectory_file`` it records (library and CLI use).
_FROM_SIDECAR = object()


def _trajectory_from_sidecar(data: dict, input_files: list[str] | None) -> tuple[list, dict] | None:
    """``(steps, raw)`` of the trajectory file a sidecar records, or ``None``."""
    traj_path = data.get("trajectory_file", "")
    # If the recorded path is not on this machine (e.g. labeled on Linux,
    # viewed on macOS), fall back to a sibling file in the same directory
    # as the labeled JSON.
    if traj_path and not os.path.isfile(traj_path):
        labeled_path = data.get("_labeled_path", "")
        if labeled_path and os.path.isfile(labeled_path):
            sibling = os.path.join(os.path.dirname(labeled_path),
                                   os.path.basename(traj_path))
            if os.path.isfile(sibling):
                traj_path = sibling
    if not (traj_path and os.path.isfile(traj_path)):
        return None
    from .loaders import load_trajectory
    from .parser import parse_steps

    raw = load_trajectory(traj_path)
    if input_files is not None:
        from .._fileio import input_sources
        input_files.extend(input_sources(traj_path, raw))
    if "_error" in raw:
        return None
    return parse_steps(raw), raw


def aggregate_labels(data: dict, *, _input_files: list[str] | None = None, trajectory=_FROM_SIDECAR) -> dict:
    """Compute label aggregation statistics from labeled JSON data.

    v1 sidecars label assistant steps only; the timeline takes user turns from
    *trajectory*. By default that is the sidecar's recorded ``trajectory_file``.
    Pass the run these labels describe instead (anything with ``steps`` and
    ``raw``, or ``None``) when the sidecar is untrusted: the dashboard must not
    open a path that an uploaded file names.

    Returns a dict with keys:
        total, classified, unknown, classification_rate,
        taxonomy_version, model,
        phase_counts, action_counts, action_to_phase,
        phase_durations, action_durations, steps
    """
    all_steps = data.get("steps", [])
    # v1 sidecars contain assistant labels only and user steps are recovered
    # from the trajectory below.  v2 sidecars contain every original index,
    # including deterministic user labels.  Keep classification KPIs
    # assistant-focused while using embedded user records in the timeline.
    embedded_user_steps = [
        s for s in all_steps
        if isinstance(s, dict) and s.get("role") == "user"
    ]
    # KPI denominators stay assistant-focused: v1 records carry no role or
    # role == "assistant"; v2 additionally emits deterministic records for
    # user and other roles (system/developer/"?"), which must not count as
    # unclassified assistant work.
    steps = [
        s for s in all_steps
        if isinstance(s, dict) and s.get("role", "assistant") == "assistant"
    ]
    def has_classification(step):
        # Use the distribution/timeline predicate for summary counts too:
        # an absent field already means unknown in those views.
        return (step.get("phase", "unknown") != "unknown"
                and step.get("action", "unknown") != "unknown")

    total = len(steps)
    unknown = sum(not has_classification(step) for step in steps)
    classified = total - unknown

    # Phase (level 1) counts and durations
    phase_counts: dict[str, int] = {}
    phase_durations: dict[str, float] = {}
    # Action (level 2) counts and durations, with phase mapping
    action_counts: dict[str, int] = {}
    action_durations: dict[str, float] = {}
    action_to_phase: dict[str, str] = {}

    for s in steps:
        phase = s.get("phase", "unknown")
        action = s.get("action", "unknown")
        dur = s.get("duration_s") or 0

        # Skip "unknown" labels — they are counted in the KPI strip
        # but excluded from distribution charts and timeline
        if not has_classification(s):
            continue

        phase_counts[phase] = phase_counts.get(phase, 0) + 1
        phase_durations[phase] = phase_durations.get(phase, 0) + dur

        action_counts[action] = action_counts.get(action, 0) + 1
        action_durations[action] = action_durations.get(action, 0) + dur
        if action not in action_to_phase:
            action_to_phase[action] = phase

    # Filter timeline steps to exclude unknown labels
    classified_steps = [s for s in steps if has_classification(s)]

    # Load user steps from the original trajectory for the timeline
    timeline_steps = list(classified_steps)
    timeline_steps.extend(embedded_user_steps)
    session_end_ms: float | None = None
    # v2 sidecars embed their user records (and their own timing), so the
    # trajectory is only needed for v1 sidecars.
    if not embedded_user_steps:
        try:
            if trajectory is _FROM_SIDECAR:
                source = _trajectory_from_sidecar(data, _input_files)
            elif trajectory is not None:
                source = (list(getattr(trajectory, "steps", None) or []), getattr(trajectory, "raw", None) or {})
            else:
                source = None
            if source is not None:
                traj_steps, raw = source
                embedded_user_indices = {
                    s.get("index")
                    for s in timeline_steps
                    if s.get("role") == "user"
                }
                for s in traj_steps:
                    if (s.get("role") == "user"
                            and s.get("index") not in embedded_user_indices):
                        timeline_steps.append({
                            "index": s.get("index", 0),
                            "role": "user",
                            "phase": "user",
                            "action": "user_prompt",
                            "duration_s": s.get("duration") or 0,
                            "tokens_total": s.get("tokens", {}).get("total", 0),
                            "tool_calls": [],
                            "finish": "",
                            "agent": "",
                            "model_id": "",
                            "text_preview": s.get("text_preview", ""),
                        })
                        embedded_user_indices.add(s.get("index"))
                # Extract trajectory-end timestamp so we can backfill the last
                # labeled step's duration if its completion time was missing.
                timing = raw.get("timing") if isinstance(raw.get("timing"), dict) else {}
                finished_at = timing.get("finished_at")
                if isinstance(finished_at, str) and finished_at:
                    try:
                        from datetime import datetime
                        dt = datetime.fromisoformat(finished_at.replace("Z", "+00:00"))
                        session_end_ms = dt.timestamp() * 1000
                    except (ValueError, TypeError):
                        session_end_ms = None
        except Exception as exc:
            import logging
            logging.getLogger(__name__).debug(
                "Could not load trajectory for timeline: %s", exc)
    timeline_steps.sort(key=lambda s: s.get("index", 0))

    # Backfill the last step's duration if its completion timestamp is missing
    # and we have a session-end anchor to work from.
    if timeline_steps and session_end_ms is not None:
        last = timeline_steps[-1]
        if not last.get("duration_s"):
            start_ms = last.get("time_created_ms")
            if isinstance(start_ms, (int, float)) and session_end_ms > start_ms:
                timeline_steps[-1] = {**last, "duration_s": round((session_end_ms - start_ms) / 1000.0, 2)}

    return {
        "total": total,
        "classified": classified,
        "unknown": unknown,
        "classification_rate": round(classified / total * 100, 1) if total else 0,
        "taxonomy_version": data.get("taxonomy_version", "?"),
        "model": data.get("model", "?"),
        "phase_counts": phase_counts,
        "action_counts": action_counts,
        "action_to_phase": action_to_phase,
        "phase_durations": phase_durations,
        "action_durations": action_durations,
        "steps": timeline_steps,
    }
