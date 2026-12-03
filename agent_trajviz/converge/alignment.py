"""Trajectory alignment: weighted monotonic matching, P/R/F1, harmful divergence."""

from __future__ import annotations

import os
import re

from .canonical import (
    CanonicalAction, compute_action_cost, semantic_equivalent,
    canonicalize_steps, assign_effect_labels, _ComparisonAction, _comparison_actions, DEFAULT_TOKEN_RATE,
)


class TranscriptAlignmentUnavailable(ValueError):
    """The capture supplies operation records rather than transcript evidence."""


def _describe_format(raw: dict) -> str:
    """Human-readable format name for a loaded trajectory (best-effort)."""
    from agent_trajviz.insight.loaders import detect_format, FORMAT_LABELS
    fmt = detect_format(raw) if isinstance(raw, dict) else "unknown"
    return FORMAT_LABELS.get(fmt, fmt or "unknown")


def _session_duration_s(raw: dict) -> float | None:
    """Session wall-clock duration in seconds from timing.started_at / finished_at."""
    if not isinstance(raw, dict):
        return None
    timing = raw.get("timing")
    if not isinstance(timing, dict):
        return None
    started, finished = timing.get("started_at"), timing.get("finished_at")
    if not (isinstance(started, str) and isinstance(finished, str) and started and finished):
        return None
    try:
        from datetime import datetime
        s = datetime.fromisoformat(started.replace("Z", "+00:00"))
        f = datetime.fromisoformat(finished.replace("Z", "+00:00"))
        delta = (f - s).total_seconds()
        return delta if delta >= 0 else None
    except (ValueError, TypeError):
        return None


def _runtime_accounting(raw: dict, steps: list[dict], *, estimated: bool | None = None,
                        format_id: str | None = None) -> dict:
    """Use the shared runtime usage ledger without rebuilding task evidence.

    A loaded run's own *estimated* flag and *format_id* win, as in the ledger:
    a lightweight export's raw no longer identifies its format, and a snapshot
    or a run built from steps carries no estimate marker. Raw detection is the
    fallback when a caller passes ``None``.
    """
    from agent_trajviz.insight.loaders import detect_format, tokens_are_estimates
    from agent_trajviz.insight.native_evidence import is_copied_context
    from agent_trajviz.insight.tasks import _count_usage, _empty_usage

    usage = _empty_usage()
    format_id = format_id or detect_format(raw)
    estimates = tokens_are_estimates(raw) if estimated is None else estimated
    for step in steps:
        _count_usage(step, usage, estimated=estimates, format_id=format_id)
    return {"usage": usage,
            "tool_calls": sum(len(step.get("tool_calls", [])) for step in steps if not is_copied_context(step)),
            "copied_steps": sum(is_copied_context(step) for step in steps)}


# ---------------------------------------------------------------------------
# Weighted monotonic alignment
# ---------------------------------------------------------------------------

def align_trajectories(
    reference: list[CanonicalAction],
    compared: list[CanonicalAction],
    fuzzy_commands: bool = False,
    token_rate: float = DEFAULT_TOKEN_RATE,
) -> dict:
    """Longest common subsequence alignment with effect_label compatibility.

    Uses dynamic programming to find the maximum-weight monotonic matching:
    matched pairs (i1,j1), (i2,j2), ... satisfy i1<i2 and j1<j2, preserving
    trajectory order in both sequences. A pair weighs the cost of both its
    actions at *token_rate* (counts when a side has no cost data), so the
    matching does not depend on which run is the reference. This measures
    trajectory convergence (ordered behavioral similarity), not unordered
    behavioral overlap.

    Returns {matched_pairs, unrecovered, extra} where:
    - matched_pairs: list of (ref_idx, cmp_idx) tuples (monotonically ordered)
    - unrecovered: list of ref indices with no match
    - extra: list of cmp indices not matched

    Cost is O(n*m) in time and memory (match matrix + DP table), measured at
    0.032s for 200x200 and 2.0s for 1600x1600 non-REASON actions. That is
    ample headroom in practice: real trajectories stay well under 200
    non-REASON actions, and a full report for such a pair builds in
    milliseconds. ``compare_segments``
    re-enters this function once per paired segment, but ``segment_by_milestones``
    partitions actions into disjoint step-index ranges, so sum(n_i*m_i) over
    segments stays strictly below n*m — the re-entry is additive, not
    multiplicative. Only trajectories an order of magnitude longer
    would justify a banded/anchored DP.
    """
    # Filter out REASON actions for alignment
    ref_non_reason = [(i, a) for i, a in enumerate(reference) if a.action_type != "REASON"]
    cmp_non_reason = [(j, a) for j, a in enumerate(compared) if a.action_type != "REASON"]

    n = len(ref_non_reason)
    m = len(cmp_non_reason)

    if n == 0 or m == 0:
        return {
            "matched_pairs": [],
            "unrecovered": [i for i, _ in ref_non_reason],
            "extra": [j for j, _ in cmp_non_reason],
        }

    def orientation_key(rows: list[tuple[int, CanonicalAction]]) -> tuple:
        # Choose one direction for DP ties, independent of which run the
        # caller names the reference. Equal matched total costs can have
        # different recall/precision weights, so a directional up/left tie
        # would otherwise still change F1 when the arguments are swapped.
        # Include the fields used by semantic_equivalent, fuzzy reduction and
        # cost weighting; source ids and step indices do not affect matching.
        return tuple((
            a.action_type, a.target, a.effect_label, compute_action_cost(a, token_rate),
            isinstance(a, _ComparisonAction), getattr(a, "_working_directory", ""),
            a.args.get("command") if isinstance(a.args.get("command"), str) else "",
        ) for _, a in rows)

    if orientation_key(cmp_non_reason) < orientation_key(ref_non_reason):
        reverse = align_trajectories(compared, reference, fuzzy_commands, token_rate)
        return {
            "matched_pairs": [(j, i) for i, j in reverse["matched_pairs"]],
            "unrecovered": reverse["extra"],
            "extra": reverse["unrecovered"],
        }

    # Precompute match matrix to avoid redundant semantic_equivalent calls
    match = [[False] * m for _ in range(n)]
    for i in range(n):
        ref_action = ref_non_reason[i][1]
        for j in range(m):
            cmp_action = cmp_non_reason[j][1]
            match[i][j] = semantic_equivalent(ref_action, cmp_action, fuzzy_commands)

    # A matched pair is credited with both actions' costs, exactly as
    # compute_alignment_metrics weighs recall and precision (counts when either
    # side has no cost data). Ties keep more pairs, then the fixed orientation
    # above makes the matching independent of the caller's reference choice.
    ref_cost = [compute_action_cost(a, token_rate) for _, a in ref_non_reason]
    cmp_cost = [compute_action_cost(a, token_rate) for _, a in cmp_non_reason]
    if sum(ref_cost) == 0 or sum(cmp_cost) == 0:
        ref_cost, cmp_cost = [1.0] * n, [1.0] * m

    def pair_value(i: int, j: int) -> tuple[float, int]:
        weight, count = dp[i - 1][j - 1]
        return weight + ref_cost[i - 1] + cmp_cost[j - 1], count + 1

    # DP table: dp[i][j] = best (matched cost, matched pairs) using
    # ref_non_reason[:i] and cmp_non_reason[:j].
    dp: list[list[tuple[float, int]]] = [[(0.0, 0)] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            best = max(dp[i - 1][j], dp[i][j - 1])
            if match[i - 1][j - 1]:
                best = max(best, pair_value(i, j))
            dp[i][j] = best

    # Backtrack to recover matched pairs (reuses precomputed match matrix)
    matched_pairs: list[tuple[int, int]] = []
    i, j = n, m
    while i > 0 and j > 0:
        if match[i - 1][j - 1] and dp[i][j] == pair_value(i, j):
            ref_idx = ref_non_reason[i - 1][0]
            cmp_idx = cmp_non_reason[j - 1][0]
            matched_pairs.append((ref_idx, cmp_idx))
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1

    matched_pairs.reverse()  # backtrack produces reverse order

    matched_ref = {p[0] for p in matched_pairs}
    matched_cmp = {p[1] for p in matched_pairs}
    unrecovered = [i for i, _ in ref_non_reason if i not in matched_ref]
    extra = [j for j, _ in cmp_non_reason if j not in matched_cmp]

    return {
        "matched_pairs": matched_pairs,
        "unrecovered": unrecovered,
        "extra": extra,
    }


# ---------------------------------------------------------------------------
# Alignment metrics
# ---------------------------------------------------------------------------

def compute_alignment_metrics(
    alignment: dict,
    reference: list[CanonicalAction],
    compared: list[CanonicalAction],
    token_rate: float = DEFAULT_TOKEN_RATE,
) -> dict:
    """Compute reference_recall, behavioral_precision, F1, overhead_ratio."""
    ref_non_reason = [a for a in reference if a.action_type != "REASON"]
    cmp_non_reason = [a for a in compared if a.action_type != "REASON"]

    reference_weight = sum(compute_action_cost(a, token_rate) for a in ref_non_reason)
    compared_weight = sum(compute_action_cost(a, token_rate) for a in cmp_non_reason)

    matched_ref_weight = sum(
        compute_action_cost(reference[i], token_rate)
        for i, _ in alignment["matched_pairs"]
    )
    matched_cmp_weight = sum(
        compute_action_cost(compared[j], token_rate)
        for _, j in alignment["matched_pairs"]
    )

    # Fall back to count-based metrics when token weights are 0
    # (e.g., Codex trajectories which lack per-action token data).
    # The fallback is JOINT: if either side lacks cost data, BOTH sides
    # switch to counts, so overhead_ratio and P/R/F1 never divide an action
    # count by a token weight (mixed units made them meaningless).
    if ((reference_weight == 0 and ref_non_reason)
            or (compared_weight == 0 and cmp_non_reason)):
        reference_weight = len(ref_non_reason)
        compared_weight = len(cmp_non_reason)
        matched_ref_weight = sum(1 for i, _ in alignment["matched_pairs"]
                                 if reference[i].action_type != "REASON")
        matched_cmp_weight = sum(1 for _, j in alignment["matched_pairs"]
                                 if compared[j].action_type != "REASON")

    recall = matched_ref_weight / reference_weight if reference_weight > 0 else 0.0
    precision = matched_cmp_weight / compared_weight if compared_weight > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    overhead = compared_weight / reference_weight if reference_weight > 0 else 0.0

    return {
        "reference_recall": round(recall, 4),
        "behavioral_precision": round(precision, 4),
        "alignment_f1": round(f1, 4),
        "overhead_ratio": round(overhead, 4),
    }


# ---------------------------------------------------------------------------
# Harmful divergence
# ---------------------------------------------------------------------------

def compute_harmful_divergence(
    extra_indices: list[int],
    compared: list[CanonicalAction],
    token_rate: float = DEFAULT_TOKEN_RATE,
    dead_end_steps: set[int] | None = None,
) -> dict:
    """Compute harmful_cost and harmful_ratio from extra actions.

    Includes failed, reverted, and dead_end_branch actions per the spec.

    When the compared side carries no cost data at all, the *ratio* switches to
    a count basis so that 0.0 keeps meaning "no harmful extras".
    ``harmful_cost`` still reports the genuine token/latency totals.
    """
    cmp_non_reason = [a for a in compared if a.action_type != "REASON"]
    compared_weight = sum(compute_action_cost(a, token_rate) for a in cmp_non_reason)
    dead_end_steps = dead_end_steps or set()

    harmful_cost_tokens = 0
    harmful_cost_latency = 0
    harmful_count = 0
    for idx in extra_indices:
        if idx < len(compared):
            a = compared[idx]
            if (a.effect_label in ("failed", "reverted")
                    or a.step_index in dead_end_steps):
                harmful_cost_tokens += a.cost.token_share
                harmful_cost_latency += a.cost.latency_ms
                harmful_count += 1

    harmful_scalar = harmful_cost_tokens + (harmful_cost_latency / 1000.0 * token_rate)
    if compared_weight == 0 and cmp_non_reason:
        # No cost data on the compared side: fall back to counts, in the same
        # spirit as compute_alignment_metrics' B24 rule but one-sided — this
        # denominator is compared-only, so there is no second side to switch.
        # Without it, "harmful extras with no token data" and "no harmful
        # extras at all" both report 0.0 and are indistinguishable.
        harmful_scalar = float(harmful_count)
        compared_weight = float(len(cmp_non_reason))
    harmful_ratio = harmful_scalar / compared_weight if compared_weight > 0 else 0.0

    return {
        "harmful_ratio": round(min(harmful_ratio, 1.0), 4),
        "harmful_cost": {
            "tokens": harmful_cost_tokens,
            "latency_ms": harmful_cost_latency,
        },
    }


# ---------------------------------------------------------------------------
# Top-level orchestrator
# ---------------------------------------------------------------------------

def _parse_anchor_files(patch_path: str | None) -> set[str] | None:
    """Extract anchor file paths from a unified diff's ``a/``/``b/`` headers.

    Returns ``None`` (un-anchored) when the patch is missing/unreadable — and
    also when it contains no recognizable ``a/ b/`` headers: an empty
    set would silently empty the target-file grounding in assign_effect_labels
    while every downstream ``if anchor_files:`` check still reported
    anchor_mode='self'. Shared by build_comparison_report and the Insight UI's
    run_comparison so the two entry points cannot drift.
    """
    if not patch_path:
        return None
    try:
        # Only the a/ b/ headers matter; a stray undecodable byte elsewhere in
        # the diff must not lose them.
        with open(patch_path, encoding="utf-8", errors="replace") as f:
            content = f.read()
    except Exception:
        return None
    anchor_files = set(re.findall(r'^[+-]{3}\s+[ab]/(.+)$', content, re.MULTILINE))
    return anchor_files or None


def empty_steps_reason(
    label: str,
    raw: dict,
    path: str,
    steps: list[dict],
) -> str | None:
    """Refusal message for a trajectory that parsed to no steps (else ``None``).

    An unrecognised JSON *object* comes back from ``load_trajectory`` with no
    ``_error`` at all, so it is the empty-steps check — not the ``_error``
    check — that keeps a non-trajectory from scoring 0.0 on every metric. Both
    entry points must apply it: ``build_comparison_report`` raises this as a
    ValueError and ``run_comparison`` renders it as an error banner with
    ``ok: False``. Shared here for the same reason ``_parse_anchor_files`` is:
    a guard that lives in only one of the two cannot stay closed.
    """
    if steps:
        return None
    # _describe_format, not a raw key lookup: nothing in the package ever
    # writes `_format`, and `_detected` is only set alongside `_error`, so the
    # old expression always degraded to 'unrecognised'.
    return (f"Could not load {label} trajectory {path!r}: no steps parsed "
            f"(detected format: {_describe_format(raw)}) "
            f"— refusing to report a zero-valued comparison.")


def build_comparison_report(
    ref_file: str,
    cmp_file: str,
    token_rate: float = DEFAULT_TOKEN_RATE,
    fuzzy_commands: bool = False,
    anchor_patch: str | None = None,
    task_id: str = "",
    ref_labels: dict[int, dict[str, str]] | None = None,
    cmp_labels: dict[int, dict[str, str]] | None = None,
) -> dict:
    """Load, canonicalize, align, and produce the full comparison report.

    Thin file-path entry point: loads/parses both trajectories and the anchor
    patch, then delegates to :func:`build_comparison_report_from_steps` (which
    the Insight UI's run_comparison also calls with pre-loaded data).

    Args:
        ref_labels, cmp_labels: Optional step-label mappings from the step
            labeler. When provided, CanonicalActions carry phase/action labels
            and divergence confidence scoring is phase-aware.

    Raises:
        ValueError: if either trajectory fails to load *or yields no steps*. A
            file that is missing, unreadable, unparseable or simply not a
            trajectory must never become a zero-valued report: ``run_batch``
            would record it as a success and fold its fabricated zeros into
            cross-task aggregate statistics. Note that an unrecognised JSON
            *object* is returned by ``load_trajectory`` with no ``_error`` at
            all, so checking ``_error`` alone is not enough — it is the
            empty-steps check that closes that door. Both entry points share
            :func:`empty_steps_reason` so neither can lose the guard; the
            Insight UI's ``run_comparison`` reports it as ``ok: False``.
    """
    from agent_trajviz.insight.loaders import load_trajectory
    from agent_trajviz.insight.parser import parse_steps

    ref_raw = load_trajectory(ref_file)
    cmp_raw = load_trajectory(cmp_file)
    ref_steps = parse_steps(ref_raw)
    cmp_steps = parse_steps(cmp_raw)
    for label, raw, path, steps in (
        ("reference", ref_raw, ref_file, ref_steps),
        ("compared", cmp_raw, cmp_file, cmp_steps),
    ):
        if isinstance(raw, dict) and raw.get("_error"):
            raise ValueError(f"Could not load {label} trajectory {path!r}: {raw['_error']}")
        reason = empty_steps_reason(label, raw, path, steps)
        if reason:
            raise ValueError(reason)

    return build_comparison_report_from_steps(
        ref_raw, cmp_raw, ref_steps, cmp_steps,
        token_rate=token_rate,
        fuzzy_commands=fuzzy_commands,
        anchor_files=_parse_anchor_files(anchor_patch),
        ref_path=ref_file,
        cmp_path=cmp_file,
        task_id=task_id,
        ref_labels=ref_labels,
        cmp_labels=cmp_labels,
    )


def build_comparison_report_from_steps(
    ref_raw: dict,
    cmp_raw: dict,
    ref_steps: list[dict],
    cmp_steps: list[dict],
    *,
    token_rate: float = DEFAULT_TOKEN_RATE,
    fuzzy_commands: bool = False,
    anchor_files: set[str] | None = None,
    ref_path: str = "",
    cmp_path: str = "",
    task_id: str = "",
    ref_labels: dict[int, dict[str, str]] | None = None,
    cmp_labels: dict[int, dict[str, str]] | None = None,
    ref_tokens_estimated: bool | None = None,
    cmp_tokens_estimated: bool | None = None,
    ref_format: str | None = None,
    cmp_format: str | None = None,
) -> dict:
    """Core comparison pipeline over already-loaded trajectories.

    Single implementation shared by build_comparison_report (file paths) and
    agent_trajviz.insight.comparison.run_comparison (pre-loaded dicts).
    *ref_tokens_estimated*/*cmp_tokens_estimated* and *ref_format*/*cmp_format*
    are the loaded runs' own estimate flags and format ids for headline usage
    accounting; when ``None`` each is read from the raw dicts.
    """
    if ref_raw.get("_otel") or cmp_raw.get("_otel"):
        raise TranscriptAlignmentUnavailable(
            "Transcript alignment is unavailable for operation-based OTLP captures. "
            "Inspect their observed token, timing and tool views instead.")
    from .milestones import (
        extract_milestones, compute_milestone_deltas,
        segment_by_milestones, compare_segments,
    )
    from .divergence import classify_divergences, compute_pattern_costs

    # Canonicalize (attach phase/action labels when available)
    ref_actions = canonicalize_steps(ref_steps, step_labels=ref_labels)
    cmp_actions = canonicalize_steps(cmp_steps, step_labels=cmp_labels)

    # Effect labeling
    assign_effect_labels(ref_actions, ref_steps, anchor_files)
    assign_effect_labels(cmp_actions, cmp_steps, anchor_files)
    ref_actions = _comparison_actions(ref_actions, ref_raw)
    cmp_actions = _comparison_actions(cmp_actions, cmp_raw)

    # Layer 1: Outcome
    ref_success = _detect_success(ref_steps)
    cmp_success = _detect_success(cmp_steps)
    ref_accounting = _runtime_accounting(ref_raw, ref_steps, estimated=ref_tokens_estimated, format_id=ref_format)
    cmp_accounting = _runtime_accounting(cmp_raw, cmp_steps, estimated=cmp_tokens_estimated, format_id=cmp_format)

    outcome = {
        "reference_success": ref_success,
        "compared_success": cmp_success,
        "reference_steps": len(ref_steps),
        "compared_steps": len(cmp_steps),
        "reference_tokens": ref_accounting["usage"]["tokens"],
        "compared_tokens": cmp_accounting["usage"]["tokens"],
        "reference_filename": os.path.basename(ref_path) if ref_path else "",
        "compared_filename": os.path.basename(cmp_path) if cmp_path else "",
        "reference_format": _describe_format(ref_raw),
        "compared_format": _describe_format(cmp_raw),
        "reference_duration_s": _session_duration_s(ref_raw),
        "compared_duration_s": _session_duration_s(cmp_raw),
        "reference_tool_calls": ref_accounting["tool_calls"],
        "compared_tool_calls": cmp_accounting["tool_calls"],
        "success_detection": "heuristic (finish marker, not task correctness)",
    }

    # Layer 2: Alignment
    alignment = align_trajectories(ref_actions, cmp_actions, fuzzy_commands, token_rate=token_rate)
    metrics = compute_alignment_metrics(alignment, ref_actions, cmp_actions, token_rate)

    # Determine target files for milestone grounding
    from agent_trajviz.insight.diagnostics import identify_target_files
    def _norm(p):
        return os.path.normpath(p) if p else p
    milestone_targets: set[str] | None
    if anchor_files:
        milestone_targets = {_norm(f) for f in anchor_files}
    else:
        ref_targets = {_norm(f) for f in identify_target_files(ref_steps)}
        cmp_targets = {_norm(f) for f in identify_target_files(cmp_steps)}
        milestone_targets = ref_targets | cmp_targets if (ref_targets or cmp_targets) else None

    # Milestones
    ref_milestones = extract_milestones(ref_actions, target_files=milestone_targets, steps=ref_steps)
    cmp_milestones = extract_milestones(cmp_actions, target_files=milestone_targets, steps=cmp_steps)
    milestone_deltas = compute_milestone_deltas(ref_milestones, cmp_milestones)

    ref_segments = segment_by_milestones(ref_actions, ref_milestones)
    cmp_segments = segment_by_milestones(cmp_actions, cmp_milestones)
    segment_result = compare_segments(
        ref_segments, cmp_segments, ref_milestones, cmp_milestones,
        ref_actions, cmp_actions, token_rate,
    )

    # Layer 3: Divergence
    extra_actions = [cmp_actions[j] for j in alignment["extra"] if j < len(cmp_actions)]
    matched_actions = [cmp_actions[j] for _, j in alignment["matched_pairs"] if j < len(cmp_actions)]
    patterns = classify_divergences(extra_actions, matched_actions, cmp_actions,
                                     matched_pairs=alignment["matched_pairs"],
                                     anchor_files=anchor_files,
                                     reference_actions=ref_actions)
    compute_pattern_costs(patterns, token_rate)

    # Collect dead_end_branch steps for harmful divergence
    dead_end_steps: set[int] = set()
    for p in patterns:
        if p.get("type") == "dead_end_branch":
            dead_end_steps.update(p.get("steps", []))
    harmful = compute_harmful_divergence(
        alignment["extra"], cmp_actions, token_rate, dead_end_steps)

    # Anchor mode and notes
    anchor_mode = "external" if anchor_files else "self"
    notes = []

    # Check outcome divergence
    if anchor_mode == "self" and (ref_success != cmp_success):
        notes.append(
            "Warning: runs produced different outcomes. Unanchored Layer 2 metrics are "
            "informational (behavioral similarity), not evaluative (quality). Consider "
            "using --anchor-patch for grounded comparison."
        )
    # Check patch-content divergence (same outcome but different files modified)
    if anchor_mode == "self" and ref_success == cmp_success:
        ref_write_targets = {a.target for a in ref_actions
                            if a.action_type == "FILE_WRITE" and a.effect_label == "survived"}
        cmp_write_targets = {a.target for a in cmp_actions
                            if a.action_type == "FILE_WRITE" and a.effect_label == "survived"}
        if ref_write_targets != cmp_write_targets and (ref_write_targets or cmp_write_targets):
            notes.append(
                "Warning: runs produced different patches (different files modified). "
                "Unanchored Layer 2 metrics are informational. Consider using --anchor-patch."
            )
    notes.append("This comparison is observational for one task pair.")
    notes.append("Headline step counts include all loaded source rows. Copied context is excluded from headline token and tool-call counts.")
    notes.append("Token counts are known recorded usage subtotals. Estimates are excluded; partial or missing usage means a subtotal can be incomplete.")
    for label, accounting in (("Reference", ref_accounting), ("Compared", cmp_accounting)):
        usage = accounting["usage"]
        notes.append(f"{label} token coverage: {usage['observed']} known, {usage['partial']} partial, "
                     f"{usage['missing']} missing; {accounting['copied_steps']} copied source rows excluded.")
    notes.append("File paths inside a recorded session working directory are compared relative to that directory; "
                 "other paths retain their existing identity.")
    notes.append("Patterns are not promoted to general knowledge until confirmed across tasks.")

    # Determine agent names from metadata
    ref_agent = ref_raw.get("metadata", {}).get("generator_name", "reference") if isinstance(ref_raw.get("metadata"), dict) else "reference"
    cmp_agent = cmp_raw.get("metadata", {}).get("generator_name", "compared") if isinstance(cmp_raw.get("metadata"), dict) else "compared"

    # Anchor analysis (only when externally anchored)
    anchor_analysis = None
    if anchor_mode == "external" and anchor_files:
        from .anchor import compute_anchor_analysis
        anchor_analysis = compute_anchor_analysis(
            ref_actions, cmp_actions, anchor_files)

    # Evaluation layers (compute_eval_layers reads only patterns and
    # anchor_analysis; the old throwaway alignment dict was never consumed)
    from .eval_layers import compute_eval_layers
    eval_layers = compute_eval_layers(patterns, anchor_analysis)

    # Confidence badges
    confidence = {
        "alignment": "informational" if (anchor_mode == "self" and ref_success != cmp_success) else "heuristic",
        "milestones": "anchored" if anchor_files else "heuristic",
        "segments": "heuristic",
        "divergence": "heuristic",
        "outcome": "heuristic",
    }

    return {
        "task_id": task_id,
        "reference_agent": ref_agent,
        "compared_agent": cmp_agent,
        "outcome": outcome,
        "headline_usage_coverage": {
            side: {"known": accounting["usage"]["observed"], "partial": accounting["usage"]["partial"],
                   "missing": accounting["usage"]["missing"], "copied_source_rows": accounting["copied_steps"]}
            for side, accounting in (("reference", ref_accounting), ("compared", cmp_accounting))
        },
        "alignment": {**metrics, **harmful},
        "milestones": milestone_deltas,
        "ref_milestones": ref_milestones,
        "cmp_milestones": cmp_milestones,
        "segments": segment_result,
        "patterns": patterns,
        "anchor_mode": anchor_mode,
        "anchor_analysis": anchor_analysis,
        "eval_layers": eval_layers,
        "confidence": confidence,
        "evidence_level": "single_pair_hypothesis",
        "notes": notes,
    }


def _detect_success(steps: list[dict]) -> bool:
    """Heuristic: run succeeded if the last assistant step has finish=stop/end_turn.

    This is a parser-level heuristic, not grounded in tests, patch correctness,
    or task completion. It detects whether the agent reached a normal stopping
    point (as opposed to crashing, timing out, or being interrupted). A run
    can return True here and still have produced an incorrect patch. The outcome
    field in the report should be interpreted as "agent completed normally," not
    "agent solved the task correctly."
    """
    for s in reversed(steps):
        if s.get("role") == "assistant":
            return s.get("finish") in ("stop", "end_turn")
    return False
