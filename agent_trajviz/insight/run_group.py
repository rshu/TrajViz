"""N-run scorecard + behavioral comparison for the same task.

Phase 1 — per-run metrics side-by-side.
Phase 2 — all-pairs alignment F1, consensus vs unique actions/files, tool /
skill coverage, and waste patterns relative to a baseline (first successfully
loaded run).
"""

from __future__ import annotations

import html
import math
import os
import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from agent_trajviz.i18n import attrs as _ui_attrs, text as _ui

from agent_trajviz.converge.alignment import (
    _detect_success,
    _runtime_accounting,
    align_trajectories,
    compute_alignment_metrics,
)
from agent_trajviz.converge.canonical import (
    CanonicalAction,
    _normalize_target,
    _comparison_actions,
    _ComparisonAction,
    assign_effect_labels,
    canonicalize_steps,
)
from agent_trajviz.converge.divergence import classify_divergences
from agent_trajviz.converge.rendering import headline_token_bound
from agent_trajviz.converge.labels import PATTERN_LABELS as _PATTERN_LABELS
from agent_trajviz.insight.context_usage import (
    context_pressure_series,
    context_pressure_stats,
)
from agent_trajviz.insight.metrics import recorded_wall_clock
from agent_trajviz.insight.loaders import FORMAT_LABELS, detect_format, load_trajectory
from agent_trajviz.insight.metrics import build_message_metrics, compute_metrics
from agent_trajviz.insight.parser import parse_steps
from agent_trajviz.plugins import format_label
from agent_trajviz.tool_vocab import parse_skill_name as _parse_skill_name

logger = logging.getLogger(__name__)


def _file_path(entry: Any) -> str | None:
    """Normalize a Gradio File value (str, file-like, or None) to a path."""
    if entry is None:
        return None
    if isinstance(entry, str):
        return entry
    name = getattr(entry, "name", None)
    return name if isinstance(name, str) and name else None


def normalize_run_paths(files: Any) -> list[str]:
    """Flatten Gradio single/multi file uploads into unique path strings."""
    if files is None:
        return []
    if not isinstance(files, (list, tuple)):
        files = [files]
    paths: list[str] = []
    seen: set[str] = set()
    for entry in files:
        path = _file_path(entry)
        if not path or path in seen:
            continue
        seen.add(path)
        paths.append(path)
    return paths


def default_run_label(path: str) -> str:
    """Short label from basename without extension."""
    base = os.path.basename(path)
    stem, _ext = os.path.splitext(base)
    return stem or base


def _run_model(raw: dict) -> str:
    md = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    model = md.get("model")
    return model if isinstance(model, str) else ""


@dataclass(frozen=True)
class LoadedRun:
    """A run already loaded and parsed, for :func:`build_run_group_scorecard`: no file is read.

    ``raw`` is the converted export (``{}`` for steps built by the caller, or
    ``{"_error": message}`` for a run that could not be read); ``format`` its
    format id; ``tokens_estimated`` the run's own estimate flag, which its raw
    may not record (``None`` when unknown).
    """

    path: str
    raw: dict
    steps: list[dict] | None = None
    format: str | None = None
    tokens_estimated: bool | None = None


def loaded_run(run: Any) -> LoadedRun:
    """A loaded ``agent_trajviz.Trajectory`` as a :class:`LoadedRun` (nothing is re-read)."""
    return LoadedRun(run.source or "", run.raw, run.steps, run.format, run.tokens_estimated)


def load_run(path: str, format_hint: str | None = None) -> LoadedRun:
    """*path* read with the public ``agent_trajviz.load`` (registered formats included).

    A file that cannot be read becomes a run carrying the error, which the
    scorecard shows as an error row.
    """
    from agent_trajviz.api import FORMATS, load
    from agent_trajviz.errors import LoadError

    try:
        return loaded_run(load(path, format=format_hint if format_hint in FORMATS else None))
    except LoadError as exc:
        return LoadedRun(path, {"_error": str(exc)})


def _distinct_run_ids(entries: list[tuple[str, dict]], formats: Sequence[str | None] | None = None) -> list[str]:
    """Run ids for ``(path, raw)`` pairs: the file stem, made distinct by content.

    Comparing one task across harnesses is the common case, and those files
    share a stem. Uploads arrive under temporary directories, so the original
    folder (often the harness name) is gone, and a bare stem plus a numeric
    suffix left columns like ``x`` / ``x-2`` that nobody could attribute. When
    stems collide, the detected format says which run is which; when that
    collides too (one format, several models), the model does. Any remaining
    duplicate still gets the numeric suffix where ids are assigned.
    """
    stems = [default_run_label(path) or "run" for path, _ in entries]
    stem_counts = Counter(stems)
    known = list(formats) if formats is not None else [None] * len(entries)
    ids: list[str] = []
    for (_, raw), stem, fmt in zip(entries, stems, known, strict=True):
        if stem_counts[stem] > 1 and isinstance(raw, dict) and "_error" not in raw:
            fmt = fmt or detect_format(raw)
            ids.append(f"{stem} · {format_label(fmt)}")
        else:
            ids.append(stem)
    id_counts = Counter(ids)
    out: list[str] = []
    for (_, raw), rid in zip(entries, ids, strict=True):
        if id_counts[rid] > 1 and isinstance(raw, dict):
            model = _run_model(raw)
            if model:
                rid = f"{rid} · {model}"
        out.append(rid)
    return out


def _action_signature(action: CanonicalAction) -> tuple[str, str] | None:
    """Stable (type, target) key for action coverage.

    Skips REASON, empty targets, and FILE_READ/FILE_WRITE (those belong in
    file coverage with read/write counts).
    """
    if action.action_type in ("", "REASON", "FILE_READ", "FILE_WRITE"):
        return None
    target = (action.target or "").strip()
    if not target and action.action_type != "AGENT_SPAWN":
        return None
    if action.action_type == "AGENT_SPAWN":
        return ("AGENT_SPAWN", "*")
    return (action.action_type, target)


def _file_touch_map(actions: list[CanonicalAction]) -> dict[str, dict[str, int]]:
    """path → {read, write} counts for one run's canonical file actions."""
    touches: dict[str, dict[str, int]] = {}
    for action in actions:
        if action.action_type not in ("FILE_READ", "FILE_WRITE") or not action.target:
            continue
        key = _normalize_target(action.target)
        if not key or key == ".":
            continue
        cell = touches.setdefault(key, {"read": 0, "write": 0})
        if action.action_type == "FILE_READ":
            cell["read"] += 1
        else:
            cell["write"] += 1
    return touches


def _unify_path_keys(paths: Sequence[str], *, exact_paths: set[str] | None = None) -> dict[str, str]:
    """Collapse relative vs absolute aliases onto the longer absolute path."""
    ordered = sorted(
        paths,
        key=lambda path: (0 if str(path).startswith("/") else 1, -len(str(path)), path),
    )
    reps: list[str] = []
    mapping: dict[str, str] = {}
    exact = exact_paths or set()
    for path in ordered:
        matches = [rep for rep in reps
                   if path == rep or (path not in exact and rep not in exact
                                      and (rep.endswith("/" + path) or path.endswith("/" + rep)))]
        # Merge only an unambiguous alias. A relative path matching several
        # absolute ones (every package has an `__init__.py`) used to be merged
        # into whichever came first, attributing one file's touches to another.
        if len(matches) == 1:
            mapping[path] = matches[0]
        else:
            reps.append(path)
            mapping[path] = path
    return mapping


def _merge_touch_aliases(
    touch_by_run: dict[str, dict[str, dict[str, int]]],
    run_ids: Sequence[str],
    *,
    exact_paths: set[str] | None = None,
) -> dict[str, dict[str, dict[str, int]]]:
    all_paths: set[str] = set()
    for touches in touch_by_run.values():
        all_paths.update(touches)
    alias = _unify_path_keys(all_paths, exact_paths=exact_paths)
    merged: dict[str, dict[str, dict[str, int]]] = {rid: {} for rid in run_ids}
    for rid in run_ids:
        for path, cell in (touch_by_run.get(rid) or {}).items():
            key = alias.get(path, path)
            dest = merged[rid].setdefault(key, {"read": 0, "write": 0})
            dest["read"] += int(cell.get("read") or 0)
            dest["write"] += int(cell.get("write") or 0)
    return merged


def _row_read_runs(row: dict, ids: Sequence[str]) -> list[str]:
    cells = row.get("cells") or {}
    return [
        rid for rid in ids
        if int((cells.get(rid) or {}).get("read") or 0) > 0
    ]


def _short_path(path: str, limit: int = 56) -> str:
    base = os.path.basename(path) or path
    if len(path) <= limit:
        return path
    if len(base) + 3 >= limit:
        return "…" + base[-(limit - 1) :]
    return "…" + path[-(limit - 1) :]


def _path_parts(path: str) -> list[str]:
    text = _normalize_target(str(path) or "")
    if not text or text == ".":
        return []
    return [part for part in text.split("/") if part and part != "."]


def _user_home_prefix(parts: Sequence[str]) -> list[str]:
    """``/home/<user>``, ``/Users/<user>``, or WSL ``/mnt/<drive>/…`` home."""
    segs = list(parts)
    if len(segs) >= 3 and segs[0] in ("home", "Users"):
        return segs[:2]
    if len(segs) >= 5 and segs[0] == "mnt" and segs[2] in ("Users", "home"):
        return segs[:4]
    if len(segs) >= 3 and segs[0] == "mnt":
        return segs[:2]
    return []


def _drop_fs_root(parts: list[str]) -> list[str]:
    prefix = _user_home_prefix(parts)
    return parts[len(prefix) :] if prefix else parts


def _shared_home_label(paths: Sequence[str]) -> tuple[str, str]:
    """Label/full path for a unique user home, else empty."""
    homes = [prefix for prefix in (_user_home_prefix(_path_parts(path)) for path in paths) if prefix]
    if not homes or any(prefix != homes[0] for prefix in homes):
        return "", ""
    label = "/".join(homes[0])
    return label, "/" + label


def _folder_parent_index(paths: Sequence[str]) -> dict[str, list[tuple[str, ...]]]:
    """Map each folder name to the parent paths it appears under (anchored files only)."""
    seen: dict[str, set[tuple[str, ...]]] = {}
    for path in paths:
        parts = _path_parts(path)
        if not _user_home_prefix(parts):
            continue
        acc: list[str] = []
        for folder in _drop_fs_root(parts)[:-1]:
            parent = tuple(acc)
            seen.setdefault(folder, set()).add(parent)
            acc.append(folder)
    return {name: sorted(parents) for name, parents in seen.items()}


def _display_path_parts(
    path: str,
    folder_index: dict[str, list[tuple[str, ...]]],
) -> list[str]:
    """Home-relative parts, grafting relative ``src/…`` under a unique folder if needed."""
    raw = _path_parts(path)
    parts = _drop_fs_root(raw)
    if not parts:
        return raw[-1:] or [str(path)]
    if _user_home_prefix(raw) or len(parts) < 2:
        return parts
    parents = folder_index.get(parts[0]) or []
    if len(parents) != 1:
        return parts
    return list(parents[0]) + parts


def _empty_tree_node(name: str = "") -> dict:
    return {"name": name, "dirs": {}, "files": []}


def _file_tree_from_rows(rows: Sequence[dict]) -> dict:
    paths = [str(row.get("path") or "") for row in rows]
    folder_index = _folder_parent_index(paths)
    tree = _empty_tree_node()
    for row in rows:
        parts = _display_path_parts(str(row.get("path") or ""), folder_index)
        if not parts:
            tree["files"].append({**row, "name": str(row.get("path") or "")})
            continue
        node = tree
        for folder in parts[:-1]:
            node = node["dirs"].setdefault(folder, _empty_tree_node(folder))
        node["files"].append({**row, "name": parts[-1]})
    return tree


def _collect_tree_files(node: dict, prefix: list[str] | None = None) -> list[tuple[str, dict]]:
    prefix = list(prefix or [])
    out: list[tuple[str, dict]] = []
    for name, child in sorted((node.get("dirs") or {}).items()):
        out.extend(_collect_tree_files(child, prefix + [name]))
    for row in node.get("files") or []:
        rel = "/".join(prefix + [str(row.get("name") or row.get("path") or "")])
        out.append((rel, row))
    return out


def _short_label(text: str, limit: int = 56) -> str:
    """Truncate a non-path key without stripping namespace prefixes."""
    if len(text) <= limit:
        return text
    return "…" + text[-(limit - 1) :]


def _fmt_signature(sig: tuple[str, str]) -> str:
    atype, target = sig
    if atype == "AGENT_SPAWN":
        return "AGENT_SPAWN"
    short = target if len(target) <= 64 else target[:61] + "…"
    return f"{atype}({short})"


def extract_capability_usage(steps: list[dict]) -> dict[str, Counter[str]]:
    """Count tools and skill triggers from parsed steps.

    - ``tools``: all tool names (includes MCP and Skill as tool types)
    - ``skills``: skill ids from Skill-tool invocations
    """
    tools: Counter[str] = Counter()
    skills: Counter[str] = Counter()
    for step in steps:
        for tc in step.get("tool_calls") or []:
            if not isinstance(tc, dict):
                continue
            name = str(tc.get("tool_name") or "").strip()
            if not name or name == "?":
                continue
            tools[name] += 1
            skill = _parse_skill_name(name, tc.get("input"))
            if skill:
                skills[skill] += 1
    return {"tools": tools, "skills": skills}


def _coverage_kind(n_runs: int, thresh: int) -> str:
    if n_runs >= thresh:
        return "consensus"
    if n_runs == 1:
        return "unique"
    return "partial"


_KIND_RANK = {"consensus": 0, "partial": 1, "unique": 2}
_ACTION_MATRIX_PREVIEW = 60
_RUN_PALETTE = 6


def _run_class(index: int) -> str:
    return f"rg-run-{int(index) % _RUN_PALETTE}"


def _run_swatch_html(index: int, label: str, extra_class: str = "rg-legend-run", *,
                     compact: bool = False, caption_html: str | None = None,
                     label_message: tuple[str, dict] | None = None) -> str:
    escaped = html.escape(str(label), quote=True)
    title = f" title='{escaped}' aria-label='{escaped}'"
    caption_attrs = ""
    if label_message is not None:
        template, params = label_message
        # One owned attribute per node: the swatch owns its hover text; its
        # caption supplies the accessible name, with literal run data as args.
        title = " " + _ui_attrs(template, **params)
        caption_attrs = " role='img' " + _ui_attrs(template, attribute="aria-label", **params)
    style = " style='min-width:0;max-width:100%;overflow:hidden;'" if compact else ""
    caption = escaped if caption_html is None else caption_html
    text = (f"<span{caption_attrs} style='min-width:0;max-width:100%;white-space:normal;word-break:break-word;"
            "display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;line-height:1.25;'>"
            + caption + "</span>") if compact else caption
    if caption_attrs and not compact:
        text = f"<span{caption_attrs}>{caption}</span>"
    return (
        f"<span class='{extra_class} {_run_class(index)}'{title}{style}>"
        f"<span class='rg-run-swatch' aria-hidden='true'></span>"
        f"{text}</span>"
    )


_TOOL_MATRIX_PREVIEW = 50
_SKILL_MATRIX_PREVIEW = 40


def _build_count_matrix(
    counts_by_run: dict[str, Counter[str]],
    run_ids: list[str],
    thresh: int,
) -> tuple[list[dict], int]:
    """Build presence/count matrix rows for string keys across runs."""
    key_counts: Counter[str] = Counter()
    for rid in run_ids:
        for key in counts_by_run.get(rid, ()):
            key_counts[key] += 1
    rows: list[dict] = []
    for key, n_runs in key_counts.items():
        cells: dict[str, dict] = {}
        for rid in run_ids:
            count = int(counts_by_run.get(rid, Counter()).get(key, 0))
            cells[rid] = {"present": count > 0, "count": count}
        rows.append(
            {
                "key": key,
                "short": _short_label(key, limit=64),
                "kind": _coverage_kind(n_runs, thresh),
                "n_runs": n_runs,
                "cells": cells,
            }
        )
    rows.sort(key=lambda r: (_KIND_RANK[r["kind"]], -r["n_runs"], r["key"].lower()))
    return rows, len(rows)


def _finite_number(value: Any) -> bool:
    return ((isinstance(value, int) and not isinstance(value, bool))
            or (isinstance(value, float) and math.isfinite(value)))


def build_run_scorecard_row(
    raw: dict,
    *,
    path: str = "",
    label: str | None = None,
    run_id: str | None = None,
    steps: list[dict] | None = None,
    fmt: str | None = None,
    tokens_estimated: bool | None = None,
) -> dict:
    """Compute one scorecard row from an already-loaded trajectory dict (*fmt*: its known format)."""
    if "_error" in raw:
        return {
            "run_id": run_id or default_run_label(path) or "run",
            "label": label or default_run_label(path) or "run",
            "path": path,
            "error": str(raw.get("_error") or "load failed"),
            "finished": False,
            "steps": None,
            "wall_clock_s": None,
            "wall_clock_fmt": "—",
            "tokens": None,
            "tool_calls": None,
            "tool_success_pct": None,
            "peak_occupancy": None,
            "peak_pct": None,
            "compactions": None,
            "format": None,
        }

    if steps is None:
        steps = parse_steps(raw)
    message_rows = build_message_metrics(steps)
    metrics = compute_metrics(steps, raw, message_rows=message_rows)
    wall_s, wall_fmt = recorded_wall_clock(steps, raw)
    pressure_series = context_pressure_series(steps, raw=raw)
    pressure = context_pressure_stats(pressure_series)
    has_context = any(agent.get("points") for agent in pressure_series.get("agents", []))
    success_rate = metrics.get("tool_success_rate")
    fmt = fmt or detect_format(raw)
    # Match pairwise comparison even for snapshots with no estimate marker in raw.
    usage = _runtime_accounting(raw, steps, estimated=tokens_estimated, format_id=fmt)["usage"]
    bound = headline_token_bound({"known": usage["observed"], "partial": usage["partial"], "missing": usage["missing"]})
    rid = run_id or default_run_label(path) or "run"
    return {
        "run_id": rid,
        "label": label or rid,
        "path": path,
        "error": None,
        "finished": bool(_detect_success(steps)),
        "steps": int(metrics.get("total_steps") or 0),
        "wall_clock_s": wall_s,
        "wall_clock_fmt": wall_fmt,
        "tokens": usage["tokens"] if bound != "unrecorded" else None,
        "token_bound": bound,
        "tool_calls": int(metrics.get("tool_call_count") or 0),
        # Calls can be recorded while their outcomes are unavailable. Preserve
        # the metrics layer's abstention rather than inventing a 0% rate.
        "tool_success_pct": float(success_rate) if _finite_number(success_rate)
                            and int(metrics.get("tool_call_count") or 0) > 0 else None,
        "peak_occupancy": int(pressure["peak_occupancy"]) if has_context else None,
        "peak_pct": pressure.get("peak_pct") if has_context else None,
        "compactions": int(pressure["compaction_count"]) if has_context else None,
        "format": fmt if fmt != "unknown" else None,
    }


def _pair_f1(
    ref_actions: list[CanonicalAction],
    cmp_actions: list[CanonicalAction],
    *,
    fuzzy: bool = False,
) -> float:
    ref_has = any(a.action_type != "REASON" for a in ref_actions)
    cmp_has = any(a.action_type != "REASON" for a in cmp_actions)
    if not ref_has and not cmp_has:
        return 1.0
    alignment = align_trajectories(ref_actions, cmp_actions, fuzzy_commands=fuzzy)
    metrics = compute_alignment_metrics(alignment, ref_actions, cmp_actions)
    return float(metrics.get("alignment_f1") or 0.0)


def _consensus_threshold(n: int) -> int:
    """Signatures in at least this many runs count as consensus."""
    if n <= 1:
        return 1
    return max(2, math.ceil(n / 2))


def build_behavioral_comparison(
    runs: list[dict],
    *,
    fuzzy: bool = False,
) -> dict:
    """All-pairs F1, consensus/unique signatures, baseline-relative patterns.

    Each ``runs`` entry needs ``run_id``, ``label``, and ``actions``
    (list[CanonicalAction]). Optional ``steps`` enables tool / skill
    coverage matrices. Baseline is the first run.
    """
    if len(runs) < 2:
        return {}

    ids = [r["run_id"] for r in runs]
    labels = {r["run_id"]: r["label"] for r in runs}
    actions_by_id = {r["run_id"]: r["actions"] for r in runs}
    baseline_id = ids[0]

    # All-pairs F1 matrix (symmetric; diagonal = 1)
    matrix: dict[str, dict[str, float]] = {i: {} for i in ids}
    for i, a in enumerate(ids):
        matrix[a][a] = 1.0
        for b in ids[i + 1 :]:
            f1 = _pair_f1(actions_by_id[a], actions_by_id[b], fuzzy=fuzzy)
            matrix[a][b] = f1
            matrix[b][a] = f1

    # Consensus / unique on action signatures and files
    sig_counts_by_run: dict[str, Counter[tuple[str, str]]] = {rid: Counter() for rid in ids}
    for rid, actions in actions_by_id.items():
        for action in actions:
            sig = _action_signature(action)
            if sig is not None:
                sig_counts_by_run[rid][sig] += 1

    touch_by_run = _merge_touch_aliases(
        {rid: _file_touch_map(actions_by_id[rid]) for rid in ids},
        ids,
        exact_paths={_normalize_target(action.target) for actions in actions_by_id.values() for action in actions
                     if isinstance(action, _ComparisonAction) and action.action_type in {"FILE_READ", "FILE_WRITE"}},
    )
    sig_counts: Counter[tuple[str, str]] = Counter()
    for rid in ids:
        for sig in sig_counts_by_run[rid]:
            sig_counts[sig] += 1

    all_paths: set[str] = set()
    for touches in touch_by_run.values():
        all_paths.update(touches)

    thresh = _consensus_threshold(len(ids))

    # Action coverage matrix (type + target × runs)
    action_rows: list[dict] = []
    for sig, n_runs in sig_counts.items():
        atype, target = sig
        cells: dict[str, dict] = {}
        for rid in ids:
            count = int(sig_counts_by_run[rid].get(sig, 0))
            cells[rid] = {"present": count > 0, "count": count}
        action_rows.append(
            {
                "type": atype,
                "target": target,
                "short_target": _short_path(target, limit=48) if target != "*" else "",
                "label": _fmt_signature(sig),
                "kind": _coverage_kind(n_runs, thresh),
                "n_runs": n_runs,
                "cells": cells,
            }
        )
    action_rows.sort(
        key=lambda r: (_KIND_RANK[r["kind"]], -r["n_runs"], r["type"], r["target"]),
    )

    file_rows: list[dict] = []
    for path in all_paths:
        cells_f: dict[str, dict[str, int]] = {}
        n_runs = 0
        for rid in ids:
            cell = touch_by_run[rid].get(path)
            if cell and (cell.get("read") or cell.get("write")):
                cells_f[rid] = {
                    "read": int(cell.get("read") or 0),
                    "write": int(cell.get("write") or 0),
                }
                n_runs += 1
            else:
                cells_f[rid] = {"read": 0, "write": 0}
        file_rows.append(
            {
                "path": path,
                "short": _short_path(path),
                "kind": _coverage_kind(n_runs, thresh),
                "n_runs": n_runs,
                "cells": cells_f,
            }
        )

    file_rows.sort(key=lambda r: (_KIND_RANK[r["kind"]], -r["n_runs"], r["path"]))

    # Tools / skills from parsed steps (when available)
    usage_by_run = {r["run_id"]: extract_capability_usage(r.get("steps") or []) for r in runs}
    tool_counts = {rid: usage_by_run[rid]["tools"] for rid in ids}
    skill_counts = {rid: usage_by_run[rid]["skills"] for rid in ids}
    tool_matrix, tool_total = _build_count_matrix(tool_counts, ids, thresh)
    skill_matrix, skill_total = _build_count_matrix(skill_counts, ids, thresh)

    # Waste patterns: each non-baseline run vs baseline alignment extras
    patterns_by_run: dict[str, list[dict]] = {baseline_id: []}
    base_actions = actions_by_id[baseline_id]
    for rid in ids:
        if rid == baseline_id:
            continue
        cmp_actions = actions_by_id[rid]
        alignment = align_trajectories(base_actions, cmp_actions, fuzzy_commands=fuzzy)
        matched_cmp = {j for _, j in alignment["matched_pairs"]}
        extras = [cmp_actions[j] for j in alignment["extra"] if j < len(cmp_actions)]
        matched_actions = [cmp_actions[j] for j in sorted(matched_cmp) if j < len(cmp_actions)]
        patterns = classify_divergences(
            extras,
            matched_actions,
            cmp_actions,
            matched_pairs=alignment["matched_pairs"],
            reference_actions=base_actions,
        )
        by_type: Counter[str] = Counter()
        for p in patterns:
            by_type[p.get("type") or "unknown"] += 1
        patterns_by_run[rid] = [
            {
                "type": ptype,
                "label": _PATTERN_LABELS.get(ptype, ptype),
                "count": count,
            }
            for ptype, count in by_type.most_common()
        ]

    return {
        "run_ids": ids,
        "labels": labels,
        "baseline_run_id": baseline_id,
        "similarity": matrix,
        "consensus_threshold": thresh,
        "action_matrix": action_rows,
        "action_matrix_total": len(action_rows),
        "file_matrix": file_rows,
        "file_matrix_total": len(file_rows),
        "tool_matrix": tool_matrix,
        "tool_matrix_total": tool_total,
        "skill_matrix": skill_matrix,
        "skill_matrix_total": skill_total,
        "patterns_vs_baseline": patterns_by_run,
    }


def build_run_group_scorecard(
    paths: Sequence[str | LoadedRun],
    *,
    labels: list[str] | None = None,
    format_hint: str | None = None,
    fuzzy: bool = False,
    baseline_raw: dict | LoadedRun | None = None,
    baseline_label: str | None = None,
) -> dict:
    """Load N trajectories, scorecard rows, and behavioral comparison.

    When ``baseline_raw`` is provided (e.g. the Overview trajectory), it is
    always the first run and the baseline for waste patterns. Uploaded
    ``paths`` are additional comparison runs — only one upload is required
    in that case.

    A :class:`LoadedRun` in *paths* is used as loaded (*format_hint* does not
    apply to it). Returns ``{"rows", "behavior", "timeline_runs", "ok", "error"}``.
    """
    paths = list(paths or [])
    baseline_steps: list[dict] | None = None
    baseline_format: str | None = None
    baseline_estimated: bool | None = None
    baseline_src = ""
    if isinstance(baseline_raw, LoadedRun):
        # Already loaded (any format, even one the converters do not know): no re-parse.
        baseline_steps, baseline_format, baseline_src = baseline_raw.steps, baseline_raw.format, baseline_raw.path
        baseline_estimated = baseline_raw.tokens_estimated
        has_baseline = bool(baseline_steps) and "_error" not in baseline_raw.raw
        baseline_raw = baseline_raw.raw
    else:
        has_baseline = bool(isinstance(baseline_raw, dict) and baseline_raw and "_error" not in baseline_raw)
        if has_baseline:
            baseline_src = str(baseline_raw.get("_source_path") or "")
    # Need ≥2 runs total: baseline+≥1 path, or ≥2 paths with no baseline
    min_paths = 1 if has_baseline else 2
    if not has_baseline and not paths:
        return {
            "rows": [],
            "behavior": None,
            "timeline_runs": [],
            "ok": False,
            "error": (
                "Load a trajectory in Overview (baseline), then upload at least "
                "one more run — or upload two or more trajectories here."
            ),
        }
    if len(paths) < min_paths:
        if has_baseline:
            return {
                "rows": [],
                "behavior": None,
                "timeline_runs": [],
                "ok": False,
                "error": ("Upload at least one comparison trajectory (Overview is already included as the baseline)."),
            }
        return {
            "rows": [],
            "behavior": None,
            "timeline_runs": [],
            "ok": False,
            "error": "Upload at least two trajectories to build a run-group scorecard.",
        }

    rows: list[dict] = []
    loaded_runs: list[dict] = []
    used_ids: set[str] = set()
    timeline_labels: dict[str, dict] = {}

    def _append_raw(
        raw: dict,
        *,
        path: str,
        label: str | None,
        prefer_id: str | None = None,
        steps: list[dict] | None = None,
        fmt: str | None = None,
        tokens_estimated: bool | None = None,
    ) -> None:
        base_id = prefer_id or default_run_label(path) or f"run-{len(used_ids) + 1}"
        run_id = base_id
        suffix = 2
        while run_id in used_ids:
            run_id = f"{base_id}-{suffix}"
            suffix += 1
        used_ids.add(run_id)

        if "_error" in raw:
            rows.append(
                build_run_scorecard_row(
                    raw,
                    path=path,
                    label=label or run_id,
                    run_id=run_id,
                )
            )
            return

        def _error_row(message: str) -> None:
            rows.append(build_run_scorecard_row({"_error": message}, path=path,
                                                label=label or run_id, run_id=run_id))

        if raw.get("_otel"):
            _error_row("Transcript-based run comparison is unavailable for operation-based OTLP captures.")
            return

        try:
            if steps is None:
                steps = parse_steps(raw)
            if not steps:
                # An unrecognised JSON object reaches here with no `_error` and
                # no steps; scoring it as a run gave it 0 of everything and
                # every "lowest" flag. Same guard as the comparison report.
                detected = detect_format(raw)
                _error_row(
                    "no trajectory steps found (detected format: "
                    f"{FORMAT_LABELS.get(detected, detected)})"
                )
                return
            row = build_run_scorecard_row(
                raw,
                path=path,
                label=label or run_id,
                run_id=run_id,
                steps=steps,
                fmt=fmt,
                tokens_estimated=tokens_estimated,
            )
            actions = canonicalize_steps(steps)
            assign_effect_labels(actions, steps, None)
            actions = _comparison_actions(actions, raw)
        except Exception as exc:  # noqa: BLE001 — one run must not sink the scorecard
            logger.exception("could not analyse run %s", run_id)
            _error_row(f"could not be analysed ({type(exc).__name__})")
            return
        rows.append(row)
        loaded_runs.append(
            {
                "run_id": run_id,
                "label": row["label"],
                "actions": actions,
                "steps": steps,
            }
        )

    # Load everything first, so run ids can be made distinct by content.
    uploads = [
        (p.path, p.raw, p.steps, p.format) if isinstance(p, LoadedRun)
        else (p, load_trajectory(p, format_hint=format_hint), None, None)
        for p in paths
    ]
    src = baseline_src if has_baseline else ""
    entries = ([(src or "overview", baseline_raw)] if has_baseline else []) + [(p, r) for p, r, _, _ in uploads]
    formats = ([baseline_format] if has_baseline else []) + [fmt for *_, fmt in uploads]
    run_ids = _distinct_run_ids(entries, formats)

    if has_baseline:
        # The baseline is always first in `entries`; pop its id unconditionally
        # so the uploads stay aligned with theirs.
        computed_id = run_ids.pop(0)
        baseline_id = computed_id if src else "overview"
        if baseline_label:
            blabel = baseline_label
        elif src:
            blabel = f"{baseline_id} (baseline)"
            timeline_labels[baseline_id] = {"template": "{run} (baseline)", "params": {"run": baseline_id}}
        else:
            blabel = "Overview (baseline)"
            timeline_labels[baseline_id] = {"template": "Overview (baseline)", "params": {}}
        _append_raw(
            baseline_raw,
            path=src or "(overview)",
            label=blabel,
            prefer_id=baseline_id,
            steps=baseline_steps,
            fmt=baseline_format,
            tokens_estimated=baseline_estimated,
        )

    for i, ((path, raw, steps, fmt), run_id) in enumerate(zip(uploads, run_ids, strict=True)):
        label = None
        # labels list aligns with uploaded paths only (not baseline)
        if labels and i < len(labels) and labels[i]:
            label = labels[i]
        upload = paths[i]
        _append_raw(raw, path=path, label=label, prefer_id=run_id, steps=steps, fmt=fmt,
                    tokens_estimated=upload.tokens_estimated if isinstance(upload, LoadedRun) else None)

    if not loaded_runs:
        return {
            "rows": rows,
            "behavior": None,
            "timeline_runs": [],
            "ok": False,
            "error": "None of the trajectories could be loaded.",
        }

    if len(loaded_runs) < 2:
        return {
            "rows": rows,
            "behavior": None,
            "timeline_runs": [],
            "ok": False,
            "error": (
                "Need at least two successfully loaded runs (Overview baseline + one comparison, or two uploads)."
            ),
        }

    behavior = build_behavioral_comparison(loaded_runs, fuzzy=fuzzy)

    timeline_runs = [
        {
            "run_id": r["run_id"],
            "label": r["label"],
            "steps": r.get("steps") or [],
            # Explicit presentation metadata distinguishes our generated suffix
            # from a supplied label that happens to contain the same words.
            **({"label_i18n": timeline_labels[r["run_id"]]} if r["run_id"] in timeline_labels else {}),
        }
        for r in loaded_runs
    ]
    return {
        "rows": rows,
        "behavior": behavior,
        "timeline_runs": timeline_runs,
        "ok": True,
        "error": None,
    }


def _best_worst_flags(rows: list[dict]) -> dict[str, dict[str, set[str]]]:
    """Per numeric column, which run_ids are best / worst among successful rows."""
    usable = [r for r in rows if not r.get("error")]
    flags: dict[str, dict[str, set[str]]] = {}
    lower_better = ("steps", "wall_clock_s", "tokens", "peak_occupancy", "compactions")
    higher_better = ("tool_success_pct",)

    def _collect(key: str, prefer_low: bool) -> None:
        vals = [(r["run_id"], r[key]) for r in usable if _finite_number(r.get(key))
                and (key != "tokens" or r.get("token_bound", "complete") == "complete")]
        if len(vals) < 2:
            return
        numbers = [v for _, v in vals]
        best_v = min(numbers) if prefer_low else max(numbers)
        worst_v = max(numbers) if prefer_low else min(numbers)
        if best_v == worst_v:
            return
        flags[key] = {
            "best": {rid for rid, v in vals if v == best_v},
            "worst": {rid for rid, v in vals if v == worst_v},
        }

    for key in lower_better:
        _collect(key, prefer_low=True)
    for key in higher_better:
        _collect(key, prefer_low=False)
    return flags


def _cell_class(run_id: str, key: str, flags: dict[str, dict[str, set[str]]]) -> str:
    entry = flags.get(key)
    if not entry:
        return ""
    if run_id in entry.get("best", ()):
        return " style='color:var(--ov-success);font-weight:600;'"
    if run_id in entry.get("worst", ()):
        return " style='color:var(--ov-warn);font-weight:600;'"
    return ""


def _f1_bg(f1: float) -> str:
    """Background color for F1 cell (0 → cool gray, 1 → green)."""
    t = max(0.0, min(1.0, f1))
    # interpolate toward emerald
    r = int(226 - 140 * t)
    g = int(232 - 40 * t)
    b = int(240 - 120 * t)
    return f"background:rgb({r},{g},{b});"


def _run_label_html(label: Any, run_id: str, *, baseline: bool = False) -> str:
    """Keep recorded names literal; localize only our generated baseline suffix."""
    value = str(label)
    if baseline and value == f"{run_id} (baseline)":
        return html.escape(run_id) + " " + _ui("(baseline)")
    if baseline and run_id == "overview" and value == "Overview (baseline)":
        return _ui("Overview") + " " + _ui("(baseline)")
    return html.escape(value)


def _run_label_message(label: Any, run_id: str, *, baseline: bool = False,
                       description: str = "name", count: int = 0) -> tuple[str, dict] | None:
    """An attribute template owns generated prose, never the supplied run name."""
    value = str(label)
    generated = baseline and value == f"{run_id} (baseline)"
    overview = baseline and run_id == "overview" and value == "Overview (baseline)"
    if description == "name" and not (generated or overview):
        return None
    templates = {
        "name": ("{run}", "{run} (baseline)", "Overview (baseline)"),
        "only_in": ("{count} only in {run}", "{count} only in {run} (baseline)",
                    "{count} only in Overview (baseline)"),
        "read_only": ("{count} files read only by {run}", "{count} files read only by {run} (baseline)",
                      "{count} files read only by Overview (baseline)"),
    }
    template = templates[description][2 if overview else 1 if generated else 0]
    params = {} if overview else {"run": run_id if generated else value}
    if description != "name":
        params["count"] = count
    return template, params


def _render_similarity_html(behavior: dict) -> str:
    ids = behavior.get("run_ids") or []
    labels = behavior.get("labels") or {}
    matrix = behavior.get("similarity") or {}
    if len(ids) < 2:
        return ""
    parts = [
        f"<h4 style='margin:1.25em 0 0.35em;font-size:14px;'>{_ui('Behavioral similarity (alignment F1)')}</h4>",
        "<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        + _ui("Ordered action overlap via Converge LCS. 1.0 = identical tool sequence "
              "(ignoring REASON). Use pairwise Comparison for a full report on any pair.")
        +
        "</div>",
        '<table class="cvg-outcome-table"><thead><tr><th></th>',
    ]
    for rid in ids:
        parts.append(f"<th>{_run_label_html(labels.get(rid, rid), rid, baseline=rid == ids[0])}</th>")
    parts.append("</tr></thead><tbody>")
    for a in ids:
        parts.append(f"<tr><th>{_run_label_html(labels.get(a, a), a, baseline=a == ids[0])}</th>")
        for b in ids:
            f1 = float((matrix.get(a) or {}).get(b) or 0.0)
            style = _f1_bg(f1)
            parts.append(f"<td style='text-align:center;{style}'>{f1:.2f}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    return "".join(parts)


def _rw_badges(cell: dict, *, tone: str = "", run_i: int = 0) -> str:
    """Compact read/write count chips for one run×file cell."""
    read = int(cell.get("read") or 0)
    write = int(cell.get("write") or 0)
    if read <= 0 and write <= 0:
        return "<span class='rg-file-empty'>—</span>"
    bits: list[str] = []
    if read > 0:
        label = _ui("R") if read == 1 else _ui("R×{count}", count=read)
        extra = " rg-badge-r"
        if tone == "shared":
            extra = " rg-badge-shared"
        elif tone == "run":
            extra = f" rg-badge-run {_run_class(run_i)}"
        bits.append(
            f"<span class='rg-badge{extra}' {_ui_attrs('{count} read(s)', count=read)}>{label}</span>"
        )
    if write > 0:
        label = _ui("W") if write == 1 else _ui("W×{count}", count=write)
        bits.append(f"<span class='rg-badge rg-badge-w' {_ui_attrs('{count} write(s)', count=write)}>{label}</span>")
    return "".join(bits)


def _kind_counts(files: Sequence[dict]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for row in files:
        counts[str(row.get("kind") or "partial")] += 1
    return counts


def _read_mix_segments(
    files: Sequence[dict],
    ids: Sequence[str],
    labels: dict,
) -> list[tuple[str, int, str]]:
    """Folder mix: mutual reads, then unique reads per trajectory."""
    n = len(ids)
    shared = 0
    unique: Counter[str] = Counter()
    other = 0
    for row in files:
        readers = _row_read_runs(row, ids)
        if n >= 2 and len(readers) == n:
            shared += 1
        elif len(readers) == 1:
            unique[readers[0]] += 1
        else:
            other += 1
    segs: list[tuple[str, int, str]] = []
    if shared:
        segs.append(("rg-mix-shared", shared, f"{shared} both"))
    for index, rid in enumerate(ids):
        count = int(unique.get(rid) or 0)
        if count:
            name = labels.get(rid, rid)
            segs.append((f"rg-mix-run {_run_class(index)}", count, f"{count} {name}"))
    if other:
        segs.append(("rg-mix-partial", other, f"{other} other"))
    return segs


def _mix_bar_html(segments: Sequence[tuple[str, int, str]], total: int, *,
                  ids: Sequence[str] = (), labels: dict | None = None) -> str:
    if total <= 0 or not segments:
        return ""
    segs: list[str] = []
    for css, count, label in segments:
        pct = 100.0 * count / total
        if css == "rg-mix-shared":
            description = _ui_attrs("{count} files read by all runs", attribute="aria-label", count=count)
        elif css == "rg-mix-partial":
            description = _ui_attrs("{count} files with other read coverage", attribute="aria-label", count=count)
        else:
            # The run name is recorded data, not a translation key.
            name = label.removeprefix(f"{count} ")
            message = ("{count} files read only by {run}", {"count": count, "run": name})
            for index, rid in enumerate(ids):
                name = (labels or {}).get(rid, rid)
                if css == f"rg-mix-run {_run_class(index)}" and label == f"{count} {name}":
                    message = _run_label_message(name, rid, baseline=rid == ids[0], description="read_only", count=count)
                    break
            template, params = message
            description = _ui_attrs(template, attribute="aria-label", **params)
        segs.append(f"<span class='rg-mix-seg {css}' role='img' {description} style='width:{pct:.2f}%'></span>")
    return (
        f"<span class='rg-mix-bar' role='group' {_ui_attrs('File reading distribution', attribute='aria-label')}>"
        f"{''.join(segs)}</span>"
    )


def _mix_label_html(segments: Sequence[tuple[str, int, str]], *,
                    ids: Sequence[str] = (), labels: dict | None = None) -> str:
    parts = []
    for css, count, label in segments:
        if css == "rg-mix-shared":
            parts.append(_ui("{count} both", count=count))
        elif css == "rg-mix-partial":
            parts.append(_ui("{count} other", count=count))
        else:
            for index, rid in enumerate(ids):
                name = (labels or {}).get(rid, rid)
                if css == f"rg-mix-run {_run_class(index)}" and label == f"{count} {name}":
                    parts.append(f"{count} " + _run_label_html(name, rid, baseline=rid == ids[0]))
                    break
            else:
                parts.append(html.escape(label))
    return " · ".join(parts)


def _file_read_badge(
    row: dict,
    ids: Sequence[str],
    labels: dict,
    n: int,
    readers: list[str],
) -> str:
    if n >= 2 and len(readers) == n:
        return f'<span class="rg-both-read">{_ui("both read")}</span>'
    if len(readers) == 1:
        rid = readers[0]
        index = list(ids).index(rid)
        name = labels.get(rid, rid)
        return (
            f"<span class='rg-kind rg-kind-run {_run_class(index)}'>"
            f"{_run_label_html(name, rid, baseline=rid == ids[0])}{_ui(' only')}</span>"
        )
    return _kind_badge(str(row.get("kind") or "partial"), int(row.get("n_runs") or 0), n)


def _aggregate_dir_cells(files: Sequence[dict], ids: Sequence[str]) -> dict[str, dict[str, int]]:
    out = {rid: {"read": 0, "write": 0} for rid in ids}
    for row in files:
        cells = row.get("cells") or {}
        for rid in ids:
            cell = cells.get(rid) or {}
            out[rid]["read"] += int(cell.get("read") or 0)
            out[rid]["write"] += int(cell.get("write") or 0)
    return out


def _tree_run_cells_html(
    cells: dict,
    ids: Sequence[str],
    *,
    shared: bool = False,
) -> str:
    bits: list[str] = []
    for index, rid in enumerate(ids):
        tone = "shared" if shared else "run"
        bits.append(
            f"<span class='rg-tree-cell'>"
            f"{_rw_badges(cells.get(rid) or {'read': 0, 'write': 0}, tone=tone, run_i=index)}"
            f"</span>"
        )
    return "".join(bits)


def _render_tree_file_html(
    row: dict,
    ids: Sequence[str],
    labels: dict,
    n: int,
    name: str,
) -> str:
    path = str(row.get("path") or "")
    readers = _row_read_runs(row, ids)
    both = n >= 2 and len(readers) == n
    classes = ["rg-tree-file"]
    if both:
        classes.append("rg-tree-both")
    elif len(readers) == 1:
        classes.append("rg-tree-unique")
        classes.append(_run_class(list(ids).index(readers[0])))
    return (
        f"<div class='{' '.join(classes)}' title='{html.escape(path)}'>"
        f"<span class='rg-tree-name'><code>{html.escape(name)}</code></span>"
        f"{_tree_run_cells_html(row.get('cells') or {}, ids, shared=both)}"
        f"<span class='rg-tree-mix'>{_file_read_badge(row, ids, labels, n, readers)}</span>"
        "</div>"
    )


def _render_tree_node_html(
    node: dict,
    ids: Sequence[str],
    labels: dict,
    n: int,
    *,
    rel: list[str],
) -> str:
    parts: list[str] = []
    for name in sorted(node.get("dirs") or {}):
        child = node["dirs"][name]
        child_files = _collect_tree_files(child)
        file_rows = [row for _rel, row in child_files]
        if not child.get("dirs") and len(child.get("files") or []) == 1:
            row = child["files"][0]
            shown = "/".join([name, str(row.get("name") or "")])
            parts.append(_render_tree_file_html(row, ids, labels, n, shown))
            continue
        segments = _read_mix_segments(file_rows, ids, labels)
        cells = _aggregate_dir_cells(file_rows, ids)
        folder = name + "/"
        open_attr = " open" if len(rel) < 2 else ""
        parts.append(f"<details class='rg-tree-dir'{open_attr}>")
        parts.append("<summary class='rg-tree-summary'>")
        parts.append(
            f"<span class='rg-tree-name'><span class='rg-dir-caret' aria-hidden='true'></span>"
            f"<code>{html.escape(folder)}</code>"
            f"{_mix_bar_html(segments, len(child_files), ids=ids, labels=labels)}"
            f"<span class='rg-dir-count'>{_ui('{count} files', count=len(child_files))}</span></span>"
        )
        parts.append(_tree_run_cells_html(cells, ids))
        parts.append(f"<span class='rg-tree-mix'>{_mix_label_html(segments, ids=ids, labels=labels)}</span>")
        parts.append("</summary>")
        parts.append(_render_tree_node_html(child, ids, labels, n, rel=rel + [name]))
        parts.append("</details>")
    for row in sorted(node.get("files") or [], key=lambda item: str(item.get("name") or "").lower()):
        parts.append(
            _render_tree_file_html(row, ids, labels, n, str(row.get("name") or ""))
        )
    return "".join(parts)


def _kind_badge(kind: str, n_runs: int, n_total: int) -> str:
    labels = {
        "consensus": ("shared", "rg-kind-shared"),
        "partial": ("partial", "rg-kind-partial"),
        "unique": ("unique", "rg-kind-unique"),
    }
    caption, cls = labels.get(kind, (kind, "rg-kind-partial"))
    shown = _ui(caption) if kind in labels else html.escape(caption)
    return f"<span class='rg-kind {cls}'>{shown}</span><span class='rg-cov'>{n_runs}/{n_total}</span>"


def _action_type_badge(atype: str) -> str:
    short = {
        "FILE_READ": ("READ", "rg-atype-read"),
        "FILE_WRITE": ("WRITE", "rg-atype-write"),
        "SEARCH": ("SEARCH", "rg-atype-search"),
        "COMMAND": ("CMD", "rg-atype-cmd"),
        "AGENT_SPAWN": ("SPAWN", "rg-atype-spawn"),
    }.get(atype, (atype[:6], "rg-atype-other"))
    caption, cls = short
    known = atype in {"FILE_READ", "FILE_WRITE", "SEARCH", "COMMAND", "AGENT_SPAWN"}
    shown = _ui(caption) if known else html.escape(caption)
    return f"<span class='rg-atype {cls}'>{shown}</span>"


def _action_cell(cell: dict) -> str:
    if not cell.get("present"):
        return "<span class='rg-file-empty'>—</span>"
    count = int(cell.get("count") or 1)
    if count <= 1:
        return f"<span class='rg-action-hit' {_ui_attrs('Present')}>✓</span>"
    return f"<span class='rg-action-hit' {_ui_attrs('{count} times', count=count)}>✓×{count}</span>"


def _expandable_coverage_table(
    *,
    toggle_id: str,
    first_header: str,
    ids: list[str],
    labels: dict,
    rows: list[dict],
    preview: int,
    noun: str,
    render_row,
) -> str:
    """One coverage table with a CSS-only 'show all' control when truncated."""
    expandable = preview > 0 and len(rows) > preview
    parts = ["<div class='rg-matrix'>"]
    if expandable:
        parts.append(
            f"<input type='checkbox' id='{html.escape(toggle_id)}' class='rg-matrix-toggle'>"
        )
    parts.append(
        "<div class='rg-file-scroll'>"
        "<table class='cvg-outcome-table rg-file-table'><thead><tr>"
        f"<th>{_ui(first_header)}</th>"
    )
    for rid in ids:
        parts.append(
            f"<th style='text-align:center;'>{_run_label_html(labels.get(rid, rid), rid, baseline=rid == ids[0])}</th>"
        )
    parts.append(f"<th>{_ui('Coverage')}</th></tr></thead><tbody>")
    for index, row in enumerate(rows):
        extra = " rg-matrix-tail" if expandable and index >= preview else ""
        parts.append(render_row(row, extra))
    parts.append("</tbody></table></div>")
    if expandable:
        hidden = len(rows) - preview
        parts.append(
            f"<label for='{html.escape(toggle_id)}' class='rg-matrix-toggle-label'>"
            f"<span class='rg-matrix-show'>{_ui('Show all {count}', count=len(rows))} {_ui(noun)} "
            f"{_ui('({count} more)', count=hidden)}</span>"
            f"<span class='rg-matrix-hide'>{_ui('Show first {count}', count=preview)} {_ui(noun)}</span>"
            "</label>"
        )
    parts.append("</div>")
    return "".join(parts)


def _render_action_matrix_html(behavior: dict) -> str:
    ids = behavior.get("run_ids") or []
    labels = behavior.get("labels") or {}
    rows = behavior.get("action_matrix") or []
    n = len(ids)
    parts = [
        f"<h4 style='margin:1em 0 0.35em;font-size:14px;'>{_ui('Action coverage')}</h4>",
        "<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        + _ui("Non-file canonical actions (search, command, spawn, …). ")
        + _ui("File read/write live in File coverage below. ")
        + "<span class='rg-action-hit'>✓</span> "
        + _ui("= present; ×N = repeats in that run.") + "</div>",
    ]
    if not rows:
        parts.append(f"<div style='font-size:12px;color:var(--ov-muted);'>{_ui('No non-file actions across these runs.')}</div>")
        return "".join(parts)

    def render_row(row: dict, extra: str) -> str:
        atype = str(row.get("type") or "")
        target = str(row.get("target") or "")
        short = str(row.get("short_target") or target)
        kind = str(row.get("kind") or "partial")
        n_runs = int(row.get("n_runs") or 0)
        cells = row.get("cells") or {}
        full = str(row.get("label") or _fmt_signature((atype, target)))
        target_html = (
            f"<code title='{html.escape(target)}'>{html.escape(short)}</code>"
            if target and target != "*"
            else ""
        )
        bits = [
            f"<tr class='rg-row-{kind}{extra}'>",
            f"<td class='rg-file-path' title='{html.escape(full)}'>{_action_type_badge(atype)} {target_html}</td>",
        ]
        for rid in ids:
            cell = cells.get(rid) or {"present": False, "count": 0}
            bits.append(
                f"<td style='text-align:center;white-space:nowrap;'>{_action_cell(cell)}</td>"
            )
        bits.append(f"<td style='white-space:nowrap;'>{_kind_badge(kind, n_runs, n)}</td></tr>")
        return "".join(bits)

    parts.append(
        _expandable_coverage_table(
            toggle_id="rg-expand-actions",
            first_header="Action",
            ids=ids,
            labels=labels,
            rows=rows,
            preview=_ACTION_MATRIX_PREVIEW,
            noun="actions",
            render_row=render_row,
        )
    )
    return "".join(parts)


def _render_file_matrix_html(behavior: dict) -> str:
    ids = behavior.get("run_ids") or []
    labels = behavior.get("labels") or {}
    rows = behavior.get("file_matrix") or []
    n = len(ids)
    legend = [_run_swatch_html(index, labels.get(rid, rid),
                               caption_html=_run_label_html(labels.get(rid, rid), rid, baseline=rid == ids[0]),
                               label_message=_run_label_message(labels.get(rid, rid), rid, baseline=rid == ids[0]))
              for index, rid in enumerate(ids)]
    legend.append(
        f"<span class='rg-both-read'>{_ui('both read')}</span> "
        + _ui("= read in both" if n == 2 else "= read in all runs")
    )
    parts = [
        f"<h4 style='margin:1em 0 0.35em;font-size:14px;'>{_ui('File coverage')}</h4>",
        "<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        + _ui("Unique reads are tinted by trajectory; mutual reads stay green. ")
        + " · ".join(legend)
        + "</div>",
        "<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        + _ui("Paths inside each recorded session working directory are compared relative to it; other paths keep their existing identity.")
        + "</div>",
    ]
    if not rows:
        parts.append(f"<div style='font-size:12px;color:var(--ov-muted);'>{_ui('No file reads/writes across these runs.')}</div>")
        return "".join(parts)

    root_label, root_full = _shared_home_label(str(row.get("path") or "") for row in rows)
    tree = _file_tree_from_rows(rows)
    both_reads = [
        (rel, row) for rel, row in _collect_tree_files(tree)
        if len(_row_read_runs(row, ids)) == n and n >= 2
    ]
    totals = _kind_counts(rows)
    summary = [
        _ui("{count} files", count=len(rows)),
        _ui("{count} read in both" if n == 2 else "{count} read in all runs", count=len(both_reads)),
        _ui("{count} unique", count=int(totals.get("unique") or 0)),
    ]
    only_bits: list[str] = []
    for index, rid in enumerate(ids):
        n_only = 0
        for row in rows:
            reads = _row_read_runs(row, ids)
            if reads == [rid]:
                n_only += 1
        if n_only:
            only_bits.append(
                _run_swatch_html(index, f"{n_only} only in {labels.get(rid, rid)}",
                                 caption_html=_ui("{count} only in", count=n_only) + " "
                                 + _run_label_html(labels.get(rid, rid), rid, baseline=rid == ids[0]),
                                 label_message=_run_label_message(labels.get(rid, rid), rid, baseline=rid == ids[0],
                                                                  description="only_in", count=n_only))
            )
    if root_label:
        parts.append(
            "<div class='rg-file-root' title='"
            + html.escape(root_full)
            + "'>" + _ui("Paths relative to") + " <code>/"
            + html.escape(root_label)
            + "</code></div>"
        )
    parts.append(
        "<div class='rg-file-summary'>"
        + " · ".join(summary)
        + (" · " + " · ".join(only_bits) if only_bits else "")
        + "</div>"
    )
    if both_reads:
        preview = 24
        parts.append("<details class='rg-both-list'" + (" open" if len(both_reads) <= preview else "") + ">")
        parts.append(
            f"<summary>{_ui('Read in both ({count} files)' if n == 2 else 'Read in all runs ({count} files)', count=len(both_reads))}</summary>"
        )
        parts.append("<ul class='rg-both-paths'>")
        shown = both_reads if len(both_reads) <= preview else both_reads[:preview]
        for rel, row in shown:
            parts.append(
                f"<li title='{html.escape(str(row.get('path') or rel))}'>"
                f"<code>{html.escape(rel)}</code></li>"
            )
        if len(both_reads) > preview:
            parts.append(
                f"<li class='rg-both-more'>{_ui('{count} more in the tree below', count=len(both_reads) - preview)}</li>"
            )
        parts.append("</ul></details>")

    parts.append(
        f"<div class='rg-tree' style='--rg-run-cols:{max(n, 1)};'>"
        "<div class='rg-tree-head'>"
        f"<span>{_ui('Folder / file')}</span>"
    )
    for index, rid in enumerate(ids):
        parts.append(
            _run_swatch_html(
                index,
                labels.get(rid, rid),
                extra_class="rg-tree-cell rg-tree-runhead", compact=True,
                caption_html=_run_label_html(labels.get(rid, rid), rid, baseline=rid == ids[0]),
                label_message=_run_label_message(labels.get(rid, rid), rid, baseline=rid == ids[0]),
            )
        )
    parts.append(f"<span>{_ui('Mix')}</span></div>")
    parts.append(_render_tree_node_html(tree, ids, labels, n, rel=[]))
    parts.append("</div>")
    return "".join(parts)


def _render_count_matrix_html(
    behavior: dict,
    *,
    matrix_key: str,
    title: str,
    blurb: str,
    empty: str,
    noun: str,
    toggle_id: str,
    preview: int,
) -> str:
    """Shared renderer for tool / skill presence matrices."""
    ids = behavior.get("run_ids") or []
    labels = behavior.get("labels") or {}
    rows = behavior.get(matrix_key) or []
    n = len(ids)
    parts = [
        f"<h4 style='margin:1em 0 0.35em;font-size:14px;'>{_ui(title)}</h4>",
        f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>{_ui(blurb)}</div>",
    ]
    if not rows:
        parts.append(f"<div style='font-size:12px;color:var(--ov-muted);'>{_ui(empty)}</div>")
        return "".join(parts)

    def render_row(row: dict, extra: str) -> str:
        key = str(row.get("key") or "")
        short = str(row.get("short") or key)
        kind = str(row.get("kind") or "partial")
        n_runs = int(row.get("n_runs") or 0)
        cells = row.get("cells") or {}
        bits = [
            f"<tr class='rg-row-{kind}{extra}'>",
            f"<td class='rg-file-path' title='{html.escape(key)}'><code>{html.escape(short)}</code></td>",
        ]
        for rid in ids:
            cell = cells.get(rid) or {"present": False, "count": 0}
            bits.append(
                f"<td style='text-align:center;white-space:nowrap;'>{_action_cell(cell)}</td>"
            )
        bits.append(f"<td style='white-space:nowrap;'>{_kind_badge(kind, n_runs, n)}</td></tr>")
        return "".join(bits)

    parts.append(
        _expandable_coverage_table(
            toggle_id=toggle_id,
            first_header=noun,
            ids=ids,
            labels=labels,
            rows=rows,
            preview=preview,
            noun=f"{noun.lower()}s",
            render_row=render_row,
        )
    )
    return "".join(parts)


def _render_behavior_html(behavior: dict | None) -> str:
    if not behavior:
        return ""
    labels = behavior.get("labels") or {}
    baseline = behavior.get("baseline_run_id") or ""
    base_label = labels.get(baseline, baseline)
    thresh = behavior.get("consensus_threshold") or 0
    parts = [
        "<hr style='border:none;border-top:1px solid var(--ov-border);margin:1.25em 0;'>",
        f"<h3 style='margin:0 0 0.35em;font-size:15px;'>{_ui('Behavioral comparison')}</h3>",
        f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:8px;'>"
        f"{_ui('Baseline for waste patterns:')} <b>{_run_label_html(base_label, baseline, baseline=True)}</b> "
        f"{_ui('(first loaded run). Consensus = item seen in ≥{count} runs.', count=thresh)}"
        f"</div>",
        _render_similarity_html(behavior),
        _render_count_matrix_html(
            behavior,
            matrix_key="tool_matrix",
            title="Tool coverage",
            blurb="All tool names used across runs (including MCP tools).",
            empty="No tools recorded across these runs.",
            noun="Tool",
            toggle_id="rg-expand-tools",
            preview=_TOOL_MATRIX_PREVIEW,
        ),
        _render_count_matrix_html(
            behavior,
            matrix_key="skill_matrix",
            title="Skill coverage",
            blurb="Skills triggered via the Skill tool (name from tool input).",
            empty="No Skill-tool invocations recorded across these runs.",
            noun="Skill",
            toggle_id="rg-expand-skills",
            preview=_SKILL_MATRIX_PREVIEW,
        ),
        _render_action_matrix_html(behavior),
        _render_file_matrix_html(behavior),
    ]

    # Patterns vs baseline
    patterns = behavior.get("patterns_vs_baseline") or {}
    parts.append(
        f"<h4 style='margin:1em 0 0.35em;font-size:14px;'>"
        f"{_ui('Waste patterns vs baseline')} ({_run_label_html(base_label, baseline, baseline=True)})</h4>"
        "<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        f"{_ui('Divergence patterns on actions not matched to the baseline trajectory.')}"
        "</div>"
    )
    any_pat = False
    for rid in behavior.get("run_ids") or []:
        if rid == baseline:
            continue
        plist = patterns.get(rid) or []
        label = labels.get(rid, rid)
        if not plist:
            parts.append(
                f"<div style='font-size:13px;margin:0.35em 0;'>"
                f"<b>{_run_label_html(label, rid)}</b> — {_ui('no classified waste patterns')}"
                f"</div>"
            )
            continue
        any_pat = True
        bits = ", ".join(
            f"{_ui(p['label']) if _PATTERN_LABELS.get(p.get('type')) == p['label'] else html.escape(p['label'])} ×{p['count']}"
            for p in plist[:6]
        )
        parts.append(f"<div style='font-size:13px;margin:0.35em 0;'><b>{_run_label_html(label, rid)}</b> — {bits}</div>")
    if not any_pat and len(behavior.get("run_ids") or []) <= 1:
        parts.append(f"<div style='font-size:12px;color:var(--ov-muted);'>{_ui('No other runs.')}</div>")

    return "".join(parts)


_RUN_GROUP_MESSAGES = (
    "Load a trajectory in Overview (baseline), then upload at least one more run — or upload two or more trajectories here.",
    "Upload at least one comparison trajectory (Overview is already included as the baseline).",
    "Upload at least two trajectories to build a run-group scorecard.",
    "None of the trajectories could be loaded.",
    "Need at least two successfully loaded runs (Overview baseline + one comparison, or two uploads).",
)


def _run_group_message_html(value: Any) -> str:
    message = str(value)
    return _ui(message) if message in _RUN_GROUP_MESSAGES else html.escape(message)


def build_run_group_scorecard_html(
    result: dict,
    *,
    include_behavior: bool = True,
) -> str:
    """Render scorecard table, optionally plus behavioral comparison sections."""
    error = result.get("error")
    rows = result.get("rows") or []
    if error and not rows:
        return f"<div style='color:var(--ov-warn);padding:1em;text-align:center;'>{_run_group_message_html(error)}</div>"
    if not rows:
        return (
            "<div style='padding:1.5em;color:var(--ov-muted);text-align:center;'>"
            + _ui("Load a trajectory in Overview (baseline), then upload at least "
                  "one comparison run — or upload two or more trajectories here.") + "</div>"
        )

    flags = _best_worst_flags(rows)
    parts: list[str] = []
    if error:
        parts.append(f"<div style='color:var(--ov-warn);margin-bottom:0.5em;'>{_run_group_message_html(error)}</div>")
    n_ok = sum(1 for r in rows if not r.get("error"))
    parts.append(
        f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>"
        f"{_ui('{count} of {total} run(s) loaded', count=n_ok, total=len(rows))}"
        f" &middot; {_ui('green = best, amber = worst among loaded runs')}"
        f" &middot; {_ui('Finished means normal stop, not task correctness')}"
        f" &middot; {_ui('N/A metrics lack evidence and are excluded from ranking')}"
        f"</div>"
    )
    if any(row.get("token_bound") in {"lower_bound", "unrecorded"} for row in rows):
        note = "Token rankings use complete recorded totals only. ≥ marks an incomplete subtotal. Estimates are excluded."
        parts.append(f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>{_ui(note)}</div>")
    context_note = ("Context percentages may use capacity inferred from the model name or an assumed default "
                    "when the session does not report it; these percentages are estimates.")
    parts.append(f"<div style='font-size:12px;color:var(--ov-muted);margin-bottom:6px;'>{_ui(context_note)}</div>")
    parts.append('<table class="cvg-outcome-table"><thead><tr>')
    headers = [
        "Condition",
        "Format",
        "Finished",
        "Steps",
        "Time",
        "Tokens",
        "Tools",
        "Success %",
        "Peak ctx",
        "Compacts",
    ]
    for h in headers:
        title = " " + _ui_attrs(context_note) if h == "Peak ctx" else ""
        parts.append(f"<th{title}>{_ui(h)}</th>")
    parts.append("</tr></thead><tbody>")

    baseline = (result.get("behavior") or {}).get("baseline_run_id") or ""
    for row in rows:
        rid = row.get("run_id") or ""
        if row.get("error"):
            parts.append("<tr>")
            parts.append(f"<td>{_run_label_html(row.get('label') or rid, rid, baseline=rid == baseline)}</td>")
            parts.append("<td colspan='9' style='color:var(--ov-bad);'>")
            parts.append(html.escape(str(row["error"])))
            parts.append("</td></tr>")
            continue

        finished = "✓" if row.get("finished") else "✗"
        fin_style = (
            " style='color:var(--ov-success);font-weight:600;'"
            if row.get("finished")
            else " style='color:var(--ov-bad);'"
        )
        peak = row.get("peak_occupancy")
        peak_pct = row.get("peak_pct")
        if not _finite_number(peak):
            peak_txt = "N/A"
        elif _finite_number(peak_pct):
            peak_txt = f"{peak:,} ({peak_pct:g}%)"
        else:
            peak_txt = f"{peak:,}"

        tokens = row.get("tokens")
        token_text = f"{tokens:,}" if _finite_number(tokens) else _ui("N/A")
        if row.get("token_bound") == "lower_bound" and _finite_number(tokens):
            token_text = "≥ " + token_text
        success = row.get("tool_success_pct")
        success_txt = f"{success:g}%" if _finite_number(success) else _ui("N/A")
        compactions = row.get("compactions")
        compactions_txt = f"{compactions:g}" if _finite_number(compactions) else _ui("N/A")
        cells = [
            (_run_label_html(row.get("label") or rid, rid, baseline=rid == baseline), ""),
            (html.escape(str(row.get("format") or "—")), ""),
            (finished, fin_style),
            (f"{row.get('steps') or 0}", _cell_class(rid, "steps", flags)),
            (html.escape(str(row.get("wall_clock_fmt") or "—")), _cell_class(rid, "wall_clock_s", flags)),
            (token_text, _cell_class(rid, "tokens", flags)),
            (f"{row.get('tool_calls') or 0}", ""),
            (success_txt, _cell_class(rid, "tool_success_pct", flags)),
            (_ui("N/A") if not _finite_number(peak) else html.escape(peak_txt), _cell_class(rid, "peak_occupancy", flags)),
            (compactions_txt, _cell_class(rid, "compactions", flags)),
        ]
        parts.append("<tr>")
        for text, style in cells:
            parts.append(f"<td{style}>{text}</td>")
        parts.append("</tr>")

    parts.append("</tbody></table>")
    if include_behavior:
        parts.append(_render_behavior_html(result.get("behavior")))
    return "".join(parts)


def build_run_group_behavior_html(result: dict) -> str:
    """Render behavioral comparison sections for a scorecard result."""
    return _render_behavior_html(result.get("behavior") if result else None)
