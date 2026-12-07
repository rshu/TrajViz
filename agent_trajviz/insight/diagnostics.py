"""Trajectory diagnostics: file interaction, failure chains, root-cause attribution, performance bottlenecks."""

from __future__ import annotations

from agent_trajviz.tool_vocab import (
    BASH_TOOL_NAMES,
    WRITE_TOOL_NAMES as _WRITE_TOOL_SET,
    parse_skill_name as _parse_skill_name,
    write_target_paths as _write_target_paths,
)

import os
import math
import posixpath
import re
import shlex
import statistics
from collections import Counter

from .shell_cmd import (
    _SHELL_PUNCTUATION, _cmd_script_tokens, _is_shell_assignment, _powershell_payload,
    _read_operands, _search_operands, _shell_name, _shell_segments, _shell_tokens,
    _skip_wrapper_options, tool_chart_name,
)
from .tool_failure import FAILURE_STATUSES, step_tool_error_count, tool_call_error_kind, tool_call_failed
from .tool_output import tool_output_text


# ---------------------------------------------------------------------------
# 1. File Interaction Analysis
# ---------------------------------------------------------------------------

# Tools whose input dict has a structured file path field
_TOOL_FILE_FIELDS: dict[str, tuple[tuple[str, ...], str]] = {
    # tool_name -> (candidate_input_keys, interaction_type)
    # Multiple keys per tool let us handle scaffolds that use different field
    # spellings — e.g. Claude Code emits ``file_path`` (snake) while OpenCode
    # emits ``filePath`` (camel). The lookup picks whichever the call carries.
    "Read":         (("file_path", "filePath", "path"), "read"),
    "read":         (("file_path", "filePath", "path"), "read"),
    "Write":        (("file_path", "filePath", "path"), "write"),
    "write":        (("file_path", "filePath", "path"), "write"),
    "Edit":         (("file_path", "filePath", "path"), "write"),
    "edit":         (("file_path", "filePath", "path"), "write"),
    "NotebookEdit": (("notebook_path", "notebookPath"), "write"),
}

# Tools that search (return multiple file references in pattern/path fields)
_TOOL_SEARCH_FIELDS: dict[str, tuple[str, str]] = {
    "Glob": ("pattern", "search"),
    "glob": ("pattern", "search"),
    "Grep": ("pattern", "search"),
    "grep": ("pattern", "search"),
}

_QUALIFIED_PATH = re.compile(r"^(?:/|\.\.?/|[A-Za-z]:[/\\])")
_ABSOLUTE_PATH = re.compile(r"^(?:/|[A-Za-z]:/)")
_FILE_READ_COMMANDS = {"cat", "head", "tail", "sed"}
_FILE_SEARCH_COMMANDS = {"grep", "egrep", "fgrep", "rg", "ripgrep"}
_HEREDOC = re.compile(r"<<(-?)\s*(?:'([^']+)'|\"([^\"]+)\"|([A-Za-z_][A-Za-z0-9_]*))")


def _without_heredoc_bodies(command: str) -> str:
    """A program passed on stdin is not shell file-argument evidence."""
    kept = []
    delimiters: list[tuple[str, bool]] = []
    for line in command.splitlines(keepends=True):
        if delimiters:
            delimiter, strip_tabs = delimiters[0]
            text = line.rstrip("\r\n")
            if (text.lstrip("\t") if strip_tabs else text) == delimiter:
                delimiters.pop(0)
            continue
        kept.append(line)
        quote = ""
        index = 0
        while index < len(line):
            char = line[index]
            if char == "\\" and quote != "'":
                index += 2
                continue
            if quote:
                if char == quote:
                    quote = ""
            elif char in {"'", '"'}:
                quote = char
            elif line.startswith("<<", index) and not line.startswith("<<<", index) and (index == 0 or line[index - 1] != "<"):
                match = _HEREDOC.match(line, index)
                if match:
                    delimiters.append((match[2] or match[3] or match[4], bool(match[1])))
                    index = match.end()
                    continue
            index += 1
    return "".join(kept)


def _extract_bash_paths(command: str, *, _nesting: int = 0) -> list[str]:
    """Infer path arguments, excluding executables, assignments and navigation.

    This is a conservative command-argument heuristic, not an execution trace.
    """
    if not isinstance(command, str):
        return []
    paths = []
    script: str | None
    for parts in _shell_segments(_without_heredoc_bodies(command)):
        index = 0
        for _ in range(12):
            while index < len(parts) and _is_shell_assignment(parts[index]):
                index += 1
            if index >= len(parts):
                break
            name = parts[index].replace("\\", "/").rsplit("/", 1)[-1]
            if name in {"env", "sudo", "command", "time", "nice", "nohup", "timeout"}:
                index = _skip_wrapper_options(parts, index + 1, name)
                if name == "timeout":
                    index += 1
                continue
            break
        if index >= len(parts):
            continue
        name = parts[index].replace("\\", "/").rsplit("/", 1)[-1]
        if name in {"cd", "pushd", "popd", "which"}:
            continue
        if name == "type" and not any(re.match(r"^[A-Za-z]:/", token) for token in parts[index + 1:]):
            continue  # POSIX type queries executables; Windows type reads a file.
        if name in {"cmd", "cmd.exe"} and _nesting < 3:
            inner = _cmd_script_tokens(parts, index)
            if inner:
                script = inner[0] if len(inner) == 1 else shlex.join(inner)
                paths.extend(_extract_bash_paths(script, _nesting=_nesting + 1))
            continue
        if name in {"powershell", "powershell.exe", "pwsh", "pwsh.exe"} and _nesting < 3:
            payload = _powershell_payload(parts, index, _nesting)
            if payload is not None:
                mode, body = payload
                if mode == "file" and isinstance(body, str) and body not in {"-", ".", "..", "/"}:
                    paths.append(body)
                elif mode == "command":
                    script = body if isinstance(body, str) else shlex.join(body)
                    paths.extend(_extract_bash_paths(script, _nesting=_nesting + 1))
            continue
        if name in {"bash", "dash", "ksh", "sh", "zsh"} and _nesting < 3:
            options = index + 1
            script = None
            while options < len(parts) and parts[options].startswith("-"):
                if "c" in parts[options].lstrip("-") and options + 1 < len(parts):
                    script = parts[options + 1]
                    break
                options += 1
            if script is not None:
                paths.extend(_extract_bash_paths(script, _nesting=_nesting + 1))
                continue
        for token in parts[index + 1:]:
            if not _QUALIFIED_PATH.match(token) or "\n" in token:
                continue
            path = token.rstrip(",:")
            if path.replace("\\", "/").rstrip("/") in {"", ".", ".."}:
                continue
            components = [part for part in path.replace("\\", "/").split("/") if part]
            if components and any(char.isalnum() for char in components[-1]):
                paths.append(path)
    return paths


def _is_skill_definition_path(path: str) -> bool:
    """True when *path* is a skill definition file (``SKILL.md``)."""
    name = path.replace("\\", "/").rstrip("/").rsplit("/", 1)[-1]
    return bool(name) and name.lower() == "skill.md"


def _literal_shell_path(value: object) -> str:
    """Use a recorded literal without expanding variables, globs, or home paths."""
    if not isinstance(value, str) or value.startswith("~") or re.search(r"[$`*?\[\]\x00\r\n]", value):
        return ""
    return value.replace("\\", "/")


def _shell_file_operands(command: str, workdir: object) -> list[tuple[str, str, str]]:
    """Return literal reader/search operands under a recorded shell directory.

    A leading, literal ``cd ... &&`` establishes the directory for its
    guarded command chain. Stop at branch separators or directory changes.
    Paths are resolved lexically so foreign captures need no local files.
    """
    directory = _literal_shell_path(workdir)
    paths = []
    parts: list[str] = []
    first_stage = True
    for token in [*_shell_tokens(_without_heredoc_bodies(command)), "\n"]:
        if token.startswith("#"):
            token = "\n"
        if not token or not all(char in _SHELL_PUNCTUATION for char in token):
            parts.append(token)
            continue
        if not parts:
            if not token.strip():
                continue
            break

        name = _shell_name(parts[0])
        if first_stage and parts[0] == "cd" and token.strip() == "&&":
            args = parts[2:] if parts[1:2] == ["--"] else parts[1:]
            directory = _literal_shell_path(args[0]) if len(args) == 1 else ""
            if not _ABSOLUTE_PATH.match(directory):
                break
        elif not _ABSOLUTE_PATH.match(directory) or name in {"cd", "pushd", "popd", "source", ".", "eval", "exec"}:
            break
        else:
            if name in _FILE_SEARCH_COMMANDS:
                _, operands = _search_operands(parts)
                interaction = "search"
            elif name in _FILE_READ_COMMANDS and not (
                name == "sed" and any(option.startswith(("-i", "--in-place")) for option in parts[1:])
            ):
                operands = _read_operands(parts)
                interaction = "read"
            else:
                operands = []
                interaction = ""
            for operand in operands:
                path = _literal_shell_path(operand)
                if path.rstrip("/") not in {"", "-", ".", ".."}:
                    resolved = path if _ABSOLUTE_PATH.match(path) else posixpath.join(directory, path)
                    paths.append((path, posixpath.normpath(resolved), interaction))

        first_stage = False
        parts = []
        if token.strip() not in {"&&", "|"}:
            break
    return paths


def extract_file_interactions(steps: list[dict]) -> list[dict]:
    """Extract file path references from every tool call in parsed steps.

    Returns a list of records: {step, tool, path, type, tokens}
    where type is one of: read, write, search, skill.
    """
    interactions: list[dict] = []

    for step in steps:
        step_idx = step["index"]
        step_tokens = step["tokens"]["total"]

        for tc in step.get("tool_calls", []):
            tool_name = tc.get("tool_name", "")
            inp = tc.get("input", {})
            if not isinstance(inp, dict):
                inp = {}

            found_paths: list[tuple[str, str]] = []  # (path, interaction_type)

            # Structured file tools — try every candidate field name so the
            # extractor works across schema spellings (snake_case / camelCase).
            if tool_name in _TOOL_FILE_FIELDS:
                fields, itype = _TOOL_FILE_FIELDS[tool_name]
                for field in fields:
                    path = inp.get(field, "")
                    if path:
                        found_paths.append((str(path), itype))
                        break
                if itype == "write":
                    # One Codex apply_patch can write several files.
                    found_paths.extend((path, itype) for path in _write_target_paths(inp)
                                       if (path, itype) not in found_paths)

            # Search tools — extract path (directory) and pattern (for Glob only)
            elif tool_name in _TOOL_SEARCH_FIELDS:
                _, itype = _TOOL_SEARCH_FIELDS[tool_name]
                path = inp.get("path", "")
                if path and str(path).replace("\\", "/").rstrip("/") not in {"", ".", ".."}:
                    found_paths.append((str(path), itype))
                # Glob patterns are file paths; Grep patterns are text regexes
                if tool_name in ("Glob", "glob"):
                    pattern = inp.get("pattern", "")
                    if pattern:
                        found_paths.append((str(pattern), itype))

            # Bash — heuristic path extraction
            elif tool_name in BASH_TOOL_NAMES:
                command = inp.get("command", "")
                if isinstance(command, str) and command:
                    workdir = inp.get("workdir") or inp.get("cwd") or step.get("cwd")
                    operands = _shell_file_operands(command, workdir)
                    found_paths.extend(dict.fromkeys((path, kind) for _, path, kind in operands))
                    covered = Counter(operand for operand, _, _ in operands)
                    for p in _extract_bash_paths(command):
                        operand = p.replace("\\", "/")
                        if covered[operand]:
                            # Another stage may use the same operand for a write.
                            covered[operand] -= 1
                            continue
                        # Classify: if command looks like a write operation
                        write_cmds = ("mv ", "cp ", "rm ", "mkdir ", "touch ",
                                      "> ", ">> ", "tee ")
                        itype = "write" if any(command.strip().startswith(c) or f" {c}" in command for c in write_cmds) else "read"
                        found_paths.append((p, itype))

            skill = _parse_skill_name(tool_name, inp)
            if skill:
                found_paths.append((f"skill:{skill}", "skill"))

            for path, itype in found_paths:
                # Normalize backslashes to forward slashes for consistency
                path = path.replace("\\", "/")
                if itype == "read" and _is_skill_definition_path(path):
                    itype = "skill"
                interactions.append({
                    "step": step_idx,
                    "tool": tool_name,
                    "path": path,
                    "type": itype,
                    "tokens": step_tokens,
                })

    return interactions


def identify_target_files(steps: list[dict]) -> set[str]:
    """Identify target files: files in patch parts + successful Edit/Write calls."""
    targets: set[str] = set()

    for step in steps:
        for part in step.get("parts", []):
            if part.get("type") == "patch":
                for f in part.get("files", []):
                    if f:
                        targets.add(str(f).replace("\\", "/"))

        for tc in step.get("tool_calls", []):
            tool_name = tc.get("tool_name", "")
            # Canonical predicate, not a status set: OpenCode reports a failed
            # write as status "completed" with a non-zero metadata.exit, and
            # Claude Code as "completed" with an error field.
            if tool_name in _WRITE_TOOL_SET and not tool_call_failed(tc):
                inp = tc.get("input", {})
                if isinstance(inp, dict):
                    # OpenCode uses ``filePath``; Claude Code uses ``file_path``.
                    for path in _write_target_paths(inp):
                        # Match extract_file_interactions, which normalizes
                        # backslashes; _paths_match/normpath won't on POSIX.
                        targets.add(path.replace("\\", "/"))

    return targets


def _normalize_path(path: str) -> str:
    """Normalize a path for comparison (resolve . and .., strip trailing /)."""
    return os.path.normpath(path) if path else path


def _paths_match(a: str, b: str) -> bool:
    """Check if two paths refer to the same file (suffix match for relative vs absolute)."""
    na, nb = _normalize_path(a), _normalize_path(b)
    if na == nb:
        return True
    # One might be absolute, the other relative — check suffix match
    return na.endswith("/" + nb) or nb.endswith("/" + na)


def compute_file_targeting_metrics(
    interactions: list[dict],
    target_files: set[str],
    total_steps: int,
) -> dict:
    """Compute file-targeting efficiency metrics.

    Returns dict with:
    - steps_to_first_touch: dict[file, {absolute, relative}]
    - avg_steps_to_first_touch: float
    - exploration_ratio: float
    - per_file_token_cost: dict[file, int]
    """
    if not interactions or not target_files or total_steps == 0:
        return {
            "steps_to_first_touch": {},
            "avg_steps_to_first_touch": None,
            "exploration_ratio": None,
            "per_file_token_cost": {},
        }

    # First touch per target file
    first_touch: dict[str, int] = {}
    for target in target_files:
        for inter in interactions:
            if _paths_match(inter["path"], target):
                if target not in first_touch or inter["step"] < first_touch[target]:
                    first_touch[target] = inter["step"]

    steps_to_first_touch = {}
    for f, step_idx in first_touch.items():
        steps_to_first_touch[f] = {
            "absolute": step_idx,
            "relative": round(step_idx / total_steps, 4) if total_steps > 0 else 0,
        }

    avg_sft = None
    if first_touch:
        avg_sft = round(sum(first_touch.values()) / len(first_touch), 2)

    # Exploration ratio: unique files touched / target file count
    all_files = {_normalize_path(i["path"]) for i in interactions if i["type"] in ("read", "search")}
    exploration_ratio = round(len(all_files) / len(target_files), 2) if target_files else None

    # Per-file token cost: divide step tokens equally among files in that step
    file_token_cost: dict[str, float] = {}
    # Group interactions by step
    step_files: dict[int, list[str]] = {}
    step_tokens: dict[int, int] = {}
    for inter in interactions:
        sid = inter["step"]
        step_files.setdefault(sid, []).append(inter["path"])
        step_tokens[sid] = inter["tokens"]

    for sid, files in step_files.items():
        tok = step_tokens.get(sid, 0)
        if files and tok > 0:
            share = tok / len(files)
            for f in files:
                nf = _normalize_path(f)
                file_token_cost[nf] = file_token_cost.get(nf, 0) + share

    per_file_token_cost = {f: round(v) for f, v in sorted(file_token_cost.items(), key=lambda x: -x[1])}

    return {
        "steps_to_first_touch": steps_to_first_touch,
        "avg_steps_to_first_touch": avg_sft,
        "exploration_ratio": exploration_ratio,
        "per_file_token_cost": per_file_token_cost,
    }


# ---------------------------------------------------------------------------
# 2. Failure Chain Analysis
# ---------------------------------------------------------------------------

def _step_has_error(step: dict) -> bool:
    """Check if a step has at least one failed tool call."""
    if step_tool_error_count(step) > 0:
        return True
    return any(tool_call_failed(tc) for tc in step.get("tool_calls", []))


def detect_failure_chains(steps: list[dict]) -> list[dict]:
    """Find maximal sequences of consecutive assistant steps with errors.

    Returns list of chain dicts: {start, end, steps: [indices]}
    """
    chains: list[dict] = []
    current_chain: list[int] = []

    for step in steps:
        if step.get("role") != "assistant":
            continue  # user steps don't break chains
        if _step_has_error(step):
            current_chain.append(step["index"])
        else:
            if current_chain:
                chains.append({
                    "start": current_chain[0],
                    "end": current_chain[-1],
                    "steps": list(current_chain),
                })
                current_chain = []

    if current_chain:
        chains.append({
            "start": current_chain[0],
            "end": current_chain[-1],
            "steps": list(current_chain),
        })

    return chains


def link_chains_to_agents(
    chains: list[dict],
    steps: list[dict],
    agent_summaries: list[dict],
) -> list[dict]:
    """Annotate failure chains with parent agent spawning info.

    Returns chains with added spawning_agent and spawning_step fields where applicable.
    """
    if not agent_summaries:
        return chains

    from .metrics import effective_agent

    # Build agent_id -> spawned_by_step lookup
    spawn_map: dict[str, int] = {}
    for a in agent_summaries:
        if a.get("spawned_by_step") is not None:
            spawn_map[a["agent_id"]] = a["spawned_by_step"]

    step_map = {s["index"]: s for s in steps}

    for chain in chains:
        first_step = step_map.get(chain["start"], {})
        agent_id = effective_agent(first_step)
        if agent_id and agent_id in spawn_map:
            chain["spawning_step"] = spawn_map[agent_id]
            chain["spawning_agent"] = "main"

    return chains


def compute_failure_chain_metrics(chains: list[dict], total_assistant_steps: int) -> dict:
    """Aggregate failure chain metrics."""
    if not chains:
        return {
            "total_chains": 0,
            "total_chain_steps": 0,
            "longest_chain": 0,
            "chain_step_pct": 0.0,
        }

    total_chain_steps = sum(len(c["steps"]) for c in chains)
    longest = max(len(c["steps"]) for c in chains)

    return {
        "total_chains": len(chains),
        "total_chain_steps": total_chain_steps,
        "longest_chain": longest,
        "chain_step_pct": round(total_chain_steps / total_assistant_steps * 100, 1) if total_assistant_steps > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# 3. Root-Cause Attribution
# ---------------------------------------------------------------------------

def _error_pattern(tc: dict) -> str:
    """Extract a short error pattern from a tool call."""
    # Check explicit error field
    err = tc.get("error") or ""
    if err:
        return str(err).strip().split("\n")[0][:120]

    # Check exit code
    meta = tc.get("metadata", {})
    if isinstance(meta, dict) and meta.get("exit") not in (None, 0):
        return f"exit code {meta['exit']}"

    # Check status. Lowercased against the canonical set, or a cancelled /
    # timed-out / capitalised failure that cluster_errors already admitted via
    # tool_call_failed would fall through to "unknown error".
    status = str(tc.get("status") or "").lower()
    if status in FAILURE_STATUSES:
        output = tc.get("output", "")
        if output:
            return tool_output_text(output, errors_only=True).strip().split("\n")[0][:120]
        return f"status: {status}"

    # Last canonical signal: a failure carried only by error_type. Checked last
    # so no cluster the branches above already label can be relabelled.
    error_type = tc.get("error_type")
    if error_type:
        return str(error_type).strip()[:120]

    return "unknown error"


def cluster_errors(steps: list[dict]) -> list[dict]:
    """Group error tool calls by (display tool, error_pattern).

    Bash/shell calls are labeled with the peeled base command (via
    :func:`agent_trajviz.insight.shell_cmd.tool_chart_name`) so ``npm test`` failures
    do not collapse into a generic ``Bash: exit code`` cluster.

    Returns sorted list of cluster dicts:
    ``{tool, error_class, pattern, count, steps, first_step, last_step}``
    where ``error_class`` is ``"system"`` (scaffold) or ``"tool"`` (agentic).
    """
    clusters: dict[tuple[str, str], dict] = {}

    for step in steps:
        for tc in step.get("tool_calls", []):
            if not tool_call_failed(tc):
                continue

            display = tool_chart_name(tc)
            pattern = _error_pattern(tc)
            key = (display, pattern)

            if key not in clusters:
                clusters[key] = {
                    "tool": display,
                    "error_class": tool_call_error_kind(tc),
                    "pattern": pattern,
                    "count": 0,
                    "steps": [],
                    "first_step": step["index"],
                    "last_step": step["index"],
                }
            c = clusters[key]
            c["count"] += 1
            if step["index"] not in c["steps"]:
                c["steps"].append(step["index"])
            c["last_step"] = max(c["last_step"], step["index"])

    return sorted(clusters.values(), key=lambda c: (-c["count"], c["first_step"]))


def annotate_clusters_with_agents(
    clusters: list[dict],
    steps: list[dict],
    agent_summaries: list[dict],
) -> list[dict]:
    """Annotate error clusters with parent agent info when errors occur in sub-agents."""
    if not agent_summaries:
        return clusters

    from .metrics import effective_agent

    spawn_map: dict[str, int] = {}
    for a in agent_summaries:
        if a.get("spawned_by_step") is not None:
            spawn_map[a["agent_id"]] = a["spawned_by_step"]

    step_map = {s["index"]: s for s in steps}

    for cluster in clusters:
        first_step = step_map.get(cluster["first_step"], {})
        agent_id = effective_agent(first_step)
        if agent_id and agent_id in spawn_map:
            cluster["parent_agent"] = "main"
            cluster["parent_step"] = spawn_map[agent_id]

    return clusters


def format_root_cause_summary(clusters: list[dict]) -> list[str]:
    """Generate human-readable summary text per root-cause cluster."""
    summaries: list[str] = []
    for c in clusters:
        steps_range = f"steps {c['first_step']}..{c['last_step']}" if c["first_step"] != c["last_step"] else f"step {c['first_step']}"
        text = f"{c['count']}x {c['tool']} failures: '{c['pattern']}' ({steps_range})"
        if c.get("parent_agent"):
            text += f" \u2014 traced to {c['parent_agent']} step {c['parent_step']}"
        summaries.append(text)
    return summaries


# ---------------------------------------------------------------------------
# 4. Bottleneck Explanation
# ---------------------------------------------------------------------------

def _diagnostic_number(value: object) -> float | None:
    """Use finite recorded quantities without coercing strings or booleans."""
    try:
        return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0 and math.isfinite(value) else None
    except (OverflowError, TypeError):
        return None


def decompose_hotspot_duration(
    step: dict,
    analytics_row: dict | None = None,
    idle_gap: float | None = None,
) -> dict:
    """Decompose a step's duration into tool execution, LLM inference, and idle components.

    Returns {tool_s, inference_s, idle_s, tool_pct, inference_pct, idle_pct,
             timing_incomplete, dominant_tool}
    """
    duration = _diagnostic_number(step.get("duration")) or 0
    if duration <= 0:
        return {
            "tool_s": 0, "inference_s": 0, "idle_s": 0,
            "tool_pct": 0, "inference_pct": 0, "idle_pct": 0,
            "timing_incomplete": True, "dominant_tool": None,
        }

    if step.get("timing_source") == "model_request":
        # This interval already ends before tool execution. A preceding row
        # can belong to another agent, so neither its gap nor attached tool
        # clocks are components of this measured model request.
        return {
            "tool_s": 0, "inference_s": round(duration, 2), "idle_s": 0,
            "tool_pct": 0, "inference_pct": 100.0, "idle_pct": 0,
            "timing_incomplete": False, "dominant_tool": None,
        }

    idle_s = _diagnostic_number(idle_gap) or 0

    # Sum tool call durations
    tool_time_ms = 0.0
    timing_complete = True
    dominant_tool_name = ""
    dominant_tool_target = ""
    dominant_tool_dur = 0.0

    from .metrics import tool_call_duration_ms

    for tc in step.get("tool_calls", []):
        v = tool_call_duration_ms(tc)
        dur_ms = v if v is not None else 0
        if v is None:
            timing_complete = False

        tool_time_ms += dur_ms
        if dur_ms > dominant_tool_dur:
            dominant_tool_dur = dur_ms
            dominant_tool_name = tc.get("tool_name", "")
            inp = tc.get("input", {})
            if isinstance(inp, dict):
                for k in ("file_path", "command", "pattern", "path"):
                    if inp.get(k):
                        dominant_tool_target = str(inp[k])[:50]
                        break

    tool_s = min(tool_time_ms / 1000.0, duration)  # cap at step duration
    # inference = the step's own duration minus tool time. idle_s is the gap
    # BEFORE the step (prev completion -> this start) and is disjoint from the
    # step's duration, so it must not be subtracted here.
    inference_s = max(0, duration - tool_s)

    dominant_tool = None
    if dominant_tool_name:
        dominant_tool = {
            "name": dominant_tool_name,
            "target": dominant_tool_target,
            "duration_s": round(dominant_tool_dur / 1000.0, 2),
        }

    # All three percentages share one base — the full wall-clock span the step
    # accounts for (its own duration plus the disjoint pre-step idle gap) — so
    # they sum to ~100% and idle_pct can never exceed 100.
    total = duration + idle_s

    return {
        "tool_s": round(tool_s, 2),
        "inference_s": round(inference_s, 2),
        "idle_s": round(idle_s, 2),
        "tool_pct": round(tool_s / total * 100, 1) if total > 0 else 0,
        "inference_pct": round(inference_s / total * 100, 1) if total > 0 else 0,
        "idle_pct": round(idle_s / total * 100, 1) if total > 0 else 0,
        "timing_incomplete": not timing_complete,
        "dominant_tool": dominant_tool,
    }


def explain_hotspot(step: dict, decomposition: dict) -> str:
    """Generate a one-line explanation for a hotspot step."""
    idx = step["index"]
    dur = _diagnostic_number(step.get("duration"))
    # An estimated or invalid step duration is not stated as the step's time.
    elapsed = f"{dur:.1f}s — " if dur is not None and _supported_diagnostic_duration(step) else ""
    d = decomposition

    parts = []
    from .parser import usable_token_count

    tokens_value = step.get("tokens")
    tokens = tokens_value if isinstance(tokens_value, dict) else {}
    total = usable_token_count(tokens.get("total"))
    token_note = f" ({total:,} total tokens)" if total is not None else ""
    elapsed_label = "model request elapsed" if step.get("timing_source") == "model_request" else "unattributed step time"

    # Dominant component first
    if d["tool_pct"] >= d["inference_pct"] and d["tool_pct"] >= d["idle_pct"]:
        dt = d.get("dominant_tool")
        if dt:
            target = f": {dt['target']}" if dt["target"] else ""
            parts.append(f"{d['tool_s']}s executing tools ({dt['name']}{target} {dt['duration_s']}s)")
        else:
            parts.append(f"{d['tool_s']}s executing tools")
        if d["inference_s"] > 0:
            parts.append(f"{d['inference_s']}s {elapsed_label}{token_note}")
    elif d["idle_pct"] >= d["inference_pct"]:
        parts.append(f"{d['idle_s']}s recorded gap before step (cause unknown)")
        if d["tool_s"] > 0:
            parts.append(f"{d['tool_s']}s tool execution")
        # Mirror the other branches: never drop a component of the step's own
        # duration just because the pre-step idle gap dominates.
        if d["inference_s"] > 0:
            parts.append(f"{d['inference_s']}s {elapsed_label}{token_note}")
    else:
        parts.append(f"{d['inference_s']}s {elapsed_label}{token_note}")
        if d["tool_s"] > 0:
            parts.append(f"{d['tool_s']}s tool execution")

    if d["idle_s"] > 0 and d["idle_pct"] < d["tool_pct"] and d["idle_pct"] < d["inference_pct"]:
        parts.append(f"{d['idle_s']}s idle")

    incomplete = " [timing incomplete]" if d["timing_incomplete"] else ""
    return f"Step {idx}: {elapsed}{', '.join(parts)}{incomplete}"


# ---------------------------------------------------------------------------
# 4b. Recorded performance outliers
# ---------------------------------------------------------------------------

_BN_MIN_ABS_S = 8.0
_BN_MIN_IDLE_S = 10.0
_BN_MIN_TOOL_S = 5.0
_BN_MIN_INFERENCE_S = 15.0
_BN_MAX_ISSUES = 3


def _duration_outlier_threshold(durations: list[float]) -> float:
    """Session-relative floor: absolute minimum, or median×2 / mean+1.5σ when possible."""
    if not durations:
        return _BN_MIN_ABS_S
    from .metrics import _percentile

    median = float(statistics.median(durations))
    p90 = float(_percentile(durations, 0.90))
    floor = max(_BN_MIN_ABS_S, median * 2.0, p90)

    if len(durations) >= 8:
        mean = statistics.mean(durations)
        try:
            stdev = statistics.stdev(durations)
        except statistics.StatisticsError:
            stdev = 0.0
        if stdev > 0:
            sigma = mean + 1.5 * stdev
            # Prefer the stricter of relative floors so uniform slow runs stay quiet.
            floor = max(_BN_MIN_ABS_S, min(floor, max(median * 2.0, sigma)))
    return floor


def _classify_performance_cause(
    decomp: dict,
    step: dict,
    analytics_row: dict | None,
) -> str | None:
    """Return a legacy observation category; it does not establish a cause."""
    idle_pct = _diagnostic_number(decomp.get("idle_pct")) or 0
    tool_pct = _diagnostic_number(decomp.get("tool_pct")) or 0
    inf_pct = _diagnostic_number(decomp.get("inference_pct")) or 0
    idle_s = _diagnostic_number(decomp.get("idle_s")) or 0
    tool_s = _diagnostic_number(decomp.get("tool_s")) or 0
    inference_s = _diagnostic_number(decomp.get("inference_s")) or 0

    # A recorded gap is not evidence of queuing, rate limiting or exclusive wait.
    if idle_pct >= 40 and idle_s >= _BN_MIN_IDLE_S:
        return "idle"

    if tool_pct >= 50 and tool_s >= _BN_MIN_TOOL_S:
        return "tool"

    if inf_pct >= 50 and inference_s >= _BN_MIN_INFERENCE_S:
        if (prompt := _supported_prompt_count(step)) is not None and prompt >= 40_000:
            return "context"
        return "inference"

    return None


def _supported_prompt_count(step: dict) -> int | None:
    """Reuse the recorded prompt equation, requiring actual usable evidence."""
    from .native_evidence import get_field_evidence
    from .parser import usable_token_count
    from .prompt_construction import _observed_prompt

    tokens = step.get("tokens")
    if not isinstance(tokens, dict):
        return None
    usable = {"observed", "derived"}
    if (get_field_evidence(step, "context")["status"] in usable
            and any(usable_token_count(tokens.get(key)) is not None for key in ("context_window", "prompt_peak"))):
        return _observed_prompt(step)[0]
    atif = step.get("_atif")
    if isinstance(atif, dict):
        prompt = _observed_prompt(step)[0] if get_field_evidence(step, "tokens.input")["status"] in usable else None
        return _consistent_prompt_cache(step, prompt)
    if not all(get_field_evidence(step, "tokens." + key)["status"] in usable
               for key in ("input", "output", "cache_read", "cache_write", "total")):
        return None
    if (usable_token_count(tokens.get("reasoning")) or 0) > 0 and get_field_evidence(step, "tokens.reasoning")["status"] not in usable:
        return None
    # Legacy numeric guards deliberately accept native placeholders. Do not
    # let an unavailable occupancy extra bypass this stricter diagnostic guard.
    counted_step = {**step, "tokens": {key: value for key, value in tokens.items()
                                      if key not in {"context_window", "prompt_peak", "prompt_peak_cache_read"}}}
    return _consistent_prompt_cache(step, _observed_prompt(counted_step)[0])


def _consistent_prompt_cache(step: dict, prompt: int | None) -> int | None:
    from .native_evidence import get_field_evidence
    from .parser import usable_token_count

    if prompt is None:
        return None
    counts = [usable_token_count(step["tokens"].get(key)) for key in ("cache_read", "cache_write")
              if get_field_evidence(step, "tokens." + key)["status"] in {"observed", "derived"}]
    return None if any(count is None for count in counts) or sum(count for count in counts if count is not None) > prompt else prompt


def _supported_diagnostic_duration(step: dict) -> bool:
    from .native_evidence import get_field_evidence

    fact = get_field_evidence(step, "duration")
    return (fact["status"] in {"observed", "derived"}
            or fact["basis"] == "unstamped_normalized_snapshot")


def _recorded_completion(step: dict) -> bool:
    """Whether the step's completion is a recorded time rather than an estimate.

    A supported duration implies one. A completion clock also counts without
    a supported duration unless the duration is marked estimated: a Codex
    child without task_complete ends at its last record.
    """
    if _supported_diagnostic_duration(step):
        return True
    from .native_evidence import get_field_evidence

    return (bool(_diagnostic_number(step.get("time_completed_ms")))
            and get_field_evidence(step, "duration")["status"] != "estimated")


def _recorded_pre_step_gap(previous: dict | None, analytics_row: dict | None) -> float:
    """A pre-step gap counts only when the previous step's completion is recorded."""
    if previous is None or analytics_row is None or not _recorded_completion(previous):
        return 0.0
    return _diagnostic_number(analytics_row.get("idle_before_s")) or 0.0


def _gap_only_decomposition(idle_s: float) -> dict:
    """Components of a step whose own duration is unsupported: only the gap before it."""
    return {
        "tool_s": 0, "inference_s": 0, "idle_s": round(idle_s, 2),
        "tool_pct": 0, "inference_pct": 0, "idle_pct": 100.0,
        "timing_incomplete": True, "dominant_tool": None,
    }


def detect_performance_bottlenecks(
    steps: list[dict],
    step_analytics: list[dict],
    *,
    max_issues: int = _BN_MAX_ISSUES,
) -> list[dict]:
    """Describe duration outliers with supported components and unknown cause.

    A supported duration above a session-relative floor is described by its
    dominant recorded gap, tool duration or model/residual interval. A context
    observation also needs usable recorded prompt evidence. Completion totals
    and analytics cache ratios do not establish context size, weak cache reuse
    or an explanation.

    A gap counts only after a recorded completion of the previous step, and a
    model request has none of its own (see ``decompose_hotspot_duration``). A
    recorded gap is held to the idle minimums rather than the session floor,
    whatever the step's own duration evidence: that floor comes from supported
    durations (in Codex only turn-final steps), and one long step can set it.
    A step whose own duration is estimated or unsupported shows only that gap.

    Returns
    -------
    list[dict]
        ``step_idx``, ``duration``, ``cause``, ``title``, ``detail``, ``why``,
        ``decomposition``, ``explanation``.
    """
    asst = [
        (position, s) for position, s in enumerate(steps)
        if s.get("role") == "assistant" and (_diagnostic_number(s.get("duration")) or 0) > 0
    ]
    if not asst:
        return []

    # Only supported durations set the floor or are ranked as the step's time.
    durations = [float(s["duration"]) for _, s in asst if _supported_diagnostic_duration(s)]
    threshold = _duration_outlier_threshold(durations)
    indices = Counter(step.get("index") for step in steps)
    analytics_indices = Counter(row.get("index") for row in step_analytics)
    analytics_map = {a["index"]: a for a in step_analytics if indices[a.get("index")] == analytics_indices[a.get("index")] == 1}

    candidates: list[tuple[float, dict]] = []
    for position, step in asst:
        duration = float(step["duration"])
        supported = _supported_diagnostic_duration(step)
        idx = int(step["index"])
        analytics_row = analytics_map.get(idx)
        idle_gap = _recorded_pre_step_gap(steps[position - 1] if position else None, analytics_row)
        own_s = duration if supported else 0.0
        # A pre-step gap sits outside the elapsed time of the step itself. Below
        # the floor, or without a supported duration, only a gap can be shown.
        outlier = supported and own_s + idle_gap >= threshold
        if not outlier and idle_gap < _BN_MIN_IDLE_S:
            continue
        if supported:
            decomp = decompose_hotspot_duration(step, analytics_row, idle_gap)
        elif step.get("timing_source") == "model_request":
            continue  # no gap of its own, as in decompose_hotspot_duration
        else:
            decomp = _gap_only_decomposition(idle_gap)
        cause = _classify_performance_cause(decomp, step, analytics_row)
        if cause is None or (not outlier and cause != "idle"):
            continue

        explanation = explain_hotspot(step, decomp)
        dt = decomp.get("dominant_tool") or {}
        tool_name = str(dt.get("name") or "tool")
        tool_target = str(dt.get("target") or "")
        tool_s = float(decomp.get("tool_s") or 0)
        idle_s = float(decomp.get("idle_s") or 0)

        if cause == "idle":
            title = f"Recorded gap before #{idx} ({idle_s:.0f}s gap)"
            detail = explanation[:200]
            why = (
                "The recording shows a timestamp gap before this step. Activity during the gap and its cause are unknown."
            )
        elif cause == "tool":
            label = f"{tool_name}: {tool_target}" if tool_target else tool_name
            short = label if len(label) <= 40 else (label[:37] + "…")
            title = f"Long recorded tool time: {short} ({tool_s:.1f}s)"
            # Keep the full label (title truncates it) so the UI can show the
            # whole command/target in the folded detail.
            detail = f"{label} — {explanation}"[:200]
            why = (
                "Recorded tool durations are the largest measured component. Exclusive wait and the cause of the duration are unknown."
            )
        elif cause == "context":
            title = f"Long step with recorded context at #{idx} ({duration:.1f}s)"
            detail = explanation[:200]
            why = (
                "A large recorded prompt or context accompanies this long step. The contributions of context size "
                "and cache reuse to its duration are unknown."
            )
        else:  # inference
            title = f"Long recorded step at #{idx} ({duration:.1f}s)"
            detail = explanation[:200]
            why = (
                "The recording shows a long model-request or residual interval. Its cause is unknown."
            )

        # Prefer the largest wall impact: supported own duration plus the gap.
        candidates.append((own_s + float(decomp.get("idle_s") or 0), {
            "step_idx": idx,
            "duration": duration,
            "cause": cause,
            "title": title,
            "detail": detail,
            "why": why,
            "decomposition": decomp,
            "explanation": explanation,
        }))

    candidates.sort(key=lambda candidate: candidate[0], reverse=True)
    return [row for _, row in candidates[:max_issues]]
