"""Turn-level task boundaries and token accounting for a loaded session."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from agent_trajviz.tool_vocab import SPAWN_TOOL_NAMES

from .formats.opencode_v2 import native_subagent_resume_requested
from .parser import spawned_child_session_id, step_token_segments, usable_token_count
from .telemetry_quality import field_observed
from .workflow_role import workflow_role
from .native_evidence import atif_metadata, atif_named_child_references, get_field_evidence, is_copied_context, is_deterministic_step

if TYPE_CHECKING:
    from agent_trajviz.api import Trajectory


def _is_child(step: dict) -> bool:
    parent_session = step.get("parent_session_id")
    return bool(step.get("is_sub_agent") or step.get("parent_agent_id")
                or (parent_session and parent_session != step.get("session_id")))


def _thread(step: dict, session_id: str, position: int) -> tuple[str, str]:
    metadata = step.get("_atif")
    if isinstance(metadata, dict) and isinstance(metadata.get("document_pointer"), str):
        return "atif:" + metadata["document_pointer"], ""
    sid = step.get("session_id") or session_id
    if not _is_child(step):
        return sid, ""
    if sid and sid not in (session_id, step.get("parent_session_id")) and "parent_agent_id" not in step:
        return sid, ""
    # Claude Code and OTLP agents can share the parent's session ID. Avoid
    # conflating an unnamed child with the root or with another unnamed child.
    return sid, step.get("agent") or f"unknown-child:{position}"


def _prompt(step: dict) -> str | None:
    if atif_metadata(step).get("is_copied_context") is True:
        return None
    if workflow_role(step) != "user" or _is_child(step):
        return None
    parts = [part for part in step.get("parts") or [] if not part.get("synthetic")]
    otel_prompt = (step.get("_otel") or {}).get("kind") == "prompt"
    if otel_prompt and not field_observed(step, "text"):
        return ""
    text_parts = [part for part in parts if part.get("type") == "text"]
    text = "\n".join(part["text"].strip() for part in text_parts
                     if not any(part.get(flag) for flag in ("hidden", "redacted", "encrypted"))
                     and part.get("observability") != "hidden" and part.get("text", "").strip())
    if text:
        return text
    if otel_prompt or text_parts or any(part.get("type") in {"file", "image", "document", "audio", "video"} for part in parts):
        # A recorded user text/attachment or telemetry prompt can lack visible
        # content. Its boundary is still evidence.
        return ""
    if not step.get("parts") and not step.get("tool_calls"):
        return (step.get("text_preview") or "").strip() or None
    return None


def _spawn_anchors(run: Trajectory, threads: list[tuple[str, str]]) -> dict[tuple[str, str], tuple[int, ...]]:
    """Match a child lane to every parent operation that launched or resumed it."""
    sessions, agents, tool_ids = defaultdict(set), defaultdict(set), defaultdict(set)
    call_links = defaultdict(set)
    parent_threads = defaultdict(set)
    atif_children = defaultdict(set)
    atif_launches: dict[tuple[str, str], set[tuple[int, int]]] = defaultdict(set)
    for step, thread in zip(run.steps, threads, strict=True):
        if is_copied_context(step) or not _is_child(step):
            continue
        sid, agent = thread
        parent_sid = step.get("parent_session_id")
        atif_scope = atif_metadata(step)
        atif_parent = atif_scope.get("parent_document_pointer")
        if isinstance(atif_parent, str):
            parent_threads[thread].add(("atif:" + atif_parent, ""))
            identity = atif_scope.get("trajectory_id")
            if run.format == "atif" and isinstance(identity, str) and identity:
                atif_children[atif_parent, identity].add(thread)
        elif parent_sid or agent:
            parent_threads[thread].add((parent_sid or sid, step.get("parent_agent_id") or ""))
        if step.get("_spawn_call_id"):
            call_links[thread].add(step["_spawn_call_id"])
        if agent and step.get("agent"):
            agents[agent].add(thread)
        elif sid and not agent:
            sessions[sid].add(thread)

    anchors: dict[tuple[str, str], set[int]] = defaultdict(set)
    for position, step in enumerate(run.steps):
        if is_copied_context(step):
            continue
        caller = threads[position]
        caller_pointer = atif_metadata(step).get("document_pointer") if run.format == "atif" else None
        for tool_index, call in enumerate(step.get("tool_calls") or []):
            if call.get("tool_id"):
                tool_ids[call["tool_id"]].add(position)
            if isinstance(caller_pointer, str):
                for identity in atif_named_child_references(step, call):
                    candidates = atif_children.get((caller_pointer, identity), set())
                    if len(candidates) == 1:
                        atif_launches[next(iter(candidates))].add((position, tool_index))
            if (call.get("tool_name") or "").split(".")[-1] not in SPAWN_TOOL_NAMES:
                continue
            meta = call.get("metadata") or {}
            if not isinstance(meta, dict) or native_subagent_resume_requested(meta):
                continue
            child_sid = spawned_child_session_id(meta, caller_session_id=caller[0])
            child_agent = meta.get("agentId")
            targets = sessions.get(child_sid, set()) | (
                agents.get(child_agent, set()) if isinstance(child_agent, str) else set()
            )
            candidates = [target for target in targets if target != caller
                          and (not parent_threads[target] or caller in parent_threads[target])]
            if len(candidates) == 1:
                anchors[candidates[0]].add(position)

    # Claude can record the launch call on a progress event even when the
    # normalized call itself has no child identifier.
    for key in ("_claude_code_sub_agents", "_otlp_sub_agents", "_codex_sub_agents"):
        for child in run.raw.get(key) or []:
            if not isinstance(child, dict):
                continue
            identity = child.get("agent_id")
            call_id = child.get("spawned_by")
            if not isinstance(identity, str) or not isinstance(call_id, str):
                continue
            for target in agents.get(identity, set()) | sessions.get(identity, set()):
                call_links[target].add(call_id)
    for target, links in call_links.items():
        candidates = {pos for call_id in links for pos in tool_ids.get(call_id, set())
                      if threads[pos] != target and (not parent_threads[target]
                                                    or threads[pos] in parent_threads[target])}
        anchors[target].update(candidates)
    for target, launches in atif_launches.items():
        # A shared turn position alone does not establish an exact ATIF launcher.
        anchors[target] = {next(iter(launches))[0]} if len(launches) == 1 else set()
    # Keep every native launch. Ownership is decided once each launch has an owner.
    return {thread: tuple(sorted(positions)) for thread, positions in anchors.items() if positions}


def _parent_positions(steps: list[dict], threads: list[tuple[str, str]]) -> list[int | None]:
    """Resolve exact causal links, scoped to a native thread or OTLP trace."""
    identities = defaultdict(set)
    for position, (step, thread) in enumerate(zip(steps, threads, strict=True)):
        if is_copied_context(step):
            continue
        for key in ("id", "message_id"):
            if step.get(key):
                identities[thread, step[key]].add(position)
        otel = step.get("_otel") or {}
        if otel.get("trace_id") and otel.get("span_id"):
            identities[otel["trace_id"], otel["span_id"]].add(position)

    parents = []
    for position, (step, thread) in enumerate(zip(steps, threads, strict=True)):
        otel = step.get("_otel") or {}
        if otel.get("trace_id") and otel.get("parent_span_id"):
            matches = identities.get((otel["trace_id"], otel["parent_span_id"]), set())
        else:
            parent_id = step.get("parent_id")
            matches = identities.get((thread, parent_id), set())
            if not matches and _is_child(step):
                atif_parent = atif_metadata(step).get("parent_document_pointer")
                parent = (("atif:" + atif_parent, "") if isinstance(atif_parent, str) else
                          (step.get("parent_session_id") or thread[0], step.get("parent_agent_id") or ""))
                matches = identities.get((parent, parent_id), set())
        parent_position = next(iter(matches)) if len(matches) == 1 else None
        parents.append(parent_position if parent_position != position else None)
    return parents


def _empty_usage() -> dict[str, int]:
    return {
        "tokens": 0, "observed": 0, "partial": 0, "missing": 0,
        "cached_input": 0, "cached_input_observed": 0,
    }


def _reported_component(step: dict, key: str) -> bool:
    field = f"tokens.{key}"
    return field_observed(step, field) and get_field_evidence(step, field)["status"] != "estimated"


def _partial_tokens(step: dict) -> int | None:
    """Count a safe lower bound when only token components are available."""
    missing = step.get("_metrics_unavailable_fields") or []
    tokens = step.get("tokens") or {}
    fields = {"input": "Input Tokens", "output": "Output Tokens",
              "cache_read": "Cache Read", "cache_write": "Cache Write"}
    otel = isinstance(step.get("_otel"), dict)
    if not otel:
        fields["reasoning"] = "Reasoning Tokens"
    counts = [
        count for key, label in fields.items() if (otel or label not in missing)
        and _reported_component(step, key)
        and (count := usable_token_count(tokens.get(key))) is not None
    ]
    if not counts:
        return None
    # The OTLP Claude profile normalizes disjoint components. Elsewhere cache
    # and reasoning can overlap input and output, so the largest is a bound.
    return sum(counts) if otel else max(counts)


def _count_usage(step: dict, usage: dict[str, int], *, estimated: bool, format_id: str) -> None:
    """Count each normalized usage row once, with coverage for absent totals."""
    if is_deterministic_step(step) or is_copied_context(step):
        return
    tokens = step.get("tokens") or {}
    total = usable_token_count(tokens.get("total"))
    missing_fields = step.get("_metrics_unavailable_fields") or []
    otel = step.get("_otel")
    if isinstance(otel, dict):
        if otel.get("kind") != "model_request":
            return
        observed = field_observed(step, "tokens.total")
    else:
        if step.get("role") != "assistant" and not total:
            return
        observed = (get_field_evidence(step, "tokens.total")["status"] in {"observed", "derived"}
                    if atif_metadata(step) else step.get("_token_total_observed"))
        if observed is None:
            observed = "Total Tokens" not in missing_fields
            # Older normalized snapshots did not retain the presence of usage.
            if format_id == "claude_code" and total == 0:
                usage["missing"] += 1
                return
    if estimated:
        usage["missing"] += 1
        return
    if get_field_evidence(step, "tokens.total")["status"] == "estimated":
        observed = False
    if total is not None and observed:
        usage["observed"] += 1
        usage["tokens"] += total
    elif (partial := _partial_tokens(step)) is not None:
        usage["partial"] += 1
        usage["tokens"] += partial
    else:
        usage["missing"] += 1

    cached = usable_token_count(tokens.get("cache_read"))
    if (cached is not None and step.get("_cache_read_observed") is not False
            and _reported_component(step, "cache_read")
            and (isinstance(otel, dict) or "Cache Read" not in missing_fields)
            and (not observed or total is None or cached <= total)):
        # Cached input is already part of the total, including when the
        # provider nests it inside the input count.
        usage["cached_input"] += cached
        usage["cached_input_observed"] += 1


def _usage_breakdown(steps: list[dict], *, estimated: bool) -> dict:
    """Known source counters, with a conservative separately derived split.

    Source input/output counters can include cache/reasoning. These counters
    are not addends. A complete canonical split is derived only when every
    input is known and reconciles; total-only rows never become fresh input.
    """
    names = {"input": "input", "cached_input": "cache_read", "cache_write": "cache_write",
             "output": "output", "reasoning": "reasoning"}
    labels = {"input": "Input Tokens", "cache_read": "Cache Read", "cache_write": "Cache Write",
              "output": "Output Tokens", "reasoning": "Reasoning Tokens"}
    rows = {name: {"tokens": None, "observed": 0, "derived": 0, "missing": 0, "basis": "unavailable"}
            for name in [*names, "fresh_input", "unclassified"]}

    def add(name, count, *, derived=False):
        row = rows[name]
        if count is None:
            row["missing"] += 1
            return
        row["tokens"] = (row["tokens"] or 0) + count
        row["derived" if derived else "observed"] += 1
        row["basis"] = "derived" if derived else "reported"

    for step in steps:
        if is_deterministic_step(step) or is_copied_context(step):
            continue
        tokens = step.get("tokens") or {}
        otel = step.get("_otel") if isinstance(step.get("_otel"), dict) else None
        if otel is not None:
            if otel.get("kind") != "model_request":
                continue
        elif step.get("role") != "assistant" and not usable_token_count(tokens.get("total")):
            continue
        missing = step.get("_metrics_unavailable_fields") or []
        total = usable_token_count(tokens.get("total"))
        total_known = (not estimated and total is not None and "Total Tokens" not in missing
                       and (atif_metadata(step) or step.get("_token_total_observed") is not False)
                       and _reported_component(step, "total"))
        known = {}
        for name, key in names.items():
            count = usable_token_count(tokens.get(key))
            observed = (not estimated and key in tokens and labels[key] not in missing
                        and _reported_component(step, key)
                        and (key != "cache_read" or step.get("_cache_read_observed") is not False)
                        and count is not None and (not total_known or count <= total))
            known[key] = count if observed else None
            add(name, known[key])
        split = step_token_segments(tokens) if total_known and all(v is not None for v in known.values()) else None
        complete = bool(split and split["reading"] != "total_only"
                        and split["cache_read"] == known["cache_read"]
                        and split["cache_write"] == known["cache_write"]
                        and (not split["reading"].startswith("cached") or known["input"] >= known["cache_read"])
                        and (not split["reading"].endswith("nested") or known["output"] >= known["reasoning"])
                        and sum(split[k] for k in ("fresh", "cache_read", "cache_write", "output", "reasoning")) == total)
        add("fresh_input", split["fresh"] if complete else None, derived=True)
        add("unclassified", 0 if complete else total if total_known else None)
    rows["unclassified"]["basis"] = "reported_totals_without_complete_split"
    return {**rows, "basis": "reported_components", "components_additive": False}


def build_task_usage_ledger(run: Trajectory, *, context: dict | None = None) -> dict:
    """Group normalized steps by genuine user turn and reconcile token totals.

    Positions index the loaded steps. Prompt indices are Workflow step IDs.
    Coverage counts normalized usage-bearing steps, which may merge multiple
    model calls. Token subtotals are lower bounds if any usage is partial or
    missing. Cached input is a component of the token subtotal with separate
    coverage. Estimates do not contribute to either reported count.
    """
    from .task_evidence import evidence_context, source_reference, task_identity

    if context is None:
        context = evidence_context(run)
    steps = run.steps
    info = run.raw.get("info") or {}
    metadata = run.raw.get("metadata") or {}
    session_id = (info.get("id") if isinstance(info, dict) else "") or (
        metadata.get("session_id") if isinstance(metadata, dict) else ""
    ) or next((step["session_id"] for step in steps
               if step.get("session_id") and not _is_child(step)), "")
    threads = [_thread(step, session_id, pos) for pos, step in enumerate(steps)]
    spawns = _spawn_anchors(run, threads)
    parents = _parent_positions(steps, threads)

    tasks, prompt_positions, latest_prompt, fallback = [], [], {}, {}
    owner: dict[int, int | None] = {}
    # A child row without an exact parent links to one node for its thread,
    # numbered after the steps, and that node links to every recorded launch.
    launch_nodes = {thread: len(steps) + index for index, thread in enumerate(spawns)}
    launch_sets = list(spawns.values())
    for position, (step, thread) in enumerate(zip(steps, threads, strict=True)):
        if is_copied_context(step):
            # Preserve inherited rows in Workflow and the unassigned coverage
            # bucket, without presenting them as newly performed task work.
            owner[position] = None
            fallback[position] = None
            continue
        prompt = _prompt(step)
        if prompt is not None:
            task_index = len(tasks)
            latest_prompt[thread] = task_index
            owner[position] = task_index
            tasks.append({"id": f"task-{task_index + 1}", "prompt": prompt,
                          "prompt_step": step.get("index", position),
                          "step_positions": [], "usage": _empty_usage()})
            prompt_positions.append(position)
        elif _is_child(step):
            fallback[position] = None
            if parents[position] is None:
                parents[position] = launch_nodes.get(thread)
        else:
            fallback[position] = latest_prompt.get(thread)

    def links(node: int) -> tuple[int, ...]:
        if node >= len(steps):
            return launch_sets[node - len(steps)]
        parent = parents[node]
        return () if parent is None else (parent,)

    # Resolve chains without recursion. A child launched or resumed more than
    # once keeps an owner only when all of its launches resolve to that same
    # owner. A corrupted cycle, and anything linked into it, contributes usage
    # to the unassigned bucket, even if it has a chronological neighbor.
    for start in range(len(steps)):
        if start in owner:
            continue
        stack, on_path = [(start, iter(links(start)))], {start}
        while stack:
            current, unvisited = stack[-1]
            pending = next((link for link in unvisited if link not in owner), None)
            if pending is not None and pending not in on_path:
                stack.append((pending, iter(links(pending))))
                on_path.add(pending)
                continue
            if pending is not None:
                owner[current] = None  # The link returns into this chain.
            elif not links(current):
                owner[current] = fallback[current]
            else:
                owners = {owner[link] for link in links(current)}
                owner[current] = owners.pop() if len(owners) == 1 else None
            stack.pop()
            on_path.discard(current)

    unassigned_positions, unassigned_usage = [], _empty_usage()
    for position, step in enumerate(steps):
        task_index = owner[position]
        task = tasks[task_index] if task_index is not None else None
        positions, usage = (task["step_positions"], task["usage"]) if task is not None else (
            unassigned_positions, unassigned_usage
        )
        positions.append(position)
        _count_usage(step, usage, estimated=run.tokens_estimated, format_id=run.format)
    for task, prompt_position in zip(tasks, prompt_positions, strict=True):
        task["stable_id"] = task_identity(context, prompt_position)
        task["stable_id_basis"] = context["stable_id_basis"]
        task["prompt_ref"] = source_reference(context, prompt_position)
        task["usage_breakdown"] = _usage_breakdown([steps[p] for p in task["step_positions"]], estimated=run.tokens_estimated)
    return {
        "schema_version": 1, "boundary_basis": "recorded_user_turn", "source": context["source"],
        "tasks": tasks,
        "usage": {key: unassigned_usage[key] + sum(task["usage"][key] for task in tasks)
                  for key in unassigned_usage},
        "unassigned_usage": unassigned_usage,
        "unassigned_step_positions": unassigned_positions,
        "usage_breakdown": _usage_breakdown(steps, estimated=run.tokens_estimated),
        "unassigned_usage_breakdown": _usage_breakdown([steps[p] for p in unassigned_positions], estimated=run.tokens_estimated),
    }


def analyze_session_tasks(run: Trajectory, *, definitions: Mapping[str, Any] | None = None) -> dict:
    """Return the task ledger and the supporting recorded work for each task."""
    from .task_evidence import build_task_evidence, evidence_context

    context = evidence_context(run)
    ledger = build_task_usage_ledger(run, context=context)
    for task in ledger["tasks"]:
        task["evidence"] = build_task_evidence(run, task, context=context)
    if definitions is not None:
        from .task_definitions import project_task_groups

        ledger["reviewed"] = project_task_groups(run, ledger, definitions)
    return ledger
