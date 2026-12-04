"""Manual and opt-in inspection of one operator-configured local source."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from threading import Lock
from time import monotonic
from typing import Any
from uuid import uuid4

import gradio as gr

from ...i18n import text
from ..live_source import LiveRevision, LiveSource
from ..native_evidence import get_field_evidence
from ..session import session_from_run
from ..tool_failure import step_has_success, tool_call_failed
from .load import pack_load_outputs
from .shared import SharedState, is_latest_run, record_latest_run_if_current

logger = logging.getLogger(__name__)

CSS = """
#live-source-controls{align-items:center;gap:8px;min-width:0}
#live-source-controls>*{min-width:0;max-width:100%}
#live-source-panel{min-width:0;overflow-wrap:anywhere}
#live-source-controls button{white-space:normal;min-height:38px;line-height:1.3}
#live-source-accept:disabled{display:none}
.live-source-status{color:#475569;font-size:13px;overflow-wrap:anywhere}
@media(max-width:640px){#live-source-controls{flex-wrap:wrap}}
"""

_STATUS = {
    "opened": "Snapshot loaded.",
    "appended": "Snapshot updated from the configured source.",
    "unchanged": "No new complete records. The displayed snapshot is unchanged.",
    "pending_tail": "The final record is still being written. The previous snapshot is unchanged.",
    "waiting_for_records": "Waiting for complete records in the configured source.",
    "invalid_record": "The source contains an invalid complete record. The previous snapshot is unchanged.",
    "unsupported_source": "This source is not a supported native JSONL recording.",
    "replaced_needs_confirmation": "The source was replaced. Accept the replacement to load a new snapshot.",
    "rewritten_needs_confirmation": "The source was rewritten. Accept the replacement to load a new snapshot.",
    "truncated_needs_confirmation": "The source was truncated. Accept the replacement to load a new snapshot.",
    "replaced": "The replacement source was loaded as a new snapshot.",
    "rewritten": "The rewritten source was loaded as a new snapshot.",
    "truncated": "The truncated source was loaded as a new snapshot.",
    "changed_during_read": "The source changed while it was read. Refresh again.",
    "size_limit": "The source exceeds the inspection limit. The previous snapshot is unchanged.",
    "source_missing": "The configured source is unavailable. The previous snapshot is unchanged.",
    "source_unreadable": "The configured source is unavailable. The previous snapshot is unchanged.",
    "scope_unavailable": "The configured source cannot be read safely. The previous snapshot is unchanged.",
}
_FAMILY_STATUS = {
    "unsupported_source": "Live family inspection requires a Claude Code or Codex JSONL parent.",
    "replaced_needs_confirmation": "A file in the live family was removed or changed. Accept the replacement to load the family again.",
    "replaced": "The updated source family was loaded as a new snapshot.",
}
_EMPTY = "Open or refresh the configured local JSONL source."
_OTHER = "Another trajectory is displayed. Refresh to open the configured source."
_FAILED = "The source could not be refreshed. The previous snapshot is unchanged."
_SUPERSEDED = "The displayed trajectory changed. Refresh the configured source again."
# Keyed by how the loader graded the waiting calls, which decides what the
# Tool Success and Issues cards make of them.
_WAITING = {
    "unrecorded": ("Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
                   "arrive, the Tool Success and Issues cards count them as calls with no recorded outcome."),
    "failed": ("Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
               "arrive, the Tool Success and Issues cards count them as failed."),
    "mixed": ("Tool calls still waiting for a result at the end of this snapshot: {count}. Until their results "
              "arrive, the Tool Success and Issues cards count {failed} of them as failed and the others as calls "
              "with no recorded outcome."),
}
_UNRECOVERED = ("The last failed tool call has no successful tool call in a later step of this snapshot, "
                "so no recovery is recorded yet and Issues may report that the agent did not recover.")
# The analysis brief is model-facing English, like every other brief section.
_BRIEF_INTRO = ("This brief describes a live snapshot of a session file that may still be growing. "
                "Records written after the snapshot are not included.")
_BRIEF_WAITING = ("calls_waiting_for_result: {count}. No result is recorded for these calls yet; they may still be "
                  "running. Until their results arrive, the sections above count each one as graded below: "
                  "\"failed\" as a failed tool call, \"not recorded\" as a tool outcome that was not recorded. "
                  "Describe them as awaiting results, not as failures or missing evidence.")
_BRIEF_UNRECOVERED = ("last_failure_without_later_success: step {step} {tools}. No later step of this snapshot "
                      "has a successful tool call, so FAILURES may list its error cluster as unrecovered. The "
                      "agent's next steps may not be recorded yet; do not conclude that it failed to recover.")
_BRIEF_CALL_CAP = 12

_AUTO_PAUSED = "Auto-refresh is paused."
_AUTO_RUNNING = "Auto-refresh checks about every {seconds} seconds."
_READY = "Snapshot ready to display."
AUTO_REFRESH_SECONDS = 10
# Browser interval and server arrival can drift slightly between consecutive ticks.
_MIN_CHECK_SECONDS = AUTO_REFRESH_SECONDS - 1
_CHANGED = frozenset({"opened", "appended", "replaced", "rewritten", "truncated"})
_CHECKABLE = frozenset({"unchanged", "pending_tail"})
_CONFIRMATION = frozenset({"replaced_needs_confirmation", "rewritten_needs_confirmation", "truncated_needs_confirmation"})


@dataclass
class LiveRefs:
    refresh: gr.Button
    accept: gr.Button
    status: gr.HTML
    state: gr.State
    ticket: gr.State
    committed: gr.State
    automatic: gr.Checkbox
    timer: gr.Timer


@dataclass
class _Pending:
    ticket: str
    generation: int
    base: Any
    revision: LiveRevision
    status: str
    automatic: bool


@dataclass
class _Session:
    revision: LiveRevision | None = None
    generation: int = 0
    pending: _Pending | None = None
    # Tickets replaced by a newer refresh of the same displayed run. That
    # refresh reports its own status, so their adoption ends without changes.
    refreshed: set[str] = field(default_factory=set, repr=False)
    message: str = _EMPTY
    auto_ready: bool = False
    automatic: bool = False
    auto_epoch: int = 0
    next_poll_at: float = 0.0
    lock: Any = field(default_factory=Lock, repr=False)

    def set_automatic(self, enabled: bool) -> None:
        if self.automatic == enabled:
            return
        self.auto_epoch += 1
        self.automatic = enabled
        if enabled:
            self.next_poll_at = monotonic() + _MIN_CHECK_SECONDS
        elif self.pending is not None and self.pending.automatic:
            self.pending = None

def _tool_calls(step: Any) -> list[dict]:
    calls = step.get("tool_calls") if isinstance(step, dict) else None
    return [call for call in calls if isinstance(call, dict)] if isinstance(calls, list) else []


def _unanswered(call: dict) -> bool:
    # With neither an outcome nor an output recorded, the snapshot holds no
    # result record for the call. Loaders grade such a call as unknown or,
    # like Codex and DSH, as an error, so its evidence decides.
    return all(get_field_evidence(call, field, tool=True)["status"] == "unavailable"
               for field in ("tool_outcomes", "tool_outputs"))


def _recorded_at(call: dict) -> int | None:
    """Index of the source record that made the call, when one was kept."""
    refs = get_field_evidence(call, "tool_inputs", tool=True)["source_refs"]
    return min((ref["raw_index"] for ref in refs if type(ref.get("raw_index")) is int), default=None)


def _waiting_calls(steps: list[dict]) -> list[tuple[dict, dict]]:
    """Unanswered calls that nothing later in the snapshot passed over, with their steps.

    All main-conversation steps form one agent, whatever preset each names,
    and a call waits only in its agent's latest step. Codex attaches every
    unanswered call to its final message, so a call recorded before the step
    holding it began was passed over as well. A sub-agent runs only while the
    call that spawned it waits; one spawned outside the snapshot may run.
    """
    def agent(step: dict) -> tuple:
        name = step.get("agent")
        return ("sub-agent", name if isinstance(name, str) else "") if step.get("is_sub_agent") is True else ("main",)

    latest = {agent(step): step for step in steps}
    owners: dict[str, list[tuple[dict, dict]]] = {}
    for step in steps:
        for call in _tool_calls(step):
            if isinstance(call.get("tool_id"), str) and call["tool_id"]:
                owners.setdefault(call["tool_id"], []).append((step, call))

    def waits(step: dict, call: dict) -> bool:
        spawns: set[str] = set()
        while True:
            if not _unanswered(call) or latest[agent(step)] is not step or step.get("role") != "assistant":
                return False
            start, recorded = step.get("raw_index"), _recorded_at(call)
            if type(start) is int and recorded is not None and recorded < start:
                return False
            spawn = step.get("_spawn_call_id")
            if step.get("is_sub_agent") is not True or not isinstance(spawn, str) or len(owners.get(spawn, ())) != 1:
                return True
            if spawn in spawns:
                return False
            spawns.add(spawn)
            step, call = owners[spawn][0]

    return [(step, call) for step in steps if latest[agent(step)] is step
            for call in _tool_calls(step) if waits(step, call)]


def _recorded_failure(call: dict) -> bool:
    return tool_call_failed(call) and not _unanswered(call)


def _unrecovered(steps: list[dict]) -> dict | None:
    """The step of the last recorded failure, when no later step has a successful call.

    As in the recovery walk behind Issues, the calls of one step count as
    concurrent: the order they are listed in is not when their results came.
    """
    failed = [position for position, step in enumerate(steps) if any(map(_recorded_failure, _tool_calls(step)))]
    if not failed or any(step_has_success({"tool_calls": _tool_calls(step)}) for step in steps[failed[-1] + 1:]):
        return None
    return steps[failed[-1]]


def _in_progress(run: Any) -> tuple[list[tuple[dict, dict]], dict | None]:
    steps = [step for step in run.steps if isinstance(step, dict)]
    return _waiting_calls(steps), _unrecovered(steps)


def _snapshot_notes(run: Any) -> list[str]:
    """Name in-progress work that analysis grades like a finished recording.

    A snapshot is analyzed exactly like a direct import of the same bytes, so
    a running call counts as unrecorded (Codex and DSH: failed), and a failure
    whose recovery is not written yet counts as unrecovered. The notes say
    how the cards on screen count that work.
    """
    waiting, failure = _in_progress(run)
    notes = []
    if waiting:
        failed = sum(tool_call_failed(call) for _step, call in waiting)
        if not failed:
            notes.append(text(_WAITING["unrecorded"], count=len(waiting)))
        elif failed == len(waiting):
            notes.append(text(_WAITING["failed"], count=len(waiting)))
        else:
            notes.append(text(_WAITING["mixed"], count=len(waiting), failed=failed))
    if failure is not None:
        notes.append(text(_UNRECOVERED))
    return notes


def _brief_label(value: Any, limit: int = 80) -> str:
    """Recorded text as one short line of the brief."""
    words = " ".join(str(value).split()) or "?"
    return words if len(words) <= limit else words[:limit - 1] + "…"


def _brief_call(step: dict, call: dict) -> str:
    agent, name = "", step.get("agent")
    if step.get("is_sub_agent") is True:
        agent = f" (sub-agent {_brief_label(name)})" if name else " (sub-agent)"
    grade = "failed" if tool_call_failed(call) else "not recorded"
    return f"- step {step.get('index')} {_brief_label(call.get('tool_name') or '?')}{agent}: {grade}"


def _live_brief(brief: Any, run: Any) -> Any:
    """The analysis brief plus what the snapshot leaves in progress.

    Its other sections grade the snapshot like a finished recording; this
    one names the verdicts that may only mean the work is still running.
    """
    waiting, failure = _in_progress(run)
    if not isinstance(brief, str) or not brief or (not waiting and failure is None):
        return brief
    lines = ["## LIVE_SNAPSHOT", _BRIEF_INTRO]
    if waiting:
        lines.append(_BRIEF_WAITING.format(count=len(waiting)))
        lines += [_brief_call(step, call) for step, call in waiting[:_BRIEF_CALL_CAP]]
        if len(waiting) > _BRIEF_CALL_CAP:
            lines.append(f"- … {len(waiting) - _BRIEF_CALL_CAP} more")
    if failure is not None:
        names = list(dict.fromkeys(_brief_label(call.get("tool_name") or "?")
                                   for call in _tool_calls(failure) if _recorded_failure(call)))
        tools = ", ".join(names[:6]) + (", …" if len(names) > 6 else "")
        lines.append(_BRIEF_UNRECOVERED.format(step=failure.get("index"), tools=tools))
    return brief.rstrip("\n") + "\n\n" + "\n".join(lines) + "\n"


def status_html(message: str, revision: LiveRevision | None = None, *, displayed: bool = True,
                automatic: bool = False) -> str:
    result = text(message)
    if revision is not None:
        result += " " + text("Last accepted live revision {revision} · {steps} steps.",
                              revision=revision.number, steps=len(revision.run.steps))
        if displayed:
            # The notes describe the trajectory on screen, so they are left
            # out while another loaded trajectory replaces the live revision.
            result += "".join(" " + note for note in _snapshot_notes(revision.run))
    result += " " + (text(_AUTO_RUNNING, seconds=AUTO_REFRESH_SECONDS) if automatic else text(_AUTO_PAUSED))
    return "<div class='live-source-status' role='status'>" + result + "</div>"


def layout(*, include_family: bool = False) -> LiveRefs:
    with gr.Accordion("Live source", open=True, elem_id="live-source-panel"):
        if include_family:
            gr.Markdown("Refresh the local JSONL source selected at launch before enabling auto-refresh.")
            gr.Markdown("This live source includes the selected Claude Code or Codex subagent tree.")
        else:
            gr.Markdown("Refresh the local JSONL source selected at launch before enabling auto-refresh. Only that file is read.")
        with gr.Row(elem_id="live-source-controls"):
            refresh = gr.Button("Refresh live source", size="sm", min_width=160, elem_id="live-source-refresh")
            accept = gr.Button("Accept replacement", size="sm", min_width=160, interactive=False,
                               elem_id="live-source-accept")
            automatic = gr.Checkbox(label="Auto-refresh this source", value=False, interactive=False,
                                    elem_id="live-source-auto", min_width=180)
        status = gr.HTML(status_html(_EMPTY), elem_id="live-source-status")
        timer = gr.Timer(AUTO_REFRESH_SECONDS, active=False)
        state, ticket, committed = gr.State(None), gr.State(""), gr.State("")
    return LiveRefs(refresh, accept, status, state, ticket, committed, automatic, timer)


def _current(request: gr.Request, run: Any) -> bool:
    return is_latest_run(getattr(request, "session_hash", None), run)


def _automatic_controls(automatic: bool, ready: bool) -> tuple[dict, dict]:
    return gr.update(active=automatic), gr.update(value=automatic, interactive=ready)


def _replacement_control(confirmation: bool = False) -> dict:
    return gr.update(interactive=confirmation)


def bind(refs: LiveRefs, *, source: LiveSource, shared: SharedState, slots: dict[str, Any],
         load_events: tuple = ()) -> tuple:
    """Stage refreshes, then adopt only changed, still-current snapshots.

    Status-only results never emit a new ticket, and only a committed
    snapshot changes ``refs.committed``, so existing load hooks run once per
    adopted snapshot. The source capability and all revisions remain
    server-owned.
    """
    read_lock = Lock()

    def acquire(run, state, request, *, accept=False, automatic=False):
        skipped = (gr.skip(),) * 6
        if not _current(request, run) or (automatic and not isinstance(state, _Session)):
            return skipped
        session = state if isinstance(state, _Session) else _Session()
        # Timer events never wait to start another read behind a busy source.
        if not read_lock.acquire(blocking=not automatic):
            return skipped
        try:
            with session.lock:
                if not _current(request, run):
                    return skipped
                previous = session.revision
                if automatic:
                    if not session.automatic:
                        return skipped
                    if previous is None or previous.run is not run:
                        session.set_automatic(False)
                        session.auto_ready = False
                        session.message = _OTHER if run is not None else _EMPTY
                        return (status_html(session.message), _replacement_control(), session, gr.skip(),
                                *_automatic_controls(False, False))
                    now = monotonic()
                    if now < session.next_poll_at or session.pending is not None:
                        return skipped
                    session.next_poll_at = now + _MIN_CHECK_SECONDS
                if session.pending is not None and session.pending.base is run:
                    session.refreshed.add(session.pending.ticket)
                session.generation += 1
                generation, auto_epoch = session.generation, session.auto_epoch
                session.pending = None
            try:
                refreshed = source.refresh(previous, accept_replacement=accept)
                code, revision = refreshed.status, refreshed.revision
            except Exception:  # noqa: BLE001 -- no source paths or recorded values in browser errors
                code, revision = "refresh_failed", previous
            with session.lock:
                if (generation != session.generation or not _current(request, run)
                        or (automatic and auto_epoch != session.auto_epoch)):
                    return skipped
                message = _STATUS.get(code, _FAILED)
                if source.includes_family:
                    message = _FAMILY_STATUS.get(code, message)
                changed = code in _CHANGED or (code == "unchanged" and revision is not None and run is not revision.run)
                mode_before = session.automatic, session.auto_ready
                if accept or (not changed and code not in _CHECKABLE):
                    session.set_automatic(False)
                    session.auto_ready = False
                elif not changed:
                    session.auto_ready = previous is not None and previous.run is run
                mode_after = session.automatic, session.auto_ready
                controls = _automatic_controls(*mode_after) if mode_after != mode_before else (gr.skip(), gr.skip())
                displayed = previous is not None and previous.run is run
                if not changed or revision is None:
                    session.message = message
                    return (status_html(message, previous, displayed=displayed, automatic=session.automatic),
                            _replacement_control(code in _CONFIRMATION), session, gr.skip(), *controls)
                # Reopening a previously viewed revision needs a fresh run identity
                # so late work from its earlier activation cannot become current.
                if code == "unchanged":
                    revision = replace(revision, run=replace(revision.run))
                    message = _STATUS["opened"]
                ticket = uuid4().hex
                session.pending = _Pending(ticket, generation, run, revision, message, automatic)
                return (status_html(_READY, previous, displayed=displayed, automatic=session.automatic),
                        _replacement_control(), session, ticket, *controls)
        finally:
            read_lock.release()

    def refresh_live_source(run, state, request: gr.Request):
        return acquire(run, state, request)

    def accept_live_replacement(run, state, request: gr.Request):
        return acquire(run, state, request, accept=True)

    def poll_live_source(run, state, request: gr.Request):
        return acquire(run, state, request, automatic=True)

    def set_live_auto_refresh(enabled, run, state, request: gr.Request):
        if not isinstance(state, _Session) or not _current(request, run):
            return (gr.skip(),) * 3
        with state.lock:
            if not _current(request, run):
                return (gr.skip(),) * 3
            revision = state.revision
            ready = state.auto_ready and revision is not None and revision.run is run
            state.set_automatic(enabled is True and ready)
            return (status_html(state.message, revision if revision is not None and revision.run is run else None,
                                automatic=state.automatic),
                    *_automatic_controls(state.automatic, ready))

    inputs = [shared.state_run, refs.state]
    outputs = [refs.status, refs.accept, refs.state, refs.ticket, refs.timer, refs.automatic]
    event_options = {"inputs": inputs, "outputs": outputs, "concurrency_id": "live-source-read",
                     "concurrency_limit": 1, "show_progress": "minimal", "api_name": False}
    refs.refresh.click(fn=refresh_live_source, trigger_mode="always_last", **event_options)
    refs.accept.click(fn=accept_live_replacement, trigger_mode="always_last", **event_options)
    refs.timer.tick(fn=poll_live_source, trigger_mode="once", **event_options)
    # Pausing invalidates an in-flight automatic result without queuing behind its read.
    refs.automatic.input(fn=set_live_auto_refresh, inputs=[refs.automatic, *inputs],
                         outputs=[refs.status, refs.timer, refs.automatic], queue=False, api_name=False)

    def replaced_by_refresh(state, ticket, run, request):
        # Nothing else was loaded: the newer refresh of the displayed run
        # reports its own status and stages the snapshot to adopt instead.
        return ticket in state.refreshed and _current(request, run)

    def adopt_live_snapshot(state, ticket, run, dark, request: gr.Request):
        if not isinstance(state, _Session) or not isinstance(ticket, str):
            raise gr.Error(_SUPERSEDED)
        with state.lock:
            pending = state.pending
            if (pending is None or ticket != pending.ticket or state.generation != pending.generation
                    or pending.base is not run or not _current(request, run)):
                # Completing without changes, rather than raising, lets the
                # browser run the newer adoption it deferred behind this one.
                if replaced_by_refresh(state, ticket, run, request):
                    return gr.skip()
                raise gr.Error(_SUPERSEDED)
        packed: dict[str, Any] | None
        try:
            packed = pack_load_outputs(session_from_run(pending.revision.run), dark=bool(dark))
            # Analyze and follow-up questions read the brief, so it names
            # what is still in progress, as the status does.
            packed["state_analysis_brief"] = _live_brief(packed["state_analysis_brief"], pending.revision.run)
        except Exception:  # noqa: BLE001 -- retain the old snapshot on presentation failure
            # As for a failed upload, the cause goes to the server log and the
            # browser gets fixed text.
            logger.exception("Displaying a live snapshot failed")
            packed = None
        with state.lock:
            if state.pending is not pending or state.generation != pending.generation or not _current(request, run):
                if replaced_by_refresh(state, ticket, run, request):
                    return gr.skip()
                raise gr.Error(_SUPERSEDED)
            if packed is None:
                # The status reports it, as it does a failed read. Raising
                # would mark every panel of the unchanged snapshot as failed
                # and strand an adoption the browser deferred behind this one.
                on_screen = state.revision is not None and state.revision.run is run
                state.pending = None
                state.refreshed.clear()
                state.set_automatic(False)
                state.auto_ready = False
                state.message = _FAILED
                timer, checkbox = _automatic_controls(False, False)
                return {refs.state: state, refs.status: status_html(state.message, state.revision, displayed=on_screen),
                        refs.accept: _replacement_control(), refs.timer: timer, refs.automatic: checkbox}
            if not record_latest_run_if_current(getattr(request, "session_hash", None), run, pending.revision.run):
                raise gr.Error(_SUPERSEDED)
            state.pending = None
            state.refreshed.clear()
            checkbox = gr.skip() if state.auto_ready else gr.update(interactive=True)
            state.revision = pending.revision
            state.message, state.auto_ready = pending.status, True
            status = status_html(state.message, state.revision, automatic=state.automatic)
        return {**{slots[key]: packed[key] for key in slots}, refs.state: state,
                refs.status: status, refs.accept: _replacement_control(), refs.committed: pending.ticket,
                refs.automatic: checkbox}

    refs.ticket.change(fn=adopt_live_snapshot,
        inputs=[refs.state, refs.ticket, shared.state_run, shared.state_dark],
        outputs=[*slots.values(), refs.state, refs.status, refs.accept, refs.committed, refs.timer, refs.automatic],
        concurrency_id="live-source-adopt", trigger_mode="always_last", show_progress="minimal", api_name=False)

    def live_snapshot_loaded():
        return None

    # Other tabs attach unconditional .then hooks. Only a committed snapshot
    # changes this state, so a superseded or failed adoption cannot reset
    # the current run.
    loaded = refs.committed.change(fn=live_snapshot_loaded, api_name=False)

    bind_other_loads(refs, shared, load_events)
    return (loaded,)


def live_other_source_loaded(run, state, request: gr.Request):
    if not _current(request, run):
        return (gr.skip(),) * 4
    message = _OTHER if run is not None else _EMPTY
    if isinstance(state, _Session):
        with state.lock:
            if not _current(request, run) or (state.revision is not None and state.revision.run is run):
                return (gr.skip(),) * 4
            if state.pending is not None and state.pending.base is not run:
                state.generation += 1
                state.pending = None
            state.refreshed.clear()
            state.set_automatic(False)
            state.auto_ready = False
            state.message = message
    return status_html(message), _replacement_control(), *_automatic_controls(False, False)


def bind_other_loads(refs: LiveRefs, shared: SharedState, load_events: tuple) -> None:
    """Reset the live panel when a different source loads successfully."""
    for event in load_events:
        event.success(fn=live_other_source_loaded, inputs=[shared.state_run, refs.state],
                      outputs=[refs.status, refs.accept, refs.timer, refs.automatic], api_name=False)
