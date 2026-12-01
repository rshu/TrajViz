"""Manual inspection of one operator-configured local source."""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from threading import Lock
from typing import Any
from uuid import uuid4

import gradio as gr

from ...i18n import text
from ..live_source import LiveRevision, LiveSource
from ..session import session_from_run
from .load import pack_load_outputs
from .shared import SharedState, is_latest_run, record_latest_run

CSS = """
#live-source-controls{align-items:center;gap:8px;min-width:0}
#live-source-controls>*{min-width:0;max-width:100%}
#live-source-panel{min-width:0;overflow-wrap:anywhere}
#live-source-controls button{white-space:normal;min-height:38px;line-height:1.3}
.live-source-status{color:#475569;font-size:13px;overflow-wrap:anywhere}
@media(max-width:640px){#live-source-controls{flex-wrap:wrap}}
"""

_STATUS = {
    "opened": "Snapshot loaded. Refresh to inspect new records.",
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
_EMPTY = "Open or refresh the configured local JSONL source."
_OTHER = "Another trajectory is displayed. Refresh to open the configured source."
_FAILED = "The source could not be refreshed. The previous snapshot is unchanged."
_SUPERSEDED = "The displayed trajectory changed. Refresh the configured source again."
_CHANGED = frozenset({"opened", "appended", "replaced", "rewritten", "truncated"})


@dataclass
class LiveRefs:
    refresh: gr.Button
    accept: gr.Button
    status: gr.HTML
    state: gr.State
    ticket: gr.State


@dataclass
class _Pending:
    ticket: str
    generation: int
    base: Any
    revision: LiveRevision
    status: str


@dataclass
class _Session:
    revision: LiveRevision | None = None
    generation: int = 0
    pending: _Pending | None = None
    lock: Any = field(default_factory=Lock, repr=False)


def status_html(message: str, revision: LiveRevision | None = None) -> str:
    result = text(message)
    if revision is not None:
        result += " " + text("Last accepted live revision {revision} · {steps} steps.",
                              revision=revision.number, steps=len(revision.run.steps))
    return "<div class='live-source-status' role='status'>" + result + "</div>"


def layout() -> LiveRefs:
    with gr.Accordion("Live source", open=True, elem_id="live-source-panel"):
        gr.Markdown("Manual refresh of the local JSONL source selected at launch.")
        with gr.Row(elem_id="live-source-controls"):
            refresh = gr.Button("Refresh live source", size="sm", min_width=160, elem_id="live-source-refresh")
            accept = gr.Button("Accept replacement", size="sm", min_width=160, visible=False,
                               elem_id="live-source-accept")
        status = gr.HTML(status_html(_EMPTY), elem_id="live-source-status")
        state, ticket = gr.State(None), gr.State("")
    return LiveRefs(refresh, accept, status, state, ticket)


def bind(refs: LiveRefs, *, source: LiveSource, shared: SharedState, slots: dict[str, Any],
         load_events: tuple) -> tuple:
    """Stage refreshes, then adopt only changed, still-current snapshots.

    Status-only results never emit a new ticket, so existing load hooks do
    not run. The source capability and all revisions remain server-owned.
    """
    def current(request, run):
        return is_latest_run(getattr(request, "session_hash", None), run)

    def acquire(run, state, request, *, accept=False):
        if not current(request, run):
            return tuple(gr.skip() for _ in range(4))
        session = state if isinstance(state, _Session) else _Session()
        with session.lock:
            session.generation += 1
            generation, previous = session.generation, session.revision
            session.pending = None
        try:
            refreshed = source.refresh(previous, accept_replacement=accept)
            code, revision = refreshed.status, refreshed.revision
        except Exception:  # noqa: BLE001 -- no source paths/recorded values in browser errors
            code, revision = "refresh_failed", previous
        with session.lock:
            if generation != session.generation or not current(request, run):
                return tuple(gr.skip() for _ in range(4))
            confirmation = code in {"replaced_needs_confirmation", "rewritten_needs_confirmation", "truncated_needs_confirmation"}
            message = _STATUS.get(code, _FAILED)
            changed = code in _CHANGED or (code == "unchanged" and revision is not None and run is not revision.run)
            if not changed or revision is None:
                return status_html(message, previous), gr.update(visible=confirmation), session, gr.skip()
            # Reopening a previously viewed revision needs a fresh run identity
            # so late work from its earlier activation cannot become current.
            if code == "unchanged":
                revision = replace(revision, run=replace(revision.run))
                message = _STATUS["opened"]
            ticket = uuid4().hex
            session.pending = _Pending(ticket, generation, run, revision, message)
            return status_html("Snapshot ready to display.", previous), gr.update(visible=False), session, ticket

    def refresh_live_source(run, state, request: gr.Request):
        return acquire(run, state, request)

    def accept_live_replacement(run, state, request: gr.Request):
        return acquire(run, state, request, accept=True)

    inputs, outputs = [shared.state_run, refs.state], [refs.status, refs.accept, refs.state, refs.ticket]
    event_options = {"inputs": inputs, "outputs": outputs, "concurrency_id": "live-source-read",
                     "trigger_mode": "always_last", "show_progress": "minimal", "api_name": False}
    refs.refresh.click(fn=refresh_live_source, **event_options)
    refs.accept.click(fn=accept_live_replacement, **event_options)

    def adopt_live_snapshot(state, ticket, run, dark, request: gr.Request):
        if not isinstance(state, _Session) or not isinstance(ticket, str):
            raise gr.Error(_SUPERSEDED)
        with state.lock:
            pending = state.pending
            if (pending is None or ticket != pending.ticket or state.generation != pending.generation
                    or pending.base is not run or not current(request, run)):
                raise gr.Error(_SUPERSEDED)
        try:
            packed = pack_load_outputs(session_from_run(pending.revision.run), dark=bool(dark))
        except Exception:  # noqa: BLE001 -- retain the old snapshot on presentation failure
            raise gr.Error(_FAILED) from None
        with state.lock:
            if state.pending is not pending or state.generation != pending.generation or not current(request, run):
                raise gr.Error(_SUPERSEDED)
            state.revision, state.pending = pending.revision, None
            record_latest_run(getattr(request, "session_hash", None), pending.revision.run)
        return {**{slots[key]: packed[key] for key in slots}, refs.state: state,
                refs.status: status_html(pending.status, state.revision), refs.accept: gr.update(visible=False)}

    adopted = refs.ticket.change(fn=adopt_live_snapshot,
        inputs=[refs.state, refs.ticket, shared.state_run, shared.state_dark],
        outputs=[*slots.values(), refs.state, refs.status, refs.accept], concurrency_id="live-source-adopt",
        trigger_mode="always_last", show_progress="minimal", api_name=False)

    def live_snapshot_loaded():
        return None

    # Other tabs attach unconditional .then hooks. Return a success-only
    # barrier so a superseded/failed adoption cannot reset the current run.
    loaded = adopted.success(fn=live_snapshot_loaded, api_name=False)

    def live_other_source_loaded(run, state, request: gr.Request):
        if not current(request, run):
            return gr.skip(), gr.skip()
        if isinstance(state, _Session):
            with state.lock:
                if state.pending is not None and state.pending.base is not run:
                    state.generation += 1
                    state.pending = None
                if state.revision is not None and state.revision.run is run:
                    return gr.skip(), gr.skip()
        return status_html(_OTHER if run is not None else _EMPTY), gr.update(visible=False)

    for event in load_events:
        event.success(fn=live_other_source_loaded, inputs=[shared.state_run, refs.state],
                      outputs=[refs.status, refs.accept], api_name=False)
    return (loaded,)
