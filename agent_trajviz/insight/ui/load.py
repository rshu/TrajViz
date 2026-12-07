"""Load-path Gradio packer: merge per-tab named slot dicts."""

from __future__ import annotations

import html
import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import gradio as gr

from ...i18n import text
from ..assistant import build_analysis_brief_from_session
from ...plugins import format_label
from ..session import LoadError, LoadedSession, load_session
from . import overview_tab, patterns_tab, raw_tab, tasks_tab, upload, workflow_tab
from .shared import SharedState, record_latest_run

logger = logging.getLogger(__name__)

PackFn = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class LoadContext:
    """Layout refs handed to each registry unit when wiring Gradio outputs."""

    main_tabs: Any
    shared: SharedState
    refs: Mapping[object, Any]


@dataclass(frozen=True)
class LoadUnit:
    """One load contributor: packed values and the Gradio components they fill."""

    name: str
    pack: PackFn
    slots: Callable[[LoadContext], dict[str, Any]]
    module: Any = None


def pack_shell(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict[str, Any]:
    """Tabs visibility and Gradio state filled on load."""
    del dark, banner
    if session is None:
        return {
            # Saved AWE runs are independent of native loading, including errors.
            "main_tabs": gr.update(visible=True),
            "state_steps": [],
            "state_raw": {},
            "state_analysis_brief": "",
            "state_run": None,
        }
    return {
        "main_tabs": gr.update(visible=True),
        "state_steps": session.steps,
        "state_raw": session.raw,
        "state_analysis_brief": build_analysis_brief_from_session(session),
        "state_run": session.run,
    }


def _shell_slots(ctx: LoadContext) -> dict[str, Any]:
    return {
        "main_tabs": ctx.main_tabs,
        "state_steps": ctx.shared.state_steps,
        "state_raw": ctx.shared.state_raw,
        "state_analysis_brief": ctx.shared.state_analysis_brief,
        "state_run": ctx.shared.state_run,
    }


def _tab_unit(mod: Any) -> LoadUnit:
    """Bind a tab module's `pack_load` and `load_slots` as one registry entry."""

    def slots(ctx: LoadContext, tab: Any = mod) -> dict[str, Any]:
        return tab.load_slots(ctx.refs[tab])

    name = str(getattr(mod, "__name__", type(mod).__name__)).rsplit(".", 1)[-1]
    return LoadUnit(name=name, pack=mod.pack_load, slots=slots, module=mod)


def _overview_slots(ctx: LoadContext) -> dict[str, Any]:
    """Overview components plus the shared ranked-issues State for AI follow-ups."""
    slots = overview_tab.load_slots(ctx.refs[overview_tab])
    slots["state_overview_issues"] = ctx.shared.state_overview_issues
    return slots


LOAD_UNITS: tuple[LoadUnit, ...] = (
    LoadUnit("shell", pack_shell, _shell_slots),
    _tab_unit(upload),
    LoadUnit("overview_tab", overview_tab.pack_load, _overview_slots, overview_tab),
    _tab_unit(tasks_tab),
    _tab_unit(patterns_tab),
    _tab_unit(workflow_tab),
    _tab_unit(raw_tab),
)


def _ref_label(obj: object) -> str:
    name = getattr(obj, "__name__", None)
    if isinstance(name, str):
        return name.rsplit(".", 1)[-1]
    return repr(obj)


def _registered_tab_modules() -> frozenset[Any]:
    return frozenset(unit.module for unit in LOAD_UNITS if unit.module is not None)


def merge_packer_dicts(parts: list[Mapping[str, Any]]) -> dict[str, Any]:
    """Union packer dicts; duplicate keys are a bug."""
    packed: dict[str, Any] = {}
    for part in parts:
        overlap = packed.keys() & part.keys()
        if overlap:
            raise ValueError(f"Duplicate load slot keys: {sorted(overlap)}")
        packed.update(part)
    return packed


def collect_pack(session: LoadedSession | None = None, *, dark: bool = False, banner: str = "") -> dict[str, Any]:
    """Run every registered packer and merge."""
    return merge_packer_dicts([unit.pack(session, dark=dark, banner=banner) for unit in LOAD_UNITS])


_LOAD_SLOT_KEYS: frozenset[str] | None = None


def load_slot_keys() -> frozenset[str]:
    """Union of keys every packer emits (empty load)."""
    global _LOAD_SLOT_KEYS
    if _LOAD_SLOT_KEYS is None:
        _LOAD_SLOT_KEYS = frozenset(collect_pack())
    return _LOAD_SLOT_KEYS


def merge_load_slots(*, main_tabs, shared: SharedState, refs: Mapping[object, Any]) -> dict[str, Any]:
    """Component map for `do_load`.

    A new load-backed tab adds `pack_load` + `load_slots` on the tab module,
    one `_tab_unit(tab)` in `LOAD_UNITS`, and `refs[tab] = tab.layout()` in
    the Blocks composer.
    """
    expected = _registered_tab_modules()
    got = frozenset(refs)
    if got != expected:
        raise ValueError(
            "Load tab refs mismatch vs registry: "
            f"missing={sorted(_ref_label(m) for m in expected - got)} "
            f"extra={sorted(_ref_label(m) for m in got - expected)}"
        )
    ctx = LoadContext(main_tabs=main_tabs, shared=shared, refs=refs)
    slots = merge_packer_dicts([unit.slots(ctx) for unit in LOAD_UNITS])
    expected_keys = load_slot_keys()
    got_keys = frozenset(slots)
    if got_keys != expected_keys:
        raise ValueError(
            "Load slot keys mismatch vs packer: "
            f"missing={sorted(expected_keys - got_keys)} extra={sorted(got_keys - expected_keys)}"
        )
    return slots


def resolve_upload_path(upload_obj) -> str | None:
    """Filesystem path from a Gradio File value (string or file-like)."""
    if upload_obj is None:
        return None
    if isinstance(upload_obj, str):
        # Gradio File returns a NamedString. Keep its wrapper out of the
        # trajectory's provenance so bounded JSON exports receive plain data.
        return str(upload_obj)
    name = getattr(upload_obj, "name", None)
    return str(name) if isinstance(name, str) and name else name or None


def empty_load_outputs(banner: str = "", detail: str = "*No data*") -> dict[str, Any]:
    """Named empty/error outputs. Keys match `pack_load_outputs`."""
    if detail and detail != "*No data*":
        banner += (
            f"<p style='color:var(--ov-muted);font-size:13px;margin:4px 0 0;'>{html.escape(detail.strip('*'))}</p>"
        )
    return collect_pack(banner=banner)


def _pack_error(err: LoadError) -> dict[str, Any]:
    if err.code == "choose_session":
        instruction = text("This capture contains multiple sessions. Choose one in Captured session to continue.")
        return empty_load_outputs(banner=f"<p role='status'>{instruction}</p>")
    if err.code == "not_found":
        return empty_load_outputs(detail=f"*{err.message}*")
    if err.code == "mismatch":
        selected_key = err.selected or ""
        detected_key = err.detected or ""
        err_msg = (
            f"Format mismatch: selected "
            f"<b>{html.escape(format_label(selected_key))}</b>"
            f" but file detected as "
            f"<b>{html.escape(format_label(detected_key))}</b>."
        )
        return empty_load_outputs(
            banner=f"<p style='color:#dc2626;'>{err_msg}</p>",
            detail="*Please select the correct format and try again.*",
        )
    if err.code == "unknown":
        return empty_load_outputs(
            banner=f"<p style='color:#dc2626;'>{html.escape(err.message)}</p>",
            detail="*Unrecognized trajectory file.*",
        )
    return empty_load_outputs(
        banner=f"<p style='color:#dc2626;'>Error: {html.escape(err.message)}</p>",
        detail="*Error loading file.*",
    )


def pack_load_outputs(result: LoadedSession | LoadError, dark: bool = False) -> dict[str, Any]:
    """Map a load result onto named Gradio slots."""
    if isinstance(result, LoadError):
        return _pack_error(result)
    packed = collect_pack(result, dark=dark)
    expected = load_slot_keys()
    got = frozenset(packed)
    if got != expected:
        raise ValueError(f"Load packer keys mismatch: missing={sorted(expected - got)} extra={sorted(got - expected)}")
    return packed


def do_load(
    upload_obj,
    dark=False,
    selected_format="",
    *,
    slots: dict[str, Any] | None = None,
    request: gr.Request | None = None,
    session_id: str | None = None,
):
    """Load wrapper: surface unexpected failures as a visible banner.

    When *slots* is provided (the live dashboard), return a Gradio component
    dict. Tests call ``pack_load_outputs`` / ``empty_load_outputs`` directly.
    Every load — success, error, or the cleared upload — records what the
    browser session now displays so superseded post-load streams stop themselves.
    """
    try:
        file_path = resolve_upload_path(upload_obj)
        options = {"session_id": session_id} if session_id else {}
        result = load_session(file_path or "", format_hint=selected_format or "", **options)
        packed = pack_load_outputs(result, dark=bool(dark))
    except Exception as exc:  # noqa: BLE001
        logger.exception("loading the upload failed")
        packed = empty_load_outputs(
            banner=(f"<p style='color:#dc2626;'>Error loading trajectory: {html.escape(str(exc))}</p>"),
            detail="*Failed to load — see console for details.*",
        )
    record_latest_run(getattr(request, "session_hash", None), packed.get("state_run"))
    if slots is None:
        return packed
    return {slots[key]: packed[key] for key in slots}


def _inspect_sessions(upload_obj):
    """Inspect a capture without running analysis or any load-event fan-out."""
    from ...api import list_sessions
    from ...errors import LoadError as PublicLoadError
    path = resolve_upload_path(upload_obj)
    if not path:
        return gr.update(choices=[], value=None, visible=False)
    try:
        sessions = list_sessions(path, format="otlp")
    except (PublicLoadError, OSError, ValueError):
        return gr.update(choices=[], value=None, visible=False)
    choices = [(str(row.get("label") or row["id"]), row["id"]) for row in sessions]
    return gr.update(choices=choices, value=sessions[0]["id"] if len(sessions) == 1 else None,
                     visible=True)


def bind_load(*, file_upload, load_btn, format_selector, state_dark, slots: dict[str, Any], session_selector=None):
    """Wire the Load Trajectory click. Returns the load event(s) to chain onto.

    Auto-load on file change is a browser-side re-click of the same button, not a
    second Python binding: every load event fans out to ``bind_export``,
    ``sidebar.on_trajectory_loaded`` and the ATTRIBUTION autodiagnosis, so binding
    ``_do_load`` to ``change`` as well made one gesture (pick a file, then click
    Load) run the whole analytics fan-out twice — two report writes, two
    diagnoses serialized behind the ``attribution`` concurrency id. Clearing the
    file still fires ``change``, so it still re-renders the "not found" banner
    through Load.
    """
    expected = load_slot_keys()
    got = frozenset(slots)
    if got != expected:
        raise ValueError(
            f"Load slot keys mismatch vs packer: missing={sorted(expected - got)} extra={sorted(got - expected)}"
        )

    def _do_load(
        upload_obj,
        dark=False,
        selected_format="",
        session_id=None,
        request: gr.Request | None = None,
    ):
        return do_load(
            upload_obj,
            dark,
            selected_format,
            slots=slots,
            request=request,
            session_id=session_id,
        )

    outputs = list(slots.values())
    load_inputs = [file_upload, state_dark, format_selector]
    if session_selector is not None:
        load_inputs.append(session_selector)
    _load_ev = load_btn.click(
        fn=_do_load,
        inputs=load_inputs,
        outputs=outputs,
    )
    click_load = (
            "() => { const b = document.querySelector("
            f"'#{upload.LOAD_BTN_ELEM_ID} button, #{upload.LOAD_BTN_ELEM_ID}'"
            "); if (b) b.click(); }"
    )
    if session_selector is None:
        file_upload.change(fn=None, js=click_load)
    else:
        file_upload.change(fn=_inspect_sessions, inputs=[file_upload], outputs=[session_selector]).then(
            fn=None, js=click_load,
        )
        # input fires only for a user's choice; inspection updates do not trigger
        # a second load, report export or automatic analysis.
        session_selector.input(fn=None, js=click_load)
    return (_load_ev,)
