"""Optional operator-configured local catalog, sharing the normal load fan-out."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gradio as gr

from ..presenters import library as present
from ..session import session_from_run
from .load import empty_load_outputs, pack_load_outputs
from .shared import record_latest_run
from . import library_trials


@dataclass
class LibraryRefs:
    panel: Any
    query: Any
    format: Any
    model: Any
    project: Any
    source_state: Any
    include_stale: Any
    search: Any
    refresh: Any
    previous: Any
    next: Any
    results: Any
    status: Any
    entry: Any
    hit: Any
    open: Any
    forget: Any
    detail: Any
    page_state: Any
    group_choices: Any
    group_add: Any
    group_clear: Any
    group_name: Any
    group_save: Any
    group_summary: Any
    group_state: Any
    trials: library_trials.TrialRefs


def layout() -> LibraryRefs:
    with gr.Column(elem_id="session-library-panel") as panel:
        gr.Markdown("Browse the configured local catalog. Message search covers only sources explicitly indexed with visible text.")
        with gr.Row(elem_id="library-search-controls"):
            query = gr.Textbox(label="Search indexed messages", placeholder="Literal text, including 简体中文", scale=3, min_width=240)
            search = gr.Button("Search library", variant="primary", scale=0, min_width=150)
            refresh = gr.Button("Refresh library", scale=0, min_width=150)
        with gr.Row(elem_id="library-filter-controls"):
            from ...api import FORMATS
            format_filter = gr.Dropdown(label="Format", choices=[("All formats", ""), *[(label, key) for key, label in FORMATS.items()]],
                                        value="", interactive=True, min_width=180)
            model = gr.Textbox(label="Model filter", placeholder="Exact recorded model ID", min_width=180)
            project = gr.Textbox(label="Project filter", placeholder="Registered root label", min_width=180)
            source_state = gr.Dropdown(label="Source state", choices=[("All source states", ""),
                ("Ready", "ready"), ("Changed since index", "changed_since_index"),
                ("Source missing", "source_missing"), ("Source unreadable", "source_unreadable"),
                ("Scope unavailable", "scope_unavailable"), ("Parse failed", "parse_failed"),
                ("Size limited", "size_limited"), ("Not checked", "not_checked")], value="", interactive=True, min_width=180)
        include_stale = gr.Checkbox(label="Include stale catalog entries", value=False)
        status = gr.HTML(present.status("Search the catalog, or refresh its approved sources.", "可搜索会话库，或刷新已批准的源记录。"), elem_id="library-status")
        results = gr.HTML("", elem_id="library-results")
        with gr.Row():
            previous = gr.Button("Previous page", interactive=False, size="sm", elem_id="library-previous-page")
            next_page = gr.Button("Next page", interactive=False, size="sm", elem_id="library-next-page")
        with gr.Row(elem_id="library-actions"):
            entry = gr.Dropdown(label="Catalog entry", choices=[], interactive=True, scale=3, min_width=180)
            hit = gr.Dropdown(label="Matching step", choices=[], interactive=True, scale=2, min_width=180)
            open_entry = gr.Button("Open selected session", variant="primary", scale=0, min_width=190,
                                   elem_id="library-open-session")
            forget = gr.Button("Forget selected entry", scale=0, min_width=190)
        gr.Markdown("Forget removes catalog metadata and searchable text. Source files are kept.")
        detail = gr.HTML("", elem_id="library-hit-detail")
        page_state = gr.State({})
        group_state = gr.State([])
        with gr.Accordion("Pinned run group", open=False):
            gr.Markdown("Pin reviewed source revisions for later comparison. Saving a group does not run an evaluator or establish comparable tasks.")
            group_choices = gr.CheckboxGroup(label="Runs from this page", choices=[])
            with gr.Row():
                group_add = gr.Button("Add selected runs")
                group_clear = gr.Button("Clear run selection")
            group_summary = gr.HTML(present.pinned([]), elem_id="library-group-summary")
            with gr.Row():
                group_name = gr.Textbox(label="Run group name")
                group_save = gr.Button("Save pinned group", scale=0)
        trials = library_trials.layout()
    return LibraryRefs(panel, query, format_filter, model, project, source_state, include_stale,
                       search, refresh, previous, next_page, results, status, entry, hit, open_entry, forget,
                       detail, page_state, group_choices, group_add, group_clear, group_name, group_save,
                       group_summary, group_state, trials)


def _filters(fmt, model, project, state):
    return {key: str(value).strip() for key, value in (("format", fmt), ("model", model),
            ("project", project), ("status", state)) if value and str(value).strip()}


def _choice(item):
    entry = item.get("entry") or {}
    title = entry.get("title") or entry.get("relative_source") or item["entry_id"]
    return f"{entry.get('format') or 'unknown'} · {str(title)[:140]}", item["entry_id"]


def _safe_error(exc):
    code = getattr(exc, "code", "")
    if code in {"changed_since_index", "stale_revision", "changed_during_read", "source_changed", "revision_mismatch"}:
        return present.status("The source revision changed. Refresh and review the new recording before opening it.",
                              "源记录的修订版本已变化。请刷新并核查新记录后再打开。")
    if code in {"source_missing", "source_unreadable", "scope_unavailable"}:
        return present.status("The approved source is missing or unavailable. Refresh the catalog to check its state.",
                              "已批准的源记录缺失或不可用，请刷新会话库来检查其状态。")
    if code == "not_found":
        return present.status("The catalog or selected entry is unavailable. Check the configured catalog and search again.",
                              "会话库或选中的条目不可用，请检查配置的会话库后重新搜索。")
    if "cursor" in str(code):
        return present.status("The catalog or search changed. Search again to start a consistent page sequence.",
                              "会话库或查询条件已变化，请重新搜索以获得一致的分页结果。")
    return present.status("The library operation could not complete. Check the configured catalog and approved sources.",
                          "会话库操作未能完成，请检查配置的会话库和已批准的源记录。")


def bind(refs: LibraryRefs, *, db_path: str, slots: dict[str, Any], state_dark):
    """Bind only when a local operator supplied this database; paths stay server-owned."""
    from ...library import SessionLibrary

    def catalog():
        return SessionLibrary(db_path)

    outputs = [refs.results, refs.entry, refs.hit, refs.page_state, refs.previous, refs.next,
               refs.status, refs.group_choices]
    inputs = [refs.query, refs.format, refs.model, refs.project, refs.source_state, refs.include_stale]

    def empty(error):
        return "", gr.update(choices=[], value=None), gr.update(choices=[], value=None), {}, gr.update(interactive=False), gr.update(interactive=False), error, gr.update(choices=[], value=[])

    def query_page(query, fmt, model, project, source_state, stale, *, cursor=None, history=None, page_index=0, note=""):
        try:
            query = str(query or "")
            filters = _filters(fmt, model, project, source_state)
            page = catalog().search(query, filters=filters, limit=50, cursor=cursor, include_stale=bool(stale))
            choices = [_choice(item) for item in page["items"]]
            state = {"query": query, "filters": filters, "include_stale": bool(stale), "page": page,
                     "history": history or [None], "page_index": page_index}
            selected = choices[0][1] if choices else None
            hits = (page["items"][0].get("hits") or []) if choices else []
            hit_choices = [(f"#{hit.get('step_position')} · {str(hit.get('excerpt') or '')[:90]}", str(index)) for index, hit in enumerate(hits)]
            caption = present.status(f"Page {page_index + 1}. Text is searched locally; query history is not saved.",
                                     f"第 {page_index + 1} 页。文本仅在本地搜索，不保存查询历史。")
            if not page.get("complete"):
                caption = present.status("Search is incomplete and the match count is unknown. Narrow the filters and try again.",
                                         "搜索未完成，匹配数量未知。请缩小筛选范围后重试。")
            return (present.results(page), gr.update(choices=choices, value=selected),
                    gr.update(choices=hit_choices, value=hit_choices[0][1] if hit_choices else None), state,
                    gr.update(interactive=page_index > 0), gr.update(interactive=bool(page.get("next_cursor"))),
                    note + caption, gr.update(choices=choices, value=[]))
        except Exception as exc:
            return empty(_safe_error(exc))

    def search_library(query, fmt, model, project, source_state, stale):
        return query_page(query, fmt, model, project, source_state, stale)

    refs.search.click(search_library, inputs=inputs, outputs=outputs)

    def refresh_library(query, fmt, model, project, source_state, stale):
        try:
            report = catalog().refresh()
            note = present.status("Approved source refresh completed." if report.get("complete") else "Source refresh was incomplete; unchecked sources remain explicit.",
                                  "已完成已批准源记录的刷新。" if report.get("complete") else "源记录刷新未完成，未检查的源记录仍会明确标记。")
            return query_page(query, fmt, model, project, source_state, stale, note=note)
        except Exception as exc:
            return empty(_safe_error(exc))

    refs.refresh.click(refresh_library, inputs=inputs, outputs=outputs)

    def move_page(query, fmt, model, project, source_state, stale, state, direction):
        if (not state or state.get("query") != str(query or "")
                or state.get("filters") != _filters(fmt, model, project, source_state)
                or state.get("include_stale") != bool(stale)):
            return empty(present.status("Search again after changing filters.", "更改筛选条件后请重新搜索。"))
        history = list(state.get("history") or [None])
        index = int(state.get("page_index", 0))
        if direction > 0:
            cursor = state.get("page", {}).get("next_cursor")
            if not cursor:
                return query_page(query, fmt, model, project, source_state, stale, cursor=history[index], history=history, page_index=index)
            history = history[:index + 1] + [cursor]
            index += 1
        else:
            index = max(0, index - 1)
        return query_page(query, fmt, model, project, source_state, stale, cursor=history[index], history=history, page_index=index)

    def next_library_page(*values):
        return move_page(*values, direction=1)

    def previous_library_page(*values):
        return move_page(*values, direction=-1)

    refs.next.click(next_library_page, inputs=[*inputs, refs.page_state], outputs=outputs)
    refs.previous.click(previous_library_page, inputs=[*inputs, refs.page_state], outputs=outputs)

    def selected_item(selected, state):
        return next((item for item in (state or {}).get("page", {}).get("items", []) if item["entry_id"] == selected), None)

    def select_library_entry(selected, state):
        item = selected_item(selected, state)
        choices = [(f"#{hit.get('step_position')} · {str(hit.get('excerpt') or '')[:90]}", str(index))
                   for index, hit in enumerate(item.get("hits") or [])] if item else []
        return gr.update(choices=choices, value=choices[0][1] if choices else None)

    refs.entry.input(select_library_entry, inputs=[refs.entry, refs.page_state], outputs=[refs.hit])

    def open_library_entry(selected, selected_hit, state, dark=False, request: gr.Request | None = None):
        try:
            item = selected_item(selected, state)
            if not item:
                raise ValueError("selection_missing")
            run = catalog().open(selected, expected_revision=item["revision"])
            session = session_from_run(run)
            packed = pack_load_outputs(session, dark=bool(dark))
            hits = item.get("hits") or []
            hit_index = int(selected_hit) if selected_hit is not None else -1
            hit = hits[hit_index] if 0 <= hit_index < len(hits) else None
            detail = present.hit_detail(run, hit)
            source = (item.get("entry") or {}).get("relative_source", "")
            note = present.status(f"Opened catalog source: {source}", f"已打开会话库源记录：{source}")
        except Exception as exc:
            packed = empty_load_outputs()
            detail, note = "", _safe_error(exc)
        record_latest_run(getattr(request, "session_hash", None), packed.get("state_run"))
        return {**{slots[key]: packed[key] for key in slots}, refs.detail: detail, refs.status: note}

    event = refs.open.click(open_library_entry, inputs=[refs.entry, refs.hit, refs.page_state, state_dark],
                            outputs=[*slots.values(), refs.detail, refs.status])

    def forget_library_entry(selected, state, query, fmt, model, project, source_state, stale):
        try:
            item = selected_item(selected, state)
            if not item:
                raise ValueError("selection_missing")
            catalog().forget(entry_ids=[selected])
            return query_page(query, fmt, model, project, source_state, stale,
                              note=present.status("Catalog entry forgotten. The source file was kept.", "已移除会话库条目，源文件仍然保留。"))
        except Exception as exc:
            return empty(_safe_error(exc))

    refs.forget.click(forget_library_entry, inputs=[refs.entry, refs.page_state, *inputs], outputs=outputs)

    def add_library_group(selected, state, pins):
        result = {item["entry_id"]: item for item in pins or []}
        for entry_id in selected or []:
            item = selected_item(entry_id, state)
            if item and isinstance(item.get("revision"), str):
                entry = item.get("entry") or {}
                result[entry_id] = {"entry_id": entry_id, "revision": item["revision"],
                                    "title": entry.get("title"), "relative_source": entry.get("relative_source")}
        if len(result) > 500:
            return pins, present.status("A pinned group can contain at most 500 runs.", "固定版本的运行组最多包含 500 个运行。") + present.pinned(pins or [])
        values = list(result.values())
        return values, present.pinned(values)

    refs.group_add.click(add_library_group, inputs=[refs.group_choices, refs.page_state, refs.group_state],
                          outputs=[refs.group_state, refs.group_summary])

    def clear_library_group():
        return [], present.pinned([])

    refs.group_clear.click(clear_library_group, outputs=[refs.group_state, refs.group_summary])

    def save_library_group(name, pins):
        if not isinstance(name, str) or not name.strip():
            return present.status("Enter a name for the pinned run group.", "请为固定版本的运行组输入名称。")
        if not pins:
            return present.status("Add reviewed runs to the selection before saving a group.", "请先将核查过的运行添加到选择中，再保存运行组。")
        try:
            manifest = catalog().save_cohort(str(name or ""), entry_revisions={item["entry_id"]: item["revision"] for item in pins})
            count = len(manifest["members"])
            return present.status(f"Saved pinned run group: {manifest['name']} ({count} revisions).",
                                  f"已保存固定版本的运行组：{manifest['name']}（{count} 个修订版本）。")
        except Exception as exc:
            return _safe_error(exc)

    refs.group_save.click(save_library_group, inputs=[refs.group_name, refs.group_state], outputs=[refs.status])
    trial_events = library_trials.bind(refs.trials, catalog=catalog, slots=slots, state_dark=state_dark)
    return (event, *trial_events)
