"""Position identity, bounded paging and exact Tasks-origin navigation."""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from agent_trajviz.insight.workflow_navigation import (
    MAX_WINDOW, NavigationError, build_workflow_window,
    resolve_navigation, resolve_step_position,
)


def _steps(count=7):
    return [{"index": 100 + position * 3, "message_id": f"source-{position}",
             "role": "user" if position == 0 else "assistant", "text_preview": f"Recorded {position}"}
            for position in range(count)]


def test_canonical_positions_do_not_mean_native_indexes_or_filtered_ordinals():
    steps = _steps()
    assert resolve_navigation(steps, value=3) == 3
    assert resolve_navigation(steps, kind="index", value=103) == 1
    assert resolve_navigation(steps, kind="index", value=3) is None
    assert resolve_step_position(steps, position=3, legacy_index=100) == {
        "position": 3, "basis": "position", "error": None}
    assert resolve_step_position(steps, position=999, legacy_index=100)["error"] == "position_out_of_range"
    assert resolve_step_position(SimpleNamespace(steps=steps), position=0)["position"] == 0
    assert resolve_navigation(steps, kind="not-a-kind", value=0) is None


@pytest.mark.parametrize("bad", [True, False, 1.0, "1", [], {}, float("nan"), float("inf")])
def test_selection_rejects_coercions_and_unhashable_values(bad):
    steps = _steps()
    assert resolve_step_position(steps, position=bad)["error"] == "invalid_position"
    assert resolve_step_position(steps, legacy_index=bad)["error"] == "invalid_legacy_index"
    assert resolve_navigation(steps, value=bad) is None


def test_duplicate_legacy_indexes_are_ambiguous_but_positions_remain_exact():
    steps = [{"index": 8, "message_id": "root"}, {"index": 8, "message_id": "child"}, {"index": -5}]
    assert resolve_step_position(steps, legacy_index=8) == {
        "position": None, "basis": None, "error": "ambiguous_legacy_index"}
    assert resolve_navigation(steps, kind="index", value=8) is None
    assert resolve_navigation(steps, value=1) == 1
    assert resolve_navigation(steps, kind="index", value=-5) == 2
    assert resolve_step_position(steps, legacy_index=7)["error"] == "legacy_index_not_found"


def test_bool_float_and_missing_native_indexes_never_alias_an_integer_index():
    steps = [{"index": True}, {"index": 1.0}, {}, {"index": 1}]
    assert resolve_navigation(steps, kind="index", value=1) == 3
    assert resolve_step_position(steps)["error"] == "missing_reference"
    assert resolve_step_position([], position=0)["error"] == "position_out_of_range"


@pytest.mark.parametrize("bad", [None, "rows", {"steps": []}, iter([{}]), [None]])
def test_source_must_be_an_already_loaded_bounded_sequence(bad):
    with pytest.raises(NavigationError) as caught:
        build_workflow_window(bad)
    assert caught.value.code == "invalid_steps"


def test_late_selection_in_a_long_run_is_centered_without_losing_original_identity():
    steps = _steps(2_105)
    before = copy.deepcopy(steps)
    window = build_workflow_window(SimpleNamespace(steps=steps), selected_position=2_104, center_selection=True)
    assert window["positions"] == list(range(2_005, 2_105))
    assert window["total"] == 2_105 and len(window["rows"]) == 100
    assert window["selected_ordinal"] == 2_104 and window["selected_in_window"]
    assert not window["selected_hidden"] and window["next_offset"] is None
    assert window["rows"][-1][0] == 2_104 and window["rows"][-1][1] is steps[2_104]
    assert steps == before


def test_filter_exclusion_is_distinct_from_a_selection_on_another_page():
    steps = _steps(20)
    filtered = build_workflow_window(steps, matching_positions=[1, 4, 8, 15], selected_position=10,
                                     offset=2, limit=2, center_selection=True)
    assert filtered["positions"] == [8, 15] and filtered["selected_position"] == 10
    assert filtered["selected_hidden"] and not filtered["selected_in_window"]
    assert filtered["selected_ordinal"] is None
    other_page = build_workflow_window(steps, selected_position=1, offset=10, limit=5)
    assert other_page["positions"] == [10, 11, 12, 13, 14]
    assert not other_page["selected_hidden"] and not other_page["selected_in_window"]
    reveal = build_workflow_window(steps, selected_position=1, offset=10, limit=5, center_selection=True)
    assert reveal["positions"] == [0, 1, 2, 3, 4] and reveal["selected_in_window"]


def test_keep_window_centers_only_a_selection_the_window_at_offset_lacks():
    steps = _steps(139)
    kept = build_workflow_window(steps, selected_position=45, offset=39, center_selection=True, keep_window=True)
    assert kept["positions"] == list(range(39, 139)) and kept["selected_in_window"]
    assert build_workflow_window(steps, selected_position=45, offset=39, center_selection=True)["offset"] == 0
    outside = build_workflow_window(steps, selected_position=10, offset=39, center_selection=True, keep_window=True)
    assert outside["offset"] == 0 and outside["selected_in_window"]
    # Offsets count matching rows, so membership is judged over the matches being rendered: an offset
    # left by other filters never keeps a window that drops the selection.
    regrouped = build_workflow_window(steps, matching_positions=[0, *range(21, 139)], selected_position=45,
                                      offset=39, center_selection=True, keep_window=True)
    assert regrouped["offset"] == 0 and regrouped["selected_in_window"]
    for count in range(12):
        small, matches = _steps(count), list(range(0, count, 2))
        for selected in [None, *range(count)]:
            for limit, offset in ((1, 0), (2, 3), (5, 3), (5, 50)):
                options = {"matching_positions": matches, "selected_position": selected, "offset": offset, "limit": limit}
                paged = build_workflow_window(small, **options)
                result = build_workflow_window(small, center_selection=True, keep_window=True, **options)
                if paged["selected_in_window"] or selected not in matches:
                    assert result == paged
                else:
                    assert result == build_workflow_window(small, center_selection=True, **options)
                    assert result["selected_in_window"]


def test_paging_moves_forward_in_source_order_without_repeating_a_shifted_last_page():
    steps = _steps(205)
    offset, visited = 0, []
    while True:
        page = build_workflow_window(steps, offset=offset)
        visited.extend(page["positions"])
        if page["next_offset"] is None:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert visited == list(range(205))
    assert page["positions"] == list(range(200, 205))
    assert page["previous_offset"] == 100
    assert build_workflow_window(steps, offset=10**100)["positions"] == list(range(200, 205))
    assert build_workflow_window(steps, offset=-10)["offset"] == 0


def test_filtered_page_uses_full_run_positions_and_keeps_duplicate_native_indexes():
    steps = [{"index": 9, "text_preview": f"step {position}"} for position in range(20)]
    page = build_workflow_window(steps, matching_positions=[2, 6, 11, 17], selected_position=11,
                                center_selection=True, limit=2)
    assert page["positions"] == [6, 11]
    assert [position for position, _step in page["rows"]] == [6, 11]
    assert page["rows"][1][1] is steps[11] and page["selected_ordinal"] == 2


def test_empty_and_maximum_windows_are_bounded():
    empty = build_workflow_window([])
    assert empty["rows"] == [] and empty["positions"] == []
    assert empty["offset"] == empty["stop"] == empty["total"] == 0
    assert empty["previous_offset"] is empty["next_offset"] is None
    maximum = build_workflow_window(_steps(20_000), limit=MAX_WINDOW)
    assert len(maximum["positions"]) == len(maximum["rows"]) == 200


def test_hundred_thousand_step_window_does_not_copy_or_materialize_the_full_recording():
    import tracemalloc
    steps = [{"index": position, "text_preview": "already loaded source text"} for position in range(100_000)]
    tracemalloc.start()
    try:
        page = build_workflow_window(steps, selected_position=99_999, center_selection=True, limit=200)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert page["positions"] == list(range(99_800, 100_000))
    assert page["rows"][-1][1] is steps[-1]
    assert peak < 2 * 1024 * 1024


@pytest.mark.parametrize("options,code", [
    ({"limit": 201}, "invalid_limit"), ({"limit": 0}, "invalid_limit"),
    ({"limit": True}, "invalid_limit"), ({"offset": 2.0}, "invalid_offset"),
    ({"offset": False}, "invalid_offset"), ({"selected_position": -1}, "invalid_selection"),
    ({"selected_position": 7}, "invalid_selection"), ({"selected_position": "2"}, "invalid_selection"),
    ({"center_selection": 1}, "invalid_center_selection"),
    ({"keep_window": 1}, "invalid_keep_window"),
    ({"matching_positions": [2, 2]}, "invalid_positions"),
    ({"matching_positions": [3, 1]}, "invalid_positions"),
    ({"matching_positions": [-1]}, "invalid_positions"),
    ({"matching_positions": [7]}, "invalid_positions"),
    ({"matching_positions": [True]}, "invalid_positions"),
    ({"matching_positions": iter([1, 2])}, "invalid_positions"),
])
def test_invalid_window_controls_fail_with_safe_codes(options, code):
    with pytest.raises(NavigationError) as caught:
        build_workflow_window(_steps(), **options)
    assert caught.value.code == code
    assert str(caught.value) == "Invalid Workflow navigation request."


def test_small_window_invariants_for_every_selection_and_filter_membership():
    for count in range(12):
        steps = _steps(count)
        matches = list(range(0, count, 2))
        for selected in [None, *range(count)]:
            for limit in (1, 2, 5):
                for centered in (False, True):
                    result = build_workflow_window(steps, matching_positions=matches, selected_position=selected,
                                                   offset=3, limit=limit, center_selection=centered)
                    assert len(result["rows"]) <= limit
                    assert result["positions"] == matches[result["offset"]:result["stop"]]
                    assert result["selected_hidden"] is (selected is not None and selected not in matches)
                    if centered and selected in matches:
                        assert result["selected_in_window"]


def test_task_source_refs_share_full_trajectory_positions_with_navigation():
    import agent_trajviz as tv
    run = tv.Trajectory.from_steps([
        {"index": 41, "role": "system", "text_preview": "Recorded setup"},
        {"index": 41, "role": "user", "parts": [{"type": "text", "text": "First user request"}]},
        {"index": 9, "role": "assistant", "text_preview": "First recorded answer"},
        {"index": 41, "role": "user", "parts": [{"type": "text", "text": "Second user request"}]},
        {"index": 8, "role": "assistant", "text_preview": "Second recorded answer"},
    ], format="opencode")
    tasks = run.view("session_tasks").data
    assert [task["prompt_ref"]["step_position"] for task in tasks["tasks"]] == [1, 3]
    assert resolve_navigation(run, kind="index", value=41) is None
    assert resolve_navigation(run, value=3) == 3
    assert build_workflow_window(run, selected_position=3, center_selection=True, limit=2)["positions"] == [2, 3]


def test_navigation_does_not_read_sources_or_execute_recorded_actions(monkeypatch):
    import builtins
    import os
    import subprocess
    def forbidden(*_args, **_kwargs):
        pytest.fail("navigation attempted external I/O")
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(os, "open", forbidden)
    monkeypatch.setattr(subprocess, "run", forbidden)
    steps = [{"index": 9, "time_created_ms": 0, "source_path": "/must/not/open.json",
              "tool_calls": [{"tool_name": "shell", "input": {"command": "must not execute"}}]}]
    assert resolve_navigation(steps, value=0) == 0
    assert len(build_workflow_window(steps)["rows"]) == 1
