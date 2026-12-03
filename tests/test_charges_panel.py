"""Typed response ranges select the model responses inside them."""
from __future__ import annotations

import tracemalloc

import pytest

from agent_trajviz.insight.pricing_bindings import MAX_POSITION, MAX_SELECTED_POSITIONS, PricingBindingsError
from agent_trajviz.insight.ui.charges_panel import _selected_positions

# Model responses separated by a user turn (0, 3) and tool rows (5, 6, 8, 9).
ELIGIBLE = frozenset({1, 2, 4, 7})


@pytest.mark.parametrize(("value", "expected"), [
    ("0–9", [1, 2, 4, 7]),
    ("1, 3-4", [1, 4]),
    ("2 – 4, 7", [2, 4, 7]),
    ("7, 1–2", [1, 2, 7]),
    ("0–3, 3–9", [1, 2, 4, 7]),
    ("4–100", [4, 7]),
])
def test_ranges_that_cross_other_rows_select_only_the_model_responses(value, expected):
    assert _selected_positions(value, ELIGIBLE) == expected


@pytest.mark.parametrize(("value", "code"), [
    ("3", "invalid_position"),
    ("5–6", "invalid_position"),
    ("1, 5-6", "invalid_position"),
    ("8–100", "invalid_position"),
    ("4–1", "invalid_position"),
    ("1,", "invalid_position"),
    ("one", "invalid_position"),
    (f"0-{MAX_POSITION + 1}", "invalid_position"),
    ("1–4, 2", "conflicting_positions"),
    ("4, 0–9", "conflicting_positions"),
    ("7, 7", "conflicting_positions"),
])
def test_parts_without_a_model_response_or_repeating_one_are_rejected(value, code):
    with pytest.raises(PricingBindingsError) as caught:
        _selected_positions(value, ELIGIBLE)
    assert caught.value.code == code


def test_the_selection_limit_counts_model_responses_not_the_typed_span():
    responses = frozenset(range(0, 2 * MAX_SELECTED_POSITIONS + 1, 2))
    assert len(responses) == MAX_SELECTED_POSITIONS + 1
    assert len(_selected_positions(f"0–{2 * MAX_SELECTED_POSITIONS - 1}", responses)) == MAX_SELECTED_POSITIONS
    for value in (f"0–{2 * MAX_SELECTED_POSITIONS}", f"0–{MAX_SELECTED_POSITIONS - 1}, {MAX_SELECTED_POSITIONS}–{MAX_POSITION}"):
        with pytest.raises(PricingBindingsError) as caught:
            _selected_positions(value, responses)
        assert caught.value.code == "position_limit"


def test_wide_ranges_resolve_without_materializing_the_typed_span():
    responses = frozenset({1, 2, 4, 7, 4_999_999})
    tracemalloc.start()
    try:
        selected = _selected_positions("0–5000000", responses)
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert selected == [1, 2, 4, 7, 4_999_999]
    assert peak < 256 * 1024
    assert _selected_positions(f"0-{MAX_POSITION}", ELIGIBLE) == [1, 2, 4, 7]
