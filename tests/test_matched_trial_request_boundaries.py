"""Matched request comparisons use the same human turns as Tasks."""

from agent_trajviz import Trajectory
from agent_trajviz.library._matched_trials import _compare_requests, _requests


def _text(text, *, synthetic=False):
    return {"type": "text", "text": text, "synthetic": synthetic}


def _user(*parts):
    return {"role": "user", "parts": list(parts)}


def test_generated_context_does_not_create_or_change_a_matched_user_request():
    first = _user(_text("Review the build"))
    followup = _user(_text("Summarize the observations"))
    baseline = Trajectory.from_steps([first, followup], format="opencode")
    candidate = Trajectory.from_steps([
        first,
        _user(_text("Background command finished", synthetic=True)),
        _user(_text("Generated reminder", synthetic=True), _text("Summarize the observations")),
    ], format="opencode")
    compared = _compare_requests(_requests(baseline), _requests(candidate))
    assert compared["baseline_count"] == compared["candidate_count"] == 2
    assert compared["rows"] == [
        {"baseline_position": 0, "candidate_position": 0, "status": "same_text"},
        {"baseline_position": 1, "candidate_position": 2, "status": "same_text"},
    ]


def test_attachment_only_user_request_has_a_boundary_without_a_text_claim():
    attachment = _user({"type": "file", "filename": "notes.txt"})
    run = Trajectory.from_steps([attachment], format="opencode")
    compared = _compare_requests(_requests(run), _requests(run))
    assert compared["baseline_count"] == compared["candidate_count"] == 1
    assert compared["rows"] == [
        {"baseline_position": 0, "candidate_position": 0, "status": "text_unavailable"},
    ]
