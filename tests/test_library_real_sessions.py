"""Opt-in replay of the two explicitly supplied local OpenCode recordings."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

import agent_trajviz as tv
from agent_trajviz.library import SessionLibrary


@pytest.mark.parametrize("number,steps,total,cached", [(1, 204, 13286804, 13165312), (2, 104, 7084932, 6968576)])
def test_index_search_and_reopen_real_opencode_preserves_full_usage(number, steps, total, cached, tmp_path):
    path = os.environ.get(f"TRAJVIZ_TASKS_OPENCODE_RUN_{number}")
    if not path:
        pytest.skip("Set the approved OpenCode path for this real-session replay")
    source = Path(path)
    original = source.read_bytes()
    expected = tv.load(source)
    with SessionLibrary(tmp_path / "catalog.sqlite", create=True) as library:
        library.add_files([source], index_text=True)
        report = library.refresh()
        assert report["complete"] and report["counts"]["ready"] == 1
        [item] = library.search()["items"]
        entry_id, revision = item["entry_id"], item["revision"]
        reopened = library.open(entry_id, expected_revision=revision)
        assert len(reopened.steps) == steps
        assert reopened.metrics["tokens"]["total"] == total
        assert reopened.metrics["tokens"]["cache_read"] == cached
        assert reopened.view("session_tasks").data == expected.view("session_tasks").data
        needle = next(part["text"][:32] for row in expected.steps for part in row["parts"]
                      if part.get("type") == "text" and isinstance(part.get("text"), str) and len(part["text"]) >= 32
                      and not any(part.get(flag) for flag in ("hidden", "encrypted", "redacted"))
                      and part.get("observability") != "hidden")
        found = library.search(needle)
        assert found["complete"] and found["total_matches"] == 1
        assert found["items"][0]["entry_id"] == entry_id
        second = library.refresh()
        assert second["counts"]["unchanged"] == 1
        assert library.get(entry_id)["revision"] == revision
    assert source.read_bytes() == original
