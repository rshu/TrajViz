"""Exact pinned trial evidence stays bounded and preserves recorded uncertainty."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, SessionLibrary, library_schema

BASELINE = "baseline"
CANDIDATE = "candidate"


def _tool(name, identity, inputs, *, output=None, status="completed", metadata=None):
    return {"tool_name": name, "tool_id": identity, "input": inputs,
            "output": output, "status": status, "metadata": metadata or {}}


def _write_run(path, *, variant, matched, edits):
    steps = [{"role": "user", "text_preview": f"Review observable edits and tests: {matched} {variant}"}]
    numbers = [*range(edits), *range(2, 3)]
    for position, number in enumerate(numbers):
        current = variant if number == 0 else f"same {number}"
        steps.append({"role": "assistant", "tool_calls": [_tool("edit", f"edit-{position}", {
            "filePath": f"src/part{number}.py", "oldString": f"<before> {number}",
            "newString": f"<after> {current}" + ("x" * 1000 if number == 1 else ""),
        }, output="Recorded tool response")]})
    failed = variant == CANDIDATE
    steps.extend([
        {"role": "assistant", "tool_calls": [_tool("edit", "absence", {"filePath": "src/no_text.py"},
                                                  output=None, status="pending")]},
        {"role": "assistant", "tool_calls": [_tool("bash", "result", {"command": "pytest tests/test_focus.py -q"},
            output="1 failed in 0.1s" if failed else "1 passed in 0.1s", metadata={"exit_code": int(failed)})]},
        {"role": "assistant", "tool_calls": [_tool("bash", "missing", {"command": "pytest tests/test_missing.py -q"},
                                                  output=None, status="pending")]},
    ])
    run = tv.Trajectory.from_steps(steps, format="opencode")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")


def make_evidence_catalog(tmp_path, *, count=1, edits=12):
    root = tmp_path / "sources"
    root.mkdir()
    paths = {(matched, variant): root / f"{matched:02}-{variant}.json"
             for matched in range(count) for variant in (BASELINE, CANDIDATE)}
    for (matched, variant), path in paths.items():
        _write_run(path, variant=variant, matched=matched, edits=edits)
    db = tmp_path / "catalog.sqlite"
    library = SessionLibrary(db, create=True)
    library.add_root(root)
    library.refresh()
    entries = {row["entry"]["relative_source"]: row["entry"] for row in library.search()["items"]}
    for (matched, variant), path in paths.items():
        library.set_match_metadata(entries[path.name]["id"], dataset="controlled", task_id="review",
            repo_revision="declared", experiment_id="experiment", trial_id=str(matched), variant_id=variant)
    cohort = library.save_cohort("Evidence", entry_revisions={row["id"]: row["revision"] for row in entries.values()})
    return SimpleNamespace(library=library, db=db, cohort=cohort, paths=paths, entries=entries)


def _inspect(setup, *, kind="edits", **options):
    options.setdefault("pair_index", 0)
    return setup.library.inspect_trial_evidence(setup.cohort["id"], baseline=BASELINE,
                                                candidate=CANDIDATE, kind=kind, **options)


def test_edit_pages_open_only_exact_selected_pair_and_distinguish_unique_fragments(tmp_path):
    setup = make_evidence_catalog(tmp_path, count=2)
    with patch.object(setup.library, "open", wraps=setup.library.open) as opened:
        result = _inspect(setup, pair_index=1)
    assert opened.call_count == 2
    current = [setup.entries[setup.paths[1, variant].name] for variant in (BASELINE, CANDIDATE)]
    assert [(call.args[0], call.kwargs["expected_revision"]) for call in opened.call_args_list] == [
        (entry["id"], entry["revision"]) for entry in current]
    assert result["window"] == {"offset": 0, "limit": 10, "next_offset": 10}
    one, two, ambiguous = result["baseline"]["rows"][:3]
    assert one["source_ref"]["step_position"] == one["result_source_ref"]["step_position"] == 1
    assert one["peer"]["relation"] == "different_recorded_replacement"
    assert one["peer"]["source_ref"]["step_position"] == 1
    assert one["edit"]["fragments"][0]["old_text"] == "<before> 0"
    assert two["peer"]["relation"] == "same_recorded_replacement"
    assert len(two["edit"]["fragments"][0]["new_text"]) == 512 and two["edit"]["fragments"][0]["preview_truncated"]
    assert ambiguous["peer"] is None
    later = _inspect(setup, pair_index=1, offset=10)
    assert later["window"]["next_offset"] is None
    missing = later["baseline"]["rows"][-1]
    assert missing["edit"]["status"] == "unknown" and missing["edit"]["fragments"] == []
    assert missing["peer"] is None
    schema = library_schema("library_trial_evidence")
    jsonschema.Draft202012Validator.check_schema(schema)
    validate = jsonschema.Draft202012Validator(schema).validate
    validate(result)
    validate(later)
    installed = Path(tv.__file__).parent / "library/schemas/library_trial_evidence.schema.json"
    assert schema == json.loads(installed.read_text())
    unrecognized = copy.deepcopy(later)
    unrecognized["baseline"]["rows"][0]["edit"]["invented"] = True
    with pytest.raises(jsonschema.ValidationError):
        validate(unrecognized)


def test_exact_command_uses_recorded_results_and_missing_stays_unknown(tmp_path):
    setup = make_evidence_catalog(tmp_path)
    result = _inspect(setup, kind="tests")
    left, missing = result["baseline"]["rows"]
    right = result["candidate"]["rows"][0]
    assert left["peer"]["relation"] == "same_recorded_command"
    assert right["peer"]["source_ref"] == left["source_ref"]
    assert left["test"]["exit_code"] == 0 and left["test"]["summary_counts"]["passed"] == 1
    assert right["test"]["exit_code"] == 1 and right["test"]["summary_counts"]["failed"] == 1
    assert missing["test"]["exit_code"] is None and missing["test"]["summary_counts"] is None
    assert result["scope"] == "recorded_evidence_only"
    jsonschema.Draft202012Validator(library_schema("library_trial_evidence")).validate(result)


def test_changed_pin_suppresses_other_side_and_rejects_invalid_input(tmp_path):
    setup = make_evidence_catalog(tmp_path)
    setup.paths[0, CANDIDATE].unlink()
    result = _inspect(setup, kind="tests")
    assert result["status"] == "source_unavailable"
    assert result["baseline"]["status"] == "ready"
    assert result["candidate"]["status"] != "ready"
    assert all(result[variant]["rows"] == [] and result[variant]["total"] is None for variant in (BASELINE, CANDIDATE))
    jsonschema.Draft202012Validator(library_schema("library_trial_evidence")).validate(result)
    for options, error in (({"pair_index": 7}, "invalid_pair"), ({"limit": 11}, "invalid_window"),
                           ({"offset": True}, "invalid_window"), ({"kind": "unsupported"}, "invalid_evidence_kind")):
        with pytest.raises(LibraryError) as invalid:
            _inspect(setup, **options)
        assert invalid.value.code == error
