"""Ordered and source-backed comparison of one exact pinned strategy."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from unittest.mock import patch

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, library_schema
from agent_trajviz.library._matched_trials import _measure_runtime
from agent_trajviz.library._trial_strategy import _ordered_actions
from test_codex_multi_file_patch import FILES, PATCH, _call as codex_call, _rollout
from test_library_trial_evidence import BASELINE, CANDIDATE, make_evidence_catalog


def _strategy(setup, **options):
    options.setdefault("pair_index", 0)
    return setup.library.inspect_trial_strategy(setup.cohort["id"], baseline=BASELINE,
                                               candidate=CANDIDATE, **options)


def test_strategy_one_exact_pair_joins_all_bounded_independent_evidence(tmp_path):
    setup = make_evidence_catalog(tmp_path, count=2, edits=12)
    with patch.object(setup.library, "open", wraps=setup.library.open) as opened:
        report = _strategy(setup, pair_index=1, limit=3)
    assert len(opened.call_args_list) == 2
    for call, side in zip(opened.call_args_list, (BASELINE, CANDIDATE), strict=True):
        entry = setup.entries[setup.paths[1, side].name]
        assert call.args == (entry["id"],) and call.kwargs == {"expected_revision": entry["revision"]}
    assert report["status"] == "available"
    assert report["request_comparison"]["rows"] == [{"baseline_position": 0, "candidate_position": 0, "status": "changed_text"}]
    assert "Review observable edits and tests" not in json.dumps(report)
    assert {item["official_outcome"] for item in (report["baseline"]["recorded"], report["candidate"]["recorded"])} == {"not_established"}
    assert report["limits"] == {"causal_effect": "not_established", "official_outcome": "not_established"}
    actions = report["actions"]
    assert actions["window"]["next_offset"] == 3 and len(actions["rows"]) == 3
    action = actions["rows"][0]
    assert action["relation"] == "matched"
    assert action["baseline"]["source_ref"]["step_position"] == action["candidate"]["source_ref"]["step_position"] == 1
    assert action["baseline"]["source_ref"]["tool_call_index"] == 0
    assert action["baseline"]["kind"] == "FILE_WRITE"
    assert report["edits"]["window"]["limit"] == 5 and report["edits"]["window"]["next_offset"] == 5
    assert report["edits"]["baseline"]["rows"][0]["peer"]["relation"] == "different_recorded_replacement"
    assert report["tests"]["baseline"]["rows"][0]["test"]["summary_counts"]["passed"] == 1
    assert report["tests"]["candidate"]["rows"][0]["test"]["summary_counts"]["failed"] == 1
    assert report["tests"]["candidate"]["rows"][1]["test"]["summary_counts"] is None
    later = _strategy(setup, pair_index=1, offset=3, limit=3)
    assert later["actions"]["window"]["next_offset"] == 6
    assert later["actions"]["rows"][0]["baseline"]["ordinal"] == 3
    for name in ("edits", "tests", "deltas", "request_comparison"):
        assert later[name] == report[name]
    schema = library_schema("library_trial_strategy")
    jsonschema.Draft202012Validator.check_schema(schema)
    jsonschema.validate(report, schema)
    assert schema == json.loads((Path(tv.__file__).parent / "library/schemas/library_trial_strategy.schema.json").read_text())
    invalid = copy.deepcopy(report)
    invalid["actions"]["rows"][0]["baseline"]["source_ref"]["invented"] = "index"
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(invalid, schema)
    invalid = copy.deepcopy(report)
    invalid["actions"]["rows"][0]["candidate"] = None
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(invalid, schema)


def _call(name, payload, *, keys=True):
    tool = {"tool_name": name, "input": payload, "status": "completed", "tool_id": "reused", "output": "recorded"}
    if not keys:
        tool["metadata"] = {"_input_observed": False}
    return tool


def test_action_order_is_monotonic_binds_exact_call_slots_and_excludes_copied_steps():
    read = _call("read", {"filePath": "src/a.py"})
    write = _call("edit", {"file_paths": ["src/a.py", "src/b.py"]})
    test = _call("bash", {"command": "pytest tests"})
    unknown = _call("read", {"filePath": "src/a.py"}, keys=False)
    copied = {"role": "assistant", "_atif": {"is_copied_context": True}, "tool_calls": [read], "tokens": {"total": 9999}}
    base = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Fix the tests."}, copied,
                                     {"role": "assistant", "tool_calls": [read, unknown, write], "tokens": {"total": 27}},
                                     {"role": "assistant", "tool_calls": [test]}], format="atif")
    candidate = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Fix the tests."},
                                          {"role": "assistant", "tool_calls": [test]},
                                          {"role": "assistant", "tool_calls": [read, write]}], format="atif")
    base.steps[3]["index"] = base.steps[2]["index"]
    report = _ordered_actions(base, candidate, offset=0, limit=10)
    assert report["counts"] == {"baseline_observations": 5, "candidate_observations": 4,
                                "baseline_eligible": 4, "candidate_eligible": 4, "matched": 3}
    rows = report["rows"]
    for side in ("baseline", "candidate"):
        assert [row[side]["ordinal"] for row in rows if row[side]] == list(range(report["counts"][f"{side}_observations"]))
    unknown, = [row["baseline"] for row in rows if row["baseline"] and row["baseline"]["matching_status"] == "target_unavailable"]
    assert unknown["source_ref"]["step_position"] == 2 and unknown["source_ref"]["tool_call_index"] == 1
    assert unknown["source_ref"]["workflow_index"] is None and unknown["target"] is None
    written = [r["baseline"] for r in rows if r["baseline"] and r["baseline"]["kind"] == "FILE_WRITE"]
    assert {item["source_ref"]["tool_call_index"] for item in written} == {2}
    assert {item["target"] for item in written} == {"src/a.py", "src/b.py"}
    assert all(not item["baseline"] or item["baseline"]["source_ref"]["step_position"] != 1 for item in rows)
    runtime = _measure_runtime(base)
    assert runtime["copied_steps_excluded"] == 1 and runtime["measurements"]["tokens"]["value"] == 27


def test_observed_atif_path_matches_the_same_read_in_either_native_spelling(tmp_path):
    runs = []
    for field in ("path", "file_path"):
        source = tmp_path / f"{field}.json"
        source.write_text(json.dumps({
            "schema_version": "ATIF-v1.8", "session_id": "root", "trajectory_id": "root",
            "agent": {"name": "Recorded", "version": "1"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Inspect a file."},
                {"step_id": 2, "source": "agent", "message": "Read it.", "tool_calls": [
                    {"tool_call_id": "read-1", "function_name": "read", "arguments": {field: "src/a.py"}},
                ]},
            ],
        }), encoding="utf-8")
        runs.append(tv.load(source))
    report = _ordered_actions(runs[0], runs[1], offset=0, limit=10)
    assert report["counts"]["matched"] == 1
    row, = report["rows"]
    assert row["baseline"]["target"] == row["candidate"]["target"] == "src/a.py"


def test_large_native_patch_payload_does_not_hide_its_bounded_paths(tmp_path):
    patch = PATCH.replace("+x = 2", "+x = " + "x" * 9_000)
    run = _rollout(tmp_path, *codex_call("p1", {"type": "custom_tool_call", "name": "apply_patch", "input": patch}))
    report = _ordered_actions(run, run, offset=0, limit=10)
    assert report["counts"]["matched"] == len(FILES)
    assert [row["baseline"]["target"] for row in report["rows"]] == FILES


def test_oversized_bash_command_has_no_comparable_target():
    call = _call("bash", {"command": "pytest " + "x" * 9_000})
    run = tv.Trajectory.from_steps([{"role": "assistant", "tool_calls": [call]}])
    report = _ordered_actions(run, run, offset=0, limit=10)
    assert report["status"] == "no_comparable_actions"
    assert report["counts"]["baseline_eligible"] == report["counts"]["candidate_eligible"] == 0


def test_limits_hold_back_actions_and_unavailable_sources_clear_all_results(tmp_path):
    setup = make_evidence_catalog(tmp_path)
    with patch("agent_trajviz.library._trial_strategy.TRIAL_STRATEGY_ACTION_LIMIT", 1):
        bounded = _strategy(setup)
    assert bounded["actions"]["status"] == "action_limit" and bounded["actions"]["counts"] is None
    assert bounded["actions"]["rows"] == [] and bounded["actions"]["window"]["total"] is None
    assert bounded["edits"]["baseline"]["rows"] and bounded["tests"]["candidate"]["rows"]
    assert _ordered_actions(tv.Trajectory.from_steps([{"role": "user"}], format="otlp"),
                            tv.Trajectory.from_steps([{"role": "user"}], format="opencode"),
                            offset=0, limit=1)["status"] == "operation_records_only"
    setup.paths[0, CANDIDATE].unlink()
    stale = _strategy(setup)
    assert stale["status"] == "source_unavailable" and stale["baseline"]["status"] == "ready"
    assert stale["baseline"]["recorded"] is None
    assert all(stale[field] is None for field in ("actions", "deltas", "request_comparison", "edits", "tests"))
    jsonschema.validate(stale, library_schema("library_trial_strategy"))
    for options, code in (({"limit": 41}, "invalid_window"), ({"offset": True}, "invalid_window"),
                          ({"pair_index": 1}, "invalid_pair")):
        with pytest.raises(LibraryError) as error:
            _strategy(setup, **options)
        assert error.value.code == code
