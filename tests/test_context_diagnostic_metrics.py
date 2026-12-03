"""Context numbers retain their request scope and source-presence meaning."""
from __future__ import annotations

import copy
import json
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.context_diagnostic_metrics import recorded_context_metrics
from agent_trajviz.insight.native_evidence import field_evidence


def response(inp=100, cached=30, *, out=10, written=0, model="model-a", **changes):
    return {"role": "assistant", "model_id": model, "session_id": "controlled", "parts": [],
            "tokens": {"input": inp, "output": out, "reasoning": 0, "cache_read": cached,
                       "cache_write": written, "total": inp + cached + written + out}, **changes}


def run_responses(*steps, **kwargs):
    return tv.Trajectory.from_steps(list(steps) or [response(), response(150, 40)], format="opencode", **kwargs)


def checked(run, data=None):
    return recorded_context_metrics(run, run.view("prompt_construction").data if data is None else data)


def test_long_opencode_counter_oracle_keeps_exact_final_response_scope():
    steps = [response(10, 0) for _ in range(204)]
    steps[202], steps[203] = response(174, 93056), response(260, 93440, out=20)
    run = run_responses(*steps)
    result = checked(run)
    assert result["comparable"] is True
    assert result["prompt_delta"] == 470 and result["cache_read_delta"] == 384
    current, previous = result["selected"], result["previous"]
    assert (previous["step_position"], current["step_position"]) == (202, 203)
    assert (previous["prompt_tokens"], current["prompt_tokens"]) == (93230, 93700)
    assert (previous["cache_read"], current["cache_read"]) == (93056, 93440)
    assert (previous["fresh_input"], current["fresh_input"]) == (174, 260)
    assert current["cache_read_share"] == pytest.approx(93440 / 93700)
    assert current["prompt_basis"] == current["cache_basis"] == "validated_recorded_input_and_cache_counts"


@pytest.mark.parametrize("inp,cached,expected_share", [(100, 0, 0.0), (0, 0, None), (0, 100, 1.0)])
def test_recorded_zero_is_preserved_and_empty_prompt_has_no_ratio(inp, cached, expected_share):
    result = checked(run_responses(response(inp, cached, out=0)))["selected"]
    assert result["prompt_tokens"] == inp + cached
    assert result["cache_read"] == cached and result["fresh_input"] == inp
    assert result["cache_read_share"] == expected_share


def test_cache_writes_belong_to_non_cache_read_prompt_portion():
    result = checked(run_responses(response(100, 20, written=30)))["selected"]
    assert result["prompt_tokens"] == 150 and result["cache_read"] == 20
    assert result["fresh_input"] == 130 and result["cache_read_share"] == pytest.approx(20 / 150)


@pytest.mark.parametrize("field", ["input", "output", "cache_read", "cache_write"])
def test_missing_counter_does_not_turn_into_a_recorded_split(field):
    step = response()
    del step["tokens"][field]
    result = checked(run_responses(step))
    assert result["selected"] is None
    assert result["comparable"] is False and result["cache_read_delta"] is None


def test_total_derived_from_complete_recorded_components_remains_usable():
    step = response()
    del step["tokens"]["total"]
    run = run_responses(step)
    assert run.steps[0]["field_evidence"]["tokens.total"]["status"] == "derived"
    selected = checked(run)["selected"]
    assert selected["prompt_tokens"] == 130 and selected["cache_read"] == 30


@pytest.mark.parametrize("field", ["tokens.input", "tokens.total", "tokens.cache_read"])
def test_legacy_prompt_guard_does_not_promote_explicit_estimates(field):
    run = run_responses(response(field_evidence={field: field_evidence("estimated", basis="controlled_estimate")}))
    data = run.view("prompt_construction").data
    assert data["evolution"][0]["observed_prompt_tokens"] == 130
    assert checked(run, data)["selected"] is None


def test_globally_estimated_usage_is_not_a_reported_occupancy():
    run = run_responses(response(), tokens_estimated=True)
    assert checked(run)["selected"] is None


@pytest.mark.parametrize("kind", ["context_window", "prompt_peak"])
def test_separate_window_or_largest_request_does_not_borrow_billed_cache(kind):
    step = response()
    step["tokens"][kind] = 130
    if kind == "prompt_peak":
        step["tokens"]["prompt_peak_cache_read"] = 30
        step["field_evidence"] = {"context": field_evidence("derived", basis="controlled_recorded_maximum")}
    result = checked(run_responses(step))["selected"]
    assert result["prompt_tokens"] == 130
    assert result["prompt_basis"] == ("recorded_context_occupancy" if kind == "context_window" else "recorded_largest_request_in_step")
    assert result["cache_read"] is result["fresh_input"] is result["cache_read_share"] is result["cache_basis"] is None


def test_explicit_window_zero_stays_observed_even_without_usage_counters():
    run = run_responses({"role": "assistant", "model_id": "model-a", "session_id": "controlled",
                         "tokens": {"context_window": 0}})
    selected = checked(run)["selected"]
    assert selected["prompt_tokens"] == 0 and selected["prompt_basis"] == "recorded_context_occupancy"
    assert selected["cache_read"] is None


@pytest.mark.parametrize("kind", ["context_window", "prompt_peak"])
def test_estimated_occupancy_is_not_promoted_by_legacy_evolution(kind):
    step = response(field_evidence={"context": field_evidence("estimated", basis="controlled_estimate")})
    step["tokens"][kind] = 130
    run = run_responses(step)
    assert run.view("prompt_construction").data["evolution"][0]["observed_prompt_tokens"] == 130
    assert checked(run)["selected"] is None


def test_largest_request_has_its_own_evidence_independent_of_incomplete_aggregate_usage():
    step = response(field_evidence={
        "context": field_evidence("derived", basis="controlled_recorded_maximum"),
        "tokens.input": field_evidence("partial", basis="controlled_incomplete_sum"),
    })
    step["tokens"]["prompt_peak"] = 120
    selected = checked(run_responses(step))["selected"]
    assert selected["prompt_tokens"] == 120
    assert selected["prompt_basis"] == "recorded_largest_request_in_step"
    assert selected["cache_read"] is None


def test_native_codex_peak_without_peak_specific_provenance_remains_unknown(tmp_path):
    from tests.test_codex_occupancy import _rollout

    path = tmp_path / "controlled.jsonl"
    path.write_text("\n".join(json.dumps(row) for row in _rollout()), encoding="utf-8")
    run = tv.load(path)
    data = run.view("prompt_construction").data
    assert data["evolution"][-1]["observed_prompt_tokens"] == 98500
    selected_step = next(step for step in run.steps if step["role"] == "assistant")
    assert selected_step["field_evidence"]["tokens.input"]["status"] == "derived"
    assert selected_step["field_evidence"]["context"]["status"] == "unavailable"
    assert checked(run, data)["selected"] is None


def test_cache_count_above_compatible_prompt_is_not_a_cache_decomposition():
    step = response(10, 40, out=10)
    step["tokens"]["total"] = 20
    selected = checked(run_responses(step))["selected"]
    assert selected["prompt_tokens"] == 10
    assert selected["cache_read"] is selected["fresh_input"] is selected["cache_read_share"] is None


def test_two_measurement_bases_do_not_produce_a_numeric_delta():
    first, second = response(), response()
    second["tokens"]["context_window"] = 130
    result = checked(run_responses(first, second))
    assert result["selected"] and result["previous"]
    assert result["comparable"] is False and result["prompt_delta"] is result["cache_read_delta"] is None


@pytest.mark.parametrize("change", ["model", "missing_model", "branch", "context"])
def test_model_branch_or_context_transition_is_not_a_comparable_pair(change):
    first, second = response(), response(150, 40)
    if change == "model":
        second["model_id"] = "model-b"
    elif change == "missing_model":
        first["model_id"] = second["model_id"] = ""
    elif change == "branch":
        first["branch_id"], second["branch_id"] = "one", "two"
    else:
        second["session_id"] = "another-context"
    result = checked(run_responses(first, second))
    assert result["selected"] is not None and result["comparable"] is False
    assert result["prompt_delta"] is result["cache_read_delta"] is None


@pytest.mark.parametrize("previous", [None, "unknown"])
def test_no_declared_predecessor_is_not_repaired_with_nearest_neighbor(previous):
    run = run_responses()
    data = run.view("prompt_construction").data
    data["evolution"][-1]["previous_candidate_id"] = previous
    result = checked(run, data)
    assert result["selected"] is not None and result["previous"] is None
    assert result["comparable"] is False


def test_saved_client_capture_anchor_never_binds_step_counters_to_request_body():
    run = run_responses()
    capture = {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
               "capture_id": "controlled", "source": {"snapshot_sha256": run.request_capture_snapshot_sha256,
                                                         "step_count": 2}, "requests": [
                   {"request_id": "one", "canonical_position": 0, "model": "model-a", "body": {"messages": []}},
                   {"request_id": "two", "canonical_position": 1, "model": "model-a", "previous_request_id": "one",
                    "body": {"messages": []}}]}
    attached = run.with_request_capture(capture)
    data = attached.view("prompt_construction").data
    assert all(row["observed_prompt_tokens"] is None for row in data["evolution"])
    assert checked(attached, data) == {"selected": None, "previous": None, "comparable": False,
                                      "prompt_delta": None, "cache_read_delta": None}


@pytest.mark.parametrize("count", [1, 2, None])
def test_atif_single_call_input_is_inclusive_and_aggregate_input_is_unknown(tmp_path, count):
    step = {"step_id": 1, "source": "agent", "message": "Controlled response",
            "metrics": {"prompt_tokens": 100, "completion_tokens": 10, "cached_tokens": 40}}
    if count is not None:
        step["llm_call_count"] = count
    document = {"schema_version": "ATIF-v1.8", "agent": {"name": "Controlled", "version": "1", "model_name": "model-a"},
                "steps": [step]}
    path = tmp_path / "controlled.atif.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    result = checked(tv.load(path))
    if count == 1:
        assert result["selected"]["prompt_tokens"] == 100
        assert result["selected"]["cache_read"] == 40 and result["selected"]["fresh_input"] == 60
        assert result["selected"]["cache_read_share"] == 0.4
        assert result["selected"]["cache_basis"] == "recorded_atif_single_call_input"
    else:
        assert result["selected"] is None


def test_same_canonical_response_cannot_supply_multiple_request_measurements():
    run = run_responses()
    data = run.view("prompt_construction").data
    alias = {**data["evolution"][-1], "id": "another-recorded-request"}
    data["evolution"].append(alias)
    data["requests"].append({**data["requests"][-1], "id": alias["id"]})
    assert checked(run, data)["selected"] is None


def test_duplicate_native_indices_cannot_redirect_the_selected_source():
    run = run_responses()
    run.steps[1]["index"] = run.steps[0]["index"]
    result = checked(run)
    assert result["selected"] is None


def test_canonical_model_conflict_suppresses_pair_comparison():
    run = run_responses()
    data = run.view("prompt_construction").data
    run.steps[1]["model_id"] = "another-model"
    result = checked(run, data)
    assert result["comparable"] is False


def test_foreign_telemetry_metadata_does_not_authorize_source_measurements():
    run = run_responses(response())
    data = run.view("prompt_construction").data
    run.steps[0]["field_evidence"] = {}
    run.steps[0]["_otel"] = {"kind": "model_request", "fields": {"tokens." + field: "observed"
                           for field in ("input", "output", "cache_read", "cache_write", "total")}}
    assert checked(run, data)["selected"] is None


def test_compaction_input_is_not_substituted_for_recorded_post_window():
    before = response()
    before["tokens"]["context_window"] = 169786
    compaction = {"role": "compaction", "is_compaction_checkpoint": True, "session_id": "controlled",
                  "model_id": "model-a", "tokens": {"input": 173142}, "parts": [{"type": "compaction", "summary": "Recorded summary"}]}
    after = response()
    after["tokens"]["context_window"] = 42308
    result = checked(run_responses(before, compaction, after))
    assert result["selected"]["step_position"] == 2 and result["previous"]["step_position"] == 0
    assert result["selected"]["prompt_tokens"] == 42308 and result["previous"]["prompt_tokens"] == 169786
    assert result["prompt_delta"] == -127478 and result["cache_read_delta"] is None


def test_helper_has_no_file_provider_process_or_analysis_side_effects():
    run = run_responses()
    data = run.view("prompt_construction").data
    source_before, data_before = copy.deepcopy(run.to_dict(include_raw=True)), copy.deepcopy(data)
    with patch("builtins.open", side_effect=AssertionError("no reads")), \
         patch("io.open", side_effect=AssertionError("no reads")), \
         patch("socket.create_connection", side_effect=AssertionError("no network")), \
         patch("subprocess.run", side_effect=AssertionError("no processes")), \
         patch.object(tv.Trajectory, "view", side_effect=AssertionError("already-built data only")):
        assert checked(run, data)["comparable"] is True
    assert run.to_dict(include_raw=True) == source_before and data == data_before
