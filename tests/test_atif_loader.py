"""ATIF's public loader uses the exact selected file and embedded tree only."""

from __future__ import annotations

import builtins
import copy
import hashlib
import io
import json
from pathlib import Path
from unittest.mock import patch

import pytest

import agent_trajviz as tv
from agent_trajviz import plugins
from agent_trajviz.insight import loaders
from agent_trajviz.insight.loaders import detect_format, load_trajectory
from agent_trajviz.insight.session import LoadedSession, load_session


def _step(step_id: int, source: str, message: str, **values) -> dict:
    return {"step_id": step_id, "source": source, "message": message, **values}


def _document(*, version: str = "ATIF-v1.8", steps: list | None = None,
              trajectory_id: str = "root", session_id: str = "same-run") -> dict:
    return {"schema_version": version, "trajectory_id": trajectory_id, "session_id": session_id,
            "agent": {"name": "test-agent", "version": "1", "model_name": "test-model"},
            "steps": steps if steps is not None else [
                _step(1, "user", "Inspect the repository", timestamp="2026-01-01T00:00:00Z"),
                _step(2, "agent", "Reviewed the files", timestamp="2026-01-01T00:01:00Z",
                      llm_call_count=1, metrics={"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}),
            ]}


def _write(path: Path, value: object) -> bytes:
    data = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    return data


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
@pytest.mark.parametrize("selected", [None, "atif"])
def test_public_load_and_ui_share_exact_file_identity(tmp_path: Path, suffix: str, selected: str | None) -> None:
    source = tmp_path / f"session{suffix}"
    data = _write(source, _document())
    run = tv.load(source, format=selected)
    assert run.format == "atif"
    assert run.format_label == "ATIF"
    assert run.sha256 == hashlib.sha256(data).hexdigest()
    assert len(run.steps) == 2
    assert run.steps[1]["tokens"]["total"] == 12
    assert run.steps[1]["tokens"]["input"] == 10  # Inclusive cached input, never 10 + 4.
    assert run.steps[1]["tokens"]["cache_read"] == 4
    assert all(step["duration"] is None for step in run.steps)
    report = run.import_report
    assert report["adapter"]["id"] == "atif"
    assert report["adapter"]["dialect"] == "ATIF-v1.8"
    assert report["record_counts"]["read"] == 1
    assert report["record_counts"]["normalized"] == 2
    assert len(report["members"]) == 1
    member = report["members"][0]
    assert member["sha256"] == hashlib.sha256(data).hexdigest()
    assert member["byte_size"] == len(data)
    assert member["role"] == "parent"
    assert run.steps[1]["field_evidence"]["tokens.input"]["source_refs"][0]["member_id"] == member["id"]
    ui = load_session(str(source), format_hint=selected or "")
    assert isinstance(ui, LoadedSession)
    assert ui.steps == run.steps
    assert ui.raw["_source_sha256"] == run.sha256


def test_embedded_tree_uses_one_physical_source_member(tmp_path: Path) -> None:
    root = _document(steps=[
        _step(1, "user", "Inspect the tests"),
        _step(2, "agent", "Delegate", tool_calls=[{
            "tool_call_id": "launch", "function_name": "delegate", "arguments": {},
        }], observation={"results": [{"source_call_id": "launch", "content": "Child reviewed tests",
                                       "subagent_trajectory_ref": [{"trajectory_id": "worker"}]}]}),
    ])
    child = _document(trajectory_id="worker", steps=[
        _step(1, "user", "Read tests"),
        _step(2, "agent", "Read the test suite", metrics={"prompt_tokens": 20, "completion_tokens": 3}),
    ])
    root["subagent_trajectories"] = [child]
    source = tmp_path / "embedded.json"
    data = _write(source, root)
    run = tv.load(source)
    assert len(run.steps) == 4
    assert sum(step["tokens"]["total"] for step in run.steps) == 23
    assert len(run.import_report["members"]) == 1
    member_id = run.import_report["members"][0]["id"]
    assert run.sha256 == hashlib.sha256(data).hexdigest()
    children = [step for step in run.steps if step["is_sub_agent"]]
    assert len(children) == 2
    assert {step["session_id"] for step in run.steps} == {"same-run"}
    assert len({step["thread_id"] for step in run.steps}) == 2
    for step in run.steps:
        for fact in step["field_evidence"].values():
            assert all(ref["member_id"] == member_id for ref in fact["source_refs"])
    child_fact = children[-1]["field_evidence"]["tokens.input"]
    assert child_fact["source_refs"][0]["json_pointer"] == "/subagent_trajectories/0/steps/1/metrics/prompt_tokens"
    assert children[-1]["tool_calls"] == []


@pytest.mark.parametrize("version", ["ATIF-v9.0", "ATIF-v1.99", "ATIF-vbad"])
def test_unknown_explicit_versions_are_detected_then_rejected(tmp_path: Path, version: str) -> None:
    payload = _document(version=version)
    payload["_source_format"] = "opencode"  # A private claim cannot hide the explicit version marker.
    source = tmp_path / "future.json"
    _write(source, payload)
    assert detect_format(payload) == "atif"
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source)
    assert caught.value.code == "unsupported_version"


@pytest.mark.parametrize("change", [
    {"steps": {}}, {"agent": None}, {"schema_version": None},
    {"steps": [{"step_id": 2, "source": "agent", "message": "bad ordering"}]},
])
def test_invalid_explicit_input_never_silently_produces_steps(tmp_path: Path, change: dict) -> None:
    payload = _document()
    payload.update(change)
    source = tmp_path / "invalid.json"
    _write(source, payload)
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="atif")
    assert caught.value.code == "invalid_atif"


def test_detection_requires_marker_and_enforces_format_mismatch(tmp_path: Path) -> None:
    unmarked = _document()
    unmarked.pop("schema_version")
    assert detect_format(unmarked) == "unknown"
    source = tmp_path / "session.json"
    _write(source, _document())
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="opencode")
    assert caught.value.code == "mismatch"
    assert caught.value.detected == "atif"
    source.write_text(json.dumps({"info": {"id": "opencode"}, "messages": []}), encoding="utf-8")
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="atif")
    assert caught.value.code == "mismatch"


@pytest.mark.parametrize("container", ["array", "jsonl"])
def test_atif_is_not_claimed_as_an_event_stream(tmp_path: Path, container: str) -> None:
    source = tmp_path / "session.jsonl"
    if container == "array":
        _write(source, [_document()])
    else:
        source.write_text(json.dumps(_document()) + "\n" + json.dumps(_document(trajectory_id="second")) + "\n", encoding="utf-8")
    result = load_trajectory(str(source))
    assert result["_error_code"] == "invalid_atif"


def test_native_private_converter_claims_cannot_bypass_validation(tmp_path: Path) -> None:
    source = tmp_path / "forged.json"
    _write(source, {"_atif_format": True, "_atif_parsed_steps": [{"role": "assistant", "tokens": {"total": 999}}]})
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="atif")
    assert caught.value.code == "invalid_atif"


@pytest.mark.parametrize("include_raw", [False, True])
def test_portable_snapshot_reload_never_reopens_native_or_referenced_sources(tmp_path: Path, include_raw: bool) -> None:
    source = tmp_path / "session.json"
    native = _document()
    native["continued_trajectory_ref"] = "/missing/continuation.json"
    native["extra"] = {"reference_path": "https://example.invalid/never-fetch"}
    _write(source, native)
    run = tv.load(source)
    saved = run.to_dict(include_raw=include_raw)
    source.unlink()
    with patch.object(builtins, "open", side_effect=AssertionError("snapshot must remain inert")), \
         patch.object(Path, "open", side_effect=AssertionError("snapshot must remain inert")):
        replay = tv.Trajectory.from_dict(copy.deepcopy(saved))
        assert replay.import_report == run.import_report
        assert replay.steps == run.steps
        assert replay.view("field_evidence").data == run.view("field_evidence").data


def test_declaring_reference_paths_does_not_read_their_contents(tmp_path: Path) -> None:
    source = tmp_path / "session.json"
    forbidden = tmp_path / "must-not-read.json"
    forbidden.write_text("not valid JSON", encoding="utf-8")
    native = _document()
    native["continued_trajectory_ref"] = str(forbidden)
    native["steps"][1]["observation"] = {"results": [{"content": "external child",
        "subagent_trajectory_ref": [{"trajectory_id": "missing", "trajectory_path": str(forbidden)}]}]}
    _write(source, native)
    actual_open = builtins.open

    def guarded_open(path, *args, **kwargs):
        assert Path(path) != forbidden
        return actual_open(path, *args, **kwargs)

    with patch.object(builtins, "open", side_effect=guarded_open):
        run = tv.load(source)
    assert run.steps
    assert len(run.import_report["members"]) == 1
    assert forbidden.read_text(encoding="utf-8") == "not valid JSON"


@pytest.mark.parametrize("suffix,prefix", [(".json", b"{\"notes\": \""), (".zip", b"PK")])
def test_selected_native_source_cap_precedes_hash_decode_and_parse(tmp_path: Path, suffix: str, prefix: bytes) -> None:
    source = tmp_path / f"large{suffix}"
    source.write_bytes(prefix + b"x" * 128)
    with patch.object(loaders, "MAX_SELECTED_SOURCE_BYTES", 32), \
         patch.object(loaders, "_sha256_bytes", side_effect=AssertionError("oversized source must not be hashed")), \
         patch.object(loaders, "decode_session_text", side_effect=AssertionError("oversized source must not be decoded")):
        result = load_trajectory(str(source))
    assert result["_error_code"] == "size_limit"
    assert "32-byte limit" in result["_error"]


def test_registered_source_cap_preserves_read_error_contract(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "registered.json"
    source.write_bytes(b"{" + b"x" * 128)
    key = "selected_size_limit_probe"

    def forbidden_parser(value):
        raise AssertionError("oversized source must not reach the registered parser")

    fmt = tv.Format(key=key, label="Size probe", parse=forbidden_parser)
    monkeypatch.setitem(plugins._CUSTOM, key, fmt)
    monkeypatch.setitem(plugins._LABELS, key, fmt.label)
    with patch.object(loaders, "MAX_SELECTED_SOURCE_BYTES", 32):
        payload, digest, error = loaders.read_payload(str(source))
        assert payload is digest is None
        assert error and "32-byte limit" in error
        with pytest.raises(tv.LoadError) as caught:
            tv.load(source, format=key)
    assert caught.value.code == "load_failed"
    assert "32-byte limit" in str(caught.value)


def test_exactly_at_selected_source_cap_still_loads_without_rehashing(tmp_path: Path) -> None:
    source = tmp_path / "boundary.json"
    data = _write(source, _document())
    with patch.object(loaders, "MAX_SELECTED_SOURCE_BYTES", len(data)):
        run = tv.load(source)
    assert run.sha256 == hashlib.sha256(data).hexdigest()
    assert run.import_report["members"][0]["byte_size"] == len(data)


def test_absent_atif_usage_is_unavailable_instead_of_estimated(tmp_path: Path) -> None:
    source = tmp_path / "missing-usage.json"
    _write(source, _document(steps=[
        _step(1, "user", "Inspect missing counters"),
        _step(2, "agent", "Reviewed the trajectory", llm_call_count=1),
    ]))
    run = tv.load(source)
    assert run.tokens_estimated is False
    assert run.raw["_capabilities"]["has_runtime_token_usage"] is False
    assert all(value is None for value in run.metrics["tokens"].values())
    quality = run.metrics["data_quality"]["fields"]["tokens.total"]
    assert quality["status"] == "unavailable"
    assert quality["unavailable"] == 1 and quality["estimated"] == 0
    tasks = run.view("session_tasks").data
    assert tasks["usage"]["missing"] == 1
    assert tasks["usage"]["observed"] == tasks["usage"]["partial"] == 0
    assert tasks["usage_breakdown"]["input"] == {
        "tokens": None, "observed": 0, "derived": 0, "missing": 1, "basis": "unavailable",
    }


@pytest.mark.parametrize("payload,limit", [(b"", 0), (b"small", 100), (b"x" * 100_000, 70_000)])
def test_selected_reader_bounds_each_allocation_and_total_lookahead(payload: bytes, limit: int) -> None:
    class TrackingReader(io.BytesIO):
        def __init__(self, data):
            super().__init__(data)
            self.requests = []

        def read(self, size=-1):
            assert 0 < size <= 64 * 1024
            self.requests.append(size)
            return super().read(size)

    reader = TrackingReader(payload)
    assert loaders.read_selected_bytes(reader, limit=limit) == payload[:limit + 1]
    assert reader.tell() <= limit + 1
    assert reader.requests


def test_default_selected_limit_does_not_allocate_its_entire_budget_for_tiny_file(tmp_path: Path) -> None:
    import tracemalloc

    source = tmp_path / "tiny.bin"
    source.write_bytes(b"tiny")
    tracemalloc.start()
    try:
        with source.open("rb") as handle:
            assert loaders.read_selected_bytes(handle) == b"tiny"
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1024 * 1024


@pytest.mark.parametrize("active", [True, False])
def test_session_details_exclude_copied_timestamps_without_erasing_native_refs(tmp_path: Path, active: bool) -> None:
    rows = [
        _step(1, "user", "Copied earlier request", is_copied_context=True, timestamp="2025-01-01T00:00:00Z"),
        _step(2, "agent", "Copied earlier response", is_copied_context=True, timestamp="2025-01-01T00:01:00Z"),
    ]
    if active:
        rows.extend([
            _step(3, "user", "Current request", timestamp="2026-01-01T00:00:00Z"),
            _step(4, "agent", "Current response", timestamp="2026-01-01T00:00:10Z",
                  llm_call_count=1, metrics={"prompt_tokens": 10, "completion_tokens": 2}),
        ])
    source = tmp_path / "copied-history.json"
    data = _write(source, _document(steps=rows))
    run = tv.load(source)
    details = run.view("session").data
    assert details["started_at"] == ("2026-01-01T00:00:00+00:00" if active else None)
    assert details["finished_at"] == ("2026-01-01T00:00:10+00:00" if active else None)
    assert run.metrics["wall_clock"] == (10 if active else None)
    assert run.steps[0]["time_created_ms"] == 1735689600000
    assert run.sha256 == hashlib.sha256(data).hexdigest()
    saved_refs = [run.view("field_evidence", step_position=position).data for position in range(len(rows))]
    saved_report = run.import_report
    saved_documents = [run.to_dict(include_raw=include_raw) for include_raw in (False, True)]
    source.unlink()
    for document in saved_documents:
        replay = tv.Trajectory.from_dict(document)
        assert replay.import_report == saved_report
        assert replay.metrics["wall_clock"] == run.metrics["wall_clock"]
        assert replay.steps == run.steps
        assert [replay.view("field_evidence", step_position=position).data for position in range(len(rows))] == saved_refs
    full_replay = tv.Trajectory.from_dict(saved_documents[1])
    assert full_replay.view("session").data == details


@pytest.mark.parametrize("include_raw", [False, True])
@pytest.mark.parametrize("sorted_keys", [False, True])
@pytest.mark.parametrize("selected", [None, "atif"])
def test_canonical_atif_export_dispatch_preserves_saved_source_identity(
    tmp_path: Path, include_raw: bool, sorted_keys: bool, selected: str | None,
) -> None:
    native = tmp_path / "native.json"
    payload = _document()
    payload["steps"][1]["message"] = "Long recorded response " * 500
    data = _write(native, payload)
    run = tv.load(native)
    snapshot = run.to_dict(include_raw=include_raw)
    exported = tmp_path / "export.json"
    encoded = json.dumps(snapshot, sort_keys=sorted_keys, ensure_ascii=False).encode("utf-8")
    exported.write_bytes(encoded)
    native.unlink()
    if sorted_keys:
        assert snapshot["type"].encode() not in encoded[:4096]
    with patch.object(loaders, "read_selected_bytes", wraps=loaders.read_selected_bytes) as reads:
        restored = tv.load(exported, format=selected)
    assert len(reads.call_args_list) == 1
    assert restored.sha256 == run.sha256 == hashlib.sha256(data).hexdigest()
    assert restored.import_report == run.import_report
    assert restored.steps == run.steps
    assert restored.view("session_tasks").data == run.view("session_tasks").data


@pytest.mark.parametrize("malformation", ["version", "steps", "record"])
def test_sorted_canonical_snapshots_still_use_public_schema_validation(tmp_path: Path, malformation: str) -> None:
    snapshot = tv.Trajectory.from_steps([{"role": "user", "text_preview": "long text " * 1000}], format="atif").to_dict()
    if malformation == "version":
        snapshot["schema_version"] = 2
    elif malformation == "steps":
        snapshot["steps"] = None
    else:
        snapshot["steps"][0]["tool_calls"] = {}
    # Keep the type discriminator beyond the cheap prefix even for the case
    # that replaces steps, exercising the parsed-document fallback itself.
    snapshot["a_extension"] = "x" * 5000
    source = tmp_path / "malformed-export.json"
    source.write_text(json.dumps(snapshot, sort_keys=True), encoding="utf-8")
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="atif")
    assert caught.value.code == "unsupported_schema"


def test_sorted_canonical_format_mismatch_is_checked_after_snapshot_validation(tmp_path: Path) -> None:
    snapshot = tv.Trajectory.from_steps([{"role": "user", "text_preview": "long text " * 1000}], format="atif").to_dict()
    source = tmp_path / "export.json"
    source.write_text(json.dumps(snapshot, sort_keys=True), encoding="utf-8")
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source, format="opencode")
    assert caught.value.code == "mismatch"
    assert caught.value.detected == "atif"
