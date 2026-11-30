"""Label summaries distinguish original records from filtered chart/timeline rows."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

from i18n_test_helpers import unmark_html
from agent_trajviz.insight.labels import aggregate_labels
from agent_trajviz.insight.presenters.label_ui import build_label_ui_payload


def _record(index, role="assistant", *, unknown=False):
    return {
        "index": index,
        "role": role,
        "phase": "unknown" if unknown else "user" if role == "user" else "implement",
        "action": "unknown" if unknown else "user_prompt" if role == "user" else "implement_tests",
        "label_source": "fallback" if unknown else "default" if role == "user" else "llm",
        "duration_s": 1.0,
    }


def _write(tmp_path, steps):
    value = {
        "schema_version": "trajectory_labels.v2",
        "taxonomy_version": "v1",
        "model": "fixture-model",
        "steps": steps,
    }
    path = tmp_path / "session_labeled.json"
    path.write_text(json.dumps(value))
    return path, value


def test_run1_sized_coverage_explains_unknown_user_defaults_and_assistant_charts(tmp_path):
    # Synthetic counts mirror the audited204-record run without storing its data.
    steps = [_record(index, "user" if index in (0, 101) else "assistant", unknown=index == 181) for index in range(204)]
    phases = ("understand", "implement", "validate", "debug", "report")
    for record in steps:
        if record["role"] == "assistant" and record["phase"] != "unknown":
            record["phase"] = phases[record["index"] % len(phases)]
    path, value = _write(tmp_path, steps)
    before = path.read_bytes()
    run = SimpleNamespace(steps=[{"index": r["index"], "role": r["role"]} for r in steps])
    output = build_label_ui_payload(str(path), run=run)
    badge = unmark_html(output["badge_html"])
    assert "Labels loaded — 203/204 steps labeled; 1 unknown" in badge
    assert "assistant: 201/202 classified" in badge
    assert "user records: 2 (2 default labels)" in badge
    assert "201 classified assistant steps across 5 phases" in badge
    assert "Timeline: 203 steps, including 2 user prompts" in badge
    assert "Unknown assistant labels remain in the sidecar" in badge
    assert "fixture-model" in output["status_html"]
    assert path.read_bytes() == before
    agg = aggregate_labels(copy.deepcopy(value))
    assert agg["unknown"] == 1 and sum(agg["phase_counts"].values()) == 201
    assert len(agg["steps"]) == 203 and 181 not in [row["index"] for row in agg["steps"]]


def test_run2_sized_complete_coverage_does_not_count_users_as_assistant_classifications(tmp_path):
    steps = [_record(index, "user" if index in (0, 51) else "assistant") for index in range(104)]
    path, _ = _write(tmp_path, steps)
    badge = unmark_html(build_label_ui_payload(str(path))["badge_html"])
    assert "104/104 steps labeled; 0 unknown" in badge
    assert "assistant: 102/102 classified" in badge
    assert "Phase/action charts: 102 classified assistant steps" in badge
    assert "Timeline: 104 steps, including 2 user prompts" in badge


def test_sparse_sidecar_separates_missing_records_from_unknown_labels(tmp_path):
    path, _ = _write(tmp_path, [_record(1), _record(3, unknown=True)])
    run = SimpleNamespace(steps=[{"index": index, "role": "assistant"} for index in range(5)])
    badge = unmark_html(build_label_ui_payload(str(path), run=run)["badge_html"])
    assert "1/5 steps labeled; 1 unknown; 3 without label records" in badge
    assert "assistant: 1/2 classified" in badge
    assert "Timeline: 1 steps" in badge


def test_other_role_unknown_is_not_counted_as_an_assistant_failure(tmp_path):
    path, _ = _write(tmp_path, [_record(0, "user"), _record(1), _record(2, "system", unknown=True)])
    badge = unmark_html(build_label_ui_payload(str(path))["badge_html"])
    assert "2/3 steps labeled; 1 unknown" in badge
    assert "assistant: 1/1 classified" in badge and "other roles: 1" in badge


def test_legacy_roleless_records_and_empty_sidecars_keep_honest_denominators(tmp_path):
    record = _record(0)
    record.pop("role")
    path, _ = _write(tmp_path, [record])
    badge = unmark_html(build_label_ui_payload(str(path))["badge_html"])
    assert "1/1 steps labeled; 0 unknown" in badge and "assistant: 1/1 classified" in badge
    path, _ = _write(tmp_path, [])
    assert "0/0 steps labeled; 0 unknown" in build_label_ui_payload(str(path))["badge_html"]


def _v1_sidecar_naming(tmp_path, trajectory_file):
    """A v1 sidecar (assistant labels only) whose ``trajectory_file`` names another file."""
    path = tmp_path / "upload" / "labels.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "taxonomy_version": "v1", "model": "fixture-model", "trajectory_file": str(trajectory_file),
        "steps": [{"index": 1, "phase": "implement", "action": "code_editing", "duration_s": 1.0}],
    }), encoding="utf-8")
    return path


def _server_trajectory(tmp_path, prompt):
    path = tmp_path / "server" / "session.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    records = [
        {"type": "user", "sessionId": "srv", "uuid": "u1", "timestamp": "2026-10-26T10:00:00.000Z",
         "message": {"role": "user", "content": prompt}},
        {"type": "assistant", "sessionId": "srv", "uuid": "a1", "parentUuid": "u1",
         "timestamp": "2026-10-26T10:00:02.000Z",
         "message": {"role": "assistant", "id": "m1", "model": "x", "content": [{"type": "text", "text": "ok"}],
                     "stop_reason": "end_turn", "usage": {"input_tokens": 1, "output_tokens": 1}}},
    ]
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def test_dashboard_labels_never_open_the_trajectory_file_an_upload_names(tmp_path):
    # An uploaded sidecar is untrusted: the dashboard must not load a server
    # path from it, or a visitor could read prompts from any trajectory there.
    secret = "SERVER-ONLY PROMPT 7f3a"
    sidecar = _v1_sidecar_naming(tmp_path, _server_trajectory(tmp_path, secret))
    payload = build_label_ui_payload(str(sidecar))
    assert secret not in payload["timeline_fig"].to_json()
    assert "including 0 user prompts" in unmark_html(payload["badge_html"])


def test_dashboard_labels_take_user_turns_from_the_loaded_run(tmp_path):
    import agent_trajviz as tv

    named = _server_trajectory(tmp_path, "PROMPT FROM THE NAMED FILE")
    loaded_path = tmp_path / "loaded" / "session.jsonl"
    loaded_path.parent.mkdir()
    loaded_path.write_text(
        _server_trajectory(tmp_path / "copy", "PROMPT FROM THE LOADED RUN").read_text(encoding="utf-8"),
        encoding="utf-8")
    run = tv.load(loaded_path)
    payload = build_label_ui_payload(str(_v1_sidecar_naming(tmp_path, named)), run=run)
    timeline = payload["timeline_fig"].to_json()
    assert "PROMPT FROM THE LOADED RUN" in timeline
    assert "PROMPT FROM THE NAMED FILE" not in timeline


def test_comparison_label_uploads_never_open_the_trajectory_file_they_name(tmp_path, monkeypatch):
    from pathlib import Path

    import agent_trajviz as tv
    from agent_trajviz.insight import loaders
    from agent_trajviz.insight.insight import build_ui

    server = _server_trajectory(tmp_path, "SERVER-ONLY PROMPT")
    opened = []
    original = loaders.load_trajectory

    def spy(path, *args, **kwargs):
        opened.append(Path(path).resolve())
        return original(path, *args, **kwargs)

    monkeypatch.setattr(loaders, "load_trajectory", spy)
    fixture = Path(__file__).resolve().parent / "fixtures" / "claude_current" / "session-current.jsonl"
    run = tv.load(fixture)
    sidecar = tmp_path / "upload" / "labels.json"
    sidecar.parent.mkdir()
    assistant = next(step["index"] for step in run.steps if step["role"] == "assistant")
    sidecar.write_text(json.dumps({
        "taxonomy_version": "v1", "model": "fixture-model", "trajectory_file": str(server),
        "steps": [{"index": assistant, "phase": "implement", "action": "code_editing", "duration_s": 1.0}],
    }), encoding="utf-8")
    app = build_ui(allow_server_paths=False)
    handler = next(f.fn for f in app.fns.values() if getattr(f.fn, "__name__", "") == "on_run_comparison")
    *_charts, status = handler(str(fixture), None, "", str(sidecar), str(sidecar), run, False)
    assert "Label comparison unavailable" not in status
    assert server.resolve() not in opened
