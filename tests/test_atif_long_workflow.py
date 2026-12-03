"""Controlled 145-step mixed-task ATIF recording; no recorded command is run."""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import jsonschema
from gradio_client import Client

import agent_trajviz as tv
from test_tasks_workflow_http import _call, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard

START = datetime(2026, 11, 30, 10, tzinfo=UTC)


def build_long_atif(directory: Path):
    """Build independent source counters with closed-form expected totals."""
    directory.mkdir(parents=True, exist_ok=True)
    root = {"schema_version": "ATIF-v1.8", "trajectory_id": "root-workflow", "session_id": "shared-session",
            "agent": {"name": "Offline report-service workflow", "version": "controlled-1", "model_name": "recorded-model"},
            "notes": "Synthetic end-to-end fixture; commands and results are saved data, never executed.", "steps": []}

    def add(document, source, message, *, at=None, **fields):
        step = {"step_id": len(document["steps"]) + 1, "source": source, "message": message,
                "timestamp": (at or START + timedelta(seconds=len(document["steps"]))).isoformat(), **fields}
        document["steps"].append(step)
        return step

    def tool(call_id, name, arguments, output, *, child=None):
        result = {"source_call_id": call_id, "content": output}
        if child:
            result["subagent_trajectory_ref"] = [{"trajectory_id": child, "session_id": "shared-session"}]
        return {"tool_calls": [{"tool_call_id": call_id, "function_name": name, "arguments": arguments}],
                "observation": {"results": [result]}}

    add(root, "user", "OLD_REQUEST_CANARY: inherited historical request", at=datetime(2025, 1, 1, tzinfo=UTC),
        is_copied_context=True)
    add(root, "agent", "Inherited historical work; excluded from current work totals.",
        at=datetime(2025, 1, 1, 0, 0, 1, tzinfo=UTC), is_copied_context=True,
        metrics={"prompt_tokens": 9000, "completion_tokens": 999, "cached_tokens": 8000, "cost_usd": 99},
        **tool("old-command", "Bash", {"command": "pytest tests/old_history.py -q"}, "3 passed"))
    prompts = ["TASK_ONE_CANARY: Implement robust CSV ingestion for the report service.",
               "Add cached schema validation and test its error handling.",
               "Investigate report latency and leave a bounded local follow-up."]
    launches = {}
    for task, prompt in enumerate(prompts, 1):
        add(root, "user", prompt)
        if task in (1, 2):
            add(root, "agent", "Dispatching the next recorded operation.", llm_call_count=0)
        for turn in range(40):
            if task == 2 and turn == 15:
                add(root, "system", "A recorded context replacement occurred.",
                    extra={"context_management": {"type": "compaction", "boundary": "replace"}},
                    observation={"results": [{"content": "POST_REPLACEMENT_SUMMARY: CSV ingestion is implemented; continue schema validation and latency work."}]})
            call_id = f"task-{task}-call-{turn}"
            target = ["src/reporting/csv.py", "src/reporting/schema.py", "src/reporting/cache.py"][task - 1]
            if turn == 10 and task < 3:
                child = "csv-review" if task == 1 else "schema-review"
                arguments = {"description": child, "prompt": "Review the visible local change and its tests."}
                operation = tool(call_id, "Task", arguments, "Delegated review is recorded.", child=child)
                launches[child] = START + timedelta(seconds=len(root["steps"]))
            elif turn % 4 == 0:
                operation = tool(call_id, "Read", {"file_path": target}, "def build_report(rows):\n    return list(rows)\n")
            elif turn % 4 == 1:
                operation = tool(call_id, "Edit", {"file_path": target, "old_string": "return rows", "new_string": "return list(rows)"},
                                 "The requested replacement was applied.")
            elif turn % 4 == 2:
                operation = tool(call_id, "Bash", {"command": f"python -m pytest -q tests/test_task_{task}.py"}, "8 passed in 0.42s")
            else:
                operation = tool(call_id, "Write", {"file_path": f"tests/test_task_{task}.py", "content": "def test_rows():\n    assert list([1]) == [1]\n"},
                                 "File written.")
            message = f"Task {task}, operation {turn + 1}: inspect, implement and validate the local report-service change."
            if task == 3 and turn == 39:
                message = ("The latency trace is understood.\nRemaining work: "
                           "Add the LRU eviction regression test and rerun the focused tests.")
            prompt_tokens = task * 1000 + 25 * turn
            add(root, "agent", message, llm_call_count=2 if task == 2 and turn == 30 else 1,
                metrics={"prompt_tokens": prompt_tokens, "completion_tokens": 20 + turn % 4,
                         "cached_tokens": prompt_tokens - 120, "cost_usd": task / 1000}, **operation)
    children = []
    for child_number, identity in enumerate(("csv-review", "schema-review")):
        child = {"schema_version": "ATIF-v1.8", "trajectory_id": identity, "session_id": "shared-session",
                 "agent": {"name": "Review agent", "version": "controlled-1", "model_name": "recorded-model"}, "steps": []}
        if child_number == 0:
            add(child, "agent", "Inherited review context.", at=datetime(2025, 2, 1, tzinfo=UTC), is_copied_context=True,
                metrics={"prompt_tokens": 7000, "completion_tokens": 777, "cached_tokens": 6000},
                **tool("old-child-read", "Read", {"file_path": "old/retired.py"}, "Historical file contents"))
        add(child, "user", "Review this delegated change without performing external actions.", at=launches[identity])
        for turn in range(7):
            prompt_tokens = (400 if child_number == 0 else 600) + 10 * turn
            add(child, "agent", f"Recorded review operation {turn + 1}.", at=launches[identity] + timedelta(milliseconds=100 * (turn + 1)),
                llm_call_count=1, metrics={"prompt_tokens": prompt_tokens, "completion_tokens": 5,
                                           "cached_tokens": prompt_tokens - 50, "cost_usd": 0.0005},
                **tool(f"{identity}-{turn}", "Read", {"file_path": "src/reporting/csv.py" if child_number == 0 else "src/reporting/schema.py"},
                       "Recorded review source."))
        children.append(child)
    root["subagent_trajectories"] = children
    root["final_metrics"] = {"total_prompt_tokens": 305920, "total_completion_tokens": 2650,
                             "total_cached_tokens": 290820, "total_cost_usd": 0.247, "total_steps": len(root["steps"])}
    path = directory / "mixed-workflow.atif.json"
    path.write_text(json.dumps(root, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_long_mixed_atif_preserves_source_and_reconciles_causal_task_usage(tmp_path):
    path = build_long_atif(tmp_path)
    run = tv.load(path)
    assert len(run.steps) == 145
    assert run.metrics["tokens"]["total"] == 308570
    assert run.metrics["tokens"]["cache_read"] == 290820
    tasks = run.view("session_tasks").data
    assert len(tasks["tasks"]) == 3
    assert [task["usage"]["tokens"] for task in tasks["tasks"]] == [63405, 104805, 140360]
    assert sum(task["usage"]["tokens"] for task in tasks["tasks"]) == tasks["usage"]["tokens"] == 308570
    assert run.import_report["source"]["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert len(run.import_report["members"]) == 1
    assert run.import_report["adapter"]["dialect"] == "ATIF-v1.8"
    assert run.view("session").data["started_at"].startswith("2026-11-30")
    assert run.metrics["tool_call_count"] == 134
    assert "User repeated a message" not in json.dumps(run.view("issues").data)
    # Each reviewer re-reads its file six times in its own context. Every root
    # read follows a root edit, although the reviewers share its session id.
    rereads = [issue for issue in run.view("issues").data if "redundant_reread" in issue["source_id"]]
    assert [issue["title"] for issue in rereads] == ["Re-read an unchanged file (6×)"] * 2
    assert all(run.steps[index]["is_sub_agent"] for issue in rereads for index in issue["steps"])
    for view in run.views().values():
        jsonschema.validate(view.to_dict(), tv.view_schema(view.id))
    prompt = run.view("prompt_construction").data
    selected_text = json.dumps(prompt["selected_request"]["messages"])
    assert "TASK_ONE_CANARY" not in selected_text and "POST_REPLACEMENT_SUMMARY" in selected_text
    [multi_call] = [step["index"] for step in run.steps if step["_atif"]["llm_call_count"] == 2]
    aggregated = next(row for row in prompt["evolution"] if row["step_index"] == multi_call)
    assert aggregated["observed_prompt_tokens"] is None and aggregated["observed_prompt_basis"] is None
    remaining = tasks["tasks"][-1]["evidence"]
    assert remaining["followup"][0]["text"] == "Add the LRU eviction regression test and rerun the focused tests."
    assert remaining["advisory"]["status"] == "review"
    assert remaining["advisory"]["execution"] == "not_run"
    for include_raw in (False, True):
        restored = tv.Trajectory.from_dict(json.loads(json.dumps(run.to_dict(include_raw=include_raw))))
        assert restored.metrics == run.metrics
        assert restored.view("session_tasks").data == tasks
        assert restored.import_report == run.import_report


def test_served_long_atif_tasks_prompt_and_field_evidence_share_one_loaded_snapshot(tasks_dashboard, tmp_path):
    path = build_long_atif(tmp_path)
    expected = tv.load(path)
    client = Client(tasks_dashboard.local_url, verbose=False)
    loaded = _load(tasks_dashboard, client, path)
    assert "308,570" in loaded["session-tasks-report"]
    assert "63,405" in loaded["session-tasks-report"] and "104,805" in loaded["session-tasks-report"]
    assert "src/reporting/csv.py" in loaded["session-tasks-report"]
    assert json.loads(loaded["import-report-json"]) == expected.import_report
    for position in (0, 10, 70, 120, 140, 144):
        detail = _call(tasks_dashboard, client, "inspect_evidence", {"field-evidence-position": position})
        assert json.loads(detail["field-evidence-json"]) == expected.view("field_evidence", step_position=position).data
    reset = _load(tasks_dashboard, client, None)
    assert reset["import-report-json"] == reset["field-evidence-json"] == ""
