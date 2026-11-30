"""Native Codex task boundaries honor recorded prompt and context kinds."""

import json

import pytest

import agent_trajviz as tv
from agent_trajviz.insight.tasks import analyze_session_tasks
from agent_trajviz.insight.workflow_role import workflow_role


def _message(role, content, *, kinds=None, turn=None):
    payload = {"type": "message", "role": role, "content": content}
    if kinds is not None:
        payload["internal_chat_message_metadata_passthrough"] = {
            "turn_id": turn, "content_item_kinds": kinds,
        }
    return "response_item", payload


def _text(role, text, **kwargs):
    kind = "output_text" if role == "assistant" else "input_text"
    return _message(role, [{"type": kind, "text": text}], **kwargs)


def _receipt(content, turn=None):
    return "event_msg", {
        "type": "item_completed",
        "turn_id": turn,
        "item": {"type": "UserMessage", "content": content},
    }


def _finished(total):
    return [
        ("event_msg", {"type": "token_count", "info": {
            "last_token_usage": {"input_tokens": total - 1, "output_tokens": 1, "total_tokens": total},
        }}),
        ("event_msg", {"type": "task_complete"}),
    ]


def _load(tmp_path, *records):
    path = tmp_path / "rollout.jsonl"
    records = [("session_meta", {"id": "root", "cwd": "/project", "cli_version": "test"}), *records]
    events = [
        {"type": kind, "payload": payload, "ordinal": index,
         "timestamp": f"2026-10-26T12:00:{index:02d}Z"}
        for index, (kind, payload) in enumerate(records)
    ]
    path.write_text("\n".join(json.dumps(event) for event in events), encoding="utf-8")
    return tv.load(path)


def test_desktop_context_stays_in_workflow_without_starting_tasks(tmp_path):
    first = "Fix the failing test"
    second = "Review the release notes"
    environment = "<environment_context><cwd>/project</cwd></environment_context>"
    application = '<external_codex_apps_open_page>{"page_id":null}</external_codex_apps_open_page>'
    run = _load(
        tmp_path,
        _text("user", first, kinds=["user.text"], turn="first"),
        _receipt([{"type": "text", "text": first}], "first"),
        _text("assistant", "Fixed the test."),
        *_finished(20),
        _text("user", environment, kinds=["environments.environment_context"], turn="second"),
        _text("developer", "Context boundary"),
        _text("user", application, kinds=["additional_content.codex_apps_open_page"], turn="second"),
        _text("developer", "Context boundary"),
        _text("user", second, kinds=["user.text"], turn="second"),
        _receipt([{"type": "text", "text": second}], "second"),
        _text("assistant", "Reviewed the notes."),
        *_finished(35),
    )

    report = analyze_session_tasks(run)
    assert [task["prompt"] for task in report["tasks"]] == [first, second]
    assert [task["usage"]["tokens"] for task in report["tasks"]] == [20, 35]
    assert report["usage"]["tokens"] == 55
    context_steps = [step for step in run.steps if step["text_preview"] in (environment, application)]
    assert [step["text_preview"] for step in context_steps] == [environment, application]
    assert all(workflow_role(step) == "system" and step["parts"][0]["synthetic"] for step in context_steps)


@pytest.mark.parametrize("structured", [True, False])
def test_literal_context_text_can_be_submitted_twice(tmp_path, structured):
    text = "<environment_context><cwd>/example</cwd></environment_context>"
    records = []
    for turn in ("first", "second"):
        if structured:
            records.extend([
                _text("user", text, kinds=["user.text"], turn=turn),
                _receipt([{"type": "text", "text": text}], turn),
            ])
        else:
            records.extend([_text("user", text), ("event_msg", {"type": "task_complete"})])

    report = analyze_session_tasks(_load(tmp_path, *records))
    assert [task["prompt"] for task in report["tasks"]] == [text, text]
    assert len({task["prompt_step"] for task in report["tasks"]}) == 2


def test_attachment_only_submissions_retain_boundaries_without_copying_payloads(tmp_path):
    run = _load(
        tmp_path,
        _message("user", [
            {"type": "input_text", "text": "Desktop environment details"},
            {"type": "input_image", "image_url": "data:image/png;base64,example"},
        ], kinds=["environments.environment_context", "user.image"], turn="first"),
        _receipt([{"type": "image", "image_url": "data:image/png;base64,example"}], "first"),
        _message("user", [], kinds=[], turn="second"),
        _receipt([{"type": "local_image", "path": "/example/image.png"}], "second"),
        ("event_msg", {"type": "task_complete"}),
        _message("user", [{"type": "input_file", "file_data": "example"}]),
    )

    report = analyze_session_tasks(run)
    assert [task["prompt"] for task in report["tasks"]] == ["", "", ""]
    assert [workflow_role(step) for step in run.steps] == ["user", "user", "user"]
    assert [[part["type"] for part in step["parts"]] for step in run.steps] == [
        ["text", "image"], ["image"], ["file"],
    ]
    assert run.steps[0]["parts"][0]["synthetic"]
    assert "data:image" not in json.dumps(run.steps)
    assert "/example/image.png" not in json.dumps(run.steps)
    assert "file_data" not in json.dumps(run.steps)
