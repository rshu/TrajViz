"""Masked replay retains canonical observations and produces no original source envelope."""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from jsonschema import Draft202012Validator

import agent_trajviz as tv
from agent_trajviz._redact import PLACEHOLDER
from agent_trajviz.insight.native_evidence import field_evidence, get_field_evidence
from agent_trajviz.masked_replay import FORMAT, MAX_DEPTH, MAX_NODES, MAX_TEXT

_SECRET = "sk-" + "x" * 26
_SECRET_2 = "sk-" + "y" * 26
_SOURCE = "/custom area/session source.json"
_EPOCH = 1_760_000_001_000


def controlled():
    run = tv.Trajectory.from_steps([
        {"role": "user", "id": "native-user-1", "session_id": "native-main", "source_path": _SOURCE,
         "time_created_ms": _EPOCH, "cwd": "/root/A local directory", "parts": [
            {"type": "text", "text": f"Review parser with {_SECRET} from {_SOURCE}, /Users/local/debug.txt, /root/A local directory/log.txt."},
            {"type": "reasoning", "hidden": True, "text": "UNAVAILABLE HIDDEN BODY"},
            {"type": "image", "text": "UNAVAILABLE MEDIA", "data": "data:image/png;base64,AAA"},
         ]},
        {"role": "assistant", "id": "native-response-2", "session_id": "native-main",
         "time_created_ms": _EPOCH + 100, "time_completed_ms": _EPOCH + 900, "duration": 0.8,
         "tokens": {"total": 27, "input": 12, "output": 3, "cache_read": 12, "cache_write": 0},
         "parts": [{"type": "text", "text": "Visible explanation for native-user-1."}],
         "tool_calls": [{"tool_name": "shell", "tool_id": "native-tool-1", "status": "completed",
                         "input": {"command": f"example {_SECRET_2}", "api_key": "short credential",
                                   "arguments": [{_SECRET: "a value", "flag": True,
                                                  "authorization": ["opaque"], "path": "/custom area/secret"}],
                                   "source_ref": {"message_id": "unshared-private-id"}, "artifact_ref": "body"},
                         "output": f"Visible local result at /tmp/replay-input.txt data:image/png;base64,AAAB {_SECRET}",
                         "time_start": _EPOCH + 230, "time_end": _EPOCH + 620, "duration_ms": 390,
                         "metadata": {"field_evidence": {
                             "duration": {"status": "observed", "basis": "private-origin", "reason": "private-reason",
                                          "source_refs": [{"message_id": "native-response-2", "member_id": "file-member-private"}]},
                         }, "private_tool_data": "ignored"}},
                        {"tool_name": "read", "tool_id": "native-tool-2", "status": "completed",
                         "input": {"path": "/opt/example/input"}, "output": "UNAVAILABLE OUTPUT",
                         "metadata": {"output_available": False}}],
        },
        {"role": "assistant", "is_sub_agent": True, "session_id": "native-child", "parent_session_id": "native-main",
         "id": "native-child-response", "tokens": {"total": 0}, "time_created_ms": _EPOCH + 400,
         "parts": [{"type": "text", "text": "Visible child response."}]},
    ], format="opencode", source=_SOURCE, sha256="a" * 64, warnings=["Unshared raw warning"],
       tokens_estimated=False)
    run.raw.update({"provenance_path": _SOURCE, "request_capture": {"private": "NATIVE REQUEST CAPTURE"},
                    "wait_capture": {"private": "NATIVE WAIT CAPTURE"}, "_artifact_input_sources": ["PRIVATE ARTIFACT"],
                    "notes": ["PRIVATE NOTES"], "_review_notes": ["PRIVATE REVIEW NOTES"], "other": "RAW PRIVATE STATE"})
    return run


def test_masked_document_replays_with_exact_retained_counts_and_relative_clock(tmp_path):
    run = controlled()
    before = run.to_dict(include_raw=True)
    with patch.object(tv.Trajectory, "_bound_request_capture", side_effect=AssertionError("capture touched")), \
         patch.object(tv.Trajectory, "to_dict", side_effect=AssertionError("unmasked export built")), \
         patch.object(tv.Trajectory, "import_report", new_callable=lambda: property(lambda _: pytest.fail("report touched"))):
        plan = tv.prepare_masked_replay(run)
    assert run.to_dict(include_raw=True) == before
    path = tmp_path / "snapshot.json"
    path.write_bytes(plan.to_json_bytes())
    payload = json.loads(path.read_bytes())
    payload_text = plan.to_json_bytes().decode()
    for sensitive in (_SECRET, _SECRET_2, _SOURCE, "native-user-1", "native-response-2", "native-main", "native-child",
                      "native-tool-1", "/Users/local/debug.txt", "/tmp/replay-input.txt", "A local directory", "short credential", "opaque",
                      "AAAB", "HIDDEN BODY", "UNAVAILABLE MEDIA", "UNAVAILABLE OUTPUT", "unshared-private-id",
                      "private-origin", "private-reason", "file-member-private", "Unshared raw warning", "RAW PRIVATE STATE",
                      "NATIVE REQUEST CAPTURE", "NATIVE WAIT CAPTURE", "PRIVATE ARTIFACT", "PRIVATE NOTES",
                      "PRIVATE REVIEW NOTES", str(_EPOCH), "a" * 64):
        assert sensitive not in payload_text
    assert set(payload) == {"format", "format_label", "schema_version", "sha256", "source", "steps",
                            "tokens_estimated", "type", "warnings"}
    assert payload["format"] == FORMAT and payload["source"] is payload["sha256"] is None
    assert plan.step_count == 3 and plan.replacements >= 8 and plan.omitted_fields >= 4
    restored = tv.load(path)
    assert restored.format_label == "Masked replay" and restored.source is restored.sha256 is None
    assert [row["role"] for row in restored.steps] == ["user", "assistant", "assistant"]
    assert [row["index"] for row in restored.steps] == [0, 1, 2]
    assert [row["time_created_ms"] for row in restored.steps] == [1, 101, 401]
    assistant = restored.steps[1]
    assert assistant["tokens"] == run.steps[1]["tokens"]
    assert assistant["time_completed_ms"] == 901 and assistant["duration"] == 0.8
    assert restored.metrics["tokens"]["total"] == run.metrics["tokens"]["total"] == 27
    shell, read = assistant["tool_calls"]
    assert shell["time_start"] == 231 and shell["time_end"] == 621 and shell["duration_ms"] == 390
    assert shell["input"]["api_key"] == PLACEHOLDER and shell["input"]["arguments"] == [
        {PLACEHOLDER: "a value", "flag": True, "authorization": PLACEHOLDER}
    ]
    assert assistant["parts"][0]["text"] == "Visible explanation for [REDACTED ID]."
    assert get_field_evidence(assistant, "text")["status"] == "partial"
    assert get_field_evidence(read, "tool_outputs", tool=True)["status"] == "unavailable"
    assert get_field_evidence(assistant, "tokens.total")["source_refs"] == []
    assert get_field_evidence(restored.steps[0], "tokens.total")["status"] == "unavailable"
    assert get_field_evidence(restored.steps[2], "tokens.total")["status"] == "observed"
    assert restored.steps[2]["session_id"] != assistant["session_id"]
    assert restored.request_capture is None and restored.wait_capture is None
    reopened = tv.Trajectory.from_dict(restored.to_dict())
    assert reopened.steps == restored.steps and reopened.format == FORMAT


def test_recorded_and_copied_atif_rows_keep_usage_populations_without_native_identity():
    run = controlled()
    duplicate = dict(run.steps[1], _atif={"is_copied_context": True, "document_pointer": "private-position",
                                          "llm_call_count": 0}, id="copied-source-1")
    run.steps.insert(2, duplicate)
    payload = json.loads(tv.prepare_masked_replay(run).to_json_bytes())
    copied = payload["steps"][2]
    assert copied["parts"] == [] and all(not call["output"] for call in copied["tool_calls"])
    assert copied["_atif"] == {"llm_call_count": 0, "is_copied_context": True}
    assert "private-position" not in json.dumps(payload)
    reopened = tv.Trajectory.from_dict(payload)
    assert reopened.view("session_tasks").data["usage"]["tokens"] == run.view("session_tasks").data["usage"]["tokens"]


def test_masks_nested_private_content_and_source_values_across_steps():
    locator = "/fixture home/known workspace"
    identity = "source.sample:owner"
    run = tv.Trajectory.from_steps([
        {"role": "user", "cwd": locator, "session_id": identity,
         "parts": [{"type": "text", "text": "Visible legacy prompt"}]},
        {"role": "assistant", "parts": [
            {"type": "text", "text": f"Visible summary from {locator}/src for ref:{identity}."},
        ], "tool_calls": [
            {"tool_name": "probe", "status": "completed",
             "input": {"x-api-key": "CREDENTIAL_ALIAS_CANARY", "mail.password": "PASSWORD_CANARY",
                       "timestamp_ms": _EPOCH, "max_tokens": 42,
                       "results": [{"visibility": "hidden", "text": "WITHHELD_NESTED_CANARY"},
                                   {"type": "input_image", "data": "INLINE_IMAGE_CANARY"},
                                   {"mimeType": "audio/wav", "data": "INLINE_AUDIO_CANARY"},
                                   {"text": "Visible result"}]},
             "output": "https://fixture.invalid/?view=plain&sig=SIGNED_URL_CANARY:PRIVATE_SUFFIX"
                       "&%74oken=ENCODED_NAME_CANARY&mode=brief"},
            {"tool_name": "fetch", "status": "completed",
             "output": {"metadata": {"visibility": "hidden"}, "text": "WITHHELD_TOOL_CANARY"}},
        ]},
        {"role": "assistant",
         "field_evidence": {"text": field_evidence("unavailable", basis="recording_visibility", reason="redacted")},
         "parts": [{"type": "text", "text": "REDACTED_EVIDENCE_CANARY"}]},
    ])
    del run.steps[0]["field_evidence"]  # Older portable snapshots can lack source-presence annotations.
    content = tv.prepare_masked_replay(run).to_json_bytes().decode()
    for sentinel in (locator, identity, str(_EPOCH), "CREDENTIAL_ALIAS_CANARY", "PASSWORD_CANARY",
                     "WITHHELD_NESTED_CANARY", "INLINE_IMAGE_CANARY", "INLINE_AUDIO_CANARY",
                     "WITHHELD_TOOL_CANARY", "SIGNED_URL_CANARY", "PRIVATE_SUFFIX", "ENCODED_NAME_CANARY",
                     "REDACTED_EVIDENCE_CANARY"):
        assert sentinel not in content
    legacy, assistant, withheld = tv.Trajectory.from_dict(json.loads(content)).steps
    assert legacy["parts"][0]["text"] == "Visible legacy prompt"
    assert assistant["parts"][0]["text"] == "Visible summary from [REDACTED PATH]/src for ref:[REDACTED ID]."
    probe, fetch = assistant["tool_calls"]
    assert probe["input"] == {"x-api-key": PLACEHOLDER, "mail.password": PLACEHOLDER, "max_tokens": 42,
                              "results": [None, None, None, {"text": "Visible result"}]}
    assert probe["output"] == f"https://fixture.invalid/?view=plain&sig={PLACEHOLDER}&%74oken={PLACEHOLDER}&mode=brief"
    assert get_field_evidence(fetch, "tool_outputs", tool=True)["status"] == "unavailable"
    assert withheld["parts"] == [] and get_field_evidence(withheld, "text")["status"] == "unavailable"


@pytest.mark.parametrize(("bad", "code"), [
    ({_SECRET: 1, _SECRET_2: 2}, "masked_key_collision"),
    ({_SECRET: 1, PLACEHOLDER: 2}, "masked_key_collision"),
    ({"payload": "x" * (MAX_TEXT + 1)}, "masked_replay_limit"),
    ({"payload": [False] * MAX_NODES}, "masked_replay_limit"),
    ({"payload": {"unknown": float("inf")}}, "invalid_masked_snapshot"),
    ({"payload": {"anything": "\ud800"}}, "invalid_masked_snapshot"),
    ({42: "unexpected"}, "invalid_masked_snapshot"),
])
def test_invalid_or_colliding_retained_tree_fails_atomically(bad, code):
    run = controlled()
    run.steps[1]["tool_calls"][0]["input"] = bad
    with pytest.raises(tv.MaskedReplayError) as err:
        tv.prepare_masked_replay(run)
    assert err.value.code == code
    assert _SECRET not in str(err.value)


def test_depth_limit_and_omitted_attachment_are_bounded():
    run = controlled()
    too_deep = {"leaf": True}
    for _ in range(MAX_DEPTH + 1):
        too_deep = {"next": too_deep}
    tool = run.steps[1]["tool_calls"][0]
    tool["input"] = {"attachment": too_deep, "remember": False}
    prepared = tv.prepare_masked_replay(run)
    assert json.loads(prepared.to_json_bytes())["steps"][1]["tool_calls"][0]["input"] == {"remember": False}
    tool["input"] = {"unclassified": too_deep}
    with pytest.raises(tv.MaskedReplayError, match="could not be prepared") as err:
        tv.prepare_masked_replay(run)
    assert err.value.code == "masked_replay_limit"


def test_builds_from_normalized_run_without_accessing_attached_capture_attributes():
    run = controlled()
    object.__setattr__(run, "_wait_capture", SimpleNamespace(to_dict=lambda: pytest.fail("wait capture touched")))
    object.__setattr__(run, "_request_capture", SimpleNamespace(to_dict=lambda: pytest.fail("request capture touched")))
    object.__setattr__(run, "_artifact_input_sources", (str(Path("/unreadable/private")),))
    assert tv.prepare_masked_replay(run).step_count == 3


def test_masked_canonical_snapshot_satisfies_closed_trajectory_view_contracts():
    from test_view_schemas import _strict

    run = tv.Trajectory.from_dict(json.loads(tv.prepare_masked_replay(controlled()).to_json_bytes()))
    for key, view in run.views().items():
        Draft202012Validator(_strict(tv.view_schema(key))).validate(view.to_dict())
