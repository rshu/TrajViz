"""Prompt-only attachment state and client-recorded parameter presentation."""
from __future__ import annotations

import copy
import asyncio
from html.parser import HTMLParser
import json
import re
from types import SimpleNamespace

import gradio as gr
import pytest
import httpx
from gradio_client import Client

from agent_trajviz.i18n import catalog, translate
from agent_trajviz.i18n.catalog_request_capture import ZH_CN
from agent_trajviz.insight.ui import prompt_capture, prompt_tab
from agent_trajviz.insight.ui.shared import record_latest_run
from test_prompt_browser_regressions import (
    _decode_prompt_output, _function, _load_http, served_prompt_app as served_prompt_app,
)


def prompt_data(captured=False):
    identity = "captured-1" if captured else "native-1"
    detail = {"id": identity, "scope": "recorded_request" if captured else "trajectory_estimate",
        "evidence": "captured" if captured else "estimated", "model": "recorded-model", "step_index": 7,
        "step_position": 2, "session_id": "controlled", "agent_id": "", "system": [], "tools": [],
        "messages": [{"role": "user", "content": "Original Settings 文本"}], "components": [],
        "token_estimate": {"total": 3}, "limitations": [], "missing_references": [], "changes": {"available": False}}
    if captured:
        detail.update(capture_basis="recorded_client_json", capture_id="local-capture", native_request_id="request-1",
            known_fields=["messages", "parameters"], omitted_fields=["system", "tools"],
            parameters={"temperature": 0, "max_output_tokens": None, "instruction": "Settings 文本"},
            evidence_quality={"content_complete": False, "provider_request_verified": False})
        detail["sources"] = [{"capture_id": "local-capture", "capture_sha256": "a" * 64,
                              "request_id": identity, "step_position": 2}]
    return {"available": True, "requests": [copy.deepcopy(detail)], "selected_request": detail, "evolution": [], "limitations": []}


class Run:
    def __init__(self, capture=None):
        self.steps = [{"index": 0}, {"index": 7}, {"index": 7}]
        self.capture = copy.deepcopy(capture)
        self.calls = []
    @property
    def request_capture(self):
        return copy.deepcopy(self.capture)
    def with_request_capture(self, value):
        return Run(value)
    def _bound_request_capture(self):
        # These callback fixtures mock the attachment metadata only.
        return None
    def view(self, name, **kwargs):
        if name == "context_lifetime":
            return SimpleNamespace(data={"available": False})
        assert name == "prompt_construction"
        self.calls.append(kwargs)
        source = kwargs.get("evidence_source", "auto")
        captured = self.capture is not None and source != "trajectory"
        data = prompt_data(captured)
        if kwargs.get("request_id") not in {None, data["selected_request"]["id"]}:
            raise ValueError("Unknown prompt request id: stale")
        return SimpleNamespace(data=data)


def callbacks(run):
    with gr.Blocks() as app:
        state = gr.State(run)
        language = gr.State("en")
        refs = prompt_tab.layout()
        load = gr.Button("Load controlled trajectory").click(fn=lambda: run, outputs=state)
        prompt_tab.bind(refs, SimpleNamespace(state_run=state), [load], language=language)
    return {item.fn.__name__: item.fn for item in app.fns.values() if item.fn is not None}, refs


class Tags(HTMLParser):
    def __init__(self):
        super().__init__()
        self.items = []
    def handle_starttag(self, tag, attrs):
        self.items.append((tag, dict(attrs)))


def test_captured_summary_has_known_fields_partial_status_and_literal_parameters():
    run = Run({"capture_id": "local"})
    body = prompt_tab.outputs(run)[2]
    assert "Recorded client JSON" in body and "Provider processing is not recorded." in body
    assert "Known request fields" in body and "Omitted request fields" in body
    assert "Partial client capture" in body and "—" in body
    assert "temperature" in body and "max_output_tokens" in body and "null" in body
    assert "Settings 文本" in body and "#tv-position-2" in body and "#tv-step-7" not in body
    assert prompt_tab.outputs(run, evidence_source="trajectory")[-1]["id"] == "native-1"


def test_parameter_changes_keep_known_zero_null_false_and_missing_distinct():
    detail = prompt_data(True)["selected_request"]
    detail["changes"] = {"available": True, "parameter_changes": [
        {"name": "temperature", "before_known": True, "before": 0.2, "after_known": True, "after": 0},
        {"name": "optional", "before_known": False, "after_known": True, "after": None},
        {"name": "flag", "before_known": True, "before": True, "after_known": True, "after": False}]}
    before = copy.deepcopy(detail)
    body = prompt_tab._changes(detail)
    assert "Request parameter changes" in body and "Absent from request" in body
    assert "0.2" in body and ">0</pre>" in body and "null" in body and "false" in body
    assert detail == before


def test_parameter_names_values_and_metadata_are_inert_and_bounded():
    attack = '<img src="https://example.invalid/pixel" onerror="steal()">'
    detail = prompt_data(True)["selected_request"]
    detail.update(capture_id=attack, parameters={"value": attack, "long": "x" * 500_000})
    detail["changes"] = {"parameter_changes": [{"name": attack, "before_known": True,
        "before": attack, "after_known": True, "after": {"long": "x" * 500_000}}] * 1000}
    body = prompt_capture.provenance_html(detail) + prompt_capture.parameter_changes_html(detail)
    parser = Tags()
    parser.feed(body)
    assert "&lt;img" in body and "Parameter preview shortened." in body and "x" * 1000 not in body
    assert not any(tag in {"img", "script", "iframe", "object"} for tag, _attrs in parser.items)
    assert not any(any(key.lower().startswith("on") for key in attrs) for _tag, attrs in parser.items)
    assert len(body) < 200_000 and len(detail["changes"]["parameter_changes"]) == 1000


def test_local_attachment_source_switch_detach_and_failure_leave_shared_run_untouched(monkeypatch):
    run = Run()
    functions, _refs = callbacks(run)
    monkeypatch.setattr(prompt_capture, "read_upload", lambda _value, _request: {"capture_id": "local"})
    loaded = functions["on_prompt_load"](run, "en")
    attached = functions["capture_attach"](run, "opaque-upload", loaded[4], "en")
    assert attached[0] is None and attached[1]["interactive"] is True
    assert json.loads(attached[-1])["id"] == "captured-1" and attached[4]["shown"] is not run
    assert run.request_capture is None and "opaque-upload" not in str(attached[4])
    original = functions["capture_source"](run, attached[4], "trajectory", "en")
    assert json.loads(original[-1])["id"] == "native-1" and original[4]["has_capture"]
    captured = functions["capture_source"](run, original[4], "captured", "en")
    assert json.loads(captured[-1])["id"] == "captured-1"
    detached = functions["capture_detach"](run, captured[4], "en")
    assert json.loads(detached[-1])["id"] == "native-1" and detached[1]["interactive"] is False
    marker = "CONTROLLED_PRIVATE_UPLOAD_CANARY.json"
    def failed(_value, _request):
        raise OSError(marker)
    monkeypatch.setattr(prompt_capture, "read_upload", failed)
    failure = functions["capture_attach"](run, marker, attached[4], "en")
    assert json.loads(failure[-1])["id"] == "native-1" and failure[4]["has_capture"] is False
    assert "could not be attached" in failure[3] and marker not in failure[3]
    assert run.request_capture is None


def test_saved_capture_loads_automatically_but_clear_is_local():
    run = Run({"capture_id": "already-saved"})
    functions, _refs = callbacks(run)
    loaded = functions["on_prompt_load"](run, "en")
    assert json.loads(loaded[-1])["id"] == "captured-1" and loaded[1]["interactive"]
    assert "saved with the recording" in loaded[3]
    detached = functions["capture_detach"](run, loaded[4], "en")
    assert json.loads(detached[-1])["id"] == "native-1" and run.request_capture is not None
    replaced = functions["on_prompt_load"](run, "en")
    assert json.loads(replaced[-1])["id"] == "captured-1"


def test_failed_upload_keeps_the_saved_capture_of_a_loaded_export(monkeypatch):
    run = Run({"capture_id": "already-saved"})
    functions, _refs = callbacks(run)
    def failed(_value, _request):
        raise OSError("controlled unreadable upload")
    monkeypatch.setattr(prompt_capture, "read_upload", failed)
    loaded = functions["on_prompt_load"](run, "en")
    native = functions["capture_source"](run, loaded[4], "trajectory", "en")
    for state in (loaded[4], native[4]):
        failure = functions["capture_attach"](run, "another-capture.json", state, "en")
        assert json.loads(failure[-1])["id"] == "captured-1" and failure[4]["has_capture"] is True
        assert failure[1]["interactive"] is True and failure[2]["interactive"] is True
        assert failure[2]["value"] == "auto" and "could not be attached" in failure[3]
    assert run.request_capture == {"capture_id": "already-saved"}
    real = actual_run()
    saved = real.with_request_capture(capture_document(real))
    failure = functions["capture_attach"](saved, "another-capture.json", prompt_capture.initial_state(saved), "en")
    assert json.loads(failure[-1])["capture_basis"] == "recorded_client_json" and failure[4]["has_capture"] is True


def test_two_clients_language_and_replacement_do_not_share_local_capture(monkeypatch):
    run = Run()
    functions, _refs = callbacks(run)
    monkeypatch.setattr(prompt_capture, "read_upload", lambda _value, _request: {"capture_id": "local"})
    first = functions["capture_attach"](run, "upload", prompt_capture.initial_state(run), "en")
    second = functions["on_prompt_load"](run, "en")
    assert json.loads(first[-1])["id"] == "captured-1" and json.loads(second[-1])["id"] == "native-1"
    chinese = functions["on_prompt_select"](run, "captured-1", first[4], "auto", "zh-CN")
    assert json.loads(chinese[-1])["id"] == "captured-1" and chinese[2]["choices"][1][0] == "客户端请求记录"
    assert json.loads(chinese[-1])["messages"][0]["content"] == "Original Settings 文本"
    replacement = Run()
    replaced = functions["on_prompt_select"](replacement, "captured-1", first[4], "auto", "en")
    assert json.loads(replaced[-1])["id"] == "native-1" and replaced[4]["base"] is replacement
    cleared = functions["on_prompt_load"](None, "en")
    assert cleared[-1] is None and cleared[4]["shown"] is None and not cleared[4]["has_capture"]


def test_slow_old_attachment_cannot_publish_after_replacement(monkeypatch):
    run, replacement = Run(), Run()
    functions, _refs = callbacks(run)
    session = "controlled-request-capture-race"
    request = SimpleNamespace(session_hash=session)
    record_latest_run(session, run)
    def replaced_during_read(_value, _request):
        record_latest_run(session, replacement)
        return {"capture_id": "old"}
    monkeypatch.setattr(prompt_capture, "read_upload", replaced_during_read)
    try:
        values = functions["capture_attach"](run, "old-upload", prompt_capture.initial_state(run), "en", request=request)
        assert len(values) == 11 and all(value == gr.skip() for value in values)
    finally:
        record_latest_run(session, None)


def test_explicit_capture_source_without_attachment_keeps_fallback():
    run = Run()
    functions, _refs = callbacks(run)
    values = functions["capture_source"](run, prompt_capture.initial_state(run), "captured", "en")
    assert json.loads(values[-1])["id"] == "native-1" and "Attach a request capture" in values[3]


def test_upload_scope_refuses_arbitrary_server_file_before_read(monkeypatch, tmp_path):
    from agent_trajviz.insight import request_capture
    def no_read(_value):
        raise AssertionError("must not read outside Gradio upload scope")
    monkeypatch.setattr(request_capture, "read_request_capture_file", no_read, raising=False)
    with pytest.raises(request_capture.RequestCaptureError):
        prompt_capture.read_upload(tmp_path / "not-uploaded.json", SimpleNamespace(session_hash="controlled-client"))


def test_localized_client_prose_keeps_recorded_parameter_content_literal():
    assert translate("Recorded client JSON", "zh-CN") == "已记录的客户端 JSON"
    assert translate("Request parameter changes", "zh-CN") == "请求参数变化"
    body = prompt_capture.provenance_html(prompt_data(True)["selected_request"])
    parser = Tags()
    parser.feed(body)
    translations = catalog()
    for _tag, attributes in parser.items:
        key = attributes.get("data-tv-i18n")
        assert key is None or key in translations, key
        assert key != "temperature" and key != "Settings 文本"
    assert json.dumps(prompt_data(True), ensure_ascii=False)


def capture_document(run):
    return {"type": "trajviz-client-json-capture", "schema_version": 1, "profile": "trajviz_client_json_v1",
        "capture_id": "controlled-ui-client", "source": {"snapshot_sha256": run.request_capture_snapshot_sha256,
            "step_count": len(run.steps)}, "requests": [
            {"request_id": "first", "canonical_position": 1, "body": {"system": "Recorded rule", "tools": [],
                "messages": [{"id": "user-1", "role": "user", "content": "Original Settings 文本"}],
                "parameters": {"temperature": 0.2, "seed": 0}}},
            {"request_id": "second", "canonical_position": 2, "previous_request_id": "first", "body": {
                "system": "Recorded rule", "tools": [], "messages": [{"id": "user-1", "role": "user", "content": "Original Settings 文本"}],
                "parameters": {"temperature": 0, "optional": None}}}]}


def actual_run():
    import agent_trajviz as tv
    return tv.Trajectory.from_steps([{"role": "user", "index": 0},
        {"role": "assistant", "index": 7}, {"role": "assistant", "index": 7}])


def test_actual_capture_parameters_plot_lane_and_missing_fields_render_correctly():
    run = actual_run()
    shown = run.with_request_capture(capture_document(run))
    selector, chart, summary, _components, changes, detail = prompt_tab.outputs(shown)
    assert selector["value"] == "second" and detail["capture_basis"] == "recorded_client_json"
    assert "controlled-ui-client" in summary and "Request ID" in summary
    assert "Request parameter changes" in changes and "Absent from request" in changes
    figure = chart["value"]
    assert any(trace.name == "Parameters" for trace in figure.data)
    assert "Request parameters changed" in str(figure.data)
    assert "#tv-position-2" in summary and "#tv-step-7" not in summary
    assert prompt_tab.outputs(shown, evidence_source="trajectory")[-1]["evidence"] == "estimated"
    document = capture_document(run)
    document["requests"][1]["body"].pop("parameters")
    missing = prompt_tab.outputs(run.with_request_capture(document))
    assert "Recorded request parameters" not in missing[2]
    assert "Request parameter changes" not in missing[4]


def test_capture_change_reasons_are_localized():
    run = actual_run()
    document = capture_document(run)
    document["requests"][0]["body"] = {"system": "Recorded rule"}
    document["requests"][1]["body"] = {"messages": [{"id": "user-1", "role": "user", "content": "Original Settings 文本"}]}
    changes, detail = prompt_tab.outputs(run.with_request_capture(document))[4:]
    unavailable = "The saved requests have no fields recorded in both snapshots."
    assert detail["changes"]["available"] is False and detail["changes"]["reason"] == unavailable
    parser = Tags()
    parser.feed(changes)
    assert unavailable in {attributes.get("data-tv-i18n") for _tag, attributes in parser.items}
    compared = prompt_tab.outputs(run.with_request_capture(capture_document(run)))[-1]["changes"]["reason"]
    assert compared == "Only fields recorded in both saved client requests are compared."
    translations = catalog()
    for reason in (unavailable, compared):
        assert reason in ZH_CN and translations[reason] == ZH_CN[reason] != reason, reason


def test_request_capture_labels_resolve_to_their_own_chinese():
    translations = catalog()
    # catalog() keeps the first entry for a key, so a label another panel already
    # owns would show that panel's wording here (for example "before intervention").
    assert {key: translations[key] for key in ZH_CN} == ZH_CN
    run = actual_run()
    detail = prompt_tab.outputs(run.with_request_capture(capture_document(run)))[-1]
    body = prompt_capture.provenance_html(detail) + prompt_capture.parameter_changes_html(detail)
    columns = re.findall(r"<th scope='col'><span data-tv-i18n=\"([^\"]+)\"", body)
    terms = re.findall(r"<dt><span data-tv-i18n=\"([^\"]+)\"", body)
    assert len(columns) == 3 and len(terms) >= 4
    for key in columns + terms:
        assert key in ZH_CN, key


def provenance_terms(body):
    """Map each provenance term's localization key to the keys rendered in its value."""
    terms = {}
    for term, value in re.findall(r"<dt>(.*?)</dt><dd>(.*?)</dd>", body):
        terms[re.search(r'data-tv-i18n="([^"]+)"', term).group(1)] = re.findall(r'data-tv-i18n="([^"]+)"', value)
    return terms


def test_complete_capture_reports_no_omitted_fields():
    run = actual_run()
    detail = prompt_tab.outputs(run.with_request_capture(capture_document(run)))[-1]
    assert detail["known_fields"] == ["system", "tools", "messages", "parameters"] and detail["omitted_fields"] == []
    terms = provenance_terms(prompt_capture.provenance_html(detail))
    assert terms["Omitted request fields"] == ["No fields omitted"]
    assert terms["Known request fields"] == ["Instructions", "Tool definitions", "Messages", "Request parameters"]
    assert catalog()["No fields omitted"] == ZH_CN["No fields omitted"] != "No fields omitted"
    # Without recorded field lists, neither list claims that nothing was omitted.
    unknown = {**detail, "known_fields": [], "omitted_fields": None}
    terms = provenance_terms(prompt_capture.provenance_html(unknown))
    assert terms["Known request fields"] == ["Not recorded"] and terms["Omitted request fields"] == ["Not recorded"]


def test_oversized_capture_says_it_is_too_large(monkeypatch, tmp_path):
    from agent_trajviz.insight import request_capture as capture_module

    run = actual_run()
    document = capture_document(run)
    path = tmp_path / "oversized-capture.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    monkeypatch.setattr(capture_module, "MAX_BYTES", 100)
    too_large = "Request capture is too large to attach."
    # The decoder's budget and the local reader's file cap report the same reason.
    with pytest.raises(capture_module.RequestCaptureError) as decoded:
        run.with_request_capture(document)
    with pytest.raises(capture_module.RequestCaptureError) as read:
        capture_module.read_request_capture_file(path)
    for error in (decoded.value, read.value):
        assert error.code == "size_limit" and prompt_capture.error_message(error) == too_large
    assert prompt_capture.error_message(capture_module.RequestCaptureError()) == "Request capture could not be attached."
    monkeypatch.setattr(prompt_capture, "read_upload", lambda _value, _request: document)
    functions, _refs = callbacks(run)
    failure = functions["capture_attach"](run, "upload", prompt_capture.initial_state(run), "en")
    assert too_large in failure[3] and failure[4]["has_capture"] is False
    assert catalog()[too_large] == ZH_CN[too_large] == "请求记录过大，无法附加。"


def _session_callback(app, client, name, *, file=None, source="auto", selection=None, language="en"):
    fn = _function(app, name)
    inputs = []
    for component in fn.inputs:
        if isinstance(component, gr.State):
            inputs.append(None)
        elif getattr(component, "elem_id", None) == "prompt-capture-upload":
            inputs.append(file)
        elif getattr(component, "elem_id", None) == "prompt-evidence-source":
            inputs.append(source)
        elif isinstance(component, gr.Radio):
            inputs.append(language)
        else:
            inputs.append(selection)
    response = asyncio.run(app.process_api(fn, inputs, state=app.state_holder[client.session_hash],
        request=gr.Request(session_hash=client.session_hash), session_hash=client.session_hash))["data"]
    return _decode_prompt_output([item.model_dump() if hasattr(item, "model_dump") else item for item in response])


def _upload_capture(client, path):
    with path.open("rb") as handle:
        response = httpx.post(client.upload_url, files=[("files", (path.name, handle))], timeout=30)
    response.raise_for_status()
    return {"path": response.json()[0], "orig_name": path.name, "meta": {"_type": "gradio.FileData"}}


def test_served_capture_attachment_modes_language_detach_and_client_isolation(served_prompt_app, tmp_path):
    app, _config = served_prompt_app
    run = actual_run()
    trajectory = tmp_path / "controlled-native.json"
    trajectory.write_text(json.dumps(run.to_dict(include_raw=False)))
    capture_path = tmp_path / "controlled-requests.json"
    capture_path.write_text(json.dumps(capture_document(run)))
    first, second = Client(app.local_url, verbose=False), Client(app.local_url, verbose=False)
    _load_http(app, first, trajectory)
    _load_http(app, second, trajectory)
    _session_callback(app, first, "on_prompt_load")
    _session_callback(app, second, "on_prompt_load")
    uploaded = _upload_capture(first, capture_path)
    attached = _session_callback(app, first, "capture_attach", file=uploaded)
    assert attached[0] is None and attached[-1]["id"] == "second"
    assert "Request capture attached." in attached[3] and "controlled-ui-client" in attached[7]
    assert "Context diagnostics" in attached[9] and "Recorded content lifetime" in attached[9]
    assert "#tv-position-1" in attached[9]
    native = _session_callback(app, first, "capture_source", source="trajectory")
    assert native[-1]["scope"] == "trajectory_estimate" and "Context diagnostics" not in native[9]
    captured = _session_callback(app, first, "capture_source", source="captured")
    chinese = _session_callback(app, first, "on_prompt_select", selection=captured[-1]["id"], source="captured", language="zh-CN")
    assert chinese[-1]["id"] == "second" and chinese[-1]["messages"][0]["content"] == "Original Settings 文本"
    assert chinese[2]["choices"][1][0] == "客户端请求记录"
    assert translate("Context diagnostics", "zh-CN") == "上下文诊断"
    isolated = _session_callback(app, second, "on_prompt_select")
    assert isolated[-1]["scope"] == "trajectory_estimate"
    detached = _session_callback(app, first, "capture_detach")
    assert detached[-1]["scope"] == "trajectory_estimate" and detached[1]["interactive"] is False
