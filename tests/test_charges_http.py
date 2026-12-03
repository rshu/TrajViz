"""Serve exact charge evidence and separate pricing assumptions to two clients."""
from __future__ import annotations

import json

import gradio as gr
from gradio_client import Client, handle_file

import agent_trajviz as tv
from test_tasks_workflow_http import _call, _key, _load
from test_tasks_workflow_http import tasks_dashboard as tasks_dashboard


def _call_charges(app, client, action, *values, group="task"):
    name = "charges_" + action
    fn = next(fn for fn in app.fns.values() if fn.api_name == name)
    returned = client.predict(group, *values, api_name="/" + name)
    outputs = [component for component in fn.outputs if not component.skip_api]
    visible = {_key(component, i): value for i, (component, value) in enumerate(zip(outputs, returned, strict=True))}
    states = [app.state_holder[client.session_hash][component._id] for component in fn.inputs if isinstance(component, gr.State)]
    return visible, states


def _source(path, marker, count):
    messages = [{"info": {"role": "user", "id": "user", "sessionID": "saved"},
                 "parts": [{"type": "text", "text": "Read the saved data."}]}]
    messages.extend({
        "info": {"role": "assistant", "id": f"answer-{index}", "sessionID": "saved", "modelID": "runner",
                 "providerID": "local", "cost": 0, "time": {"created": 1_700_000_000_000 + index},
                 "tokens": {"input": 100, "output": 20, "reasoning": 0, "cache": {"read": 0, "write": 0}}},
        "parts": [{"type": "text", "text": f"{marker}-{index}"}],
    } for index in range(1, count))
    path.write_text(json.dumps({"info": {"id": "saved"}, "messages": messages}), encoding="utf-8")
    return path


def _conversation(path):
    """Model responses separated by user turns, as in a recorded conversation."""
    messages = []
    for position, role in enumerate(("user", "assistant", "assistant", "user", "assistant", "user", "assistant")):
        info = {"role": role, "id": f"{role}-{position}", "sessionID": "turns"}
        if role == "assistant":
            info.update(modelID="runner", providerID="local", cost=0, time={"created": 1_700_000_000_000 + position},
                        tokens={"input": 100, "output": 20, "reasoning": 0, "cache": {"read": 0, "write": 0}})
        messages.append({"info": info, "parts": [{"type": "text", "text": f"TURN-{position}"}]})
    path.write_text(json.dumps({"info": {"id": "turns"}, "messages": messages}), encoding="utf-8")
    return path


def _terms(path, pricing_id, currency, input_rate, output_rate):
    payload = {"schema_version": 1, "pricing_id": pricing_id, "pricing_version": "v1", "currency": currency,
               "rules": [{"rule_id": "native", "provider_id": "local", "model_id": "runner",
                          "metering": {"input": "uniform", "output": "uniform"},
                          "rates_per_million": {"input": input_rate, "output": output_rate}},
                         {"rule_id": "scenario", "provider_id": "scenario", "model_id": "runner",
                          "metering": {"input": "uniform", "output": "uniform"},
                          "rates_per_million": {"input": "1", "output": "1"}}]}
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_served_charges_apply_reopen_page_and_reset(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    original = _source(tmp_path / "long.json", "FIRST", 106)
    other = _source(tmp_path / "short.json", "SECOND", 5)
    terms_a = _terms(tmp_path / "a.json", "alpha-terms", "USD", "2", "3")
    terms_b = _terms(tmp_path / "b.json", "beta-terms", "EUR", "7", "11")
    first, second = (Client(app.local_url, verbose=False) for _ in range(2))
    baseline = _load(app, first, original)
    assert "<table" not in baseline["charges-result"]
    _load(app, second, other)

    inspected, (run, _, state) = _call_charges(app, first, "inspect")
    assert state["active"] is None
    assert "Recorded" in inspected["charges-result"]
    assert run.view("charges").data["modeled"]["complete_amount"] is None
    for client, terms, name in ((first, terms_a, "alpha-terms"), (second, terms_b, "beta-terms")):
        preview, (_, _, state) = _call_charges(app, client, "load", handle_file(str(terms)))
        assert state["active"] is None
        assert name in preview["charges-pricing-preview"]
        assert "Apply to calculate" in preview["charges-pricing-status"]

    _selected, (_, _, state) = _call_charges(app, first, "add", "scenario", "104–105", False)
    assert state["selections"][0]["positions"] == [104, 105]
    duplicate, (_, _, rejected) = _call_charges(app, first, "add", "native", "104", False)
    assert "already assigned" in duplicate["charges-pricing-status"]
    assert rejected["selections"] == state["selections"]

    applied, (run, _, state) = _call_charges(app, first, "apply")
    assert "Pricing applied." in applied["charges-pricing-status"]
    receipt = tv.PricingReceipt.from_dict(state["active"])
    expected = run.view("charges", receipt=receipt).data
    assert expected["modeled"]["complete_amount"] == "0.02702"
    assert expected["recorded"]["known_subtotals"] == []
    assert expected["recorded"]["status"] == "partial"
    assert expected["recorded"]["coverage"]["rows_with_recorded_amount"] == 105
    assert expected["recorded"]["coverage"]["rows_missing_recorded_amount"] == 0
    assert "No recorded subtotal" in applied["charges-result"]
    assert expected["modeled"]["coverage"]["explicit_binding_rows"] == 2
    assert expected["modeled"]["coverage"]["automatic_match_rows"] == 103
    applied_other, (other_run, _, other_state) = _call_charges(app, second, "apply")
    assert "beta-terms" in applied_other["charges-result"] and "alpha-terms" not in applied_other["charges-result"]
    assert other_run.view("charges", receipt=other_state["active"]).data["modeled"]["complete_amount"] == "0.00368"
    assert state["active"]["terms"]["currency"] == "USD"

    _call_charges(app, first, "grouped", group="operation")
    last, (_, navigation, paging) = _call_charges(app, first, "following", group="operation")
    assert paging["offset"] == 100
    assert 'href="#tv-position-105"' in last["charges-result"]
    assert 'data-charges-epoch="' + navigation["epoch"] + '"' in last["charges-result"]
    jump = {"epoch": navigation["epoch"], "kind": "position", "value": 105, "request_id": 1}
    selected = _call(app, first, "navigate", {"wf-navigation-request": json.dumps(jump)})
    assert "FIRST-105" in selected["wf-detail-panel"]

    receipt_path = tmp_path / "receipt.json"
    receipt_path.write_text(receipt.to_json(), encoding="utf-8")
    _cleared, (_, _, cleared) = _call_charges(app, first, "clear")
    assert cleared["active"] is None and cleared["terms"] is None
    _preview, (_, _, preview_state) = _call_charges(app, first, "load", handle_file(str(receipt_path)))
    assert preview_state["selections"] == state["selections"]
    _, (run, _, reopened) = _call_charges(app, first, "apply")
    assert run.view("charges", receipt=reopened["active"]).data == expected
    reset = _load(app, first, other)
    assert "<table" not in reset["charges-result"]
    stale, (_, _, stale_state) = _call_charges(app, first, "load", handle_file(str(receipt_path)))
    assert "Pricing terms could not be loaded." in stale["charges-pricing-status"]
    assert stale_state["active"] is None and stale_state["terms"] is None
    _, (_, _, unchanged) = _call_charges(app, second, "inspect")
    assert unchanged["active"] == other_state["active"]


def test_served_ranges_cross_user_turns_and_bind_the_responses_inside(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _conversation(tmp_path / "turns.json"))
    terms = _terms(tmp_path / "terms.json", "turn-terms", "USD", "2", "3")
    _call_charges(app, client, "load", handle_file(str(terms)))

    _added, (run, _, state) = _call_charges(app, client, "add", "scenario", "0–6", False)
    assert sorted(run._charges_index.eligible_positions) == [1, 2, 4, 6]
    assert state["selections"] == [{"rule_id": "scenario", "positions": [1, 2, 4, 6], "allow_outside_period": False}]
    turns, (_, _, unchanged) = _call_charges(app, client, "add", "native", "3, 5", False)
    assert "invalid or already assigned" in turns["charges-pricing-status"]
    assert unchanged["selections"] == state["selections"]

    applied, (run, _, state) = _call_charges(app, client, "apply")
    assert "Pricing applied." in applied["charges-pricing-status"]
    coverage = run.view("charges", receipt=state["active"]).data["modeled"]["coverage"]
    assert coverage["explicit_binding_rows"] == 4 and coverage["automatic_match_rows"] == 0
