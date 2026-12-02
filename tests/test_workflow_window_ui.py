"""Exact full-run Workflow navigation never depends on currently mounted cards."""

from __future__ import annotations

import copy
import html
import json
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import patch

import gradio as gr
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.presenters.workflow import build_workflow_page, bounded_display_step
from agent_trajviz.insight.ui import workflow_tab
from agent_trajviz.insight.ui.shared import SharedState, record_latest_run


def make_run(count=2105):
    return tv.Trajectory.from_steps([
        {"index": position, "role": "user" if position == 0 else "assistant",
         "parts": [{"type": "text", "text": f"Recorded content {position}"}],
         "tokens": {"total": 10}, "session_id": "main"}
        for position in range(count)
    ], format="opencode")


@pytest.fixture(scope="module")
def controls():
    with gr.Blocks() as app:
        shared = SharedState(*[gr.State(None) for _ in range(7)])
        refs = workflow_tab.layout()
        workflow_tab.bind(refs, shared)
    functions = {fn.api_name: fn.fn for fn in app.fns.values()}
    try:
        yield SimpleNamespace(app=app, shared=shared, refs=refs, navigate=functions["workflow_navigate"])
    finally:
        app.close()


def _load(run):
    return workflow_tab.pack_load(SimpleNamespace(run=run, steps=run._analysis.steps[:2000]))


def _intent(controls, run, state, *, kind="position", value=2104, seq=1, epoch=None, filters="Assistant,User,All", keyword="", session=None):
    message = json.dumps({"epoch": epoch or state["epoch"], "kind": kind, "value": value, "request_id": seq})
    return controls.navigate(run, state, filters, keyword, "", "Cards", message,
                             SimpleNamespace(session_hash=session))


def test_initial_pack_is_full_run_but_only_one_detail_and_one_window():
    run = make_run()
    from agent_trajviz.insight.presenters import workflow
    with patch.object(workflow, "format_step_detail", wraps=workflow.format_step_detail) as render:
        loaded = _load(run)
    assert render.call_count == 1
    assert loaded["workflow_html"].count('class="wf-card"') == 100
    assert loaded["toc_html"].count("class='toc-entry'") == 100
    assert "2105 recorded steps" in loaded["wf_count_html"]
    assert "data-b64" not in loaded["detail_store"] and len(loaded["detail_store"]) < 2500
    assert "Recorded content 1" in loaded["detail_html"]
    assert "Recorded content 2104" not in json.dumps(loaded, default=str)
    assert len(run.steps) == 2105


def test_exact_late_position_loads_its_actual_row(controls):
    run = make_run()
    initial = _load(run)
    result = _intent(controls, run, initial["navigation_state"])
    cards, count, toc, detail, response, state = result[:6]
    assert state["selected_position"] == 2104
    assert 'data-step-position="2104"' in cards and 'data-step-position="1"' not in cards
    assert cards.count('class="wf-card"') == 100
    assert "Recorded content 2104" in detail and "Recorded content 1</" not in detail
    assert "2105 recorded steps" in count and "data-wf-navigation" in response
    assert "2104" in toc and state["next_position"] is None
    assert state["previous_position"] == 2103


@pytest.mark.parametrize("bad", [True, 1.0, -1, 2105, "1", None])
def test_invalid_coordinates_keep_selection_and_explain_unavailable(controls, bad):
    run = make_run()
    initial = _load(run)
    result = _intent(controls, run, initial["navigation_state"], value=bad)
    assert result[5]["selected_position"] == 1
    assert result[5]["error"] is True
    assert "unavailable or ambiguous" in result[1]


def test_duplicate_workflow_indices_do_not_shadow_source_positions(controls):
    run = make_run(4)
    run.steps[1]["index"] = run.steps[2]["index"] = 55
    initial = _load(run)
    assert 'id="wf-card-position-1"' in initial["workflow_html"]
    assert 'id="wf-card-position-2"' in initial["workflow_html"]
    failed = _intent(controls, run, initial["navigation_state"], kind="index", value=55)
    assert failed[5]["error"] is True and failed[5]["selected_position"] == 1
    exact = _intent(controls, run, initial["navigation_state"], value=2)
    assert "Recorded content 2" in exact[3]
    assert exact[5]["location_kind"] == "position"
    assert exact[5]["location_value"] == 2


def test_filters_hide_exact_selection_without_substituting_another_row():
    run = make_run(205)
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="User,All", selected_position=204)
    assert page["navigation_state"]["selected_position"] == 204
    assert page["navigation_state"]["selected_hidden"] is True
    assert "Selected step is hidden" in page["detail_html"]
    assert "Recorded content 0" not in page["detail_html"]
    visible = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=204, center_selection=True)
    assert visible["navigation_state"]["selected_hidden"] is False
    assert 'data-step-position="204"' in visible["workflow_html"]
    assert "Recorded content 204" in visible["detail_html"]


def test_stale_epoch_sequence_or_replaced_run_cannot_change_display(controls):
    run = make_run(4)
    state = _load(run)["navigation_state"]
    for kwargs in ({"epoch": "old"}, {"seq": 0}):
        assert all(value == gr.skip() for value in _intent(controls, run, state, value=2, **kwargs))
    record_latest_run("controlled", make_run(2))
    assert all(value == gr.skip() for value in _intent(controls, run, state, value=2, session="controlled"))
    record_latest_run("controlled", None)
    # A replacement during rendering is rechecked before outputs are returned.
    record_latest_run("controlled", run)
    original = workflow_tab.build_workflow_page
    def replace_during_render(*args, **kwargs):
        page = original(*args, **kwargs)
        record_latest_run("controlled", None)
        return page
    with patch.object(workflow_tab, "build_workflow_page", side_effect=replace_during_render):
        result = _intent(controls, run, state, value=2, session="controlled")
    assert all(value == gr.skip() for value in result)


def test_clear_discards_detail_and_epoch_but_keeps_structured_empty_state():
    loaded = _load(make_run(4))
    cleared = workflow_tab.pack_load()
    assert loaded["navigation_state"]["epoch"] != cleared["navigation_state"]["epoch"]
    assert cleared["navigation_state"]["total_steps"] == 0
    assert cleared["navigation_state"]["selected_position"] is None
    assert "Recorded content" not in json.dumps(cleared, default=str)
    assert "data-wf-detail-placeholder" in cleared["detail_html"]


def test_display_bounds_escape_content_and_never_modify_source():
    run = make_run(4)
    step = run._analysis.steps[1]
    step["parts"] = [{"type": "text", "text": '<img src="https://example.invalid/pixel" onerror="steal()">' + "x" * 100_000}]
    original = copy.deepcopy(step)
    bounded, shortened = bounded_display_step(step)
    assert shortened and len(json.dumps(bounded)) < 40000
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=1)
    assert "Displayed content is shortened" in page["detail_html"]
    assert '<img src="https://example.invalid' not in page["detail_html"]
    assert step == original
    assert json.loads(html.unescape(page["navigation_response"].split("data-wf-navigation='", 1)[1].split("'", 1)[0]))["selected_position"] == 1


def test_window_keeps_offscreen_scoped_spawn_and_agent_context(tmp_path):
    from test_atif_workflow_spawn import _family
    run = _family(tmp_path)
    child = next(i for i, row in enumerate(run.steps) if row.get("_atif", {}).get("document_pointer") == "/subagent_trajectories/0")
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,Task,All", selected_position=child, offset=child, limit=1)
    assert f'data-step-position="{child}"' in page["workflow_html"]
    assert "spawned by #1" in page["workflow_html"]
    assert "spawned by #3" not in page["workflow_html"]


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes the shipped selection bridge")
def test_shipped_bridge_retains_initial_hash_then_rejects_stale_capture_and_late_history():
    source = workflow_tab.WORKFLOW_JS.split("/* Server-owned selection:", 1)[1]
    source = source[source.index("window.__wfPendingNavigation"):]
    script = r"""
const assert = require('node:assert/strict');
let current = {epoch:'empty',request_id:0,total_steps:0,selected_position:null,location_kind:'position',location_value:null};
let observer, activeTab='Workflow', restored=0, recorded=[], focused=[], dispatched=[], messages=[], activated=0;
const cards = [0,1,2104].map(position => ({dataset:{stepPosition:String(position)},
  classList:{toggle(){activated++;}},setAttribute(){},scrollIntoView(){}}));
const node = {get dataset(){return {wfNavigation:JSON.stringify(current)};}};
const root = {};
const window = {location:{hash:'#position-2104',pathname:'/proxy/app',search:'?capture=fixture'},
  __tvWorkflowRequest:7, tvActiveMainTab:()=>activeTab,
  tvSetGradioText:(selector,text)=>messages.push(JSON.parse(text)),
  tvRestoreWorkflowLocation:()=>restored++,
  tvRecordWorkflowLocation:(kind,value,opts)=>recorded.push({kind,value,opts}),
  tvFocusWorkflowCard:(card,opts)=>focused.push({position:card.dataset.stepPosition,opts})};
const document = {addEventListener(){},dispatchEvent:event=>dispatched.push(event),
  getElementById:id=>id==='wf-detail-store'?root:null,
  querySelector:selector=>selector.includes('data-wf-navigation')?node:selector.includes('data-step-position=')?
    cards.find(card=>selector.includes('"'+card.dataset.stepPosition+'"')):null,
  querySelectorAll:()=>cards};
const history = {state:{tvTab:'Workflow'},replaceState(state,unused,url){this.state=state;window.location.hash='';}};
class MutationObserver {constructor(callback){observer=callback;}observe(){}}
class CustomEvent {constructor(type,options){this.type=type;this.detail=options.detail;}}
function setTimeout(){}
""" + source + r"""
assert.equal(restored,0);assert.equal(window.location.hash,'#position-2104');
current={...current,epoch:'alpha',total_steps:2105,selected_position:1,location_kind:'index',location_value:1};observer();
assert.equal(restored,1);assert.equal(recorded.length,0);
assert.equal(window.tvNavigateWorkflow('position',2104,{generation:7}),true);
assert.equal(messages.at(-1).value,2104);assert.equal(messages.at(-1).epoch,'alpha');
current={...current,request_id:1,action:'navigate',selected_position:2104,location_value:2104};observer();
assert.equal(recorded.length,1);assert.equal(recorded[0].opts.epoch,'alpha');
assert.equal(focused[0].position,'2104');assert.equal(focused[0].opts.select,false);
window.tvNavigateWorkflow('position',0,{generation:7});window.__tvWorkflowRequest=8;activeTab='Overview';
current={...current,request_id:2,selected_position:0,location_value:0};observer();
assert.equal(recorded.length,1);assert.equal(focused.length,1);
activeTab='Workflow';current={...current,epoch:'beta',request_id:0,total_steps:4,selected_position:1,location_value:1,action:'load'};observer();
assert.equal(window.location.hash,'');assert.equal(restored,1);
assert.equal(window.__wfNavigation.epoch,'beta');
const beforeFilter=activated;current={...current,render_revision:1,action:'filter'};observer();
assert.ok(activated>beforeFilter);assert.equal(recorded.length,1);
current={...current,epoch:'alpha',request_id:3,selected_position:2104};observer();
assert.equal(window.__wfNavigation.epoch,'beta');
for(let i=0;i<100;i++) window.tvNavigateWorkflow('position',1);
assert.ok(Object.keys(window.__wfPendingNavigation).length<=33);
assert.equal(window.tvNavigateWorkflow('position',true),false);
assert.equal(window.tvNavigateWorkflow('index',1.2),false);
assert.equal(window.tvNavigateWorkflow('url',1),false);
"""
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_expanded_page_is_bounded_and_marks_shortened_content():
    run = make_run(4)
    run.steps[1]["parts"] = [{"type": "text", "text": "A" * 100_000}]
    page = build_workflow_page(run._analysis.steps, epoch="one", filter_csv="Assistant,User,All", selected_position=1, expanded=True)
    assert "Displayed content is shortened" in page["workflow_html"]
    assert "A" * 3000 not in page["workflow_html"]
    assert len(run.steps[1]["parts"][0]["text"]) == 100_000


@pytest.mark.parametrize("field", ["role", "tokens", "has_reasoning"])
def test_display_does_not_restore_unbounded_essential_source_containers(field):
    payload = make_run(2).to_dict()
    row = payload["steps"][1]
    if field == "role":
        row["role"] = "z" * 500_000
    elif field == "tokens":
        row["tokens"]["extension"] = "z" * 500_000
    else:
        row["has_reasoning"] = {"extension": "z" * 500_000}
    run = tv.Trajectory.from_dict(payload)
    projected, shortened = bounded_display_step(run._analysis.steps[1], budget=2_000)
    assert shortened and len(json.dumps(projected)) < 10_000
    detail = build_workflow_page(run._analysis.steps, epoch="bounded", filter_csv="Assistant,User,All", selected_position=1)["detail_html"]
    assert len(detail) < 100_000
    assert len(json.dumps(run.steps[1])) > 500_000


def test_large_body_cannot_drop_atif_availability_guards():
    run = make_run(2)
    row = run._analysis.steps[1]
    row["parts"] = [{"type": "text", "text": "x"} for _ in range(1000)]
    row["_atif"] = {"llm_call_count": 0, "is_copied_context": True}
    row["field_evidence"] = {"tokens.total": {"status": "unavailable", "basis": "not_recorded", "source_refs": []}}
    projected, shortened = bounded_display_step(row, budget=2_000)
    from agent_trajviz.insight.telemetry_quality import field_observed
    assert shortened and projected["_atif"]["llm_call_count"] == 0
    assert projected["_atif"]["is_copied_context"] is True
    assert field_observed(projected, "tokens.total") is False
