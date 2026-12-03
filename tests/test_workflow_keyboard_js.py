"""Execute shipped Workflow keyboard/focus code with a deterministic small DOM."""
from __future__ import annotations

import shutil
import subprocess
from unittest.mock import patch

import pytest

from agent_trajviz.insight.ui import workflow_tab


@pytest.fixture(scope="module")
def navigation_js():
    from agent_trajviz.insight import insight

    with patch.object(insight, "load_env_files"):
        app = insight.build_ui()
    try:
        scripts = [fn.js for fn in app.fns.values() if fn.js and "window.tvGotoWorkflowStep = function" in fn.js]
        assert len(scripts) == 1
        source = scripts[0]
        navigation = source[source.index("window.tvMainTabButtons = function") : source.index("/* Test contract")]
        links = source[source.index("if (!window.__tvStepLinkHandler)") : source.index("let timer = null")]
        return navigation + links
    finally:
        app.close()


_DOM = r"""
const assert = require('node:assert/strict');
const handlers = new Map();
const requests = [], scrolls = [], focuses = [], timers = [];
let observer, activeTab = 'Workflow', reduced = false;
let current = {epoch:'alpha',request_id:0,render_revision:0,total_steps:2105,
  selected_position:1,location_kind:'position',location_value:1,selected_hidden:false,
  previous_position:0,next_position:2104,action:'load'};
function dataKey(value) {return value.replace(/-([a-z])/g, (_,ch)=>ch.toUpperCase());}
function matches(element, selector) {
  return selector.split(',').some(value=>{
    value=value.trim().replace(/^:scope\s*>?\s*/, '');
    if (!value || value==='*') return true;
    if (value.includes(' ')) {
      const parts=value.split(/\s+/);let cursor=element;
      if (!matches(cursor,parts.pop())) return false;
      while(parts.length) {const part=parts.pop();cursor=cursor.parentElement;
        while(cursor&&!matches(cursor,part)) cursor=cursor.parentElement;
        if(!cursor) return false;}
      return true;
    }
    const nots=[...value.matchAll(/:not\(([^)]+)\)/g)];
    if(nots.some(match=>matches(element,match[1])))return false;
    value=value.replace(/:not\([^)]+\)/g,'');
    if(value.includes(':visible')&&!element.visible)return false;
    value=value.replace(/:visible|:enabled/g,'');
    const base=value.replace(/\[[^\]]*\]/g,'');
    const tag=/^[a-zA-Z][\w-]*/.exec(base);
    if(tag&&element.tagName.toLowerCase()!==tag[0].toLowerCase())return false;
    for(const id of base.matchAll(/#([\w-]+)/g))if(element.id!==id[1])return false;
    for(const cls of base.matchAll(/\.([\w-]+)/g))if(!element.classList.contains(cls[1]))return false;
    for(const attr of value.matchAll(/\[([\w-]+)(?:\s*(\^?=)\s*["']?([^\]"']+)["']?)?\]/g)){
      const actual=element.getAttribute(attr[1]);
      if(actual==null||(attr[2]==='='&&actual!==attr[3])||(attr[2]==='^='&&!actual.startsWith(attr[3])))return false;
    }
    return true;
  });
}
class Element {
  constructor(tag,{id='',classes='',dataset={}}={}) {
    this.tagName=tag.toUpperCase();this.id=id;this.dataset={...dataset};
    this.children=[];this.parentElement=null;this.attributes={};this.visible=true;
    this.disabled=false;this.isContentEditable=false;this.tabIndex=-1;this.scrollTop=0;this.textContent='';
    const values=new Set(classes.split(' ').filter(Boolean));
    this.classList={contains:value=>values.has(value),add:value=>values.add(value),
      remove:value=>values.delete(value),toggle(value,force){
        if(force===undefined)force=!values.has(value);if(force)values.add(value);else values.delete(value);return force;}};
  }
  append(...elements){elements.forEach(element=>{element.parentElement=this;this.children.push(element);});return this;}
  get isConnected(){return this===body||Boolean(this.parentElement?.isConnected);}
  get offsetParent(){return this.visible&&this.isConnected?this.parentElement:null;}
  getClientRects(){return this.visible&&this.isConnected?[{}]:[];}
  matches(selector){return matches(this,selector);}
  closest(selector){let cursor=this;while(cursor){if(matches(cursor,selector))return cursor;cursor=cursor.parentElement;}return null;}
  contains(other){return other===this||this.children.some(child=>child.contains(other));}
  querySelectorAll(selector){const result=[];function walk(node){node.children.forEach(child=>{if(matches(child,selector))result.push(child);walk(child);});}walk(this);return result;}
  querySelector(selector){return this.querySelectorAll(selector)[0]||null;}
  getAttribute(name){if(name==='id')return this.id||null;if(name==='tabindex')return String(this.tabIndex);
    if(name.startsWith('data-'))return this.dataset[dataKey(name.slice(5))]??null;
    return this.attributes[name]??null;}
  setAttribute(name,value){if(name==='tabindex')this.tabIndex=Number(value);
    else if(name.startsWith('data-'))this.dataset[dataKey(name.slice(5))]=String(value);
    else this.attributes[name]=String(value);}
  focus(options){document.activeElement=this;focuses.push({element:this,options});emit('focusin',this);}
  scrollIntoView(options){scrolls.push({element:this,options});}
  click(){emit('click',this,{detail:0});}
}
const body=new Element('body');
const mounted=new Element('div',{id:'wf-window'});
const toc=new Element('div',{id:'wf-toc-container'});
const detailPanel=new Element('div',{classes:'detail-panel'});
const detail=new Element('div',{id:'wf-detail-panel'});
const heading=new Element('h3',{id:'wf-selected-step-heading'});
const toolbar=new Element('button',{id:'wf-next-window'});
const elsewhere=new Element('input',{id:'other-editor'});
const store=new Element('div',{id:'wf-detail-store'});
const payload=new Element('span');
Object.defineProperty(payload,'dataset',{get(){return {wfNavigation:JSON.stringify(current)};}});
store.append(payload);detail.append(heading);detailPanel.append(detail);
body.append(toolbar,mounted,toc,detailPanel,elsewhere,store);
const document={body,activeElement:body,
  addEventListener(name,callback,capture=false){if(!handlers.has(name))handlers.set(name,[]);handlers.get(name).push({callback,capture});},
  dispatchEvent(event){return emit(event.type,event.target||body,event);},
  querySelectorAll:selector=>body.querySelectorAll(selector),
  querySelector:selector=>body.querySelector(selector),
  getElementById:id=>body.querySelector('#'+id)};
function emit(type,target,extra={}){
  const event={type,target,detail:0,defaultPrevented:false,altKey:false,ctrlKey:false,metaKey:false,shiftKey:false,
    preventDefault(){this.defaultPrevented=true;},stopPropagation(){},...extra};
  const callbacks=handlers.get(type)||[];
  callbacks.filter(row=>row.capture).concat(callbacks.filter(row=>!row.capture)).forEach(row=>row.callback(event));
  return event;
}
function key(target,value){const down=emit('keydown',target,{key:value});emit('keyup',target,{key:value});
  // Simulate only the browser's native button activation, never navigation.
  if(!down.defaultPrevented&&target.tagName==='BUTTON'&&(value==='Enter'||value===' '))emit('click',target,{detail:0});
  return down;}
const window={location:{hash:'',pathname:'/proxy/dashboard',search:'?fixture=keyboard'},
  __tvWorkflowRequest:7,addEventListener(){},setTimeout,
  matchMedia:query=>({matches:query.includes('prefers-reduced-motion')?reduced:false}),
  requestAnimationFrame:callback=>callback(),
  tvSetGradioText(selector,value){requests.push(JSON.parse(value));return true;}};
const history={state:{tvTab:'Workflow'},pushState(state,unused,url){this.state=state;window.location.hash=url.includes('#')?url.slice(url.indexOf('#')):'';},
  replaceState(state,unused,url){this.state=state;window.location.hash=url.includes('#')?url.slice(url.indexOf('#')):'';}};
class MutationObserver{constructor(callback){observer=callback;}observe(){}}
class CustomEvent{constructor(type,options){this.type=type;this.detail=options.detail;}}
function setTimeout(callback){timers.push(callback);return timers.length;}
function clearTimeout(){}
function mount(positions=[0,1,2104]){
  for(const root of [mounted,toc]){root.children.forEach(child=>child.parentElement=null);root.children=[];}
  for(const position of positions){
    const card=new Element('div',{id:'wf-card-position-'+position,classes:'wf-card',dataset:{stepPosition:String(position)}});
    const button=new Element('button',{classes:'wf-select-step wf-badge',dataset:{stepPosition:String(position)}});
    const tocButton=new Element('button',{classes:'toc-entry',dataset:{stepPosition:String(position)}});
    button.tabIndex=tocButton.tabIndex=position===current.selected_position?0:-1;
    const link=new Element('a',{classes:'source-link'});link.setAttribute('href','#source');
    card.append(button,link);mounted.append(card);toc.append(tocButton);
  }
}
function control(position,group='card'){return (group==='toc'?toc:mounted).querySelector(
  (group==='toc'?'.toc-entry':'.wf-select-step')+'[data-step-position="'+position+'"]');}
function receipt(position,overrides={}){
  const last=requests.at(-1);
  current={...current,request_id:last.request_id,action:'navigate',selected_position:position,location_value:position,...overrides};
  if(document.activeElement.closest('.wf-card,.toc-entry'))document.activeElement=body;
  mount();observer();
}
mount();
"""


_CASES = {
    "arrows_home_end_move_only_mounted_roving_controls": r"""
for(const group of ['card','toc']){
  control(1,group).focus();const before=requests.length;
  for(const [name,target] of [['ArrowDown',2104],['ArrowUp',1],['Home',0],['End',2104]]){
    const event=key(document.activeElement,name);assert.equal(event.defaultPrevented,true);
    assert.equal(document.activeElement,control(target,group));assert.equal(control(target,group).tabIndex,0);
    const buttons=(group==='toc'?toc:mounted).querySelectorAll(group==='toc'?'.toc-entry':'.wf-select-step');
    assert.equal(buttons.filter(button=>button.tabIndex===0).length,1);
  }
  assert.equal(requests.length,before);
  key(control(2104,group),'ArrowDown');assert.equal(document.activeElement,control(2104,group));
  key(control(0,group),'ArrowUp');assert.equal(document.activeElement,control(0,group));
}
""",
    "native_activation_selects_once_and_restores_matching_control": r"""
for(const group of ['card','toc'])for(const name of ['Enter',' ']){
  control(2104,group).focus();const before=requests.length;
  const event=key(control(2104,group),name);assert.equal(event.defaultPrevented,false);
  assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,2104);
  receipt(2104);assert.equal(document.activeElement,control(2104,group));
}
""",
    "links_editors_toolbar_and_modified_keys_are_not_intercepted": r"""
const link=mounted.children[1].querySelector('a');
const tool=new Element('button',{classes:'tool-toggle'});mounted.children[1].append(tool);
const editable=new Element('div');editable.isContentEditable=true;body.append(editable);
for(const target of [link,tool,elsewhere,editable,toolbar])for(const name of ['ArrowDown','ArrowUp','Home','End','j','k','Enter',' ']){
  target.focus();const before=requests.length;const event=key(target,name);
  assert.equal(event.defaultPrevented,false);assert.equal(requests.length,before);assert.equal(document.activeElement,target);
}
control(1).focus();
for(const modifier of ['altKey','ctrlKey','metaKey','shiftKey']){
  const event=emit('keydown',control(1),{key:'ArrowDown',[modifier]:true});
  assert.equal(event.defaultPrevented,false);assert.equal(document.activeElement,control(1));
}
""",
    "paging_and_pointer_receipts_do_not_steal_focus": r"""
toolbar.focus();window.tvNavigateWorkflow('position',2104);receipt(2104,{action:'page'});
assert.equal(document.activeElement,toolbar);
control(1).focus();emit('pointerdown',control(2104));emit('click',control(2104),{detail:1});
const before=focuses.length;receipt(2104);assert.equal(focuses.length,before);
""",
    "new_focus_or_pointer_intent_cancels_delayed_restoration": r"""
control(1).focus();key(control(1),'Enter');elsewhere.focus();receipt(1);
assert.equal(document.activeElement,elsewhere);
control(1).focus();key(control(1),'Enter');emit('pointerdown',toolbar);
const before=focuses.length;receipt(1);assert.equal(focuses.length,before);
""",
    "older_same_focus_request_cannot_restore_focus_ahead_of_newer_intent": r"""
control(1).focus();key(control(1),'j');const first=requests.at(-1);
key(control(1),'k');const second=requests.at(-1);
assert.equal(first.value,2104);assert.equal(second.value,0);
const before=focuses.length;
current={...current,request_id:first.request_id,action:'navigate',selected_position:2104,location_value:2104};
document.activeElement=body;mount();observer();
assert.equal(focuses.length,before);
receipt(0);assert.equal(document.activeElement,control(0));
""",
    "stale_replaced_and_tab_departure_receipts_do_not_steal_focus": r"""
control(2104).focus();key(control(2104),'Enter');
activeTab='Overview';const before=focuses.length;receipt(2104);assert.equal(focuses.length,before);
activeTab='Workflow';control(1).focus();
window.tvNavigateWorkflow('position',1,{...window.tvWorkflowFocusIntent('card'),generation:window.__tvWorkflowRequest});
window.__tvWorkflowRequest++;
const generationBefore=focuses.length;receipt(1);assert.equal(focuses.length,generationBefore);
control(1).focus();key(control(1),'Enter');const replacedBefore=focuses.length;
current={...current,epoch:'beta',request_id:0,render_revision:0,action:'load'};mount();observer();
assert.equal(focuses.length,replacedBefore);
current={...current,epoch:'alpha',request_id:100};observer();
assert.equal(window.__wfNavigation.epoch,'beta');assert.equal(focuses.length,replacedBefore);
""",
    "explicit_keyboard_detail_intent_focuses_heading": r"""
toolbar.focus();const options=window.tvWorkflowFocusIntent('detail');
window.tvNavigateWorkflow('position',2104,options);receipt(2104);
assert.equal(document.activeElement,heading);assert.equal(heading.tabIndex,-1);
""",
    "keyboard_source_link_uses_exact_position_and_focuses_detail_heading": r"""
const link=new Element('a');link.setAttribute('href','#tv-position-2104');
link.setAttribute('data-artifact-epoch','alpha');body.append(link);
activeTab='Overview';link.focus();const before=requests.length;
const click=emit('click',link,{detail:0});
assert.equal(click.defaultPrevented,true);assert.equal(activeTab,'Workflow');
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).kind,'position');
assert.equal(requests.at(-1).value,2104);receipt(2104);
assert.equal(document.activeElement,heading);
""",
    "pointer_source_link_and_retired_epoch_never_steal_focus": r"""
const link=new Element('a');link.setAttribute('href','#tv-position-2104');
link.setAttribute('data-review-notes-epoch','alpha');body.append(link);
activeTab='Overview';link.focus();emit('pointerdown',link);
const click=emit('click',link,{detail:1});assert.equal(click.defaultPrevented,true);
const before=focuses.length;receipt(2104);assert.equal(focuses.length,before);
activeTab='Overview';window.__wfRetiredEpochs.push('retired');
link.setAttribute('data-review-notes-epoch','retired');
const sent=requests.length;emit('click',link,{detail:0});
assert.equal(requests.length,sent);assert.equal(activeTab,'Overview');assert.equal(focuses.length,before);
""",
    "legacy_body_shortcuts_remain_available_without_keyboard_focus_transfer": r"""
document.activeElement=body;const before=requests.length;
const event=key(body,'j');assert.equal(event.defaultPrevented,true);
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,2104);
const focusedBefore=focuses.length;receipt(2104);assert.equal(focuses.length,focusedBefore);
""",
    "reduced_motion_has_no_smooth_scroll_or_flash_timer": r"""
reduced=true;const before=timers.length;
window.tvFocusWorkflowCard(mounted.children[1],{select:false});
assert.ok(scrolls.length>0);assert.equal(scrolls.at(-1).options.behavior,'auto');
assert.equal(mounted.children[1].classList.contains('wf-flash'),false);assert.equal(timers.length,before);
""",
}


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js executes shipped Workflow keyboard handlers")
@pytest.mark.parametrize("scenario", _CASES)
def test_shipped_workflow_keyboard_and_focus_contract(navigation_js, scenario):
    bridge = workflow_tab.WORKFLOW_JS.split("/* Server-owned selection:", 1)[1]
    bridge = bridge[bridge.index("window.__wfPendingNavigation") :]
    # Execute the shared script used by history tests; the tiny fixture supplies
    # its active tab directly instead of reproducing Gradio's tab widget.
    tab_model = """
window.tvActiveMainTab=()=>activeTab;
window.tvOpenWorkflowTab=()=>{const prior=activeTab;activeTab='Workflow';return prior;};
"""
    script = _DOM + navigation_js + tab_model + bridge + _CASES[scenario]
    result = subprocess.run(["node", "-e", script], capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
