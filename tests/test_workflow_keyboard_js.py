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
let observer, activeTab = 'Workflow', reduced = false, narrow = false;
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
  // Like a browser (HTML focusing steps), focusing the element that already has focus does nothing: no focusin.
  focus(options){if(document.activeElement===this)return;
    document.activeElement=this;focuses.push({element:this,options});emit('focusin',this);}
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
  matchMedia:query=>({matches:query.includes('prefers-reduced-motion')?reduced:
    query.includes('(max-width: 768px)')?narrow:false}),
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
    // Like the server HTML: the card window leaves the selection to the client; the TOC marks it.
    button.tabIndex=position===positions[0]?0:-1;button.setAttribute('aria-pressed','false');
    tocButton.tabIndex=position===current.selected_position?0:-1;
    const link=new Element('a',{classes:'source-link'});link.setAttribute('href','#source');
    card.append(button,link);mounted.append(card);toc.append(tocButton);
  }
}
function control(position,group='card'){return (group==='toc'?toc:mounted).querySelector(
  (group==='toc'?'.toc-entry':'.wf-select-step')+'[data-step-position="'+position+'"]');}
function cardControls(state){return mounted.querySelectorAll('.wf-select-step').filter(button=>
  state==='pressed'?button.getAttribute('aria-pressed')==='true':button.tabIndex===0).map(button=>Number(button.dataset.stepPosition));}
function cardAt(position){return mounted.querySelector('#wf-card-position-'+position);}
function receipt(position,overrides={}){
  const last=requests.at(-1);
  current={...current,request_id:last.request_id,action:'navigate',selected_position:position,location_value:position,...overrides};
  if(document.activeElement.closest('.wf-card,.toc-entry'))document.activeElement=body;
  mount();observer();
}
// Gradio 6.20 patches a changed gr.HTML in place, node by node: every mounted card, card control and TOC
// entry keeps its identity, focus and expandos, and takes the attributes of the step now at its index.
function morph(positions){
  assert.equal(positions.length,mounted.children.length);
  const tocStop=positions.includes(current.selected_position)?current.selected_position:positions[0];
  positions.forEach((position,index)=>{
    const card=mounted.children[index],button=card.children[0],entry=toc.children[index];
    card.id='wf-card-position-'+position;card.dataset.stepPosition=String(position);
    card.classList.remove('wf-active');card.classList.remove('wf-flash');
    button.dataset.stepPosition=String(position);button.tabIndex=index===0?0:-1;button.setAttribute('aria-pressed','false');
    entry.dataset.stepPosition=String(position);entry.tabIndex=position===tocStop?0:-1;
  });
}
// The server recentres its window on each selection, so a reply usually morphs the mounted window.
function morphReceipt(position,positions,request=requests.at(-1)){
  current={...current,request_id:request.request_id,action:'navigate',selected_position:position,
    location_value:position,previous_position:position-1,next_position:position+1};
  morph(positions);observer();
}
function windowAround(position,positions){
  current={...current,render_revision:current.render_revision+1,action:'filter',selected_position:position,
    location_value:position,previous_position:position-1,next_position:position+1};
  if(document.activeElement.closest('.wf-card,.toc-entry'))document.activeElement=body;
  mount(positions);observer();
}
function stops(group){return (group==='toc'?toc:mounted).querySelectorAll(group==='toc'?'.toc-entry':'.wf-select-step')
  .filter(button=>button.tabIndex===0);}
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
    "client_applies_card_selection_without_window_rerender": r"""
// The load marks its selection on the server's selection-free window.
assert.deepEqual(cardControls('pressed'),[1]);assert.deepEqual(cardControls('stop'),[1]);
assert.equal(cardAt(1).classList.contains('wf-active'),true);
control(1).focus();key(control(1),'j');assert.equal(requests.at(-1).value,2104);
// Gradio skips an identical window string, so only the reply arrives: nothing is remounted.
current={...current,request_id:requests.at(-1).request_id,action:'navigate',selected_position:2104,location_value:2104};
observer();
assert.deepEqual(cardControls('pressed'),[2104]);assert.deepEqual(cardControls('stop'),[2104]);
assert.equal(control(1).getAttribute('aria-pressed'),'false');assert.equal(control(1).tabIndex,-1);
assert.equal(cardAt(2104).classList.contains('wf-active'),true);assert.equal(cardAt(1).classList.contains('wf-active'),false);
assert.equal(document.activeElement,control(2104));
""",
    "client_reapplies_card_selection_to_a_new_window_and_keeps_one_stop": r"""
// A changed window arrives with the server defaults: its first control is the stop, nothing pressed.
toolbar.focus();window.tvNavigateWorkflow('position',2104);receipt(2104);
assert.deepEqual(cardControls('pressed'),[2104]);assert.deepEqual(cardControls('stop'),[2104]);
assert.equal(document.activeElement,toolbar);
// A selection the window does not hold presses nothing and leaves the one stop where it is.
current={...current,render_revision:current.render_revision+1,action:'filter',selected_hidden:true};
mount([0,1]);observer();
assert.deepEqual(cardControls('pressed'),[]);assert.deepEqual(cardControls('stop'),[0]);
control(0).focus();key(control(0),'ArrowDown');assert.deepEqual(cardControls('stop'),[1]);
current={...current,render_revision:current.render_revision+1};observer();
assert.deepEqual(cardControls('pressed'),[]);assert.deepEqual(cardControls('stop'),[1]);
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
    "repository_lineage_links_use_their_recording_epoch": r"""
const link=new Element('a');link.setAttribute('href','#tv-position-2104');
link.setAttribute('data-repository-lineage-epoch','alpha');body.append(link);
link.focus();const before=requests.length;emit('click',link,{detail:0});
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,2104);receipt(2104);
assert.equal(document.activeElement,heading);

current={...current,epoch:'beta',request_id:0,render_revision:0,action:'load'};mount();observer();
activeTab='Overview';link.focus();const sent=requests.length;
emit('click',link,{detail:0});
assert.equal(requests.length,sent);assert.equal(activeTab,'Overview');assert.equal(document.activeElement,link);
""",
    "legacy_body_shortcuts_remain_available_without_keyboard_focus_transfer": r"""
document.activeElement=body;const before=requests.length;
const event=key(body,'j');assert.equal(event.defaultPrevented,true);
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,2104);
const focusedBefore=focuses.length;receipt(2104);assert.equal(focuses.length,focusedBefore);
""",
    "main_tab_button_keeps_j_k_shortcuts": r"""
// A pointer click or keyboard activation of the Workflow tab leaves focus on it.
const tab=new Element('button',{id:'workflow-tab-button'});tab.setAttribute('role','tab');body.append(tab);
tab.focus();let before=requests.length;
let event=key(tab,'j');assert.equal(event.defaultPrevented,true);
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).kind,'position');
assert.equal(requests.at(-1).value,2104);
const focusedBefore=focuses.length;receipt(2104,{previous_position:1,next_position:null});
assert.equal(document.activeElement,tab);assert.equal(focuses.length,focusedBefore);
before=requests.length;event=key(tab,'k');assert.equal(event.defaultPrevented,true);
assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,1);
// Native tab keys stay with the tab list.
for(const name of ['ArrowLeft','ArrowRight','ArrowDown','ArrowUp','Home','End','Enter',' ']){
  tab.focus();before=requests.length;event=key(tab,name);
  assert.equal(event.defaultPrevented,false);assert.equal(requests.length,before);assert.equal(document.activeElement,tab);
}
""",
    "reduced_motion_has_no_smooth_scroll_or_flash_timer": r"""
reduced=true;const before=timers.length;
window.tvFocusWorkflowCard(mounted.children[1],{select:false});
assert.ok(scrolls.length>0);assert.equal(scrolls.at(-1).options.behavior,'auto');
assert.equal(mounted.children[1].classList.contains('wf-flash'),false);assert.equal(timers.length,before);
""",
    "keyboard_card_selection_scrolls_only_its_card_once": r"""
// An instant scroll on the restored control would cancel the card's smooth centring.
for(const [start,name] of [[2104,'Enter'],[2104,' '],[1,'j']]){
  control(start).focus();const before=scrolls.length;
  key(control(start),name);receipt(2104);
  const recorded=scrolls.slice(before);
  assert.equal(recorded.length,1);assert.equal(recorded[0].element,cardAt(2104));
  assert.deepEqual(recorded[0].options,{behavior:'smooth',block:'center'});
  assert.equal(document.activeElement,control(2104));assert.deepEqual(focuses.at(-1).options,{preventScroll:true});
}
""",
    "keyboard_card_selection_aligns_a_tall_card_at_its_control": r"""
// Centring a card taller than its list would scroll its header, and the focused control, out of view.
mounted.classList.add('wf-scroll');mounted.clientHeight=600;
Object.defineProperty(Element.prototype,'offsetHeight',{configurable:true,
  get(){return this.matches('.wf-card[data-step-position="2104"]')?900:100;}});
const scrolled=before=>scrolls.slice(before).map(row=>[row.element.id,row.options.block]);
for(const layout of ['wide','narrow']){
  narrow=layout==='narrow';
  control(2104).focus();let before=scrolls.length;key(control(2104),'Enter');receipt(2104);
  assert.deepEqual(scrolled(before),[['wf-card-position-2104','start']]);
  assert.equal(document.activeElement,control(2104));
  control(1).focus();before=scrolls.length;key(control(1),'Enter');receipt(1);
  assert.deepEqual(scrolled(before),[['wf-card-position-1','center']]);
}
// Pointer selections keep centring the card.
narrow=false;emit('pointerdown',cardAt(2104));const before=scrolls.length;
emit('click',cardAt(2104),{detail:1});receipt(2104);
assert.deepEqual(scrolled(before),[['wf-card-position-2104','center']]);
""",
    "wide_toc_selection_centres_card_and_reveals_its_entry": r"""
control(2104,'toc').focus();const before=scrolls.length;
key(control(2104,'toc'),'Enter');receipt(2104);
const recorded=scrolls.slice(before);
assert.deepEqual(recorded.map(row=>row.element),[cardAt(2104),control(2104,'toc')]);
assert.deepEqual(recorded.map(row=>row.options),[{behavior:'smooth',block:'center'},{behavior:'auto',block:'nearest'}]);
assert.equal(document.activeElement,control(2104,'toc'));
""",
    "narrow_keyboard_selection_keeps_the_focused_control_in_view": r"""
// The details sit above the steps on narrow layouts: never scroll there from a focused control.
narrow=true;
for(const group of ['card','toc'])for(const [start,name] of [[2104,'Enter'],[2104,' '],[1,'j']]){
  control(start,group).focus();const before=scrolls.length;
  key(control(start,group),name);receipt(2104);
  const recorded=scrolls.slice(before);
  assert.equal(recorded.length,1);
  if(group==='card'){
    assert.equal(recorded[0].element,cardAt(2104));
    assert.deepEqual(recorded[0].options,{behavior:'smooth',block:'center'});
  }else{
    assert.equal(recorded[0].element,control(2104,'toc'));
    assert.deepEqual(recorded[0].options,{behavior:'auto',block:'nearest'});
  }
  assert.equal(document.activeElement,control(2104,group));
}
""",
    "narrow_keyboard_detail_intent_scrolls_only_the_heading": r"""
narrow=true;toolbar.focus();const before=scrolls.length;
window.tvNavigateWorkflow('position',2104,window.tvWorkflowFocusIntent('detail'));receipt(2104);
const recorded=scrolls.slice(before);
assert.equal(recorded.length,1);assert.equal(recorded[0].element,heading);
assert.deepEqual(recorded[0].options,{behavior:'auto',block:'nearest'});
assert.equal(document.activeElement,heading);
""",
    "recentred_reply_keeps_focus_on_the_step_moved_to_during_the_round_trip": r"""
// Focus moved during the round trip, so the reply restores nothing; Gradio then reuses the focused node
// for #155. Focus must stay with #153, the step the user moved to.
for(const group of ['card','toc']){
  windowAround(150,[147,148,149,150,151,152,153]);
  control(152,group).focus();key(control(152,group),'Enter');
  key(control(152,group),'ArrowDown');const moved=document.activeElement;assert.equal(moved,control(153,group));
  morphReceipt(152,[149,150,151,152,153,154,155]);
  assert.equal(moved.dataset.stepPosition,'155');
  assert.equal(document.activeElement,control(153,group));assert.deepEqual(stops(group),[control(153,group)]);
  assert.deepEqual(focuses.at(-1).options,{preventScroll:true});
  // Enter and the arrow keys act on the step shown focused.
  const before=requests.length;key(document.activeElement,'Enter');
  assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,153);
  morphReceipt(153,[150,151,152,153,154,155,156]);assert.equal(document.activeElement,control(153,group));
  key(document.activeElement,'ArrowDown');assert.equal(document.activeElement,control(154,group));
}
""",
    "recentred_pointer_selection_keeps_focus_on_the_clicked_step": r"""
// A pointer selection restores nothing, and the recentred reply reuses the clicked #120 node for #90.
for(const group of ['card','toc']){
  windowAround(150,[120,130,140,150,160,170,180]);
  const clicked=control(120,group);
  emit('pointerdown',clicked);clicked.focus();emit('click',clicked,{detail:1});
  assert.equal(requests.at(-1).value,120);
  morphReceipt(120,[90,100,110,120,130,140,150]);
  assert.equal(clicked.dataset.stepPosition,'90');
  assert.equal(document.activeElement,control(120,group));assert.deepEqual(stops(group),[control(120,group)]);
}
""",
    "recentred_reply_falls_back_to_the_selection_when_the_focused_step_leaves": r"""
// Home moves focus to #147, which the window recentred on #153 no longer holds: focus goes to the selection.
for(const group of ['card','toc']){
  windowAround(150,[147,148,149,150,151,152,153]);
  control(153,group).focus();key(control(153,group),'Enter');key(control(153,group),'Home');
  assert.equal(document.activeElement,control(147,group));
  morphReceipt(153,[150,151,152,153,154,155,156]);
  assert.equal(document.activeElement,control(153,group));assert.deepEqual(stops(group),[control(153,group)]);
}
""",
    "returning_focus_to_the_remembered_step_keeps_a_newer_focus_intent": r"""
// The return is a repair, not a new focus intent: the newer j request still moves focus to its selection.
windowAround(150,[147,148,149,150,151,152,153]);
control(152).focus();key(control(152),'Enter');const first=requests.at(-1);
key(control(152),'ArrowDown');key(control(153),'j');const second=requests.at(-1);
assert.equal(first.value,152);assert.equal(second.value,151);
morphReceipt(152,[149,150,151,152,153,154,155],first);
assert.equal(document.activeElement,control(153));
morphReceipt(151,[148,149,150,151,152,153,154],second);
assert.equal(document.activeElement,control(151));assert.deepEqual(stops('card'),[control(151)]);
""",
    "j_and_k_from_the_selected_control_keep_focus_on_each_selection": r"""
// Tabbing into the list lands on the selected step's control. Each recentred reply reuses that focused node for
// the new selection, so restoring focus to it fires no focusin: focus must still follow every j and k.
for(const group of ['card','toc']){
  windowAround(150,[147,148,149,150,151,152,153]);
  const node=control(150,group);node.focus();
  for(const [name,selection] of [['j',151],['j',152],['k',151],['j',152],['j',153]]){
    key(document.activeElement,name);assert.equal(requests.at(-1).value,selection);
    morphReceipt(selection,[-3,-2,-1,0,1,2,3].map(offset=>selection+offset));
    assert.equal(node.dataset.stepPosition,String(selection));
    assert.equal(document.activeElement.dataset.stepPosition,String(selection),group+' focus after '+name);
    assert.equal(document.activeElement,control(selection,group));assert.deepEqual(stops(group),[control(selection,group)]);
  }
  const before=requests.length;key(document.activeElement,'Enter');
  assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,153);
}
""",
    "selection_fallback_on_the_focused_node_follows_later_replies": r"""
// History replies carry no focus intent. When the focused step leaves the window and Gradio reused the focused
// node for the selection, focus stays there and now belongs to the selection, even once the old step returns.
for(const group of ['card','toc']){
  windowAround(150,[147,148,149,150,151,152,153]);
  const node=control(150,group);node.focus();
  window.tvRequestWorkflowNavigation('position',250,{restore:true});
  morphReceipt(250,[247,248,249,250,251,252,253]);
  assert.equal(node.dataset.stepPosition,'250');
  assert.equal(document.activeElement,node);assert.deepEqual(stops(group),[node]);
  window.tvRequestWorkflowNavigation('position',148,{restore:true});
  morphReceipt(148,[145,146,147,148,149,150,151]);
  assert.equal(document.activeElement.dataset.stepPosition,'148',group+' focus after the second reply');
  assert.equal(document.activeElement,control(148,group));assert.deepEqual(stops(group),[control(148,group)]);
  const before=requests.length;key(document.activeElement,'Enter');
  assert.equal(requests.length,before+1);assert.equal(requests.at(-1).value,148);
}
""",
    "superseded_history_reply_keeps_focus_on_the_focused_step": r"""
// Keyboard history navigation leaves focus in the list. A newer history request makes this reply stale, so it
// neither scrolls nor records a location, yet its recentred window must not strand focus on a reused node.
windowAround(150,[147,148,149,150,151,152,153]);
control(153).focus();
window.tvRequestWorkflowNavigation('position',152,{restore:true});const stale=requests.at(-1);
window.tvRequestWorkflowNavigation('position',151,{restore:true});const latest=requests.at(-1);
const before=scrolls.length;
morphReceipt(152,[149,150,151,152,153,154,155],stale);
assert.equal(scrolls.length,before);assert.equal(document.activeElement,control(153));
morphReceipt(151,[148,149,150,151,152,153,154],latest);
assert.equal(document.activeElement,control(153));
""",
    "focus_outside_step_controls_and_other_runs_is_not_moved": r"""
windowAround(150,[147,148,149,150,151,152,153]);
control(152).focus();key(control(152),'Enter');toolbar.focus();
let before=focuses.length;morphReceipt(152,[149,150,151,152,153,154,155]);
assert.equal(document.activeElement,toolbar);assert.equal(focuses.length,before);
// An unchanged window keeps every node on its step: nothing to return.
control(153).focus();before=focuses.length;
current={...current,render_revision:current.render_revision+1,action:'filter'};observer();
assert.equal(document.activeElement,control(153));assert.equal(focuses.length,before);
// Positions of another run are unrelated to the focused step.
const node=document.activeElement;
current={...current,epoch:'beta',request_id:0,render_revision:0,action:'load',selected_position:152,location_value:152};
morph([150,151,152,153,154,155,156]);observer();
assert.equal(document.activeElement,node);assert.equal(node.dataset.stepPosition,'154');assert.equal(focuses.length,before);
window.tvNavigateWorkflow('position',151);morphReceipt(151,[148,149,150,151,152,153,154]);
assert.equal(document.activeElement,node);assert.equal(focuses.length,before);
""",
    "narrow_pointer_and_unfocused_selections_still_show_the_details": r"""
narrow=true;
const selections=[
  ()=>{control(1).focus();emit('pointerdown',control(2104));emit('click',control(2104),{detail:1});},
  ()=>{emit('pointerdown',cardAt(2104));emit('click',cardAt(2104),{detail:1});},
  ()=>{document.activeElement=body;key(body,'j');},
];
for(const select of selections){
  const before=scrolls.length;select();receipt(2104);
  const recorded=scrolls.slice(before);
  assert.equal(recorded.length,1);assert.equal(recorded[0].element,detail);
  assert.deepEqual(recorded[0].options,{behavior:'smooth',block:'center'});
}
""",
    "jump_tracks_selected_entry_in_the_step_list_without_moving_focus": r"""
window.innerHeight=1000; toc.classList.add('wf-toc-sidebar'); toc.clientHeight=100;
toc.getBoundingClientRect=()=>({top:100,bottom:200});
Element.prototype.getBoundingClientRect=function(){
  const top=108+toc.children.indexOf(this)*60-toc.scrollTop;return {top,bottom:top+24};};
toolbar.focus();
window.tvNavigateWorkflow('position',2104);receipt(2104);
assert.equal(toc.scrollTop,120);
assert.equal(document.activeElement,toolbar);
window.tvNavigateWorkflow('position',0);receipt(0);
assert.equal(toc.scrollTop,0);
assert.equal(document.activeElement,toolbar);
""",
    "playback_receipts_scroll_only_the_card_list": r"""
// The card list is a 300px scroll box at y=100 of a 1000px viewport; its cards
// stack 200px apart. Any scrollIntoView call would also scroll the page past the transport.
window.innerHeight=1000;mounted.classList.add('wf-scroll');mounted.clientTop=0;mounted.clientHeight=300;
mounted.getBoundingClientRect=()=>({top:100,bottom:400});
Element.prototype.getBoundingClientRect=function(){
  const top=108+mounted.children.indexOf(this)*200-mounted.scrollTop;return {top,bottom:top+150};};
const transport={playbackControl:true},tick={...transport,playbackTick:true,replace:true};
const before=scrolls.length;
window.tvNavigateWorkflow('playback_seek',2104,tick);receipt(2104,{action:'playback_tick'});
assert.equal(scrolls.length,before,'a playback tick must not scroll the page');
assert.equal(mounted.scrollTop,400,'the card list brings the playing card to its top');
window.tvNavigateWorkflow('playback_seek',2104,tick);receipt(2104,{action:'playback_tick'});
assert.equal(mounted.scrollTop,400,'a visible card leaves the card list where it is');
window.tvNavigateWorkflow('playback_seek',0,transport);receipt(0,{action:'playback_seek'});
assert.equal(mounted.scrollTop,0,'a scrub scrolls only the card list');
window.tvNavigateWorkflow('position',2104,transport);receipt(2104);
assert.equal(mounted.scrollTop,400,'a turn jump scrolls only the card list');
assert.equal(scrolls.length,before);
window.tvNavigateWorkflow('position',1);receipt(1);
assert.equal(scrolls.length,before+1,'manual selection still centers its card');
assert.equal(scrolls.at(-1).options.block,'center');
""",
    "card_list_reveal_counts_only_the_on_screen_part_of_the_list": r"""
const page=()=>{throw new Error('the page must not scroll');};
// A 300px card list with a 2px border; its box starts at y=98 unless a scene moves it.
function scene(top,height=40,listTop=98){
  const list={scrollTop:500,clientTop:2,clientHeight:300,getBoundingClientRect:()=>({top:listTop,bottom:listTop+304})};
  return [list,{closest:selector=>selector==='.wf-scroll'?list:null,scrollIntoView:page,
    getBoundingClientRect:()=>({top,bottom:top+height})}];
}
const reveal=card=>window.tvRevealWorkflowCardInScroller(card);
window.innerHeight=1000;
let [list,card]=scene(100);
assert.equal(reveal(card),false);assert.equal(list.scrollTop,500,'a shown card leaves the list alone');
[list,card]=scene(380);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500+380-100-8,'partly below: align its top');
[list,card]=scene(-60);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500-60-100-8,'above: align its top');
[list,card]=scene(120,900);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500+120-100-8,'taller than the list: show its start');
window.innerHeight=250;
[list,card]=scene(200);
assert.equal(reveal(card),false);assert.equal(list.scrollTop,500);
[list,card]=scene(220);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500+220-100-8,'below the fold: align to the shown top');
window.innerHeight=768;
[list,card]=scene(-50,40,-202);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500-50-0-8,'list top above the screen: align to the screen top');
[list,card]=scene(1000,40,898);
assert.equal(reveal(card),true);assert.equal(list.scrollTop,500+1000-900-8,'list off screen: align to its own top');
assert.equal(reveal({closest:()=>null,scrollIntoView:page,getBoundingClientRect:page}),false);
assert.equal(reveal(null),false);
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
