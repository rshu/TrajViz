"""State-preserving dashboard language controls, using public Gradio updates."""

from __future__ import annotations

import json
from html.parser import HTMLParser
from pathlib import Path

from . import LANGUAGES, catalog, normalize_language, translate

_STORAGE_KEY = "trajviz-ui-language-v1"


class _OwnedHTML(HTMLParser):
    """Mark only initial, app-authored HTML; never called on imported results."""

    def __init__(self):
        super().__init__(convert_charrefs=False)
        self.parts: list[str] = []
        self.skip = 0
        self.stack: list[tuple[str, bool]] = []
        self.translations = catalog()

    def handle_starttag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())
        if tag not in ("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"):
            self.stack.append((tag, tag in ("script", "style", "pre", "code")
                               or any(key == "data-tv-i18n" for key, _ in attrs)))
            self.skip = sum(blocked for _, blocked in self.stack)

    def handle_endtag(self, tag):
        self.parts.append(f"</{tag}>")
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                del self.stack[index:]
                break
        self.skip = sum(blocked for _, blocked in self.stack)

    def handle_startendtag(self, tag, attrs):
        self.parts.append(self.get_starttag_text())

    def handle_data(self, data):
        from . import text
        key = data.strip()
        if not self.skip and key in self.translations:
            left = data[:len(data) - len(data.lstrip())]
            right = data[len(data.rstrip()):]
            self.parts.extend((left, text(key), right))
        else:
            self.parts.append(data)

    def handle_entityref(self, name):
        self.parts.append(f"&{name};")

    def handle_charref(self, name):
        self.parts.append(f"&#{name};")

    def handle_comment(self, data):
        self.parts.append(f"<!--{data}-->")


def language_selector():
    """Build a visible, bilingual selector without changing input data."""
    import gradio as gr
    return gr.Radio(choices=list(LANGUAGES), value="en", label="Language / 语言",
                    show_label=False, container=False, interactive=True,
                    scale=0, min_width=84, elem_id="tv-language-selector")


def bind_language(app, selector, *, fixed_choices=(), client_tab_groups=()):
    """Register presentation props once, then update them per browser session.

    Input values, selections, keys, plot data and result bodies are never
    overwritten. Choose fixed-choice outputs explicitly when their callbacks
    update the value without replacing the available choices. Tab groups
    with client-managed captions keep their Gradio labels stable.
    """
    import gradio as gr
    translations = catalog()
    targets = []
    specs = []
    outputs = {getattr(output, "_id", None) for fn in app.fns.values() for output in fn.outputs}
    fixed_choice_ids = {component._id for component in fixed_choices}
    client_tab_ids = {tab._id for group in client_tab_groups for tab in group.children}
    for group in client_tab_groups:
        group.elem_classes = [*(group.elem_classes or []), "tv-local-tab-captions"]
    for component in list(app.blocks.values()):
        if (component is selector or component._id in client_tab_ids
                or "tv-literal-plugin-copy" in (getattr(component, "elem_classes", None) or ())):
            continue
        if isinstance(component, gr.Textbox) and component.type == "password":
            # A presentation-only Gradio update can still replace a password
            # input's unsaved DOM value. Mark its authored captions locally and
            # never include the secret component in the language event outputs.
            component.elem_classes = [*(component.elem_classes or []), "tv-secret-field"]
            continue
        props = {}
        for name in ("label", "info", "placeholder"):
            value = getattr(component, name, None)
            if isinstance(value, str) and value in translations:
                props[name] = value
        if isinstance(component, gr.Button) or isinstance(component, gr.Markdown) and component._id not in outputs:
            value = component.value
            if isinstance(value, str) and value in translations:
                props["value"] = value
        if isinstance(component, gr.Dataframe) and component.headers:
            props["headers"] = tuple(component.headers)
        if (isinstance(component, (gr.Dropdown, gr.Radio, gr.CheckboxGroup))
                and (component._id not in outputs or component._id in fixed_choice_ids)):
            props["choices"] = tuple(component.choices)
        if isinstance(component, gr.HTML) and isinstance(component.value, str) and component.value:
            parser = _OwnedHTML()
            parser.feed(component.value)
            component.value = "".join(parser.parts)
        if props:
            targets.append(component)
            specs.append(props)

    def updates(language):
        language = normalize_language(language)
        result = []
        for spec in specs:
            props = {}
            for name, value in spec.items():
                if name == "choices":
                    props[name] = [(translate(label, language), canonical) for label, canonical in value]
                elif name == "headers":
                    props[name] = [translate(label, language) for label in value]
                else:
                    props[name] = translate(value, language)
            result.append(gr.update(**props))
        return result

    # The preference contains one nonsecret language code. A stable secret
    # keeps Gradio BrowserState readable across app restarts and dashboards.
    preference = gr.BrowserState("en", storage_key=_STORAGE_KEY, secret=_STORAGE_KEY)
    locale = gr.State("en")

    def change(language):
        language = normalize_language(language)
        return language, language, *updates(language)

    def restore(language):
        language = normalize_language(language)
        return gr.update(value=language), language, *updates(language)

    selector.input(change, inputs=selector, outputs=[locale, preference, *targets],
                   js="(language) => { window.tvSetLanguage?.(language); return language; }",
                   queue=False, api_name=False, show_progress="hidden")
    startup = app.load(restore, inputs=preference, outputs=[selector, locale, *targets],
                       queue=False, api_name=False, show_progress="hidden")
    startup.then(fn=None, inputs=selector,
                 js="(language) => { window.tvFinishLanguageRestore?.(language); }",
                 queue=False, api_name=False, show_progress="hidden")
    return locale


def presentation(options: dict) -> dict:
    """Add a self-contained local translator to existing launch presentation."""
    translations = json.dumps(catalog(), ensure_ascii=False).replace("<", "\\u003c")
    script = Path(__file__).with_name("ui.js").read_text(encoding="utf-8")
    head = options.get("head", "") + f"<script>window.__tvTranslations={translations};\n{script}</script>"
    css = options.get("css", "") + """
    #tv-app-header {align-items:center; gap:16px; padding:4px 206px 12px 2px; margin-bottom:10px; border-bottom:1px solid var(--ov-border, #dce3ef); box-sizing:border-box;}
    #tv-app-header .tv-header {padding-right:0; margin-bottom:0;}
    #tv-converge-header {align-items:center; justify-content:space-between; gap:16px; padding:4px 2px 12px; margin-bottom:14px; border-bottom:1px solid var(--cvg-border, #dce3ef); box-sizing:border-box; width:100%; max-width:100%;}
    #tv-converge-header .tv-header {padding-right:0; margin-bottom:0;}
    #tv-app-header>.form,#tv-converge-header>.form {background:transparent!important;border:0!important;box-shadow:none!important;padding:0!important;flex:0 0 auto!important;width:auto!important;min-width:0!important;overflow:visible!important;}
    #tv-app-header .app-title,#tv-converge-header .app-title {flex:1 1 0%!important; width:auto!important; min-width:0!important;}
    #tv-language-selector {width:fit-content!important;max-width:none!important;min-width:0!important;margin-left:auto;margin-bottom:0;padding:0!important;border:0!important;background:transparent!important;box-shadow:none!important;overflow:visible!important;flex:0 0 auto!important;}
    #tv-language-selector .wrap {display:inline-flex;flex-wrap:nowrap;align-items:center;gap:2px;padding:3px;border-radius:999px;background:#e8eef7;border:1px solid #d5dfee;}
    #tv-language-selector label {position:relative;display:inline-flex;justify-content:center;align-items:center;min-width:40px;margin:0!important;padding:4px 11px!important;border:0!important;border-radius:999px;background:transparent!important;box-shadow:none!important;color:#475569!important;font-size:12px!important;font-weight:600;cursor:pointer;line-height:1.3;white-space:nowrap;transition:background-color 0.15s,color 0.15s,box-shadow 0.15s;}
    #tv-language-selector label:hover {color:#0f172a!important;}
    #tv-language-selector input[type="radio"] {position:absolute;width:1px;height:1px;opacity:0;}
    #tv-language-selector label:has(input:checked) {color:#1d4ed8!important;background:#ffffff!important;font-weight:700;box-shadow:0 1px 3px rgba(15,23,42,0.12)!important;}
    #tv-language-selector label:has(input:focus-visible) {outline:2px solid #1d4ed8;outline-offset:2px;}
    html[lang="zh-CN"] .gradio-container {font-family:Inter,-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif;}
    #analysis-sidebar.right:not(.open) .toggle-button[aria-label="AI 轨迹分析"]::after {content:"AI 轨迹分析";}
    @media(max-width:600px){
        #tv-app-header{padding:2px 176px 10px 0!important;flex-direction:row!important;align-items:center;gap:8px;flex-wrap:nowrap!important;}
        #tv-converge-header{padding:2px 0 10px 0!important;flex-direction:row!important;align-items:center!important;justify-content:space-between!important;gap:8px;flex-wrap:nowrap!important;width:100%!important;max-width:100%!important;}
        #tv-converge-header .tv-subtitle{display:none;}
        #tv-app-header .app-title,#tv-converge-header .app-title{min-width:0!important;width:auto!important;flex:1 1 0%!important;}
        #tv-app-header>.form,#tv-converge-header>.form,#tv-converge-header>.block:last-child{width:auto!important;flex:0 0 auto!important;min-width:0!important;}
        #tv-language-selector{width:fit-content!important;margin-bottom:0;margin-left:auto;}
        #tv-language-selector label{min-width:34px;padding:4px 9px!important;font-size:11.5px!important;}
    }
    """
    return {**options, "head": head, "css": css}
