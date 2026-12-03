"""The served Workflow only downloads explicitly staged and previewed message text."""
from __future__ import annotations

from html import unescape
import json
import unicodedata
from urllib.parse import urljoin

import gradio as gr
from gradio_client import Client
import httpx

import agent_trajviz as tv
from agent_trajviz import review_extract
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.review_notes import ReviewNotesError
from agent_trajviz.insight.ui import review_extract_panel
from test_task_review_ui import _session_review
from test_tasks_workflow_http import _download, _load, tasks_dashboard as tasks_dashboard


def _controlled_source(tmp_path):
    steps = [
        {"role": "user" if position == 0 else "assistant", "message_id": "INTERNAL_MESSAGE_ID",
         "text_preview": "AUTOMATIC_PREVIEW_OMITTED", "source_path": "/controlled/INTERNAL_SOURCE",
         "tokens": {"total": 10, "input": 8, "output": 2, "cache_read": 6}}
        for position in range(2105)
    ]
    steps[1]["parts"] = [
        {"type": "text", "text": "Selected <script>literal</script> 原文"},
        {"type": "text", "text": "NEVER_STAGE_THIS_FIELD"},
        {"type": "reasoning", "text": "REASONING_OMITTED"},
        {"type": "text", "text": "HIDDEN_OMITTED", "hidden": True},
    ]
    steps[-1]["parts"] = [{"type": "text", "text": "Review Authorization: Bearer testPRIVATECredential123"}]
    path = tmp_path / "controlled.json"
    run = tv.Trajectory.from_steps(steps, source="/controlled/INTERNAL_ORIGIN")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    return path


def _navigate(app, client, position):
    callback = next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == "navigate")
    nav = app.state_holder[client.session_hash][callback.inputs[1]._id]
    request = json.dumps({"epoch": nav["epoch"], "request_id": nav["request_id"] + 1,
                          "kind": "position", "value": position})
    _session_review(app, client, "navigate", {"wf-navigation-request": request})


def _four_part_source(tmp_path):
    steps = [{"role": "user" if position == 0 else "assistant", "tokens": {"total": 1}} for position in range(6)]
    for position in (1, 5):
        steps[position]["parts"] = [{"type": "text", "text": f"Step {position} part {part}"} for part in range(4)]
    path = tmp_path / "four-part.json"
    run = tv.Trajectory.from_steps(steps, source="/controlled/four-part")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    return path


def _callback(app, name):
    return next(fn for fn in app.fns.values() if getattr(fn.fn, "__name__", "") == name)


def _shown(response):
    """The hidden page token a browser sends back once it has shown this response."""
    return {"review-extract-view": response.get("review-extract-view")}


def _staged(app, client):
    stage = _callback(app, "stage_extract_fields")
    return app.state_holder[client.session_hash][stage.inputs[2]._id]["staged"]


def test_stage_sent_before_a_browse_response_keeps_the_page_selection(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _four_part_source(tmp_path))
    _navigate(app, client, 5)
    fifth = _session_review(app, client, "browse_extract_fields")
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["5:0"], **_shown(fifth)})
    _navigate(app, client, 1)
    first = _session_review(app, client, "browse_extract_fields")
    assert first["review-extract-fields"]["value"] == []
    _navigate(app, client, 5)
    restored = _session_review(app, client, "browse_extract_fields")
    assert restored["review-extract-fields"]["value"] == ["5:0"]
    # The browser still shows step 1 without chips when Stage is queued behind that Browse.
    # An empty selection names no step, so only the page token shows it is stale.
    stale = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": [], **_shown(first)})
    assert _staged(app, client) == ((5, 0),)
    assert "The text fields changed before staging." in stale["review-extract-status"]
    # The chips and Preview button the Browse response restored stay as shown.
    assert stale["review-extract-fields"] == stale["review-extract-preview"] == {"__type__": "update"}

    # Browsing the same page again replaces the page the browser must have shown.
    again = _session_review(app, client, "browse_extract_fields")
    assert again["review-extract-fields"]["value"] == ["5:0"]
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": [], **_shown(restored)})
    assert _staged(app, client) == ((5, 0),)
    current = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["5:1"], **_shown(again)})
    assert _staged(app, client) == ((5, 1),)
    assert "1 fields staged · 13 of 250,000 characters · Browsing Workflow position 5" in current["review-extract-status"]


def test_language_switch_sent_before_a_browse_response_keeps_staged_chips(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _four_part_source(tmp_path))
    _navigate(app, client, 5)
    fifth = _session_review(app, client, "browse_extract_fields")
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["5:0"], **_shown(fifth)})
    _navigate(app, client, 1)
    first = _session_review(app, client, "browse_extract_fields")
    _navigate(app, client, 5)
    restored = _session_review(app, client, "browse_extract_fields")
    assert restored["review-extract-fields"]["value"] == ["5:0"]
    # The relabel carries step 1's empty selection; it must not hide step 5's staged chip.
    relabeled = _session_review(app, client, "localize_extract_fields", {
        "review-extract-fields": [], "tv-language-selector": "zh-CN", **_shown(first)})["review-extract-fields"]
    assert relabeled["value"] == ["5:0"] and _staged(app, client) == ((5, 0),)
    assert list(relabeled["choices"][0]) == [
        translate("Text part {part} · {length} characters", "zh-CN", part=1, length=13), "5:0"]
    # Once the browser shows step 5, a relabel keeps chips chosen there but not yet staged.
    edited = _session_review(app, client, "localize_extract_fields", {
        "review-extract-fields": ["5:0", "5:2"], "tv-language-selector": "zh-CN", **_shown(restored)})
    assert edited["review-extract-fields"]["value"] == ["5:0", "5:2"]


def test_stage_after_browse_never_maps_previous_step_values(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _four_part_source(tmp_path))
    _navigate(app, client, 5)
    listed = _session_review(app, client, "browse_extract_fields")
    fifth = [value for _, value in listed["review-extract-fields"]["choices"]]
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": fifth[:1], **_shown(listed)})
    _navigate(app, client, 1)
    listed = _session_review(app, client, "browse_extract_fields")
    first = [value for _, value in listed["review-extract-fields"]["choices"]]
    # The browser still shows step 1's chips when Stage is queued behind a Browse of step 5.
    stale = first[2:4]
    _navigate(app, client, 5)
    assert _session_review(app, client, "browse_extract_fields")["review-extract-fields"]["value"] == fifth[:1]
    try:
        response = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": stale, **_shown(listed)})
    except gr.Error:
        response = None
    stage = _callback(app, "stage_extract_fields")
    session = app.state_holder[client.session_hash]
    run, nav, state = (session[component._id] for component in stage.inputs[:3])
    assert state["position"] == 5 and state["staged"] == ((5, 0),)
    assert response is None or "The text fields changed before staging." in response["review-extract-status"]

    # The handlers also refuse another step's values when Gradio has not checked the choices first.
    request = gr.Request(session_hash=client.session_hash)
    slots = {id(component): value for component, value in zip(
        stage.outputs, stage.fn(run, nav, state, stale, state["view"], request), strict=True)}
    status = next(component for component in stage.outputs if component.elem_id == "review-extract-status")
    assert "The text field selection is invalid." in slots[id(status)]
    assert "staged" not in slots[id(stage.inputs[2])]
    relabeled = _callback(app, "localize_extract_fields").fn(
        run, nav, state, [*stale, *fifth[:1]], state["view"], "zh-CN", request)
    assert relabeled["value"] == fifth[:1]


def test_stage_cross_step_text_review_exact_bytes_and_replacement(tasks_dashboard, tmp_path):
    validate_catalog()
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    other = Client(app.local_url, verbose=False)
    path = _controlled_source(tmp_path)
    _load(app, client, path)
    _load(app, other, path)
    original = _download(app, client)[2]

    first = _session_review(app, client, "browse_extract_fields")
    assert [choice[1] for choice in first["review-extract-fields"]["choices"]] == ["1:0", "1:1"]
    assert "Browsing Workflow position 1" in first["review-extract-status"]
    assert "Selected <script>" not in str(first)
    staged = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["1:0"], **_shown(first)})
    assert staged["review-extract-preview"]["interactive"] is True
    assert staged["review-extract-download"]["interactive"] is False
    _navigate(app, client, 2104)
    stale = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["1:0"], **_shown(first)})
    assert "Browse the current step" in stale["review-extract-status"]
    last = _session_review(app, client, "browse_extract_fields")
    assert "Browsing Workflow position 2104" in last["review-extract-status"]
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["2104:0"], **_shown(last)})

    result = _session_review(app, client, "preview_review_extract")
    preview = result["review-extract-result"]
    assert "&lt;script&gt;literal&lt;/script&gt;" in preview and "<script>" not in preview
    assert "[REDACTED]" in preview and "credential-shaped matches masked" in preview
    download = result["review-extract-download"]
    assert download["interactive"] is True
    address = urljoin(app.local_url, download["value"]["url"])
    response = httpx.get(address, timeout=30)
    response.raise_for_status()
    body = response.content
    assert body == unescape(preview.split("<pre>", 1)[1].split("</pre>", 1)[0]).encode("utf-8")
    extract = response.json()
    assert {key for key in extract} == {"type", "schema_version", "excerpts"}
    assert [(x["step_position"], x["part_index"]) for x in extract["excerpts"]] == [(1, 0), (2104, 0)]
    assert not any(value in body for value in (
        b"testPRIVATECredential123", b"INTERNAL", b"OMITTED", b"NEVER_STAGE", b"snapshot_sha256", b"total_tokens",
    ))
    unrelated = _session_review(app, other, "preview_review_extract")["review-extract-download"]
    assert unrelated["__type__"] == "update" and "value" not in unrelated

    edited = _session_review(app, client, "edit_extract_fields")
    assert edited["review-extract-download"]["interactive"] is False
    assert edited["review-extract-result"] == ""
    assert httpx.get(address, timeout=30).status_code in (403, 404)
    disarmed = _session_review(app, client, "preview_review_extract")["review-extract-download"]
    assert disarmed["__type__"] == "update" and "value" not in disarmed
    assert _download(app, client)[2] == original

    _load(app, client, path)
    reset = _session_review(app, client, "preview_review_extract")["review-extract-download"]
    assert reset["__type__"] == "update" and "value" not in reset


def test_preview_is_ready_without_hashing_the_whole_recording(tasks_dashboard, tmp_path, monkeypatch):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _four_part_source(tmp_path))
    hashed = []

    def over_budget(run):
        hashed.append(run)
        raise ReviewNotesError("snapshot_limit")

    # A recording too long to hash within the snapshot budget still previews
    # and downloads the few fields chosen from it.
    monkeypatch.setattr(review_extract, "review_snapshot_sha256", over_budget)
    _navigate(app, client, 5)
    listed = _session_review(app, client, "browse_extract_fields")
    _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["5:0", "5:2"], **_shown(listed)})
    result = _session_review(app, client, "preview_review_extract")
    assert "Review extract ready." in result["review-extract-status"]
    download = result["review-extract-download"]
    assert download["interactive"] is True
    response = httpx.get(urljoin(app.local_url, download["value"]["url"]), timeout=30)
    response.raise_for_status()
    assert response.content == _preview_text(result["review-extract-result"]).encode("utf-8")
    assert [(row["step_position"], row["part_index"]) for row in response.json()["excerpts"]] == [(5, 0), (5, 2)]
    assert hashed == []


_OVER_FIELD_LIMIT = "Text fields over {limit} characters are not listed ({count} on this step)."
_OVER_TOTAL = "Stage up to {limit} characters of text. These fields would bring the total to {characters}."
_TOO_LARGE = "The staged text is larger than a review extract allows. Stage fewer or shorter fields."


def _long_text_source(tmp_path):
    longest = review_extract.MAX_FIELD_CHARACTERS
    steps = [{"role": "user" if position == 0 else "assistant", "tokens": {"total": 1}} for position in range(5)]
    steps[0]["parts"] = [{"type": "text", "text": "L" * (longest + 1)}]
    steps[1]["parts"] = [{"type": "text", "text": "Short before"}, {"type": "text", "text": "L" * (longest + 1)},
                         {"type": "text", "text": "Short after"}]
    steps[2]["parts"] = [{"type": "text", "text": str(part) * longest} for part in range(6)]
    steps[3]["parts"] = [{"type": "text", "text": "!"}]
    # 49,000 recorded characters each, which credential masking lengthens.
    steps[4]["parts"] = [{"type": "text", "text": "https://a:b@h " * 3500} for _ in range(4)]
    path = tmp_path / "long-text.json"
    run = tv.Trajectory.from_steps(steps, source="/controlled/long-text")
    path.write_text(json.dumps(run.to_dict(include_raw=True)), encoding="utf-8")
    return path


def _values(response):
    return [value for _, value in response["review-extract-fields"]["choices"]]


def test_listing_staging_and_preview_name_the_size_limits(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    _load(app, client, _long_text_source(tmp_path))
    status = "review-extract-status"
    over_field = _OVER_FIELD_LIMIT.format(limit="50,000", count=1)

    # Text too long to offer names the field limit instead of reading as hidden text.
    _navigate(app, client, 0)
    only_long = _session_review(app, client, "browse_extract_fields")
    assert only_long["review-extract-fields"]["choices"] == [] and over_field in only_long[status]
    assert "No eligible recorded text" not in only_long[status]
    # The same note explains a skipped part number, and stays while that page is shown.
    _navigate(app, client, 1)
    mixed = _session_review(app, client, "browse_extract_fields")
    assert [label for label, _ in mixed["review-extract-fields"]["choices"]] == [
        "Text part 1 · 12 characters", "Text part 3 · 11 characters"]
    assert "0 fields staged · 0 of 250,000 characters · Browsing Workflow position 1" in mixed[status]
    assert over_field in mixed[status]
    staged = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["1:0"], **_shown(mixed)})
    assert "1 fields staged · 12 of 250,000 characters" in staged[status] and over_field in staged[status]
    _session_review(app, client, "clear_extract_fields")

    # Six 50,000-character parts are over the total, so Stage refuses them and keeps what was staged.
    _navigate(app, client, 2)
    page = _session_review(app, client, "browse_extract_fields")
    refused = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": _values(page), **_shown(page)})
    assert _OVER_TOTAL.format(limit="250,000", characters="300,000") in refused[status]
    assert _staged(app, client) == ()
    five = _session_review(app, client, "stage_extract_fields",
                           {"review-extract-fields": _values(page)[:5], **_shown(page)})
    assert _staged(app, client) == tuple((2, part) for part in range(5))
    assert "5 fields staged · 250,000 of 250,000 characters · Browsing Workflow position 2" in five[status]
    # Fields staged on another step count toward the total.
    _navigate(app, client, 3)
    single = _session_review(app, client, "browse_extract_fields")
    assert "5 fields staged · 250,000 of 250,000 characters · Browsing Workflow position 3" in single[status]
    over = _session_review(app, client, "stage_extract_fields", {"review-extract-fields": ["3:0"], **_shown(single)})
    assert _OVER_TOTAL.format(limit="250,000", characters="250,001") in over[status]
    assert _staged(app, client) == tuple((2, part) for part in range(5))
    cleared = _session_review(app, client, "clear_extract_fields")
    assert "0 fields staged · 0 of 250,000 characters · Browsing Workflow position 3" in cleared[status]

    # Masking can lengthen staged text past a limit, which Preview names instead of a generic failure.
    _navigate(app, client, 4)
    masked = _session_review(app, client, "browse_extract_fields")
    staged = _session_review(app, client, "stage_extract_fields",
                             {"review-extract-fields": _values(masked), **_shown(masked)})
    assert "4 fields staged · 196,000 of 250,000 characters" in staged[status]
    result = _session_review(app, client, "preview_review_extract")
    assert _TOO_LARGE in result[status] and "could not be prepared" not in result[status]
    assert result["review-extract-result"] == "" and result["review-extract-download"]["interactive"] is False
    validate_catalog()
    assert all(translate(key, "zh-CN") != key for key in (_OVER_FIELD_LIMIT, _OVER_TOTAL, _TOO_LARGE))


_ESCAPED_NOTICE = ("{count} invisible or direction-control characters are shown as \\u escapes. "
                   "The download keeps them unchanged.")


def _preview_text(rendered):
    return unescape(rendered.split("<pre>", 1)[1].split("</pre>", 1)[0])


def _rendered_extract(text):
    run = tv.Trajectory.from_steps([{"role": "assistant", "parts": [{"type": "text", "text": text}]}])
    body, metadata = review_extract._prepare_review_extract_preview(run, fields=[(0, 0)])
    return body, review_extract_panel._render(metadata, body)


def test_preview_shows_bidi_zero_width_and_tag_characters_as_escapes_but_downloads_them():
    hidden = "\u202e\u202c\u200b\U000e0041\U000e0042"
    body, rendered = _rendered_extract("bidi[\u202eevil\u202c] zw[\u200b] tag[\U000e0041\U000e0042]")
    assert not set(hidden) & set(rendered)
    assert r"bidi[\u202eevil\u202c] zw[\u200b] tag[\udb40\udc41\udb40\udc42]" in _preview_text(rendered)
    assert json.loads(_preview_text(rendered)) == json.loads(body)
    assert _ESCAPED_NOTICE.format(count=5) in rendered
    assert translate(_ESCAPED_NOTICE, "zh-CN") != _ESCAPED_NOTICE
    assert all(character.encode("utf-8") in body for character in hidden)


def test_preview_escapes_every_default_ignorable_and_control_character_but_not_visible_text():
    # Unicode Default_Ignorable_Code_Point ranges, then DEL, C1 controls and the
    # line and paragraph separators, which JSON leaves unescaped.
    ranges = [(0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160), (0x17B4, 0x17B5),
              (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E), (0x2060, 0x206F), (0x3164, 0x3164),
              (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF), (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3),
              (0x1D173, 0x1D17A), (0xE0000, 0xE0FFF), (0x007F, 0x009F), (0x2028, 0x2029)]
    hidden = {chr(code) for low, high in ranges for code in range(low, high + 1)}
    explicit_bidi = {chr(code) for code in range(0x10000) if unicodedata.bidirectional(chr(code)) in (
        "LRE", "RLE", "PDF", "LRO", "RLO", "LRI", "RLI", "FSI", "PDI")}
    assert len(explicit_bidi) == 9 and explicit_bidi | {"\u061c", "\u200e", "\u200f"} <= hidden
    # CJK, emoji, a combining mark, right-to-left letters, a no-break space,
    # a skin-tone sequence, a flag and JSON-escaped whitespace stay as recorded.
    visible = ("中文 \U0001f600 e\u0301 \u05e9\u05dc\u05d5\u05dd \u0645\u0631\u062d\u0628\u0627 \u00a0 "
               "\U0001f44d\U0001f3fd \U0001f1fa\U0001f1f3 \t\n")
    body, rendered = _rendered_extract(visible + "".join(sorted(hidden)))
    assert not hidden & set(rendered)
    assert json.dumps(visible, ensure_ascii=False)[1:-1] in _preview_text(rendered)
    assert json.loads(_preview_text(rendered)) == json.loads(body)
    assert _ESCAPED_NOTICE.format(count=len(hidden)) in rendered
    assert hidden <= set(body.decode("utf-8"))


def test_preview_without_hidden_characters_matches_download_bytes_without_notice():
    body, rendered = _rendered_extract("Plain 中文 \U0001f600 text")
    assert _preview_text(rendered).encode("utf-8") == body
    assert "invisible or direction-control" not in rendered
