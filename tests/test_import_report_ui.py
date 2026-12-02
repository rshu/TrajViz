"""Import details render canonical provenance without activating source data."""

from __future__ import annotations

import copy
import json
from html.parser import HTMLParser
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import pytest

import agent_trajviz as tv
from agent_trajviz.i18n import translate, validate_catalog
from agent_trajviz.insight.presenters.import_report import build_import_report_html, import_member_page_count
from agent_trajviz.insight.ui import raw_tab


def _member(name="parent.jsonl", *, status="included", records=0, digest=None):
    return {"id": "parent:" + name, "name": name, "role": "parent", "status": status,
            "records": records, "sha256": digest, "byte_size": None, "session_id": None,
            "parent_id": None, "reason": None}


def _report():
    return {
        "schema_version": 1,
        "adapter": {"id": "example", "version": None, "api_version": 1, "dialect": None},
        "source": {"format": "example", "sha256": None, "identity_basis": "loaded_snapshot", "container": "file"},
        "members": [_member()],
        "record_counts": {"read": 0, "normalized": 0, "skipped": None},
        "warnings": [], "unsupported_fields": [], "limitations": [],
        "capture_complete": None, "mapping_complete": None,
        "declarations": {"basis": "unspecified", "capabilities": [], "metadata": {}, "provenance": {}},
    }


class _HTML(HTMLParser):
    def __init__(self):
        super().__init__()
        self.tags = []
        self.text = []

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_data(self, data):
        self.text.append(data)


class _CanonicalRun:
    def __init__(self, report):
        self.report = report
        self.reads = 0
        self.steps = ()

    @property
    def import_report(self):
        self.reads += 1
        return copy.deepcopy(self.report)


def test_pack_load_uses_canonical_full_run_report_and_retains_copyable_json():
    report = _report()
    report["record_counts"]["normalized"] = 4312
    report["declarations"]["metadata"] = {"Original field": "Keep 原文 <literal>"}
    report["members"][0]["name"] = "canonical-member.jsonl"
    run = _CanonicalRun(report)
    shown = _CanonicalRun({"must": "not be used"})
    session = SimpleNamespace(run=run, shown=shown, raw={"name": "different-raw-member.jsonl"})
    packed = raw_tab.pack_load(session)
    assert run.reads == 1 and shown.reads == 0
    assert "canonical-member.jsonl" in packed["import_details_html"]
    assert "different-raw-member.jsonl" not in packed["import_details_html"]
    assert "4,312" in packed["import_details_html"]
    assert json.loads(packed["import_report_json"]) == report
    assert "Original field" in packed["import_report_json"] and "Keep 原文 <literal>" in packed["import_report_json"]
    assert "different-raw-member.jsonl" in packed["raw_json"]


def test_all_recorded_strings_are_escaped_without_links_or_executable_attributes():
    report = _report()
    attack = '</code><img src="x" onerror="steal()"><script>run()</script>'
    url = "https://example.invalid/private?token=recorded"
    report["adapter"].update(id=attack, version=attack, dialect=attack)
    report["source"].update(format=attack, container=attack)
    report["members"] = [_member(attack, digest=attack), _member(url, status="skipped", records=None)]
    report["members"][0]["reason"] = attack
    report["warnings"] = [attack]
    report["unsupported_fields"] = [attack]
    report["limitations"] = [attack]
    report["declarations"]["capabilities"] = [attack]
    before = copy.deepcopy(report)
    rendered = build_import_report_html(report)
    parsed = _HTML()
    parsed.feed(rendered)
    assert not {"a", "img", "script", "iframe", "object", "embed"}.intersection(tag for tag, _ in parsed.tags)
    assert all(not any(key.startswith("on") or key in {"src", "href"} for key in attrs)
               for _tag, attrs in parsed.tags)
    assert attack in "".join(parsed.text) and url in "".join(parsed.text)
    assert "&lt;img" in rendered and "&lt;script&gt;" in rendered
    assert report == before


def test_unknown_counts_and_hashes_do_not_become_zero_or_verified():
    report = _report()
    report["members"].append(_member("child.jsonl", status="skipped", records=None))
    report["members"][1]["reason"] = "No eligible session was recorded"
    rendered = build_import_report_html(report)
    assert "Source records read" in rendered and "Normalized steps" in rendered
    assert "Source records skipped" in rendered
    assert "<td>0</td>" in rendered  # An explicitly recorded empty member.
    assert 'data-tv-i18n-zh="未知"' in rendered
    assert "No eligible session was recorded" in rendered
    assert "Capture and mapping completeness are unknown" in rendered
    assert "not a fresh file-integrity check" in rendered
    assert "verified" not in rendered.lower()


def test_member_preview_pages_are_bounded_and_keep_full_report_counts():
    report = _report()
    report["members"] = [_member(f"member-{i:03}.jsonl", status="included" if i % 2 else "skipped")
                         for i in range(105)]
    run = _CanonicalRun(report)
    packed = raw_tab.pack_load(SimpleNamespace(run=run, raw={}))
    rendered = packed["import_details_html"]
    parsed = _HTML()
    parsed.feed(rendered)
    assert sum(tag == "tr" for tag, _ in parsed.tags) == 101  # Header plus 100 data rows.
    assert "Showing members 1–100 of 105" in rendered
    assert "Counts include every member" in rendered
    assert "member-099.jsonl" in rendered and "member-100.jsonl" not in rendered
    assert "52" in rendered and "53" in rendered
    assert any(attrs.get("role") == "region" and attrs.get("tabindex") == "0"
               and attrs.get("aria-label") == "Recorded source members" for _, attrs in parsed.tags)
    assert packed["import_report_page"]["value"] == 1
    assert packed["import_report_page"]["maximum"] == import_member_page_count(report) == 2
    assert packed["import_report_next"]["interactive"] and not packed["import_report_previous"]["interactive"]
    assert json.loads(packed["import_report_json"])["preview_only"]
    assert packed["import_report_prepare"]["interactive"] and not packed["import_report_export"]["interactive"]
    final = build_import_report_html(report, page=2)
    assert "Showing members 101–105 of 105" in final
    assert "member-099.jsonl" not in final
    assert "member-100.jsonl" in final and "member-104.jsonl" in final
    assert "52" in final and "53" in final
    assert len(report["members"]) == 105
    with pytest.raises(ValueError, match="invalid_import_member_page"):
        build_import_report_html(report, page=3)


def test_warning_preview_cap_keeps_all_notes_in_full_json():
    report = _report()
    report["warnings"] = [f"recorded warning {index}" for index in range(23)]
    rendered = build_import_report_html(report)
    assert "Showing 20 of 23 entries" in rendered
    assert "recorded warning 19" in rendered and "recorded warning 20" not in rendered
    assert len(report["warnings"]) == 23


def test_bilingual_labels_leave_recorded_member_and_declaration_text_literal():
    report = _report()
    report["members"][0]["name"] = "Summary"
    report["declarations"]["capabilities"] = ["Workflow"]
    rendered = build_import_report_html(report)
    assert 'data-tv-i18n-zh="适配器"' in rendered
    assert 'data-tv-i18n-zh="已跳过的成员"' in rendered
    assert 'data-tv-i18n-zh="源记录"' in rendered
    assert "<code>Summary</code>" in rendered and "<code>Workflow</code>" in rendered
    assert "Adapter declarations are not observed runtime evidence" in rendered
    validate_catalog()
    assert translate("Import details", "zh-CN") == "导入详情"
    assert translate("Full import report JSON", "zh-CN") == "完整导入报告 JSON"


def test_builtin_explanations_translate_without_changing_report_or_custom_notes():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}])
    report = run.import_report
    report["limitations"].append("Custom 原文 <literal>")
    before = copy.deepcopy(report)
    rendered = build_import_report_html(report)
    assert "保存的指纹并未重新与磁盘内容核对" in rendered
    assert "不支持字段列表为空" in rendered
    assert "每项元数据或来源声明最多为 1 MiB" in rendered
    assert "<code>Custom 原文 &lt;literal&gt;</code>" in rendered
    assert report == before


def test_empty_load_and_missing_run_clear_all_import_slots():
    empty = raw_tab.pack_load()
    assert set(empty) == {"raw_json", "import_details_html", "import_report_json", "field_evidence_summary",
                          "field_evidence_position", "field_evidence_details", "field_evidence_json", "raw_trajectory_export",
                          "raw_trajectory_prepare", "import_report_prepare", "import_report_export", "import_report_page",
                          "import_report_previous", "import_report_next", "import_report_go", "import_report_window",
                          "raw_masked_prepare", "raw_masked_export", "raw_masked_status"}
    assert empty["raw_json"] == empty["import_report_json"] == ""
    assert "Load a session to inspect" in empty["import_details_html"]
    for key in ("raw_trajectory_prepare", "import_report_prepare", "import_report_previous",
                "import_report_next", "import_report_go", "import_report_export", "raw_masked_prepare", "raw_masked_export"):
        assert not empty[key]["interactive"]
    assert empty["import_report_window"] == {}
    assert empty["raw_masked_status"] == ""
    missing_run = raw_tab.pack_load(SimpleNamespace(run=None, raw={"existing": "raw"}))
    assert missing_run["import_report_json"] == ""
    assert missing_run["import_details_html"] == empty["import_details_html"]


def test_failed_report_clears_json_and_uses_generic_unavailable_state():
    class Broken:
        steps = ()

        @property
        def import_report(self):
            raise ValueError("do not expose private adapter exception")

    failed = raw_tab.pack_load(SimpleNamespace(run=Broken(), raw={}))
    assert failed["import_report_json"] == ""
    assert not failed["import_report_prepare"]["interactive"]
    assert "Import details are unavailable" in failed["import_details_html"]
    assert "private adapter exception" not in failed["import_details_html"]


def test_details_and_full_json_are_closed_by_default_without_adding_a_tab():
    with gr.Blocks(analytics_enabled=False) as app:
        refs = raw_tab.layout()
    accordions = [block for block in app.blocks.values() if isinstance(block, gr.Accordion)]
    assert [(accordion.label, accordion.open) for accordion in accordions] == [
        ("Import details", False), ("Import report JSON", False),
        ("Field evidence", False), ("Selected step evidence JSON", False),
        ("Masked replay", False),
    ]
    tabs = [block for block in app.blocks.values() if isinstance(block, gr.Tab)]
    assert [tab.label for tab in tabs] == ["Raw Data"]
    assert isinstance(refs.import_report_json, gr.Code)  # Literal JSON text, not an HTML sink.
    assert refs.import_report_json.max_lines == 20
    assert refs.report_page.minimum == 1 and not refs.report_page.interactive
    assert not refs.report_prepare.interactive and not refs.trajectory_prepare.interactive
    assert set(raw_tab.load_slots(refs)) == set(raw_tab.pack_load())


def test_real_loaded_session_uses_identical_public_view_data():
    path = Path(__file__).parent / "fixtures" / "codearts_minimal.json"
    run = tv.load(path)
    report = run.view("import_report").data
    packed = raw_tab.pack_load(SimpleNamespace(run=run, raw=run.raw))
    assert json.loads(packed["import_report_json"]) == report == run.import_report
    assert report["record_counts"]["normalized"] == len(run.steps)
    assert "Import details are unavailable" not in packed["import_details_html"]


@pytest.mark.parametrize("value", [None, True, -1, "12"])
def test_invalid_or_unknown_presented_counts_do_not_become_measurements(value):
    report = _report()
    report["record_counts"].update(read=value, skipped=value)
    report["members"][0].update(records=value, byte_size=value)
    rendered = build_import_report_html(report)
    assert 'data-tv-i18n-zh="未知"' in rendered
    assert f"<td>{value}</td>" not in rendered
