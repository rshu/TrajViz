"""Very large imports keep every included member and still export.

Other evidence refers to included source members by id or name, so the import
report lists each one within its own budget. Skipped candidates and warnings
are bounded more tightly, and ``members_omitted`` counts any rows left out, so
``to_dict()``, ``views()`` and ``from_dict()`` never raise on a large import.
"""

from __future__ import annotations

import copy
import json
import zipfile
from types import SimpleNamespace

import jsonschema
import pytest

import agent_trajviz as tv
from agent_trajviz.insight.import_report import build_import_report, manifest_member, stamp_file_import
from agent_trajviz.insight.presenters.import_report import build_import_report_html
from test_claude_native import make_tree
from test_dsh_source_identity import _dsh_events
from test_import_manifest import _archive, _jsonl, _members
from test_import_report_ui import _member, _report
from test_pi_sessions import _header as _pi_header, _message as _pi_message
from test_view_schemas import _strict

_MIB = 1024 * 1024


def _exported_bounded_report(run):
    """The report after a portable export, every view and the strict view schema accept it."""
    document = run.to_dict()
    report = document["import_report"]
    assert report == run.import_report
    assert len(run.views()) == len(tv.VIEW_CATALOG)
    assert sum(member["status"] == "skipped" for member in report["members"]) <= 1_000
    assert sum(member["status"] == "included" for member in report["members"]) <= 5_000
    assert tv.Trajectory.from_dict(document).import_report == report
    view = run.view("import_report").to_dict()
    jsonschema.Draft202012Validator(_strict(tv.view_schema("import_report"))).validate(view)
    return report


def test_claude_legacy_siblings_beyond_report_limit_still_export(tmp_path):
    parent, _child = make_tree(tmp_path / "proj")
    # Old Claude versions kept every session's agent logs in the project folder.
    # As unbounded member rows, 9,200 inspected siblings exceed 100,000 JSON items.
    unrelated = _jsonl([{"type": "user", "sessionId": "other", "message": {"role": "user", "content": "unrelated"}}])
    for index in range(9_200):
        (tmp_path / "proj" / f"agent-o{index}.jsonl").write_bytes(unrelated)
    run = tv.load(parent)
    report = _exported_bounded_report(run)
    members = _members(run)
    assert members["session-1.jsonl"]["status"] == "included"
    assert members["session-1/subagents/agent-a.jsonl"]["status"] == "included"
    skipped = [member for member in report["members"] if member["status"] == "skipped"]
    assert {member["reason"] for member in skipped} == {"unrelated_session"}
    assert report["members_omitted"]["included"] == 0
    assert len(skipped) + report["members_omitted"]["skipped"] == 9_200
    assert report["record_counts"]["read"] == 9  # Every included record, not only listed rows.
    assert f"lists {len(report['members']):,} of 9,202 inspected source members" in report["warnings"][-1]


def test_claude_zip_parent_candidates_beyond_report_limit_still_export(tmp_path):
    parent, child = make_tree(tmp_path / "native")
    members = {f"notes/n{index}.jsonl": b'{"type":"debug"}\n' for index in range(9_200)}
    members.update({"session-1.jsonl": parent.read_bytes(), "session-1/subagents/agent-a.jsonl": child.read_bytes()})
    run = tv.load(_archive(tmp_path / "claude.zip", members))
    report = _exported_bounded_report(run)
    rows = {member["name"]: member for member in report["members"]}
    assert rows["claude.zip"]["role"] == "container"
    assert rows["session-1.jsonl"]["status"] == rows["session-1/subagents/agent-a.jsonl"]["status"] == "included"
    rejected = [member for member in report["members"] if member["status"] == "skipped"]
    assert {(member["role"], member["reason"]) for member in rejected} == {("parent", "not_native_session")}
    assert report["members_omitted"] == {"included": 0, "skipped": 9_200 - len(rejected)}
    assert report["record_counts"]["read"] == 9


def test_pi_zip_with_many_debug_members_keeps_the_session_row(tmp_path):
    source = tmp_path / "pi.zip"
    with zipfile.ZipFile(source, "w") as archive:
        for index in range(9_200):  # Inspected and recorded before the only session.
            archive.writestr(f"debug/d{index}.jsonl", b'{"type":"debug"}\n')
        archive.writestr("zz/session.jsonl", _jsonl([_pi_header(), _pi_message("answer", None, "Answer", total=10)]))
    run = tv.load(source)
    assert run.format == "pi" and run.metrics["tokens"]["total"] == 10
    report = _exported_bounded_report(run)
    rows = report["members"]
    assert (rows[0]["role"], rows[0]["name"]) == ("container", "pi.zip")
    assert (rows[-1]["role"], rows[-1]["name"], rows[-1]["status"]) == ("parent", "zz/session.jsonl", "included")
    assert report["members_omitted"] == {"included": 0, "skipped": 9_200 - (len(rows) - 2)}
    assert report["record_counts"]["read"] == 2
    assert tv.export_json(run, tmp_path / "export")


def _stamped_report(members):
    raw = {}
    stamp_file_import(raw, format_id="example", source_path="example.jsonl", source_sha=None, members=members)
    return build_import_report(SimpleNamespace(raw=raw, format="example", steps=[], warnings=()))


def test_bounded_member_rows_keep_included_first_in_source_order():
    included = {5, 1_150}
    members = [manifest_member(f"m{index:04}.jsonl", "child", records=1,
                               status="included" if index in included else "skipped",
                               reason=None if index in included else "unrelated_session")
               for index in range(1_200)]
    report = _stamped_report(members)
    kept = sorted({*included, *[index for index in range(1_200) if index not in included][:1_000]})
    assert [member["name"] for member in report["members"]] == [f"m{index:04}.jsonl" for index in kept]
    assert report["members_omitted"] == {"included": 0, "skipped": 198}
    assert report["record_counts"]["read"] == 2

    # Long names reach the byte budget before the row limit; every member is still counted.
    wide = [manifest_member(f"{index:04}-" + "n" * 4096 + ".jsonl", "child", records=1) for index in range(1_100)]
    report = _stamped_report(wide)
    listed = report["members"]
    assert 0 < len(listed) < 1_000
    assert len(json.dumps(listed, ensure_ascii=True)) <= 4 * 1024 * 1024 + 2 * len(listed)
    assert listed == wide[:len(listed)]
    assert report["members_omitted"] == {"included": 1_100 - len(listed), "skipped": 0}
    assert report["record_counts"]["read"] == 1_100


def _wide_name(index, width=4_096, prefix="m"):
    """A unique member name of exactly *width* characters."""
    head, tail = f"{prefix}{index:04}-", ".jsonl"
    return head + "n" * (width - len(head) - len(tail)) + tail


def _skipped(name):
    return manifest_member(name, "child", records=1, status="skipped", reason="unrelated_session")


def test_included_members_beyond_1000_are_all_listed():
    members = [_skipped(f"m{index:04}.jsonl") if index % 2 else manifest_member(f"m{index:04}.jsonl", "child", records=1)
               for index in range(3_000)]
    included = [member for member in members if member["status"] == "included"]
    skipped = [member for member in members if member["status"] == "skipped"]
    report = _stamped_report(members)
    listed = report["members"]
    assert [member for member in listed if member["status"] == "included"] == included
    assert [member for member in listed if member["status"] == "skipped"] == skipped[:1_000]
    first_skipped = {member["id"] for member in skipped[:1_000]}
    assert listed == [member for member in members if member["status"] == "included" or member["id"] in first_skipped]
    assert report["members_omitted"] == {"included": 0, "skipped": 500}
    assert report["record_counts"]["read"] == 1_500
    assert report["warnings"][-1].startswith("The import report lists 2,500 of 3,000 inspected source members")


def test_included_member_cap_degrades_without_raising():
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}])
    members = [manifest_member(f"m{index:04}.jsonl", "child", records=1) for index in range(5_200)]
    stamp_file_import(run.raw, format_id="custom", source_path="example.jsonl", source_sha=None, members=members)
    report = run.import_report
    assert report["members"] == members[:5_000]
    assert report["members_omitted"] == {"included": 200, "skipped": 0}
    assert report["record_counts"]["read"] == 5_200
    assert run.to_dict()["import_report"] == report
    assert len(run.views()) == len(tv.VIEW_CATALOG)
    view = run.view("import_report").to_dict()
    jsonschema.Draft202012Validator(_strict(tv.view_schema("import_report"))).validate(view)
    assert tv.Trajectory.from_dict(run.to_dict()).import_report == run.import_report


def test_wide_included_rows_use_the_included_byte_budget():
    members = [manifest_member(_wide_name(index), "child", records=1) for index in range(1_100)]
    report = _stamped_report(members)
    listed = report["members"]
    assert 0 < len(listed) < 1_100
    assert listed == members[:len(listed)]
    # Above the 2 MiB that skipped rows get: included rows have their own budget.
    assert 3 * _MIB < len(json.dumps(listed, ensure_ascii=True)) <= 4 * _MIB + 2 * len(listed)
    assert report["members_omitted"] == {"included": 1_100 - len(listed), "skipped": 0}
    assert report["record_counts"]["read"] == 1_100


def test_dsh_sibling_tree_with_1100_children_lists_every_child(tmp_path, monkeypatch):
    monkeypatch.delenv("TRAJVIZ_DSH_EXPORT_ROOT", raising=False)
    export = tmp_path / "tree"
    root, child = _dsh_events("Many children")
    export.mkdir()
    (export / "session.jsonl").write_bytes(_jsonl(root))
    for index in range(1_100):
        events = copy.deepcopy(child)
        events[0]["id"] = f"c{index:04}"
        path = export / "subagents" / f"c{index:04}" / "session.jsonl"
        path.parent.mkdir(parents=True)
        path.write_bytes(_jsonl(events))
    run = tv.load(export / "session.jsonl")
    report = run.import_report
    assert "members_omitted" not in report
    assert len(report["members"]) == 1_101
    assert {member["status"] for member in report["members"]} == {"included"}
    assert set(_members(run)) == {"session.jsonl", *(f"subagents/c{index:04}/session.jsonl" for index in range(1_100))}
    assert run.to_dict()["import_report"] == report
    assert len(run.views()) == len(tv.VIEW_CATALOG)


def test_wide_skipped_rows_stop_at_the_skipped_byte_budget():
    members = [_skipped(_wide_name(index)) for index in range(1_500)]
    report = _stamped_report(members)
    listed = report["members"]
    assert 0 < len(listed) < 1_000
    assert listed == members[:len(listed)]
    assert len(json.dumps(listed, ensure_ascii=True)) <= 2 * _MIB + 2 * len(listed)
    # The next row would not have fit, so the omitted count is exact.
    assert sum(len(json.dumps(member, ensure_ascii=True)) for member in members[:len(listed) + 1]) > 2 * _MIB
    assert report["members_omitted"] == {"included": 0, "skipped": 1_500 - len(listed)}


@pytest.mark.parametrize("case", ["nodes", "bytes"])
def test_worst_case_member_and_warning_budgets_fit_one_report(case):
    if case == "nodes":  # The most rows and warnings: about 67,000 JSON nodes.
        included = [manifest_member(f"i{index:09}", "child", records=1) for index in range(6_000)]
        skipped = [_skipped(f"s{index:09}") for index in range(9_200)]
        warnings = [f"w{index}" for index in range(120_000)]
    else:  # The widest rows and warnings: about 7 MiB.
        included = [manifest_member(_wide_name(index, 700), "child", records=1) for index in range(6_000)]
        skipped = [_skipped(_wide_name(index, prefix="s")) for index in range(1_500)]
        warnings = [f"{index:04}" + "w" * 1_996 for index in range(600)]
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}], warnings=warnings)
    stamp_file_import(run.raw, format_id="custom", source_path="example.jsonl", source_sha=None,
                      members=included + skipped)
    document = run.to_dict()
    assert document["warnings"] == warnings
    report = document["import_report"]
    omitted = report["members_omitted"]
    assert len(report["members"]) + omitted["included"] + omitted["skipped"] == len(included) + len(skipped)
    assert len(json.dumps(report, ensure_ascii=True)) <= 8 * _MIB
    assert len(run.views()) == len(tv.VIEW_CATALOG)
    assert tv.Trajectory.from_dict(document).import_report == report == run.import_report


def test_report_without_omissions_has_no_members_omitted(tmp_path):
    run = tv.load(make_tree(tmp_path)[0])
    report = run.import_report
    assert "members_omitted" not in report
    assert not any("inspected source members" in warning for warning in report["warnings"])
    assert run.to_dict()["import_report"] == report


@pytest.mark.parametrize("kind", ["many", "long"])
def test_report_copy_of_warnings_is_bounded(kind):
    warnings = [f"recorded warning {index}" for index in range(120_000)] if kind == "many" else ["x" * 9_000_000]
    run = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect"}], warnings=warnings)
    document = run.to_dict()
    assert document["warnings"] == warnings  # The trajectory keeps every warning.
    report = document["import_report"]
    *listed, note = report["warnings"]
    assert len(listed) <= 1_000 and listed == warnings[:len(listed)]
    omitted = len(warnings) - len(listed)
    assert note == (f"{omitted:,} further import warning{'s are' if omitted != 1 else ' is'} omitted "
                    "from this report; the trajectory keeps every warning.")
    assert len(run.views()) == len(tv.VIEW_CATALOG)
    assert tv.Trajectory.from_dict(document).import_report == report == run.import_report


@pytest.mark.parametrize("listed,omitted,shown", [
    (1_000, {"included": 0, "skipped": 8_202}, 100),
    (40, {"included": 3, "skipped": 7}, 40),  # A byte-limited list can be shorter than the preview.
])
def test_omitted_members_count_in_totals_and_note(listed, omitted, shown):
    report = _report()
    report["members"] = [_member(f"member-{i:04}.jsonl", status="included" if i < 2 else "skipped")
                         for i in range(listed)]
    report["members_omitted"] = omitted
    rendered = build_import_report_html(report)
    total = listed + omitted["included"] + omitted["skipped"]
    notice = f"The report retains {listed:,} of {total:,} member rows within its size limit."
    assert notice in rendered and f"报告保留 {total:,} 个成员中的 {listed:,} 行" in rendered
    if shown < listed:
        assert f"Showing members 1–{shown:,} of {listed:,}" in rendered
        next_page = build_import_report_html(report, page=2)
        assert f"Showing members {shown + 1:,}–{min(shown * 2, listed):,} of {listed:,}" in next_page
        assert notice in next_page
    assert "retains all rows" not in rendered
    assert f"Included members</span></strong>: {2 + omitted['included']:,}</div>" in rendered
    assert f"Skipped members</span></strong>: {listed - 2 + omitted['skipped']:,}</div>" in rendered
