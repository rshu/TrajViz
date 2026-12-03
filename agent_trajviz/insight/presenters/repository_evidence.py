"""Render repository and verification rows with exact Workflow links."""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import text

_CSS = """
.repository-evidence-wrap{min-width:0}
.repository-evidence-scroll{overflow-x:auto;min-width:0;margin-bottom:12px}
.repository-evidence-wrap table{width:100%;border-collapse:collapse;text-align:left}
.repository-evidence-wrap th,.repository-evidence-wrap td{
    padding:7px 9px;vertical-align:top;border-bottom:1px solid #dbe2ee;overflow-wrap:anywhere
}
.repository-evidence-wrap td:first-child{min-width:180px}
.repository-evidence-wrap caption{font-weight:700;text-align:left;padding:8px 0}
.repository-evidence-wrap code{white-space:pre-wrap;overflow-wrap:anywhere}
.repository-evidence-wrap pre{max-height:10rem;overflow:auto;white-space:pre-wrap;margin:6px 0}
.repository-evidence-wrap .repository-evidence-note{color:#475569;font-size:13px}
.repository-evidence-wrap a{white-space:nowrap}
"""


def _code(value: object, limit: int = 320) -> str:
    if value is None or value == "":
        return "—"
    original = str(value)
    preview = original[:limit] + ("…" if len(original) > limit else "")
    return "<code>" + html.escape(preview) + "</code>"


def _reference(reference: object, label: str) -> str:
    position = reference.get("step_position") if isinstance(reference, Mapping) else None
    if type(position) is not int or position < 0:
        return ""
    return f"<a href='#tv-position-{position}'>" + text(label, position=position) + "</a>"


def _source_links(row: Mapping[str, Any]) -> str:
    links = [_reference(row.get("source_ref"), "Call position {position}"),
             _reference(row.get("result_source_ref"), "Result position {position}")]
    return "<br>".join(link for link in links if link) or "—"


def _owner(row: Mapping[str, Any]) -> str:
    task = row.get("task")
    if not task:
        return text("Unassigned request")
    return _reference(task["prompt_ref"], "Request at position {position}")


def _table(caption: str, headings: tuple[str, ...], rows: list[tuple[str, ...]]) -> str:
    titles = "".join(f"<th scope='col'>{text(label)}</th>" for label in headings)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return ("<div class='repository-evidence-scroll' tabindex='0'><table><caption>" + text(caption)
            + f"</caption><thead><tr>{titles}</tr></thead><tbody>{body}</tbody></table></div>")


_ACTIONS = {"edit": "Edit", "write": "Write", "patch": "Patch"}
_RESULTS = {"succeeded": "Success recorded", "failed": "Failure recorded", "unknown": "Result unknown"}
_TEST_RESULTS = {"passed": "Passed", "failed": "Failed", "skipped": "Skipped",
                 "error": "Error", "not_run": "Not run"}
_FAILING = frozenset({"failed", "error"})
_REVISION_REASONS = {
    "workspace_dirty": "The recorded worktree was dirty.",
    "workspace_state_unknown": "Worktree cleanliness was not recorded.",
    "workspace_identity_missing": "The recording does not identify the workspace.",
    "revision_not_exact_object_id": "The recording gives a revision name or an abbreviated ID.",
    "result_not_linked": "A matching recorded result is unavailable.",
}


def _fragment(fragment: Mapping[str, Any]) -> str:
    old = fragment.get("old_text")
    new = fragment.get("new_text")
    parts = ["<details><summary>", text("Recorded change fragment"), "</summary>"]
    if fragment.get("path"):
        parts.extend(("<p>", _code(fragment["path"]), "</p>"))
    if old is not None:
        parts.extend(("<strong>", text("Before"), "</strong><pre>", _code(old), "</pre>"))
    if new is not None:
        parts.extend(("<strong>", text("After"), "</strong><pre>", _code(new), "</pre>"))
    if not fragment.get("complete") or fragment.get("preview_truncated") or any(
        isinstance(value, str) and len(value) > 320 for value in (old, new)
    ):
        parts.extend(("<p>", text("Fragment preview is incomplete."), "</p>"))
    parts.append("</details>")
    return "".join(parts)


def _change_row(row: Mapping[str, Any]) -> tuple[str, ...]:
    subject = [text(_ACTIONS.get(row.get("action"), "Recorded change"))]
    subject.extend(_code(path) for path in row.get("paths", [])[:3])
    for rename in row.get("renames", [])[:3]:
        subject.append(_code(rename["from_path"]) + " → " + _code(rename["to_path"]))
    subject.extend(_fragment(fragment) for fragment in row.get("fragments", [])[:2])
    if row.get("paths_truncated") or row.get("fragments_truncated") or len(row.get("fragments", [])) > 2 or len(row.get("paths", [])) > 3:
        subject.append(text("Some recorded detail is outside this preview."))
    result = text(_RESULTS.get(row.get("status"), "Result unknown"))
    if row.get("inverse_fragment_of"):
        result += "<br>" + text("Inverse of an earlier recorded fragment")
    return "<br>".join(subject), result, _owner(row), _source_links(row)


def _test_facts(row: Mapping[str, Any]) -> str:
    process = row["process"]
    code = process.get("exit_code")
    results = [text("Exit code {code}", code=code) if type(code) is int else text("Exit code not recorded")]
    status = process.get("recorded_status")
    if type(code) is not int and isinstance(status, str) and status:
        # The call's own status, not a test result: Claude Code records a
        # pytest usage error as a successful call.
        results.append(text("Recorded tool status: {status}", status=status))
    summary = row["summary"]
    counts = summary.get("counts") or {}
    if summary.get("status") == "reported" and counts:
        # A unittest runner total also counts skipped tests and failed imports
        # and leaves passes unknown, so the execution count derived from it is
        # shown separately; pytest outcome counts already imply theirs.
        executed = counts.get("executed")
        if executed == 0:
            results.append(text("No tests executed"))
        elif "total" in counts and type(executed) is int and executed > 0:
            results.append(text("{count} executed", count=executed))
        for key, label in (("total", "Runner total: {count} (including skipped)"),
                           ("passed", "{count} passed"), ("failed", "{count} failed"),
                           ("errors", "{count} errors"), ("skipped", "{count} skipped"),
                           ("xfailed", "{count} expected failures"), ("xpassed", "{count} unexpected passes"),
                           ("expected_failures", "{count} expected failures"),
                           ("unexpected_successes", "{count} unexpected passes")):
            if type(counts.get(key)) is int and counts[key] > 0:
                results.append(text(label, count=counts[key]))
    elif summary.get("reason") == "conflicting_summary_and_tests":
        results.append(text("The runner summary conflicts with explicit test records."))
    elif summary.get("reason") == "conflicting_recorded_tests":
        results.append(text("Recorded test details conflict."))
    else:
        results.append(text("Runner summary not attributable"))
    tests = row["typed_tests"]
    if tests.get("status") == "recorded":
        total = tests["total_results"]
        label = text("{count} explicit test records", count=total)
        # Failures and errors come first (a stable sort keeps recorded order).
        named = sorted(tests["results"], key=lambda item: item["status"] not in _FAILING)[:5]
        if named:
            items = "".join("<li>" + _code(item["test_id"]) + " · " + text(_TEST_RESULTS[item["status"]]) + "</li>"
                            for item in named)
            more = "<p>" + text("{count} more test records", count=total - len(named)) + "</p>" if total > len(named) else ""
            label = f"<details><summary>{label}</summary><ul>{items}</ul>{more}</details>"
        results.append(label)
        if summary.get("status") != "reported":
            # Every retained typed result; beyond the retention cap the count is a lower bound.
            failed = sum(item["status"] in _FAILING for item in tests["results"])
            if failed:
                results.append(text("Recorded failures or errors · at least {count}" if tests.get("truncated_results")
                                    else "Recorded failures or errors · {count}", count=failed))
    return "<br>".join(results)


def _revision_facts(row: Mapping[str, Any]) -> str:
    revision = row["revision_binding"]
    if revision["status"] == "recorded_clean_revision":
        revision_label = text("Recorded clean revision") + "<br>" + _code(revision.get("revision"))
    elif revision["status"] == "conflicting":
        revision_label = text("Conflicting recorded revision state")
    else:
        revision_label = text("Revision not established")
        reasons = [_REVISION_REASONS[code] for code in revision["reason_codes"] if code in _REVISION_REASONS]
        if reasons:
            revision_label += "<br>" + text(reasons[0])
    return revision_label


def _test_row(row: Mapping[str, Any]) -> tuple[str, ...]:
    return _code(row["command"]), _test_facts(row), _revision_facts(row), _owner(row), _source_links(row)


def render_repository_evidence(report: Mapping[str, Any]) -> str:
    window = report["window"]
    changes = report["changes"]["rows"]
    tests = report["verification"]["rows"]
    # The window counts pageable rows; the headline counts every scanned
    # attempt. Rows or steps beyond a limit add the limit note below.
    parts = ["<style>", _CSS, "</style><section class='repository-evidence-wrap'><p>",
             text("{changes} recorded changes · {tests} recorded tests",
                  changes=report["changes"]["coverage"]["change_attempts"],
                  tests=report["verification"]["scope"]["total_rows"]), "</p>"]
    if changes:
        parts.append(_table("Recorded change evidence",
                            ("Target and change", "Recorded result", "Request", "Workflow evidence"),
                            [_change_row(row) for row in changes]))
    if tests:
        parts.append(_table("Recorded verification evidence",
                            ("Command", "Process and test evidence", "Revision evidence", "Request", "Workflow evidence"),
                            [_test_row(row) for row in tests]))
    if not changes and not tests:
        empty = ("No evidence rows at this offset." if window["offset"]
                 else "No recorded changes or tests in this session.")
        parts.extend(("<p role='status'>", text(empty), "</p>"))
    else:
        parts.extend(("<p class='repository-evidence-note'>",
                      text("Edit fragments describe recorded changes. Test state identifies a revision only when the recording supplies compatible clean-workspace evidence."),
                      "</p>"))
    if tests:
        parts.extend(("<p class='repository-evidence-note'>",
                      text("No independent evaluator result was supplied."), "</p>"))
    if any(section.get("coverage", {}).get("rows_truncated") or section.get("scope", {}).get("rows_truncated")
           or "source_steps_truncated" in section.get("coverage", {}).get("unavailable", [])
           for section in (report["changes"], report["verification"])):
        parts.extend(("<p class='repository-evidence-note'>",
                      text("This view reached its recorded evidence limit."), "</p>"))
    parts.append("</section>")
    return "".join(parts)
