"""Show proposed observations and separate facts from linked recorded checks."""
from __future__ import annotations

from collections.abc import Mapping
import html
from typing import Any

from ...i18n import text
from .repository_evidence import _revision_facts, _test_facts
from .workflow_diagnostics import _links

ACTION_TITLES = {
    "review_search_scope": "Review search scope",
    "inspect_failure_prerequisites": "Inspect failure prerequisites",
}


def _recorded_check(link: Mapping[str, Any], epoch: str | None) -> str:
    check = link["verification"]
    title = ("Related recorded check" if link["status"] == "recorded_check_observed"
             else "Related recorded attempt")
    command = html.escape(check["command"][:240])
    refs = [ref for ref in (check["source_ref"], check["result_source_ref"]) if ref is not None]
    return ("<li><strong>" + text(title) + "</strong> · <code>" + command + "</code><br>"
            + _test_facts(check) + "<br>" + _revision_facts(check) + "<br>" + _links(refs, epoch) + "</li>")


def _experiment_pair(experiment: Mapping[str, Any], epoch: str | None) -> str:
    before, after = experiment["baseline"], experiment["candidate"]
    command = html.escape(before["command"][:240])
    return ("<details open><summary>" + text("Reviewer-linked recorded experiment") + "</summary><p><code>"
            + command + "</code></p><p><strong>" + text("Baseline observed check") + "</strong><br>"
            + _test_facts(before) + "<br>" + _links([before["source_ref"], before["result_source_ref"]], epoch)
            + "</p><p><strong>" + text("Candidate observed check") + "</strong><br>" + _test_facts(after)
            + "<br>" + text("Candidate intervention {intervention} · Check {check} · Result {result}",
                            intervention=experiment["intervention_source_ref"]["step_position"],
                            check=after["source_ref"]["step_position"], result=after["result_source_ref"]["step_position"])
            + "</p><p>" + text("The reviewer selected the intervention step. Its causal effect remains unmeasured.")
            + "</p></details>")


def render_recommendations(report: Mapping[str, Any], *, epoch: str | None = None) -> str:
    parts = ["<section class='tv-proposed-checks' style='min-width:0;overflow-wrap:anywhere'>"]
    if not report["rows"]:
        parts.extend(("<p role='status'>", text("No suggested checks on this page."), "</p>"))
    for row in report["rows"]:
        preview = row["recorded_preview"]
        literal = "<p><code>" + html.escape(preview[:240]) + "</code></p>" if preview else ""
        parts.extend(("<article style='margin:12px 0'><h3>", text(ACTION_TITLES[row["action_code"]]), "</h3>",
                      literal, "<p>", text(row["proposal_text"]), "</p><p>", text("Check not run · Effect unmeasured"),
                      " · ", _links(row["source_refs"], epoch), "</p><details><summary>",
                      text("Acceptance observations"), "</summary><ul>"))
        parts.extend("<li>" + text(item["expected"]) + "</li>" for item in row["acceptance_plan"]["observations"])
        parts.extend(("</ul><p>", text(row["expected_effect_hypothesis"]["text"]), "</p></details>"))
        if row["validation"]["observations"]:
            parts.extend(("<p>", text("Reviewer-linked checks from this recording"), "</p><ul>"))
            parts.extend(_recorded_check(link, epoch) for link in row["validation"]["observations"][:6])
            parts.append("</ul>")
            omitted = len(row["validation"]["observations"]) - 6
            if omitted > 0:
                parts.extend(("<p>", text("{count} more related checks", count=omitted), "</p>"))
        if row.get("experiment"):
            parts.append(_experiment_pair(row["experiment"], epoch))
        parts.append("</article>")
    parts.append("</section>")
    return "".join(parts)
