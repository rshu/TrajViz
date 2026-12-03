"""Walk through qualified branches and their task ledger in the served app."""
from __future__ import annotations

import json
import re
import zipfile

from gradio_client import Client

from test_agent_branch_provenance import FIXTURES, _overlapping_launches, _save
from test_atif_workflow_spawn import _document, _launch, _step
from test_tasks_workflow_http import _call, _download, _load, tasks_dashboard as tasks_dashboard


def _branches(client):
    html = client.predict(False, api_name="/execution_evidence_inspect")
    branch_table = html.split("Captured branch evidence", 1)[1].split("</table>", 1)[0]
    return branch_table.split("<tbody>", 1)[1].split("</tbody>", 1)[0]


def test_served_native_claude_has_only_the_captured_child(tasks_dashboard, tmp_path):
    client = Client(tasks_dashboard.local_url, verbose=False)
    family = tmp_path / "native-claude-family.zip"
    fixture_dir = FIXTURES / "claude_current"
    with zipfile.ZipFile(family, "w") as archive:
        for member in sorted(fixture_dir.rglob("*.jsonl")):
            archive.write(member, member.relative_to(fixture_dir))
    _load(tasks_dashboard, client, family)
    branch_rows = _branches(client)
    assert branch_rows.count("<tr>") == 1
    assert 'href="#tv-position-1"' in branch_rows
    assert ">Captured<" in branch_rows and ">Resolved<" in branch_rows


def test_served_atif_distinguishes_missing_ambiguous_and_live_launches(tasks_dashboard, tmp_path):
    app = tasks_dashboard
    client = Client(app.local_url, verbose=False)
    missing = _save(tmp_path / "missing.json", _document("root", [_step(1, "user"), _launch(2, "not-captured")]))
    loaded = _load(app, client, missing)
    # The valid ATIF capture has no usage. A chart should stay empty rather
    # than blocking the dashboard load or converting availability to zero.
    usage = json.loads(loaded["Token Breakdown by Agent"]["plot"])
    assert not usage["data"]
    assert "No recorded token totals." in usage["layout"]["annotations"][0]["text"]
    branch_rows = _branches(client)
    assert "not-captured" in branch_rows and ">Missing<" in branch_rows
    assert 'href="#tv-position-1"' in branch_rows
    ambiguous = _save(tmp_path / "ambiguous.json", _overlapping_launches(False))
    loaded = _load(app, client, ambiguous)
    assert "not-captured" not in loaded["execution-evidence-result"]
    branch_rows = _branches(client)
    assert "not-captured" not in branch_rows and ">Ambiguous<" in branch_rows
    assert "No captured terminal observation" in branch_rows and 'href="#tv-position-' not in branch_rows
    _, _, report = _download(app, client)
    assert report["data"]["unassigned_usage"]["tokens"] == 11
    live = _save(tmp_path / "live.json", _overlapping_launches(True))
    _load(app, client, live)
    branch_rows = _branches(client)
    assert ">Resolved<" in branch_rows and "Copied steps excluded" in branch_rows
    assert 'href="#tv-position-3"' in branch_rows and 'href="#tv-position-1"' not in branch_rows
    [epoch] = re.findall(r'data-execution-epoch="([^"]+)"', branch_rows)
    intent = {"epoch": epoch, "request_id": 1, "kind": "position", "value": 3}
    navigation = _call(app, client, "navigate", {"wf-navigation-request": json.dumps(intent)})
    assert 'data-step-position="3"' in navigation["wf-window"]
    assert "Recorded row 4" in navigation["wf-detail-panel"]
    _, _, report = _download(app, client)
    data = report["data"]
    assert [task["usage"]["tokens"] for task in data["tasks"]] == [0, 16]
    assert data["unassigned_usage"]["tokens"] == 0 and data["usage"]["tokens"] == 16
