"""The public API end to end from an installed wheel without extras.

CI runs this on each operating system the package declares (the test suite
itself runs on Linux and macOS): every fixture format loads, every view is
JSON, an export reloads to the same views, runs compare, schemas and the
command line work.
"""

from __future__ import annotations

import os
import json
import subprocess
import sysconfig
import tempfile
from pathlib import Path

import agent_trajviz as tv

FIXTURES = Path(__file__).resolve().parents[2] / "tests" / "fixtures"
RUNS = [FIXTURES / "otlp" / "manifest.json", FIXTURES / "codearts_minimal.json",
        FIXTURES / "cursor_minimal.json", FIXTURES / "dsh_native_v4" / "root" / "session.v4.jsonl",
        *sorted((FIXTURES / "native_claude_code").glob("*.jsonl"))]


def _views(run: tv.Trajectory) -> dict[str, str]:
    return {vid: view.to_json() for vid, view in run.views().items()}


def main() -> None:
    assert len(RUNS) >= 5, RUNS
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp).resolve()
        loaded = []
        for path in RUNS:
            run = tv.load(path)
            tv.export_json(run, out / path.stem)
            assert _views(tv.load(out / path.stem / "trajectory.json")) == _views(run), path
            loaded.append(run)
        reference, compared = loaded[-2], loaded[-1]
        for view in tv.comparison_views(tv.compare(reference, compared)).values():
            view.to_json()
        group = tv.compare_runs(loaded[-2:] + [out / "missing.json"])
        assert [bool(row["error"]) for row in group["rows"]] == [False, False, True], group["rows"]
        made = tv.Trajectory.from_steps([
            {"role": "user", "text_preview": "Fix the test"},
            {"role": "assistant", "tokens": {"input": 10, "output": 5},
             "tool_calls": [{"tool_name": "bash", "input": {"command": "pytest"}, "error": "exit 1"}]},
        ])
        assert made.view("tool_usage").data["tools"][0]["calls"] == 1
        assert set(tv.VIEW_CATALOG) <= set(tv.view_schemas())
        capture = loaded[0]
        assert capture.format == "otlp" and capture.metrics["tokens"]["total"] == 57
        selected = tv.list_sessions(RUNS[0])[0]["id"]
        assert tv.load(RUNS[0], format="otlp", session_id=selected).sha256 == capture.sha256
        assert capture.view("data_quality").data["source"] == "otlp"

        scripts = Path(sysconfig.get_path("scripts"))
        command = str(scripts / ("agent-trajviz.exe" if os.name == "nt" else "agent-trajviz"))
        subprocess.run([command, "--json", str(RUNS[0]), "-o", str(out / "cli")], check=True, capture_output=True)
        assert len(list((out / "cli").glob("*.json"))) == len(tv.VIEW_CATALOG) + 2
        subprocess.run([command, "--schemas", str(out / "schemas")], check=True, capture_output=True)
        assert len(list((out / "schemas").glob("*.schema.json"))) == len(tv.view_schemas())
        library_command = str(scripts / ("agent-trajviz-library.exe" if os.name == "nt" else "agent-trajviz-library"))
        database = out / "catalog.sqlite"

        def library_cli(*arguments: str):
            result = subprocess.run([library_command, "--db", str(database), *arguments], check=True,
                                    capture_output=True, text=True, encoding="utf-8")
            envelope = json.loads(result.stdout)
            assert envelope["ok"] and envelope["schema_version"] == 1 and not result.stderr
            return envelope["data"]

        source = out / "library-source.json"
        source.write_text(json.dumps(tv.Trajectory.from_steps([
            {"role": "user", "parts": [{"type": "text", "text": "Local library 中文 smoke"}]},
            {"role": "assistant", "tokens": {"total": 12}, "parts": [{"type": "text", "text": "Recorded answer"}]},
        ], format="opencode").to_dict()), encoding="utf-8")
        library_cli("init")
        library_cli("add-files", str(source), "--index-text")
        assert library_cli("refresh")["counts"]["ready"] == 1
        [entry] = library_cli("search", "中文")["items"]
        reopened = library_cli("open", entry["entry_id"], "--revision", entry["revision"])
        assert len(reopened["steps"]) == 2
    print(f"core smoke passed: {len(RUNS)} runs, {len(tv.VIEW_CATALOG)} views each")


if __name__ == "__main__":
    main()
