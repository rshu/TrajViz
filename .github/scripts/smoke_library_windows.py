"""Exercise the installed core-only library on actual Windows filesystem APIs."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import sysconfig
import tempfile

import agent_trajviz as tv
from agent_trajviz.library import LibraryError, SessionLibrary


def main() -> None:
    assert os.name == "nt", "This check must execute on a real Windows runner."
    with tempfile.TemporaryDirectory(prefix="trajviz-library-windows-") as temporary:
        base = Path(temporary).resolve()
        selected, outside = base / "selected", base / "outside"
        selected.mkdir()
        outside.mkdir()
        native = selected / "native.json"
        native.write_text(json.dumps({
            "schema_version": "ATIF-v1.8", "trajectory_id": "root", "session_id": "windows-native",
            "agent": {"name": "synthetic-agent", "version": "1", "model_name": "recorded-model"},
            "steps": [{"step_id": 1, "source": "user", "message": "Native evidence 中文"},
                      {"step_id": 2, "source": "agent", "message": "Recorded answer", "llm_call_count": 1,
                       "metrics": {"prompt_tokens": 10, "completion_tokens": 2, "cached_tokens": 4}}],
        }, ensure_ascii=False), encoding="utf-8")
        portable = selected / "portable.json"
        portable.write_text(json.dumps(tv.load(native).to_dict(), ensure_ascii=False), encoding="utf-8")
        originals = {path: path.read_bytes() for path in (native, portable)}
        db = base / "catalog.sqlite"
        with SessionLibrary(db, create=True) as library:
            library.add_root(selected, index_text=True)
            report = library.refresh()
            assert report["complete"] and report["counts"]["ready"] == 2, report
            page = library.search("中文")
            assert page["complete"] and len(page["items"]) == 2, page
            for item in page["items"]:
                run = library.open(item["entry_id"], expected_revision=item["revision"])
                assert run.format == "atif" and len(run.steps) == 2
                assert run.steps[1]["tokens"]["total"] == 12
            # Persisted index + entrypoint survive a new process, with no UI or
            # provider extras installed by the dedicated core CI environment.
            command = Path(sysconfig.get_path("scripts")) / "agent-trajviz-library.exe"
            assert command.is_file(), command
            child_env = {key: os.environ[key] for key in ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP")
                         if key in os.environ}
            result = subprocess.run([str(command), "--db", str(db), "search", "中文"], cwd=base,
                                    env=child_env, capture_output=True, text=True, encoding="utf-8", timeout=30)
            assert result.returncode == 0 and not result.stderr, result.stderr
            assert len(json.loads(result.stdout)["data"]["items"]) == 2
            (outside / "outside.json").write_text('{"not":"a selected trajectory"}', encoding="utf-8")
            junction = selected / "junction"
            linked = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(outside)],
                                    capture_output=True, text=True, timeout=20)
            assert linked.returncode == 0, linked.stderr
            try:
                library.add_files([junction / "outside.json"])
            except LibraryError as error:
                assert error.code == "scope_unavailable", error.code
            else:
                raise AssertionError("A source through a junction was registered.")
            report = library.refresh()
            assert report["counts"]["ready"] == 2, report
            assert len(library.search()["items"]) == 2
        assert all(path.read_bytes() == content for path, content in originals.items())
    for name in ("gradio", "plotly", "pandas", "numpy", "openai", "anthropic", "dotenv", "requests"):
        assert name not in sys.modules, name
    print(json.dumps({"type": "agent-trajviz.windows-library-smoke", "schema_version": 1,
                      "ok": True, "indexed": 2, "opened": 2, "junction": "rejected"}))


if __name__ == "__main__":
    main()
