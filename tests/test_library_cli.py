"""Core-only CLI contracts and real on-disk catalog workflows.

Sources are synthetic portable recordings; no provider, agent store or plugin
is consulted. Subprocess checks exercise persistence across command invocations.
"""
from __future__ import annotations

import json
import io
import os
from pathlib import Path
import subprocess
import sys
import tomllib
from typing import Any

import pytest

import agent_trajviz as tv
import agent_trajviz.library as library_api
from agent_trajviz.library.__main__ import CLI_SCHEMA_VERSION, CLI_TYPE, _emit, main

ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    # Child CLIs need only interpreter/temporary-directory settings. Avoid
    # forwarding provider credentials or unrelated agent/plugin configuration.
    names = ("PATH", "SYSTEMROOT", "WINDIR", "TEMP", "TMP", "TMPDIR", "USERPROFILE",
             "HOME", "LANG", "LC_CTYPE", "PYTHONUTF8")
    result = {name: os.environ[name] for name in names if name in os.environ}
    result.update(PYTHONPATH=str(ROOT), PYTHONNOUSERSITE="1")
    return result


def _run(tmp_path: Path, *arguments: str, ok: bool = True) -> dict[str, Any]:
    result = subprocess.run([sys.executable, "-m", "agent_trajviz.library", *map(str, arguments)],
                            cwd=tmp_path, env=_env(), capture_output=True, text=True, timeout=30)
    stream = result.stdout if ok else result.stderr
    assert (result.returncode == 0) is ok, (result.returncode, result.stdout, result.stderr)
    assert not (result.stderr if ok else result.stdout), (result.stdout, result.stderr)
    document = json.loads(stream)
    assert document["type"] == CLI_TYPE
    assert document["schema_version"] == CLI_SCHEMA_VERSION == 1
    assert document["ok"] is ok
    return document["data"] if ok else document["error"]


def _source(path: Path, body: str = "Visible 中文 query") -> Path:
    run = tv.Trajectory.from_steps([
        {"role": "user", "parts": [{"type": "text", "text": body}],
         "time_created_ms": 1_700_000_000_000},
        {"role": "assistant", "parts": [{"type": "text", "text": "Recorded answer"}],
         "model_id": "example-model", "provider_id": "example-provider", "agent": "main",
         "tokens": {"input": 30, "output": 7, "total": 37},
         "time_created_ms": 1_700_000_001_000},
    ], format="opencode")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(run.to_dict(), ensure_ascii=False), encoding="utf-8")
    return path


def _indexed(tmp_path: Path, *, text: bool = False, count: int = 1) -> tuple[Path, list[Path], list[dict[str, Any]]]:
    db = tmp_path / "catalog.sqlite"
    sources = [_source(tmp_path / "selected" / f"session-{i}.json", f"Visible 中文 query {i}") for i in range(count)]
    _run(tmp_path, "init", "--db", db)
    _run(tmp_path, "--db", db, "add-files", *sources, *( ["--index-text"] if text else []))
    report = _run(tmp_path, "refresh", "--db", db)
    assert report["counts"]["ready"] == count, report
    entries = _run(tmp_path, "search", "--db", db)["items"]
    return db, sources, [item["entry"] for item in entries]


def test_script_entry_and_db_free_version(tmp_path, monkeypatch, capsys):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert config["project"]["scripts"]["agent-trajviz-library"] == "agent_trajviz.library.__main__:main"
    monkeypatch.setattr(library_api, "SessionLibrary", lambda *_a, **_k: pytest.fail("version opened catalog"))
    assert main(["--version"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["data"] == {"package": "agent-trajviz", "version": tv.__version__}
    assert not list(tmp_path.iterdir())


def test_help_requires_no_db_or_optional_runtime(tmp_path):
    result = subprocess.run([sys.executable, "-m", "agent_trajviz.library", "cohort", "--help"],
                            cwd=tmp_path, env=_env(),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0 and "create" in result.stdout and not result.stderr
    assert not list(tmp_path.iterdir())
    probe = """import json, sys
from agent_trajviz.library.__main__ import main
assert main(['--version']) == 0
for name in ('gradio','plotly','pandas','numpy','openai','anthropic','dotenv','requests'):
    assert name not in sys.modules, name
"""
    result = subprocess.run([sys.executable, "-c", probe], cwd=tmp_path,
                            env=_env(), capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("arguments", [[], ["search"], ["cohort"],
    ["search", "--db", "catalog.sqlite", "--api-key", "sensitive-opaque-value"],
    ["--db", "catalog.sqlite", "cohort", "create", "empty"],
    ["--db", "catalog.sqlite", "forget"],
    ["--db", "catalog.sqlite", "forget", "id", "--root-id", "root"],
    ["--db", "catalog.sqlite", "tag", "id"],
    ["--db", "catalog.sqlite", "tag", "id", "--task-id", "x", "--clear-field", "task_id"],
    ["--db", "catalog.sqlite", "cohort", "create", "bad", "--member", "missing-equals"],
    ["--db", "catalog.sqlite", "cohort", "create", "bad", "--member", "x=y", "--query", "q"],
])
def test_invalid_usage_is_safe_versioned_json_before_database_creation(tmp_path, arguments):
    error = _run(tmp_path, *arguments, ok=False)
    assert error["code"] == "usage_error"
    assert "sensitive-opaque-value" not in json.dumps(error)
    assert not (tmp_path / "catalog.sqlite").exists()


@pytest.mark.parametrize("payload", ['{"format":NaN}', '{"format":"x","format":"y"}',
                                     '["not an object"]', '{"format":Infinity}', '{not valid',
                                     '{"x":' + '[' * 20 + '0' + ']' * 20 + '}'])
def test_structured_options_reject_nonfinite_duplicate_and_unbounded_json(tmp_path, payload):
    error = _run(tmp_path, "--db", "catalog.sqlite", "search", "--filters-json", payload, ok=False)
    assert error["code"] == "usage_error"
    assert payload not in error["message"]
    assert not (tmp_path / "catalog.sqlite").exists()


@pytest.mark.parametrize("arguments", [
    ["search", "--format", "opencode", "--filters-json", '{"format":"codex"}'],
    ["refresh", "--max-files", "1", "--limits-json", '{"max_files":2}'],
    ["refresh", "--limits-json", '{"max_files":NaN}'],
])
def test_ambiguous_options_are_rejected_before_catalog_open(tmp_path, arguments):
    error = _run(tmp_path, "--db", "catalog.sqlite", *arguments, ok=False)
    assert error["code"] == "usage_error"
    assert not (tmp_path / "catalog.sqlite").exists()


def test_missing_and_foreign_databases_are_safe_errors(tmp_path):
    error = _run(tmp_path, "--db", "missing.sqlite", "info", ok=False)
    assert error["code"] == "not_found"
    foreign = tmp_path / "foreign.sqlite"
    foreign.write_text("opaque private content", encoding="utf-8")
    error = _run(tmp_path, "--db", foreign, "info", ok=False)
    assert error["code"] == "invalid_database"
    assert "opaque private content" not in error["message"]
    assert foreign.read_text() == "opaque private content"


def test_operation_failures_do_not_leak_internal_content(monkeypatch, capsys):
    class Broken:
        def __init__(self, *_a, **_k):
            raise RuntimeError("sensitive-opaque-value")
    monkeypatch.setattr(library_api, "SessionLibrary", Broken)
    assert main(["--db", "explicit.sqlite", "init"]) == 1
    output = capsys.readouterr()
    assert not output.out
    error = json.loads(output.err)["error"]
    assert error == {"code": "operation_failed", "message": "The library operation failed."}


def test_json_output_preserves_chinese_with_redirected_windows_code_page(monkeypatch):
    output = io.BytesIO()
    stream = io.TextIOWrapper(output, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", stream)
    _emit("search", data={"query": "简体中文 café"})
    stream.flush()
    assert json.loads(output.getvalue().decode("cp1252"))["data"] == {"query": "简体中文 café"}


def test_dispatch_preserves_explicit_scope_and_bounded_options(monkeypatch, capsys):
    calls = []
    class Recorder:
        def __init__(self, db, **kwargs):
            calls.append(("constructor", db, kwargs))
        def __enter__(self):
            return self
        def __exit__(self, *_args):
            return None
        def __getattr__(self, name):
            def record(*args, **kwargs):
                calls.append((name, args, kwargs))
                return {"forwarded": name}
            return record
    monkeypatch.setattr(library_api, "SessionLibrary", Recorder)
    operations = [
        (["add-files", "one.json", "two.json"], "add_files", (["one.json", "two.json"],),
         {"label": None, "index_text": False, "include_family": False}),
        (["add-root", "narrow", "--no-recursive", "--no-include-family", "--index-text"],
         "add_root", ("narrow",), {"label": None, "recursive": False, "index_text": True, "include_family": False}),
        (["refresh", "--root-id", "a", "--max-files", "2", "--max-total-bytes", "1024"],
         "refresh", (), {"root_ids": ["a"], "verify_content": True, "limits": {"max_files": 2, "max_total_bytes": 1024}}),
        (["search", "中文 OR -term", "--model", "m1", "--model", "m2", "--no-include-inherited"],
         "search", ("中文 OR -term",), {"filters": {"model": ["m1", "m2"], "include_inherited": False},
                               "limit": 50, "cursor": None, "include_stale": False}),
        (["cohort", "import", "manifest.json", "--root", "approved"], "import_cohort", ("manifest.json",), {"roots": ["approved"]}),
        (["relocate", "id", "new.json", "--revision", "sha"], "relocate", ("id", "new.json"), {"expected_revision": "sha"}),
    ]
    for arguments, name, positional, keyword in operations:
        assert main(["--db", "catalog.sqlite", *arguments]) == 0
        assert calls[-2:] == [("constructor", "catalog.sqlite", {"create": False}), (name, positional, keyword)]
        assert json.loads(capsys.readouterr().out)["data"] == {"forwarded": name}


def test_registration_metadata_only_then_explicit_text_opt_in(tmp_path):
    db = tmp_path / "catalog.sqlite"
    source = _source(tmp_path / "one.json", "DistinctiveMessageText 中文")
    original = source.read_bytes()
    _run(tmp_path, "init", "--db", db)
    registration = _run(tmp_path, "add-files", source, "--db", db)[0]
    assert registration["index_text"] is False and registration["include_family"] is False
    assert _run(tmp_path, "info", "--db", db)["counts"]["entries"] == 0
    _run(tmp_path, "refresh", "--db", db)
    entry = _run(tmp_path, "search", "--db", db)["items"][0]["entry"]
    assert entry["indexing"]["enabled"] is False and entry["match_metadata"] == {}
    assert _run(tmp_path, "search", "DistinctiveMessageText", "--db", db)["items"] == []
    assert b"DistinctiveMessageText" not in db.read_bytes()
    _run(tmp_path, "--db", db, "add-files", source, "--index-text")
    _run(tmp_path, "--db", db, "refresh")
    page = _run(tmp_path, "--db", db, "search", "中文")
    assert len(page["items"]) == 1
    assert page["items"][0]["entry"]["indexing"]["enabled"] is True
    assert source.read_bytes() == original


def test_literal_search_filters_pagination_and_revision_open(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=3)
    page = _run(tmp_path, "--db", db, "search", "中文", "--limit", "1", "--model", "example-model")
    assert len(page["items"]) == 1 and page["next_cursor"]
    second = _run(tmp_path, "--db", db, "search", "中文", "--limit", "1", "--model", "example-model",
                  "--cursor", page["next_cursor"])
    assert second["items"][0]["entry_id"] != page["items"][0]["entry_id"]
    assert _run(tmp_path, "--db", db, "search", '" OR 1=1 -- SELECT * FROM entries')["items"] == []
    entry = entries[0]
    shown = _run(tmp_path, "--db", db, "show", entry["id"])
    assert shown == entry
    opened = _run(tmp_path, "--db", db, "open", entry["id"], "--revision", entry["revision"])
    assert opened["type"] == "agent-trajviz-trajectory"
    assert len(opened["steps"]) == 2
    assert opened["steps"][1]["tokens"]["total"] == 37
    error = _run(tmp_path, "--db", db, "open", entry["id"], "--revision", "0" * 64, ok=False)
    assert error["code"] == "stale_revision"
    assert all(source.exists() for source in sources)


def test_literal_punctuation_short_chinese_and_unicode_normalization(tmp_path):
    db = tmp_path / "catalog.sqlite"
    body = 'Literal "OR" -term SELECT * FROM entries; 中文 cafe\u0301'
    source = _source(tmp_path / "literal.json", body)
    _run(tmp_path, "--db", db, "init")
    _run(tmp_path, "--db", db, "add-files", source, "--index-text")
    _run(tmp_path, "--db", db, "refresh")
    for query in ('"OR" -term', "SELECT * FROM entries;", "中文", "中", "café"):
        page = _run(tmp_path, "--db", db, "search", query)
        assert len(page["items"]) == 1, (query, page)
    assert _run(tmp_path, "--db", db, "search", 'NOT "OR"')["items"] == []


def test_tags_forget_and_clear_preserve_sources(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=2)
    original = [source.read_bytes() for source in sources]
    entry = entries[0]
    tagged = _run(tmp_path, "--db", db, "tag", entry["id"], "--task-id", "declared-task", "--trial-id", "trial-1")
    assert tagged["match_metadata"] == {"task_id": "declared-task", "trial_id": "trial-1"}
    cleared = _run(tmp_path, "--db", db, "tag", entry["id"], "--clear-field", "task_id")
    assert cleared["match_metadata"] == {"trial_id": "trial-1"}
    assert _run(tmp_path, "--db", db, "forget", entry["id"])["removed"] == 1
    assert len(_run(tmp_path, "--db", db, "search")["items"]) == 1
    _run(tmp_path, "--db", db, "clear")
    assert _run(tmp_path, "--db", db, "info")["counts"] == {"roots": 0, "entries": 0, "chunks": 0, "cohorts": 0}
    assert [source.read_bytes() for source in sources] == original


def test_prune_cli_requires_an_exact_zoned_cutoff_preview(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=2)
    arguments = ("--db", db, "prune", "--root-id", entries[0]["root_id"], "--before")
    invalid = _run(tmp_path, *arguments, "2100-01-01", ok=False)
    assert invalid["code"] == "invalid_input"
    cutoff = "2100-01-01T00:00:00Z"
    preview = _run(tmp_path, *arguments, cutoff)
    assert preview["basis"] == "indexed_at"
    assert preview["matched"] == 1
    assert preview["removed"] == 0
    assert len(_run(tmp_path, "--db", db, "search", "中文")["items"]) == 2
    wrong = _run(tmp_path, *arguments, cutoff, "--apply", "0" * 64, ok=False)
    assert wrong["code"] == "stale_retention_plan"
    assert _run(tmp_path, *arguments, cutoff, "--apply", preview["plan"])["removed"] == 1
    assert len(_run(tmp_path, "--db", db, "search", "中文")["items"]) == 1
    assert all(path.is_file() for path in sources)


def test_retention_preview_and_apply_are_bound_to_one_catalog_file(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True)
    original_db = db.read_bytes()
    original_sources = [source.read_bytes() for source in sources]
    cutoff = "2100-01-01T00:00:00Z"
    command = ("prune", "--before", cutoff, "--root-id", entries[0]["root_id"])
    plan = _run(tmp_path, "--db", db, *command)
    assert plan["matched"] == 1 and db.read_bytes() == original_db

    copy = tmp_path / "copy.sqlite"
    copy.write_bytes(original_db)
    reused = _run(tmp_path, "--db", copy, *command, "--apply", plan["plan"], ok=False)
    assert reused["code"] == "stale_retention_plan"
    assert db.read_bytes() == copy.read_bytes() == original_db

    copy.replace(db)
    replaced = _run(tmp_path, "--db", db, *command, "--apply", plan["plan"], ok=False)
    assert replaced["code"] == "stale_retention_plan" and db.read_bytes() == original_db

    refreshed = _run(tmp_path, "--db", db, *command)
    assert _run(tmp_path, "--db", db, *command, "--apply", refreshed["plan"])["removed"] == 1
    assert [source.read_bytes() for source in sources] == original_sources


def test_changed_source_refuses_open_then_refreshes_same_entry(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True)
    entry = entries[0]
    _source(sources[0], "Changed text after indexing")
    error = _run(tmp_path, "--db", db, "open", entry["id"], "--revision", entry["revision"], ok=False)
    assert error["code"] == "stale_revision"
    assert _run(tmp_path, "--db", db, "show", entry["id"])["status"] == "changed_since_index"
    _run(tmp_path, "--db", db, "refresh")
    current = _run(tmp_path, "--db", db, "show", entry["id"])
    assert current["revision"] != entry["revision"]
    assert _run(tmp_path, "--db", db, "search", "Changed text")["items"][0]["entry_id"] == entry["id"]


def test_remove_root_and_root_forget_never_remove_selected_files(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=2)
    original = [source.read_bytes() for source in sources]
    assert _run(tmp_path, "--db", db, "forget", "--root-id", entries[0]["root_id"])["removed"] == 1
    _run(tmp_path, "--db", db, "remove-root", entries[1]["root_id"], "--keep-entries")
    kept = _run(tmp_path, "--db", db, "show", entries[1]["id"])
    assert kept["status"] == "scope_unavailable"
    assert _run(tmp_path, "--db", db, "search", "中文")["items"] == []
    assert [source.read_bytes() for source in sources] == original


def test_lower_refresh_budget_is_explicit_and_repeatable(tmp_path):
    db = tmp_path / "catalog.sqlite"
    directory = tmp_path / "selected"
    sources = [_source(directory / f"session-{i}.json") for i in range(3)]
    _run(tmp_path, "--db", db, "init")
    _run(tmp_path, "--db", db, "add-root", directory, "--no-recursive")
    report = _run(tmp_path, "--db", db, "refresh", "--max-files", "1")
    assert report["complete"] is False
    assert report["limits"]["max_files"] == 1 and report["counts"]["enumerated"] <= 1
    assert report["warnings"]
    report = _run(tmp_path, "--db", db, "refresh")
    assert report["complete"] is True
    assert len(_run(tmp_path, "--db", db, "search")["items"]) == 3
    assert all(source.exists() for source in sources)


def test_cli_indexes_full_recording_beyond_dashboard_row_limit(tmp_path):
    db, source = tmp_path / "catalog.sqlite", tmp_path / "long.json"
    steps = [{"role": "assistant", "parts": [{"type": "text", "text": f"Recorded row {i}"}]}
             for i in range(2_105)]
    steps[2_104]["parts"][0]["text"] = "UniqueTailEvidence 中文"
    source.write_text(json.dumps(tv.Trajectory.from_steps(steps, format="opencode").to_dict()), encoding="utf-8")
    _run(tmp_path, "--db", db, "init")
    _run(tmp_path, "--db", db, "add-files", source, "--index-text")
    _run(tmp_path, "--db", db, "refresh")
    page = _run(tmp_path, "--db", db, "search", "UniqueTailEvidence")
    assert len(page["items"]) == 1
    item = page["items"][0]
    assert item["entry"]["summary"]["steps"] == 2_105
    assert item["hits"][0]["step_position"] == 2_104
    opened = _run(tmp_path, "--db", db, "open", item["entry_id"], "--revision", item["revision"])
    assert len(opened["steps"]) == 2_105


def test_cohort_pins_all_query_matches_and_exports_without_sources(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=3)
    explicit = _run(tmp_path, "--db", db, "cohort", "create", "One pinned member",
                    "--member", entries[0]["id"] + "=" + entries[0]["revision"])
    assert len(explicit["members"]) == 1
    assert explicit["members"][0]["revision"] == entries[0]["revision"]
    cohort = _run(tmp_path, "cohort", "create", "All matches", "--db", db, "--query", "中文")
    assert len(cohort["members"]) == 3
    assert _run(tmp_path, "--db", db, "cohort", "show", cohort["id"]) == cohort
    assert len(_run(tmp_path, "--db", db, "cohort", "list")) == 2
    for source in sources:
        source.unlink()
    destination = tmp_path / "cohort.json"
    exported = _run(tmp_path, "--db", db, "export-cohort", cohort["id"], destination)
    assert Path(exported["path"]) == destination
    assert json.loads(destination.read_text()) == cohort
    # Inspecting and exporting a saved cohort is inert even after native files disappear.
    assert _run(tmp_path, "--db", db, "cohort", "show", cohort["id"]) == cohort
    snapshot = _run(tmp_path, "--db", db, "cohort", "validate", cohort["id"])
    assert snapshot["available"] and snapshot["verification"] == "catalog_snapshot"
    current = _run(tmp_path, "--db", db, "cohort", "validate", cohort["id"], "--verify-sources")
    assert not current["available"] and current["verification"] == "current_source_bytes"


def test_exported_cohort_reimports_only_from_explicit_new_roots(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True, count=2)
    cohort = _run(tmp_path, "--db", db, "cohort", "create", "portable set", "--query", "中文")
    manifest = tmp_path / "members.json"
    _run(tmp_path, "--db", db, "export-cohort", cohort["id"], manifest)
    relocated = tmp_path / "new-selection"
    relocated.mkdir()
    for source in sources:
        (relocated / source.name).write_bytes(source.read_bytes())
        source.unlink()
    other = tmp_path / "other.sqlite"
    _run(tmp_path, "--db", other, "init")
    imported = _run(tmp_path, "--db", other, "cohort", "import", manifest, "--root", relocated)
    assert len(imported["members"]) == len(entries) == 2
    assert [member["source_receipt"] for member in imported["members"]] == [
        member["source_receipt"] for member in cohort["members"]]
    # Importing a cohort does not opt the destination catalog into text storage.
    assert _run(tmp_path, "--db", other, "search", "中文")["items"] == []
    ready = _run(tmp_path, "--db", other, "search")["items"]
    assert len(ready) == 2
    assert all(not item["entry"]["indexing"]["enabled"] for item in ready)
    assert len(_run(tmp_path, "--db", other, "open", ready[0]["entry_id"])["steps"]) == 2


def test_relocate_requires_registration_and_preserves_entry_identity(tmp_path):
    db, sources, entries = _indexed(tmp_path, text=True)
    entry, original = entries[0], sources[0].read_bytes()
    selected = tmp_path / "relocated"
    selected.mkdir()
    replacement = selected / sources[0].name
    replacement.write_bytes(original)
    sources[0].unlink()
    error = _run(tmp_path, "--db", db, "relocate", entry["id"], replacement,
                  "--revision", entry["revision"], ok=False)
    assert error["code"] == "scope_unavailable"
    _run(tmp_path, "--db", db, "add-root", selected, "--index-text")
    moved = _run(tmp_path, "--db", db, "relocate", entry["id"], replacement, "--revision", entry["revision"])
    assert moved["id"] == entry["id"] and moved["status"] == "ready"
    assert len(_run(tmp_path, "--db", db, "open", entry["id"], "--revision", moved["revision"])["steps"]) == 2
    assert replacement.read_bytes() == original


def test_cli_loading_does_not_execute_registered_plugins(tmp_path, monkeypatch, capsys):
    from agent_trajviz import plugins
    monkeypatch.setattr(plugins, "load_plugins", lambda **_k: pytest.fail("plugin discovery"))
    monkeypatch.setattr(plugins, "entry_points", lambda **_k: pytest.fail("plugin entry points"))
    custom = tv.Format(key="cli-test-inert", label="Must not run",
                       detect=lambda _doc: pytest.fail("registered detector executed"),
                       parse=lambda _doc: pytest.fail("registered parser executed"))
    monkeypatch.setitem(plugins._CUSTOM, custom.key, custom)
    db = tmp_path / "catalog.sqlite"
    source = _source(tmp_path / "source.json")
    unknown = tmp_path / "unknown.json"
    unknown.write_text('{"unrecognized":"custom source"}', encoding="utf-8")
    for arguments in (["init"], ["add-files", str(source), str(unknown)], ["refresh"], ["search"]):
        assert main(["--db", str(db), *arguments]) == 0
        document = json.loads(capsys.readouterr().out)
        assert document["ok"]
        if arguments[0] == "refresh":
            assert document["data"]["counts"]["ready"] == 1
            assert document["data"]["counts"]["skipped"] == 1


def test_real_cli_index_search_open_does_not_import_optional_dependencies(tmp_path):
    source, db = _source(tmp_path / "source.json"), tmp_path / "catalog.sqlite"
    probe = """from contextlib import redirect_stdout
import io, json, sys
from agent_trajviz.library.__main__ import main
db, source = sys.argv[1:]
for args in (['init'], ['add-files', source, '--index-text'], ['refresh'], ['search', '中文']):
    output = io.StringIO()
    with redirect_stdout(output):
        assert main(['--db', db, *args]) == 0
    result = json.loads(output.getvalue())['data']
item = result['items'][0]
with redirect_stdout(io.StringIO()):
    assert main(['--db', db, 'open', item['entry_id'], '--revision', item['revision']]) == 0
for name in ('gradio','plotly','pandas','numpy','openai','anthropic','dotenv','requests'):
    assert name not in sys.modules, name
"""
    result = subprocess.run([sys.executable, "-c", probe, str(db), str(source)], cwd=tmp_path,
                            env=_env(),
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr
    assert not result.stdout
