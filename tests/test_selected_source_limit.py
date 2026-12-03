"""The selected-source byte limit has a 256 MiB default and an environment override."""

from __future__ import annotations

import json
import logging
from pathlib import Path
import subprocess
import sys

import pytest

import agent_trajviz as tv
from agent_trajviz.insight import loaders

REPO = Path(__file__).resolve().parents[1]
CODEX = REPO / "tests" / "fixtures" / "codex_current" / "root.jsonl"
DEFAULT = 256 * 1024**2

_PROBE = """
import json, sys
sys.path.insert(0, sys.argv[1])
import agent_trajviz as tv
from agent_trajviz.insight import loaders
result = {"limit": loaders.MAX_SELECTED_SOURCE_BYTES}
try:
    result["steps"] = len(tv.load(sys.argv[2]).steps)
except tv.LoadError as error:
    result.update(code=error.code, message=str(error))
print(json.dumps(result))
"""


def _probe(tmp_path: Path, value: str | None) -> dict:
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    if value is not None:
        env["TRAJVIZ_MAX_SOURCE_BYTES"] = value
    completed = subprocess.run([sys.executable, "-c", _PROBE, str(REPO), str(CODEX)], cwd=tmp_path, env=env,
                               capture_output=True, text=True, encoding="utf-8", timeout=300)
    assert completed.returncode == 0, completed.stderr[-2000:]
    return json.loads(completed.stdout.splitlines()[-1])


def test_default_limit_is_bounded_and_the_environment_sets_another(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger=loaders.__name__):
        assert loaders._configured_source_limit({}) == DEFAULT
        assert loaders._configured_source_limit({"TRAJVIZ_MAX_SOURCE_BYTES": ""}) == DEFAULT
        assert loaders._configured_source_limit({"TRAJVIZ_MAX_SOURCE_BYTES": "1048576"}) == 1_048_576
        assert loaders._configured_source_limit({"TRAJVIZ_MAX_SOURCE_BYTES": " 8589934592\n"}) == 8 * 1024**3
    assert not caplog.records


@pytest.mark.parametrize("value", ["abc", "0", "000", "-5", "+5", "1.5", "1_000", "2GiB", "1e9", "１２"])
def test_invalid_environment_limit_warns_and_keeps_the_default(caplog: pytest.LogCaptureFixture, value: str) -> None:
    with caplog.at_level(logging.WARNING, logger=loaders.__name__):
        assert loaders._configured_source_limit({"TRAJVIZ_MAX_SOURCE_BYTES": value}) == DEFAULT
    assert [record.levelno for record in caplog.records] == [logging.WARNING]
    assert "TRAJVIZ_MAX_SOURCE_BYTES" in caplog.text


def test_environment_limit_is_read_at_import_and_applies_to_native_sessions(tmp_path: Path) -> None:
    small = _probe(tmp_path, "64")
    assert small["limit"] == 64
    assert small["code"] == "size_limit"
    assert "64-byte limit" in small["message"] and "TRAJVIZ_MAX_SOURCE_BYTES" in small["message"]
    default = _probe(tmp_path, None)
    assert default["limit"] == DEFAULT
    assert default["steps"] > 0


def test_size_error_names_the_effective_limit_and_its_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loaders, "MAX_SELECTED_SOURCE_BYTES", 12_345)
    for message in (loaders._selected_source_size_error(), loaders._selected_source_size_error(678)):
        assert "TRAJVIZ_MAX_SOURCE_BYTES" in message and "256 MiB" not in message
    assert "12,345-byte limit" in loaders._selected_source_size_error()
    assert "678-byte limit" in loaders._selected_source_size_error(678)


@pytest.mark.parametrize("probe", ["prefix", "body"])
def test_portable_export_probe_reports_the_effective_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, probe: str,
) -> None:
    snapshot = tv.Trajectory.from_steps([{"role": "user", "text_preview": "Inspect the saved export. " * 400}]).to_dict()
    assert next(iter(snapshot)) == "type"
    encoded = json.dumps(snapshot).encode("utf-8")
    source = tmp_path / "export.json"
    source.write_bytes(encoded)
    # The prefix probe refuses before the full read; the body read refuses after it.
    limit = 100 if probe == "prefix" else len(encoded) - 1
    assert probe == "prefix" or limit >= 4096
    monkeypatch.setattr(loaders, "MAX_SELECTED_SOURCE_BYTES", limit)
    with pytest.raises(tv.LoadError) as caught:
        tv.load(source)
    assert caught.value.code == "size_limit"
    assert f"{limit:,}-byte limit" in str(caught.value)
    assert "TRAJVIZ_MAX_SOURCE_BYTES" in str(caught.value)
