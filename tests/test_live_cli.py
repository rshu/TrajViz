"""Live inspection is opt-in and bound to a local dashboard."""

from __future__ import annotations

import pytest

from agent_trajviz import dashboard
from agent_trajviz.insight.__main__ import main


def test_live_session_is_an_explicit_local_launch_option(monkeypatch, tmp_path):
    path = tmp_path / "session.jsonl"
    launch = {}

    def remember_launch(**kwargs):
        launch.update(kwargs)

    monkeypatch.setattr(dashboard, "launch_insight", remember_launch)
    assert main(["--live-session", str(path), "--port", "18880"]) == 0
    assert launch["live_session"] == str(path)
    assert launch["host"] == "127.0.0.1" and launch["port"] == 18880
    assert not launch["share"] and not path.exists()
    assert "live_family" not in launch


def test_live_family_requires_an_explicit_local_parent(monkeypatch, capsys):
    launch = {}
    launch_insight = dashboard.launch_insight
    monkeypatch.setattr(dashboard, "launch_insight", lambda **values: launch.update(values))
    assert main(["--live-session", "session.jsonl", "--live-family"]) == 0
    assert launch["live_family"] is True and launch["live_session"] == "session.jsonl"
    for args in (["--live-family"], ["--live-session", "session.jsonl", "--live-family", "--share"]):
        with pytest.raises(SystemExit) as error:
            main(args)
        assert error.value.code == 2
        assert "requires" in capsys.readouterr().err
    with pytest.raises(ValueError, match="requires a selected JSONL"):
        launch_insight(live_family=True)


@pytest.mark.parametrize("options", [["--host", "0.0.0.0"], ["--share"], ["--json", "elsewhere.json"]])
def test_live_session_cannot_be_used_with_remote_or_export_modes(options, capsys):
    with pytest.raises(SystemExit) as error:
        main(["--live-session", "session.jsonl", *options])
    assert error.value.code == 2
    assert "--live-session" in capsys.readouterr().err


def test_programmatic_live_launch_rejects_exposure_before_building(monkeypatch):
    def unexpected_app(**_options):
        pytest.fail("an exposed launch must not build the live dashboard")

    monkeypatch.setattr(dashboard, "insight_app", unexpected_app)
    with pytest.raises(ValueError, match="requires a loopback dashboard"):
        dashboard.launch_insight(live_session="session.jsonl", share=True)
