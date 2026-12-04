"""The launcher deploys under the operator's home, where no worker can write.

Every agent here resolves ``clive`` on ``PATH`` and runs it, so a launcher in a
directory a group or other user can write is an executable any worker can
replace. The deploy refuses such a directory rather than writing there. A
deploy into an absent directory creates it and the launcher with no group or
other write bit, and the generated header names the command that regenerates
the copy.
"""

from __future__ import annotations

import importlib.util
import stat
from pathlib import Path
from types import ModuleType

from click.testing import CliRunner

from imas_ambix.agent.profile import SiteConfig
from imas_ambix.cli import main

GROUP_OR_OTHER_WRITE = stat.S_IWGRP | stat.S_IWOTH
REFRESH_SCRIPT = (
    Path(__file__).parents[1] / "scripts" / "refresh_clive_context_window.py"
)


def _refresh_module() -> ModuleType:
    """Load the reservation-refresh script as a module under the current HOME."""
    spec = importlib.util.spec_from_file_location(
        "refresh_clive_context_window", REFRESH_SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _invoke_deploy(monkeypatch, tmp_path):
    """Deploy into a temporary home and temporary site directory."""
    home = tmp_path / "home"
    site = tmp_path / "site"
    home.mkdir()
    site.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AMBIX_AGENT_BASE_DIR", str(site))
    result = CliRunner().invoke(main, ["agent", "clive", "--deploy"])
    return home, site, result


def test_deploy_writes_launcher_under_home_without_group_write(monkeypatch, tmp_path):
    home, site, result = _invoke_deploy(monkeypatch, tmp_path)

    assert result.exit_code == 0, result.output
    launcher = home / ".local" / "bin" / "clive"
    assert launcher.is_file()
    assert launcher.stat().st_mode & GROUP_OR_OTHER_WRITE == 0
    assert launcher.parent.stat().st_mode & GROUP_OR_OTHER_WRITE == 0
    assert "imas-ambix agent clive --deploy" in launcher.read_text(encoding="utf-8")
    assert not (site / "agents" / "clive").exists()


def test_deploy_refuses_group_writable_target_directory(monkeypatch, tmp_path):
    home = tmp_path / "home"
    site = tmp_path / "site"
    target_dir = home / ".local" / "bin"
    target_dir.mkdir(parents=True)
    site.mkdir()
    target_dir.chmod(0o775)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("AMBIX_AGENT_BASE_DIR", str(site))

    result = CliRunner().invoke(main, ["agent", "clive", "--deploy"])

    assert result.exit_code != 0
    assert str(target_dir) in result.output
    assert not (target_dir / "clive").exists()


def test_refresh_script_default_launcher_is_the_deploy_target(monkeypatch, tmp_path):
    home, _site, result = _invoke_deploy(monkeypatch, tmp_path)
    assert result.exit_code == 0, result.output

    module = _refresh_module()
    launcher = home / ".local" / "bin" / "clive"

    assert launcher == module.LAUNCHER
    assert SiteConfig().clive_path == module.LAUNCHER
    assert module.output_reservation(module.LAUNCHER) > 0
