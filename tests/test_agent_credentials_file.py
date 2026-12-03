"""Credentials come from one mode-600 file under the operator's home.

A restart needs the keys the running services hold in memory, and the only
place they can survive a reclaim of the shared project tree is the operator's
home. These tests pin the four facts a restart depends on: the resolver names
the home file, that file supplies each key by name, a file group or other can
reach is refused by name and mode, and a launch that must authenticate refuses
a missing key before it asks the scheduler for anything.

Every key here is made up. No test reads a real credentials file.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
from click.testing import CliRunner

from imas_ambix.agent.profile import SiteConfig

KEY_NAME = "AMBIX_AGENT_API_KEY"
MADE_UP_KEY = "sk-test-credentials-file-not-a-real-key"


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A temporary home, so no test can reach the operator's real files."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv(KEY_NAME, raising=False)
    # The key resolver also reads a .env in the working directory.
    monkeypatch.chdir(tmp_path)
    return home


@pytest.fixture
def site(tmp_path, monkeypatch, home):
    """A site whose base directory is a temporary stand-in for the shared tree."""
    base = tmp_path / "site"
    base.mkdir()
    monkeypatch.setenv("AMBIX_AGENT_BASE_DIR", str(base))
    return SiteConfig.from_env()


def _write_credentials(path: Path, text: str, mode: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    path.chmod(mode)
    return path


def test_credentials_path_is_under_home(site, home, tmp_path):
    """The one credentials file lives under home, not beside the model store."""
    path = site.api_key_file

    assert home in path.parents
    assert path == home / ".config" / "ambix" / "credentials"
    assert tmp_path / "site" not in path.parents


def test_mode_600_file_supplies_each_named_key(site):
    """Every key named in the file resolves from it."""
    from imas_ambix.agent.cli import _dotenv_value, _read_key_file

    path = _write_credentials(
        site.api_key_file,
        f"# operator credentials\n{KEY_NAME}={MADE_UP_KEY}\n"
        "AMBIX_TEST_SECOND_KEY=sk-second-made-up-value\n",
        0o600,
    )

    assert _read_key_file(path) == MADE_UP_KEY
    assert _dotenv_value(path, KEY_NAME) == MADE_UP_KEY
    assert _dotenv_value(path, "AMBIX_TEST_SECOND_KEY") == "sk-second-made-up-value"
    assert _dotenv_value(path, "AMBIX_TEST_ABSENT_KEY") is None


def test_mode_640_file_is_refused_naming_file_and_mode(site):
    """A file group can read is not a credentials file, and the refusal says why."""
    from imas_ambix.agent.cli import credentials_preflight

    path = _write_credentials(site.api_key_file, f"{KEY_NAME}={MADE_UP_KEY}\n", 0o640)

    problems = credentials_preflight(site, required=(KEY_NAME,))

    assert len(problems) == 1
    assert str(path) in problems[0]
    assert "640" in problems[0]
    assert "group or other" in problems[0]


def test_site_directory_credentials_file_is_not_read(site, tmp_path):
    """A key placed in the shared project tree supplies nothing."""
    from imas_ambix.agent.cli import _read_key_file, _resolve_api_key

    site_file = _write_credentials(
        tmp_path / "site" / "agents" / ".env",
        f"{KEY_NAME}=sk-from-the-site-directory\n",
        0o600,
    )

    assert site.api_key_file != site_file
    assert _read_key_file(site.api_key_file) is None
    assert _resolve_api_key(None) is None


def test_a_start_with_a_required_key_absent_refuses_before_the_scheduler(
    site, monkeypatch
):
    """An absent key stops the launch, and never reaches a scheduler verb."""
    from imas_ambix.agent import cli as cli_mod
    from imas_ambix.cli import main

    reached: list[list[str]] = []

    def _refuse(argv, **_kwargs):
        argv = list(argv)
        reached.append(argv)
        raise AssertionError(f"the scheduler was reached: {argv}")

    monkeypatch.setattr(cli_mod.subprocess, "run", _refuse)
    monkeypatch.setattr(
        "imas_ambix.agent.slurm.engine_environment_problems", lambda *_a: []
    )
    # The file exists and is private; only the key is missing from it.
    _write_credentials(site.api_key_file, "# no key here yet\n", 0o600)

    result = CliRunner().invoke(main, ["agent", "serve", "deepseek-v4-flash", "--auth"])
    message = result.output + (getattr(result, "stderr", "") or "")

    assert result.exit_code != 0
    assert KEY_NAME in message
    assert str(site.api_key_file) in message
    assert reached == []


def test_a_key_from_the_environment_is_not_required_in_the_file(site, monkeypatch):
    """A required key already in the environment is not a missing file key."""
    from imas_ambix.agent import cli as cli_mod
    from imas_ambix.cli import main

    monkeypatch.setenv(KEY_NAME, "sk-from-the-environment")
    monkeypatch.setattr(
        "imas_ambix.agent.slurm.engine_environment_problems", lambda *_a: []
    )
    submitted: list[str] = []
    monkeypatch.setattr(
        "imas_ambix.agent.slurm.submit_script",
        lambda script: submitted.append(script) or "4242",
    )
    monkeypatch.setattr(cli_mod, "_running_ambix_job_on_port", lambda *_a: None)
    monkeypatch.setattr(
        cli_mod, "_refuse_when_partition_cannot_host", lambda *_a, **_k: None
    )
    monkeypatch.setattr(cli_mod, "_republish_endpoint_document", lambda *_a: None)

    result = CliRunner().invoke(main, ["agent", "serve", "deepseek-v4-flash", "--auth"])

    assert result.exit_code == 0, result.output
    assert submitted


def test_proxy_helper_refuses_an_unreachable_mode(site, home, tmp_path):
    """The generated proxy helper applies the same rule at service start."""
    from imas_ambix.agent.litellm_service import generate_litellm_env_helper

    runtime = tmp_path / "runtime"
    runtime.mkdir()
    path = _write_credentials(site.api_key_file, f"{KEY_NAME}={MADE_UP_KEY}\n", 0o640)
    helper = tmp_path / "imas-ambix-llm-env.sh"
    helper.write_text(generate_litellm_env_helper(site), encoding="utf-8")

    refused = subprocess.run(
        ["bash", str(helper)],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(home), "XDG_RUNTIME_DIR": str(runtime)},
        check=False,
    )

    assert refused.returncode == 1
    assert str(path) in refused.stderr
    assert "640" in refused.stderr
    assert not (runtime / "imas-ambix-llm.env").exists()

    path.chmod(0o600)
    accepted = subprocess.run(
        ["bash", str(helper)],
        capture_output=True,
        text=True,
        env={**os.environ, "HOME": str(home), "XDG_RUNTIME_DIR": str(runtime)},
        check=False,
    )

    assert accepted.returncode == 0, accepted.stderr
    exported = (runtime / "imas-ambix-llm.env").read_text(encoding="utf-8")
    assert f"AMBIX_LOCAL_KEY={MADE_UP_KEY}" in exported
