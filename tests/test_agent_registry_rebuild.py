"""The registry is rebuilt from the scheduler's own record of a running serve.

A registry lost with a reclaimed tree leaves the serves themselves untouched,
so the scheduler still holds everything a record needs: the job id, the node,
the GPU count, and the port its comment declares. These tests stand a scheduler
in front of an empty state home and pin the rebuild to that record, pin status
to the serve it writes, and pin a second rebuild to changing nothing.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from click.testing import CliRunner

from imas_ambix.agent import cli as cli_mod
from imas_ambix.agent import registry as registry_mod
from imas_ambix.agent.profile import SiteConfig, load_profile
from imas_ambix.cli import main

_SLUG = "deepseek-v4-flash"
_PORT = 18807
_NODE = "98dci4-gpu-0003"
_JOB = "4242"


def _serve_job(
    *,
    state: str = "RUNNING",
    job_id: str = _JOB,
    port: int = _PORT,
    node: str = _NODE,
    gpus: int = 4,
) -> dict[str, str]:
    return {
        "jobid": job_id,
        "name": _SLUG,
        "state": state,
        "time": "1:00",
        "node": node,
        "gres": f"gpu:h200:{gpus}",
        "comment": f"ambix-serve;port={port}",
    }


def _registry_directory() -> Path:
    return SiteConfig.from_env().serve_registry_dir


def _record(directory: Path, job_id: str = _JOB) -> dict:
    text = (directory / f"{job_id}.json").read_text(encoding="utf-8")
    return json.loads(text)


def test_rebuild_writes_the_running_serve(monkeypatch) -> None:
    """The rebuilt record carries the scheduler's model, port, node and job id."""
    monkeypatch.setattr(cli_mod, "_running_jobs", lambda _site: [_serve_job()])

    result = CliRunner().invoke(main, ["agent", "registry-rebuild"])

    assert result.exit_code == 0, result.output
    directory = _registry_directory()
    record = _record(directory)
    profile = load_profile(_SLUG)
    assert record["model_id"] == profile.model.served_name
    assert record["port"] == _PORT
    assert record["host"] == _NODE
    assert record["job_id"] == _JOB
    assert record["accelerator_count"] == 4
    assert record["checkpoint_precision"] == profile.model.checkpoint_precision
    assert record["held"] is False
    copies = list(directory.parent.glob("serve-registry-*.json"))
    assert len(copies) == 1
    assert copies[0].name == f"serve-registry-{date.today().isoformat()}.json"
    assert _JOB in copies[0].read_text(encoding="utf-8")


def test_second_rebuild_changes_nothing() -> None:
    """Rebuilding twice leaves every record and the dated copy byte-identical."""
    directory = _registry_directory()
    first = registry_mod.rebuild_registrations([_serve_job()], directory)
    assert len(first.written) == 1
    before = {path.name: path.read_bytes() for path in directory.glob("*.json")}
    snapshot = directory.parent / f"serve-registry-{date.today().isoformat()}.json"
    snapshot_before = snapshot.read_bytes()

    second = registry_mod.rebuild_registrations([_serve_job()], directory)

    assert second.written == ()
    assert set(second.unchanged) == set(first.written)
    after = {path.name: path.read_bytes() for path in directory.glob("*.json")}
    assert after == before
    assert snapshot.read_bytes() == snapshot_before


def test_status_reports_the_rebuilt_serve(monkeypatch) -> None:
    """Status reports the serve once the rebuild has written its record."""
    monkeypatch.setattr(cli_mod, "_running_jobs", lambda _site: [_serve_job()])
    monkeypatch.setattr(cli_mod, "_discover_live_routes", lambda *a, **k: ([], []))
    monkeypatch.setattr(cli_mod, "_read_key_file", lambda _path: None)
    monkeypatch.setattr(
        cli_mod,
        "_probe_endpoint",
        lambda *a, **k: cli_mod.ProbeResult("unreachable"),
    )
    registry_mod.rebuild_registrations([_serve_job()], _registry_directory())

    result = CliRunner().invoke(main, ["agent", "status"])

    assert result.exit_code == 0, result.output
    assert str(_PORT) in result.output
    assert _NODE in result.output
    assert _JOB in result.output
    assert "deepseek-v4-flash" in result.output


def test_status_names_the_rebuild_command_when_the_registry_is_missing(
    monkeypatch,
) -> None:
    """A running serve with no record is reported as loss, not as no serve."""
    monkeypatch.setattr(cli_mod, "_running_jobs", lambda _site: [_serve_job()])
    monkeypatch.setattr(cli_mod, "_discover_live_routes", lambda *a, **k: ([], []))
    monkeypatch.setattr(cli_mod, "_read_key_file", lambda _path: None)
    assert not _registry_directory().exists()

    result = CliRunner().invoke(main, ["agent", "status"])

    assert result.exit_code != 0
    assert "registry-rebuild" in result.output
    assert _JOB in result.output


def test_status_with_no_jobs_hints_at_the_rebuild(monkeypatch) -> None:
    """With no jobs and no registry, status says so and names the rebuild."""
    monkeypatch.setattr(cli_mod, "_running_jobs", lambda _site: [])

    result = CliRunner().invoke(main, ["agent", "status"])

    assert result.exit_code == 0
    assert "No imas-ambix agent jobs" in result.output
    assert "registry-rebuild" in result.output


def test_a_non_serve_job_is_not_rebuilt() -> None:
    """Only a running serve with a serve comment becomes a record."""
    pending = _serve_job(state="PENDING")
    assert registry_mod.registration_from_scheduler_job(pending) is None
    router = {**_serve_job(), "comment": "ambix-router;port=18808"}
    assert registry_mod.registration_from_scheduler_job(router) is None
