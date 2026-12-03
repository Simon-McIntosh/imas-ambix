"""A restart must not cancel a serve whose replacement has nowhere to run.

The scheduler state is read before anything is cancelled. A partition whose
every node is drained, down, planned or failing cannot start the replacement,
and on a single-node partition one drain is enough to leave the lane with no
engine. Both commands refuse then, naming each node and the reason SLURM
records for it.
"""

from __future__ import annotations

from click.testing import CliRunner

from imas_ambix.agent import cli as cli_mod
from imas_ambix.agent import slurm as slurm_mod
from imas_ambix.agent.profile import SiteConfig, load_profile
from imas_ambix.agent.slurm import partition_replacement_refusal
from imas_ambix.cli import main

# Captured from the single-node GPU partition after a serve was cancelled there
# and its step outlived `UnkillableStepTimeout`, which drained the node.
DRAINING_SINFO = (
    "98dci4-gpu-0003|draining|Kill task failed [root@2026-10-17T07:40:32]\n"
)
IDLE_SINFO = "98dci4-gpu-0003|idle|(null)\n"


def _captured(sinfo: str):
    """A scheduler query answering from one captured ``sinfo`` listing.

    State and drain reason arrive in the same call, so no second query may be
    made; asking for one fails the test.
    """

    def query(args: list[str]) -> str:
        if args[0] != "sinfo":
            raise AssertionError(f"unexpected scheduler query: {args}")
        return sinfo

    return query


def test_draining_single_node_partition_refuses_the_replacement():
    refusal = partition_replacement_refusal(
        "betelgeuse", query=_captured(DRAINING_SINFO)
    )
    assert refusal is not None
    assert "98dci4-gpu-0003" in refusal
    assert "Kill task failed" in refusal


def test_idle_single_node_partition_allows_the_replacement():
    assert (
        partition_replacement_refusal("betelgeuse", query=_captured(IDLE_SINFO)) is None
    )


def test_one_schedulable_node_is_enough_on_a_multi_node_partition():
    sinfo = "node-a|drained|Kill task failed\nnode-b|mixed|(null)\n"
    assert partition_replacement_refusal("p", query=_captured(sinfo)) is None


def test_every_unusable_node_is_named_with_its_reason():
    sinfo = "node-a|drained|Kill task failed\nnode-b|down|Not responding\n"
    refusal = partition_replacement_refusal("p", query=_captured(sinfo))
    assert refusal is not None
    assert "node-a" in refusal and "node-b" in refusal
    assert "Kill task failed" in refusal
    assert "Not responding" in refusal


def test_a_planned_node_is_not_a_host():
    """The backfill scheduler has already promised a PLANNED node to another job."""
    sinfo = "98dci4-gpu-0003|planned|ReqNodeNotAvail, Reserved for maintenance\n"
    refusal = partition_replacement_refusal("p", query=_captured(sinfo))
    assert refusal is not None
    assert "98dci4-gpu-0003" in refusal
    assert "Reserved for maintenance" in refusal


def test_a_drain_flag_beside_a_runnable_state_is_not_a_host():
    """``IDLE+DRAIN`` cannot take work even though its base state is IDLE."""
    sinfo = "node-a|idle+drain|Kill task failed\n"
    assert partition_replacement_refusal("p", query=_captured(sinfo)) is not None


def test_a_not_responding_marker_is_not_a_host():
    sinfo = "node-a|idle*|Not responding\n"
    assert partition_replacement_refusal("p", query=_captured(sinfo)) is not None


def test_a_blocked_node_with_no_reason_shows_its_state_alone():
    """``sinfo`` prints lowercase ``none`` in the reason column for a node it
    has no reason for, so the state alone names the node."""
    sinfo = "node-a|down|none\n"
    refusal = partition_replacement_refusal("p", query=_captured(sinfo))
    assert refusal is not None
    assert "node-a down" in refusal
    assert "none" not in refusal.lower()


def test_a_completing_node_is_a_host():
    """COMPLETING is cleanup that returns to idle by itself, not a held node."""
    sinfo = "node-a|completing|(null)\n"
    assert partition_replacement_refusal("p", query=_captured(sinfo)) is None


def test_an_unreadable_partition_is_not_treated_as_drained():
    def query(args: list[str]) -> str:
        raise ValueError("slurm_load_partitions: socket timeout")

    assert partition_replacement_refusal("p", query=query) is None


def test_an_empty_partition_listing_is_not_evidence_of_a_drained_partition():
    assert partition_replacement_refusal("p", query=_captured("")) is None


def _restart_runner(monkeypatch, refusal):
    """Drive ``agent restart`` with every scheduler read stubbed."""

    class _Site:
        @classmethod
        def from_env(cls):
            return SiteConfig()

    monkeypatch.setattr(cli_mod, "SiteConfig", _Site)
    monkeypatch.setattr(
        cli_mod, "_load_profile", lambda _slug: load_profile("deepseek-v4-1-flash")
    )
    monkeypatch.setattr(
        cli_mod,
        "_profile_jobs",
        lambda _site, _slug: [
            {
                "jobid": "1287897",
                "name": "deepseek-v4-1-flash",
                "state": "RUNNING",
                "time": "1-04:00:00",
                "node": "98dci4-gpu-0003",
                "gres": "gpu:4",
                "comment": "ambix-serve;port=18810",
            }
        ],
    )
    monkeypatch.setattr(cli_mod, "_require_engine_environment", lambda *_, **__: None)
    monkeypatch.setattr(cli_mod, "weights_preflight", lambda *_a: [])
    monkeypatch.setattr(
        slurm_mod, "partition_replacement_refusal", lambda _partition: refusal
    )
    return CliRunner()


def test_restart_refuses_before_it_cancels_anything(monkeypatch):
    executed: list[tuple] = []
    runner = _restart_runner(
        monkeypatch,
        "partition betelgeuse has no node that could host a replacement: "
        "98dci4-gpu-0003 draining (Kill task failed [root@2026-10-17T07:40:32])",
    )
    monkeypatch.setattr(
        cli_mod, "_execute_restart_cycle", lambda *a, **k: executed.append(a)
    )
    monkeypatch.setattr(
        slurm_mod, "generate_serve_script", lambda *a, **k: "#!/bin/bash\n"
    )

    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("nothing may be cancelled or queried")

    monkeypatch.setattr(cli_mod.subprocess, "run", unexpected_run)

    result = runner.invoke(
        main, ["agent", "restart", "--reason", "apply serving settings"]
    )

    assert result.exit_code != 0, result.output
    assert "Refusing to cancel the running serve" in result.output
    assert "98dci4-gpu-0003" in result.output
    assert "Kill task failed" in result.output
    assert executed == []


def test_restart_proceeds_when_the_partition_can_host_the_replacement(monkeypatch):
    executed: list[tuple] = []
    runner = _restart_runner(monkeypatch, None)
    monkeypatch.setattr(cli_mod, "_restart_mode", lambda *_a: ("overlap", None))
    monkeypatch.setattr(
        cli_mod, "_execute_restart_cycle", lambda *a, **k: executed.append((a, k))
    )
    monkeypatch.setattr(
        slurm_mod, "generate_serve_script", lambda *a, **k: "#!/bin/bash\n"
    )

    result = runner.invoke(
        main, ["agent", "restart", "--reason", "apply serving settings"]
    )

    assert result.exit_code == 0, result.output
    assert len(executed) == 1


class _Placement:
    name = "betelgeuse"
    partition = "betelgeuse"


class _Site:
    default_port = 18810

    def resolve_server(self, _server):
        return _Placement()

    @classmethod
    def from_env(cls):
        return cls()


def _serve_runner(monkeypatch, refusal):
    submitted: list[str] = []
    monkeypatch.setattr(cli_mod, "SiteConfig", _Site)
    monkeypatch.setattr(
        cli_mod, "_load_profile", lambda _slug: load_profile("deepseek-v4-1-flash")
    )
    monkeypatch.setattr(cli_mod, "_resolve_serve_auth", lambda *_a: None)
    monkeypatch.setattr(cli_mod, "_require_engine_environment", lambda *_, **__: None)
    monkeypatch.setattr(cli_mod, "_running_ambix_job_on_port", lambda *_a: None)
    monkeypatch.setattr(
        slurm_mod, "generate_serve_script", lambda *a, **k: "#!/bin/bash\n"
    )
    monkeypatch.setattr(slurm_mod, "submit_script", submitted.append)
    monkeypatch.setattr(cli_mod, "_republish_endpoint_document", lambda *_a: None)
    monkeypatch.setattr(
        slurm_mod, "partition_replacement_refusal", lambda _partition: refusal
    )
    return CliRunner(), submitted


def test_serve_refuses_before_it_submits_when_no_node_could_host_it(monkeypatch):
    runner, submitted = _serve_runner(
        monkeypatch,
        "partition betelgeuse has no node that could host a replacement: "
        "98dci4-gpu-0003 draining (Kill task failed [root@2026-10-17T07:40:32])",
    )

    result = runner.invoke(main, ["agent", "serve", "deepseek-v4-1-flash"])

    assert result.exit_code != 0, result.output
    assert "Refusing to submit a serve" in result.output
    assert "98dci4-gpu-0003" in result.output
    assert submitted == []


def test_serve_submits_when_the_partition_can_host_the_replacement(monkeypatch):
    runner, submitted = _serve_runner(monkeypatch, None)

    result = runner.invoke(main, ["agent", "serve", "deepseek-v4-1-flash"])

    assert result.exit_code == 0, result.output
    assert len(submitted) == 1
