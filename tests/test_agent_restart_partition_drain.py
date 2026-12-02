"""A restart must not cancel a serve whose replacement has nowhere to run.

The scheduler state is read before anything is cancelled. A partition whose
every node is drained, down or failing cannot start the replacement, so the
commands refuse and name each node with the reason SLURM records for it.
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
DRAINING_SINFO = "98dci4-gpu-0003|draining\n"
DRAINING_SCONTROL = (
    "NodeName=98dci4-gpu-0003 Arch=x86_64 CoresPerSocket=32 "
    "CPUAlloc=0 CPUEfctv=64 CPUTot=64 CPULoad=0.00 "
    "Gres=gpu:8 NodeAddr=98dci4-gpu-0003 NodeHostName=98dci4-gpu-0003 "
    "RealMemory=1536000 AllocMem=0 FreeMem=1510000 State=DRAINING "
    "ThreadsPerCore=1 Partitions=betelgeuse CfgTRES=cpu=64,mem=1536000M,"
    "gres/gpu=8 AllocTRES= "
    "Reason=Kill task failed [root@2026-10-17T07:40:32]"
)
IDLE_SINFO = "98dci4-gpu-0003|idle\n"
IDLE_SCONTROL = DRAINING_SCONTROL.replace("State=DRAINING", "State=IDLE")


def _captured(sinfo: str, scontrol: str):
    """A scheduler query answering from captured output."""

    def query(args: list[str]) -> str:
        if args[0] == "sinfo":
            return sinfo
        if args[0] == "scontrol":
            return scontrol
        raise AssertionError(f"unexpected scheduler query: {args}")

    return query


def test_draining_single_node_partition_refuses_the_replacement():
    refusal = partition_replacement_refusal(
        "betelgeuse", query=_captured(DRAINING_SINFO, DRAINING_SCONTROL)
    )
    assert refusal is not None
    assert "98dci4-gpu-0003" in refusal
    assert "Kill task failed" in refusal


def test_idle_single_node_partition_allows_the_replacement():
    assert (
        partition_replacement_refusal(
            "betelgeuse", query=_captured(IDLE_SINFO, IDLE_SCONTROL)
        )
        is None
    )


def test_one_schedulable_node_is_enough_on_a_multi_node_partition():
    sinfo = "node-a|drained\nnode-b|mixed\n"
    assert partition_replacement_refusal("p", query=_captured(sinfo, "")) is None


def test_every_unusable_node_is_named_with_its_reason():
    sinfo = "node-a|drained\nnode-b|down\n"
    reasons = {
        "node-a": DRAINING_SCONTROL.replace(
            "NodeName=98dci4-gpu-0003", "NodeName=node-a"
        ).replace("State=DRAINING", "State=DRAINED"),
        "node-b": DRAINING_SCONTROL.replace(
            "NodeName=98dci4-gpu-0003", "NodeName=node-b"
        )
        .replace("State=DRAINING", "State=DOWN")
        .replace("Kill task failed", "Not responding"),
    }

    def query(args: list[str]) -> str:
        if args[0] == "sinfo":
            return sinfo
        return reasons[args[3]]

    refusal = partition_replacement_refusal("p", query=query)
    assert refusal is not None
    assert "node-a" in refusal and "node-b" in refusal
    assert "Kill task failed" in refusal
    assert "Not responding" in refusal


def test_a_drain_flag_beside_a_runnable_state_is_not_a_host():
    """``IDLE+DRAIN`` cannot take work even though its base state is IDLE."""
    assert (
        partition_replacement_refusal("p", query=_captured("node-a|idle+drain\n", ""))
        is not None
    )


def test_a_not_responding_marker_is_not_a_host():
    assert (
        partition_replacement_refusal("p", query=_captured("node-a|idle*\n", ""))
        is not None
    )


def test_an_unreadable_partition_is_not_treated_as_drained():
    def query(args: list[str]) -> str:
        raise ValueError("slurm_load_partitions: socket timeout")

    assert partition_replacement_refusal("p", query=query) is None


def test_an_empty_partition_listing_is_not_evidence_of_a_drained_partition():
    assert partition_replacement_refusal("p", query=_captured("", "")) is None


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
    monkeypatch.setattr(cli_mod, "_require_engine_environment", lambda *_a: None)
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
