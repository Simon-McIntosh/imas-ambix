"""Stopping a serve signals its engine and waits for the job to leave the queue.

A plain ``scancel`` kills the batch step, and an engine tearing down device
memory can outlast Slurm's ``UnkillableStepTimeout``; the node then drains, and
on a single-node partition the partition has no engine until an administrator
resumes it. These tests drive the shared stop path through a scheduler stub that
records every argv, so the signal, the bounded wait and the opt-in fallback are
each observed rather than assumed.
"""

from types import SimpleNamespace

from click.testing import CliRunner

from imas_ambix.agent import cli
from imas_ambix.cli import main


class SchedulerStub:
    """Record scheduler argv and answer squeue from a chosen queue state.

    ``queued`` holds the ids still queued and ``state`` is what squeue reports.
    ``leaves_on_signal`` models the serve script's TERM trap: a real engine
    exits after TERM and the job leaves the queue, so the next poll is empty.
    """

    def __init__(self, queued=("77",), state="RUNNING", leaves_on_signal=True):
        self.calls = []
        self.queued = list(queued)
        self.state = state
        self.leaves_on_signal = leaves_on_signal

    def __call__(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[0] == "squeue":
            return SimpleNamespace(
                returncode=0,
                stdout="".join(f"{job}|{self.state}\n" for job in self.queued),
                stderr="",
            )
        if argv[0] == "scancel":
            if self.queued and "--signal=TERM" in argv and self.leaves_on_signal:
                signalled = {arg for arg in argv[1:] if not arg.startswith("--")}
                self.queued = [job for job in self.queued if job not in signalled]
            return SimpleNamespace(returncode=0, stdout="", stderr="")
        raise AssertionError(f"unexpected scheduler call: {argv}")

    def scancel(self):
        return [call for call in self.calls if call[0] == "scancel"]

    def squeue(self):
        return [call for call in self.calls if call[0] == "squeue"]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def test_stop_signals_term_before_it_waits(monkeypatch):
    """A running serve is signalled, then the queue is polled for its exit."""
    scheduler = SchedulerStub()
    monkeypatch.setattr(cli.subprocess, "run", scheduler)
    clock = FakeClock()

    still = cli._stop_serve_jobs(["77"], clock=clock, sleep=clock.sleep)

    assert still == []
    assert scheduler.scancel() == [["scancel", "--signal=TERM", "77"]]
    assert scheduler.squeue(), "the stop must poll the queue, not assume it cleared"


def test_stop_waits_across_polls_for_the_job_to_leave(monkeypatch):
    """A job still listed on a poll after the signal is waited out, not assumed gone."""
    scheduler = SchedulerStub(leaves_on_signal=False)
    monkeypatch.setattr(cli.subprocess, "run", scheduler)
    clock = FakeClock()

    polls = []

    def command(argv, **kwargs):
        result = scheduler(argv, **kwargs)
        if argv[0] == "squeue":
            polls.append(1)
            if len(polls) >= 3:  # initial state read, one still-queued poll, then gone
                scheduler.queued = []
        return result

    monkeypatch.setattr(cli.subprocess, "run", command)

    still = cli._stop_serve_jobs(["77"], clock=clock, sleep=clock.sleep)

    assert still == []
    assert len(polls) >= 3
    assert clock.now > 0, "the wait slept between polls"


def test_stop_reports_the_bounded_wait_without_falling_back(monkeypatch):
    """When the queue never clears the stop returns the ids and never plain-cancels."""
    scheduler = SchedulerStub(leaves_on_signal=False)
    monkeypatch.setattr(cli.subprocess, "run", scheduler)
    clock = FakeClock()

    still = cli._stop_serve_jobs(
        ["77"], wait_seconds=10.0, clock=clock, sleep=clock.sleep
    )

    assert still == ["77"]
    assert scheduler.scancel() == [["scancel", "--signal=TERM", "77"]]
    assert clock.now >= 10.0


def test_force_is_a_plain_cancel_with_no_signal(monkeypatch):
    """The fallback flag is the negative control: a plain cancel, no --signal."""
    scheduler = SchedulerStub()
    monkeypatch.setattr(cli.subprocess, "run", scheduler)

    still = cli._stop_serve_jobs(["77"], force=True)

    assert still == []
    assert scheduler.scancel() == [["scancel", "77"]]
    assert not scheduler.squeue(), "the fallback does not wait for the queue"
    assert all("--signal=TERM" not in call for call in scheduler.scancel())


def test_pending_job_is_plain_cancelled(monkeypatch):
    """A pending job has no engine to signal, so it is cancelled without --signal."""
    scheduler = SchedulerStub(state="PENDING")
    monkeypatch.setattr(cli.subprocess, "run", scheduler)

    still = cli._stop_serve_jobs(["77"])

    assert still == []
    assert scheduler.scancel() == [["scancel", "77"]]
    assert not scheduler.squeue()[1:], "a pending job is not waited for"


def _stub_shutdown(monkeypatch, scheduler, jobs):
    monkeypatch.setattr(cli, "_resolve_slug", lambda slug: slug)
    monkeypatch.setattr(cli, "_profile_jobs", lambda *_: jobs)
    monkeypatch.setattr(cli.subprocess, "run", scheduler)
    monkeypatch.setattr(cli, "_remove_cancelled_registrations", lambda *_: None)
    monkeypatch.setattr(cli, "_republish_endpoint_document", lambda *_a, **_k: None)


def test_shutdown_signals_by_default(monkeypatch):
    """`agent shutdown` uses the signal-then-wait stop unless told otherwise."""
    scheduler = SchedulerStub()
    _stub_shutdown(monkeypatch, scheduler, [{"jobid": "77", "name": "sample"}])

    result = CliRunner().invoke(main, ["agent", "shutdown", "sample", "--yes"])

    assert result.exit_code == 0, result.output
    assert scheduler.scancel() == [["scancel", "--signal=TERM", "77"]]
    assert scheduler.squeue()


def test_shutdown_force_uses_a_plain_cancel(monkeypatch):
    """`--force` is the explicit fallback that may drain the node."""
    scheduler = SchedulerStub()
    _stub_shutdown(monkeypatch, scheduler, [{"jobid": "77", "name": "sample"}])

    result = CliRunner().invoke(
        main, ["agent", "shutdown", "sample", "--yes", "--force"]
    )

    assert result.exit_code == 0, result.output
    assert scheduler.scancel() == [["scancel", "77"]]
    assert not scheduler.squeue()


def test_shutdown_refuses_a_stop_that_did_not_happen(monkeypatch):
    """A job still queued past the bound is reported, not claimed as stopped."""
    scheduler = SchedulerStub(leaves_on_signal=False)
    monkeypatch.setattr(cli, "STOP_SIGNAL_WAIT_SECONDS", 0.0)
    _stub_shutdown(monkeypatch, scheduler, [{"jobid": "77", "name": "sample"}])

    result = CliRunner().invoke(main, ["agent", "shutdown", "sample", "--yes"])

    assert result.exit_code != 0
    assert "still queued" in result.output
    assert "77" in result.output
    assert "--force" in result.output
    assert scheduler.scancel() == [["scancel", "--signal=TERM", "77"]]


def test_restart_threads_force_into_the_stop(monkeypatch):
    """`agent restart --force` reaches the stop path rather than being dropped."""
    from imas_ambix.agent.profile import load_profile

    profile = load_profile("glm-5-3").for_gpus(4)
    old_job = {"jobid": "101", "name": profile.slug, "state": "RUNNING"}
    captured = {}
    monkeypatch.setattr(cli, "_load_profile", lambda *_: profile)
    monkeypatch.setattr(cli, "_require_engine_environment", lambda *_, **__: None)
    monkeypatch.setattr(cli, "_resolve_serve_auth", lambda *_: None)
    monkeypatch.setattr(cli, "_profile_jobs", lambda *_: [old_job])
    monkeypatch.setattr(cli, "weights_preflight", lambda *_: [])
    monkeypatch.setattr(
        cli, "_restart_mode", lambda *_: ("pause", "http://router:18802")
    )
    monkeypatch.setattr(
        cli,
        "_execute_restart_cycle",
        lambda *args, **kwargs: captured.update(kwargs=kwargs),
    )

    result = CliRunner().invoke(
        main,
        [
            "agent",
            "restart",
            profile.slug,
            "--reason",
            "settings",
            "--mode",
            "pause",
            "--force",
        ],
    )

    assert result.exit_code == 0, result.output
    assert captured["kwargs"]["force"] is True
