"""Keyed admission capacity and the unkeyed traffic it shares the gate with."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from imas_ambix.agent.live_panel import lane_block
from imas_ambix.agent.router import _AdmissionLedger, _GenerationGate

NOW = 10_000.0


def _ledger(*, sessions: int = 1, unkeyed: int = 8) -> _AdmissionLedger:
    ledger = _AdmissionLedger()
    for index in range(3):
        session = f"session-{index % sessions}"
        first = ledger.admit(f"run-{index}", session=session, now=NOW - 400)
        ledger.release(first, now=NOW - 250)
        second = ledger.admit(f"run-{index}", session=session, now=NOW - 150)
        ledger.release(second, now=NOW)
    for _ in range(unkeyed):
        ledger.admit(None, now=NOW - 400)
    return ledger


def test_capacity_reserves_the_unkeyed_tenants_equal_share() -> None:
    snapshot = _ledger().snapshot(
        now=NOW, effective_width=12, verdict="open", wait_bound_seconds=None
    )

    # Three keyed runs offer load 0.75 each; margin 1.5 sizes two runs per slot.
    assert snapshot["capacity"] == 2 * 6
    assert snapshot["worker_slots"] == 12 - 3


@pytest.mark.parametrize(
    ("sessions", "unkeyed", "ceiling", "keyed_width"),
    [(1, 8, None, 6), (3, 8, None, 9), (1, 8, 2, 10), (1, 0, None, 12)],
)
def test_capacity_uses_the_width_keyed_work_can_get(
    sessions: int, unkeyed: int, ceiling: int | None, keyed_width: int
) -> None:
    snapshot = _ledger(sessions=sessions, unkeyed=unkeyed).snapshot(
        now=NOW,
        effective_width=12,
        verdict="open",
        untagged_width=ceiling,
        wait_bound_seconds=None,
    )

    assert snapshot["capacity"] == 2 * keyed_width
    assert snapshot["worker_slots"] == 2 * keyed_width - 3


@pytest.mark.parametrize(("keyed_wait", "reason"), [(1.0, None), (40.0, "gate_wait")])
def test_wait_closure_reads_keyed_waits_and_publishes_unkeyed_waits(
    keyed_wait: float, reason: str | None
) -> None:
    ledger = _ledger()
    for index in range(3):
        busy = ledger.admit(
            f"run-{index}",
            session="session-0",
            now=NOW - 1,
            arrived=NOW - 1 - keyed_wait,
        )
        ledger.release(busy, now=NOW)
    for _ in range(30):
        busy = ledger.admit(None, now=NOW - 1, arrived=NOW - 61)
        ledger.release(busy, now=NOW)
    snapshot = ledger.snapshot(now=NOW, effective_width=12, verdict="open")

    assert snapshot["gate_wait_p90_seconds"] == keyed_wait
    assert snapshot["worker_slots_reason"] == reason
    assert (snapshot["worker_slots"] == 0) is (reason == "gate_wait")
    assert snapshot["unkeyed_gate_wait_p90_seconds"] == 60.0


def test_unkeyed_waits_alone_leave_admission_open() -> None:
    ledger = _AdmissionLedger()
    ledger.admit(None, now=NOW - 1, arrived=NOW - 61)
    snapshot = ledger.snapshot(now=NOW, effective_width=12, verdict="open")

    assert snapshot["gate_wait_p90_seconds"] is None
    assert snapshot["worker_slots_reason"] is None
    assert snapshot["worker_slots"] > 0
    assert snapshot["unkeyed_gate_wait_p90_seconds"] == 60.0


@pytest.mark.parametrize(("count", "duration", "reserved"), [(1, 200, 1), (2, 250, 2)])
def test_unkeyed_reservation_rounds_up_the_observed_mean(
    count: int, duration: float, reserved: int
) -> None:
    ledger = _ledger(unkeyed=0)
    for _ in range(count):
        ledger.admit(None, now=NOW - duration)
    snapshot = ledger.snapshot(
        now=NOW,
        effective_width=12,
        verdict="open",
        untagged_width=2,
        wait_bound_seconds=None,
    )

    assert snapshot["observed_seconds"] == 400.0
    assert snapshot["capacity"] == 2 * (12 - reserved)
    assert snapshot["unkeyed_share"] == pytest.approx(
        count * duration / (900 + count * duration)
    )


def test_thin_history_sizes_assumed_capacity_from_keyed_width() -> None:
    ledger = _AdmissionLedger()
    for _ in range(8):
        ledger.admit(None, now=NOW - 10)
    ledger.admit("run", session="session", now=NOW - 5)
    snapshot = ledger.snapshot(now=NOW, effective_width=12, verdict="open")

    assert snapshot["worker_slots_basis"] == "assumed"
    assert snapshot["capacity"] == 6
    assert snapshot["worker_slots"] == 5


def test_a_waiting_run_keeps_its_session_when_sizing_the_keyed_width() -> None:
    """A queued run counts as a keyed tenant when its session is declared.

    A run with only a request at the gate has no interval, so the caller's
    declared session is the only thing that shows the lane a keyed tenant
    shares the gate with unkeyed traffic. That tenant reserves part of the
    width, so the capacity is narrower than the 16 an unnamed queued run
    leaves. The control differs in the session alone.
    """
    named = _ledger().snapshot(
        now=NOW,
        effective_width=12,
        verdict="congested",
        waiting_runs=["waiting-run"],
        waiting_run_sessions={"waiting-run": "session-0"},
        waiting_keyed_sessions=["session-0"],
        wait_bound_seconds=None,
    )
    unnamed = _ledger().snapshot(
        now=NOW,
        effective_width=12,
        verdict="congested",
        waiting_runs=["waiting-run"],
        wait_bound_seconds=None,
    )

    assert named["capacity"] == 12
    assert named["live_runs"] == 4
    assert unnamed["capacity"] == 16
    assert unnamed["live_runs"] == 4


def test_session_without_run_id_is_keyed_for_waits_and_capacity() -> None:
    ledger = _ledger(sessions=1, unkeyed=8)
    for _ in range(10):
        busy = ledger.admit(
            None, session="other-session", now=NOW - 1, arrived=NOW - 41
        )
        ledger.release(busy, now=NOW)
    unbounded = ledger.snapshot(
        now=NOW, effective_width=12, verdict="open", wait_bound_seconds=None
    )
    snapshot = ledger.snapshot(now=NOW, effective_width=12, verdict="open")

    # Two keyed tenants leave four slots for the unkeyed tenant.
    assert unbounded["capacity"] == 2 * 8
    assert snapshot["gate_wait_p90_seconds"] == 40.0
    assert snapshot["worker_slots_reason"] == "gate_wait"
    assert snapshot["worker_slots"] == 0
    assert snapshot["unkeyed_gate_wait_p90_seconds"] is None


def test_session_only_traffic_does_not_consume_the_unkeyed_reservation() -> None:
    ledger = _ledger(unkeyed=0)
    ledger.admit(None, session="other-session", now=NOW - 400)
    snapshot = ledger.snapshot(
        now=NOW, effective_width=12, verdict="open", wait_bound_seconds=None
    )

    assert snapshot["capacity"] == 24
    assert snapshot["unkeyed_share"] > 0


def test_admission_publishes_tenant_counts_and_live_panel_copies_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def exercise() -> None:
        gate_file = tmp_path / "gate.json"
        gate_file.write_text(json.dumps({"width": 1, "untagged_width": 1}))
        gate = _GenerationGate(gate_file)
        incoming = asyncio.Queue()
        held = await gate.acquire(incoming.get)
        tasks = [
            asyncio.create_task(gate.acquire(incoming.get, run_id="run-waiting")),
            asyncio.create_task(gate.acquire(incoming.get, session="session-waiting")),
            asyncio.create_task(gate.acquire(incoming.get)),
        ]
        for _ in range(20):
            if gate.waiting == 3:
                break
            await asyncio.sleep(0)
        assert gate.waiting == 3
        published = gate.admission_document()
        expected = {
            "untagged_width": 1,
            "unkeyed_in_flight": 1,
            "keyed_waiting": 2,
            "unkeyed_waiting": 1,
        }
        assert {name: published[name] for name in expected} == expected
        panel = lane_block({"admission": published})
        assert {name: panel["admission"][name] for name in expected} == expected
        assert panel["worker_slots"]["unkeyed_gate_wait_p90_seconds"] == 0.0
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        held.disconnect_task.cancel()
        await asyncio.gather(held.disconnect_task, return_exceptions=True)
        await gate.release(held.busy)
        assert gate.admission_document()["unkeyed_in_flight"] == 0

    monkeypatch.setattr("imas_ambix.agent.router.time.monotonic", lambda: NOW)
    asyncio.run(exercise())
