"""The generation gate fills idle slots and shares contested slots by tenant."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from imas_ambix.agent import router as router_mod


async def _never_disconnects():
    await asyncio.Event().wait()


async def _settle(predicate):
    for _ in range(200):
        if predicate():
            return
        await asyncio.sleep(0.001)
    assert predicate(), "gate did not reach the expected state"


class _Traffic:
    def __init__(self, gate):
        self.gate = gate
        self.tasks = []
        self.released = set()

    async def start(self, **kwargs):
        before = self.gate.waiting + self.gate.in_flight
        task = asyncio.create_task(self.gate.acquire(_never_disconnects, **kwargs))
        self.tasks.append(task)
        await _settle(lambda: self.gate.waiting + self.gate.in_flight == before + 1)
        return task

    async def release(self, task):
        admission = task.result()
        assert admission.outcome == "acquired"
        await self.gate.release(admission.busy)
        self.released.add(task)
        if admission.disconnect_task is not None:
            admission.disconnect_task.cancel()
            await asyncio.gather(admission.disconnect_task, return_exceptions=True)

    def in_flight(self, *, keyed):
        return [
            task
            for task in self.tasks
            if task.done()
            and not task.cancelled()
            and task not in self.released
            and task.result().outcome == "acquired"
            and bool(task.result().busy.run_id or task.result().busy.session) == keyed
        ]

    async def close(self):
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for task in self.in_flight(keyed=False) + self.in_flight(keyed=True):
            await self.release(task)


@asynccontextmanager
async def _traffic(tmp_path, **settings):
    path = tmp_path / "gate.json"
    path.write_text(json.dumps({"width": 12, "wait_seconds": 5, **settings}))
    traffic = _Traffic(router_mod._GenerationGate(path))
    try:
        yield traffic
    finally:
        await traffic.close()


def test_keyed_arrival_passes_the_unkeyed_backlog_on_next_release(tmp_path):
    async def exercise():
        async with _traffic(tmp_path) as traffic:
            unkeyed = [await traffic.start() for _ in range(32)]
            keyed = await traffic.start(run_id="run", session="session")
            assert traffic.gate.in_flight == 12
            assert traffic.gate.waiting == 21
            await traffic.release(unkeyed[0])
            await _settle(lambda: keyed.done() or unkeyed[12].done())
            assert keyed.done(), (
                "arrival order let the unkeyed backlog take the release"
            )
            assert not unkeyed[12].done()

    asyncio.run(exercise())


@pytest.mark.parametrize(
    ("sessions", "ceiling", "share"), [(1, None, 6), (3, None, 3), (1, 2, 2)]
)
def test_contested_slots_settle_at_one_sessions_unkeyed_share(
    tmp_path, sessions, ceiling, share
):
    async def exercise():
        settings = {} if ceiling is None else {"untagged_width": ceiling}
        async with _traffic(tmp_path, **settings) as traffic:
            for _ in range(32):
                await traffic.start()
            for index in range(36):
                await traffic.start(
                    run_id=f"run-{index}", session=f"session-{index % sessions}"
                )
            for _ in range(12 - share):
                await traffic.release(traffic.in_flight(keyed=False)[0])
                await _settle(lambda: traffic.gate.in_flight == 12)
            assert len(traffic.in_flight(keyed=False)) == share
            assert len(traffic.in_flight(keyed=True)) == 12 - share
            # Both tenants keep waiting while each type of slot is returned.
            for keyed in (False, True, False, True):
                await traffic.release(traffic.in_flight(keyed=keyed)[0])
                await _settle(lambda: traffic.gate.in_flight == 12)
                assert len(traffic.in_flight(keyed=False)) == share

    asyncio.run(exercise())


@pytest.mark.parametrize("ceiling", [None, 2])
def test_unkeyed_traffic_fills_every_idle_slot(tmp_path, ceiling):
    async def exercise():
        settings = {} if ceiling is None else {"untagged_width": ceiling}
        async with _traffic(tmp_path, **settings) as traffic:
            for _ in range(12):
                await traffic.start()
            assert traffic.gate.in_flight == 12
            assert traffic.gate.waiting == 0

    asyncio.run(exercise())


def test_keyed_sessions_keep_arrival_order(tmp_path):
    async def exercise():
        async with _traffic(tmp_path) as traffic:
            initial = [
                await traffic.start(run_id=f"run-{i}", session="a") for i in range(12)
            ]
            earlier = await traffic.start(run_id="earlier", session="a")
            later = await traffic.start(run_id="later", session="b")
            await traffic.release(initial[0])
            await _settle(lambda: earlier.done() or later.done())
            assert earlier.done()
            assert not later.done()
            await traffic.release(initial[1])
            await _settle(later.done)

    asyncio.run(exercise())


@pytest.mark.parametrize(
    "identity", [{"run_id": "run-only"}, {"session": "session-only"}]
)
def test_either_identity_is_keyed_and_release_preserves_unkeyed_count(
    tmp_path, identity
):
    async def exercise():
        async with _traffic(tmp_path, untagged_width=2) as traffic:
            initial = [await traffic.start() for _ in range(12)]
            keyed = await traffic.start(**identity)
            await traffic.release(initial[0])
            await _settle(keyed.done)
            assert traffic.gate._untagged_in_flight == 11
            await traffic.release(keyed)
            assert traffic.gate._untagged_in_flight == 11

    asyncio.run(exercise())


@pytest.mark.parametrize("blocked_keyed", [True, False])
def test_unready_tenant_head_does_not_hold_the_other_tenant(tmp_path, blocked_keyed):
    async def exercise():
        async with _traffic(tmp_path, width=1) as traffic:
            ready = asyncio.Event()

            async def available():
                return ready.is_set()

            blocked = await traffic.start(
                run_id="blocked" if blocked_keyed else None, ready=available
            )
            behind = await traffic.start(run_id="behind" if blocked_keyed else None)
            other = await traffic.start(run_id=None if blocked_keyed else "other")
            await _settle(other.done)
            assert not blocked.done()
            assert not behind.done()
            ready.set()
            await traffic.release(other)
            await _settle(blocked.done)
            assert not behind.done()

    asyncio.run(exercise())


@pytest.mark.parametrize("tenant", [{}, {"run_id": "run"}, {"session": "session"}])
def test_pause_and_shutdown_apply_to_each_tenant(tmp_path, tenant):
    async def exercise():
        async with _traffic(tmp_path, paused=True) as traffic:
            task = await traffic.start(**tenant)
            assert not task.done()
            traffic.gate.initiate_shutdown()
            await _settle(task.done)
            assert task.result().outcome == "shutdown"
            assert traffic.gate.in_flight == 0
            assert traffic.gate.waiting == 0

    asyncio.run(exercise())


@pytest.mark.parametrize("value", [-1, 0, 13, True, 1.5, "2"])
def test_untagged_width_outside_one_to_gate_width_is_refused(value):
    gate = router_mod._GenerationGate(None)
    with pytest.raises(ValueError, match="untagged_width"):
        gate._settings_from_payload({"width": 12, "untagged_width": value})


def test_session_only_wait_is_keyed_and_busy_time_has_no_run_id():
    ledger = router_mod._AdmissionLedger()
    busy = ledger.admit(None, session="session-only", now=1000.0, arrived=999.0)
    ledger.release(busy, now=1010.0)
    figures = ledger.snapshot(now=1011.0, effective_width=12, verdict="open")
    # The published busy-time diagnostic measures requests without a run id.
    assert figures["unkeyed_share"] == 1.0
    assert figures["gate_wait_p90_seconds"] == 1.0


@pytest.mark.parametrize("tenant", [{}, {"run_id": "run"}, {"session": "session"}])
def test_timeout_disconnect_and_disabled_width_apply_to_each_tenant(tmp_path, tenant):
    async def exercise():
        async with _traffic(tmp_path, width=0) as traffic:
            admission = await traffic.gate.acquire(_never_disconnects, **tenant)
            assert admission.outcome == "bypass"
            assert traffic.gate.in_flight == 0
        async with _traffic(tmp_path, paused=True, wait_seconds=0.02) as traffic:
            timed_out = await traffic.gate.acquire(_never_disconnects, **tenant)
            assert timed_out.outcome == "timed-out"
            assert (
                timed_out.retry_after_seconds
                == router_mod.GENERATION_RETRY_AFTER_SECONDS
            )
            assert traffic.gate.waiting == 0

            async def disconnected():
                return {"type": "http.disconnect"}

            departed = await traffic.gate.acquire(disconnected, **tenant)
            assert departed.outcome == "disconnected"
            assert traffic.gate.waiting == 0
            assert traffic.gate.in_flight == 0

    asyncio.run(exercise())


def test_ready_checks_preserve_the_contested_share(tmp_path):
    async def exercise():
        async with _traffic(tmp_path, width=2) as traffic:
            initial = [await traffic.start() for _ in range(2)]
            unkeyed = await traffic.start()
            checking = asyncio.Event()
            resolved = asyncio.Event()

            async def available():
                checking.set()
                await resolved.wait()
                return True

            keyed = await traffic.start(session="session", ready=available)
            await traffic.release(initial[0])
            await checking.wait()
            assert not unkeyed.done()
            resolved.set()
            await _settle(keyed.done)
            assert not unkeyed.done()
            assert traffic.gate._untagged_in_flight == 1

    asyncio.run(exercise())
