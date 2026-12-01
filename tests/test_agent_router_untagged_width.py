"""An unkeyed ceiling applies to contested slots, and idle slots are borrowed."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from imas_ambix.agent import router as router_mod


def _write_gate(path: Path, *, width: int, untagged_width: int | None) -> None:
    payload: dict[str, object] = {"width": width, "wait_seconds": 5.0}
    if untagged_width is not None:
        payload["untagged_width"] = untagged_width
    path.write_text(json.dumps(payload), encoding="utf-8")


async def _never_disconnects():
    await asyncio.Event().wait()


async def _settle(predicate, *, attempts: int = 100) -> None:
    for _ in range(attempts):
        if predicate():
            return
        await asyncio.sleep(0.01)


async def _admit_all(gate, run_ids):
    """Start one acquire per run id and return the tasks once each is queued."""
    tasks = [
        asyncio.create_task(gate.acquire(_never_disconnects, run_id=run_id))
        for run_id in run_ids
    ]
    await _settle(lambda: gate.waiting + gate.in_flight == len(tasks))
    return tasks


async def _release_all(gate, admissions) -> None:
    for admission in admissions:
        if admission.disconnect_task is not None:
            admission.disconnect_task.cancel()
            await asyncio.gather(admission.disconnect_task, return_exceptions=True)
        await gate.release(admission.busy)


def test_untagged_requests_borrow_idle_slots_beyond_the_ceiling(tmp_path) -> None:
    async def exercise() -> None:
        gate_file = tmp_path / "router-gate.json"
        _write_gate(gate_file, width=4, untagged_width=2)
        gate = router_mod._GenerationGate(gate_file)
        untagged = await _admit_all(gate, [None, None, None, None])
        await _settle(lambda: gate.in_flight == 4)
        assert gate.in_flight == 4
        assert gate.waiting == 0
        await _release_all(gate, [task.result() for task in untagged])
        assert gate._untagged_in_flight == 0

    asyncio.run(exercise())


def test_a_released_keyed_slot_does_not_change_unkeyed_occupancy(tmp_path) -> None:
    async def exercise() -> None:
        gate_file = tmp_path / "router-gate.json"
        _write_gate(gate_file, width=4, untagged_width=1)
        gate = router_mod._GenerationGate(gate_file)
        keyed = await gate.acquire(_never_disconnects, run_id="run")
        unkeyed = await _admit_all(gate, [None, None])
        assert gate._untagged_in_flight == 2
        await _release_all(gate, [keyed])
        assert gate._untagged_in_flight == 2
        await _release_all(gate, [task.result() for task in unkeyed])
        assert gate._untagged_in_flight == 0

    asyncio.run(exercise())


def test_a_width_wide_untagged_bound_admits_as_before(tmp_path) -> None:
    """The control: with the bound at the width, untagged callers fill the gate."""

    async def exercise() -> None:
        gate_file = tmp_path / "router-gate.json"
        _write_gate(gate_file, width=3, untagged_width=3)
        gate = router_mod._GenerationGate(gate_file)

        tasks = await _admit_all(gate, [None, None, None])
        await _settle(lambda: gate.in_flight == 3)
        assert gate.in_flight == 3
        assert gate.waiting == 0
        await _release_all(gate, [task.result() for task in tasks])

    asyncio.run(exercise())


def test_an_absent_untagged_width_leaves_the_width_alone(tmp_path) -> None:
    async def exercise() -> None:
        gate_file = tmp_path / "router-gate.json"
        _write_gate(gate_file, width=3, untagged_width=None)
        gate = router_mod._GenerationGate(gate_file)
        assert gate.settings().untagged_width is None

        tasks = await _admit_all(gate, [None, None, None])
        await _settle(lambda: gate.in_flight == 3)
        assert gate.in_flight == 3
        await _release_all(gate, [task.result() for task in tasks])

    asyncio.run(exercise())


def test_a_malformed_untagged_width_is_refused(tmp_path) -> None:
    gate_file = tmp_path / "router-gate.json"
    gate_file.write_text(
        json.dumps({"width": 4, "wait_seconds": 5.0, "untagged_width": -1}),
        encoding="utf-8",
    )
    gate = router_mod._GenerationGate(gate_file)
    try:
        gate._settings_from_payload(json.loads(gate_file.read_text(encoding="utf-8")))
    except ValueError as exc:
        assert "untagged_width" in str(exc)
    else:  # pragma: no cover - the refusal is the behaviour under test
        raise AssertionError("a negative untagged_width was accepted")


def test_an_untagged_wait_does_not_close_the_gate_to_runs() -> None:
    ledger = router_mod._AdmissionLedger()
    now = 10_000.0
    for index in range(10):
        # Untagged requests that waited far past the bound.
        interval = ledger.admit(None, now=now - 60 + index, arrived=now - 400 + index)
        ledger.release(interval, now=now - 50 + index)
    for index in range(5):
        interval = ledger.admit(
            f"r-{index}", now=now - 30 + index, arrived=now - 31 + index
        )
        ledger.release(interval, now=now - 20 + index)

    figures = ledger.snapshot(now=now, effective_width=12, verdict="open")

    assert figures["gate_wait_p90_seconds"] is not None
    assert figures["gate_wait_p90_seconds"] <= 1.0
    assert figures["worker_slots_reason"] is None
