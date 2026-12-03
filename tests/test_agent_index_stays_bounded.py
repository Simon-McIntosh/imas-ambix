"""The node-local index stays under its stated bound.

The index lives on the fleet node's small runtime disk, so it must never grow
past the bound it declares, and the space a trim frees must reach the
filesystem rather than staying inside SQLite's free pages.

Meeting the bound is not the whole claim. A trim that met it by deleting the
figures the monitor reads would satisfy the size and destroy the instrument, and
so would one that answered an old period by dropping it without the snapshots
being able to reach it. Each is asserted here directly, because each fails in a
way a file-size check cannot see.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

from imas_ambix.agent import index_placement, telemetry_ingest, watch
from imas_ambix.agent.telemetry_index import (
    DEFAULT_INDEX_BOUND_BYTES,
    RETAINED_INDEX_SECONDS,
    TelemetryIndex,
)

_BASE = _dt.datetime(2026, 11, 1, tzinfo=_dt.UTC)

#: The bound the tests run at. A production store is filled with hundreds of
#: megabytes of traffic against the gigabyte default; the bound is a parameter
#: of the same code path, so the store here is filled past a small one.
_BOUND = 2_500_000

#: One row every minute for this many hours. Five days of record against a one
#: day floor leaves the baseline well above its bound and leaves room for the
#: retained day to sit well below it.
_HOURS = 120

_FILLER = "x" * 700


def _at(seconds: float) -> float:
    return _BASE.timestamp() + seconds


def _row(seconds: int) -> dict[str, object]:
    moment = _BASE + _dt.timedelta(seconds=seconds)
    return {
        "timestamp": moment.isoformat(),
        "job_id": "1277001",
        "profile_slug": "deepseek-v4-1-flash",
        "served_name": "deepseek-v4.1-flash",
        "gpus": 4,
        "num_requests_running": 12,
        "engine": {
            "family": "sglang",
            "generation_tokens": 1000.0 + seconds * 7,
            "prompt_tokens": 500.0 + seconds * 3,
        },
        "filler": _FILLER,
    }


def _index_bytes(index_path: Path) -> int:
    """The bytes the store occupies: its file and its write-ahead log."""
    total = index_path.stat().st_size
    wal = index_path.with_name(index_path.name + "-wal")
    if wal.exists():
        total += wal.stat().st_size
    return total


def _row_count(index_path: Path, start: float, end: float) -> int:
    with TelemetryIndex.readonly(index_path) as index:
        row = index._conn.execute(
            "SELECT COUNT(*) FROM sample WHERE ts_epoch >= ? AND ts_epoch < ?",
            (start, end),
        ).fetchone()
    return int(row[0])


def _newest(index_path: Path) -> float:
    with TelemetryIndex.readonly(index_path) as index:
        row = index._conn.execute("SELECT MAX(ts_epoch) FROM sample").fetchone()
    assert row is not None and row[0] is not None
    return float(row[0])


def _figures(index_path: Path, when: float) -> list[tuple[str, float | None, float]]:
    """The one-hour and one-day figures the monitor reads over the record."""
    periods = ((3600.0, "1 hour"), (86400.0, "1 day"))
    with TelemetryIndex.readonly(index_path) as index:
        rows = watch.ledger(index, now=when, periods=periods)
    return [(row.label, row.tokens_out, row.covered) for row in rows]


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    """A record and an index filled well past the bound, at the default bound."""
    record = tmp_path / "records"
    record.mkdir()
    source = record / "deepseek-v4-1-flash-1277001.jsonl"
    with source.open("w", encoding="utf-8") as handle:
        for seconds in range(0, _HOURS * 3600, 60):
            handle.write(json.dumps(_row(seconds)) + "\n")
    index_path = tmp_path / "watch-index.sqlite3"
    with TelemetryIndex(index_path) as index:
        index_placement.enable_wal(index)
        assert index.ingest([source]).rows_inserted == _HOURS * 60
        assert index.sample_count() == _HOURS * 60
    return record, index_path


def _retention_pass(record: Path, index_path: Path, now: float):
    with TelemetryIndex(index_path, bound_bytes=_BOUND) as index:
        return telemetry_ingest.retention_pass(
            index,
            record,
            manifest_dir=index_path.parent / "manifests",
            now=now,
            running=lambda: frozenset({"1277001"}),
        )


def test_the_stated_bound_is_one_gigabyte() -> None:
    assert DEFAULT_INDEX_BOUND_BYTES == 1_000_000_000


def test_one_retention_pass_brings_the_index_under_its_bound(tmp_path):
    """The pass enforces the bound, and the store is over it beforehand."""
    record, index_path = _prepare(tmp_path)
    newest = _newest(index_path)
    assert _index_bytes(index_path) > _BOUND
    before_figures = _figures(index_path, newest + 1.0)
    recent_start = newest - RETAINED_INDEX_SECONDS
    before_recent = _row_count(index_path, recent_start, newest + 1.0)

    report = _retention_pass(record, index_path, newest + 1.0)

    assert report.error is None
    assert report.removed == ()
    assert _index_bytes(index_path) < _BOUND
    assert _row_count(index_path, recent_start, newest + 1.0) == before_recent
    assert _figures(index_path, newest + 1.0) == before_figures


def test_a_period_the_index_sheds_is_answered_from_a_snapshot(tmp_path):
    """An old day is gone from the bounded store and reachable from a snapshot."""
    record, index_path = _prepare(tmp_path)
    newest = _newest(index_path)
    start, end = _at(0), _at(86400)
    with TelemetryIndex.readonly(index_path) as index:
        original = index.rows(start, end)
    assert len(original) == 24 * 60

    snapshots = tmp_path / "snapshots"
    assert index_placement.snapshot_index(index_path, directory=snapshots).exists()

    report = _retention_pass(record, index_path, newest + 1.0)
    assert report.error is None

    with TelemetryIndex.readonly(index_path) as index:
        assert index.rows(start, end) == []
    answered = index_placement.read_window_rows(
        index_path, start, end, directory=snapshots
    )
    assert answered == original


def test_a_store_under_its_bound_is_left_untouched(tmp_path):
    """Nothing is deleted to meet a bound the store already meets."""
    _, index_path = _prepare(tmp_path)
    before = _index_bytes(index_path)
    with TelemetryIndex(index_path, bound_bytes=before) as index:
        report = index.trim_to_bound()
    assert report.samples_removed == 0
    assert report.rollups_removed == 0
    assert report.retained_from is None
    assert _row_count(index_path, _at(0), _at(_HOURS * 3600)) == _HOURS * 60


def test_the_most_recent_day_is_kept_even_when_it_alone_exceeds_the_bound(tmp_path):
    """An unreachable bound is reported, not met by deleting the monitor's day."""
    _, index_path = _prepare(tmp_path)
    newest = _newest(index_path)
    start = newest - RETAINED_INDEX_SECONDS
    before_recent = _row_count(index_path, start, newest + 1.0)
    with TelemetryIndex(index_path, bound_bytes=1) as index:
        report = index.trim_to_bound()
    assert report.samples_removed > 0
    assert report.after_bytes > 1
    assert report.retained_from is not None
    assert _row_count(index_path, start, newest + 1.0) == before_recent
