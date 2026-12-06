"""The derived index reproduces what the record says, and only once."""

from __future__ import annotations

import datetime as _dt
import gzip
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

import imas_ambix.agent.telemetry_index as telemetry_index
from imas_ambix.agent import serving_receipts
from imas_ambix.agent.receipt_bins import summarise_receipt_rows
from imas_ambix.agent.serving_receipts import tier_paths
from imas_ambix.agent.telemetry_index import (
    BOOT_SCOPE,
    FIRST_RECEIPT_HOUR,
    HOST_SCOPE,
    UNKNOWN_BOOT_ID,
    UNKNOWN_HOST,
    UNKNOWN_HOST_SCOPE,
    TelemetryIndex,
    discover,
    key_scope,
    local_boot_id,
    measure_row,
    one_tier_per_job,
    receipts_host,
    receipts_job_id,
    receipts_tier,
    resolve_boot_id,
    resolve_host,
    row_boot_id,
)
from imas_ambix.agent.telemetry_ingest import tick
from imas_ambix.agent.telemetry_store import run_compaction

_BASE = _dt.datetime(2026, 9, 20, 6, 0, 0, tzinfo=_dt.UTC)

# Two canonical boot identifiers in the lowercase form the producer accepts.
_BOOT_BEFORE = "3f8a1c2e-9b4d-4e6f-8a1b-2c3d4e5f6071"
_BOOT_AFTER = "7d2e4f60-1a3b-4c5d-9e8f-0a1b2c3d4e5f"


def _at(seconds: float) -> float:
    return _BASE.timestamp() + seconds


def _row(seconds: float, **overrides: object) -> dict:
    """One recorder-shaped sample, with an interval and a cumulative counter."""
    row = {
        "timestamp": (_BASE + _dt.timedelta(seconds=seconds)).isoformat(),
        "job_id": "1273253",
        "profile_slug": "deepseek-v4-1-flash",
        "served_name": "deepseek-v4.1-flash",
        "gpus": 4,
        "prefix_cache_query_delta": 10 + int(seconds),
        "spec_draft_tokens": 100 + int(seconds),
        "num_requests_running": 12,
        "kv_cache_usage_perc": 0.42,
        "engine": {
            "family": "sglang",
            "generation_tokens": 1000.0 + seconds * 7,
            "prompt_tokens": 500.0 + seconds * 3,
        },
    }
    row.update(overrides)
    return row


def _engine_tokens(value: float) -> dict:
    """A row's engine section carrying one cumulative counter reading."""
    return {"family": "sglang", "generation_tokens": value}


def _write(path: Path, rows: list[dict], **kwargs: object) -> None:
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _direct_rows(path: Path) -> list[dict]:
    """Read the record the way any other reader would."""
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def test_reingesting_one_record_inserts_no_second_copy(tmp_path):
    """One record ingested twice is one record: asserted on every path in."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5), _row(10)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        first = index.ingest([source])
        after_first = index.sample_count()
        second = index.ingest([source])
        third = index.ingest([source])

        assert first.rows_inserted == 3
        assert after_first == 3
        assert second.rows_inserted == 0
        assert third.rows_inserted == 0
        assert index.sample_count() == after_first
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(11)) == (
            10 + 15 + 20
        )


def test_reingest_after_lost_tail_state_is_still_one_copy(tmp_path):
    """Content identity is the inode and offset, not the tail bookkeeping.

    A state file that is lost -- a fresh index over files already ingested, a
    rebuild that keeps its samples -- must not double-count, which is what the
    offset alone could not guarantee.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5), _row(10)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        # Forget how far the file was consumed; the bytes are unchanged.
        with index._conn:
            index._conn.execute("DELETE FROM source")
        report = index.ingest([source])

        assert report.rows_inserted == 0
        assert report.rows_duplicate == 3
        assert index.sample_count() == 3


def test_ingest_resumes_across_a_roll_without_gap_or_double_count(tmp_path):
    """A file rolled mid-stream is neither re-read nor skipped past its roll."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0), _row(5), _row(10)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        # Discovery is the caller's glob; the roll renames the file, so the
        # pattern must reach the name the old bytes now wear.
        index.ingest(discover(tmp_path, "serve.jsonl*"))
        assert index.sample_count() == 3

        # The recorder rolls: the live file keeps its bytes and gains a name,
        # a fresh file takes over the path, and the rolled one keeps growing
        # until its writer notices.
        rolled = tmp_path / "serve.jsonl.1"
        records.rename(rolled)
        _write(records, [_row(15), _row(20)])
        _write(rolled, [_row(12)])
        index.ingest(discover(tmp_path, "serve.jsonl*"))

        # 6 distinct lines written, 6 rows: the three renamed bytes were
        # recognised by inode and offset rather than counted again, and the
        # line appended after the roll was not lost with the old name.
        assert index.sample_count() == 6
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(60)) == (
            10 + 15 + 20 + 22 + 25 + 30
        )


def test_a_path_replaced_by_a_new_file_reads_only_the_new_bytes(tmp_path):
    """A new job's file at the same path is read, and the old one is not."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0), _row(5)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])

        # A new job takes over the path: new inode, offset zero, new bytes.
        records.unlink()
        _write(records, [_row(10)])
        index.ingest([records])

        assert index.sample_count() == 3
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(60)) == (
            10 + 15 + 20
        )


def test_restart_resumes_from_inode_and_offset(tmp_path):
    """A new process continues the tail rather than restarting it."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0), _row(5)])
    index_path = tmp_path / "index.db"

    with TelemetryIndex(index_path) as index:
        index.ingest([records])
    with TelemetryIndex(index_path) as reopened:
        assert reopened.ingest([records]).rows_inserted == 0
        _write(records, [_row(10)])
        report = reopened.ingest([records])
        assert report.rows_inserted == 1
        assert report.rows_duplicate == 0
        assert reopened.sample_count() == 3


def test_a_partial_trailing_line_waits_for_its_remainder(tmp_path):
    """A line still being written is left alone, then read exactly once."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5)])
    complete = source.stat().st_size
    with source.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(_row(10))[:40])

    with TelemetryIndex(tmp_path / "index.db") as index:
        assert index.ingest([source]).rows_inserted == 2
        assert index.sample_count() == 2

        with source.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(_row(10))[40:] + "\n")
        assert index.ingest([source]).rows_inserted == 1

        assert index.sample_count() == 3
        assert index.measurement_count("prefix_cache_query_delta") == 3
        span = index.counter_span("engine.generation_tokens", _at(-1), _at(11))
        assert span == pytest.approx(70.0)
    assert source.stat().st_size > complete


def test_a_malformed_complete_line_is_named_not_swallowed(tmp_path):
    """The index refuses a complete line it cannot read, naming where."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0)])
    with source.open("a", encoding="utf-8") as handle:
        handle.write('{"timestamp": "2026-09-20T06:00:05+00:00" \n')

    with (
        TelemetryIndex(tmp_path / "index.db") as index,
        pytest.raises(ValueError, match="invalid record JSON"),
    ):
        index.ingest([source])


def test_a_source_rebuilt_in_place_drops_its_stale_samples(tmp_path):
    """A rewritten file replaces its samples rather than adding to them."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5), _row(10)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        assert index.sample_count() == 3

        # Same inode, smaller file: the bytes past the new end are gone, so
        # the samples they produced are stale.
        os.truncate(source, 0)
        _write(source, [_row(0)])
        index.ingest([source])

        assert index.sample_count() == 1
        kept = index.rows(_at(-1), _at(60))
        assert len(kept) == 1
        # The record's own fields survive the key the read surface adds.
        assert {key: kept[0][key] for key in _row(0)} == _row(0)


def test_period_query_agrees_with_the_jsonl_computed_directly(tmp_path):
    """Token totals are checked against the record, not against the index."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(second) for second in range(0, 120, 5)])
    rows = _direct_rows(records)
    start, end = _at(20), _at(70)
    in_window = [row for row in rows if start <= _epoch(row) < end]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])

        assert index.sum_measurements("spec_draft_tokens", start, end) == sum(
            row["spec_draft_tokens"] for row in in_window
        )
        assert index.sum_measurements("prefix_cache_query_delta", start, end) == sum(
            row["prefix_cache_query_delta"] for row in in_window
        )

        # A cumulative counter's period figure is its endpoint advance, which
        # the direct computation takes from the same record independently.
        opening = max((row for row in rows if _epoch(row) <= start), key=_epoch)
        closing = max((row for row in rows if _epoch(row) < end), key=_epoch)
        assert index.counter_span(
            "engine.generation_tokens", start, end
        ) == pytest.approx(
            closing["engine"]["generation_tokens"]
            - opening["engine"]["generation_tokens"]
        )


def test_an_absent_measurement_is_not_a_zero(tmp_path):
    """Absence and a measured zero are different answers."""
    records = tmp_path / "serve.jsonl"
    _write(
        records,
        [
            _row(0, prefix_cache_query_delta=0),
            _row(5, prefix_cache_query_delta=0),
        ],
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(0), _at(10)) == 0.0
        )
        assert index.sum_measurements("prefix_cache_hit_delta", _at(0), _at(10)) is None
        assert index.sum_measurements("spec_accepted_tokens", _at(0), _at(10)) is None


def test_measure_row_keeps_only_observed_numbers():
    """Nulls, strings and booleans are not measurements."""
    measured = measure_row(
        {
            "timestamp": "2026-09-20T06:00:00+00:00",
            "job_id": "1273253",
            "gpus": 4,
            "kv_cache_usage_perc": None,
            "prefix_cache_query_delta": 0,
            "engine": {"family": "sglang", "generation_tokens": 12.5},
            "spec_num_accepted_per_pos": [3, 4],
        }
    )
    assert measured == {
        "gpus": 4.0,
        "prefix_cache_query_delta": 0.0,
        "engine.generation_tokens": 12.5,
        "spec_num_accepted_per_pos.0": 3.0,
        "spec_num_accepted_per_pos.1": 4.0,
    }


def test_time_weighted_mean_weights_each_gauge_by_time_held(tmp_path):
    """A gauge mean is weighted by how long each reading stood."""
    records = tmp_path / "serve.jsonl"
    _write(
        records,
        [
            _row(0, kv_cache_usage_perc=0.10),
            _row(10, kv_cache_usage_perc=0.50),
            _row(20, kv_cache_usage_perc=0.90),
        ],
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])
        # 10 s at 0.10 then 10 s at 0.50 over the window; the third sample
        # stands for no time inside it.
        assert index.time_weighted_mean("kv_cache_usage_perc", _at(0), _at(20)) == (
            pytest.approx(0.30)
        )
        assert index.time_weighted_mean("kv_cache_usage_perc", _at(0), _at(10)) == (
            pytest.approx(0.10)
        )
        assert index.time_weighted_mean("kv_other", _at(0), _at(20)) is None


def test_deleting_and_rebuilding_reproduces_every_query(tmp_path):
    """The index is disposable: a rebuild answers identically."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(second) for second in range(0, 60, 5)])
    index_path = tmp_path / "index.db"

    def probe(index: TelemetryIndex) -> dict:
        return {
            "count": index.sample_count(),
            "draft": index.sum_measurements("spec_draft_tokens", _at(0), _at(60)),
            "queries": index.sum_measurements(
                "prefix_cache_query_delta", _at(15), _at(45)
            ),
            "generation": index.counter_span(
                "engine.generation_tokens", _at(10), _at(50)
            ),
            "kv_mean": index.time_weighted_mean("kv_cache_usage_perc", _at(0), _at(55)),
            "absent": index.sum_measurements("prefix_cache_hit_delta", _at(0), _at(60)),
        }

    with TelemetryIndex(index_path) as index:
        index.ingest([records])
        before = probe(index)

    index_path.unlink()
    with TelemetryIndex(index_path) as rebuilt:
        report = rebuilt.ingest([records])
        after = probe(rebuilt)

    assert report.rows_inserted == 12
    assert before == after


def test_rebuild_in_place_matches_a_fresh_index(tmp_path):
    """A rebuild after a schema change reproduces the same answers."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(second) for second in range(0, 30, 5)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])
        index.rebuild([records])
        assert index.sample_count() == 6
        assert index.sum_measurements("spec_draft_tokens", _at(0), _at(30)) == sum(
            row["spec_draft_tokens"] for row in _direct_rows(records)
        )


def test_receipt_bins_reads_its_rows_from_the_index(tmp_path):
    """The interval aggregation has one owner, whichever store asks."""
    records = tmp_path / "serve.jsonl"
    rows = [
        _row(
            second,
            num_requests_running=12,
            generation_throughput_toks_per_s=480.0,
            prompt_throughput_toks_per_s=120.0,
            engine={
                "family": "sglang",
                "generation_tokens": 1000.0 + second * 7,
                "prompt_tokens": 500.0 + second * 3,
                "prefix_cache_hit_rate": 0.25,
            },
        )
        for second in (0, 5)
    ]
    _write(records, rows)

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([records])
        report = index.receipt_bins(_at(-1), _at(60))

    assert report == summarise_receipt_rows(rows)
    assert report.rows_read == 2
    assert report.bins[0].intervals == 2


def test_dropping_a_sample_cascades_to_its_measurements(tmp_path):
    """The declared foreign key is enforced: a dropped sample leaves no orphan."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0)])
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        assert index.ingest([source]).rows_inserted == 0
        assert index.measurement_count("spec_draft_tokens") == 1

        with index._conn:
            index._conn.execute("DELETE FROM sample")

        assert index.measurement_count("spec_draft_tokens") == 0
        assert (
            index._conn.execute(
                "SELECT COUNT(*) FROM measurement WHERE sample_id NOT IN "
                "(SELECT id FROM sample)"
            ).fetchone()[0]
            == 0
        )


def test_a_rewrite_that_is_not_shorter_still_replaces_its_samples(tmp_path):
    """A file rewritten in place at the same length is caught by content.

    Length alone cannot separate an append from a replacement: the rewritten
    file here is byte-for-byte the same size as the one already ingested, so a
    size comparison passes and the index would answer 60.0 from the values the
    discarded content produced rather than the 150.0 the file now carries.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(10), _row(20)])
    consumed_size = source.stat().st_size

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(-1), _at(60))
            == 10 + 20 + 30
        )

        source.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in (
                    _row(0, prefix_cache_query_delta=40),
                    _row(10, prefix_cache_query_delta=50),
                    _row(20, prefix_cache_query_delta=60),
                )
            ),
            encoding="utf-8",
        )
        assert source.stat().st_size == consumed_size

        index.ingest([source])
        assert index.sample_count() == 3
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(-1), _at(60))
            == 40 + 50 + 60
        )


def test_running_totals_are_differenced_and_intervals_are_summed(tmp_path):
    """The counter-versus-interval split, read through the two query shapes."""
    source = tmp_path / "serve.jsonl"
    _write(
        source,
        [
            _row(0, requests_seen_total=1000.0),
            _row(10, requests_seen_total=1100.0),
            _row(20, requests_seen_total=1250.0),
        ],
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])

        # Both cumulative routes in one assertion, so a red log shows WHICH
        # clause gave way: the suffix route alone, the listed route alone, or
        # both. Split across two assertions, either mutation would report the
        # same first failure, and the log could not say which clause was held.
        assert (
            index.sum_measurements("requests_seen_total", _at(0), _at(30)),
            index.sum_measurements("engine.generation_tokens", _at(0), _at(30)),
        ) == (None, None)
        assert index.counter_span("requests_seen_total", _at(-1), _at(30)) == 250.0

        assert index.measurement_count("engine.generation_tokens") == 3

        # A per-interval quantity is still a sum over the window.
        assert index.sum_measurements("spec_draft_tokens", _at(0), _at(30)) == (
            100 + 110 + 120
        )


def test_a_window_spanning_two_serves_totals_the_sum_of_its_runs(tmp_path):
    """A cumulative total is summed run by run, not read off two endpoints.

    A serve restart resets the counter, so the first reading of the window and
    the last belong to different runs. Differencing those two endpoints yields a
    figure no counter ever advanced -- negative here, and positive when the
    newer serve happens to be the further ahead -- and either reads exactly like
    a measured total. The window is partitioned at the restart instead, each run
    is differenced between its own endpoints, and the differences are summed.
    """
    early = tmp_path / "serve-a.jsonl"
    later = tmp_path / "serve-b.jsonl"
    _write(
        early,
        [
            _row(0, engine=_engine_tokens(1000.0)),
            _row(5, engine=_engine_tokens(1100.0)),
        ],
    )
    _write(
        later,
        [
            _row(10, job_id="1273254", engine=_engine_tokens(50.0)),
            _row(15, job_id="1273254", engine=_engine_tokens(150.0)),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([early, later])

        # Two endpoints straddling the restart difference negative; that is the
        # reading the partition exists to replace.
        assert index.counter_span("engine.generation_tokens", _at(0), _at(20)) < 0

        partition = index.partitioned_total("engine.generation_tokens", _at(0), _at(20))
        assert partition.runs == 2
        # 1100-1000 from the first serve, 150-50 from the second.
        assert partition.total == pytest.approx(200.0)


def test_readings_from_two_hosts_do_not_fragment_each_other(tmp_path):
    """Two hosts reporting over one stretch are two runs, not six.

    Read in plain time order, every alternation between the hosts looks like
    the key moving, so each stretch between two alternations opens a run of its
    own. Each fragment's first reading becomes its base, so the advance between
    one fragment's last reading and the next fragment's first is dropped, and a
    fragment holding a single reading contributes nothing at all. The figure
    that survives is smaller than either counter actually advanced and reads
    exactly like a measured total. Grouping the readings by key before
    differencing keeps each host's readings together, so each run is totalled
    between its own first and last reading.
    """
    here = tmp_path / "here" / "serve.jsonl"
    there = tmp_path / "there" / "serve.jsonl"
    here.parent.mkdir()
    there.parent.mkdir()
    _write(
        here,
        [
            _row(0, host="node-a", engine=_engine_tokens(1000.0)),
            _row(10, host="node-a", engine=_engine_tokens(1100.0)),
            _row(20, host="node-a", engine=_engine_tokens(1250.0)),
        ],
    )
    _write(
        there,
        [
            _row(1, host="node-b", engine=_engine_tokens(5000.0)),
            _row(11, host="node-b", engine=_engine_tokens(5300.0)),
            _row(21, host="node-b", engine=_engine_tokens(5600.0)),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-a") as index:
        index.ingest([here, there])

        partition = index.partitioned_total(
            "engine.generation_tokens", _at(0), _at(30)
        )
        assert partition.runs == 2
        # 1250-1000 on node-a, 5600-5000 on node-b.
        assert partition.total == pytest.approx(850.0)


def test_the_coverage_beside_a_total_is_the_union_of_its_runs(tmp_path):
    """Coverage is what the contributing runs account for, not the window.

    The two figures describe the same thing by construction, so a window far
    longer than the record that fills it must report the runs' own span. Laying the
    two serves end to end over a short stretch of a long window is the shape
    that would otherwise print the window's nominal length beside a much smaller
    total.
    """
    early = tmp_path / "serve-c.jsonl"
    later = tmp_path / "serve-d.jsonl"
    _write(
        early,
        [
            _row(0, engine=_engine_tokens(1000.0)),
            _row(5, engine=_engine_tokens(1100.0)),
        ],
    )
    _write(
        later,
        [
            _row(10, job_id="1273255", engine=_engine_tokens(50.0)),
            _row(15, job_id="1273255", engine=_engine_tokens(150.0)),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([early, later])
        partition = index.partitioned_total(
            "engine.generation_tokens", _at(0), _at(100)
        )
        # Each run spans 5 s of the 100 s window, and the union is their sum
        # because the runs are disjoint.
        assert partition.coverage == pytest.approx(10.0)
        assert partition.coverage != _at(100) - _at(0)


def test_the_coverage_counts_a_shared_stretch_of_time_once(tmp_path, monkeypatch):
    """The covered figure is a union: an overlap is counted once, not twice.

    Two recorders writing over one stretch of wall clock cover that stretch once
    between them, and summing their spans instead would report 40 s over a
    stretch of 30 s, reading every rate whose denominator this figure is low by
    the overlap. Spans that merely touch cover one continuous stretch, since
    nothing is uncovered across the join.

    The arithmetic is asserted directly because the overlap it rules out cannot be
    built through the store: a run is a contiguous slice of a time-ordered scan,
    so its clipped span can touch a neighbour's but never cross it. The caller is
    therefore asserted separately -- a total whose coverage came from summing the
    spans rather than from the union would leave the spy unentered, which is the
    regression the arithmetic alone cannot see.
    """
    assert telemetry_index._union_length([(0.0, 20.0), (10.0, 30.0)]) == pytest.approx(
        30.0
    )
    assert telemetry_index._union_length([(0.0, 20.0), (20.0, 40.0)]) == pytest.approx(
        40.0
    )
    assert telemetry_index._union_length([]) == 0.0

    seen: list[list[tuple[float, float]]] = []
    union = telemetry_index._union_length

    def spy(spans):
        seen.append(list(spans))
        return union(spans)

    monkeypatch.setattr(telemetry_index, "_union_length", spy)

    early = tmp_path / "serve-e.jsonl"
    later = tmp_path / "serve-f.jsonl"
    _write(
        early,
        [
            _row(0, engine=_engine_tokens(1000.0)),
            _row(60, engine=_engine_tokens(1300.0)),
        ],
    )
    _write(
        later,
        [
            _row(120, job_id="1273299", engine=_engine_tokens(5.0)),
            _row(180, job_id="1273299", engine=_engine_tokens(25.0)),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([early, later])
        index.partitioned_total("engine.generation_tokens", _at(-100), _at(600))

    assert seen, "coverage must be the union of the runs' spans"
    assert len(seen[0]) == 2
    assert [span[0] for span in seen[0]] == pytest.approx([_at(0), _at(120)])
    assert [span[1] for span in seen[0]] == pytest.approx([_at(60), _at(180)])


def test_a_lone_reading_in_the_window_is_effective_only_as_one_endpoint(tmp_path):
    """One reading cannot be differenced, so the total is absent and not zero.

    A reading inside the window with no earlier one to difference it against is
    one endpoint rather than two, so no run of the window advanced by a
    measurable amount and the total is ``None``. Reporting ``0.0`` there would
    be a claim the record does not support -- the figure a run observed and not
    advancing earns -- and a caller reading it as "no data" would understate the
    period instead of declaring it unknown.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(10, engine=_engine_tokens(1000.0))])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        partition = index.partitioned_total(
            "engine.generation_tokens", _at(0), _at(100)
        )
        assert partition.total is None
        assert partition.runs == 0
        assert partition.coverage == 0.0


def test_default_discovery_reaches_a_rolled_file(tmp_path):
    """The default pattern follows the naming a roll produces."""
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0), _row(5)])
    records.rename(tmp_path / "serve.jsonl.1")
    _write(records, [_row(10)])

    assert [path.name for path in discover(tmp_path)] == [
        "serve.jsonl",
        "serve.jsonl.1",
    ]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest(discover(tmp_path))
        assert index.sample_count() == 3
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(20)) == (
            10 + 15 + 20
        )


def test_a_rewrite_reusing_the_last_line_still_replaces_its_samples(tmp_path):
    """The final line surviving a rewrite is not evidence the region did.

    Asserted on the file rather than on the code: the rewriting text is the
    same length as what it replaces and its last line is byte-identical, so a
    check against the file's size, or against a digest of that last line,
    reports no change while the values the index holds belong to content the
    file no longer carries.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(10), _row(20)])
    consumed_size = source.stat().st_size
    last_line = source.read_text(encoding="utf-8").splitlines()[-1]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(60)) == (
            10 + 20 + 30
        )

        rewritten = [
            _row(0, prefix_cache_query_delta=40),
            _row(10, prefix_cache_query_delta=50),
            _row(20, prefix_cache_query_delta=30),
        ]
        source.write_text(
            "".join(json.dumps(row) + "\n" for row in rewritten), encoding="utf-8"
        )
        assert source.stat().st_size == consumed_size
        assert source.read_text(encoding="utf-8").splitlines()[-1] == last_line

        index.ingest([source])
        assert index.sample_count() == 3
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(60)) == (
            40 + 50 + 30
        )


def test_a_source_with_no_recorded_identity_is_read_again(tmp_path):
    """An unknown consumed region is re-read, not treated as unchanged.

    The recorded digest is cleared the way a source row written before the
    column existed would carry it, and the file is then rewritten at its own
    length. A missing identity compares equal to nothing, so treating NULL as
    agreement answers with the old content's values: 60 where the file sums to
    120.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(10), _row(20)])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        assert index.sum_measurements("prefix_cache_query_delta", _at(-1), _at(60)) == (
            10 + 20 + 30
        )
        with index._conn:
            index._conn.execute("UPDATE source SET prefix_sha = NULL")

        rewritten = [_row(0), _row(10), _row(20, prefix_cache_query_delta=90)]
        assert len("".join(json.dumps(row) + "\n" for row in rewritten)) == (
            source.stat().st_size
        )
        source.write_text(
            "".join(json.dumps(row) + "\n" for row in rewritten), encoding="utf-8"
        )

        index.ingest([source])
        assert index.sample_count() == 3
        assert index.sum_measurements("prefix_cache_query_delta", _at(-1), _at(60)) == (
            10 + 20 + 90
        )


def test_discovery_passes_over_a_name_that_merely_contains_jsonl(tmp_path):
    """Only the roll suffixes are selected; a longer name is not a record.

    A file whose name carries the suffix inside it is not one of the names a
    roll produces, so it is not offered to the parser. Selecting it costs the
    whole pass: the records beside it are never consumed.
    """
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0), _row(5)])
    records.rename(tmp_path / "serve.jsonl.1")
    _write(records, [_row(10)])
    (tmp_path / "my-notes.jsonl.summary").write_text("not a record\n", encoding="utf-8")

    assert [path.name for path in discover(tmp_path)] == [
        "serve.jsonl",
        "serve.jsonl.1",
    ]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest(discover(tmp_path))
        assert index.sample_count() == 3
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(20)) == (
            10 + 15 + 20
        )


def test_a_compressed_roll_is_refused_by_name(tmp_path):
    """A name the index cannot read is named and refused, never counted as zero.

    Selected but unreadable would report a source with no rows and no bytes,
    which is what a healthy empty file reports; refused by name, the caller
    learns which file it has to decompress.
    """
    records = tmp_path / "serve.jsonl"
    _write(records, [_row(0)])
    rolled = tmp_path / "serve.jsonl.2.gz"
    with gzip.open(rolled, "wb") as handle:
        for seconds in (5, 10):
            handle.write(json.dumps(_row(seconds)).encode("utf-8") + b"\n")

    assert [path.name for path in discover(tmp_path)] == [
        "serve.jsonl",
        "serve.jsonl.2.gz",
    ]

    with TelemetryIndex(tmp_path / "index.db") as index:
        with pytest.raises(ValueError) as raised:
            index.ingest(discover(tmp_path))
        assert "compressed roll" in str(raised.value)
        assert rolled.name in str(raised.value)
        assert index.sample_count() == 1


def _epoch(row: dict) -> float:
    return _dt.datetime.fromisoformat(row["timestamp"]).timestamp()


def _pin_inode(monkeypatch, inode: int) -> None:
    """Give every path the same inode, as two filesystems' numbering can."""
    real_stat = Path.stat

    def stat(path: Path, *args: object, **kwargs: object) -> os.stat_result:
        fields = list(real_stat(path, *args, **kwargs))
        fields[1] = inode
        return os.stat_result(fields)

    monkeypatch.setattr(Path, "stat", stat)


def test_a_row_naming_its_host_is_keyed_on_that_host(tmp_path):
    """A record that says where it was written is not attributed to its reader.

    A host the row records is the identity it is keyed by, whatever the index
    was told for the hostless case, or two hosts' readings would land under one
    key and the second writer's row would be dropped as a duplicate.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0, host="node-a"), _row(5, host="node-a")])

    with TelemetryIndex(tmp_path / "index.db", host="node-z") as index:
        index.ingest([source])
        kept = index._conn.execute("SELECT host FROM sample ORDER BY id").fetchall()
        assert [row["host"] for row in kept] == ["node-a", "node-a"]
        sources = index._conn.execute("SELECT host, path FROM source").fetchall()
        assert [(row["host"], row["path"]) for row in sources] == [
            ("node-a", str(source))
        ]


def test_a_row_naming_no_host_is_keyed_under_the_unknown_host_marker(tmp_path):
    """A record that names no machine has not said where it was written.

    A receipts directory on shared storage collects files written on the node
    that ran the serve and read from a login node, so the reading machine's
    nodename is not evidence of the writer. Adopting it keys the row under an
    identity nothing recorded, and -- because the same fallback also supplied
    the boot -- presents the reader's boot as the row's, so the row reads as
    keyed on a machine and a boot that are both inferred rather than recorded.
    """
    here = tmp_path / "plain.jsonl"
    named = tmp_path / "named.jsonl"
    _write(here, [_row(0), _row(5)])
    _write(named, [_row(5)])

    with TelemetryIndex(tmp_path / "own.db") as index:
        index.ingest([here])
        stored = index._conn.execute(
            "SELECT host, boot_id, key_kind FROM sample ORDER BY id"
        ).fetchall()
        assert [(row["host"], row["boot_id"], row["key_kind"]) for row in stored] == [
            (UNKNOWN_HOST, UNKNOWN_BOOT_ID, UNKNOWN_HOST_SCOPE),
            (UNKNOWN_HOST, UNKNOWN_BOOT_ID, UNKNOWN_HOST_SCOPE),
        ]
        # The reader's own identity appears nowhere in the row a caller holds.
        assert os.uname().nodename not in json.dumps(index.rows(_at(-1), _at(60)))
        assert "host+boot" not in json.dumps(index.rows(_at(-1), _at(60)))

    with TelemetryIndex(tmp_path / "other.db", host="node-b") as index:
        index.ingest([named])
        row = index._conn.execute("SELECT host FROM sample").fetchone()
        assert row["host"] == "node-b"


def test_the_host_key_is_the_recorded_one_or_the_unknown_marker():
    """A host enters the key only as recorded; the reader's name never does.

    The unknown-host marker is the outer dimension of the key kind: a row with
    no host of its own is announced as unknown-host whatever its boot resolved
    to, because a boot identity names one uninterrupted run of counters on one
    machine and a record that never named the machine has no such run.
    """
    assert resolve_host("node-a") == "node-a"
    assert resolve_host(None) == UNKNOWN_HOST
    assert resolve_host("") == UNKNOWN_HOST
    assert key_scope("node-a", BOOT_SCOPE) == BOOT_SCOPE
    assert key_scope("node-a", HOST_SCOPE) == HOST_SCOPE
    assert key_scope(UNKNOWN_HOST, BOOT_SCOPE) == UNKNOWN_HOST_SCOPE
    assert key_scope(UNKNOWN_HOST, HOST_SCOPE) == UNKNOWN_HOST_SCOPE


def test_a_receipts_name_yields_the_job_id_it_carries():
    """The digits before the ``.jsonl`` suffix, and nothing that merely looks
    like one."""
    assert receipts_job_id("deepseek-v4-1-flash-1271709.jsonl") == "1271709"
    assert receipts_job_id("/shared/receipts/serve-9.jsonl.1") == "9"
    assert receipts_job_id("serve-9.jsonl.1.gz") == "9"
    assert receipts_job_id("serve.jsonl") is None
    # A tier file is a derived sibling, not a receipts file's own name.
    assert receipts_job_id("summary-1271709.minute.jsonl") is None


def test_a_rolled_day_segment_yields_the_job_id_it_was_renamed_from():
    """The day a segment covers sits before the suffix, not in the job id.

    The recorder rolls its open record to one file per UTC day, so the file a
    serve is still appending to and every segment it has rolled name one job
    between them. A reader that stopped at the day would report a job id no
    serve ever had, and one that read the digits it found there would report
    the date instead.
    """
    assert receipts_job_id("deepseek-v4-1-flash-1280470.jsonl") == "1280470"
    assert receipts_job_id("deepseek-v4-1-flash-1280470.20261015.jsonl") == "1280470"
    assert receipts_job_id("deepseek-v4-1-flash-1280470.20261015.jsonl.gz") == "1280470"


def test_serving_receipts_defines_no_second_job_id_reader():
    """One name, one reader: the recorder re-exports the index's.

    A second parse beside the recorder drifts from this one the first time
    either learns a new name shape, and the two disagree silently on the files
    where it matters. The recorder's name resolves the very object defined
    here, so a name shape learned once is learned everywhere.
    """
    assert serving_receipts.receipts_job_id is receipts_job_id


def test_the_receipts_host_is_resolved_from_the_job_id(monkeypatch):
    """The job's node list is read parsably and expanded to one node per line.

    Two reads, because the scheduler compresses an allocation's nodes into a
    single hostlist token: ``-P`` keeps that token from being cut short at a
    column width, and ``scontrol show hostnames`` turns it into one line per
    machine. A one-node job passes through the expansion unchanged.
    """
    calls = []

    def fake_run(argv, **kwargs):
        calls.append(list(argv))
        if argv[0] == "sacct":
            return SimpleNamespace(returncode=0, stdout="98dci4-gpu-0003\n", stderr="")
        assert argv == ["scontrol", "show", "hostnames", "98dci4-gpu-0003"]
        return SimpleNamespace(returncode=0, stdout="98dci4-gpu-0003\n", stderr="")

    monkeypatch.setattr(telemetry_index.subprocess, "run", fake_run)
    assert receipts_host("/shared/receipts/deepseek-v4-1-flash-1271709.jsonl") == (
        "98dci4-gpu-0003"
    )
    assert calls == [
        ["sacct", "-j", "1271709", "-X", "-n", "-P", "-o", "NodeList"],
        ["scontrol", "show", "hostnames", "98dci4-gpu-0003"],
    ]


def test_a_job_that_does_not_resolve_is_refused_not_guessed(monkeypatch):
    """A name with no job id, a purged job, a placeholder, and a many-node job
    all refuse.

    A guess here is a key silently asserting a machine no row recorded, so
    every unresolved shape raises rather than falling back to the reader. The
    many-node case is the one the scheduler's own output makes easy to miss: a
    fourteen-node allocation is reported as a single compressed token, so
    counting the fields of that report sees one host, and the same token at the
    default column width reads ``98dci4-clu-[50+`` -- still one field, and not
    a hostname at all. Counting the lines of the expanded list is what separates
    one machine from many, and both shapes are refused here. The single line is
    not sufficient on its own either: a field ``sacct`` leaves empty prints the
    word ``None``, and ``scontrol`` echoes that word back as one line rather
    than rejecting it, so a placeholder is refused by name and an echoed token
    by its shape.
    """
    with pytest.raises(ValueError):
        receipts_host("serve.jsonl")

    def scheduler(
        sacct_stdout, hosts_stdout="", sacct_rc=0, hosts_rc=0, hosts_stderr=""
    ):
        def run(argv, **kwargs):
            if argv[0] == "sacct":
                return SimpleNamespace(
                    returncode=sacct_rc, stdout=sacct_stdout, stderr=""
                )
            return SimpleNamespace(
                returncode=hosts_rc, stdout=hosts_stdout, stderr=hosts_stderr
            )

        return run

    fourteen_nodes = "".join(f"98dci4-clu-{n}\n" for n in range(5073, 5087))

    for fake in (
        # Purged from sacct: a job that does not exist reports nothing and
        # exits zero, and the empty report names no node list.
        scheduler("", sacct_rc=0),
        # A field sacct left empty prints a placeholder, which scontrol echoes
        # back as one line rather than refusing.
        scheduler("None\n", "None\n"),
        # Fourteen nodes compressed into one token -- one field, many machines.
        scheduler("98dci4-clu-[5073-5086]\n", fourteen_nodes),
        # The same token truncated at the default column width: scontrol rejects
        # it on stderr, exits 0, and prints no node at all.
        scheduler(
            "98dci4-clu-[50+\n",
            "",
            hosts_stderr="Invalid hostlist: 98dci4-clu-[50+\n",
        ),
    ):
        monkeypatch.setattr(telemetry_index.subprocess, "run", fake)
        with pytest.raises(ValueError):
            receipts_host("deepseek-v4-1-flash-1271709.jsonl")


def test_an_unavailable_scheduler_refuses_the_promised_exception(monkeypatch):
    """A missing ``sacct`` or ``scontrol`` refuses with ``ValueError``.

    The tools may simply not be on the path, and the docstring promises a
    caller the same exception for that as for an unresolvable host: a caller
    catching ``ValueError`` to fall back to the unknown-host marker must not
    meet an ``OSError`` instead, which would abort the ingest rather than
    degrade it.
    """

    def missing(tool):
        def run(argv, **kwargs):
            if argv[0] == tool:
                raise FileNotFoundError(2, "No such file or directory", tool)
            return SimpleNamespace(returncode=0, stdout="98dci4-gpu-0003\n", stderr="")

        return run

    monkeypatch.setattr(telemetry_index.subprocess, "run", missing("sacct"))
    with pytest.raises(ValueError):
        receipts_host("deepseek-v4-1-flash-1271709.jsonl")

    monkeypatch.setattr(telemetry_index.subprocess, "run", missing("scontrol"))
    with pytest.raises(ValueError):
        receipts_host("deepseek-v4-1-flash-1271709.jsonl")


def test_two_hosts_at_one_inode_and_offset_are_both_kept(tmp_path, monkeypatch):
    """An inode names a file within one filesystem and nowhere else.

    Two machines recording a file of the same name at the same path produce the
    same ``(inode, offset)`` for readings that are not the same, so an index
    keyed on that pair alone stores the second machine's row as a duplicate of
    the first's and drops it -- no error, no count of what was lost, and nothing
    afterwards that tells the two apart. The inode is pinned here to reproduce
    what two filesystems' independent numbering makes collide in the record this
    index reads.
    """
    _pin_inode(monkeypatch, 424_242)
    here = tmp_path / "here" / "serve.jsonl"
    there = tmp_path / "there" / "serve.jsonl"
    here.parent.mkdir()
    there.parent.mkdir()
    _write(here, [_row(0, host="node-a"), _row(5, host="node-a")])
    _write(there, [_row(0, host="node-b"), _row(5, host="node-b")])

    with TelemetryIndex(tmp_path / "index.db", host="node-a") as index:
        report = index.ingest([here, there])

        assert report.rows_inserted == 4
        assert report.rows_duplicate == 0
        kept = index._conn.execute(
            "SELECT host, COUNT(*) AS n FROM sample GROUP BY host ORDER BY host"
        ).fetchall()
        assert [(row["host"], row["n"]) for row in kept] == [
            ("node-a", 2),
            ("node-b", 2),
        ]
        assert index._conn.execute("SELECT COUNT(*) FROM source").fetchone()[0] == 2
        assert index.sample_count() == 4


def test_two_boots_of_one_host_at_one_inode_and_offset_are_both_kept(
    tmp_path, monkeypatch
):
    """A hostname does not survive a reboot, and the counters prove it.

    The counters this record carries are cumulative, so they reset when the
    machine reboots. Two readings from one genuinely correct hostname on either
    side of a reboot therefore difference as a large drop, and nothing on either
    row says a reboot happened -- a real measurement of the wrong quantity.

    The inode is pinned here because two files on one filesystem cannot collide:
    the record this index reads is two machines', or one machine's across two
    boots, where the same path and the same inode occur in two filesystems that
    hand out their own numbering. Measured on this node, a search of 4,000
    candidates in /tmp (xfs, inodes from about 5,000) against the pytest temp
    filesystem (inodes near 39,761,983) found no match: the ranges do not
    overlap, so a collision is contrived here rather than waited for.
    """
    _pin_inode(monkeypatch, 424_242)
    before = tmp_path / "before" / "serve.jsonl"
    after = tmp_path / "after" / "serve.jsonl"
    before.parent.mkdir()
    after.parent.mkdir()
    _write(
        before,
        [
            _row(0, host="node-a", boot_id=_BOOT_BEFORE),
            _row(5, host="node-a", boot_id=_BOOT_BEFORE),
        ],
    )
    _write(
        after,
        [
            _row(0, host="node-a", boot_id=_BOOT_AFTER),
            _row(5, host="node-a", boot_id=_BOOT_AFTER),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-a") as index:
        report = index.ingest([before, after])

        assert report.rows_inserted == 4
        assert report.rows_duplicate == 0
        kept = index._conn.execute(
            "SELECT boot_id, COUNT(*) AS n FROM sample "
            "GROUP BY boot_id ORDER BY boot_id"
        ).fetchall()
        assert [(row["boot_id"], row["n"]) for row in kept] == [
            (_BOOT_BEFORE, 2),
            (_BOOT_AFTER, 2),
        ]
        # The boot is part of the source key, so one file spanning a reboot is
        # two sources rather than one whose rows contradict each other.
        assert (
            index._conn.execute(
                "SELECT COUNT(*) FROM source WHERE key_kind = ?", (BOOT_SCOPE,)
            ).fetchone()[0]
            == 2
        )
        assert index.sample_count() == 4


def test_a_row_with_an_unusable_boot_is_keyed_by_its_host_and_says_so(tmp_path):
    """A boot the producer refuses is a degraded key, announced and not dropped.

    The producer's parser raises on anything but a canonical lowercase
    identifier, and that strictness is not the index's to loosen. What the index
    must not do is store such a row as though it were keyed: an unkeyed row that
    looks keyed compares against keyed rows with nothing to say the guarantee
    holds on one side only.
    """
    source = tmp_path / "serve.jsonl"
    _write(
        source,
        [_row(0, host="node-a", boot_id="not-a-uuid"), _row(5, host="node-a")],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-z") as index:
        report = index.ingest([source])

        assert report.rows_inserted == 2
        rows = index._conn.execute(
            "SELECT host, boot_id, key_kind FROM sample ORDER BY id"
        ).fetchall()
        assert [(row["host"], row["boot_id"], row["key_kind"]) for row in rows] == [
            ("node-a", UNKNOWN_BOOT_ID, HOST_SCOPE),
            ("node-a", UNKNOWN_BOOT_ID, HOST_SCOPE),
        ]


def test_a_boot_identity_is_used_as_a_key_only_in_the_form_it_was_validated():
    """Every spelling the producer refuses degrades the key; the canonical one keys it.

    The empty string and an uppercase canonical identifier are both refused by
    the same shape check, so they degrade rather than half-key: a row stored
    under an uppercase spelling would never match its own lowercase spelling.
    """
    assert resolve_boot_id(_BOOT_BEFORE) == (_BOOT_BEFORE, BOOT_SCOPE)
    assert resolve_boot_id(None) == (UNKNOWN_BOOT_ID, HOST_SCOPE)
    for refused in ("not-a-uuid", UNKNOWN_BOOT_ID, _BOOT_BEFORE.upper()):
        assert resolve_boot_id(refused) == (UNKNOWN_BOOT_ID, HOST_SCOPE)


def test_a_row_carrying_its_identity_in_a_host_section_is_keyed_on_it(tmp_path):
    """The producer states the machine and the boot in a section of its own.

    Reading only the row's top level would leave the key inert against the one
    producer here that emits a boot identity at all, so the section is read for
    both -- and a host or boot named inside any other section is not this row's.
    """
    source = tmp_path / "serve.jsonl"
    _write(
        source,
        [
            _row(
                0,
                host={
                    "hostname": "node-a",
                    "boot_id": _BOOT_BEFORE,
                    "uptime_seconds": 12.5,
                },
            )
        ],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-z") as index:
        index.ingest([source])
        row = index._conn.execute(
            "SELECT host, boot_id, key_kind FROM sample"
        ).fetchone()
        assert (row["host"], row["boot_id"], row["key_kind"]) == (
            "node-a",
            _BOOT_BEFORE,
            BOOT_SCOPE,
        )


def test_the_recording_boot_is_the_one_this_process_is_on():
    """A boot identity read here is the producer's, or absent rather than raised.

    The value is read through the producer's own reader so a boot identifier
    means one thing in the record and in whatever consumes it; a machine with
    none to read is a state to key around, not one to fail on.
    """
    here = local_boot_id()
    assert here is None or resolve_boot_id(here) == (here, BOOT_SCOPE)
    assert row_boot_id({"host": {"boot_id": _BOOT_BEFORE}}) == _BOOT_BEFORE
    assert row_boot_id({"boot_id": _BOOT_AFTER}) == _BOOT_AFTER
    assert row_boot_id({"host": {"hostname": "node-a"}}) is None


def test_a_counter_span_between_two_hosts_is_declined_not_differenced(tmp_path):
    """A counter's advance is one machine's, so two hosts are not differenced.

    A window opening on one machine's reading and closing on another's yields
    the difference of two numbers that never described one counter: negative
    when the later reading is the further behind, positive when it is the
    further ahead, and both read exactly like a measured advance. The host is
    carried per file -- one recorder writes one file -- so two machines
    recording one path arrive as two files, which is the shape built here.
    """
    early = tmp_path / "early.jsonl"
    later = tmp_path / "later.jsonl"
    _write(
        early,
        [
            _row(0, host="node-a", engine=_engine_tokens(1000.0)),
            _row(5, host="node-a", engine=_engine_tokens(1100.0)),
        ],
    )
    _write(later, [_row(10, host="node-b", engine=_engine_tokens(50.0))])
    late_first = tmp_path / "late-first.jsonl"
    first = tmp_path / "first.jsonl"
    _write(late_first, [_row(0, host="node-b", engine=_engine_tokens(50.0))])
    _write(first, [_row(10, host="node-a", engine=_engine_tokens(1000.0))])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([early, later])
        # Both machines are in the index under their own keys, so the windows
        # below are read against a genuinely mixed record and not one host's.
        hosts = index._conn.execute(
            "SELECT DISTINCT host FROM sample ORDER BY host"
        ).fetchall()
        assert [row["host"] for row in hosts] == ["node-a", "node-b"]
        # One machine's readings alone still difference to its own advance.
        assert index.counter_span("engine.generation_tokens", _at(-1), _at(6)) == (
            pytest.approx(100.0)
        )
        # An endpoint on each host is declined, at both window ends.
        assert index.counter_span("engine.generation_tokens", _at(-1), _at(11)) is None
        assert index.counter_span("engine.generation_tokens", _at(-1), _at(15)) is None

    with TelemetryIndex(tmp_path / "reversed.db") as index:
        index.ingest([late_first, first])
        # The same pair the other way round, which would otherwise return the
        # larger figure of the two.
        assert index.counter_span("engine.generation_tokens", _at(-1), _at(11)) is None


def test_a_row_a_reader_gets_carries_the_key_it_was_stored_under(tmp_path):
    """A refused boot spelling is not read back as a boot identity.

    The stored columns hold the distinction between a row keyed on its boot and
    one keyed on its host alone, and a reader that takes the row's own spelling
    sees the second as the first: the refused text reads as the identity the
    store keyed on, when the key it holds is the unknown-boot sentinel. So the
    row a reader gets carries the resolved key and its kind, and the reboot
    guarantee is visible as absent exactly where it is.
    """
    source = tmp_path / "serve.jsonl"
    _write(
        source,
        [
            _row(0, host="node-a", boot_id=_BOOT_BEFORE),
            _row(5, host="node-a", boot_id="not-a-uuid"),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-z") as index:
        index.ingest([source])
        keyed, degraded = index.rows(_at(-1), _at(60))

        # The spelling the parser refused is not presented as a key anywhere in
        # the row a reader holds...
        assert "not-a-uuid" not in json.dumps(degraded)
        # ...while the record this index was read from still carries it.
        assert _direct_rows(source)[1]["boot_id"] == "not-a-uuid"

        # Each row carries the key it was stored under, and the kind of key.
        assert (keyed["host"], keyed["boot_id"], keyed["key_kind"]) == (
            "node-a",
            _BOOT_BEFORE,
            BOOT_SCOPE,
        )
        assert (degraded["host"], degraded["boot_id"], degraded["key_kind"]) == (
            "node-a",
            UNKNOWN_BOOT_ID,
            HOST_SCOPE,
        )


def test_one_file_spanning_a_reboot_keys_each_of_its_rows_apart(tmp_path):
    """The boot is resolved per row, because one file can span a reboot.

    A reboot leaves the hostname alone, so a file written across one carries
    two boots and only the rows themselves say where the change falls. Resolved
    once per file from its first named boot, every later row is keyed on a boot
    it was not written in -- silently, because the rows stay storable and the
    counters they carry then difference across a reset as though the machine
    had merely been quiet.
    """
    source = tmp_path / "serve.jsonl"
    _write(
        source,
        [
            _row(0, host="node-a", boot_id=_BOOT_BEFORE),
            _row(5, host="node-a", boot_id=_BOOT_AFTER),
            _row(10, host="node-a"),
        ],
    )

    with TelemetryIndex(tmp_path / "index.db", host="node-z") as index:
        index.ingest([source])
        stored = index._conn.execute(
            "SELECT boot_id FROM sample ORDER BY id"
        ).fetchall()
        assert [row["boot_id"] for row in stored] == [
            _BOOT_BEFORE,
            _BOOT_AFTER,
            _BOOT_AFTER,
        ]
        # The row that names no boot belongs to the boot that was writing the
        # file when it appeared, not to the reader's.
        assert [row["boot_id"] for row in index.rows(_at(-1), _at(60))] == [
            _BOOT_BEFORE,
            _BOOT_AFTER,
            _BOOT_AFTER,
        ]


def test_a_source_consumed_whole_and_untouched_is_not_read_again(tmp_path):
    """An unchanged source needs no file open or sample scan."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5)])
    index_path = tmp_path / "index.db"

    with TelemetryIndex(index_path) as index:
        assert index.ingest([source]).files_scanned == 1
        assert index.ingest([source]).files_scanned == 0, "re-read an unchanged source"


def test_a_source_that_grew_is_read_again_despite_the_skip(tmp_path):
    """The skip must never swallow rows appended after the consuming pass."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0)])
    index_path = tmp_path / "index.db"

    with TelemetryIndex(index_path) as index:
        index.ingest([source])
        _write(source, [_row(5)])
        report = index.ingest([source])

    assert report.files_scanned == 1
    assert report.rows_inserted == 1


def test_opening_writer_does_not_read_closed_verified_sources(tmp_path, monkeypatch):
    sources = [tmp_path / "one.jsonl", tmp_path / "two.jsonl"]
    for source in sources:
        _write(source, _many_rows(1000))
    index_path = tmp_path / "index.db"
    with TelemetryIndex(index_path) as index:
        assert index.ingest(sources).rows_inserted == 2000

    real_open = Path.open
    observed = {"opens": 0, "bytes": 0}

    class CountingReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            data = self.handle.read(size)
            observed["bytes"] += len(data)
            return data

    def counting_open(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if path in sources and args and args[0] == "rb":
            observed["opens"] += 1
            return CountingReader(handle)
        return handle

    monkeypatch.setattr(Path, "open", counting_open)
    with sources[0].open("rb") as handle:
        assert handle.read(1)
    assert observed == {"opens": 1, "bytes": 1}
    observed.update(opens=0, bytes=0)

    with TelemetryIndex(index_path) as reopened:
        assert observed == {"opens": 0, "bytes": 0}
        assert reopened.ingest(sources).files_scanned == 0
        assert observed == {"opens": 0, "bytes": 0}


def test_grown_source_reads_only_appended_bytes_and_identity_probes(
    tmp_path, monkeypatch
):
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    real_open = Path.open
    bytes_read = 0

    class CountingReader:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *args):
            return self.handle.__exit__(*args)

        def __getattr__(self, name):
            return getattr(self.handle, name)

        def read(self, size=-1):
            nonlocal bytes_read
            data = self.handle.read(size)
            bytes_read += len(data)
            return data

    def counting_open(path, *args, **kwargs):
        handle = real_open(path, *args, **kwargs)
        if path == source and args and args[0] == "rb":
            return CountingReader(handle)
        return handle

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        monkeypatch.setattr(Path, "open", counting_open)
        for row in (_row(1001), _row(1002)):
            with real_open(source, "a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            appended = len((json.dumps(row) + "\n").encode())
            bytes_read = 0
            assert index.ingest([source]).rows_inserted == 1
            assert bytes_read <= appended + 128 * 1024
            stored = index._conn.execute(
                "SELECT offset, prefix_sha FROM source ORDER BY offset DESC LIMIT 1"
            ).fetchone()
            with real_open(source, "rb") as handle:
                expected = hashlib.sha256(handle.read(stored["offset"])).hexdigest()
            assert stored["prefix_sha"] == expected
            prior_offset = stored["offset"]
    with TelemetryIndex(tmp_path / "index.db") as reopened:
        bytes_read = 0
        assert reopened.ingest([source]).files_scanned == 1
        assert bytes_read >= prior_offset
        row = _row(1003)
        with real_open(source, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        appended = len((json.dumps(row) + "\n").encode())
        bytes_read = 0
        assert reopened.ingest([source]).rows_inserted == 1
        assert bytes_read <= appended + 128 * 1024
        stored = reopened._conn.execute(
            "SELECT offset, prefix_sha FROM source ORDER BY offset DESC LIMIT 1"
        ).fetchone()
        with real_open(source, "rb") as handle:
            expected = hashlib.sha256(handle.read(stored["offset"])).hexdigest()
        assert stored["prefix_sha"] == expected
        row = _row(1004)
        with real_open(source, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row) + "\n")
        appended = len((json.dumps(row) + "\n").encode())
        bytes_read = 0
        assert reopened.ingest([source]).rows_inserted == 1
        assert bytes_read <= appended + 128 * 1024
        stored = reopened._conn.execute(
            "SELECT offset, prefix_sha FROM source ORDER BY offset DESC LIMIT 1"
        ).fetchone()
        with real_open(source, "rb") as handle:
            expected = hashlib.sha256(handle.read(stored["offset"])).hexdigest()
        assert stored["prefix_sha"] == expected


def test_a_rewrite_that_moves_the_modification_time_is_still_caught(tmp_path):
    """The skip holds only while both length and modification time stand still.

    A recorder, a roll and a compaction all write, so each moves the time; the
    digest comparison is what answers once anything has.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0), _row(5)])
    index_path = tmp_path / "index.db"

    with TelemetryIndex(index_path) as index:
        index.ingest([source])
        before = source.stat()
        # Equal-length content, so length alone cannot force the re-read and the
        # modification time is the only thing left to notice the rewrite. If the
        # lengths ever diverge this test stops measuring what it claims, so the
        # premise is asserted rather than assumed.
        source.write_text(
            "".join(
                json.dumps(row) + "\n"
                for row in (
                    _row(0, prefix_cache_query_delta=40),
                    _row(5, prefix_cache_query_delta=50),
                )
            ),
            encoding="utf-8",
        )
        assert source.stat().st_size == before.st_size, "rewrite changed the length"
        os.utime(
            source, ns=(before.st_mtime_ns + 1_000_000, before.st_mtime_ns + 1_000_000)
        )
        assert index.ingest([source]).files_scanned == 1, "skipped a rewritten source"


def test_mid_file_rewrite_waits_for_full_identity_interval(tmp_path):
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    original = source.read_bytes()
    changed = original.replace(
        b'"prefix_cache_query_delta": 510',
        b'"prefix_cache_query_delta": 910',
    )
    assert changed != original and len(changed) == len(original)
    midpoint = changed.index(b'"prefix_cache_query_delta": 910')
    assert 64 * 1024 < midpoint < len(changed) - 64 * 1024
    clock = [1000.0]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index._identity_clock = lambda: clock[0]
        index.ingest([source])
        before = source.stat()
        source.write_bytes(changed)
        os.utime(source, ns=(before.st_mtime_ns + 1_000_000,) * 2)
        assert index.ingest([source]).files_scanned == 1
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(500), _at(501))
            == 510
        )
        recorded_mtime = index._conn.execute(
            "SELECT mtime_ns FROM source ORDER BY offset DESC LIMIT 1"
        ).fetchone()["mtime_ns"]
        assert recorded_mtime == before.st_mtime_ns

        clock[0] += telemetry_index.FULL_IDENTITY_INTERVAL + 1
        assert index.ingest([source]).files_scanned == 1
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(500), _at(501))
            == 910
        )
        stored = index._conn.execute(
            "SELECT offset, prefix_sha FROM source ORDER BY offset DESC LIMIT 1"
        ).fetchone()
        assert (
            stored["prefix_sha"]
            == hashlib.sha256(source.read_bytes()[: stored["offset"]]).hexdigest()
        )


def test_restart_rejects_pending_middle_rewrite_without_an_append(tmp_path):
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    index_path = tmp_path / "index.db"
    original = source.read_bytes()
    changed = original.replace(
        b'"prefix_cache_query_delta": 510',
        b'"prefix_cache_query_delta": 910',
    )
    assert changed != original and len(changed) == len(original)

    with TelemetryIndex(index_path) as index:
        index.ingest([source])
        before = source.stat()
        source.write_bytes(changed)
        os.utime(source, ns=(before.st_mtime_ns + 1_000_000,) * 2)
        assert index.ingest([source]).rows_inserted == 0
        assert (
            index.sum_measurements("prefix_cache_query_delta", _at(500), _at(501))
            == 510
        )

    with TelemetryIndex(index_path) as reopened:
        assert reopened.ingest([source]).files_scanned == 1
        assert (
            reopened.sum_measurements("prefix_cache_query_delta", _at(500), _at(501))
            == 910
        )


def test_head_window_rewrite_is_detected_on_next_tick(tmp_path, monkeypatch):
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    original = source.read_bytes()
    changed = original.replace(
        b'"prefix_cache_query_delta": 10,',
        b'"prefix_cache_query_delta": 40,',
        1,
    )
    assert changed != original and len(changed) == len(original)
    assert len(changed) > 128 * 1024
    clock = [1000.0]

    with TelemetryIndex(tmp_path / "index.db") as index:
        index._identity_clock = lambda: clock[0]
        index.ingest([source])
        probes = []
        real_probe = telemetry_index._probe_windows

        def counting_probe(path, end):
            probes.append(end)
            return real_probe(path, end)

        monkeypatch.setattr(telemetry_index, "_probe_windows", counting_probe)
        before = source.stat()
        source.write_bytes(changed)
        os.utime(source, ns=(before.st_mtime_ns + 1_000_000,) * 2)
        assert index.ingest([source]).files_scanned == 1
        assert probes == [len(original)]
        assert index.sum_measurements("prefix_cache_query_delta", _at(0), _at(1)) == 40


def test_a_row_written_before_the_time_was_recorded_is_not_assumed_unchanged(tmp_path):
    """A null modification time means unknown, and unknown is not unchanged."""
    source = tmp_path / "serve.jsonl"
    _write(source, [_row(0)])
    index_path = tmp_path / "index.db"

    with TelemetryIndex(index_path) as index:
        index.ingest([source])
        index._conn.execute("UPDATE source SET mtime_ns = NULL")
        index._conn.commit()
        assert index.ingest([source]).files_scanned == 1, "trusted an unrecorded time"


_TOKEN_COUNTERS = (
    "engine.generation_tokens",
    "engine.prompt_tokens",
    "engine.uncached_prompt_tokens",
)


def _token_row(
    seconds: float, *, generation: float, prompt: float, uncached: float
) -> dict:
    """A recorder sample carrying the three cumulative token counters."""
    return _row(
        seconds,
        engine={
            "family": "sglang",
            "generation_tokens": generation,
            "prompt_tokens": prompt,
            "uncached_prompt_tokens": uncached,
        },
    )


def _tier_fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A raw receipts file and the minute and hour tiers it compacts to."""
    raw = tmp_path / "deepseek-v4-1-flash-1273253.jsonl"
    _write(
        raw,
        [
            _token_row(0, generation=1000.0, prompt=500.0, uncached=400.0),
            _token_row(30, generation=3000.0, prompt=1500.0, uncached=1200.0),
        ],
    )
    minute, hour = tier_paths(raw)
    run_compaction(raw, minute, hour)
    return raw, minute, hour


def _token_totals(index: TelemetryIndex) -> dict[str, float | None]:
    return {
        name: index.partitioned_total(name, _at(0), _at(60)).total
        for name in _TOKEN_COUNTERS
    }


def _held_tiers(index: TelemetryIndex) -> set[str]:
    """The tiers the index holds, read from the paths of its own sources."""
    return {
        receipts_tier(row["path"])[1]
        for row in index._conn.execute("SELECT DISTINCT path FROM source")
    }


def test_a_job_is_counted_once_even_when_its_raw_and_compacted_files_overlap(
    tmp_path,
):
    """A window offered at three tiers is counted once, from the finest.

    A raw receipts file and its minute and hour compactions carry the same
    counters for the same window, so ingesting all of them answers the window
    once per tier -- three times the traffic. Only the finest tier offered is
    read, and the totals are those of the raw file alone.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }

    with TelemetryIndex(tmp_path / "raw-only.db") as alone:
        alone.ingest([raw])
        assert _token_totals(alone) == expected

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)
        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"raw"}


def test_deleting_the_raw_file_moves_the_job_to_its_minute_tier_unchanged(
    tmp_path,
):
    """Removing the finest tier moves a job down without moving its totals.

    A retention policy deletes the raw file, so the job's samples must come from
    its minute tier instead. The raw samples already stored are removed in the
    pass that selects the minute tier, so the window is not counted from both,
    and the totals are unchanged because the tiers preserve them.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)
        assert _held_tiers(index) == {"raw"}

        raw.unlink()
        tick(index, tmp_path)

        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"minute"}


def test_a_job_falls_to_its_hour_tier_when_the_finer_tiers_are_gone(tmp_path):
    """Raw gone and minute gone leaves the hour tier as the finest offered."""
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }

    with TelemetryIndex(tmp_path / "index.db") as index:
        raw.unlink()
        minute.unlink()
        tick(index, tmp_path)

        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"hour"}


def test_a_job_whose_raw_file_is_empty_is_answered_from_its_minute_tier(tmp_path):
    """A raw file with no record line is absent, so the job reads from minute.

    The recorder creates a job's raw file and writes its first row a moment
    later, so the file can exist while holding nothing at all. Counting it as
    the finest tier would pin the job to a file with no samples and its window
    would read as uncovered, even though the minute tier holds them.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }
    raw.write_text("", encoding="utf-8")

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)

        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"minute"}


def test_a_job_whose_raw_file_has_no_parseable_row_is_answered_from_minute(
    tmp_path,
):
    """A raw file with no record line is absent, so the job reads from minute.

    The recorder writes one JSON object per line, so a raw file holding a
    non-blank line that is not a record carries no sample. Such a file offers
    the job nothing, is dropped from the selection, and the job reads from its
    minute tier with the minute totals.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }
    raw.write_text('{"timestamp": "2026-09-20T06:00:05+00:00" \n', encoding="utf-8")

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)

        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"minute"}


def test_a_job_with_no_raw_and_an_unparseable_minute_file_reads_hour(tmp_path):
    """A minute file with no record line is absent, so the job reads from hour.

    The absence a tier file carries is a property of the file, not of its
    resolution, so the check that drops a raw file with no parseable row drops
    a minute file the same way: a minute file of a blank line and a line that
    is not a record offers the job nothing, and counting it as the finest tier
    would pin the job to a file with no samples while its hour file held the
    rows. The job has no raw file, so the selection falls past both to hour.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }
    raw.unlink()
    minute.write_text(
        '\n{"timestamp": "2026-09-20T06:00:05+00:00" \n',
        encoding="utf-8",
    )

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)

        assert _token_totals(index) == expected
        assert _held_tiers(index) == {"hour"}


def test_a_job_keeps_its_minute_samples_when_its_selected_raw_file_raises(tmp_path):
    """A tier is dropped only after the selected one has been read.

    A job held on its minute tier keeps those samples when a row in a raw file
    is refused by the read. Dropping the minute samples before the raw read
    would strip the job for a replacement that never arrived.
    """
    raw, minute, hour = _tier_fixture(tmp_path)
    expected = {
        "engine.generation_tokens": pytest.approx(2000.0),
        "engine.prompt_tokens": pytest.approx(1000.0),
        "engine.uncached_prompt_tokens": pytest.approx(800.0),
    }
    raw.unlink()

    with TelemetryIndex(tmp_path / "index.db") as index:
        tick(index, tmp_path)
        assert _held_tiers(index) == {"minute"}
        assert _token_totals(index) == expected

        # The raw file reappears carrying a parseable record and then a line the
        # read refuses, so it is offered, selected as the finest tier, and the
        # raise must leave the minute samples the job already held in place.
        raw.write_text(
            '{"timestamp": "2026-09-20T06:00:00+00:00"}\n'
            '{"timestamp": "2026-09-20T06:00:05+00:00" \n',
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="invalid record JSON"):
            tick(index, tmp_path)

        assert _held_tiers(index) == {"minute"}
        assert _token_totals(index) == expected


def test_receipts_tier_reads_the_job_and_the_tier_from_the_name():
    """The job id and the tier are both in the name, and a roll does not move them."""
    assert receipts_tier("deepseek-v4-1-flash-1273253.jsonl") == ("1273253", "raw")
    assert receipts_tier("/shared/receipts/serve-9.jsonl.1") == ("9", "raw")
    assert receipts_tier("serve-9.jsonl.1.gz") == ("9", "raw")
    assert receipts_tier("serve-1273253.minute.jsonl") == ("1273253", "minute")
    assert receipts_tier("serve-1273253.hour.jsonl") == ("1273253", "hour")
    # A name carrying no job id is not one of a job's tiered files.
    assert receipts_tier("summary.jsonl") is None


def test_one_tier_per_job_keeps_the_finest_and_ignores_unkeyed_names():
    """The finest tier a job offers is selected; a name with no job is always kept."""
    raw = Path("serve-1001.jsonl")
    minute = Path("serve-1001.minute.jsonl")
    hour = Path("serve-1001.hour.jsonl")
    notes = Path("notes.jsonl")

    selected, chosen = one_tier_per_job([hour, minute, raw, notes])
    assert set(selected) == {raw, notes}
    assert chosen == {"1001": "raw"}

    selected, chosen = one_tier_per_job([hour, minute])
    assert set(selected) == {minute}
    assert chosen == {"1001": "minute"}

    selected, chosen = one_tier_per_job([hour, notes])
    assert set(selected) == {hour, notes}
    assert chosen == {"1001": "hour"}


def _many_rows(count: int) -> list[dict]:
    """*count* recorder samples a second apart, so each carries distinct bytes."""
    return [_row(second) for second in range(count)]


def _end_of_line(source: Path, lines: int) -> int:
    """The byte offset after the first *lines* newline-terminated lines."""
    return sum(
        len(line) for line in source.read_bytes().splitlines(keepends=True)[:lines]
    )


def test_ingest_commits_once_per_batch_not_once_per_row(tmp_path):
    """A 1000-row source commits once per batch, not once per row.

    The count is read from the connection's own trace callback, so it measures
    the COMMIT statements the store issued rather than the source's intent. The
    bound leaves room for the file-level writes beside the batches while still
    failing a pass that commits each sample on its own.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))

    statements: list[str] = []
    with TelemetryIndex(tmp_path / "index.db") as index:
        index._conn.set_trace_callback(statements.append)
        report = index.ingest([source], batch_rows=250)
        index._conn.set_trace_callback(None)

        assert report.rows_inserted == 1000
        assert index.sample_count() == 1000

    commits = [s for s in statements if s.strip().upper().startswith("COMMIT")]
    assert commits, "the trace recorded no commit, so it measures nothing"
    assert len(commits) <= 6, f"{len(commits)} commits for 1000 rows"


def test_a_pass_that_dies_between_batches_resumes_without_re_reading(
    tmp_path, monkeypatch
):
    """A pass killed after its second batch resumes there, re-reading nothing.

    The source offset the killed pass left behind is the end of the second
    batch's last line, and the samples of the third batch -- which never
    committed -- are gone with it. A second pass therefore reads only the rows
    past that offset and counts no duplicate, which is what makes the batch
    boundary a resume point rather than a place to re-do work.

    The second pass reads 500 of 1000 rows and the index holds 1000: both halves
    asserted, because a resume that re-read the whole file would also end at
    1000 samples while counting 500 duplicates.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    boundary = _end_of_line(source, 500)

    original = TelemetryIndex._insert
    seen = {"n": 0}

    def die_after_two_batches(self, *args, **kwargs):
        seen["n"] += 1
        if seen["n"] == 501:
            raise RuntimeError("killed after the second batch")
        return original(self, *args, **kwargs)

    with TelemetryIndex(tmp_path / "index.db") as index:
        monkeypatch.setattr(TelemetryIndex, "_insert", die_after_two_batches)
        with pytest.raises(RuntimeError):
            index.ingest([source], batch_rows=250)
        monkeypatch.setattr(TelemetryIndex, "_insert", original)

        row = index._conn.execute("SELECT offset FROM source").fetchone()
        assert row["offset"] == boundary, "the source did not stop at batch two"
        assert index.sample_count() == 500

        report = index.ingest([source], batch_rows=250)
        assert report.rows_inserted == 500
        assert report.rows_duplicate == 0, "the resume re-read a committed row"
        assert index.sample_count() == 1000


def test_a_batched_ingest_records_the_whole_region_digest(tmp_path):
    """The digest a batched pass records is the one an unbatched pass records.

    Every commit stores the digest of the bytes consumed up to that line, so the
    batch boundaries must not change the digest left at the end of the file: the
    incremental hash the batches extend must reach the same value as a pass that
    reads the whole file in one batch. The digest is also asserted against the
    file itself, so a value that merely agreed with another index could not pass.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, _many_rows(1000))
    whole = hashlib.sha256(source.read_bytes()).hexdigest()

    def final_digest(index_path: Path, batch_rows: int) -> tuple[str, int, int]:
        with TelemetryIndex(index_path) as index:
            index.ingest([source], batch_rows=batch_rows)
            row = index._conn.execute(
                "SELECT prefix_sha, offset, size FROM source"
            ).fetchone()
            return row["prefix_sha"], row["offset"], row["size"]

    batched, batched_offset, batched_size = final_digest(tmp_path / "batched.db", 250)
    single, single_offset, single_size = final_digest(tmp_path / "single.db", 10**9)

    assert batched_offset == batched_size == source.stat().st_size
    assert batched == single == whole


def test_a_reboot_spanning_source_skips_unchanged_file(tmp_path, monkeypatch):
    """A file keyed by two boots skips the row that reached its end.

    One receipts file spanning a reboot is keyed by two boots, so a batched pass
    writes a pre-reboot source row at its batch boundary beside a post-reboot
    row at the file's end. Reading an arbitrary one of the two sees a file
    consumed only to the boundary -- the pre-reboot row's offset is below its
    size -- so the fast path would decline and re-digest the consumed region.
    The row that reached the end skips the next tick without opening the file.
    """
    source = tmp_path / "serve.jsonl"
    source_bytes = [
        _row(0, host="node-a", boot_id=_BOOT_BEFORE),
        _row(5, host="node-a", boot_id=_BOOT_BEFORE),
        _row(10, host="node-a", boot_id=_BOOT_AFTER),
        _row(15, host="node-a", boot_id=_BOOT_AFTER),
    ]
    _write(source, source_bytes)
    index_path = tmp_path / "index.db"

    opened: list[str] = []
    hashed: list[int] = []
    real_open = Path.open
    real_hash = telemetry_index._hash_of

    def counting_open(self, *args, **kwargs):
        opened.append(str(self))
        return real_open(self, *args, **kwargs)

    def counting_hash(path, end, *args, **kwargs):
        hashed.append(end)
        return real_hash(path, end, *args, **kwargs)

    with TelemetryIndex(index_path) as index:
        # Two rows under the first boot, then two under the second, with a
        # batch of two: the first boot's rows end exactly on a batch boundary,
        # so the pre-reboot row sits at the boundary and the post-reboot row
        # lands at the file's end. The premise is asserted, because a file that
        # did not split this way would not exercise the skip.
        index.ingest([source], batch_rows=2)
        rows = index._conn.execute(
            "SELECT boot_id, offset, size FROM source ORDER BY offset"
        ).fetchall()
        assert [row["boot_id"] for row in rows] == [_BOOT_BEFORE, _BOOT_AFTER]
        assert rows[0]["offset"] < rows[0]["size"], "the file did not span two boots"
        assert rows[1]["offset"] == rows[1]["size"] == source.stat().st_size

        monkeypatch.setattr(Path, "open", counting_open)
        monkeypatch.setattr(telemetry_index, "_hash_of", counting_hash)
        assert telemetry_index._hash_of(source, 1) is not None
        assert hashed == [1] and opened == [str(source)]
        hashed.clear()
        opened.clear()
        second = index.ingest([source], batch_rows=2)

    assert second.files_scanned == 0, "re-read a source consumed to its end"
    assert opened == [], f"opened an unchanged source: {opened}"
    assert hashed == [], f"re-hashed a consumed source up to {hashed}"

    appended = _row(20, host="node-a", boot_id=_BOOT_AFTER)
    with real_open(source, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(appended) + "\n")
    new_line_bytes = len((json.dumps(appended) + "\n").encode())

    with TelemetryIndex(index_path) as index:
        third = index.ingest([source], batch_rows=2)

        assert third.files_scanned == 1
        assert third.rows_inserted == 1, "the appended line was not the only row read"
        assert third.rows_duplicate == 0, "the third pass re-read a committed row"
        assert third.bytes_read == new_line_bytes, "read more than the new line"
        assert index.sample_count() == 5


def test_a_retirement_and_vacuum_shrink_the_index_file(tmp_path):
    """Retiring a source and vacuuming gives its pages back to the filesystem.

    Dropping the rows alone leaves the file the same size, with the space held
    as free pages SQLite does not reclaim; the vacuum is what returns it.
    """
    records = tmp_path / "records"
    records.mkdir()
    raw = records / "deepseek-v4-1-flash-1273253.jsonl"
    _write(
        raw,
        [
            _token_row(
                index * 5,
                generation=float(index),
                prompt=1.0 + index,
                uncached=2.0 + index,
            )
            for index in range(4000)
        ],
    )
    path = tmp_path / "index.sqlite"
    with TelemetryIndex(path) as index:
        tick(index, records)
        before = path.stat().st_size
        assert index.forget([raw]) > 0, "no source rows were dropped"
        index.vacuum()
        after = path.stat().st_size

    assert after < before, f"the index did not shrink: {before} -> {after}"


def test_retirement_and_tier_deselection_share_source_deletion(tmp_path, monkeypatch):
    """Both paths discard a source through the same sample and source delete."""
    raw = tmp_path / "deepseek-v4-1-flash-1273253.jsonl"
    _write(raw, [_token_row(0, generation=1.0, prompt=2.0, uncached=3.0)])
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([raw])
        calls = []
        delete = index._delete_source_rows

        def spy(row):
            calls.append(row["path"])
            delete(row)

        monkeypatch.setattr(index, "_delete_source_rows", spy)
        assert index.forget([raw]) == 1
        assert index.sample_count() == 0
        index.ingest([raw])
        assert index.sample_count() == 1
        index._drop_deselected_tiers({"1273253": "minute"})
        assert index.sample_count() == 0
        assert calls == [str(raw), str(raw)]


def test_forget_removes_samples_kept_under_a_source_previous_path(tmp_path):
    """A rolled segment retains samples written under its open-record name."""
    raw = tmp_path / "deepseek-v4-1-flash-1273253.jsonl"
    segment = tmp_path / "deepseek-v4-1-flash-1273253.20260920.jsonl"
    rows = [
        _token_row(offset, generation=float(offset), prompt=1.0, uncached=2.0)
        for offset in (0, 5, 10)
    ]
    for row in rows:
        row["job_id"] = "1273253"
    _write(raw, rows[:2])

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([raw])
        raw.rename(segment)
        _write(segment, rows[2:])
        index.ingest([segment])
        sample_paths = {
            row["path"] for row in index._conn.execute("SELECT path FROM sample")
        }
        source_paths = {
            row["path"] for row in index._conn.execute("SELECT path FROM source")
        }
        assert sample_paths == source_paths == {str(raw), str(segment)}
        assert index.sample_count() == 3

        assert index.forget([segment]) == 1
        assert index.sample_count() == 0, "samples under the pre-roll path survived"
        assert index._conn.execute("SELECT count(*) FROM source").fetchone()[0] == 0


def _long_rows(days: int = 3, spacing: float = 300.0) -> list[dict]:
    """A continuous serve long enough that a bound must shed real history."""
    steps = int(days * 86400 / spacing)
    return [_row(step * spacing) for step in range(steps)]


def test_a_trim_moves_each_shed_hour_into_the_durable_summary(tmp_path):
    """Shedding an hour's samples keeps what that hour totalled.

    The hourly summary is the only record of a shed hour, so the pass must copy
    it out of the way before the samples go. A bound small enough to cut inside
    a three-day record proves the move: the summary survives, the samples do
    not, and the counter still reads the same across the whole span it covered.
    """
    source = tmp_path / "serve.jsonl"
    _write(source, _long_rows())
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        total_before = index.partitioned_total(
            "engine.prompt_tokens", _at(0), _at(3 * 86400)
        )
        mean_before = index.time_weighted_mean(
            "num_requests_running", _at(0), _at(3 * 86400)
        )
        samples_before = index.sample_count()
        report = index.trim_to_bound(index.index_bytes() // 2)

        assert report.samples_removed > 0
        assert index.sample_count() < samples_before
        durable = index._conn.execute(
            "SELECT COUNT(*) FROM durable_rollup WHERE segments IS NOT NULL"
        ).fetchone()[0]
        assert durable > 0, "a shed hour left no summary behind"
        # The summary of a shed hour is not also left in the hourly table, or
        # the two would describe the same stretch twice.
        overlapped = index._conn.execute(
            "SELECT COUNT(*) FROM hourly_rollup h JOIN durable_rollup d "
            "ON d.host = h.host AND d.boot_id = h.boot_id AND d.inode = h.inode "
            "AND d.name_id = h.name_id AND d.hour = h.hour"
        ).fetchone()[0]
        assert overlapped == 0

        total_after = index.partitioned_total(
            "engine.prompt_tokens", _at(0), _at(3 * 86400)
        )
        mean_after = index.time_weighted_mean(
            "num_requests_running", _at(0), _at(3 * 86400)
        )

    assert total_after.total == total_before.total
    assert total_after.coverage == total_before.coverage
    assert mean_after == pytest.approx(mean_before)


def test_forget_drops_the_durable_summary_of_a_shed_source(tmp_path):
    """A source that is forgotten leaves no summary answering for it."""
    source = tmp_path / "serve.jsonl"
    _write(source, _long_rows())
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        index.trim_to_bound(index.index_bytes() // 2)
        assert (
            index._conn.execute("SELECT COUNT(*) FROM durable_rollup").fetchone()[0] > 0
        )

        assert index.forget([source]) == 1
        assert (
            index._conn.execute("SELECT COUNT(*) FROM durable_rollup").fetchone()[0]
            == 0
        )
        assert index.sample_count() == 0


def test_rebuild_drops_the_durable_summaries_and_reproduces_the_record(
    tmp_path,
):
    """A rebuild starts from the record, not from summaries it never made."""
    source = tmp_path / "serve.jsonl"
    rows = _long_rows()
    _write(source, rows)
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        index.trim_to_bound(index.index_bytes() // 2)
        assert (
            index._conn.execute("SELECT COUNT(*) FROM durable_rollup").fetchone()[0] > 0
        )
        expected = index.partitioned_total(
            "engine.prompt_tokens", _at(0), _at(3 * 86400)
        ).total

        index.rebuild([source])
        assert index.sample_count() == len(rows)
        assert (
            index._conn.execute("SELECT COUNT(*) FROM durable_rollup").fetchone()[0]
            == 0
        )
        assert (
            index.partitioned_total(
                "engine.prompt_tokens", _at(0), _at(3 * 86400)
            ).total
            == expected
        )


def _daily_rows(day_start: float, hours: float, every: float = 300.0) -> list[dict]:
    """Recorder rows for *hours* of one day, one every *every* seconds."""
    count = int(hours * 3600 // every)
    rows = []
    for number in range(count):
        running = 6.0 + number % 3
        row = _row(day_start + number * every, num_requests_running=running)
        row["engine"]["requests_running"] = running
        rows.append(row)
    return rows


def test_one_window_held_in_two_files_is_counted_once(tmp_path):
    """A daily file repeating an earlier file's opening hours adds nothing.

    Two files of one serve carry the same readings over the repeated stretch,
    and a ledger counting both counts that stretch twice: the span a mean is
    compared with doubles, and the cumulative counters are differenced once
    per file. The repeated file is the same fixture with the repeat removed.
    """
    day = 86400.0
    morning = _daily_rows(0.0, 24.0)
    repeated = tmp_path / "both"
    repeated.mkdir()
    once = tmp_path / "once"
    once.mkdir()
    first = repeated / "deepseek-v4-flash-1262921.20260920.jsonl"
    _write(first, morning)
    second = repeated / "deepseek-v4-flash-1262921.20260921.jsonl"
    _write(second, _daily_rows(0.0, 10.0))
    _write(once / first.name, morning)
    for folder in (repeated, once):
        (folder / "deepseek-v4-flash-1262921.minute.jsonl").unlink(missing_ok=True)

    def ledger(folder: Path, name: str) -> tuple:
        from imas_ambix.agent.watch import ledger as period_rows

        index_path = tmp_path / f"{name}.db"
        with TelemetryIndex(index_path) as index:
            index.ingest(discover(folder, "deepseek-v4-flash-1262921.*.jsonl"))
            covered = index.time_weighted_means_with_coverage(
                ["engine.requests_running"], _at(0), _at(day)
            )["engine.requests_running"][2]
            prompt = index.partitioned_total("engine.prompt_tokens", _at(0), _at(day))
            generation = index.partitioned_total(
                "engine.generation_tokens", _at(0), _at(day)
            )
            rows = [
                (
                    row.label,
                    row.tokens_in,
                    row.tokens_out,
                    row.cost,
                    row.mean_running,
                    row.mean_running_covers,
                )
                for row in period_rows(index, now=_at(day))
            ]
            return (
                index.sample_count(),
                prompt.total,
                generation.total,
                covered,
                prompt.spans,
                rows,
            )

    with_repeat = ledger(repeated, "repeat")
    without = ledger(once, "plain")

    assert with_repeat == without
    assert with_repeat[3] <= day
    day_rows = [row for row in with_repeat[5] if row[0] == "1 day"]
    assert day_rows, with_repeat[5]
    assert day_rows[0][5] <= day


def _recovered_snapshot(
    path: Path, *, first_hour: int, hours: int, step: float
) -> Path:
    """An index snapshot in the shape a recovery reads: hourly summaries only."""
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE measurement_name (id INTEGER PRIMARY KEY, name TEXT UNIQUE, "
        "kind TEXT)"
    )
    connection.execute(
        "CREATE TABLE hourly_rollup (host TEXT, boot_id TEXT, inode INTEGER, "
        "name_id INTEGER, hour INTEGER, counter_diff REAL, gauge_integral REAL, "
        "coverage_seconds REAL, segments TEXT)"
    )
    connection.execute(
        "INSERT INTO measurement_name VALUES (1, 'engine.prompt_tokens', 'counter')"
    )
    cursor = 0.0
    for offset in range(hours):
        hour = first_hour + offset
        opening = {
            "ts": hour * 3600.0,
            "host": "h",
            "boot_id": "b",
            "job_id": "j",
            "value": cursor,
            "open_value": None,
        }
        cursor += step
        closing = dict(opening, ts=(hour + 1) * 3600.0, value=cursor)
        connection.execute(
            "INSERT INTO hourly_rollup VALUES ('h','b',7,1,?,?,0,3600,?)",
            (hour, step, json.dumps([[opening, closing]])),
        )
    connection.commit()
    connection.close()
    return path


def test_recovered_hours_survive_a_rebuild_from_later_receipts(tmp_path):
    """A rebuild from receipts that start later keeps the recovered hours."""
    first_hour = int(_at(0) // 3600) - 72
    snapshot = _recovered_snapshot(
        tmp_path / "snapshot.sqlite3",
        first_hour=first_hour,
        hours=3,
        step=100.0,
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        imported = index.import_recovered_hours(snapshot, identity="unit")
        assert imported["hours"] == 3
        start = first_hour * 3600.0
        end = (first_hour + 3) * 3600.0 + 1.0
        before = index.partitioned_total("engine.prompt_tokens", start, end)
        assert before.total == 300.0
        assert len(index.recovered_hours("engine.prompt_tokens", start, end)) == 3

        receipts = tmp_path / "serve.jsonl"
        _write(receipts, [_row(0), _row(5)])
        index.rebuild([receipts])

        after = index.partitioned_total("engine.prompt_tokens", start, end)
        assert after.total == before.total
        assert after.coverage == before.coverage
        assert len(index.recovered_hours("engine.prompt_tokens", start, end)) == 3


def test_an_hour_a_receipt_also_covers_is_counted_once(tmp_path):
    """At or after the first receipt hour the receipt answers, not the snapshot."""
    hour = FIRST_RECEIPT_HOUR + 10
    snapshot = _recovered_snapshot(
        tmp_path / "snapshot.sqlite3", first_hour=hour, hours=1, step=999.0
    )
    receipts = tmp_path / "serve.jsonl"
    # Two readings inside the same hour, 147 prompt tokens apart.
    beginning = _dt.datetime.fromtimestamp(hour * 3600, _dt.UTC)
    _write(
        receipts,
        [
            _row(1, timestamp=(beginning + _dt.timedelta(seconds=1)).isoformat()),
            _row(50, timestamp=(beginning + _dt.timedelta(seconds=50)).isoformat()),
        ],
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.import_recovered_hours(snapshot)
        index.ingest([receipts])
        total = index.partitioned_total(
            "engine.prompt_tokens", hour * 3600.0, (hour + 1) * 3600.0
        )
        # The recovered copy is not read for an hour the receipts own, so the
        # total is the receipt's own difference.
        assert total.total == 147.0
        assert index.hour_keys(
            "engine.prompt_tokens", hour * 3600.0, (hour + 1) * 3600.0
        ) == {hour}
        assert (
            index.recovered_hours(
                "engine.prompt_tokens", hour * 3600.0, (hour + 1) * 3600.0
            )
            == set()
        )


def test_recovered_hours_are_marked_with_their_source(tmp_path):
    """Every recovered row names the snapshot it came from."""
    hour = int(_at(0) // 3600)
    snapshot = _recovered_snapshot(
        tmp_path / "snapshot.sqlite3", first_hour=hour, hours=2, step=100.0
    )
    with TelemetryIndex(tmp_path / "index.db") as index:
        result = index.import_recovered_hours(snapshot, identity="recovered-2026-12")
        source = index._conn.execute(
            "SELECT path, sha256, identity, hours FROM recovered_source"
        ).fetchone()
        assert source["identity"] == "recovered-2026-12"
        assert source["hours"] == 2
        assert source["sha256"] == result["sha256"]
        assert source["sha256"] == hashlib.sha256(snapshot.read_bytes()).hexdigest()
        marked = index._conn.execute(
            "SELECT COUNT(*) FROM recovered_rollup WHERE source_id = ?",
            (index._conn.execute("SELECT id FROM recovered_source").fetchone()[0],),
        ).fetchone()[0]
        assert marked == 2


def test_importing_a_snapshot_twice_adds_no_rows(tmp_path):
    """A second import of the same snapshot replaces the first, not doubles it."""
    first_hour = int(_at(0) // 3600) - 24
    snapshot = _recovered_snapshot(
        tmp_path / "snapshot.sqlite3", first_hour=first_hour, hours=4, step=100.0
    )
    unpacked = tmp_path / "unpacked.sqlite3"
    unpacked.write_bytes(snapshot.read_bytes())
    start = first_hour * 3600.0
    end = (first_hour + 4) * 3600.0 + 1.0
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.import_recovered_hours(snapshot, identity="first", digest="d" * 64)
        rows_once = index._conn.execute(
            "SELECT COUNT(*) FROM recovered_rollup"
        ).fetchone()[0]
        total_once = index.partitioned_total("engine.prompt_tokens", start, end)

        # A different unpacked path, the same snapshot bytes and digest.
        index.import_recovered_hours(unpacked, identity="second", digest="d" * 64)

        assert (
            index._conn.execute("SELECT COUNT(*) FROM recovered_source").fetchone()[0]
            == 1
        )
        assert (
            index._conn.execute(
                "SELECT COUNT(*) FROM recovered_rollup"
            ).fetchone()[0]
            == rows_once
        )
        total_twice = index.partitioned_total("engine.prompt_tokens", start, end)
        assert total_twice.total == total_once.total
        assert total_twice.coverage == total_once.coverage


def test_recovered_hours_survive_the_size_bound_with_identical_totals(tmp_path):
    """A trim that sheds older samples keeps every recovered hour and its total."""
    source = tmp_path / "serve.jsonl"
    _write(source, _long_rows())
    first_hour = int(_at(0) // 3600) - 48
    snapshot = _recovered_snapshot(
        tmp_path / "snapshot.sqlite3", first_hour=first_hour, hours=4, step=100.0
    )
    start = first_hour * 3600.0
    with TelemetryIndex(tmp_path / "index.db") as index:
        index.ingest([source])
        index.import_recovered_hours(snapshot, identity="bound")
        end = _at(3 * 86400)
        before = index.partitioned_total("engine.prompt_tokens", start, end)
        recovered_before = index.recovered_hours(
            "engine.prompt_tokens", start, end
        )
        assert recovered_before == {first_hour + offset for offset in range(4)}

        report = index.trim_to_bound(index.index_bytes() // 2)

        assert report.samples_removed > 0
        after = index.partitioned_total("engine.prompt_tokens", start, end)
        assert after.total == before.total
        assert after.coverage == before.coverage
        assert (
            index.recovered_hours("engine.prompt_tokens", start, end)
            == recovered_before
        )


def test_rebuild_keeps_a_recovered_source_that_has_no_digest(tmp_path):
    """A source row recorded without a digest still rebuilds its hours."""
    first_hour = int(_at(0) // 3600) - 5
    with TelemetryIndex(tmp_path / "index.db") as index:
        # A source written by an importer that recorded no digest.
        with index._conn:
            cursor = index._conn.execute(
                "INSERT INTO recovered_source "
                "(path, sha256, identity, hours, first_hour, last_hour, "
                " imported_at) VALUES (?, NULL, ?, 1, ?, ?, 0.0)",
                ("/old/snapshot.sqlite3", "no-digest", first_hour, first_hour),
            )
            source_id = int(cursor.lastrowid)
            index._conn.execute(
                "INSERT INTO recovered_rollup "
                "(source_id, host, boot_id, inode, name_id, hour, "
                " gauge_integral, coverage_seconds, segments) "
                "VALUES (?, 'h', 'b', 7, ?, ?, 0, 3600, ?)",
                (
                    source_id,
                    index._ensure_name("engine.prompt_tokens"),
                    first_hour,
                    json.dumps(
                        [
                            [
                                {
                                    "ts": first_hour * 3600.0,
                                    "host": "h",
                                    "boot_id": "b",
                                    "job_id": "j",
                                    "value": 0.0,
                                    "open_value": None,
                                },
                                {
                                    "ts": (first_hour + 1) * 3600.0,
                                    "host": "h",
                                    "boot_id": "b",
                                    "job_id": "j",
                                    "value": 100.0,
                                    "open_value": None,
                                },
                            ]
                        ]
                    ),
                ),
            )
        start = first_hour * 3600.0
        end = (first_hour + 1) * 3600.0 + 1.0
        before = index.partitioned_total("engine.prompt_tokens", start, end)

        receipts = tmp_path / "serve.jsonl"
        _write(receipts, [_row(0), _row(5)])
        index.rebuild([receipts])

        after = index.partitioned_total("engine.prompt_tokens", start, end)
        assert after.total == before.total == 100.0
        assert index.record_start() == float(first_hour * 3600)


def _gap_snapshot(path: Path, *, day: int) -> Path:
    """One serving job's hourly summaries over a day whose sampling stopped.

    The summaries are the shape the recovered record holds: one job continuing,
    its recorder moving to a second host partway through the day, and a single
    late-written summary inside the seven-hour gap while it was away. The gap
    itself has no hour of its own, which is what makes the resumed hour the only
    place the counter's advance across it can be read.
    """
    # (hour offset, host, opening second, opening value, closing second, closing value)
    segments = [
        (-1, "gpu", 0.0, 69_000_000_000.0, 3599.0, 70_000_000_000.0),
        (0, "gpu", 0.0, 70_000_000_000.0, 3599.0, 70_100_000_000.0),
        (4, "late", 420.0, 71_000_000_000.0, 1800.0, 72_000_000_000.0),
        (7, "clu", 857.0, 72_500_000_000.0, 3599.0, 73_000_000_000.0),
        (8, "clu", 0.0, 73_000_000_000.0, 3599.0, 73_800_000_000.0),
        (9, "clu", 0.0, 73_800_000_000.0, 3599.0, 74_500_000_000.0),
        (10, "clu", 120.0, 74_500_000_000.0, 600.0, 74_900_000_000.0),
        (10, "gpu", 1200.0, 74_900_000_000.0, 3599.0, 75_300_000_000.0),
    ]
    cursor = 75_300_000_000.0
    for hour in range(11, 24):
        segments.append((hour, "gpu", 0.0, cursor, 3599.0, cursor + 125_000_000.0))
        cursor += 125_000_000.0
    connection = sqlite3.connect(path)
    connection.execute(
        "CREATE TABLE measurement_name (id INTEGER PRIMARY KEY, name TEXT UNIQUE, "
        "kind TEXT)"
    )
    connection.execute(
        "CREATE TABLE hourly_rollup (host TEXT, boot_id TEXT, inode INTEGER, "
        "name_id INTEGER, hour INTEGER, counter_diff REAL, gauge_integral REAL, "
        "coverage_seconds REAL, segments TEXT)"
    )
    connection.executemany(
        "INSERT INTO measurement_name (id, name, kind) VALUES (?, ?, 'counter')",
        [(1, "engine.prompt_tokens"), (2, "engine.generation_tokens")],
    )
    for name_id, divisor in ((1, 1.0), (2, 250.0)):
        for offset, host, first_s, first_v, last_s, last_v in segments:
            hour = day + offset
            opening = {
                "ts": hour * 3600.0 + first_s,
                "host": host,
                "boot_id": "b",
                "job_id": "1294597",
                "value": first_v / divisor,
                "open_value": None,
            }
            closing = dict(
                opening, ts=hour * 3600.0 + last_s, value=last_v / divisor
            )
            connection.execute(
                "INSERT INTO hourly_rollup VALUES (?, 'b', 7, ?, ?, ?, 0, ?, ?)",
                (
                    host,
                    name_id,
                    hour,
                    (last_v - first_v) / divisor,
                    last_s - first_s,
                    json.dumps([[opening, closing]]),
                ),
            )
    connection.commit()
    connection.close()
    return path


def test_a_day_across_a_sampling_gap_carries_its_advance_once(tmp_path):
    """The gap's advance is counted by the day and by exactly one of its hours.

    Sampling stops for seven hours while one job keeps serving, the recorder
    moves host twice more, and a single late-written summary lands inside the
    gap. Read as separate runs, the moved recorder's stretch is counted on top
    of the stretch the original host already spans, so the day reads above the
    counter's own advance; read hour by hour, the gap's advance belongs to no
    hour because the hour that resumed sampling has no predecessor within reach.
    The day must be the advance and the hours must sum to it, which together say
    neither that the gap was omitted nor that any hour was added twice.
    """
    day = int(_dt.datetime(2026, 11, 19, tzinfo=_dt.UTC).timestamp() // 3600)
    snapshot = _gap_snapshot(tmp_path / "snapshot.sqlite3", day=day)
    advance = 76_925_000_000.0 - 70_000_000_000.0
    start = day * 3600.0

    with TelemetryIndex(tmp_path / "index.db") as index:
        index.import_recovered_hours(snapshot, identity="unit")

        prompt = index.partitioned_total("engine.prompt_tokens", start, start + 86400)
        generation = index.partitioned_total(
            "engine.generation_tokens", start, start + 86400
        )
        assert prompt.total == pytest.approx(advance)
        assert generation.total == pytest.approx(advance / 250.0)
        # One job, one continuation: the moved recorder's stretch is part of the
        # same counter, not a second reading of it.
        assert prompt.runs == 1

        hours = [
            index.partitioned_total(
                "engine.prompt_tokens", start + hour * 3600, start + (hour + 1) * 3600
            ).total
            for hour in range(24)
        ]
        assert sum(value for value in hours if value) == pytest.approx(advance)
        assert all(value is None or value >= 0 for value in hours)
        # The resumed hour carries the gap; the days either side of it do not.
        assert hours[7] != pytest.approx(0.0)
        assert hours[1] is None and hours[6] is None
