"""The serving watcher derives its panels from the record, not from a probe.

Every test here builds a receipt record on disk, points the watcher at it, and
reads the figures back. Nothing binds a socket, and nothing measures a live
serve: if a figure on a panel could only come from an HTTP scrape, no test in
this file would pass.

The record is read through :mod:`imas_ambix.agent.telemetry_index`, so these
tests also fix the contract between the two: the watcher's period figures are
counter endpoints, its card figures are time-weighted means, and a quantity the
record never carried comes back absent rather than as zero.
"""

from __future__ import annotations

import datetime as _dt
import json
import os
import sqlite3
from pathlib import Path

import pytest

from imas_ambix.agent import watch
from imas_ambix.agent.telemetry_index import TelemetryIndex, discover

HOUR = 3600.0
MONTH = 2592000.0


class _RawIndex(TelemetryIndex):
    """Reference reader that computes counters and gauges from every raw row."""

    def _counter_window_rows(self, name, start, end):
        row = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?", (name,)
        ).fetchone()
        if row is None:
            return []
        opening = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?",
            (f"open.{name}",),
        ).fetchone()
        return self._conn.execute(
            "SELECT s.ts_epoch AS ts, s.host, s.boot_id, s.job_id, "
            "m.value, o.value AS open_value FROM measurement m "
            "JOIN sample s ON s.id = m.sample_id "
            "LEFT JOIN measurement o ON o.sample_id = s.id AND o.name_id = ? "
            "WHERE m.name_id = ? AND s.ts_epoch < ? "
            "ORDER BY s.ts_epoch, s.offset, s.host, s.boot_id",
            (None if opening is None else opening[0], row[0], end),
        ).fetchall()

    def time_weighted_mean(self, name, start, end):
        row = self._conn.execute(
            """
            WITH weighted AS (
                SELECT s.id AS sample_id,
                       MAX(0.0, MIN(
                           COALESCE(
                               LEAD(s.ts_epoch) OVER (
                                   PARTITION BY s.host, s.boot_id, s.inode
                                   ORDER BY s.ts_epoch, s.offset
                               ),
                               s.ts_epoch + COALESCE(
                                   s.ts_epoch - LAG(s.ts_epoch) OVER (
                                       PARTITION BY s.host, s.boot_id, s.inode
                                       ORDER BY s.ts_epoch, s.offset
                                   ), 0.0)
                           ), ?
                       ) - MAX(s.ts_epoch, ?)) AS weight
                FROM sample s WHERE s.ts_epoch IS NOT NULL
            )
            SELECT SUM(m.value * w.weight) AS num, SUM(w.weight) AS den
            FROM measurement m JOIN weighted w ON w.sample_id = m.sample_id
            WHERE m.name_id = (SELECT id FROM measurement_name
                               WHERE name = ? AND kind = 'interval')
              AND w.weight > 0
            """,
            (end, start, name),
        ).fetchone()
        return None if not row["den"] else float(row["num"]) / float(row["den"])

    def time_weighted_means(self, names, start, end):
        return {
            name: (present, mean)
            for name, (present, mean, _covered) in (
                self.time_weighted_means_with_coverage(names, start, end).items()
            )
        }

    def time_weighted_means_with_coverage(self, names, start, end):
        names = tuple(names)
        placeholders = ",".join("?" for _ in names)
        rows = self._conn.execute(
            "WITH weighted AS ("
            " SELECT s.id, MAX(0.0, MIN(COALESCE("
            " LEAD(s.ts_epoch) OVER (PARTITION BY s.host, s.boot_id, s.inode"
            " ORDER BY s.ts_epoch, s.offset),"
            " s.ts_epoch + COALESCE(s.ts_epoch - LAG(s.ts_epoch) OVER ("
            " PARTITION BY s.host, s.boot_id, s.inode"
            " ORDER BY s.ts_epoch, s.offset), 0.0)), ? )"
            " - MAX(s.ts_epoch, ?)) AS weight"
            " FROM sample s WHERE s.ts_epoch IS NOT NULL)"
            " SELECT n.name, SUM(m.value * w.weight) AS num, SUM(w.weight) AS den"
            " FROM weighted w JOIN measurement m ON m.sample_id = w.id"
            " JOIN measurement_name n ON n.id = m.name_id"
            f" WHERE n.name IN ({placeholders}) AND n.kind = 'interval'"
            " AND w.weight > 0 GROUP BY n.name",
            (end, start, *names),
        ).fetchall()
        means = {
            row["name"]: (
                float(row["num"]) / float(row["den"]),
                float(row["den"]),
            )
            for row in rows
        }
        return {
            name: (
                bool(self.measurement_count(name)),
                *means.get(name, (None, 0.0)),
            )
            for name in names
        }


def _first_difference(actual, expected, path="$"):
    """Name the first differing document field, including list positions."""
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in sorted(actual.keys() | expected.keys()):
            if key not in actual or key not in expected:
                return f"{path}.{key}"
            different = _first_difference(actual[key], expected[key], f"{path}.{key}")
            if different:
                return different
        return None
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path}.length"
        for position, (left, right) in enumerate(zip(actual, expected, strict=True)):
            different = _first_difference(left, right, f"{path}[{position}]")
            if different:
                return different
        return None
    return path if actual != expected else None


def _iso(epoch: float) -> str:
    return _dt.datetime.fromtimestamp(epoch, _dt.UTC).isoformat()


def _row(
    epoch: float,
    *,
    prompt_tokens: int,
    generation_tokens: int,
    cached_device: int | None = None,
    cached_external: int | None = None,
    utilisation: float | None = 50.0,
    temperature: float | None = 60.0,
) -> dict:
    """One receipt row carrying the canonical ``engine`` section.

    ``None`` means the scrape did not carry that series, so the key is left out
    entirely — which is what the recorder does, and the difference between an
    absent quantity and a measured zero is precisely what several tests below
    are about.
    """
    engine: dict[str, object] = {
        "family": "vllm",
        "model_id": "deepseek-v4-flash",
        "prompt_tokens": prompt_tokens,
        "generation_tokens": generation_tokens,
        "requests_running": 3,
        "requests_queued": 0,
        "kv_pool_occupancy": 0.25,
    }
    cached: dict[str, int] = {}
    if cached_device is not None:
        cached["device"] = cached_device
    if cached_external is not None:
        cached["external"] = cached_external
    if cached:
        engine["cached_prompt_tokens"] = cached
    row: dict[str, object] = {
        "timestamp": _iso(epoch),
        "job_id": "1234",
        "profile_slug": "deepseek-v4-flash",
        "served_name": "deepseek-v4-flash",
        "gpus": 4,
        "engine": engine,
    }
    if utilisation is not None or temperature is not None:
        row["cards"] = {
            "index_source": "nvidia-smi",
            "count": 1,
            "cards": [
                {
                    "read_index": 0,
                    "index": 0,
                    "utilisation_percent": utilisation,
                    "temperature_c": temperature,
                    "power_draw_w": 300.0,
                    "power_cap_w": 700.0,
                }
            ],
        }
    return row


def _write(tmp_path: Path, rows: list[dict], name: str = "serve.jsonl") -> Path:
    directory = tmp_path / "receipts"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / name
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    return directory


def _index(tmp_path: Path, rows: list[dict]) -> TelemetryIndex:
    directory = _write(tmp_path, rows)
    index = TelemetryIndex(tmp_path / "index.sqlite3")
    from imas_ambix.agent.telemetry_index import discover

    index.ingest(discover(directory))
    return index


def _dense_rows(now: float, *, steps: int = 40, spacing: float = 60.0) -> list[dict]:
    """A serve whose counters rise monotonically over a short, dense span."""
    rows = []
    for step in range(steps):
        epoch = now - steps * spacing + step * spacing
        rows.append(
            _row(
                epoch,
                prompt_tokens=step * 1000,
                generation_tokens=step * 100,
                cached_device=step * 400,
            )
        )
    return rows


def _spanning_rows(now: float) -> list[dict]:
    """One reading at each period bound, so every period has endpoints.

    A record dense enough to cover a month directly is tens of thousands of
    samples; endpoints one period apart are what a *continuously recorded*
    serve actually presents to each period window.
    """
    bounds = [MONTH, 604800.0, 86400.0, 3600.0, 60.0]
    return [
        _row(now - bound, prompt_tokens=1000 * (k + 1), generation_tokens=100 * (k + 1))
        for k, bound in enumerate(bounds)
    ]


def test_ledger_periods_are_populated_from_the_record(tmp_path: Path) -> None:
    """Every period the record spans gets a row, including the month."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    index = _index(tmp_path, _spanning_rows(now))
    rows = watch.ledger(index, now=now)
    labels = [row.label for row in rows]
    assert labels == ["1 hour", "1 day", "1 week", "1 month"]
    for row in rows:
        assert row.tokens_in is not None and row.tokens_in > 0
        assert row.tokens_out is not None and row.tokens_out > 0
    index.close()


def test_counters_are_differenced_not_summed(tmp_path: Path) -> None:
    """A period's tokens are the advance of the counter, not its total.

    The record's counter is cumulative, so summing the samples would return
    roughly twice the traffic the endpoints bound. The test asserts the
    difference exactly, which is what makes it fail if the span is ever
    replaced by a sum.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    rows = _dense_rows(now, steps=40, spacing=60.0)
    index = _index(tmp_path, rows)
    period = watch.ledger(index, now=now, periods=((3600.0, "1 hour"),))[0]
    # The window opens at the last sample at or before now-3600 and closes at
    # the last sample before now: 59 advance per step is not used; the counter
    # rises 1000 per step and 100 of the 40 steps fall in the hour.
    in_window = [
        row
        for row in rows
        if now - HOUR
        <= _dt.datetime.fromisoformat(str(row["timestamp"])).timestamp()
        < now
    ]
    first = in_window[0]["engine"]["prompt_tokens"]  # type: ignore[index]
    last = in_window[-1]["engine"]["prompt_tokens"]  # type: ignore[index]
    assert period.tokens_in == pytest.approx(float(last - first))
    summed = sum(row["engine"]["prompt_tokens"] for row in in_window)  # type: ignore[index]
    assert period.tokens_in != pytest.approx(float(summed))
    index.close()


def test_absent_quantity_is_none_and_not_zero(tmp_path: Path) -> None:
    """A series the record never carried reports nothing, not an idle zero."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    rows = _dense_rows(now, steps=40, spacing=60.0)
    for row in rows:
        row["engine"].pop("cached_prompt_tokens", None)  # type: ignore[union-attr]
    index = _index(tmp_path, rows)
    period = watch.ledger(index, now=now, periods=((3600.0, "1 hour"),))[0]
    assert period.cached is None
    # The uncached span is present, so the row is not simply missing data:
    # the record carried this period and declined to carry this quantity.
    assert period.tokens_in is not None
    index.close()


def test_utilisation_declines_on_thin_coverage(tmp_path: Path) -> None:
    """Two samples in an hour do not speak for the hour.

    The record here holds a handful of readings inside a one-hour period, so
    coverage is a few percent. Reporting their mean would describe the
    watcher's sampling rather than the deployment's load, so the figure is
    declined — and the same record at a short period, which it does cover,
    carries a utilisation.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    rows = [
        _row(now - 180 + step * 60, prompt_tokens=step * 10, generation_tokens=1)
        for step in range(3)
    ]
    index = _index(tmp_path, rows)
    # Two minutes of record inside an hour: refused.
    assert watch.card_utilisation(index, now - HOUR, now) is None
    # The same two minutes read over a five-minute window: reported.
    assert watch.card_utilisation(index, now - 300, now) == pytest.approx(50.0)
    index.close()


def test_a_period_carries_the_requests_running_and_not_only_the_cards(
    tmp_path: Path,
) -> None:
    """A card busy with one request reads as busy as a card serving a full gate.

    Every row has the card at 98% while the engine runs one request for the
    first half of the hour and nine for the second. The card's figure is 98
    across the hour whatever the load was; the period's mean requests running
    is the five that load averages to, which is what a width is read against.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    rows = _dense_rows(now, steps=61, spacing=60.0)
    for step, row in enumerate(rows):
        row["engine"]["requests_running"] = 1 if step < 30 else 9  # type: ignore[index]
        row["cards"]["cards"][0]["utilisation_percent"] = 98.0  # type: ignore[index]
    index = _index(tmp_path, rows)
    period = watch.ledger(index, now=now, periods=((3600.0, "1 hour"),))[0]
    assert period.utilisation == pytest.approx(98.0)
    assert period.mean_running == pytest.approx(5.0, abs=0.2)
    # Too little of the hour observed: declined with the card figure.
    assert watch.mean_requests_running(index, now - 30 * HOUR, now) is None
    index.close()


_USE_SPACING = 300.0


def _a_fortnight_of_use(now: float, *, use_from_day: int = 0) -> list[dict]:
    """Fifteen days of a serve, one sample every five minutes.

    Each day's ``requests_running`` is that day's index plus one, so the mean
    over any whole number of days is known by construction: the fifteen days
    average 8 and the last seven average 12. *use_from_day* leaves the running
    count out of every earlier day, which is what a record holding use data
    for only part of a period looks like.
    """
    days = 15
    steps = int(days * 86400 / _USE_SPACING)
    rows = []
    for step in range(steps):
        epoch = now - (steps - step) * _USE_SPACING
        day = int((epoch - (now - days * 86400)) // 86400)
        row = _row(epoch, prompt_tokens=step * 1000, generation_tokens=step * 100)
        if day < use_from_day:
            row["engine"].pop("requests_running")  # type: ignore[union-attr]
        else:
            row["engine"]["requests_running"] = day + 1  # type: ignore[index]
        rows.append(row)
    return rows


def _summary_mean(index: TelemetryIndex, start: float, end: float) -> float:
    """The mean requests running over a window, straight from the summaries.

    Assembles the store's own hourly and durable summary rows rather than
    calling the reader, so the figure the ledger reports can be compared with
    an independent pass over the same summaries.
    """
    name_id = index._conn.execute(
        "SELECT id FROM measurement_name WHERE name = ? AND kind = 'interval'",
        (watch.REQUESTS_RUNNING,),
    ).fetchone()[0]
    first, last = int(start // HOUR), int(end // HOUR)
    rows = index._conn.execute(
        "SELECT gauge_integral, coverage_seconds FROM hourly_rollup "
        "WHERE name_id = ? AND hour >= ? AND hour < ? "
        "AND gauge_integral IS NOT NULL "
        "UNION ALL "
        "SELECT d.gauge_integral, d.coverage_seconds FROM durable_rollup d "
        "WHERE d.name_id = ? AND d.hour >= ? AND d.hour < ? "
        "AND d.gauge_integral IS NOT NULL "
        "AND NOT EXISTS (SELECT 1 FROM hourly_rollup h "
        " WHERE h.host = d.host AND h.boot_id = d.boot_id "
        " AND h.inode = d.inode AND h.name_id = d.name_id "
        " AND h.hour = d.hour)",
        (name_id, first, last, name_id, first, last),
    ).fetchall()
    integral = sum(row[0] for row in rows)
    coverage = sum(row[1] for row in rows)
    assert coverage > 0
    return integral / coverage


def test_a_long_rows_use_figure_is_taken_over_the_summaries_it_holds(
    tmp_path: Path,
) -> None:
    """A month row's use figure covers the window it is labelled with.

    The record holds fifteen days of hourly summaries and only the samples
    the bound still keeps, which is what the deployed index looks like: a few
    days at sample resolution under a fortnight of summaries. The month row's
    figure must be the mean over the summaries still held -- 8, because the
    engine ran one to fifteen requests over the fifteen days -- and the week
    row's the mean over its own seven days, 12. Each is checked against an
    independent pass over the same summary rows and against the fixture's own
    construction, so a figure read from the retained samples alone (the newest
    two days, averaging about 15) fails here.
    """
    now = _dt.datetime(2026, 12, 3, 12, 0, tzinfo=_dt.UTC).timestamp()
    index = _index(tmp_path, _a_fortnight_of_use(now))

    report = index.trim_to_bound(index.index_bytes() // 4)
    assert report.samples_removed > 0
    oldest, newest = index._conn.execute(
        "SELECT MIN(ts_epoch), MAX(ts_epoch) FROM sample"
    ).fetchone()
    assert newest - oldest < 4 * 86400, "samples were not shed"
    assert newest - oldest > 86400, "the whole record was shed"

    rows = {row.label: row for row in watch.ledger(index, now=now)}
    for label, period, expected in (
        ("1 week", 7 * 86400, 12.0),
        ("1 month", 15 * 86400, 8.0),
    ):
        row = rows[label]
        independent = _summary_mean(index, now - period, now)
        assert row.mean_running == pytest.approx(independent, rel=0.02)
        assert row.mean_running == pytest.approx(expected, rel=0.02)

    document = watch.document(index, now=now, prices=[])
    published = {row["label"]: row for row in document["ledger"]}
    assert published["1 month"]["mean_running"] == pytest.approx(8.0, rel=0.02)
    assert published["1 month"]["mean_running_covers"] == pytest.approx(
        15 * 86400, rel=0.02
    )
    index.close()


def test_a_use_figure_says_which_span_it_covers(tmp_path: Path) -> None:
    """A figure drawn from part of a row says so, and does not pass for the row.

    The record spans fifteen days and the engine's running count is carried
    only over the last two, so the week row's figure describes two of its
    seven days and must report that span. The row's tokens are unaffected,
    which is what makes a bare figure under a seven-day label misleading.
    """
    now = _dt.datetime(2026, 12, 3, 12, 0, tzinfo=_dt.UTC).timestamp()
    index = _index(tmp_path, _a_fortnight_of_use(now, use_from_day=13))
    week = {row.label: row for row in watch.ledger(index, now=now)}["1 week"]

    # Days 14 and 15 ran 14 and 15 requests: the mean over them is 14.5.
    assert week.mean_running == pytest.approx(14.5, rel=0.02)
    assert week.mean_running_covers == pytest.approx(2 * 86400, rel=0.02)
    # The tokens cover the whole week; only the use figure is short, which is
    # what the span beside it has to say.
    assert week.covered > 6.5 * 86400
    index.close()


def test_a_row_with_no_use_data_carries_no_figure_and_no_span(tmp_path: Path) -> None:
    """No use data is no figure, never a zero and never a span."""
    now = _dt.datetime(2026, 12, 3, 12, 0, tzinfo=_dt.UTC).timestamp()
    index = _index(tmp_path, _a_fortnight_of_use(now, use_from_day=15))
    rows = watch.ledger(index, now=now)
    assert rows
    for row in rows:
        assert row.tokens_in is not None and row.tokens_in > 0
        assert row.mean_running is None
        assert row.mean_running_covers is None
    index.close()


def test_sample_times_are_read_from_the_stored_epoch_column(tmp_path: Path) -> None:
    """The window's epochs come from the store's column, matching the payload parse.

    The stored ``ts_epoch`` is what the ingest wrote from the record's own
    timestamp, so reading it must return exactly what re-decoding each payload
    and parsing its timestamp would: same values, same window, same order. That
    equivalence is what makes the cheaper read a substitution rather than a
    second answer, and the period it backs is asserted unchanged beside it.
    """
    from imas_ambix.agent.telemetry_index import _parse_timestamp as parse_iso

    now = _dt.datetime.now(_dt.UTC).timestamp()
    index = _index(tmp_path, _dense_rows(now, steps=40, spacing=60.0))

    start, end = now - HOUR, now
    from_payloads = sorted(
        epoch
        for row in index.rows(start, end)
        if (epoch := parse_iso(row["timestamp"])) is not None
    )
    assert index.timestamps(start, end) == from_payloads
    assert all(isinstance(stamp, float) for stamp in index.timestamps(start, end))

    period = watch.ledger(index, now=now, periods=((HOUR, "1 hour"),))[0]
    assert period.utilisation == pytest.approx(50.0)
    index.close()


def test_computing_a_period_decodes_no_sample_payload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A period's stamps are the stored epochs, so no payload is decoded.

    The payload parser is made to raise rather than return: a period whose
    stamps come from the ``ts_epoch`` column still renders, and one that read a
    payload would fail here with the refusal instead of quietly passing on a
    fixture too small to show the cost.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    index = _index(tmp_path, _dense_rows(now, steps=40, spacing=60.0))

    def _refuse(row: sqlite3.Row) -> dict:  # reached only on a payload read
        raise AssertionError("a sample payload was decoded to compute a period")

    monkeypatch.setattr(TelemetryIndex, "_keyed_row", staticmethod(_refuse))
    period = watch.ledger(index, now=now, periods=((HOUR, "1 hour"),))[0]
    assert period.utilisation == pytest.approx(50.0)
    assert period.tokens_in is not None
    index.close()


def test_bars_are_drawn_for_every_percentage(tmp_path: Path) -> None:
    """Every proportion is a bar and a figure, or a dash, and reaches the document."""
    drawn = watch.bar(50.0)
    assert "█" in drawn and "░" in drawn
    assert "50" in drawn
    assert watch.bar(None) == "—"
    assert "█" not in watch.bar(None)

    now = _dt.datetime.now(_dt.UTC).timestamp()
    index = _index(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    row = watch.document(index, now=now, prices=None)["ledger"][0]
    assert row["utilisation"] is not None
    index.close()


def test_rendering_never_probes_a_live_endpoint(tmp_path: Path) -> None:
    """The panels come from the record even with nothing serving.

    Reads through the subcommand's own entry point rather than the renderer,
    so a watcher that reached for a socket would have nothing to answer it
    here. The index is built by an ingest pass up front, because the read no
    longer ingests -- this fixture stands in for the fleet's standing ingest.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    index_path = tmp_path / "i.sqlite3"
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()
    payload = watch.watch_document(
        record_dir=directory,
        index_path=index_path,
        now=now,
        prices=[],
    )
    assert payload["record"]["model_id"] == "deepseek-v4-flash"
    assert payload["ledger"][0]["tokens_in"] > 0


def test_index_rebuilds_to_the_same_figures(tmp_path: Path) -> None:
    """Deleting the index costs a rebuild, not a different answer."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    from imas_ambix.agent.telemetry_index import discover

    sources = discover(directory)
    first = TelemetryIndex(tmp_path / "a.sqlite3")
    first.ingest(sources)
    figures = watch.document(first, now=now, prices=[])
    first.close()

    second = TelemetryIndex(tmp_path / "b.sqlite3")
    second.ingest(sources)
    rebuilt = watch.document(second, now=now, prices=[])
    second.close()

    assert figures == rebuilt


def test_watch_document_matches_raw_rows_across_whole_hours(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A whole-hour shortcut keeps every published field equal to a raw scan."""
    now = _dt.datetime(2026, 10, 23, 8, 17, tzinfo=_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=120, spacing=900.0))
    target = tmp_path / "rollup.sqlite3"
    with TelemetryIndex(target) as built:
        built.ingest(discover(directory))
        assert built._conn.execute("SELECT COUNT(*) FROM hourly_rollup").fetchone()[0]
        if os.environ.get("AMBIX_TEST_PERTURB_ROLLUP"):
            name = watch.CARD_UTILISATION.format(prefix=watch.CARD_PREFIXES[0], i=0)
            changed = built._conn.execute(
                "UPDATE hourly_rollup SET gauge_integral = gauge_integral + 3600 "
                "WHERE name_id = (SELECT id FROM measurement_name WHERE name = ?) "
                "AND gauge_integral IS NOT NULL",
                (name,),
            )
            assert changed.rowcount > 0
            built._conn.commit()
    monkeypatch.setattr(watch, "_owned_history", lambda: [])
    monkeypatch.setattr(watch, "_installed_estimate", lambda: None)
    # The live blocks come from files a peer republishes whenever it likes, so
    # two reads of the same record a second apart can differ there alone. The
    # equality under test is the index-derived part, which is what the rollup
    # shortcut changes; pin the live blocks so a republication cannot read as a
    # disagreement about the record.
    monkeypatch.setattr(
        watch,
        "live_document",
        lambda **_kwargs: {"lane": {}, "live": {}, "callers": {}},
    )
    candidate = watch.watch_document(
        record_dir=directory, index_path=target, now=now, prices=[]
    )
    monkeypatch.setattr(watch, "TelemetryIndex", _RawIndex)
    reference = watch.watch_document(
        record_dir=directory, index_path=target, now=now, prices=[]
    )
    mismatch = _first_difference(candidate, reference)
    assert mismatch is None, f"rollup mismatch at {mismatch}"


def test_cached_tiers_use_counter_rollups_across_a_day(tmp_path: Path) -> None:
    """Cache tiers are cumulative even though their names lack a total suffix."""
    now = _dt.datetime(2026, 10, 23, 12, 13, tzinfo=_dt.UTC).timestamp()
    rows = [
        _row(
            now - (196 - step) * 900,
            prompt_tokens=step * 1000,
            generation_tokens=step * 100,
            cached_device=step * 100,
            cached_external=step * 25,
        )
        for step in range(196)
    ]
    for row in rows:
        stamp = _dt.datetime.fromisoformat(row["timestamp"]).timestamp()
        row["job_id"] = str(int(stamp // 3600))
    directory = _write(tmp_path, rows)
    target = tmp_path / "index.sqlite3"
    with TelemetryIndex(target) as index:
        index.ingest(discover(directory))
        with _RawIndex.readonly(target) as raw:
            for name in watch.CACHED_TIERS:
                observed = index.partitioned_total(name, now - 86400, now)
                reference = raw.partitioned_total(name, now - 86400, now)
                assert observed == reference
                assert observed.total is not None
                rollups = index._conn.execute(
                    "SELECT segments FROM hourly_rollup "
                    "WHERE name_id = (SELECT id FROM measurement_name WHERE name = ?) "
                    "AND hour > ? AND hour < ?",
                    (name, int((now - 86400) // 3600), int(now // 3600)),
                ).fetchall()
                assert rollups
                assert all(row["segments"] for row in rollups)
        name = watch.CACHED_TIERS[0]
        before = index.partitioned_total(name, now - 86400, now)
        row = index._conn.execute(
            "SELECT rowid, segments FROM hourly_rollup "
            "WHERE name_id = (SELECT id FROM measurement_name WHERE name = ?) "
            "AND hour > ? AND hour < ? AND segments IS NOT NULL "
            "ORDER BY hour LIMIT 1 OFFSET 2",
            (name, int((now - 86400) // 3600), int(now // 3600)),
        ).fetchone()
        assert row is not None
        segments = json.loads(row["segments"])
        change = 77.0
        segments[0][1]["value"] += change
        index._conn.execute(
            "UPDATE hourly_rollup SET segments = ? WHERE rowid = ?",
            (json.dumps(segments), row["rowid"]),
        )
        after = index.partitioned_total(name, now - 86400, now)
        assert after.total == pytest.approx(before.total + change)


def test_price_schedule_resolves_per_weekday(tmp_path: Path) -> None:
    """A rate schedule is honoured, and the base rate is the fallback."""
    base = {"prompt": 1e-6, "completion": 2e-6, "cache_read": 1e-7}
    monday_peak = {
        **base,
        "days": {"monday"},
        "start": 0,
        "end": 1200,
    }
    priced = {**base, "schedule": [monday_peak]}
    # 2026-09-21 is a Monday; 06:00 UTC falls inside the 0000-1200 window.
    monday = _dt.datetime(2026, 9, 21, 6, 0, tzinfo=_dt.UTC).timestamp()
    tuesday = _dt.datetime(2026, 9, 22, 6, 0, tzinfo=_dt.UTC).timestamp()
    assert watch.price_at(priced, monday) is monday_peak
    off_peak = watch.price_at(priced, tuesday)
    assert off_peak["prompt"] == base["prompt"]
    assert off_peak["completion"] == base["completion"]
    assert off_peak["cache_read"] == base["cache_read"]


def test_cost_bills_cached_input_at_the_cache_tier(tmp_path: Path) -> None:
    """Cached input is charged at the cache rate, not the prompt rate."""
    price = {"prompt": 1e-6, "completion": 2e-6, "cache_read": 1e-7}
    total = {"in": 1000.0, "cached": 900.0, "out": 0.0}
    cost = watch.ledger_cost(total, price)
    assert cost == pytest.approx(100 * 1e-6 + 900 * 1e-7)
    assert cost < 1000 * 1e-6


def test_a_serve_restart_totals_run_by_run_not_across_the_reset(
    tmp_path: Path,
) -> None:
    """A window spanning two serves sums its runs, not its two endpoints.

    Two endpoints straddling the reset difference the new run's reading from the
    old run's, which is a negative figure no counter ever advanced. The window
    is instead partitioned at the restart, each run is differenced inside the
    window, and the sum is what the two serves together carried. The coverage
    reported beside the total is the span the contributing runs account for,
    which is far shorter than the window and is how the row announces that it
    is partial.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    first = _row(now - 1800, prompt_tokens=5000, generation_tokens=500)
    second = _row(now - 1200, prompt_tokens=9000, generation_tokens=900)
    restarted = _row(now - 100, prompt_tokens=10, generation_tokens=1)
    restarted["job_id"] = "9999"  # the restarted serve records under a new job
    index = _index(tmp_path, [first, second, restarted])

    partition = index.partitioned_total("engine.prompt_tokens", now - HOUR, now)
    # 9000 - 5000 from the first serve, whose two readings both fall in the
    # window. The restarted serve holds a single reading -- one endpoint and not
    # two -- so it admits no difference rather than a difference of zero.
    assert partition.total == 4000.0
    assert partition.runs == 1
    # The two outermost readings really do difference negative; partitioning is
    # what turns that into the traffic the two serves actually carried.
    assert index.counter_span("engine.prompt_tokens", now - HOUR, now) < 0

    period = watch.ledger(index, now=now, periods=((3600.0, "1 hour"),))[0]
    assert period.tokens_in == 4000.0
    # Coverage is the union of the contributing runs (600 s), never the 3600 s
    # the window nominally spans.
    assert period.covered == pytest.approx(600.0)
    index.close()


def test_cost_is_declined_when_the_token_totals_are_absent(tmp_path: Path) -> None:
    """An unmeasured period is not a free one.

    A price is a measurement of traffic, so with no traffic figure to price the
    cost must decline alongside the token columns rather than coerce the
    missing totals to zero and publish ``$0.00`` for a period nothing measured.
    """
    price = {"prompt": 1e-6, "completion": 2e-6, "cache_read": 1e-7}
    assert watch.ledger_cost({"in": None, "cached": None, "out": None}, price) is None
    # One absent total is enough: the cached split is what the two input rates
    # divide, so the bill cannot be reconstructed without it either.
    assert watch.ledger_cost({"in": 1000.0, "cached": None, "out": 5.0}, price) is None

    now = _dt.datetime.now(_dt.UTC).timestamp()
    rows = []
    for offset in (1800, 1200, 100):
        row = _row(now - offset, prompt_tokens=0, generation_tokens=500)
        del row["engine"]["prompt_tokens"]  # the scrape never carried the series
        rows.append(row)
    index = _index(tmp_path, rows)
    prices = [
        {
            "id": "deepseek/deepseek-v4-flash",
            "pricing": {"prompt": 1e-6, "completion": 2e-6, "input_cache_read": 1e-7},
        }
    ]
    period = watch.ledger(
        index,
        now=now,
        periods=((3600.0, "1 hour"),),
        prices=prices,
        model="deepseek-v4-flash",
    )[0]
    assert period.tokens_in is None
    assert period.cost is None
    # And the document dashes it rather than carrying a figure of zero.
    row = watch.document(index, now=now, prices=prices)["ledger"][0]
    assert row["cost"] is None
    index.close()


def test_the_subcommand_derives_the_record_it_is_pointed_at(tmp_path: Path) -> None:
    """The command the operator runs reaches the derivation over a real record.

    The watcher's entry point and the derived figures are covered above; what
    this holds is the registration itself, so a rename on either side of the
    ``imas-ambix agent watch`` boundary fails here rather than at the terminal.
    ``--json`` is the format that derives figures in this command, so it is the
    one the record is read through.
    """
    from click.testing import CliRunner

    from imas_ambix.agent import cli

    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    index_path = str(tmp_path / "cli.sqlite3")
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()

    runner = CliRunner()
    output = runner.invoke(
        cli.agent,
        ["watch", "--record", str(directory), "--index", index_path, "--json"],
    )
    assert output.exit_code == 0, output.output
    document = json.loads(output.output)
    assert {"record", "ledger", "periods"} <= set(document)
    assert document["record"]["model_id"] == "deepseek-v4-flash"
    assert document["ledger"][0]["tokens_in"] > 0


def test_latest_reading_assembles_the_hit_rate_from_engine_counters(
    tmp_path: Path,
) -> None:
    """A family stating only the cumulative pair still yields a hit rate."""
    now = 1_800_000_000.0
    row = _row(now - 1, prompt_tokens=1000, generation_tokens=100)
    row["engine"]["prefix_cache_queries"] = 8_000
    row["engine"]["prefix_cache_hits"] = 6_800
    index = _index(tmp_path, [row])

    reading = watch._latest_reading(index, now)

    assert reading["hit_rate"] == pytest.approx(0.85)


def test_latest_reading_prefers_the_engine_rate_gauge(tmp_path: Path) -> None:
    """When the family publishes the rate itself, the counters are not used."""
    now = 1_800_000_000.0
    row = _row(now - 1, prompt_tokens=1000, generation_tokens=100)
    row["engine"]["family"] = "sglang"
    row["engine"]["prefix_cache_hit_rate"] = 0.41
    row["engine"]["prefix_cache_queries"] = 8_000
    row["engine"]["prefix_cache_hits"] = 6_800
    index = _index(tmp_path, [row])

    reading = watch._latest_reading(index, now)

    assert reading["hit_rate"] == pytest.approx(0.41)


# ── read-only reads: the index is read, never built ──────────────────────


def test_a_watch_read_never_ingests_a_source(tmp_path: Path) -> None:
    """A read leaves the index exactly as the ingest pass left it.

    The receipts directory gains a source the index has never seen, so a read
    that ingested on the way would consume it and the file would grow. Both
    the file's own bytes and its sample count must be what the ingest pass
    left: the standing ingest is what keeps the store current, and a reader
    that built it would make a report the thing that maintains the record.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    index_path = tmp_path / "i.sqlite3"
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()

    before = index_path.read_bytes()
    with TelemetryIndex.readonly(index_path) as reader:
        samples = reader.sample_count()

    # A source the index has not been offered, written after the pass ran.
    _write(
        tmp_path,
        [_row(now, prompt_tokens=999_999, generation_tokens=999)],
        name="later-serve.jsonl",
    )

    watch.watch_document(
        record_dir=directory, index_path=index_path, now=now, prices=[]
    )

    assert index_path.read_bytes() == before
    with TelemetryIndex.readonly(index_path) as reader:
        assert reader.sample_count() == samples


def test_a_missing_index_is_reported_and_not_created(tmp_path: Path) -> None:
    """With no index the reader says so, creates nothing, and shows no rows."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    index_path = tmp_path / "absent" / "index.sqlite3"
    record_dir = tmp_path / "receipts"

    status = watch.index_status(index_path, now)
    assert status == {"path": str(index_path), "exists": False}
    assert not index_path.exists()
    assert not index_path.parent.exists()

    payload = watch.watch_document(
        record_dir=record_dir, index_path=index_path, now=now
    )
    assert payload["index"] == {"path": str(index_path), "exists": False}
    assert payload["periods"] == []
    assert payload["ledger"] == []
    assert not index_path.exists()
    assert not index_path.parent.exists()


def test_last_ingest_at_is_the_index_files_modification_time(
    tmp_path: Path,
) -> None:
    """The last-ingest time is the index file's mtime, in UTC to the second."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=40, spacing=60.0))
    index_path = tmp_path / "i.sqlite3"
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()

    written = 1_800_000_000.0  # 2027-01-15T08:00:00Z
    os.utime(index_path, (written, written))

    payload = watch.watch_document(
        record_dir=directory,
        index_path=index_path,
        now=written + 90.0,
        prices=[],
    )
    assert payload["index"]["exists"] is True
    assert payload["index"]["path"] == str(index_path)
    assert payload["index"]["last_ingest_at"] == "2027-01-15T08:00:00Z"
    assert payload["index"]["age_seconds"] == 90


def test_the_read_only_handle_refuses_a_write(tmp_path: Path) -> None:
    """The reader's handle is read-only: a write through it is refused."""
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=2, spacing=60.0))
    index_path = tmp_path / "i.sqlite3"
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()

    with (
        TelemetryIndex.readonly(index_path) as reader,
        pytest.raises(sqlite3.OperationalError),
    ):
        reader._conn.execute(
            "INSERT INTO source "
            "(host, boot_id, key_kind, path, inode, size, offset, rows) "
            "VALUES ('h', 'b', 'k', 'p', 1, 0, 0, 0)"
        )


# ── an index that cannot be read is reported, never raised ───────────────


def test_a_zero_byte_index_is_reported_unreadable(tmp_path: Path) -> None:
    """A file the writer has opened but not written reads as unreadable.

    The file exists, so the reader does not report it absent; but it carries no
    table, so the first query raises ``no such table``. Both surfaces must say
    so rather than let the traceback reach the operator, and the read must
    leave the file it cannot read: a read never creates or mutates an index.
    """
    index_path = tmp_path / "zero.sqlite3"
    index_path.write_bytes(b"")
    record_dir = tmp_path / "receipts"

    payload = watch.watch_document(
        record_dir=record_dir, index_path=index_path, prices=[]
    )
    assert payload["index"]["path"] == str(index_path)
    assert index_path.read_bytes() == b""

    assert payload["index"]["exists"] is True
    assert payload["index"]["readable"] is False
    assert "no such table" in payload["index"]["error"]
    assert payload["record"] == {}
    assert payload["ledger"] == []
    assert payload["periods"] == []
    assert index_path.read_bytes() == b""


def test_a_locked_index_is_reported_with_a_short_timeout(tmp_path: Path) -> None:
    """A writer's lock past the timeout is reported, not waited out.

    A second connection holds an exclusive lock, so the reader cannot take the
    shared lock its first query needs. The report names the lock rather than
    stalling: the read is bounded by the timeout the caller passes, and the
    test passes a short one so it proves the bound instead of waiting five
    seconds for it.
    """
    now = _dt.datetime.now(_dt.UTC).timestamp()
    directory = _write(tmp_path, _dense_rows(now, steps=4, spacing=60.0))
    index_path = tmp_path / "locked.sqlite3"
    built = TelemetryIndex(index_path)
    built.ingest(discover(directory))
    built.close()

    lock = sqlite3.connect(str(index_path))
    lock.execute("BEGIN EXCLUSIVE")
    try:
        payload = watch.watch_document(
            record_dir=directory, index_path=index_path, prices=[], timeout=0.25
        )
        assert payload["index"]["readable"] is False
        assert "database is locked" in payload["index"]["error"]
        assert payload["periods"] == []
    finally:
        lock.rollback()
        lock.close()


_TEST_PRICE = {
    "id": "deepseek-v4-flash",
    "pricing": {"prompt": 3e-7, "completion": 1.2e-6, "input_cache_read": 6e-9},
}
_TEST_ESTIMATE = watch.CacheRateEstimate(
    rate=0.9,
    source_kind="third_party",
    citation={"source": "test"},
    observed_at="2026-11-01T00:00:00Z",
)
_INDEX_BOUND = 2_000_000


def _month_of_rows(now: float) -> list[dict]:
    """Thirty days of a receipt record, one sample every five minutes."""
    spacing = 300.0
    steps = int(30 * 86400 / spacing)
    return [
        _row(
            now - (steps - step) * spacing,
            prompt_tokens=step * 1000,
            generation_tokens=step * 100,
            cached_device=step * 400,
        )
        for step in range(steps + 1)
    ]


def _ledger(index: TelemetryIndex, now: float) -> dict[str, watch.Period]:
    return {
        row.label: row
        for row in watch.ledger(
            index,
            now=now,
            prices=[_TEST_PRICE],
            estimate=_TEST_ESTIMATE,
        )
    }


def test_a_month_of_history_survives_the_bound_shedding_its_samples(
    tmp_path: Path,
) -> None:
    """The ledger reads the same after shedding, from summaries of shed hours.

    The index keeps a bounded history, and the pass that enforces the bound
    used to delete an hour's rollup with the samples it described, so a week or
    month row lost the coverage that had aged out. The bound is applied here
    exactly as the service applies it, and every period the record reached is
    read on both sides of it: the token totals, the cache total, the cost and
    the covered seconds must agree, because they describe the same receipt
    record and only the sampling beneath them was shed.
    """
    now = _dt.datetime(2026, 12, 3, 12, 0, tzinfo=_dt.UTC).timestamp()
    index = _index(tmp_path, _month_of_rows(now))

    before = _ledger(index, now)
    assert set(before) == {"1 hour", "1 day", "1 week", "1 month"}
    assert before["1 week"].covered >= 6 * 86400
    assert before["1 month"].covered >= 29 * 86400

    report = index.trim_to_bound(_INDEX_BOUND)
    assert report.samples_removed > 0
    assert index.index_bytes() <= _INDEX_BOUND
    newest, oldest = index._conn.execute(
        "SELECT MAX(ts_epoch), MIN(ts_epoch) FROM sample"
    ).fetchone()
    assert newest - oldest <= 2 * 86400 + HOUR

    after = _ledger(index, now)
    assert set(after) == set(before)
    for label, row in before.items():
        assert after[label].tokens_in == pytest.approx(row.tokens_in, rel=1e-3)
        assert after[label].cached == pytest.approx(row.cached, rel=1e-3)
        assert after[label].tokens_out == pytest.approx(row.tokens_out, rel=1e-3)
        assert after[label].cost == pytest.approx(row.cost, rel=1e-3)
        assert after[label].covered == pytest.approx(row.covered, rel=1e-3)
    index.close()


def test_a_period_no_record_reaches_is_absent_not_a_zero_cost_row(
    tmp_path: Path,
) -> None:
    """A window the record never reached is not covered, so it is no row.

    The durable summaries keep the month answerable from an index whose
    samples are long shed, so a period the summaries do reach keeps its row.
    A window beyond the newest summary reaches nothing, and a row of zeroes
    would claim a period was observed at no cost when no receipt covers it.
    """
    now = _dt.datetime(2026, 12, 3, 12, 0, tzinfo=_dt.UTC).timestamp()
    index = _index(tmp_path, _month_of_rows(now))
    index.trim_to_bound(_INDEX_BOUND)

    unreached = watch.ledger(
        index,
        now=now + 60 * 86400,
        prices=[_TEST_PRICE],
        estimate=_TEST_ESTIMATE,
    )
    assert unreached == []
    index.close()


def _write_sqlite_hours(path: Path, first_hour: int, hours: int, step: float) -> Path:
    """Hourly summaries in the shape a recovery snapshot carries."""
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


def test_month_rows_report_recovered_hours_and_covered_days(tmp_path: Path) -> None:
    """A month row states the hours it recovered and the days they cover."""
    start = _dt.datetime(2026, 9, 10, tzinfo=_dt.UTC)
    first_hour = int(start.timestamp() // 3600)
    snapshot = _write_sqlite_hours(
        tmp_path / "recovered.sqlite3", first_hour, 24, 100.0
    )

    with TelemetryIndex(tmp_path / "index.sqlite3") as index:
        index.import_recovered_hours(snapshot, identity="unit")
        rows = watch.month_rows(
            index, now=_dt.datetime(2026, 10, 5, tzinfo=_dt.UTC).timestamp()
        )
    assert [row.month for row in rows] == ["2026-09"]
    row = rows[0]
    assert row.hours == 24
    assert row.recovered_hours == 24
    assert row.tokens_in == 2400.0
    assert row.covered_days == pytest.approx(1.0)


def _write_gapped_month(
    path: Path, *, first_hour: int, hours: int, step: float, absent: set[int]
) -> Path:
    """Hourly summaries of a serve whose sampling stopped for some hours.

    ``absent`` holds offsets from *first_hour* whose samples were never written.
    The counter keeps advancing across them, so the hour that resumed sampling
    closes further ahead than the previous recorded hour, which is the advance a
    reader must neither drop nor count twice.
    """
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
        # Samples land inside their hour rather than on its bounds, as a scrape
        # does; a reading exactly on an hour bound is the boundary case the
        # windows are defined against, not what this fixture is about.
        opening["ts"] = hour * 3600.0 + 5.0
        closing = dict(opening, ts=(hour + 1) * 3600.0 - 5.0, value=cursor)
        if offset in absent:
            continue
        connection.execute(
            "INSERT INTO hourly_rollup VALUES ('h','b',7,1,?,?,0,3600,?)",
            (hour, step, json.dumps([[opening, closing]])),
        )
    connection.commit()
    connection.close()
    return path


def test_the_month_row_agrees_with_the_sum_of_its_hours_across_a_gap(
    tmp_path: Path,
) -> None:
    """A month row states the gap's advance, and exactly one hour carries it.

    The month holds three weeks of continuous sampling and one day whose
    sampling stopped for seven hours while the counter kept advancing. The
    month row must reach the counter's advance over the whole span, and the
    hours must sum to the same figure: a month row above the hours has counted
    a stretch twice, and one below them has moved the gap's advance out of the
    hours it should be credited to.
    """
    start = _dt.datetime(2026, 11, 1, tzinfo=_dt.UTC)
    first_hour = int(start.timestamp() // 3600)
    day = int(_dt.datetime(2026, 11, 19, tzinfo=_dt.UTC).timestamp() // 3600)
    day_offset = day - first_hour
    step = 1_000_000.0
    snapshot = _write_gapped_month(
        tmp_path / "recovered.sqlite3",
        first_hour=first_hour,
        hours=day_offset + 24,
        step=step,
        absent=set(range(day_offset + 1, day_offset + 8)),
    )
    now = _dt.datetime(2026, 11, 20, 1, tzinfo=_dt.UTC).timestamp()

    with TelemetryIndex(tmp_path / "index.sqlite3") as index:
        index.import_recovered_hours(snapshot, identity="unit")
        rows = watch.month_rows(index, now=now)
        cursor = start.timestamp()
        hourly: list[float | None] = []
        while cursor < now:
            hourly.append(
                index.partitioned_total(
                    watch.PROMPT_TOKENS, cursor, cursor + 3600
                ).total
            )
            cursor += 3600

    assert [row.month for row in rows] == ["2026-11"]
    row = rows[0]
    hours_total = sum(value for value in hourly if value)
    advance = step * (day_offset + 24)
    assert row.tokens_in == pytest.approx(advance)
    assert hours_total == pytest.approx(advance)
    assert abs(row.tokens_in - hours_total) <= 0.005 * hours_total
