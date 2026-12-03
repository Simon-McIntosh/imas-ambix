"""A hole in the receipts is credited, and the recorded total is left alone.

The recorder can stop while the lane keeps serving. A hole bounded by two runs
the record does account for says the recorder stopped and the serve did not, so
the period is reported continuous with the unrecorded hours credited beside it:
measured from the router's request record where that covers the span, and
otherwise at the mean of the recorded rate either side.

The recorded totals are never inflated by a credit. A credit is a separate
figure stored beside the recorded one, so a later measurement replaces it by
shrinking the hole it fills rather than by rewriting a total.
"""

from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path

import pytest

from imas_ambix.agent import request_receipts, watch
from imas_ambix.agent.telemetry_index import TelemetryIndex, discover

HOUR = 3600.0
MINUTE = 60.0
PROMPT_PER_MINUTE = 1000.0
GENERATION_PER_MINUTE = 100.0

#: Three hours recorded, seven hours silent, four hours recorded.
RECORDED_BEFORE = 3 * HOUR
HOLE = 7 * HOUR
RECORDED_AFTER = 4 * HOUR
PERIOD = RECORDED_BEFORE + HOLE + RECORDED_AFTER
RECORDED = RECORDED_BEFORE + RECORDED_AFTER

NOW = _dt.datetime(2026, 11, 19, 22, 0, tzinfo=_dt.UTC).timestamp()
START = NOW - PERIOD
HOLE_START = START + RECORDED_BEFORE
HOLE_END = HOLE_START + HOLE


def _iso(epoch: float) -> str:
    return _dt.datetime.fromtimestamp(epoch, _dt.UTC).isoformat()


def _sample(epoch: float, step: int, job: str) -> dict:
    """One receipt row from a serve whose counters rise once per minute."""
    return {
        "timestamp": _iso(epoch),
        "job_id": job,
        "profile_slug": "deepseek-v4-flash",
        "served_name": "deepseek-v4-flash",
        "gpus": 4,
        "engine": {
            "family": "vllm",
            "model_id": "deepseek-v4-flash",
            "prompt_tokens": int(step * PROMPT_PER_MINUTE),
            "generation_tokens": int(step * GENERATION_PER_MINUTE),
            "requests_running": 2,
            "requests_queued": 0,
            "kv_prompt": 0.2,
            "kv_pool_occupancy": 0.2,
        },
        "cards": {
            "index_source": "nvidia-smi",
            "count": 1,
            "cards": [
                {
                    "read_index": 0,
                    "index": 0,
                    "utilisation_percent": 50.0,
                    "temperature_c": 60.0,
                    "power_draw_w": 300.0,
                    "power_cap_w": 700.0,
                }
            ],
        },
    }


def _run(epoch: float, *, job: str, samples: int) -> list[dict]:
    """``samples`` one-minute readings from a run starting at ``epoch``."""
    return [_sample(epoch + step * MINUTE, step, job) for step in range(samples)]


def _rows(*, hole: bool) -> list[dict]:
    """The record with a seven-hour hole, or that span recorded throughout.

    Each run ends one reading past the window's bound, so the closing endpoint
    the index differences from lands on the bound itself: the correction is
    then a question about the record, not about where a sample happened to
    fall.
    """
    if not hole:
        return _run(START, job="111", samples=int(PERIOD / MINUTE) + 2)
    # 181 readings place the first run's last sample exactly on the hole's edge.
    first = _run(START, job="222", samples=int(RECORDED_BEFORE / MINUTE) + 1)
    last = _run(HOLE_END, job="333", samples=int(RECORDED_AFTER / MINUTE) + 2)
    return first + last


def _index(tmp_path: Path, rows: list[dict]) -> TelemetryIndex:
    directory = tmp_path / "receipts"
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "serve.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    index = TelemetryIndex(tmp_path / "index.sqlite3")
    index.ingest(discover(directory))
    return index


def _request_log(
    tmp_path: Path, totals: list[tuple[float, float, float]]
) -> watch.RequestLog:
    directory = tmp_path / "public"
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / request_receipts.RECEIPTS_FILENAME
    day = _dt.datetime.fromtimestamp(HOLE_START, _dt.UTC).date()
    path = request_receipts.day_file_path(base, day)
    with path.open("w", encoding="utf-8") as handle:
        for epoch, prompt, completion in totals:
            handle.write(
                json.dumps(
                    {
                        "timestamp": _iso(epoch),
                        "model": "deepseek-v4-flash",
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                    }
                )
                + "\n"
            )
    return watch.RequestLog(directory)


def _period(
    index: TelemetryIndex, *, requests: watch.RequestLog | None = None
) -> watch.Period:
    rows = watch.ledger(
        index, now=NOW, periods=((PERIOD, "14 hours"),), requests=requests
    )
    assert len(rows) == 1, "the record backs one period here"
    return rows[0]


def test_the_record_covers_two_spans_across_the_hole(tmp_path: Path) -> None:
    """The hole is the record's: two contributing runs, the span between uncovered.

    This is the fact the credit is built on, stated directly rather than
    inferred from the credit's own arithmetic. An uncredited revision reports
    exactly this and nothing more, which is the negative control beside the
    credited behaviour below.
    """
    index = _index(tmp_path, _rows(hole=True))
    total = index.partitioned_total(watch.PROMPT_TOKENS, START, NOW)
    assert total.runs == 2
    # The window read stops at the last reading strictly inside its bound, so
    # coverage is short by up to one sample interval at the trailing edge. That
    # is the sampling grid, not a hole: the hole is the exact seven hours
    # between the two runs, which is what the credited figure states.
    assert total.coverage == pytest.approx(RECORDED, abs=MINUTE)
    assert total.coverage < PERIOD
    index.close()


def test_the_reported_period_is_continuous_and_the_hole_is_credited(
    tmp_path: Path,
) -> None:
    """One coverage figure for the period, with the hole credited beside it."""
    index = _index(tmp_path, _rows(hole=True))
    period = _period(index)
    assert period.period == pytest.approx(PERIOD)
    assert period.recorded == pytest.approx(RECORDED, abs=MINUTE)
    assert period.credited == pytest.approx(HOLE)
    # Continuous to within one sample interval: the hole is filled, and the
    # only stretch left unmeasured is the trailing sub-interval no reading
    # inside the window can bound.
    assert period.covered == pytest.approx(PERIOD, abs=MINUTE)
    assert len(period.credits) == 1
    credit = period.credits[0]
    assert credit.start == pytest.approx(HOLE_START)
    assert credit.end == pytest.approx(HOLE_END)
    assert credit.seconds == pytest.approx(HOLE)
    assert credit.source == "recorded mean either side"
    index.close()


def test_the_recorded_total_is_unchanged_by_the_credit(tmp_path: Path) -> None:
    """The credited hours are added to coverage, never to the recorded figure."""
    index = _index(tmp_path, _rows(hole=True))
    period = _period(index)
    assert period.recorded == pytest.approx(RECORDED, abs=MINUTE)
    # The recorded tokens are exactly the recorded serve's own rate over the
    # recorded seconds, so nothing from the hole has been folded into them.
    assert period.tokens_in == pytest.approx(
        PROMPT_PER_MINUTE / MINUTE * period.recorded
    )
    assert period.tokens_out == pytest.approx(
        GENERATION_PER_MINUTE / MINUTE * period.recorded
    )
    index.close()


def test_credited_tokens_are_the_neighbouring_mean_without_a_request_log(
    tmp_path: Path,
) -> None:
    """With no request record, the hole is credited at the recorded mean rate."""
    index = _index(tmp_path, _rows(hole=True))
    period = _period(index)
    assert period.credits[0].source == "recorded mean either side"
    assert period.credited_tokens_in == pytest.approx(
        PROMPT_PER_MINUTE / MINUTE * HOLE
    )
    assert period.credited_tokens_out == pytest.approx(
        GENERATION_PER_MINUTE / MINUTE * HOLE
    )
    index.close()


def test_credited_tokens_are_the_request_log_total_when_it_covers_the_hole(
    tmp_path: Path,
) -> None:
    """Where the router's record covers the hole, its own total is the credit.

    Rows outside the hole are written too, with absurd counts: a credit that
    read the day file whole would report them, and this is what separates a
    gap-scoped read from a file-scoped one.
    """
    index = _index(tmp_path, _rows(hole=True))
    borrowed = _period(index)
    log = _request_log(
        tmp_path,
        [
            (HOLE_START, 9_999_999, 9_999_999),  # at the near edge: excluded
            (HOLE_START + 1800.0, 200_000, 12_000),
            (HOLE_END - 60.0, 300_000, 18_000),
            (HOLE_END + 60.0, 9_999_999, 9_999_999),  # past the far edge: excluded
        ],
    )
    period = _period(index, requests=log)
    credit = period.credits[0]
    assert credit.source == "request log"
    assert credit.seconds == pytest.approx(HOLE)
    assert period.credited_tokens_in == pytest.approx(500_000)
    assert period.credited_tokens_out == pytest.approx(30_000)
    # A measured credit replaces the borrowed one; it does not touch the record.
    assert period.credited == pytest.approx(HOLE)
    assert period.recorded == pytest.approx(borrowed.recorded)
    assert period.tokens_in == pytest.approx(borrowed.tokens_in)
    assert period.tokens_out == pytest.approx(borrowed.tokens_out)
    assert borrowed.credited_tokens_in != pytest.approx(period.credited_tokens_in)
    index.close()


def test_a_period_with_no_hole_shows_no_credit(tmp_path: Path) -> None:
    """A continuously recorded period credits nothing and reports no holes."""
    index = _index(tmp_path, _rows(hole=False))
    period = _period(index)
    assert period.recorded == pytest.approx(PERIOD, abs=MINUTE)
    assert period.credited == 0.0
    assert period.covered == pytest.approx(PERIOD, abs=MINUTE)
    assert period.credits == ()
    assert period.credited_tokens_in is None
    assert period.credited_tokens_out is None
    index.close()
