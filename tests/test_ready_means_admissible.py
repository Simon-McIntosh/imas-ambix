"""The lane panel counts as ready only what admission would launch.

A queued request is ready when its latest admission verdict leaves a free lane
seat as its whole wait. A request a pass holds -- for a plan review, a retry
back-off, a claim or a refusal -- would not launch when a slot frees, and one
no pass has judged has not been said to launch at all, so neither is ready:
they are counted apart and named under the queue row.
"""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path

from rich.console import Console, Group

from imas_ambix.agent import llm_watch as lw
from imas_ambix.agent import work_queue

NOW = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.UTC)

PLAN_REVIEW = (
    "plan 'a-plan' in project 'imas-ambix' carries no stored review of the "
    "content about to be built; compose one with `reckon crew review --project "
    "imas-ambix --plan a-plan`"
)
RETRY_BACKOFF = (
    "the last admission attempt was refused, so this request waits out its "
    "back-off"
)


def _pointer(
    run_id: str,
    *,
    queued_at: str,
    verdict: str | None = None,
    reason: str | None = None,
    field: str = "last_admission",
    phase: str = "queued",
    local: bool = True,
) -> dict[str, object]:
    """One dispatcher pointer, with the verdict the last pass recorded on it."""
    pointer: dict[str, object] = {
        "run_id": run_id,
        "phase": phase,
        "local": local,
        "queued_at": queued_at,
    }
    if verdict is not None:
        record: dict[str, object] = {
            "run_id": run_id,
            "verdict": verdict,
            "recorded_at": "2026-12-01T11:59:00+00:00",
        }
        if reason is not None:
            record["reason"] = reason
        pointer[field] = record
    return pointer


def _write(tmp_path: Path, pointers: list[dict[str, object]]) -> Path:
    for pointer in pointers:
        (tmp_path / f"{pointer['run_id']}.json").write_text(
            json.dumps(pointer), encoding="utf-8"
        )
    return tmp_path


def _panel_text(document: dict[str, object], width: int = 132) -> str:
    """The queue section as the lane panel draws it."""
    buffer = io.StringIO()
    Console(file=buffer, no_color=True, width=width, highlight=False).print(
        Group(*lw.bands(document, capacity=False)), soft_wrap=True
    )
    return buffer.getvalue()


def _document(queue: dict[str, object]) -> dict[str, object]:
    return {
        "queue": queue,
        "lane": {},
        "live": {"state": "unavailable", "reason": "no reading"},
    }


def _three_queued(tmp_path: Path) -> Path:
    return _write(
        tmp_path,
        [
            _pointer(
                "r-plan-review",
                queued_at="2026-12-01T11:00:00Z",
                verdict="held-on-plan-review",
                reason=PLAN_REVIEW,
                field="pass_hold",
            ),
            _pointer(
                "r-backoff",
                queued_at="2026-12-01T11:30:00Z",
                verdict="held-on-retry-backoff",
                reason=RETRY_BACKOFF,
            ),
            _pointer(
                "r-admissible",
                queued_at="2026-12-01T11:45:00Z",
                verdict="held-for-allowance",
                field="pass_hold",
            ),
        ],
    )


def test_only_the_admissible_request_is_ready(tmp_path: Path) -> None:
    """Of three queued requests, one launches on a free seat and two are held."""
    queue = work_queue.read(_three_queued(tmp_path), NOW)

    assert queue is not None
    assert queue["ready"] == 1
    assert queue["held_by_admission"] == 2
    assert queue["unread"] == 0
    # The age is the admissible request's, not the oldest queued one's.
    assert queue["oldest_ready_seconds"] == 15 * 60.0
    assert queue["admission_reason"] == PLAN_REVIEW


def test_the_panel_names_the_hold_beside_the_ready_count(tmp_path: Path) -> None:
    """The row reads held by admission 2, and says what holds them."""
    queue = work_queue.read(_three_queued(tmp_path), NOW)
    text = _panel_text(_document(queue))

    assert "ready" in text
    assert "held by admission 2" in text
    assert "carries no stored review" in text


def test_no_verdict_reads_as_unread_rather_than_ready(tmp_path: Path) -> None:
    """Without an admission verdict, no queued request is ready."""
    pointers = _write(
        tmp_path,
        [
            _pointer("r-a", queued_at="2026-12-01T10:00:00Z"),
            _pointer("r-b", queued_at="2026-12-01T11:00:00Z"),
            _pointer("r-c", queued_at="2026-12-01T11:30:00Z"),
        ],
    )
    queue = work_queue.read(pointers, NOW)

    assert queue is not None
    assert queue["ready"] == 0
    assert queue["held_by_admission"] == 0
    assert queue["unread"] == 3
    assert queue["oldest_ready_seconds"] is None
    text = _panel_text(_document(queue))
    assert "admission verdicts unread" in text
    assert "3 queued requests are not counted" in text


def test_a_request_whose_upstream_closed_waits_rather_than_counts_ready(
    tmp_path: Path,
) -> None:
    """A blocked upstream is a wait, not a lane seat."""
    pointers = _write(
        tmp_path,
        [
            _pointer(
                "r-blocked",
                queued_at="2026-12-01T10:00:00Z",
                phase="blocked-upstream",
            ),
            _pointer(
                "r-awaiting",
                queued_at="2026-12-01T10:00:00Z",
                phase="awaiting-upstream",
            ),
            _pointer(
                "r-ready",
                queued_at="2026-12-01T11:00:00Z",
                verdict="held-by-gate",
            ),
        ],
    )
    queue = work_queue.read(pointers, NOW)

    assert queue is not None
    assert queue["waiting"] == 2
    assert queue["ready"] == 1
    assert queue["unread"] == 0


def test_a_later_verdict_replaces_an_earlier_one(tmp_path: Path) -> None:
    """The last verdict stands, whichever field the pass wrote it under."""
    pointer = _pointer(
        "r-moved-on",
        queued_at="2026-12-01T11:00:00Z",
        verdict="held-on-plan-review",
        reason=PLAN_REVIEW,
        field="last_admission",
    )
    pointer["pass_hold"] = {
        "verdict": "held-for-allowance",
        "recorded_at": "2026-12-01T11:59:30+00:00",
    }
    queue = work_queue.read(_write(tmp_path, [pointer]), NOW)

    assert queue is not None
    assert queue["ready"] == 1
    assert queue["held_by_admission"] == 0
    assert queue["oldest_ready_seconds"] == 60 * 60.0


def test_a_coordinator_hold_outside_admission_stays_paused(tmp_path: Path) -> None:
    """A request a coordinator set aside is paused, not held by admission."""
    pointer = _pointer(
        "r-set-aside", queued_at="2026-12-01T10:00:00Z", verdict="held-for-allowance"
    )
    pointer["queue_hold"] = {"reason": "the lead asked for it"}
    queue = work_queue.read(_write(tmp_path, [pointer]), NOW)

    assert queue is not None
    assert queue["paused"] == 1
    assert queue["ready"] == 0
    assert queue["held_by_admission"] == 0
