"""A standing ingest that owns the index, so a reader only reads.

The durable record is an append-only JSONL file per serve, written on shared
storage by the on-node recorder. The query side is a disposable SQLite index
derived from it (:mod:`imas_ambix.agent.telemetry_index`). This module is the
process that keeps that index current as a standing loop -- one writer, many
readers -- so a reader such as ``agent watch`` is not the process that maintains
the store it queries. The fleet allocation's supervisor starts the loop and
keeps it running, so it ends with the allocation and starts again with it.

**A tick hands the index the whole directory, and the index opens none of it
unnecessarily.** The record is written continuously, and on a network
filesystem re-reading a file to discover it has not changed costs the whole
file. Offering only what moved would make a job's tier selection blind: a serve
job offers its window at several resolutions -- a raw receipts file and its
minute and hour compactions -- and which one to read depends on which of them
exist, so the whole set has to be seen even when only one file changed. The
ingest therefore receives every discovered source, and declines to re-read a
source it has consumed to its end whose length and modification time have not
moved. A tick still fingerprints each source's ``(inode, size, mtime)`` from the
previous tick and reports the metadata decision, so a caller can see what moved
without a second scan. The fingerprint also catches a rewrite that leaves both
length and modification time untouched, exactly as it escapes the index's own;
neither the recorder, a roll nor a compaction can produce one, because each of
them writes.

**The tick is a pure step over one pass.** It holds no clock and no loop of its
own, so a test can drive it directly and a caller can wrap it however the
process is scheduled. :func:`run` is that loop: it ticks on a cadence in
seconds, carrying the source fingerprints from one tick to the next, and stops
after *iterations* when a caller asks it to.

**One writer is this module's own property, and it is not yet the system's.**
A tick opens record files for reading only; the index file is the sole thing
written. That is what makes a process started through this module the only
writer of the index it holds, and it is a property of the code rather than a
convention: nothing here opens a record file in a writing mode. It says nothing
about the rest of the system. A reader still ingests the record itself -- the
reader-side change that would stop it is separate work and has not landed -- so a
reader running today writes the same index this loop is meant to own, and the
single-writer guarantee holds only while no reader runs.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as _dt
import logging
import sqlite3
import time
from typing import TYPE_CHECKING, Any

from imas_ambix.agent import telemetry_retention
from imas_ambix.agent.telemetry_index import IngestReport, TelemetryIndex, discover

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence
    from pathlib import Path

    from imas_ambix.agent.telemetry_retention import ApplyReport, RunningProvider

#: Default cadence, in seconds, between ticks of the standing loop. The record
#: is written continuously, so a minute is short enough that the index is never
#: far behind it, and long enough that a pass over the whole directory is not
#: the loop's whole cost. The fleet allocation's supervisor starts the loop and
#: keeps it running; it ends with the allocation and starts again with it.
DEFAULT_CADENCE_SECONDS = 60.0

#: How often the retirement pass runs from the standing loop. A day is the
#: cadence the scheduled-retirement decision names: a raw file's eligibility
#: moves on the day scale, so a listing more often costs whole-record reads for
#: a list that cannot have grown.
DEFAULT_RETENTION_INTERVAL_SECONDS = 24 * 60 * 60.0
_LOG = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class RetentionReport:
    """What one scheduled retirement pass did, or why it did nothing.

    ``ran`` is false when the pass was not yet due. ``error`` carries a pass
    failure, which is logged and contained so ingest keeps indexing.
    ``pending_forget`` retains raw paths whose index cleanup failed after they
    were deleted. ``vacuum_owed`` persists until cleanup and vacuum both work.
    """

    ran: bool
    manifest_path: Path | None = None
    removed: tuple[Path, ...] = ()
    skipped: tuple[tuple[Path, str], ...] = ()
    error: str | None = None
    vacuum_owed: bool = False
    pending_forget: tuple[Path, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ran": self.ran,
            "manifest": None if self.manifest_path is None else str(self.manifest_path),
            "removed": [str(path) for path in self.removed],
            "skipped": [[str(path), reason] for path, reason in self.skipped],
            "error": self.error,
            "vacuum_owed": self.vacuum_owed,
            "pending_forget": [str(path) for path in self.pending_forget],
        }


def retention_pass(
    index: TelemetryIndex,
    directory: str | Path,
    *,
    manifest_dir: str | Path = telemetry_retention.RETENTION_MANIFEST_DIR,
    older_than_days: float = telemetry_retention.DEFAULT_OLDER_THAN_DAYS,
    now: float | None = None,
    running: RunningProvider | None = None,
    vacuum_owed: bool = False,
    pending_forget: tuple[Path, ...] = (),
) -> RetentionReport:
    """List eligible raw receipts, apply the manifest, and give the space back.

    The listing rebuilds an ended job's tiers before it judges them, deletes
    only a file that still matches the manifest's digests, and never a tier. A
    scheduler read that refuses is caught here, so an absent answer is never
    read as an empty job table. Errors before apply retire nothing and are
    logged here so a failed pass never ends the ingest loop.

    When a retirement removed something, the index drops the retired sources'
    rows and is vacuumed, so the space a deleted file's samples held returns to
    the filesystem. A failed source deletion is retried before vacuum; a locked
    vacuum is likewise retried on the next pass even when no file is eligible.
    The index's own bound is applied on every pass, whether or not a file was
    retired, because a store whose raw files are all still needed must still
    shed its oldest history rather than grow without limit on the disk that
    holds it.
    """
    manifest: Path | None = None
    removed: tuple[Path, ...] = ()
    skipped: tuple[tuple[Path, str], ...] = ()
    error: Exception | None = None
    try:
        result = telemetry_retention.scan(
            directory, older_than_days=older_than_days, now=now, running=running
        )
        if result.eligible:
            manifest = telemetry_retention.write_manifest(
                result, manifest_dir=manifest_dir, now=now
            )
            report: ApplyReport = telemetry_retention.apply_manifest(
                manifest, now=now, running=running
            )
            removed, skipped = report.removed, report.skipped
    except Exception as exc:
        error = exc
    paths_to_forget = tuple(dict.fromkeys((*pending_forget, *removed)))
    if paths_to_forget:
        vacuum_owed = True
        try:
            index.forget(paths_to_forget)
        except Exception as exc:
            error = error or exc
            pending_forget = paths_to_forget
        else:
            pending_forget = ()
    if vacuum_owed and not pending_forget:
        try:
            index.vacuum()
        except Exception as exc:
            error = error or exc
        else:
            vacuum_owed = False
    try:
        index.trim_to_bound()
    except Exception as exc:
        error = error or exc
    if error is not None:
        _LOG.error("telemetry retention pass failed: %s", error)
    return RetentionReport(
        ran=True,
        manifest_path=manifest,
        removed=removed,
        skipped=skipped,
        error=None if error is None else str(error),
        vacuum_owed=vacuum_owed,
        pending_forget=pending_forget,
    )


@dataclasses.dataclass
class ScheduledRetention:
    """Runs :func:`retention_pass` at most once per *interval_seconds*.

    The cadence lives here rather than in the ingest loop, so the loop stays a
    pure sequence of ticks and a test can drive a day of passes without waiting
    a day.

    A pass is due only once *interval_seconds* have passed since the last one
    that ran. ``clock`` is injected, so a caller -- a test, or a service whose
    clock is not the wall's -- decides what "now" is. ``last_report`` is the
    latest pass this object ran, so a caller observes the loop's retirements
    without holding the loop's return value.
    """

    index: TelemetryIndex
    directory: str | Path
    manifest_dir: str | Path = telemetry_retention.RETENTION_MANIFEST_DIR
    older_than_days: float = telemetry_retention.DEFAULT_OLDER_THAN_DAYS
    interval_seconds: float = DEFAULT_RETENTION_INTERVAL_SECONDS
    clock: Callable[[], float] = time.time
    running: RunningProvider | None = None
    last_report: RetentionReport | None = dataclasses.field(default=None, init=False)
    _last_run: float | None = dataclasses.field(default=None, init=False)
    _vacuum_owed: bool = dataclasses.field(default=False, init=False)
    _pending_forget: tuple[Path, ...] = dataclasses.field(default=(), init=False)

    def due(self, now: float | None = None) -> bool:
        moment = self.clock() if now is None else float(now)
        return self._last_run is None or (
            moment - self._last_run >= self.interval_seconds
        )

    def __call__(self, now: float | None = None) -> RetentionReport:
        moment = self.clock() if now is None else float(now)
        if not self.due(moment):
            return RetentionReport(ran=False)
        self._last_run = moment
        report = retention_pass(
            self.index,
            self.directory,
            manifest_dir=self.manifest_dir,
            older_than_days=self.older_than_days,
            now=moment,
            running=self.running,
            vacuum_owed=self._vacuum_owed,
            pending_forget=self._pending_forget,
        )
        self._vacuum_owed = report.vacuum_owed
        self._pending_forget = report.pending_forget
        self.last_report = report
        return report


@dataclasses.dataclass(frozen=True)
class SourceFingerprint:
    """The metadata that decides whether a record file needs to be read again.

    ``inode`` names the file behind the path, so a name repointed at a fresh
    file -- a roll that renames the live file and starts a new one -- is read
    rather than mistaken for the bytes the old name held. ``size`` catches an
    append, and ``mtime_ns`` catches a rewrite that does not change the length.
    ``None`` from :meth:`of` means the path is not a readable regular file and
    is not a source this tick should track.
    """

    inode: int
    size: int
    mtime_ns: int

    @classmethod
    def of(cls, path: Path) -> SourceFingerprint | None:
        try:
            stat = path.stat()
        except OSError:
            return None
        if not path.is_file():
            return None
        return cls(inode=stat.st_ino, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


#: A source path's fingerprint, keyed by path. The map is what one tick hands
#: the next, so a caller never has to know how the decision is made.
SourceStates = dict[str, SourceFingerprint]


@dataclasses.dataclass(frozen=True)
class TickReport:
    """What one tick discovered, what it read, and the state it carries forward.

    ``files_read`` counts the sources handed to the index because their metadata
    moved; ``files_skipped`` counts the sources whose fingerprint was unchanged
    and which were therefore never opened. ``sources`` is the fingerprint map a
    caller passes as *previous* to the next tick.
    """

    files_discovered: int
    files_read: int
    files_skipped: int
    ingest: IngestReport
    sources: Mapping[str, SourceFingerprint]

    def to_dict(self) -> dict[str, Any]:
        return {
            "files_discovered": self.files_discovered,
            "files_read": self.files_read,
            "files_skipped": self.files_skipped,
            "ingest": self.ingest.to_dict(),
            "sources": len(self.sources),
        }


def pending_sources(
    directory: str | Path,
    previous: Mapping[str, SourceFingerprint] | None = None,
    *,
    pattern: str | None = None,
) -> tuple[list[Path], SourceStates]:
    """The sources whose metadata moved since *previous*, and the new state.

    A source is pending when its fingerprint differs from the one recorded for
    it, and when it has no recorded fingerprint -- a file this ingest has not
    seen. The returned state carries a fingerprint for every source discovered
    this pass, pending or not, so an unchanged source is carried forward rather
    than dropped and re-read on the next tick.

    *pattern* is passed through to :func:`~imas_ambix.agent.telemetry_index.discover`;
    the default roll-aware rule is the right one for a receipts directory.
    """
    pending, states, _ = _scan(directory, previous, pattern=pattern)
    return pending, states


def _scan(
    directory: str | Path,
    previous: Mapping[str, SourceFingerprint] | None,
    *,
    pattern: str | None,
) -> tuple[list[Path], SourceStates, list[Path]]:
    """``(pending, state, discovered)`` for one pass over *directory*.

    The discovered list is what a tick offers the index: every file under the
    directory, not only what moved. A serve job is counted from one of several
    files that carry the same window at different resolutions, and the choice
    depends on which of them exist, so the whole directory has to be seen for
    the selection to be right even when only one of a job's files changed.
    """
    known = previous or {}
    states: SourceStates = {}
    pending: list[Path] = []
    discovered: list[Path] = []
    for path in discover(directory, pattern):
        fingerprint = SourceFingerprint.of(path)
        if fingerprint is None:
            continue
        discovered.append(path)
        key = str(path)
        states[key] = fingerprint
        if known.get(key) != fingerprint:
            pending.append(path)
    return pending, states, discovered


def tick(
    index: TelemetryIndex,
    directory: str | Path,
    *,
    previous: Mapping[str, SourceFingerprint] | None = None,
    pattern: str | None = None,
) -> TickReport:
    """Append the rows new to every source under *directory* since *previous*.

    The whole discovered set is handed to the index, not only what moved, so a
    job's tier selection sees every file it offers -- a raw file and its
    compactions -- and reads the finest tier of them rather than counting each.
    The index leaves an unchanged file unopened, so offering the directory whole
    does not re-read it, and ``files_read`` and ``files_skipped`` report the
    metadata decision alone. The report's ``sources`` is what a caller threads
    into the next tick's *previous*.
    """
    pending, states, discovered = _scan(directory, previous, pattern=pattern)
    report = index.ingest(discovered)
    return TickReport(
        files_discovered=len(states),
        files_read=len(pending),
        files_skipped=len(states) - len(pending),
        ingest=report,
        sources=states,
    )


def _is_lock_error(error: sqlite3.OperationalError) -> bool:
    """Whether an ``OperationalError`` is SQLite reporting a locked or busy file."""
    message = str(error).lower()
    return "locked" in message or "busy" in message


def _announce_failed_tick(error: sqlite3.OperationalError) -> None:
    """Print one flushed line naming a failed tick and its error message.

    The line is the default *on_error*: the failure is announced where the
    standing service's operator can see it, and the loop carries on rather than
    ending on a condition that clears itself. The message's newlines are
    flattened to spaces so the announcement stays one line whatever SQLite put
    in it.
    """
    stamp = _dt.datetime.now(_dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    message = " ".join(str(error).splitlines())
    print(f"{stamp} ingest tick failed: {message}", flush=True)


def run(
    index: TelemetryIndex,
    directory: str | Path,
    *,
    cadence: float = DEFAULT_CADENCE_SECONDS,
    iterations: int | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_tick: Callable[[TickReport], None] | None = None,
    on_error: Callable[[sqlite3.OperationalError], None] | None = None,
    retention: Callable[[], object] | None = None,
    previous: Mapping[str, SourceFingerprint] | None = None,
    pattern: str | None = None,
) -> list[TickReport]:
    """Tick *index* over *directory* every *cadence* seconds.

    The source fingerprints are carried across ticks here, so the loop is the
    only place the previous-tick state lives; a caller that drives
    :func:`tick` itself threads the same state. A finite count returns the
    reports it collected and never sleeps past the last tick, so a caller asking
    for one tick pays nothing for a cadence it did not use; a caller asking for
    zero ticks gets an empty list and touches nothing. With *iterations*
    ``None`` the loop runs until the process ends, or the injected *sleep*
    raises, which is the standing service the fleet supervisor runs; it keeps
    only the latest report, so a service that runs for months holds no growing
    history.

    *sleep*, *on_tick* and *on_error* are injected so a caller -- a test, or a
    service that wants to log each pass or each failure -- can supply its own
    without the loop knowing. A tick that raises SQLite's lock error is not a
    fault in the record: another process holds the index file for a moment, so
    the loop discards the failed tick's open transaction, keeps the source
    fingerprints it started that tick from -- so the rows it did not read are
    still pending -- hands the message to *on_error* (which by default prints
    one flushed line), and ticks again on the next cadence. Every other
    exception is not self-clearing and propagates. A failed tick counts as one
    of *iterations*, so a finite caller cannot loop forever on a lock that never
    clears.
    """
    if cadence <= 0:
        raise ValueError(f"cadence must be positive seconds, not {cadence!r}")
    if iterations is not None and iterations < 0:
        raise ValueError(f"iterations must not be negative, not {iterations!r}")
    if iterations == 0:
        return []
    state = previous
    reports: list[TickReport] = []
    ticks = 0
    while True:
        ticks += 1
        try:
            report = tick(index, directory, previous=state, pattern=pattern)
        except sqlite3.OperationalError as error:
            if not _is_lock_error(error):
                # A non-lock OperationalError is a fault in the store itself,
                # not transient contention, so it ends the process as before.
                raise
            # A locked index clears on its own: drop the failed tick's open
            # transaction, keep the fingerprints this tick began from so the
            # rows it did not read are still pending, and tick again.
            index.rollback()
            (on_error or _announce_failed_tick)(error)
        else:
            state = report.sources
            if iterations is None:
                # The scheduled service never returns, so a list that grew by
                # one per tick would grow for the life of the process. Rebind so
                # the previous list is dropped for collection; the latest report
                # is all a caller can observe of an endless loop, so it is all
                # that is kept.
                reports = [report]
            else:
                reports.append(report)
            if on_tick is not None:
                on_tick(report)
            if retention is not None:
                retention()
        if iterations is not None and ticks >= iterations:
            break
        sleep(cadence)
    return reports


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Keep the telemetry index current from the recorded receipts"
    )
    parser.add_argument(
        "--record",
        "--record-dir",
        dest="record_dir",
        required=True,
        help="receipts directory to ingest",
    )
    parser.add_argument(
        "--index",
        dest="index_path",
        required=True,
        help="index file to append to",
    )
    parser.add_argument(
        "--cadence",
        type=float,
        default=DEFAULT_CADENCE_SECONDS,
        help="seconds between ticks (default: %(default)s)",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="take one tick and exit rather than loop on the cadence",
    )
    parser.add_argument(
        "--no-retention",
        dest="retention",
        action="store_false",
        help="do not run the daily retirement pass from the loop",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the standing ingest the fleet supervisor keeps up: a tick or a loop.

    The default is the loop the fleet allocation's supervisor starts and keeps
    running, so the store stays current for a reader that has not run yet; it
    ends with the allocation and starts again when the allocation does. A
    caller with ``--once`` takes a single tick instead. Either way the entry
    point names the index it writes explicitly rather than defaulting to a
    reader's cache path, so the process that owns the store is never pointed at
    the one ``agent watch`` queries by accident.

    The loop carries the scheduled retirement: it lists eligible raw receipts
    once a day, applies the manifest, drops the retired sources from the index
    and vacuums it. A producer that wants the index alone passes
    ``--no-retention``.
    """
    args = _parser().parse_args(argv)
    index = TelemetryIndex(args.index_path)
    retention = ScheduledRetention(index, args.record_dir) if args.retention else None
    try:
        run(
            index,
            args.record_dir,
            cadence=args.cadence,
            iterations=1 if args.once else None,
            retention=retention,
        )
    finally:
        index.close()
    return 0


__all__ = [
    "DEFAULT_CADENCE_SECONDS",
    "DEFAULT_RETENTION_INTERVAL_SECONDS",
    "RetentionReport",
    "ScheduledRetention",
    "SourceFingerprint",
    "SourceStates",
    "TickReport",
    "main",
    "pending_sources",
    "retention_pass",
    "run",
    "tick",
]


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
