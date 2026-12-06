"""A disposable SQLite index over the append-only serving record.

The durable record is line-delimited JSON appended by the on-node recorder
(:mod:`imas_ambix.agent.serving_receipts`) and by the router
(:mod:`imas_ambix.agent.request_receipts`). It is written on GPFS, where
SQLite's WAL mode does not exist and rollback-journal locking beside a
continuous writer carries a documented risk, so the durable side is a short
append of one line and the query side is a local index derived from it. The
index can therefore never itself be the only copy of anything: it is built by
reading the record, deleted and rebuilt on corruption, on a schema change, or
on demand, and a rebuild is expected to reproduce the same query results.

**The tail is keyed on the inode, and a line's identity is its inode and byte
offset.** The two are different jobs, and each covers what the other cannot.
The offset records how far this index has consumed a byte stream, so an
ordinary append adds only the new lines to the index, and it is looked up by
inode rather than by path because a rolled file keeps its bytes and loses its
name —
resuming per path would re-read everything the rolled file holds. The
``(inode, offset)`` uniqueness on the sample table then makes a re-read
harmless anyway: the bytes come back under a new path, and every line collides
with the sample already stored for that inode and offset. Offset alone would
not do it either, because a path replaced by a new file is a new inode at
offset zero, and its lines must be read.

**A quantity the record does not carry stays absent.** An aggregate over a
measurement no sample in the window carried returns ``None`` rather than
``0.0``, which is the distinction the flat receipt row's recorded nulls
destroyed: a missing reading and a measured zero must not read the same.

**A rewrite is checked on a changed source.** A source whose size and mtime
match its consumed row is skipped without opening it. When either differs, the
index compares the first and last 64 KiB of the consumed region with stored
probe digests, and checks size and mtime direction. A running hash extends the
stored whole-prefix digest with appended lines, so an ordinary changed-source
tick reads only the new bytes and the probes. A new process verifies a source
when it changes or its full identity check comes due. The stored mtime remains
the last fully
verified one while a changed source passes only the probes, which keeps that
source on the changed path until the hourly full check. A rewrite confined to
the middle is detected at that check even when no further bytes are appended.
A missing recorded digest cannot be trusted and makes the source start again.

**Every key carries the host that recorded the row, because an inode does not
name a machine.** An inode number is unique within one filesystem and nowhere
else, so two hosts recording a file of the same name at the same path produce
the same ``(path, inode)`` and the same ``(inode, offset)`` while holding
different readings -- and a key without a host merges the two irrecoverably,
which is worse than either being wrong. The host is what the row says it was
recorded on (:func:`row_host`). A row that names none is stored under an
explicit unknown-host marker (:data:`UNKNOWN_HOST`) and its ``key_kind`` says so
(:data:`UNKNOWN_HOST_SCOPE`), because a record shared across nodes is written on
one machine and read on another: the reading machine's nodename is not evidence
of where a row was written, and a row that adopted it would be keyed under an
identity nothing recorded. A caller that knows the machine passes *host*, and
:func:`receipts_host` resolves it from a receipts file's own job id for the
caller that does not.

**Every key carries the boot as well, because a hostname does not survive a
reboot.** The quantities this record holds are largely cumulative counters, and
every one of them restarts from zero when the machine reboots, so two readings
taken from one hostname on either side of a reboot difference as though the
counter had jumped -- a real measurement, silently wrong, with nothing on either
row to say so. The boot identity (:func:`row_boot_id`) is what separates them:
the same value on two rows means one uninterrupted run of counters, and a
different value means the counters between them are not differenceable at all.
It is resolved per row rather than per file, because one file may hold rows from
both sides of a reboot while its hostname never moves. A boot identity is
validated by :func:`~imas_ambix.agent.throttling.parse_boot_id`, which accepts
only the kernel's canonical lowercase spelling and raises on anything else, and
the refusal does not drop the row: it is keyed by its host alone, and its
``key_kind`` records which of the two keys it got. A row that announces its key
is a different object from one that merely lacks a field -- the reboot guarantee
holds on one side of a comparison and not the other, and a reader can see which.

**Discovery reaches the roll suffixes it intends and nothing else.** A record and
its numbered roll are selected by default; a name that merely contains
``.jsonl`` -- a summary written beside the record, or an archive of it -- is not,
because a file selected by accident is either a parse failure that takes the
whole pass with it or, worse, a roll whose bytes are counted as nothing. A
compressed roll is refused by name with its reason rather than read as text, so a
pass that meets one fails where the operator can see which file caused it.

**A serve job is counted from one tier of its files, because the tiers overlap.**
One job leaves a raw receipts file and, beside it, its minute and hour
compactions, each naming the same job id and carrying the same window at a
coarser resolution. Ingesting all of them answers a window covered by both a raw
file and its compaction from both, so the same traffic is counted once per tier.
:meth:`TelemetryIndex.ingest` therefore reads only the finest tier offered for a
job -- the raw file when it exists, else the minute tier, else the hour -- and
drops the samples an earlier pass stored from a job's now-deselected tier. The
deletion is what lets a retention policy remove a raw file: the next pass falls
back to that job's minute tier, and the totals do not move.

Aggregation of receipt intervals is not reimplemented here.
:mod:`imas_ambix.agent.receipt_bins` already owns it, and
:meth:`TelemetryIndex.receipt_bins` calls
:func:`~imas_ambix.agent.receipt_bins.summarise_receipt_rows` directly, handing
over rows it already holds. The module's path-reading entry point is a different
caller and is not wired into this index.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import math
import re
import sqlite3
import subprocess
import time
from collections.abc import Mapping
from contextlib import closing
from pathlib import Path
from typing import TYPE_CHECKING, Any

from imas_ambix.agent.receipt_bins import (
    DEFAULT_WIDTH_BINS,
    ReceiptBinReport,
    summarise_receipt_rows,
)
from imas_ambix.agent.throttling import parse_boot_id, read_host

if TYPE_CHECKING:
    import os
    from collections.abc import Iterable, Iterator

#: Record keys a row can name its recording host under, in precedence order.
#: ``host`` is the row-level spelling and ``hostname`` the one the job section
#: uses for the node it queried, so a producer that promotes that reading to the
#: row needs no change here.
_HOST_KEYS = ("host", "hostname")

#: The record section a producer states its machine under when it does not state
#: it at the row's top level, and the key it names the boot under.
_HOST_SECTION = "host"
_BOOT_ID_KEY = "boot_id"

#: The column naming which of the two keys a stored row got. It is carried back
#: out to every read surface that returns rows, so a degraded key announces
#: itself to a reader instead of looking like the keyed case.
_KEY_KIND_KEY = "key_kind"

#: The record key a compacted row states the opening value of its own window
#: under, per cumulative counter. A measurement extracted from that block is
#: stored under this prefix, which is how the query layer reaches a compacted
#: row's opening without a second table.
_OPEN_MEASUREMENT_PREFIX = "open."

#: Key-scope markers, stored beside every key so a row says which identity it
#: was keyed by. ``BOOT_SCOPE`` means the key carried a boot identity and two
#: such rows may be differenced; ``HOST_SCOPE`` means the boot was unknown, so
#: the row is stored and readable but no reboot guarantee attaches to it;
#: ``UNKNOWN_HOST_SCOPE`` means the record named no machine at all, so not even
#: the host is a recorded identity.
BOOT_SCOPE = "host+boot"
HOST_SCOPE = "host"
UNKNOWN_HOST_SCOPE = "unknown-host"

#: The stored host of a row whose machine is unknown. It is the empty string
#: rather than ``NULL`` for the same reason as the unknown boot below: a
#: ``UNIQUE`` treats NULLs as distinct from each other, so a null host would
#: make the key accept every duplicate instead of refusing the second.
UNKNOWN_HOST = ""

#: The stored boot identity of a row whose boot is unknown. It is the empty
#: string rather than ``NULL`` because ``UNIQUE`` treats NULLs as distinct from
#: each other, which would make the uniqueness guard insert every unkeyed
#: duplicate instead of refusing it.
UNKNOWN_BOOT_ID = ""

#: The job id a receipts filename carries, in the suffix the recorder writes:
#: ``<slug>-<job id>.jsonl``. A roll date sits between the job id and the suffix
#: once the recorder has closed a UTC day into a segment, and a roll or
#: compression suffix trails the ``.jsonl``: none of them moves the digits, so
#: the open record and every segment it rolled into name one job.
_JOB_ID_IN_NAME = re.compile(r"-(\d+)(?:\.\d{8})?\.jsonl(?:\.\d+)?(?:\.gz)?\Z")

#: A receipts filename whose tier the recorder states between the job id and the
#: suffix, as ``<slug>-<job id>.minute...`` is a sibling of the raw file rather
#: than the record itself: the raw file reads ``<slug>-<job id>.jsonl`` and its
#: compactions insert ``.minute`` or ``.hour`` before the suffix.
_TIER_IN_NAME = re.compile(r"-(\d+)\.(minute|hour)\.jsonl(?:\.\d+)?(?:\.gz)?\Z")

#: The resolution tiers a serve job's receipts roll through, ranked so the finest
#: is the smallest. A job is counted from the finest tier it offers, so these
#: ranks are what "raw when it exists, otherwise minute, otherwise hour" means.
_TIER_RANKS = {"raw": 0, "minute": 1, "hour": 2}

#: The tier a receipts filename carries when it names no coarser one of its own.
_RAW_TIER = "raw"

#: What ``sacct`` prints in place of a node name when the field carries none.
#: These are words rather than machines, and ``scontrol`` echoes each one back
#: as though it had resolved it -- one line, exit zero -- so a placeholder must
#: be refused by name and not by shape.
_UNRESOLVED_NODE_NAMES = frozenset({"none", "unknown", "n/a", "null"})

#: The shape of one node name: a single unpunctuated token carrying no hostlist
#: syntax and no whitespace. An unexpanded hostlist token carries ``[``, ``]``,
#: ``,`` or ``+``, and a report naming several nodes carries spaces, so a value
#: matching this is one machine's name rather than a list or its truncation.
_NODE_NAME = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]*\Z")

#: Quantity names whose value is a cumulative total since the engine started,
#: so their period figure is the difference of two endpoints and never a sum.
#: The canonical engine section is the authority and supplies every spelling
#: listed; a name ending in ``_total`` is treated as cumulative as well, which
#: is what keeps a row recorded before the engine section existed correctly
#: classified without listing its flat names here.
CUMULATIVE_MEASUREMENTS: frozenset[str] = frozenset(
    {
        "engine.prompt_tokens",
        "engine.generation_tokens",
        "engine.prefix_cache_queries",
        "engine.prefix_cache_hits",
        "engine.cached_prompt_tokens.device",
        "engine.cached_prompt_tokens.external",
    }
)

#: How many record lines one ingest pass consumes before it commits and
#: advances the source row. A commit per row makes SQLite pay its journal and
#: fsync cost once per sample; batching bounds that cost while keeping the
#: window a pass can be killed inside small, because every committed batch
#: advances the source's offset and digest to the end of its last line, so a
#: pass that dies mid-source resumes at the last committed batch and re-reads
#: no committed row. It is a keyword on :meth:`TelemetryIndex.ingest` so tests
#: can lower it and observe the boundaries.
DEFAULT_BATCH_ROWS = 1000
IDENTITY_PROBE_BYTES = 64 * 1024
FULL_IDENTITY_INTERVAL = 3600.0

#: The most the on-disk index -- the database file together with its
#: write-ahead log -- may occupy. The index lives on the fleet node's 23 GB
#: node-local disk, and every queued crew request is held once that disk falls
#: under 4 GiB free, so the index keeps a bound well clear of it. A period the
#: index has shed is still answerable from the snapshots under home
#: (:func:`imas_ambix.agent.index_placement.read_window_rows`).
DEFAULT_INDEX_BOUND_BYTES = 1_000_000_000

#: The most recent span the bound never trims, measured from the newest sample
#: the index holds. Keeping it means the monitor's one-hour and one-day figures
#: describe the same data before and after a trim, even on a store busy enough
#: the newest history alone can exceed the bound; a trim reports the bound
#: unmet rather than deleting the figures the monitor is about to read.
RETAINED_INDEX_SECONDS = 24 * 60 * 60.0

#: The span of hourly summaries kept after their samples are shed. It is the
#: longest period the watcher's ledger reports (a month) plus a day, so the
#: month row is answerable at its full width and a bound tight enough to shed
#: durable summaries does so only beyond what any ledger reads.
LEDGER_SPAN_HOURS = 31 * 24

#: The first hour the receipt record itself covers. An hour that begins before
#: it is answered from a recovered snapshot, because the receipts hold no
#: sample there, and that snapshot is the fuller record: a sparse receipt-tier
#: row for such an hour does not displace it. Every hour from this one onward is
#: receipt-sourced and is never marked recovered, even when a snapshot also
#: holds it.
FIRST_RECEIPT_HOUR = int(
    _dt.datetime(2026, 11, 20, tzinfo=_dt.UTC).timestamp() // 3600
)

#: How many estimate-then-reclaim rounds one trim may take. Each round's size
#: estimate is derived from the pages the store holds, so a round can fall
#: short; the cap bounds the work a single call can cost.
TRIM_ROUNDS = 4


@dataclasses.dataclass
class _SourceHash:
    offset: int
    digest: Any
    head: bytes
    tail: bytes
    verified_at: float
    verified_mtime_ns: int

    def copy(self) -> _SourceHash:
        return _SourceHash(
            self.offset,
            self.digest.copy(),
            self.head,
            self.tail,
            self.verified_at,
            self.verified_mtime_ns,
        )


_SCHEMA = """
CREATE TABLE IF NOT EXISTS source (
    host     TEXT    NOT NULL,
    boot_id  TEXT    NOT NULL,
    key_kind TEXT    NOT NULL,
    path     TEXT    NOT NULL,
    inode    INTEGER NOT NULL,
    size     INTEGER NOT NULL,
    offset   INTEGER NOT NULL,
    rows       INTEGER NOT NULL DEFAULT 0,
    -- digest of the first `offset` bytes of the file; NULL means no identity is
    -- recorded for the consumed region, which makes that region unverifiable
    prefix_sha TEXT,
    head_sha TEXT,
    tail_sha TEXT,
    -- modification time at the last full identity verification; NULL means
    -- no verified metadata is known and the region is re-read rather than assumed
    mtime_ns   INTEGER,
    PRIMARY KEY (host, boot_id, path, inode)
);

CREATE TABLE IF NOT EXISTS sample (
    id           INTEGER PRIMARY KEY,
    host         TEXT    NOT NULL,
    boot_id      TEXT    NOT NULL,
    key_kind     TEXT    NOT NULL,
    inode        INTEGER NOT NULL,
    offset       INTEGER NOT NULL,
    path         TEXT    NOT NULL,
    ts           TEXT,
    ts_epoch     REAL,
    job_id       TEXT,
    profile_slug TEXT,
    served_name  TEXT,
    gpus         INTEGER,
    payload      TEXT    NOT NULL,
    UNIQUE (host, boot_id, inode, offset)
);

CREATE TABLE IF NOT EXISTS measurement_name (
    id   INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS measurement (
    sample_id INTEGER NOT NULL REFERENCES sample(id) ON DELETE CASCADE,
    name_id   INTEGER NOT NULL REFERENCES measurement_name(id),
    value     REAL    NOT NULL,
    PRIMARY KEY (sample_id, name_id)
);

CREATE INDEX IF NOT EXISTS measurement_lookup
    ON measurement (name_id, sample_id);

CREATE INDEX IF NOT EXISTS sample_source_time
    ON sample (host, boot_id, inode, ts_epoch, offset);

CREATE TABLE IF NOT EXISTS hourly_rollup (
    host             TEXT NOT NULL,
    boot_id          TEXT NOT NULL,
    inode            INTEGER NOT NULL,
    name_id          INTEGER NOT NULL REFERENCES measurement_name(id),
    hour             INTEGER NOT NULL,
    gauge_integral   REAL,
    coverage_seconds REAL NOT NULL,
    segments         TEXT,
    PRIMARY KEY (host, boot_id, inode, name_id, hour)
);

CREATE INDEX IF NOT EXISTS hourly_rollup_window
    ON hourly_rollup (name_id, hour);

-- The hourly summaries the size bound has shed its samples from. A row here
-- carries exactly what the hourly row carried, moved rather than recomputed, so
-- a period that outlives its samples is still answered from the same endpoints
-- the live rollup answered with before the trim.
CREATE TABLE IF NOT EXISTS durable_rollup (
    host             TEXT NOT NULL,
    boot_id          TEXT NOT NULL,
    inode            INTEGER NOT NULL,
    name_id          INTEGER NOT NULL REFERENCES measurement_name(id),
    hour             INTEGER NOT NULL,
    gauge_integral   REAL,
    coverage_seconds REAL NOT NULL,
    segments         TEXT,
    PRIMARY KEY (host, boot_id, inode, name_id, hour)
);

CREATE INDEX IF NOT EXISTS durable_rollup_window
    ON durable_rollup (name_id, hour);

CREATE INDEX IF NOT EXISTS sample_time
    ON sample (ts_epoch);

-- An hourly summary recovered from a snapshot of an earlier index, carrying the
-- source it was read from so a reader can tell a recovered figure from one the
-- receipts still support. These rows are not derived from the receipts in this
-- index and a rebuild does not discard them.
CREATE TABLE IF NOT EXISTS recovered_source (
    id          INTEGER PRIMARY KEY,
    path        TEXT NOT NULL,
    sha256      TEXT,
    identity    TEXT,
    hours       INTEGER NOT NULL DEFAULT 0,
    first_hour  INTEGER,
    last_hour   INTEGER,
    imported_at REAL,
    UNIQUE (path, sha256)
);

CREATE TABLE IF NOT EXISTS recovered_rollup (
    source_id        INTEGER NOT NULL REFERENCES recovered_source(id),
    host             TEXT NOT NULL,
    boot_id          TEXT NOT NULL,
    inode            INTEGER NOT NULL,
    name_id          INTEGER NOT NULL REFERENCES measurement_name(id),
    hour             INTEGER NOT NULL,
    gauge_integral   REAL,
    coverage_seconds REAL NOT NULL,
    segments         TEXT,
    PRIMARY KEY (source_id, host, boot_id, inode, name_id, hour)
);

CREATE INDEX IF NOT EXISTS recovered_rollup_window
    ON recovered_rollup (name_id, hour);
"""


@dataclasses.dataclass(frozen=True)
class IngestReport:
    """What one ingest pass consumed, per source and in total."""

    files_scanned: int
    rows_inserted: int
    rows_duplicate: int
    malformed: int
    bytes_read: int

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class TrimReport:
    """What one bound pass removed, and the size before and after it.

    ``after_bytes`` is read from the filesystem once the freed pages have been
    reclaimed, so it is the figure a reader compares against ``limit_bytes``
    rather than an estimate. ``retained_from`` is the epoch at which the
    retained history now begins, and is ``None`` when the pass removed nothing.
    """

    before_bytes: int
    after_bytes: int
    limit_bytes: int
    samples_removed: int
    rollups_removed: int
    retained_from: float | None

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclasses.dataclass(frozen=True)
class PartitionedTotal:
    """A cumulative counter totalled run by run, with the coverage behind it.

    ``total`` is the sum of the per-run differences, or ``None`` when no run
    of the window had two endpoints to difference -- which is not the same
    answer as ``0.0``, the total of runs that were observed and did not
    advance. ``coverage`` is the union of the contributing runs' own spans,
    clipped to the window and measured in seconds, so a window the record only
    partly covers reports that rather than the window's nominal length.
    """

    name: str
    total: float | None
    coverage: float
    runs: int
    #: The union of the contributing runs' spans, clipped to the window, as
    #: disjoint ``(start, end)`` pairs in ascending order. ``coverage`` is their
    #: total length; the spans themselves are carried because a reader that must
    #: name *where* the record was silent -- a gap that can be credited from
    #: another source -- cannot recover that publication. Empty when no run
    #: contributed, which is the same case ``total`` reports as ``None``.
    spans: tuple[tuple[float, float], ...] = ()


def _section_text(row: Mapping[str, Any], name: str) -> str | None:
    """*name* from the row's own ``host`` section, or ``None``.

    A producer that states its machine in a section of its own keeps the row's
    top-level keys for the readings, and the section ``host`` is exactly the
    machine the reading came from. Any other section is not read: a host named
    inside one describes the scope of the reading that section holds, not the
    machine the row was recorded on.
    """
    section = row.get(_HOST_SECTION)
    if not isinstance(section, Mapping):
        return None
    value = section.get(name)
    return value if isinstance(value, str) and value else None


def row_host(row: Mapping[str, Any]) -> str | None:
    """The host a record row says it was recorded on, or ``None``.

    The row's own top level is read first, then a ``host`` section of its own.
    A host named inside any other section is not this row's recording host but
    the scope of the reading that section holds, and a record whose job table is
    refreshed on a slower cadence than its other readings would then label its
    ticks with two different hosts.
    """
    for key in _HOST_KEYS:
        value = row.get(key)
        if isinstance(value, str) and value:
            return value
    return _section_text(row, "hostname")


def row_boot_id(row: Mapping[str, Any]) -> str | None:
    """The boot identity a record row says it was recorded on, or ``None``.

    Read from the row's own top level, then from its own ``host`` section, on
    the same rule as :func:`row_host`. The value is not judged here: a producer's
    spelling is validated where it is used as a key, by the same parser the
    producer validated it with.
    """
    value = row.get(_BOOT_ID_KEY)
    if isinstance(value, str) and value:
        return value
    return _section_text(row, _BOOT_ID_KEY)


def row_job_id(row: Mapping[str, Any]) -> str | None:
    """The serving job a record row says it belongs to, or ``None``.

    A run is one serving process, and the SLURM job that started it is what
    names that process when a serve restarts within one boot: the job id moves
    even where the host and boot do not. A row naming no job is a row whose
    process identity was not recorded -- a synthetic or legacy record -- and it
    belongs to no job rather than to the reader's own.
    """
    value = row.get("job_id")
    return value if isinstance(value, str) and value else None


def resolve_boot_id(candidate: str | None) -> tuple[str, str]:
    """``(stored boot identity, key scope)`` for a candidate boot identity.

    A canonical boot identifier is stored as itself and the scope says the key
    carried it. Anything the producer's parser refuses -- a malformed string, an
    empty one, an uppercase spelling of a canonical identifier -- is not used as
    a key and the scope says so; the row is still stored, under the same empty
    sentinel for every unknown boot so that its own uniqueness still holds.
    Never a refusal to store: a row whose boot cannot be established is a row to
    read with a caveat, not a row to drop.
    """
    if candidate is not None:
        try:
            return parse_boot_id(candidate), BOOT_SCOPE
        except ValueError:
            pass
    return UNKNOWN_BOOT_ID, HOST_SCOPE


def resolve_host(candidate: str | None) -> str:
    """The host a row is keyed by: the stated one, or the unknown-host marker.

    Never the reading machine's own name. A record whose rows state no host has
    not said where it was written -- a receipts directory on shared storage
    collects files written on one node and read on another -- so keying such a
    row under the reader's nodename asserts a machine nothing recorded. The
    empty-string marker is stored rather than ``NULL`` so the key's uniqueness
    still refuses a second unkeyed row, on the same rule as the unknown boot.
    """
    return candidate if candidate else UNKNOWN_HOST


def key_scope(host: str, boot_scope: str) -> str:
    """The ``key_kind`` a row keyed on *host* and *boot_scope* is stored with.

    The host is the outer dimension: a row with no host of its own is announced
    as unknown-host whatever its boot resolved to, because a boot identity says
    which uninterrupted run of counters a machine accumulated, and a record that
    never named the machine has no such run to point at.
    """
    return UNKNOWN_HOST_SCOPE if host == UNKNOWN_HOST else boot_scope


def receipts_job_id(path: str | Path) -> str | None:
    """The SLURM job id a receipts filename names, or ``None``.

    The on-node recorder writes ``<slug>-<job id>.jsonl``, so the job that
    produced a file -- and therefore the node that ran the serve -- is
    recoverable from the name alone, before any row states it.

    This is the one reader of that name. A rolled UTC day segment carries the
    same job id as the open record it was renamed from, with only the day it
    covers inserted before the suffix, so both resolve here rather than through
    a second parse kept beside the recorder.
    """
    match = _JOB_ID_IN_NAME.search(Path(path).name)
    return None if match is None else match.group(1)


def receipts_tier(path: str | Path) -> tuple[str, str] | None:
    """``(job id, tier)`` for a receipts file, or ``None``.

    A serve job's raw receipts file is ``<slug>-<job id>.jsonl`` and its
    compactions insert ``.minute`` or ``.hour`` before the suffix, so all three
    name the same job id and differ only in the tier between it and the suffix.
    A roll or compression suffix trails them and does not move either field. A
    name carrying no job id is not one of a serve job's tiered files -- a
    summary written beside the record, say -- and takes no tier, which is how a
    caller knows it is not part of a selection.
    """
    name = Path(path).name
    match = _TIER_IN_NAME.search(name)
    if match is not None:
        return match.group(1), match.group(2)
    job_id = receipts_job_id(name)
    return None if job_id is None else (job_id, _RAW_TIER)


def one_tier_per_job(paths: Iterable[str | Path]) -> tuple[list[Path], dict[str, str]]:
    """``(selected paths, {job id: selected tier})`` keeping one tier per job.

    A serve job offers its record at up to three resolutions at once -- the raw
    receipts file and its minute and hour compactions -- and each carries the
    same counters, so reading more than one counts the same window once per
    tier. The finest tier offered for a job is therefore the only one selected
    for it: the raw file wherever one is offered, else the minute tier, else the
    hour. The returned map names that choice per job, so a caller can drop
    samples a previous selection left behind -- a job that fell back to its
    minute tier because its raw file was deleted still holds the raw samples.

    A path naming no job takes no tier and is always selected, because it is not
    one of a job's tiered siblings and no rule applies to it.
    """
    tiers: dict[Path, tuple[str, str] | None] = {}
    chosen: dict[str, str] = {}
    for source in paths:
        path = Path(source)
        info = receipts_tier(path)
        tiers[path] = info
        if info is None:
            continue
        job, tier = info
        current = chosen.get(job)
        if current is None or _TIER_RANKS[tier] < _TIER_RANKS[current]:
            chosen[job] = tier
    selected = [
        path
        for path in tiers
        if tiers[path] is None or tiers[path][1] == chosen[tiers[path][0]]
    ]
    return selected, chosen


def _first_and_last_stamp(path: Path) -> tuple[float, float] | None:
    """The first and last record instants *path* holds, or ``None``.

    Read from the bounded head and tail windows rather than the whole file, so
    a 60 MB daily segment costs two small reads. A file whose head and tail
    windows are one and the same read (a file shorter than the probe) is read
    once. A file with no parseable record line reports ``None`` -- the same
    nothing a blank file offers, which is what keeps such a source out of the
    span comparison rather than giving it a window it does not hold.
    """
    try:
        size = path.stat().st_size
    except OSError:
        return None
    if size <= 0:
        return None
    try:
        head, tail = _probe_windows(path, size)
    except OSError:
        return None
    first = last = None
    for _offset, raw in _lines(head, 0):
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            stamp = _parse_timestamp(parsed.get("timestamp"))
            if stamp is not None:
                first = stamp
            break
    for _offset, raw in _lines(tail, size - len(tail)):
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            continue
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, Mapping):
            stamp = _parse_timestamp(parsed.get("timestamp"))
            if stamp is not None:
                last = stamp
    if first is None or last is None:
        return None
    return first, last


def _span_contains(outside: tuple[float, float], inside: tuple[float, float]) -> bool:
    """Whether *outside* covers every instant *inside* covers, ends included."""
    return outside[0] <= inside[0] and inside[1] <= outside[1]


def repeated_spans(
    paths: Iterable[str | Path],
    windows: Mapping[Path, tuple[float, float]] | None = None,
) -> dict[Path, Path]:
    """``{repeated path: the path that already holds its window}``.

    A serve writes one record, and two files holding the same stretch of one
    serve's readings are the same receipt counted twice. Coverage is summed per
    source, so a second file over an already-recorded window doubles the span a
    mean is divided by and adds one more difference of the serve's cumulative
    counters -- exactly the fault of a record rolled a second time.

    The series a file belongs to is its serve job: the same job id names one
    engine's record and its siblings, whatever their bytes. Only within one
    job are windows compared, so two different serves' overlapping hours are
    never mistaken for one another. A file whose window lies entirely within
    another's is the repeat; a file that reaches beyond it is not, because it
    holds readings the other does not.
    """
    by_job: dict[str, list[tuple[Path, tuple[float, float], int]]] = {}
    for source in paths:
        path = Path(source)
        info = receipts_tier(path)
        if info is None:
            continue
        job = info[0]
        window = (windows or {}).get(path) or _first_and_last_stamp(path)
        if window is None:
            continue
        try:
            size = path.stat().st_size
        except OSError:
            size = 0
        by_job.setdefault(job, []).append((path, window, size))
    repeats: dict[Path, Path] = {}
    for entries in by_job.values():
        if len(entries) < 2:
            continue
        ranked = sorted(
            entries,
            key=lambda entry: (
                entry[1][1] - entry[1][0],
                entry[2],
                str(entry[0]),
            ),
            reverse=True,
        )
        for position, (path, window, _size) in enumerate(ranked):
            for other, other_window, _other_size in ranked[:position]:
                if _span_contains(other_window, window):
                    repeats[path] = other
                    break
    return repeats


def _holds_a_record_line(path: Path) -> bool:
    """Whether *path* carries at least one line that parses as a record.

    A file the recorder has opened but not yet written to, a compaction that
    wrote nothing, and a file of only blank separators all hold no record line.
    A line that is present but does not parse as a JSON object holds no record
    either: the recorder writes one JSON object per line, so a file whose every
    line fails to parse offers the job nothing to read, exactly as a blank one
    does. The scan stops at the first line that parses, so a settled record
    costs one line rather than the whole file; a file that cannot be opened
    holds nothing this can read, which is also what an absent one offers.
    """
    try:
        with path.open("rb") as handle:
            for raw in handle:
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, Mapping):
                    return True
    except OSError:
        return False
    return False


def receipts_host(path: str | Path) -> str:
    """The node a receipts file was written on, from the job id in its name.

    The recorder runs inside the allocation, so the job's node list is the
    machine its rows came from. Two reads are needed because the scheduler
    reports an allocation's nodes as a single compressed hostlist token -- a
    fourteen-node job is ``98dci4-clu-[5073-5086]``, one whitespace-delimited
    field that names fourteen machines -- and because ``sacct`` truncates that
    field at its default column width, so the same job also reads
    ``98dci4-clu-[50+``. Counting fields therefore cannot separate one node from
    many, and a truncated token is not a hostname at all. ``sacct`` is asked for
    parsable output so the value is never cut short, and ``scontrol show
    hostnames`` expands the list to one node per line, which is the count that
    means what it says.

    The expansion must also be a plausible node name rather than merely a single
    line, because ``scontrol`` echoes a placeholder it did not resolve instead
    of refusing it: handed the word ``None`` it prints that word back, one line,
    exit zero. A name carrying hostlist syntax or whitespace is a token that was
    echoed unexpanded rather than parsed, and the words ``sacct`` prints for an
    absent field name no machine at all.

    The lookup is deliberately allowed to fail: a job still running, purged from
    ``sacct``, or spanning more than one node resolves to nothing usable, and a
    guess here is a key silently asserting a machine no row recorded. Refusing
    is the only safe answer, because the caller can name *host* explicitly or
    leave the row under the unknown-host marker. An unavailable ``sacct`` or
    ``scontrol`` refuses the same way, so a caller catching ``ValueError`` for
    an unresolvable host never meets an ``OSError`` instead.
    """
    job_id = receipts_job_id(path)
    if job_id is None:
        raise ValueError(
            f"{path} does not name a job id, so the host it was written on "
            "cannot be resolved from its name"
        )
    try:
        completed = subprocess.run(
            ["sacct", "-j", job_id, "-X", "-n", "-P", "-o", "NodeList"],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise ValueError(
            f"could not resolve the host of {path}: sacct is unavailable"
        ) from error
    hostlists = [line for line in completed.stdout.splitlines() if line.strip()]
    if completed.returncode != 0 or len(hostlists) != 1:
        raise ValueError(
            f"job {job_id} ({path}) did not resolve to one node list: "
            f"{', '.join(hostlists) or completed.stderr.strip() or 'no node reported'}"
        )
    try:
        expanded = subprocess.run(
            ["scontrol", "show", "hostnames", hostlists[0].strip()],
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError as error:
        raise ValueError(
            f"could not resolve the host of {path}: scontrol is unavailable"
        ) from error
    nodes = [line.strip() for line in expanded.stdout.splitlines() if line.strip()]
    if (
        expanded.returncode != 0
        or len(nodes) != 1
        or nodes[0].lower() in _UNRESOLVED_NODE_NAMES
        or _NODE_NAME.match(nodes[0]) is None
    ):
        raise ValueError(
            f"job {job_id} ({path}) did not resolve to one node: "
            f"{', '.join(nodes) or expanded.stderr.strip() or 'no node reported'}"
        )
    return nodes[0]


def local_boot_id() -> str | None:
    """The boot identity of the machine this process is on, or ``None``.

    Read through the producer's own reader, so a boot identifier means one thing
    in the record and in whatever consumes it. ``None`` covers a machine without
    one to read, which is a state a caller keys around rather than raises on.
    """
    try:
        return read_host().boot_id
    except (OSError, ValueError):
        return None


def _kind(name: str) -> str:
    """``counter`` for a cumulative total, ``interval`` for everything else."""
    if name in CUMULATIVE_MEASUREMENTS or name.endswith("_total"):
        return "counter"
    return "interval"


def measure_row(row: Mapping[str, Any]) -> dict[str, float]:
    """Every numeric leaf of one record, keyed by its dotted path.

    Nested sections keep their names (``engine.generation_tokens``,
    ``cards.0.utilisation``), so a quantity is addressable without the index
    knowing any producer's schema. Strings, booleans and nulls are not
    measurements and are left out rather than coerced -- a null recorded as a
    zero is the defect this whole spine exists to repair.
    """
    measurements: dict[str, float] = {}
    _walk("", row, measurements)
    return measurements


def _walk(prefix: str, value: Any, out: dict[str, float]) -> None:
    if isinstance(value, bool) or value is None:
        return
    if isinstance(value, int | float):
        out[prefix] = float(value)
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            _walk(f"{prefix}.{key}" if prefix else str(key), item, out)
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _walk(f"{prefix}.{index}", item, out)


def _parse_timestamp(value: Any) -> float | None:
    """Epoch seconds from a record's ISO timestamp, or ``None`` if unusable."""
    if not isinstance(value, str) or not value:
        return None
    text = value[:-1] + "+00:00" if value.endswith("Z") else value
    try:
        parsed = _dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_dt.UTC)
    return parsed.timestamp()


_ROLL_SUFFIX = re.compile(r"\.jsonl(?:\.\d+(?:\.gz)?)?\Z")

_COMPRESSED_ROLL = ".gz"


def discover(directory: str | Path, pattern: str | None = None) -> list[Path]:
    """Record files under *directory*, in a stable order.

    Sorted so that two ingests of the same directory agree, which is what lets
    a rebuild be compared against the index it replaces.

    The default rule reaches a rolled file as well as the live one. A roll
    renames the live file to a name carrying the roll suffix -- ``serve.jsonl``
    becomes ``serve.jsonl.1`` -- and keeps writing to the renamed bytes until
    its writer notices, so a rule that matches only a trailing ``.jsonl`` drops
    the tail that landed after the roll. It reaches the roll suffixes and
    nothing else: a name that merely contains ``.jsonl`` is not a record, and
    selecting one either ends the pass on a parse failure or counts a file's
    bytes as nothing.

    A compressed roll is selected so that it is refused by name at ingest
    rather than skipped in silence, and a caller that has deliberately discarded
    the plain bytes of a roll learns at the ingest that it has to be handled.

    *pattern* is an explicit glob for a caller whose records sit under names
    this rule would not select. Prefer the default, because a glob is widened by
    whoever writes it and a widened one selects files that are not records.
    """
    base = Path(directory)
    if pattern is not None:
        return sorted(base.glob(pattern))
    try:
        entries = list(base.iterdir())
    except OSError:
        return []
    return sorted(
        entry
        for entry in entries
        if entry.is_file() and _ROLL_SUFFIX.search(entry.name)
    )


def counter_run_continues(
    previous: tuple[tuple[Any, ...], Mapping[str, float]] | None,
    current: tuple[tuple[Any, ...], Mapping[str, float]],
) -> bool:
    """Whether a counter reading continues the run its predecessor was in.

    One predicate defines a run for both the compactor and the query, so the
    two cannot drift apart and discard an endpoint again. A run is one serving
    job on one host -- *current*'s key -- whose cumulative counters never fall.
    So a reading continues it only while its key names the same run and no
    counter it carries is below the value the previous reading gave for the same
    counter; a key that moves, or a counter that resets without the key
    announcing it, opens a new run. The first reading of a sequence opens one,
    since it has no predecessor to continue.

    *current*'s key is ``(host, boot, job)``, and the two ends are not
    equivalent. The host and the job name the running process, so either moving
    is a different run. The boot announces a reboot the counters alone cannot
    show, but a boot the record did not carry -- the empty marker a raw row is
    stored under -- announces nothing: it must continue the run of the same host
    and job rather than open one, or a read that sees a job's raw rows beside
    its compacted tiers, which carry a boot the raw rows do not, would split the
    run at every alternation and count each tier row's stride again. Only two
    keys that both declare a boot, and declare them differently, end the run.

    Each argument pairs a run key with the counter values the reading carries,
    keyed by a name that is stable within the sequence so values are compared
    like for like. A counter present in one reading and absent from the other is
    not compared rather than read as a fall to zero.
    """
    if previous is None or not _same_run(previous[0], current[0]):
        return False
    before = previous[1]
    for name, value in current[1].items():
        prior = before.get(name)
        if prior is not None and value < prior:
            return False
    return True


def _same_run(previous_key: tuple[Any, ...], current_key: tuple[Any, ...]) -> bool:
    """Whether two run keys name one uninterrupted run of one job.

    A key is ``(host, boot, job)``. The host and the job must agree, because a
    reading from another machine or another serving process is a different run
    whatever its boot says. The boot must agree too, but only where both keys
    declare one: an unknown boot -- the empty marker a row is stored under when
    its record named no boot -- is compatible with any boot, because it carries
    no fact that could disagree. Two declared boots that differ do end the run.
    """
    if previous_key[0] != current_key[0] or previous_key[2] != current_key[2]:
        return False
    before_boot = previous_key[1]
    current_boot = current_key[1]
    if not before_boot or not current_boot:
        return True
    return before_boot == current_boot


def _counter_runs(
    rows: Iterable[Any]) -> list[
    tuple[tuple[Any, ...], list[tuple[float, float, float | None]]]
]:
    """Partition counter readings into contiguous runs, each in time order.

    Each reading becomes ``(ts_epoch, closing, opening)``, where *opening* is
    the value a compacted row declares for the start of its own window and is
    ``None`` for a raw reading. A run is one
    serving process on one host over one boot, and it ends where the key moves
    or where the counter falls -- the latter being a restart the key did not
    announce. Both are decided by :func:`counter_run_continues`, the one
    predicate the compactor also splits its strides on. Readings within a run
    are therefore non-decreasing, so a run differences to a non-negative figure
    and a window's total is the sum of its runs rather than the difference of
    its two outermost readings.

    The readings are grouped by key before they are walked. Two hosts that
    report over the same hours interleave in time order, and a walk in that
    order opens a new run at every alternation: each fragment's first reading
    becomes its base, so the advance between one fragment's last reading and
    the next fragment's first is dropped, and a fragment holding a single
    reading contributes nothing at all. Grouping leaves each run's readings
    contiguous, and a run's fragments telescope into its own difference.

    Each run carries the key it was walked under, so a caller can tell two
    fragments of one serving job apart from two different jobs.

    One job's fragments are then joined where one hands over to the next: the
    later fragment starts after the earlier one's last reading and continues
    the same counter from there. A recorder that moves writes one engine's
    continued counter under a second host, and read as two runs the hand-over
    drops the advance between the two readings -- which, across a sampling
    gap, is the whole of what the engine served in the gap and leaves it
    credited to no window at all. Fragments that overlap in time are left
    apart, because two counters reporting simultaneously are two readings and
    not one hand-over.
    """
    runs: list[tuple[tuple[Any, ...], list[tuple[float, float, float | None]]]] = []
    previous: tuple[tuple[Any, ...], Mapping[str, float]] | None = None
    grouped = sorted(
        rows,
        key=lambda row: (
            row["host"],
            row["boot_id"],
            row["job_id"],
            float(row["ts"]),
        ),
    )
    for row in grouped:
        key = (row["host"], row["boot_id"], row["job_id"])
        value = float(row["value"])
        current = (key, {"value": value})
        if not counter_run_continues(previous, current):
            runs.append((key, []))
        raw_open = row["open_value"]
        opening = (
            float(raw_open)
            if isinstance(raw_open, (int, float)) and not isinstance(raw_open, bool)
            else None
        )
        runs[-1][1].append((float(row["ts"]), value, opening))
        previous = current
    by_job: dict[Any, list[tuple[tuple[Any, ...], list[tuple[float, float, float | None]]]]] = {}
    for key, readings in runs:
        by_job.setdefault(key[2], []).append((key, readings))
    joined: list[tuple[tuple[Any, ...], list[tuple[float, float, float | None]]]] = []
    for fragments in by_job.values():
        fragments.sort(key=lambda fragment: fragment[1][0][0])
        key, readings = fragments[0]
        for next_key, next_readings in fragments[1:]:
            last = readings[-1]
            first = next_readings[0]
            if last[0] <= first[0] and last[1] <= first[1]:
                readings = readings + next_readings
            else:
                joined.append((key, readings))
                key, readings = next_key, next_readings
        joined.append((key, readings))
    return joined


def _run_opening(
    run: list[tuple[float, float, float | None]], start: float, end: float
) -> tuple[float, float, float | None] | None:
    """A run's endpoint at or before the window, or its first inside it.

    The opening reading is the last at or before ``start`` so a difference
    counts the traffic served from that reading onward, and a window whose own
    first sample already carries the counter needs no earlier row. The entry
    carries the opening a compacted row declares as well as its closing, so the
    caller can tell a first-in-window compacted row -- which spans its own
    window and so has two endpoints -- from a lone raw reading.
    """
    opening: tuple[float, float, float | None] | None = None
    for entry in run:
        if entry[0] <= start:
            opening = entry
        else:
            break
    if opening is not None:
        return opening
    for entry in run:
        if start <= entry[0] < end:
            return entry
    return None


def _run_closing(
    run: list[tuple[float, float, float | None]], end: float
) -> tuple[float, float, float | None] | None:
    """A run's latest reading strictly before the window's end."""
    closing: tuple[float, float, float | None] | None = None
    for entry in run:
        if entry[0] < end:
            closing = entry
        else:
            break
    return closing


def _counted_once(
    contributions: Sequence[tuple[str, float, float, tuple[float, float]]],
) -> list[tuple[str, float, float, tuple[float, float]]]:
    """Drop a run whose counter interval another run of the same job already holds.

    The host key names the recorder that wrote a row, not the machine whose
    counter it read. A recorder that moves, or whose job a reader resolves to a
    different node for part of a sample, writes one engine's continuing counter
    under a second host; the fragment it writes then sits wholly inside the run
    the other host's readings span, in both time and counter value. Differencing
    both counts the fragment's stretch twice, which is how a day holding such a
    fragment reads above the counter's own advance. Equal intervals are the same
    readings recorded twice, so the first is kept. A run of another job, or one
    that merely overlaps, is left alone: only the same serving process's own
    interval can already have counted another fragment's.
    """
    kept: list[tuple[str, float, float, tuple[float, float]]] = []
    for position, (job, base, closing, span) in enumerate(contributions):
        nested = False
        for other_position, (other_job, other_base, other_closing, other_span) in (
            enumerate(contributions)
        ):
            if other_position == position or not job or other_job != job:
                continue
            if not (other_base <= base and closing <= other_closing):
                continue
            if not (other_span[0] <= span[0] and span[1] <= other_span[1]):
                continue
            equal = (other_base, other_closing) == (base, closing)
            if not equal or other_position < position:
                nested = True
                break
        if not nested:
            kept.append((job, base, closing, span))
    return kept


def _merge_spans(spans: Iterable[tuple[float, float]]) -> list[tuple[float, float]]:
    """*spans* as disjoint, ascending ``(start, end)`` pairs.

    Two spans over one stretch of wall clock cover that stretch once between
    them, so the union is what a covered figure counts rather than the sum:
    adding them would count the overlap twice and inflate every rate whose
    denominator it is. Spans that merely touch are one stretch, since nothing
    is uncovered across the join.
    """
    merged: list[list[float]] = []
    for begin, finish in sorted(spans):
        if merged and begin <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], finish)
        else:
            merged.append([begin, finish])
    return [(begin, finish) for begin, finish in merged]


def _union_length(spans: Iterable[tuple[float, float]]) -> float:
    """The number of seconds a set of spans covers between them."""
    return sum(finish - begin for begin, finish in _merge_spans(spans))


class TelemetryIndex:
    """A local, rebuildable query layer over one or more record files.

    *host* is the host rows that carry none are attributed to, and *boot_id*
    the boot. Neither is inferred from the machine doing the reading: a record
    whose rows name no machine is keyed under the unknown-host marker and read
    with that caveat, because a receipts file on shared storage is routinely
    written on the node that ran the serve and read somewhere else. A caller
    that knows where the rows were written passes both, and
    :func:`receipts_host` resolves the host from a receipts file's own job id
    for the caller that does not. Every sample and source row records its host,
    its boot identity where one could be established, and which of the keys it
    got, so two machines -- or two boots of one machine -- cannot take each
    other's key, and a row keyed on neither announces itself as such.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        host: str | None = None,
        boot_id: str | None = None,
        timeout: float = 5.0,
        bound_bytes: int = DEFAULT_INDEX_BOUND_BYTES,
    ) -> None:
        """Open the index for writing, waiting at most *timeout* for its lock.

        *timeout* bounds how long a write waits on another connection holding
        the file before SQLite raises its lock error, matching
        :meth:`readonly`'s parameter of the same name. *bound_bytes* is the
        size this handle keeps the index at or below on every pass that trims
        (:meth:`trim_to_bound`); the default is the stated bound, and a caller
        with a smaller disk passes its own.
        """
        self.path = Path(path)
        self.host = resolve_host(host)
        self.boot_id = UNKNOWN_BOOT_ID if boot_id is None else boot_id
        self.bound_bytes = int(bound_bytes)
        self._conn = sqlite3.connect(str(self.path), timeout=timeout)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._requires_rebuild = self._measurement_schema_requires_rebuild(self._conn)
        if not self._requires_rebuild:
            self._conn.executescript(_SCHEMA)
        self._migrate()
        self._identity_clock = time.monotonic
        self._hashes: dict[tuple[int, int], _SourceHash] = {}
        self._rollup_dirty: set[tuple[str, str, int, int]] = set()
        self._names = (
            {
                row["name"]: int(row["id"])
                for row in self._conn.execute("SELECT id, name FROM measurement_name")
            }
            if not self._requires_rebuild
            else {}
        )

    @staticmethod
    def _measurement_schema_requires_rebuild(connection: sqlite3.Connection) -> bool:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(measurement)")
        }
        return bool(columns and "name_id" not in columns)

    @classmethod
    def requires_rebuild(cls, path: str | Path) -> bool:
        """Whether an existing index has a measurement schema the writer refuses."""
        uri = Path(path).resolve().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True)) as connection:
            return cls._measurement_schema_requires_rebuild(connection)

    @classmethod
    def readonly(
        cls,
        path: str | Path,
        *,
        host: str | None = None,
        boot_id: str | None = None,
        timeout: float = 5.0,
    ) -> TelemetryIndex:
        """Open an existing index read-only, creating nothing.

        This is the reader's handle: it opens the file through a SQLite URI in
        ``mode=ro`` and never writes to the file itself. A read waits at most
        *timeout* seconds, five by default, for the writer's lock and then
        raises an error; the wait is bounded because a reader that stood behind
        a long writer's transaction without limit would be indistinguishable
        from one that had hung. It runs
        neither the schema script nor a migration and creates neither the file
        nor its parent directory -- a path with no file raises
        :class:`sqlite3.OperationalError` rather than materialising an empty
        index, because a reader that created its own store would report an
        empty record for one whose ingest has simply not run yet. Every query
        is available; only the writers (:meth:`ingest`, :meth:`rebuild`) are
        refused, and an attempt to write is refused by the handle itself.
        """
        target = Path(path)
        index = cls.__new__(cls)
        index.path = target
        index.host = resolve_host(host)
        index.boot_id = UNKNOWN_BOOT_ID if boot_id is None else boot_id
        index.bound_bytes = DEFAULT_INDEX_BOUND_BYTES
        uri = target.resolve().as_uri() + "?mode=ro"
        index._conn = sqlite3.connect(uri, uri=True, timeout=timeout)
        index._conn.row_factory = sqlite3.Row
        index._identity_clock = time.monotonic
        index._hashes = {}
        index._rollup_dirty = set()
        index._requires_rebuild = False
        index._names = {}
        return index

    def _migrate(self) -> None:
        """Add columns an index written by an earlier pass does not carry.

        A column added to the schema does not appear in a table that already
        exists, so an index built before it keeps answering without it. The
        added column is nullable and a null means the pass that wrote the row
        knew nothing about that property, which is the state the readers treat
        as unverified rather than as unchanged.
        """
        have = {row["name"] for row in self._conn.execute("PRAGMA table_info(source)")}
        if "mtime_ns" not in have:
            self._conn.execute("ALTER TABLE source ADD COLUMN mtime_ns INTEGER")
            self._conn.commit()
        for column in ("head_sha", "tail_sha"):
            if column not in have:
                self._conn.execute(f"ALTER TABLE source ADD COLUMN {column} TEXT")
                self._conn.commit()

    def _consumed_whole_and_untouched(self, path: Path, stat: os.stat_result) -> bool:
        """Skip a consumed source whose size and verified mtime still match."""
        row = self._conn.execute(
            "SELECT size, offset, mtime_ns FROM source "
            "WHERE path = ? AND inode = ? ORDER BY offset DESC LIMIT 1",
            (str(path), stat.st_ino),
        ).fetchone()
        if row is None or row["mtime_ns"] is None:
            return False
        return (
            row["offset"] == row["size"] == stat.st_size
            and row["mtime_ns"] == stat.st_mtime_ns
        )

    def close(self) -> None:
        self._conn.close()

    def rollback(self) -> None:
        """Discard the open transaction, leaving every committed batch in place.

        A pass that raises already rolls back the batch in flight as it unwinds,
        but a lock error can surface from a statement outside that guard -- the
        resume and tier lookups a pass makes before it opens a source's lines --
        so a caller that means to tick again after a locked index leaves the
        handle with no transaction open rather than one carried into the next
        pass. Committed batches are untouched, so the rollback loses only what
        the failed tick had not yet committed.
        """
        self._conn.rollback()

    def forget(self, paths: Iterable[str | Path]) -> int:
        """Drop every stored source and sample for *paths* and return the count.

        A source that no longer exists on disk -- a raw receipt a retirement
        has deleted -- has no rows to serve. Its samples go with its source row,
        keyed by the host and inode the source row carries, which is the key the
        sample table keys on.
        """
        removed = 0
        for path in paths:
            rows = self._conn.execute(
                "SELECT host, boot_id, path, inode FROM source WHERE path = ?",
                (str(path),),
            ).fetchall()
            with self._conn:
                for row in rows:
                    self._delete_source_rows(row)
                    removed += 1
        return removed

    def _delete_source_rows(self, row: sqlite3.Row) -> None:
        """Delete a source and its samples across every path it held after a roll.

        Samples keep the path they had when inserted, while the renamed segment
        gets another source row. Host, boot and inode are the stored sample key
        shared by both paths, so deleting by the source's current path would
        leave its earlier samples and source alias behind.
        """
        identity = (row["host"], row["boot_id"], row["inode"])
        self._conn.execute(
            "DELETE FROM sample WHERE host = ? AND boot_id = ? AND inode = ?",
            identity,
        )
        self._conn.execute(
            "DELETE FROM hourly_rollup WHERE host = ? AND boot_id = ? AND inode = ?",
            identity,
        )
        self._conn.execute(
            "DELETE FROM durable_rollup WHERE host = ? AND boot_id = ? AND inode = ?",
            identity,
        )
        self._conn.execute(
            "DELETE FROM source WHERE host = ? AND boot_id = ? AND inode = ?",
            identity,
        )
        for key in tuple(self._hashes):
            if key[1] == row["inode"]:
                self._hashes.pop(key)

    def vacuum(self) -> None:
        """Return the index file's free pages to the filesystem.

        SQLite frees the pages a deletion leaves but does not shrink the file,
        so a retirement that drops a retired source's rows leaves the bytes on
        disk until they are reclaimed here. The bound is applied at the same
        moment (:meth:`trim_to_bound`), because a retirement is not the only
        way the index grows: the oldest history is shed whenever the file
        outgrows its bound. ``VACUUM`` rewrites the database, so
        it is run outside a tick -- after the write that freed the pages, not
        between the statements of one.
        """
        report = self.trim_to_bound()
        if report.samples_removed == 0 and report.rollups_removed == 0:
            self._reclaim()

    def index_bytes(self) -> int:
        """Bytes the index occupies on disk: its file and its write-ahead log.

        The log is counted because a ``VACUUM`` in WAL mode writes the rewritten
        database through it, so a figure that read only the database file could
        report its bound met while the same bytes sat beside it, on the disk the
        bound exists to protect.
        """
        total = 0
        for suffix in ("", "-wal"):
            try:
                total += self.path.with_name(self.path.name + suffix).stat().st_size
            except FileNotFoundError:
                continue
        return total

    def trim_to_bound(self, limit_bytes: int | None = None) -> TrimReport:
        """Shed the oldest history until the index fits under *limit_bytes*.

        The index is a derived store, so shedding its oldest samples loses
        nothing that cannot be rebuilt. A source row keeps the offset it has
        consumed, so a later pass reads only what was appended rather than
        re-reading what was shed, and a period the index no longer holds is
        still answered from the snapshots under home.

        History is cut at whole-hour boundaries, and the boundary hour is
        dropped with the hours before it, because the hourly rollups are keyed
        by hour: deleting a fraction of an hour's samples while its rollup still
        described the whole hour would make the two disagree about that hour.
        The most recent :data:`RETAINED_INDEX_SECONDS` are never trimmed,
        measured from the newest sample the index holds. When that span alone
        exceeds the bound the pass removes nothing further and reports the size
        it reached, because those samples are exactly the figures the monitor is
        about to read.

        The hourly summaries of the hours being shed are moved to
        :class:`durable_rollup` rather than deleted with their samples, because
        a period whose samples are gone -- the week and month rows once the
        bound has trimmed to a day -- is still answered from those summaries.
        The move is a copy-then-delete, not a recomputation, so a period reads
        the same endpoints before and after the trim. Only when every sample is
        already shed and the index is still over its bound does the oldest
        durable summary, beyond the longest period a ledger reports, give way
        too.

        Each round estimates the pages it must free, deletes, then reclaims --
        ``VACUUM`` rewrites the file and a WAL checkpoint truncates the log
        beside it -- and measures the disk again. The estimate is derived from
        the pages the store holds, so it can fall short; the round cap bounds
        the work one call can cost.
        """
        limit = self.bound_bytes if limit_bytes is None else int(limit_bytes)
        before = self.index_bytes()
        samples_removed = 0
        rollups_removed = 0
        retained_from: float | None = None
        for _ in range(TRIM_ROUNDS):
            if self.index_bytes() <= limit:
                break
            cutoff = self._trim_cutoff(limit)
            if cutoff is None:
                break
            with self._conn:
                samples_removed += max(
                    0,
                    self._conn.execute(
                        "DELETE FROM sample WHERE ts_epoch IS NULL OR ts_epoch < ?",
                        (cutoff,),
                    ).rowcount,
                )
                # Copy the summaries out of the way before the delete takes
                # them: an hour's samples and its summary are shed together, so
                # the summary is what keeps that hour answerable afterwards.
                self._conn.execute(
                    "INSERT OR REPLACE INTO durable_rollup "
                    "(host, boot_id, inode, name_id, hour, gauge_integral, "
                    "coverage_seconds, segments) "
                    "SELECT host, boot_id, inode, name_id, hour, gauge_integral, "
                    "coverage_seconds, segments FROM hourly_rollup WHERE hour < ?",
                    (int(cutoff // 3600),),
                )
                rollups_removed += max(
                    0,
                    self._conn.execute(
                        "DELETE FROM hourly_rollup WHERE hour < ?",
                        (int(cutoff // 3600),),
                    ).rowcount,
                )
            if cutoff > 0:
                retained_from = cutoff
            self._reclaim()
        self._trim_durable(limit)
        return TrimReport(
            before_bytes=before,
            after_bytes=self.index_bytes(),
            limit_bytes=limit,
            samples_removed=samples_removed,
            rollups_removed=rollups_removed,
            retained_from=retained_from,
        )

    def _trim_cutoff(self, limit: int) -> float | None:
        """The epoch the oldest history is cut at to bring *limit* within reach.

        Whole hours are walked from the oldest, accumulating the samples in
        each, until they account for the bytes the estimated excess needs. A
        sample with no timestamp is always shed by a trim, because it belongs to
        no period a reader can ask for; a store holding only such samples cuts
        at zero.
        """
        newest = self._conn.execute("SELECT MAX(ts_epoch) FROM sample").fetchone()[0]
        unplaced = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM sample WHERE ts_epoch IS NULL"
            ).fetchone()[0]
        )
        hours = self._conn.execute(
            "SELECT CAST(ts_epoch / 3600 AS INTEGER) AS hour, COUNT(*) AS n "
            "FROM sample WHERE ts_epoch IS NOT NULL "
            "GROUP BY hour ORDER BY hour"
        ).fetchall()
        if newest is None and unplaced == 0:
            return None
        horizon = (
            float("-inf") if newest is None else float(newest) - RETAINED_INDEX_SECONDS
        )
        eligible = [row for row in hours if (int(row["hour"]) + 1) * 3600.0 <= horizon]
        if not eligible:
            return 0.0 if unplaced else None
        page_size = int(self._conn.execute("PRAGMA page_size").fetchone()[0])
        pages = int(self._conn.execute("PRAGMA page_count").fetchone()[0])
        free = int(self._conn.execute("PRAGMA freelist_count").fetchone()[0])
        content = max(0, pages - free) * page_size
        total_rows = unplaced + sum(int(row["n"]) for row in hours)
        excess = max(1, self.index_bytes() - limit)
        # A summary outlives the samples it describes, so its bytes are not
        # freed by a sample delete; counting them in the per-sample figure
        # overstates what a delete reclaims and leaves the pass short.
        summaries = int(
            self._conn.execute(
                "SELECT COALESCE(SUM(LENGTH(segments)), 0) FROM hourly_rollup"
            ).fetchone()[0]
        ) + int(
            self._conn.execute(
                "SELECT COALESCE(SUM(LENGTH(segments)), 0) FROM durable_rollup"
            ).fetchone()[0]
        )
        per_row = max(0, content - summaries) / total_rows if total_rows else 0.0
        needed = math.ceil(excess / per_row * 1.05) if per_row else excess
        accumulated = unplaced
        cutoff = 0.0
        for row in eligible:
            accumulated += int(row["n"])
            cutoff = (int(row["hour"]) + 1) * 3600.0
            if accumulated >= needed:
                break
        return cutoff

    def _trim_durable(self, limit: int) -> None:
        """Shed durable summaries older than the longest period a ledger reads.

        The durable rollups are tiny beside the samples they replace, so a
        bound that only has to hold a day of samples never reaches this pass.
        It exists for the bound that holds nothing else: the newest month is
        kept answerable and everything older gives way, so the store returns
        within its bound instead of refusing to.
        """
        for _ in range(TRIM_ROUNDS):
            if self.index_bytes() <= limit:
                return
            newest = self._conn.execute(
                "SELECT MAX(hour) FROM durable_rollup"
            ).fetchone()[0]
            if newest is None:
                return
            oldest_kept = int(newest) - int(LEDGER_SPAN_HOURS)
            with self._conn:
                removed = self._conn.execute(
                    "DELETE FROM durable_rollup WHERE hour < ?", (oldest_kept,)
                ).rowcount
            if not removed:
                return
            self._reclaim()

    def _reclaim(self) -> None:
        """Rewrite the file and truncate its log so freed pages leave the disk."""
        self._conn.commit()
        self._conn.execute("VACUUM")
        mode = self._conn.execute("PRAGMA journal_mode").fetchone()[0]
        if str(mode).lower() == "wal":
            self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def __enter__(self) -> TelemetryIndex:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ── ingest ───────────────────────────────────────────────────────

    def ingest(
        self,
        sources: Iterable[str | Path],
        *,
        batch_rows: int = DEFAULT_BATCH_ROWS,
    ) -> IngestReport:
        """Consume every byte appended to *sources* since the record last moved.

        *sources* is offered whole -- every file the caller discovered, changed
        or not -- because a serve job's files overlap: its raw receipts file and
        its minute and hour compactions carry the same window at three
        resolutions. Only the finest tier offered for a job is read
        (:func:`one_tier_per_job`), so a window covered by both a raw file and
        its compaction is counted once. A raw file with no record line is not a
        tier the job offers, so the selection falls through to the next one that
        holds rows. Samples an earlier pass stored from a job's now-deselected
        tier are removed only after the selected tier has been read, so a read
        that raises on the selected file leaves the job's previously held
        samples in place. A source already consumed to its end whose length and
        modification time have not moved is left unopened, so the directory
        can be offered whole without reading settled sources again.

        A source is read from its recorded offset; a file whose consumed region
        no longer carries the bytes this index read there was rebuilt in place,
        so its samples are dropped before it is re-read from zero. Consumption
        stops at the last complete line, so a line still being written is left
        for the next pass rather than parsed half-founded.

        A compressed roll is refused by name rather than read as text: handed to
        the parser it is one long malformed line at best, and it is reported
        with the bytes it holds only where the caller handles it deliberately.

        Lines are committed in batches of *batch_rows*, and each commit advances
        the source row to the end of the batch's last line together with the
        digest of every byte consumed to that line. A pass interrupted at any
        point therefore restarts at the last committed batch's end and re-reads
        no row it already committed; a batch that was not committed leaves no
        trace, because its transaction is rolled back when the pass raises.
        """
        offered = [Path(source) for source in sources]
        if self._requires_rebuild:
            raise ValueError("the measurement dictionary requires an index rebuild")
        # A tier file the recorder has created but not yet written a row to is
        # not a tier the job offers: selecting it would pin the job to a file
        # with no samples, and its window would read as uncovered while the
        # coarser file that holds them went unread. This holds for every tier,
        # not only raw -- a compaction can be empty too -- so dropping it here
        # lets the selection fall through to the finest tier carrying rows.
        offering = [path for path in offered if not self._tier_has_no_row(path)]
        selected, chosen = one_tier_per_job(offering)
        # A second file over a window one job's record already holds is the
        # same receipts counted twice. It is left unread and any samples this
        # index already stored from it are dropped, so a record rolled twice
        # counts as the one series it is.
        repeats = repeated_spans(selected, self._recorded_windows(selected))
        if repeats:
            selected = [path for path in selected if path not in repeats]
            self._drop_repeated_sources(repeats)
        scanned = inserted = duplicate = malformed = read = 0
        for path in selected:
            try:
                stat = path.stat()
            except OSError:
                continue
            if not path.is_file():
                continue
            if path.name.endswith(_COMPRESSED_ROLL):
                raise ValueError(
                    f"{path} is a compressed roll and this index reads record "
                    "text: decompress it, or give the ingest only the files it "
                    "can read"
                )
            # A finished serve's file never changes again, so re-reading it to
            # prove that costs the whole record on every pass and learns nothing.
            if self._consumed_whole_and_untouched(path, stat):
                continue
            scanned += 1
            lines, tail, identity, source_host, source_boot = self._resume(path, stat)
            added = 0
            since_commit = 0
            wrote_source = False
            pending_head = bytearray()
            pending_tail = bytearray()
            carried: str | None = None
            # The boot the file's consumed region was keyed by, if the previous
            # pass established one: a row that names no boot of its own belongs
            # to the boot that was writing this file, not to this reader's.
            carried_boot: str | None = source_boot
            file_host = resolve_host(source_host)
            file_boot, file_scope = resolve_boot_id(source_boot or self.boot_id)
            file_kind = key_scope(file_host, file_scope)
            try:
                for offset, raw in lines:
                    read += len(raw)
                    parsed = self._parse(raw, path, offset)
                    if parsed is None:
                        malformed += 1
                    else:
                        if carried is None:
                            # One file is written by one recorder on one machine,
                            # so the first row naming its host names it for all.
                            carried = row_host(parsed)
                        own_boot = row_boot_id(parsed)
                        if own_boot is not None:
                            # Resolved per row, unlike the host: a reboot inside
                            # one file leaves the hostname alone and changes only
                            # this.
                            carried_boot = own_boot
                        file_host = resolve_host(carried or source_host)
                        file_boot, file_scope = resolve_boot_id(
                            carried_boot if carried_boot is not None else self.boot_id
                        )
                        file_kind = key_scope(file_host, file_scope)
                        if self._insert(
                            path,
                            stat.st_ino,
                            file_host,
                            file_boot,
                            file_kind,
                            offset,
                            parsed,
                        ):
                            inserted += 1
                            added += 1
                        else:
                            duplicate += 1
                    identity.digest.update(raw)
                    if len(identity.head) + len(pending_head) < IDENTITY_PROBE_BYTES:
                        needed = (
                            IDENTITY_PROBE_BYTES
                            - len(identity.head)
                            - len(pending_head)
                        )
                        pending_head.extend(raw[:needed])
                    pending_tail.extend(raw)
                    if len(pending_tail) > IDENTITY_PROBE_BYTES:
                        del pending_tail[:-IDENTITY_PROBE_BYTES]
                    since_commit += 1
                    if since_commit >= batch_rows:
                        identity.head = (identity.head + pending_head)[
                            :IDENTITY_PROBE_BYTES
                        ]
                        identity.tail = (identity.tail + pending_tail)[
                            -IDENTITY_PROBE_BYTES:
                        ]
                        self._record_source(
                            path,
                            stat,
                            file_host,
                            file_boot,
                            file_kind,
                            offset + len(raw),
                            added,
                            identity,
                        )
                        pending_head.clear()
                        pending_tail.clear()
                        added = 0
                        since_commit = 0
                        wrote_source = True
                # A trailing partial batch, or a file with no line to commit,
                # still records where the pass stopped, so the next one resumes
                # rather than re-reading.
                if since_commit or not wrote_source:
                    identity.head = (identity.head + pending_head)[
                        :IDENTITY_PROBE_BYTES
                    ]
                    identity.tail = (identity.tail + pending_tail)[
                        -IDENTITY_PROBE_BYTES:
                    ]
                    self._record_source(
                        path,
                        stat,
                        file_host,
                        file_boot,
                        file_kind,
                        tail,
                        added,
                        identity,
                    )
            except BaseException:
                # An uncommitted batch leaves no half-written state: its samples,
                # and any source row not yet committed, go back to the last
                # committed batch, which is where the next pass resumes.
                self._conn.rollback()
                raise
        # The deselected tier is dropped only once the selected tier has been
        # read. A read that raises -- a corrupt selected file, say -- then
        # leaves the job's previously held samples in place rather than
        # stripping them for a replacement that never arrived.
        self._drop_deselected_tiers(chosen)
        # The index is a bounded store: a pass that grew it past the bound
        # sheds its oldest history here, so no cadence of appends can grow it
        # without limit between retirement passes.
        self.trim_to_bound()
        return IngestReport(
            files_scanned=scanned,
            rows_inserted=inserted,
            rows_duplicate=duplicate,
            malformed=malformed,
            bytes_read=read,
        )

    def _record_source(
        self,
        path: Path,
        stat: os.stat_result,
        host: str,
        boot_id: str,
        key_kind: str,
        offset: int,
        added: int,
        identity: _SourceHash,
    ) -> None:
        """Commit one batch with the source row describing how far it read.

        *offset* is the byte after the batch's last complete line. The samples,
        source row and commit are one transaction, so an interrupted pass
        resumes at exactly the last committed batch. The source row retains
        the previous mtime until the whole consumed prefix has been verified.
        """
        with self._conn:
            self._refresh_rollups()
            self._conn.execute(
                "INSERT INTO source "
                "(host, boot_id, key_kind, path, inode, size, offset, rows, "
                " prefix_sha, head_sha, tail_sha, mtime_ns) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT (host, boot_id, path, inode) DO UPDATE SET "
                "  size = excluded.size, offset = excluded.offset, "
                "  rows = source.rows + excluded.rows, "
                "  mtime_ns = excluded.mtime_ns, "
                "  prefix_sha = excluded.prefix_sha, "
                "  head_sha = excluded.head_sha, tail_sha = excluded.tail_sha",
                (
                    host,
                    boot_id,
                    key_kind,
                    str(path),
                    stat.st_ino,
                    stat.st_size,
                    offset,
                    added,
                    identity.digest.hexdigest(),
                    hashlib.sha256(identity.head).hexdigest(),
                    hashlib.sha256(identity.tail).hexdigest(),
                    identity.verified_mtime_ns,
                ),
            )
        identity.offset = offset
        self._hashes[(stat.st_dev, stat.st_ino)] = identity.copy()

    def _tier_has_no_row(self, path: Path) -> bool:
        """Whether *path* is a job's receipts tier file that carries no record line.

        A recorder creates a job's raw file and writes its first row a moment
        later, and a compaction can leave an empty file behind, so a tier file
        of zero bytes or only blank lines offers the job nothing to read. A
        tier file whose every line fails to parse as a record offers it nothing
        either, because the recorder writes one JSON object per line and a line
        that is not one carries no sample. This holds for any tier, raw as much
        as minute or hour: selecting such a file as the job's finest tier would
        leave its window uncovered while a coarser file held its samples, so
        the caller drops it and the selection falls through.

        Any source row for this path and inode means an earlier pass already
        offered the file, so this selection check does not reopen it to prove
        that here. A file holding at least one parseable
        record is offered, and a later unreadable line in it is refused in
        place by the read rather than hidden by the fall-through.
        """
        info = receipts_tier(path)
        if info is None:
            return False
        try:
            stat = path.stat()
        except OSError:
            return False
        if not path.is_file():
            return False
        if self._conn.execute(
            "SELECT 1 FROM source WHERE path = ? AND inode = ? LIMIT 1",
            (str(path), stat.st_ino),
        ).fetchone():
            return False
        return not _holds_a_record_line(path)

    def _drop_deselected_tiers(self, chosen: Mapping[str, str]) -> None:
        """Drop samples held from a tier a job no longer selects.

        A job's selected tier can move between passes: its raw file is deleted
        and the minute tier is the finest left, or a compaction first appears
        beside it. The samples of the tier left behind carry the same counters
        as the selected tier's, so leaving them in place would count the window
        once per tier -- the overlap the selection exists to remove. Every
        stored source whose job is in *chosen* at a different tier is dropped,
        with its samples, in the pass that selected the new tier.

        Only jobs whose selection this pass computed are touched. A job the
        caller did not offer has no new choice, so nothing it holds is judged
        against a tier nobody selected, and a source whose name carries no job
        takes no tier and is never dropped.
        """
        rows = self._conn.execute(
            "SELECT host, boot_id, path, inode FROM source"
        ).fetchall()
        with self._conn:
            for row in rows:
                info = receipts_tier(row["path"])
                if info is None:
                    continue
                job, tier = info
                selected = chosen.get(job)
                if selected is None or tier == selected:
                    continue
                self._delete_source_rows(row)

    def _recorded_windows(
        self, paths: Iterable[Path]
    ) -> dict[Path, tuple[float, float]]:
        """Each already-read source's window, from the samples it contributed.

        A source this index has read keeps its first and last instant in its
        own samples, so the window a repeat is judged against costs a grouped
        read rather than reopening a settled file. A file the index has not
        read reports no window and the caller probes it instead; that is a file
        this pass will open anyway.
        """
        windows: dict[Path, tuple[float, float]] = {}
        for path in paths:
            row = self._conn.execute(
                "SELECT host, boot_id, inode FROM source WHERE path = ?",
                (str(path),),
            ).fetchone()
            if row is None:
                continue
            span = self._conn.execute(
                "SELECT MIN(ts_epoch), MAX(ts_epoch) FROM sample "
                "WHERE host = ? AND boot_id = ? AND inode = ?",
                (row["host"], row["boot_id"], row["inode"]),
            ).fetchone()
            if span is None or span[0] is None:
                continue
            windows[path] = (float(span[0]), float(span[1]))
        return windows

    def _drop_repeated_sources(self, repeats: Mapping[Path, Path]) -> None:
        """Drop the samples a job's repeated window left in this index.

        A second file over a window another file of the same job holds carries
        no reading the index does not already have, and keeping its samples is
        what made the window count twice. The dropped file is named by the pass
        that found the repeat, so a pass that read a file before its covering
        sibling appeared still ends with one series. A path the index never
        read holds no source row and nothing is removed for it.
        """
        with self._conn:
            for path in repeats:
                rows = self._conn.execute(
                    "SELECT host, boot_id, path, inode FROM source WHERE path = ?",
                    (str(path),),
                ).fetchall()
                if not rows:
                    # A roll renamed the inode after this file was last read:
                    # its source row is the renamed sibling's, matched by the
                    # same inode, so nothing is removable here without also
                    # removing the file that holds the window.
                    continue
                for row in rows:
                    self._delete_source_rows(row)

    def _resumed_row(self, path: Path, inode: int) -> sqlite3.Row | None:
        """The source row this file resumes from, or ``None`` if it has none.

        The file's own path is tried first and the inode alone second, because
        two filesystems number their inodes independently: an inode alone can
        name one file here and a different file on another host, so matching it
        without the path would resume this file from a stranger's offset. A roll
        has no row under its new name, which is what the second lookup is for: it
        finds the row the old name holds, and the bytes keep their offset while
        the name is gone.

        The two lookups are not interchangeable and the caller does not treat
        them so: only a match on the path says *this file* has been consumed
        before, and only that match can conclude the file was rewritten in place.
        A row found by the inode alone that does not describe these bytes belongs
        to another file sharing the number, and reading it as a rewrite would
        discard that other file's samples for content they never held.

        The boot is not part of these lookups even though it is part of the
        source key. This is the one place the boot cannot be known before the
        file is read, and a lookup that required it would miss a record written
        under a different boot -- or read on another machine -- and re-read the
        whole file as new. The highest offset for the file is taken instead,
        which is the resume point whichever boot wrote last.
        """
        row = self._conn.execute(
            "SELECT host, boot_id, path, offset, prefix_sha, head_sha, tail_sha, "
            "mtime_ns FROM source "
            "WHERE inode = ? AND path = ? ORDER BY offset DESC LIMIT 1",
            (inode, str(path)),
        ).fetchone()
        if row is not None:
            return row
        return self._conn.execute(
            "SELECT host, boot_id, path, offset, prefix_sha, head_sha, tail_sha, "
            "mtime_ns FROM source "
            "WHERE inode = ? ORDER BY offset DESC LIMIT 1",
            (inode,),
        ).fetchone()

    def _resume(
        self, path: Path, stat: os.stat_result
    ) -> tuple[Iterator[tuple[int, bytes]], int, _SourceHash, str, str | None]:
        """Lines to consume, the offset they carry to, a digest, host, boot.

        The hash is seeded once from the consumed region, then advanced only
        with complete lines. A committed copy remains available on later ticks.

        The host returned is the one the file's already-consumed region was
        attributed to, which is the host its samples must be dropped under if
        the region turns out to have been rewritten -- the previous pass's rows
        carry exactly that host, so attributing the drop to any other would
        leave them behind or take another machine's. The boot returned is the
        one that region was keyed by, which is where a row naming no boot of its
        own is attributed; ``None`` means the file is new here, so this index's
        own *boot_id* applies -- the caller's, or the unknown-boot marker when
        none was given.
        """
        row = self._resumed_row(path, stat.st_ino)
        host = self.host if row is None else row["host"]
        boot = None if row is None else row["boot_id"]
        start = 0
        key = (stat.st_dev, stat.st_ino)
        identity = _SourceHash(
            0, hashlib.sha256(), b"", b"", self._identity_clock(), stat.st_mtime_ns
        )
        if row is not None and row["offset"]:
            if self._was_rewritten(path, stat, row):
                self._hashes.pop(key, None)
                if row["path"] == str(path):
                    # Rewritten in place: the bytes this index already consumed
                    # no longer describe anything, so every sample from this
                    # inode goes with them before the new content is read.
                    with self._conn:
                        self._conn.execute(
                            "DELETE FROM sample WHERE host = ? AND inode = ?",
                            (host, stat.st_ino),
                        )
                # Otherwise this row was found by the inode alone and does not
                # describe these bytes: it belongs to another file that happens
                # to share the number, so this file is new here. It is read from
                # zero, and the stranger's samples are left where they are --
                # discarding them would destroy content this file never held.
            else:
                start = row["offset"]
                identity = self._hashes[key].copy()
        if start >= stat.st_size:
            return iter(()), start, identity, host, boot
        with path.open("rb") as handle:
            handle.seek(start)
            data = handle.read(stat.st_size - start)
        complete = data.rfind(b"\n")
        if complete < 0:
            return iter(()), start, identity, host, boot
        return (
            iter(_lines(data[: complete + 1], start)),
            start + complete + 1,
            identity,
            host,
            boot,
        )

    def _was_rewritten(
        self, path: Path, stat: os.stat_result, row: sqlite3.Row
    ) -> bool:
        """Check bounded probes now and the full consumed prefix periodically."""
        offset = row["offset"]
        if stat.st_size < offset:
            return True
        if row["prefix_sha"] is None:
            return True
        if row["mtime_ns"] is not None and stat.st_mtime_ns < row["mtime_ns"]:
            return True
        head, tail = _probe_windows(path, offset)
        if row["head_sha"] and hashlib.sha256(head).hexdigest() != row["head_sha"]:
            return True
        if row["tail_sha"] and hashlib.sha256(tail).hexdigest() != row["tail_sha"]:
            return True
        key = (stat.st_dev, stat.st_ino)
        cached = self._hashes.get(key)
        if cached is not None and (
            cached.offset != offset or cached.digest.hexdigest() != row["prefix_sha"]
        ):
            cached = None
        now = self._identity_clock()
        if (
            cached is None
            or not row["head_sha"]
            or not row["tail_sha"]
            or now - cached.verified_at >= FULL_IDENTITY_INTERVAL
        ):
            digest = _hash_of(path, offset)
            if digest is None or digest.hexdigest() != row["prefix_sha"]:
                return True
            self._hashes[key] = _SourceHash(
                offset, digest, head, tail, now, stat.st_mtime_ns
            )
        return False

    def _parse(self, raw: bytes, path: Path, offset: int) -> Mapping[str, Any] | None:
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid record JSON at {path}:{offset}") from error
        if not isinstance(parsed, Mapping):
            raise ValueError(f"record at {path}:{offset} is not an object")
        return parsed

    def _insert(
        self,
        path: Path,
        inode: int,
        host: str,
        boot_id: str,
        key_kind: str,
        offset: int,
        row: Mapping[str, Any],
    ) -> bool:
        """Store one sample; ``False`` when this key is already known.

        A sample is identified by where it was recorded as well as by which byte
        of which inode it came from, and *where* takes two forms: inode numbers
        are per-filesystem, so two machines recording at the same path produce
        the same ``(inode, offset)`` while holding different readings, and the
        counters are cumulative since a boot, so two readings of one machine on
        either side of a reboot. The boot is empty when none could be
        established, and it is empty rather than null so that the uniqueness
        below still refuses a duplicate unkeyed row. It does not commit: the
        batch that owns this row commits it together with the source row that
        advances past it, so an interrupted pass leaves no half of the batch
        committed and nothing to re-read.
        """
        cursor = self._conn.execute(
            "INSERT OR IGNORE INTO sample "
            "(host, boot_id, key_kind, inode, offset, path, ts, ts_epoch, "
            " job_id, profile_slug, served_name, gpus, payload) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                host,
                boot_id,
                key_kind,
                inode,
                offset,
                str(path),
                row.get("timestamp"),
                _parse_timestamp(row.get("timestamp")),
                _as_text(row.get("job_id")),
                _as_text(row.get("profile_slug")),
                _as_text(row.get("served_name")),
                _as_int(row.get("gpus")),
                json.dumps(row, sort_keys=True),
            ),
        )
        if cursor.rowcount == 0:
            return False
        sample_id = cursor.lastrowid
        values = measure_row(row)
        for name in values:
            if name in self._names:
                continue
            cursor = self._conn.execute(
                "INSERT INTO measurement_name (name, kind) VALUES (?, ?)",
                (name, _kind(name)),
            )
            self._names[name] = int(cursor.lastrowid)
        self._conn.executemany(
            "INSERT OR REPLACE INTO measurement (sample_id, name_id, value) "
            "VALUES (?, ?, ?)",
            [(sample_id, self._names[name], value) for name, value in values.items()],
        )
        stamp = _parse_timestamp(row.get("timestamp"))
        if stamp is not None:
            self._mark_rollup_dirty(host, boot_id, inode, stamp)
        return True

    def _mark_rollup_dirty(
        self, host: str, boot_id: str, inode: int, stamp: float
    ) -> None:
        """Refresh the hours whose preceding or final gauge interval moved."""
        identity = (host, boot_id, inode)
        before = [
            float(row[0])
            for row in self._conn.execute(
                "SELECT ts_epoch FROM sample WHERE host = ? AND boot_id = ? "
                "AND inode = ? AND ts_epoch < ? ORDER BY ts_epoch DESC LIMIT 2",
                (*identity, stamp),
            )
        ]
        after = [
            float(row[0])
            for row in self._conn.execute(
                "SELECT ts_epoch FROM sample WHERE host = ? AND boot_id = ? "
                "AND inode = ? AND ts_epoch > ? ORDER BY ts_epoch LIMIT 2",
                (*identity, stamp),
            )
        ]
        lo = before[0] if before else stamp
        hi = after[0] if after else stamp
        if len(before) > 1:
            hi = max(hi, before[0] + before[0] - before[1])
        if before and not after:
            hi = max(hi, stamp + stamp - before[0])
        if len(after) == 1:
            hi = max(hi, after[0] + after[0] - stamp)
        for hour in range(int(lo // 3600), int(hi // 3600) + 1):
            self._rollup_dirty.add((*identity, hour))

    def _refresh_rollups(self) -> None:
        """Recalculate changed source hours in the sample batch transaction."""
        for host, boot_id, inode, hour in sorted(self._rollup_dirty):
            self._refresh_source_hour(host, boot_id, inode, hour)
        self._rollup_dirty.clear()

    def _refresh_source_hour(
        self, host: str, boot_id: str, inode: int, hour: int
    ) -> None:
        begin = hour * 3600
        finish = begin + 3600
        identity = (host, boot_id, inode)
        fields = "id, ts_epoch, offset, job_id"
        base = "FROM sample WHERE host = ? AND boot_id = ? AND inode = ? "
        previous = self._conn.execute(
            f"SELECT {fields} {base} AND ts_epoch < ? "
            "ORDER BY ts_epoch DESC, offset DESC LIMIT 2",
            (*identity, begin),
        ).fetchall()[::-1]
        middle = self._conn.execute(
            f"SELECT {fields} {base} AND ts_epoch >= ? AND ts_epoch < ? "
            "ORDER BY ts_epoch, offset",
            (*identity, begin, finish),
        ).fetchall()
        following = self._conn.execute(
            f"SELECT {fields} {base} AND ts_epoch >= ? "
            "ORDER BY ts_epoch, offset LIMIT 1",
            (*identity, finish),
        ).fetchone()
        samples = list(previous) + list(middle) + ([following] if following else [])
        self._conn.execute(
            "DELETE FROM hourly_rollup WHERE host = ? AND boot_id = ? "
            "AND inode = ? AND hour = ?",
            (*identity, hour),
        )
        if not samples:
            return
        placeholders = ",".join("?" for _ in samples)
        values: dict[int, dict[str, tuple[int, str, float]]] = {}
        for entry in self._conn.execute(
            "SELECT m.sample_id, n.id, n.name, n.kind, m.value "
            "FROM measurement m JOIN measurement_name n ON n.id = m.name_id "
            f"WHERE m.sample_id IN ({placeholders})",
            [sample["id"] for sample in samples],
        ):
            values.setdefault(entry["sample_id"], {})[entry["name"]] = (
                entry["id"],
                entry["kind"],
                float(entry["value"]),
            )
        names = {
            name: (name_id, kind)
            for sample_values in values.values()
            for name, (name_id, kind, _) in sample_values.items()
        }
        for name, (name_id, kind) in names.items():
            if kind == "interval":
                numerator = denominator = 0.0
                for position, sample in enumerate(samples):
                    value = values.get(sample["id"], {}).get(name)
                    if value is None or sample is following:
                        continue
                    stamp = float(sample["ts_epoch"])
                    if position + 1 < len(samples):
                        until = float(samples[position + 1]["ts_epoch"])
                    elif position:
                        until = stamp + stamp - float(samples[position - 1]["ts_epoch"])
                    else:
                        until = stamp
                    weight = max(0.0, min(until, finish) - max(stamp, begin))
                    numerator += value[2] * weight
                    denominator += weight
                if denominator:
                    self._conn.execute(
                        "INSERT INTO hourly_rollup "
                        "(host, boot_id, inode, name_id, hour, gauge_integral, "
                        "coverage_seconds, segments) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                        (*identity, name_id, hour, numerator, denominator),
                    )
                continue
            readings = []
            for sample in middle:
                value = values.get(sample["id"], {}).get(name)
                if value is None:
                    continue
                opening = values.get(sample["id"], {}).get(
                    f"{_OPEN_MEASUREMENT_PREFIX}{name}"
                )
                readings.append(
                    {
                        "ts": float(sample["ts_epoch"]),
                        "host": host,
                        "boot_id": boot_id,
                        "job_id": sample["job_id"],
                        "value": value[2],
                        "open_value": None if opening is None else opening[2],
                    }
                )
            if not readings:
                continue
            groups: list[list[dict[str, Any]]] = []
            prior = None
            for reading in readings:
                current = (
                    (reading["host"], reading["boot_id"], reading["job_id"]),
                    {"value": reading["value"]},
                )
                if not counter_run_continues(prior, current):
                    groups.append([])
                groups[-1].append(reading)
                prior = current
            segments = []
            coverage = 0.0
            for group in groups:
                first, last = group[0], group[-1]
                coverage += last["ts"] - first["ts"]
                segments.append([first, last])
            self._conn.execute(
                "INSERT INTO hourly_rollup "
                "(host, boot_id, inode, name_id, hour, gauge_integral, "
                "coverage_seconds, segments) VALUES (?, ?, ?, ?, ?, NULL, ?, ?)",
                (
                    *identity,
                    name_id,
                    hour,
                    coverage,
                    json.dumps(segments),
                ),
            )

    # ── recovered hours ──────────────────────────────────────────────

    def _ensure_name(self, name: str) -> int:
        """The stored id of *name*, inserting the name when it is new."""
        if name not in self._names:
            cursor = self._conn.execute(
                "INSERT INTO measurement_name (name, kind) VALUES (?, ?)",
                (name, _kind(name)),
            )
            self._names[name] = int(cursor.lastrowid)
        return self._names[name]

    def import_recovered_hours(
        self,
        path: str | Path,
        *,
        identity: str | None = None,
        source: str | None = None,
        digest: str | None = None,
    ) -> dict[str, Any]:
        """Copy a snapshot index's hourly summaries into this index.

        The snapshot is opened read-only and is never modified. Its measurement
        names are matched by name, because an id in a snapshot belongs to that
        file and means nothing here. Each copied row records the source it came
        from, so a reader can distinguish an hour the receipts still support
        from one recovered from an earlier index. Importing the same snapshot
        twice replaces the earlier copy: the import is keyed on the snapshot's
        digest, so a second run from a different unpacked path adds no rows.

        *path* is the plain index to read, which may be a temporary unpacked
        copy. *source* is the snapshot artifact that copy came from and
        *digest* its SHA-256, so a caller that unpacked the snapshot records
        the artifact's identity rather than the scratch path's.

        Only ``hourly_rollup`` is read. A snapshot of this schema carries no
        durable table, so reading that table covers both shapes.
        """
        source_path = Path(path)
        recorded = str(source) if source is not None else str(source_path)
        digest = digest or _file_digest(source_path)
        snapshot = sqlite3.connect(f"file:{source_path}?mode=ro", uri=True)
        snapshot.row_factory = sqlite3.Row
        try:
            names = {
                int(row["id"]): str(row["name"])
                for row in snapshot.execute("SELECT id, name FROM measurement_name")
            }
            rows = snapshot.execute(
                "SELECT host, boot_id, inode, name_id, hour, gauge_integral, "
                "coverage_seconds, segments FROM hourly_rollup"
            )
            imported = 0
            first_hour = last_hour = None
            with self._conn:
                previous = self._conn.execute(
                    "SELECT id FROM recovered_source WHERE sha256 IS ?",
                    (digest,),
                ).fetchall()
                for (previous_id,) in previous:
                    self._conn.execute(
                        "DELETE FROM recovered_rollup WHERE source_id = ?",
                        (int(previous_id),),
                    )
                    self._conn.execute(
                        "DELETE FROM recovered_source WHERE id = ?",
                        (int(previous_id),),
                    )
                cursor = self._conn.execute(
                    "INSERT INTO recovered_source "
                    "(path, sha256, identity, hours, first_hour, last_hour, "
                    " imported_at) "
                    "VALUES (?, ?, ?, 0, NULL, NULL, ?)",
                    (recorded, digest, identity, time.time()),
                )
                source_id = int(cursor.lastrowid)
                for row in rows:
                    name = names.get(int(row["name_id"]))
                    if name is None:
                        continue
                    hour = int(row["hour"])
                    first_hour = hour if first_hour is None else min(first_hour, hour)
                    last_hour = hour if last_hour is None else max(last_hour, hour)
                    self._conn.execute(
                        "INSERT OR REPLACE INTO recovered_rollup "
                        "(source_id, host, boot_id, inode, name_id, hour, "
                        " gauge_integral, coverage_seconds, segments) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            source_id,
                            str(row["host"]),
                            str(row["boot_id"]),
                            int(row["inode"]),
                            self._ensure_name(name),
                            hour,
                            row["gauge_integral"],
                            float(row["coverage_seconds"]),
                            row["segments"],
                        ),
                    )
                    imported += 1
                self._conn.execute(
                    "UPDATE recovered_source SET hours = ?, first_hour = ?, "
                    "last_hour = ? WHERE id = ?",
                    (imported, first_hour, last_hour, source_id),
                )
            return {
                "path": recorded,
                "sha256": digest,
                "identity": identity,
                "hours": imported,
                "first_hour": first_hour,
                "last_hour": last_hour,
            }
        finally:
            snapshot.close()

    def recovered_hours(self, name: str, start: float, end: float) -> set[int]:
        """Distinct recovered hours of *name* inside a window.

        Only hours that begin before :data:`FIRST_RECEIPT_HOUR` are returned.
        Those are the hours the receipts cannot answer, so a recovered copy is
        the record for every one of them, whether or not a receipt-tier row
        also exists. An hour from the first receipt onward is receipt-sourced
        and is never marked recovered.
        """
        name_row = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?", (name,)
        ).fetchone()
        if name_row is None:
            return set()
        name_id = int(name_row[0])
        return {
            int(row[0])
            for row in self._conn.execute(
                "SELECT DISTINCT r.hour "
                "FROM recovered_rollup r WHERE r.name_id = ? "
                "AND r.hour >= ? AND r.hour < ? AND r.hour < ?",
                (
                    name_id,
                    int(math.floor(start / 3600)),
                    int(math.ceil(end / 3600)),
                    FIRST_RECEIPT_HOUR,
                ),
            )
        }

    def hour_keys(self, name: str, start: float, end: float) -> set[int]:
        """Distinct hours of *name* the index holds, live or recovered.

        An hour both a live row and a recovered row carry appears once, which
        is the same once-only rule the counter totals use.
        """
        name_row = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?", (name,)
        ).fetchone()
        if name_row is None:
            return set()
        name_id = int(name_row[0])
        first_hour = int(math.floor(start / 3600))
        last_hour = int(math.ceil(end / 3600))
        hours = {
            int(row[0])
            for row in self._conn.execute(
                "SELECT hour FROM hourly_rollup WHERE name_id = ? "
                "AND hour >= ? AND hour < ? UNION "
                "SELECT hour FROM durable_rollup WHERE name_id = ? "
                "AND hour >= ? AND hour < ?",
                (name_id, first_hour, last_hour, name_id, first_hour, last_hour),
            )
        }
        hours.update(
            int(row[0])
            for row in self._conn.execute(
                "SELECT DISTINCT r.hour FROM recovered_rollup r "
                "WHERE r.name_id = ? AND r.hour >= ? AND r.hour < ? "
                "AND r.hour < ?",
                (name_id, first_hour, last_hour, FIRST_RECEIPT_HOUR),
            )
        )
        return hours

    def record_start(self) -> float | None:
        """The earliest hour the index holds, live or recovered."""
        row = self._conn.execute(
            "SELECT MIN(hour) FROM ("
            " SELECT hour FROM hourly_rollup UNION ALL "
            " SELECT hour FROM durable_rollup UNION ALL "
            " SELECT hour FROM recovered_rollup)"
        ).fetchone()
        if row is None or row[0] is None:
            return None
        return float(int(row[0]) * 3600)

    def rebuild(self, sources: Iterable[str | Path]) -> IngestReport:
        """Drop every table derived from the receipts and ingest them again.

        The index holds nothing the receipts do not, so a rebuild is the whole
        recovery procedure for a corrupted, stale or schema-changed index. The
        hours recovered from an earlier index are the exception: they are not
        derived from these receipts, so they are carried across the rebuild by
        name and put back unchanged.
        """
        with self._conn:
            recovered = [
                dict(row)
                for row in self._conn.execute(
                    "SELECT s.path AS source_path, s.sha256 AS source_sha, "
                    " s.identity AS source_identity, n.name AS name, "
                    " r.host, r.boot_id, r.inode, r.hour, r.gauge_integral, "
                    " r.coverage_seconds, r.segments "
                    "FROM recovered_rollup r "
                    "JOIN measurement_name n ON n.id = r.name_id "
                    "JOIN recovered_source s ON s.id = r.source_id"
                )
            ]
            sources_rows = [
                dict(row)
                for row in self._conn.execute("SELECT * FROM recovered_source")
            ]
            self._conn.executescript(
                "DROP TABLE IF EXISTS recovered_rollup;"
                "DROP TABLE IF EXISTS recovered_source;"
                "DROP TABLE IF EXISTS durable_rollup;"
                "DROP TABLE IF EXISTS hourly_rollup;"
                "DROP TABLE IF EXISTS measurement;"
                "DROP TABLE IF EXISTS measurement_name;"
                "DROP TABLE IF EXISTS sample;"
                "DROP TABLE IF EXISTS source;"
            )
            self._conn.executescript(_SCHEMA)
        self._hashes.clear()
        self._rollup_dirty.clear()
        self._names.clear()
        self._requires_rebuild = False
        report = self.ingest(sources)
        if recovered:
            with self._conn:
                source_ids = {}
                for source in sources_rows:
                    cursor = self._conn.execute(
                        "INSERT INTO recovered_source "
                        "(path, sha256, identity, hours, first_hour, last_hour, "
                    " imported_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            source["path"],
                            source["sha256"],
                            source["identity"],
                            source["hours"],
                            source["first_hour"],
                            source["last_hour"],
                            source["imported_at"],
                        ),
                    )
                    source_ids[(source["path"], source["sha256"] or "")] = int(
                        cursor.lastrowid
                    )
                for row in recovered:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO recovered_rollup "
                        "(source_id, host, boot_id, inode, name_id, hour, "
                        " gauge_integral, coverage_seconds, segments) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            source_ids[(row["source_path"], row["source_sha"] or "")],
                            row["host"],
                            row["boot_id"],
                            row["inode"],
                            self._ensure_name(row["name"]),
                            row["hour"],
                            row["gauge_integral"],
                            row["coverage_seconds"],
                            row["segments"],
                        ),
                    )
        return report

    # ── queries ──────────────────────────────────────────────────────

    def sample_count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM sample").fetchone()[0])

    def measurement_count(self, name: str) -> int:
        return int(
            self._conn.execute(
                "SELECT COUNT(*) FROM measurement WHERE name_id = "
                "(SELECT id FROM measurement_name WHERE name = ?)",
                (name,),
            ).fetchone()[0]
        )

    def sum_measurements(self, name: str, start: float, end: float) -> float | None:
        """Total of an interval quantity over ``[start, end)``.

        ``None`` when no sample in the window carried *name* -- which is not
        the same answer as ``0.0``, the total of samples that carried it as
        zero.
        """
        row = self._conn.execute(
            "SELECT SUM(m.value) AS total, COUNT(*) AS n FROM measurement m "
            "JOIN sample s ON s.id = m.sample_id "
            "WHERE m.name_id = (SELECT id FROM measurement_name "
            "WHERE name = ? AND kind = 'interval') "
            "  AND s.ts_epoch >= ? AND s.ts_epoch < ?",
            (name, start, end),
        ).fetchone()
        return None if row["n"] == 0 else float(row["total"])

    def time_weighted_mean(self, name: str, start: float, end: float) -> float | None:
        """Mean of a gauge over ``[start, end)``, weighted by time held.

        Each sample stands for the interval running to the next sample of its
        own source, clipped to the window, so a gap in coverage contributes no
        weight rather than pulling the mean toward a stale reading. The final
        sample of a source is extended by the interval that preceded it -- the
        record ends there, so inventing coverage past its last line would be
        reading a value into time that was never observed. A source is one
        machine's file over one boot, so the gap a reboot leaves is a gap in
        coverage and not an interval one sample was held across.
        """
        return self.time_weighted_means([name], start, end)[name][1]

    def time_weighted_means(
        self, names: Iterable[str], start: float, end: float
    ) -> dict[str, tuple[bool, float | None]]:
        """Read every requested card from one bounded statement.

        The returned boolean says whether the series exists anywhere in the
        record; the mean is absent when this period has no covered seconds.
        """
        return {
            name: (present, mean)
            for name, (present, mean, _covered) in (
                self.time_weighted_means_with_coverage(names, start, end).items()
            )
        }

    def time_weighted_means_with_coverage(
        self, names: Iterable[str], start: float, end: float
    ) -> dict[str, tuple[bool, float | None, float]]:
        """The time-weighted means and the seconds each was weighted over.

        The third element is the denominator the mean was divided by: the
        seconds of the window the series actually spoke for, summed over the
        raw sample intervals and the hourly and durable summaries that outlive
        them. A caller reporting the mean against a period needs it to say how
        much of that period the figure describes, which the mean alone cannot.
        """
        requested = tuple(dict.fromkeys(names))
        if not requested:
            return {}
        if end <= start:
            return {name: (False, None, 0.0) for name in requested}
        whole_begin = int(math.ceil(start / 3600)) * 3600
        whole_end = int(math.floor(end / 3600)) * 3600
        edges = (
            [(start, end)]
            if whole_begin >= whole_end
            else [(start, whole_begin), (whole_end, end)]
        )
        if len(edges) == 1:
            edges.append((end, end))
        requested_values = ", ".join("(?)" for _ in requested)
        query = f"""
            WITH requested(name) AS (VALUES {requested_values}),
            edges(edge_id, lo, hi) AS (VALUES (0, ?, ?), (1, ?, ?)),
            source_keys AS (
                SELECT DISTINCT host, boot_id, inode FROM source
            ),
            raw AS (
                SELECT e.edge_id, e.lo, e.hi, s.id, s.host, s.boot_id,
                       s.inode, s.ts_epoch, s.offset
                FROM edges e JOIN sample s INDEXED BY sample_time
                  ON s.ts_epoch >= e.lo AND s.ts_epoch < e.hi
                WHERE e.lo < e.hi
                UNION ALL
                SELECT e.edge_id, e.lo, e.hi, s.id, s.host, s.boot_id,
                       s.inode, s.ts_epoch, s.offset
                FROM edges e CROSS JOIN source_keys k JOIN sample s
                  ON s.id = (
                    SELECT p.id FROM sample p INDEXED BY sample_source_time
                    WHERE p.host = k.host AND p.boot_id = k.boot_id
                      AND p.inode = k.inode AND p.ts_epoch < e.lo
                    ORDER BY p.ts_epoch DESC, p.offset DESC LIMIT 1)
                WHERE e.lo < e.hi
                UNION ALL
                SELECT e.edge_id, e.lo, e.hi, s.id, s.host, s.boot_id,
                       s.inode, s.ts_epoch, s.offset
                FROM edges e CROSS JOIN source_keys k JOIN sample s
                  ON s.id = (
                    SELECT p.id FROM sample p INDEXED BY sample_source_time
                    WHERE p.host = k.host AND p.boot_id = k.boot_id
                      AND p.inode = k.inode AND p.ts_epoch < e.lo
                    ORDER BY p.ts_epoch DESC, p.offset DESC LIMIT 1 OFFSET 1)
                WHERE e.lo < e.hi
                UNION ALL
                SELECT e.edge_id, e.lo, e.hi, s.id, s.host, s.boot_id,
                       s.inode, s.ts_epoch, s.offset
                FROM edges e CROSS JOIN source_keys k JOIN sample s
                  ON s.id = (
                    SELECT p.id FROM sample p INDEXED BY sample_source_time
                    WHERE p.host = k.host AND p.boot_id = k.boot_id
                      AND p.inode = k.inode AND p.ts_epoch >= e.hi
                    ORDER BY p.ts_epoch, p.offset LIMIT 1)
                WHERE e.lo < e.hi
            ),
            sequenced AS (
                SELECT raw.*,
                       LAG(ts_epoch) OVER (
                           PARTITION BY edge_id, host, boot_id, inode
                           ORDER BY ts_epoch, offset) AS previous_ts,
                       LEAD(ts_epoch) OVER (
                           PARTITION BY edge_id, host, boot_id, inode
                           ORDER BY ts_epoch, offset) AS next_ts
                FROM raw
            ),
            weighted AS (
                SELECT id,
                       MAX(0.0, MIN(
                           COALESCE(next_ts,
                                    ts_epoch + COALESCE(ts_epoch - previous_ts, 0.0)),
                           hi) - MAX(ts_epoch, lo)) AS weight
                FROM sequenced
            ),
            contributions AS (
                SELECT m.name_id, SUM(m.value * w.weight) AS num,
                       SUM(w.weight) AS den
                FROM weighted w CROSS JOIN measurement m
                WHERE m.sample_id = w.id AND w.weight > 0
                GROUP BY m.name_id
                UNION ALL
                SELECT name_id, SUM(gauge_integral), SUM(coverage_seconds)
                FROM durable_rollup d
                WHERE hour >= ? AND hour < ? AND gauge_integral IS NOT NULL
                  AND NOT EXISTS (SELECT 1 FROM hourly_rollup h
                    WHERE h.host = d.host AND h.boot_id = d.boot_id
                    AND h.inode = d.inode AND h.name_id = d.name_id
                    AND h.hour = d.hour)
                GROUP BY name_id
                UNION ALL
                SELECT name_id, SUM(gauge_integral), SUM(coverage_seconds)
                FROM hourly_rollup
                WHERE hour >= ? AND hour < ? AND gauge_integral IS NOT NULL
                GROUP BY name_id
            ),
            totals AS (
                SELECT name_id, SUM(num) AS num, SUM(den) AS den
                FROM contributions GROUP BY name_id
            )
            SELECT requested.name, n.id IS NOT NULL AND EXISTS (
                       SELECT 1 FROM measurement m
                       WHERE m.name_id = n.id LIMIT 1) AS present,
                   totals.num, totals.den
            FROM requested LEFT JOIN measurement_name n
              ON n.name = requested.name AND n.kind = 'interval'
            LEFT JOIN totals ON totals.name_id = n.id
        """
        arguments = (
            *requested,
            edges[0][0],
            edges[0][1],
            edges[1][0],
            edges[1][1],
            whole_begin // 3600,
            whole_end // 3600,
            whole_begin // 3600,
            whole_end // 3600,
        )
        rows = self._conn.execute(query, arguments).fetchall()
        return {
            row["name"]: (
                bool(row["present"]),
                None if not row["den"] else float(row["num"]) / float(row["den"]),
                float(row["den"] or 0.0),
            )
            for row in rows
        }

    def counter_span(self, name: str, start: float, end: float) -> float | None:
        """Advance of a cumulative quantity across ``[start, end)``.

        The endpoints are the last reading at or before each bound, so a
        window whose own first sample already carries the counter needs no
        earlier row to be meaningful, and a counter that rose and fell in
        between is not turned into a sum of its snapshots.

        A cumulative counter is one machine's over one boot: a reboot resets it
        and no other machine ever advanced it. So the two endpoints must belong
        to one ``(host, boot)``; where they do not, the span is declined rather
        than differenced, because their difference is a number no machine ever
        advanced and it reads exactly like a measurement.
        """
        opening = self._last_at_or_before(name, start)
        if opening is None:
            # The record begins inside the window: open on its first sample
            # rather than declining the span for want of an earlier reading.
            opening = self._first_in_window(name, start, end)
        closing = self._last_at_or_before(name, end, strict=True)
        if opening is None or closing is None:
            return None
        if opening[:2] != closing[:2]:
            return None
        return closing[2] - opening[2]

    def partitioned_total(
        self, name: str, start: float, end: float
    ) -> PartitionedTotal:
        """Total a cumulative counter over ``[start, end)``, run by run.

        A cumulative counter restarts at zero when its serve restarts, its host
        reboots, or the recording moves to another machine, so a window spanning
        such a boundary cannot be totalled from two endpoints: the later reading
        belongs to the new run, and differencing the pair yields a number no
        counter ever advanced. The window is therefore partitioned into
        contiguous runs -- one serving process, on one host, over one boot --
        each run is differenced between its own endpoints inside the rewritten
        window, and the differences are summed. A run ends where the recording
        source moves (host, boot or job changes), or where the counter falls,
        which is a restart visible even when the source key does not move. A
        compacted row states the opening of its own window, and that is the
        endpoint used where the window's first sample is such a row -- so a
        window answered from compacted files totals each run as its closing
        minus its opening, the same figure the raw rows would give.

        The ``coverage`` returned beside the total is the union of the
        contributing runs' spans, clipped to the window, because a window the
        record only partly covers must report a partial figure that announces
        itself rather than print the window's nominal length beside it.
        """
        rows = self._counter_window_rows(name, start, end)
        return self._partitioned_rows(name, start, end, rows)

    @staticmethod
    def _partitioned_rows(
        name: str, start: float, end: float, rows: Iterable[Mapping[str, Any]]
    ) -> PartitionedTotal:
        """Difference run endpoints, count each interval once, union the spans.

        One stretch of one serving job's counter is counted once however many
        recorders wrote it down: :func:`_counted_once` drops a fragment whose
        advance another run of that job already carries.
        """
        contributions: list[tuple[str, float, float, tuple[float, float]]] = []
        for key, run in _counter_runs(rows):
            opening = _run_opening(run, start, end)
            if opening is None:
                continue
            closing = _run_closing(run, end)
            if closing is None or closing[0] < start:
                continue
            # A compacted row carries its own window's opening, so a run whose
            # only sample inside the window is such a row still has two
            # endpoints: the opening it declares and its closing. A reading at
            # or before the window's start gives only its closing, so its
            # difference counts the traffic served from that reading onward. A
            # lone raw reading with neither gives no second endpoint, and the
            # run contributes nothing rather than a measured zero, because an
            # absent figure and a measured zero are different answers.
            carried = opening[2] if opening[0] > start else None
            if closing is opening and carried is None:
                continue
            base = carried if carried is not None else opening[1]
            contributions.append(
                (
                    str(key[2]),
                    base,
                    closing[1],
                    (max(opening[0], start), min(closing[0], end)),
                )
            )
        total: float | None = None
        spans: list[tuple[float, float]] = []
        contributing = 0
        for job, base, closing_value, span in _counted_once(contributions):
            total = (0.0 if total is None else total) + (closing_value - base)
            spans.append(span)
            contributing += 1
        merged = _merge_spans(spans)
        return PartitionedTotal(
            name,
            total,
            _union_length(spans),
            contributing,
            tuple(merged),
        )

    def _counter_window_rows(
        self, name: str, start: float, end: float
    ) -> list[Mapping[str, Any]]:
        """Read the raw edge readings and the hourly endpoints that cover them.

        The rollup hours span the whole window, not only its interior: an hour
        whose samples the bound has already shed keeps only its summary, and a
        window that begins or ends inside such an hour would otherwise lose the
        stretch between its own limit and the nearest whole hour. An hour held
        in both places contributes its summary only when the live rollup no
        longer holds it, so a shed hour is read once. A recovered hour that
        begins before the receipts do is the record for that hour and is read
        instead of a live summary, so the two cannot both contribute.
        """
        name_row = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?", (name,)
        ).fetchone()
        if name_row is None:
            return []
        name_id = int(name_row[0])
        opening_row = self._conn.execute(
            "SELECT id FROM measurement_name WHERE name = ?",
            (f"{_OPEN_MEASUREMENT_PREFIX}{name}",),
        ).fetchone()
        opening_id = None if opening_row is None else int(opening_row[0])
        whole_begin = int(math.ceil(start / 3600)) * 3600
        whole_end = int(math.floor(end / 3600)) * 3600
        raw_ranges = (
            [(start, end)]
            if whole_begin >= whole_end
            else [(start, whole_begin), (whole_end, end)]
        )
        result: list[Mapping[str, Any]] = []
        # The latest predecessor is the only row before the requested period
        # that can be its opening. The time index answers this in reverse order.
        select = (
            "SELECT s.ts_epoch AS ts, s.host, s.boot_id, s.job_id, "
            "m.value, o.value AS open_value FROM sample s INDEXED BY sample_time "
            "JOIN measurement m ON m.sample_id = s.id AND m.name_id = ? "
            "LEFT JOIN measurement o ON o.sample_id = s.id AND o.name_id = ? "
            "WHERE s.ts_epoch "
        )
        predecessor = self._conn.execute(
            select + "<= ? ORDER BY s.ts_epoch DESC, s.offset DESC LIMIT 1",
            (name_id, opening_id, start),
        ).fetchone()
        if predecessor is not None:
            result.append(predecessor)
        for lower, upper in raw_ranges:
            if lower >= upper:
                continue
            result.extend(
                self._conn.execute(
                    select + ">= ? AND s.ts_epoch < ? "
                    "ORDER BY s.ts_epoch, s.offset, s.host, s.boot_id",
                    (name_id, opening_id, lower, upper),
                ).fetchall()
            )
        first_hour = int(math.floor(start / 3600))
        last_hour = int(math.ceil(end / 3600))
        # The hour before the window is read for its last endpoint alone. A
        # counter's advance is credited to the interval's later reading, so a
        # window beginning on a whole hour opens on the reading before it rather
        # than on the window's own first sample. Without it each window drops
        # the stretch from the previous hour's last sample to its own first, a
        # window holding no raw samples answers from a rollup that cannot supply
        # the missing endpoint, and no sum of hourly figures reaches the month
        # row built from the same readings.
        #
        # The reading before the window lies in the most recent hour that
        # recorded anything, which is where sampling stopped for a gap and is
        # not the hour before the window. Reading back that far is what credits
        # the gap's advance to the hour that resumed sampling: the interval
        # belongs to the hour of its later reading, and the earlier end of it
        # cannot be reached from the neighbouring hour because that hour holds
        # no reading at all.
        latest_row = self._conn.execute(
            "SELECT MAX(hour) FROM ("
            " SELECT hour FROM durable_rollup WHERE name_id = ? AND hour < ?"
            "  AND segments IS NOT NULL"
            " UNION ALL SELECT hour FROM hourly_rollup WHERE name_id = ? AND hour < ?"
            "  AND segments IS NOT NULL"
            " UNION ALL SELECT hour FROM recovered_rollup WHERE name_id = ? AND hour < ?"
            "  AND segments IS NOT NULL)",
            (name_id, first_hour, name_id, first_hour, name_id, first_hour),
        ).fetchone()
        latest_hour = None if latest_row is None else latest_row[0]
        opening_hour = first_hour - 1
        if latest_hour is not None:
            opening_hour = min(opening_hour, int(latest_hour))
        # An hour whose samples are still held contributes its summary only
        # inside the window's whole hours, as it always did; the bound above the
        # raw edge reads answers the predecessor hour only when no raw sample
        # holds it, in which case the raw predecessor read answers with the same
        # endpoint. An hour the bound has shed its samples from has no raw read
        # to answer it, so its summary covers that hour even at the edge, and the
        # period keeps the stretch up to its own bound.
        if first_hour < last_hour:
            rollups = self._conn.execute(
                "SELECT segments FROM durable_rollup d WHERE d.name_id = ? "
                "AND d.hour >= ? AND d.hour < ? AND d.segments IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM hourly_rollup h "
                "  WHERE h.host = d.host AND h.boot_id = d.boot_id "
                "  AND h.inode = d.inode AND h.name_id = d.name_id "
                "  AND h.hour = d.hour) "
                "AND NOT (d.hour < ? AND EXISTS ("
                "  SELECT 1 FROM recovered_rollup r "
                "  WHERE r.name_id = d.name_id AND r.hour = d.hour)) "
                "AND ((d.hour >= ? AND d.hour < ?) OR NOT EXISTS ("
                "  SELECT 1 FROM sample s INDEXED BY sample_time "
                "  WHERE s.ts_epoch >= d.hour * 3600 "
                "  AND s.ts_epoch < (d.hour + 1) * 3600)) "
                "UNION ALL "
                "SELECT h.segments FROM hourly_rollup h WHERE h.name_id = ? "
                "AND h.hour >= ? AND h.hour < ? AND h.segments IS NOT NULL "
                "AND NOT (h.hour < ? AND EXISTS ("
                "  SELECT 1 FROM recovered_rollup r "
                "  WHERE r.name_id = h.name_id AND r.hour = h.hour)) "
                "AND ((h.hour >= ? AND h.hour < ?) OR NOT EXISTS ("
                "  SELECT 1 FROM sample s INDEXED BY sample_time "
                "  WHERE s.ts_epoch >= h.hour * 3600 "
                "  AND s.ts_epoch < (h.hour + 1) * 3600))",
                (
                    name_id,
                    opening_hour,
                    last_hour,
                    FIRST_RECEIPT_HOUR,
                    whole_begin // 3600,
                    whole_end // 3600,
                    name_id,
                    opening_hour,
                    last_hour,
                    FIRST_RECEIPT_HOUR,
                    whole_begin // 3600,
                    whole_end // 3600,
                ),
            ).fetchall()
            for rollup in rollups:
                for first, last in json.loads(rollup["segments"]):
                    result.append(first)
                    if last != first:
                        result.append(last)
            # Hours recovered from an earlier index answer every hour that
            # begins before the receipts do, and a live summary for such an
            # hour is suppressed above so exactly one of the two is read. From
            # the first receipt hour onward the receipts are the record, and a
            # recovered row is not read at all.
            recovered = self._conn.execute(
                "SELECT r.segments FROM recovered_rollup r "
                "WHERE r.name_id = ? AND r.segments IS NOT NULL "
                "AND r.hour >= ? AND r.hour < ? AND r.hour < ?",
                (name_id, opening_hour, last_hour, FIRST_RECEIPT_HOUR),
            ).fetchall()
            for rollup in recovered:
                for first, last in json.loads(rollup["segments"]):
                    result.append(first)
                    if last != first:
                        result.append(last)
        return sorted(result, key=lambda row: (row["ts"], row["host"], row["boot_id"]))

    def _last_at_or_before(
        self, name: str, bound: float, *, strict: bool = False
    ) -> tuple[str, str, float] | None:
        """``(host, boot_id, value)`` of the latest reading at or before *bound*."""
        comparison = "<" if strict else "<="
        row = self._conn.execute(
            "SELECT s.host AS host, s.boot_id AS boot_id, m.value AS value "
            "FROM measurement m JOIN sample s ON s.id = m.sample_id "
            f"WHERE m.name_id = (SELECT id FROM measurement_name WHERE name = ?) "
            f"AND s.ts_epoch {comparison} ? "
            "ORDER BY s.ts_epoch DESC, s.offset DESC, s.host, s.boot_id LIMIT 1",
            (name, bound),
        ).fetchone()
        return None if row is None else self._keyed_value(row)

    def _first_in_window(
        self, name: str, start: float, end: float
    ) -> tuple[str, str, float] | None:
        """``(host, boot_id, value)`` of the earliest reading inside the window."""
        row = self._conn.execute(
            "SELECT s.host AS host, s.boot_id AS boot_id, m.value AS value "
            "FROM measurement m JOIN sample s ON s.id = m.sample_id "
            "WHERE m.name_id = (SELECT id FROM measurement_name WHERE name = ?) "
            "AND s.ts_epoch >= ? AND s.ts_epoch < ? "
            "ORDER BY s.ts_epoch, s.offset, s.host, s.boot_id LIMIT 1",
            (name, start, end),
        ).fetchone()
        return None if row is None else self._keyed_value(row)

    @staticmethod
    def _keyed_value(row: sqlite3.Row) -> tuple[str, str, float]:
        return (row["host"], row["boot_id"], float(row["value"]))

    def timestamps(self, start: float, end: float) -> list[float]:
        """Sample epochs in ``[start, end)``, ascending.

        Reads the stored ``ts_epoch`` column instead of decoding each record's
        epochs from its payload: the ingest wrote the epoch it parsed from the
        record's own ``timestamp``, ``sample_time`` already indexes the column,
        and the window bound and the ordering are the ones the store
        maintains, so the same window answers without the payload transfer. A
        record whose timestamp could not be parsed carries ``ts_epoch IS
        NULL`` and is left out, exactly as it was when the epoch was
        re-derived from the payload and that parse failed.

        A window whose samples the bound has shed keeps the epochs of the
        hourly summaries it still holds, so a period longer than the retained
        samples is recognised as spanned rather than reported as one the record
        never reached.
        """
        stamps = [
            float(row["ts_epoch"])
            for row in self._conn.execute(
                "SELECT ts_epoch FROM sample "
                "WHERE ts_epoch >= ? AND ts_epoch < ? ORDER BY ts_epoch",
                (start, end),
            )
        ]
        if len(stamps) >= 2:
            return stamps
        found = set(stamps)
        for row in self._conn.execute(
            "SELECT segments FROM durable_rollup d WHERE d.hour >= ? AND d.hour < ? "
            "AND d.segments IS NOT NULL "
            "AND NOT EXISTS (SELECT 1 FROM hourly_rollup h "
            "  WHERE h.host = d.host AND h.boot_id = d.boot_id "
            "  AND h.inode = d.inode AND h.name_id = d.name_id "
            "  AND h.hour = d.hour) "
            "UNION ALL "
            "SELECT segments FROM hourly_rollup WHERE hour >= ? AND hour < ? "
            "AND segments IS NOT NULL",
            (
                int(math.floor(start / 3600)),
                int(math.ceil(end / 3600)),
                int(math.floor(start / 3600)),
                int(math.ceil(end / 3600)),
            ),
        ):
            for first, last in json.loads(row["segments"]):
                for endpoint in (first, last):
                    stamp = float(endpoint["ts"])
                    if start <= stamp < end:
                        found.add(stamp)
        return sorted(found)

    def rows(self, start: float, end: float) -> list[dict[str, Any]]:
        """Records whose timestamp falls in ``[start, end)``, in time order.

        Each record carries the key it was stored under -- ``host`` and
        ``boot_id`` -- together with ``key_kind``, so a reader grouping rows by
        ``(host, boot)`` groups them exactly as the store did and a row whose
        boot was refused is visible as the degraded case it is.

        The record's own spelling of those fields is replaced rather than
        passed through: a boot the producer's parser refused is not the
        identity any lookup matched on, and presented as one it makes the
        reboot guarantee look like it holds on a row where it does not. The
        spelling is not lost, because it is in the record itself -- the file
        this index is derived from and can be rebuilt from at any time.
        """
        return [
            self._keyed_row(row)
            for row in self._conn.execute(
                "SELECT host, boot_id, key_kind, payload FROM sample "
                "WHERE ts_epoch >= ? AND ts_epoch < ? "
                "ORDER BY ts_epoch, host, boot_id, inode, offset",
                (start, end),
            )
        ]

    @staticmethod
    def _keyed_row(row: sqlite3.Row) -> dict[str, Any]:
        """The stored record, stamped with the key it was stored under."""
        record = json.loads(row["payload"])
        record[_HOST_SECTION] = row["host"]
        record[_BOOT_ID_KEY] = row["boot_id"]
        record[_KEY_KIND_KEY] = row["key_kind"]
        return record

    def receipt_bins(
        self,
        start: float,
        end: float,
        *,
        width_bins: tuple[tuple[int, int], ...] = DEFAULT_WIDTH_BINS,
    ) -> ReceiptBinReport:
        """Width-binned interval summary over the window, via ``receipt_bins``.

        The aggregation belongs to :mod:`imas_ambix.agent.receipt_bins`; this
        only supplies the rows, so the interval statistics have one owner
        whether they are asked of a file or of the index.
        """
        return summarise_receipt_rows(self.rows(start, end), width_bins=width_bins)


def _lines(data: bytes, base: int) -> Iterator[tuple[int, bytes]]:
    """``(absolute offset, line)`` for each newline-terminated line in *data*."""
    offset = base
    for line in data.splitlines(keepends=True):
        yield offset, line
        offset += len(line)


def _probe_windows(path: Path, end: int) -> tuple[bytes, bytes]:
    """Read the bounded windows at the head and consumed tail of a source."""
    width = min(end, IDENTITY_PROBE_BYTES)
    with path.open("rb") as handle:
        head = handle.read(width)
        handle.seek(end - width)
        tail = handle.read(width)
    return head, tail


def _file_digest(path: str | Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of the whole file, read in large sequential blocks."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _hash_of(path: Path, end: int, chunk: int = 1 << 20) -> Any | None:
    """Build a resumable hash of the first *end* bytes in bounded chunks."""
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            remaining = end
            while remaining > 0:
                block = handle.read(min(chunk, remaining))
                if not block:
                    break
                digest.update(block)
                remaining -= len(block)
    except OSError:
        return None
    if remaining:
        return None
    return digest


def _as_text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return int(value)


__all__ = [
    "BOOT_SCOPE",
    "CUMULATIVE_MEASUREMENTS",
    "DEFAULT_INDEX_BOUND_BYTES",
    "RETAINED_INDEX_SECONDS",
    "HOST_SCOPE",
    "UNKNOWN_BOOT_ID",
    "UNKNOWN_HOST",
    "UNKNOWN_HOST_SCOPE",
    "IngestReport",
    "TelemetryIndex",
    "TrimReport",
    "counter_run_continues",
    "discover",
    "key_scope",
    "local_boot_id",
    "measure_row",
    "one_tier_per_job",
    "receipts_host",
    "receipts_job_id",
    "receipts_tier",
    "resolve_boot_id",
    "resolve_host",
    "row_boot_id",
    "row_host",
    "row_job_id",
]
