"""Who is holding the shared lane, from the router's per-request record.

The lane document says how full the generation gate is; it does not say whose
requests fill it. The router's request record does: every row names the
connection it came from (``caller_hint``, the peer address and user agent) and,
when the caller reported them, the crew run and the coordinator session behind
it. This module groups a trailing window of those rows by caller and reports
how much of the gate each one held.

**The unit is held requests, not request count.** A request holds the lane from
the moment it reaches the gate until its relay ends -- waiting first, then
generating -- so ``held`` is the time-averaged number of one caller's requests
in that state over the window. It is the quantity the gate's width is measured
in, so the callers' figures sum to the gate's own occupancy and a caller holding
twelve of a twelve-wide gate is visible as exactly that. A count of finished
requests is not: a hundred short catalog reads and one long generation are not
the same load.

**A caller is a coordinator session, or a host when no session was reported.**
Sessions are what dispatch fleets, so they are the unit a share is argued over;
a request with no session is grouped by the address it came from, which is the
only identity the record holds for it. The address is the router's peer, so a
request relayed through an SSH tunnel carries the tunnel's host, not the machine
that issued it. The request record itself carries no user, so this block does
not invent one: a caller that reported no account reads ``unattributed``.

**Where the caller's host can be read, the account that owns its connection
names it instead.** ``caller_hint`` carries the peer's ``host:port``, and
:mod:`imas_ambix.agent.caller_owners` maps that exact connection to the local
account that holds it. The owner is used only for a caller that reported no
account of its own -- a reported account stays the authority -- and it is
published only when the caller passes the map in, so the shared watch document
carries no account name. A map that is absent, stale or could not read the
host leaves the caller ``unknown`` rather than blank, and the block states each
configured host's resolution beside the figures.

**``held_per_run`` is the fan-out a run-counted share cannot see.** The router's
fair share divides capacity in runs, at the lane-wide mean of requests per run.
A run that issues several requests at once -- parallel subagents inside one
worker -- is counted as one run while holding several slots, so a session's held
requests per run is published beside its run count, and ``heaviest_run_held``
names the worst single run.

**``in_service`` is the part of ``held`` that occupied a slot.** ``held``
counts a request from arrival to end, so it includes the time it queued at the
gate, and its total exceeds the width whenever a queue stood. ``in_service``
counts from admission to end: its total over every caller is at most the gate's
width, which makes it the figure comparable with the lane's requests in use.

**The same rows are totalled by account and by project beside the sessions.**
Each request row may carry an ``account`` and a ``project``, which the caller
reports about the identity behind it; the block's ``accounts`` level totals the
window by account and its ``projects`` level by ``(account, project)``. The
builder copies those two keys and infers nothing: a row that reports no account
is totalled under a single ``unattributed`` account, and a row that reports an
account but no project is totalled under ``unattributed`` within that account.
Because every row belongs to exactly one account and to exactly one project of
that account, the accounts sum to the block's ``held`` and an account's projects
sum to that account's own ``held``, so the levels reconcile with the per-session
list rather than restating it.

**Only finished requests are in the record.** A row is written when its request
ends, so a request still waiting or generating at the end of the window is
absent until it finishes; the figures lag the gate by about one request's
lifetime and understate a caller whose requests are all long. Rows the sink
sampled away are scaled back by each kept row's ``sample_fraction``; the peak is
a count of overlapping kept rows and is not scaled.

**The same rows carry a history strip and an outcomes line.** The ``history``
block bins the last half hour into one-minute bins and reports, per bin, the
time-averaged requests held at the gate and the p50 and p95 of the waits of the
requests admitted in it, so a reader sees whether the lane is filling rather
than only where it stands. The ``outcomes`` block counts the last five minutes'
requests by how they ended. The strip reaches back further than the callers'
window, so the three levels are cut from one bounded read of the record's tail
rather than three polls of a file that grows under them; the read and its byte
ceiling are
:func:`~imas_ambix.agent.request_receipts.recent_receipt_rows`. The read opens
over the wider of the callers window and the strip, so a caller asking for a
shorter window than the strip still gets the strip from the same pass, and each
block states whether that read covered the start of its **own** window -- a
five-minute callers block is not left claiming the strip's coverage, nor a
one-minute caller the coverage of half an hour.

Four outcomes partition the window: ``completed``, ``aborted`` and ``failed``
are the record's own status labels, and ``gate_expired`` is a request the router
answered itself after its generation-gate wait ran out. The record carries no
field naming the expiry, so it is read from the two facts that hold together on
such a row and on no other: it was answered by the router (the self-answered
upstream sentinel), and it ended ``failed`` after spending a positive time at
the gate. A request the router refused before any engine was chosen is
self-answered with no gate wait, and one whose caller left while uploading is
``aborted``, so neither is counted as an expiry.
"""

from __future__ import annotations

import os
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

from imas_ambix.agent import caller_owners
from imas_ambix.agent.receipt_bins import inclusive_quantile
from imas_ambix.agent.request_receipts import (
    SELF_ANSWERED_UPSTREAM,
    STATUS_ABORTED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    receipt_interval,
    recent_receipt_rows,
)

#: The trailing window the ``callers`` block describes. Long enough that a
#: session working in bursts is seen at its mean rather than at one burst, and
#: short enough that a wave dispatched a few minutes ago dominates it.
WINDOW_SECONDS = 300.0

#: The trailing window the ``history`` strip covers, in one-minute bins. Long
#: enough that a lane filling up is visible as a trend rather than as the
#: single number the lane document already publishes.
HISTORY_WINDOW_SECONDS = 1800.0

#: The width of one ``history`` bin. One minute is the shortest bin over which
#: the gate's own fair-share window means anything, and thirty of them fit the
#: strip a view can draw on one line.
HISTORY_BIN_SECONDS = 60.0

#: The trailing window the ``outcomes`` line counts over. Short enough to
#: describe the serve as it is now, and the same span as the callers window, so
#: a reader can hold a caller's share beside the outcomes of the same minutes.
OUTCOMES_WINDOW_SECONDS = 300.0

#: The three statuses the record labels a finished request with, and the
#: fourth outcome the record states no label for.
OUTCOME_STATUSES = (STATUS_COMPLETED, STATUS_ABORTED, STATUS_FAILED)
GATE_EXPIRED = "gate_expired"

#: The label the account and project levels carry for a request that reported no
#: account, or an account with no project. Every row written before the request
#: record carried the two keys is unattributed, and the label says what the
#: record holds rather than dropping the request from the totals.
UNATTRIBUTED = "unattributed"

#: What the figures are built from, stated on the block so a reader does not
#: have to know the record's write discipline to read the lag correctly.
BASIS = "finished requests; one still waiting or generating is absent until it ends"


def _isoformat(moment: datetime) -> str:
    return moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _caller_parts(row: dict[str, Any]) -> tuple[str, str]:
    """The peer host and the user agent's product name from ``caller_hint``."""
    hint = str(row.get("caller_hint") or "")
    address, _, agent = hint.partition("|")
    host = address.rsplit(":", 1)[0] if ":" in address else address
    product = agent.split("/", 1)[0].strip()
    return host or "unknown", product or "unknown"


def _caller_connection(row: dict[str, Any]) -> tuple[str, int | None]:
    """The peer host and source port from ``caller_hint``.

    The port is the caller's own socket on its host, which is what the socket
    table there lists and what makes a connection lookup exact. A hint written
    before the port was recorded, or one whose address has no port, answers
    ``None``, and a lookup for it then names nobody rather than guessing.
    """
    hint = str(row.get("caller_hint") or "")
    address, _, _ = hint.partition("|")
    host, separator, port = address.rpartition(":")
    if not separator:
        return address or "unknown", None
    try:
        return (host or "unknown"), int(port)
    except ValueError:
        return (host or "unknown"), None


def _label(value: object) -> str:
    """A row's account or project, or the unattributed label when it holds none."""
    return value.strip() if isinstance(value, str) and value.strip() else UNATTRIBUTED


def _classifier_account(account: str | None) -> str:
    """The account whose work the split calls this project's.

    The caller passes its own login; a standalone builder falls back to the
    environment's, which is the account the watch runs under.
    """
    if account:
        return account
    return os.environ.get("USER") or os.environ.get("LOGNAME") or "unknown"


def _request_identity(
    row: dict[str, Any], viewer: str, owners: dict[str, Any] | None
) -> tuple[bool, str | None]:
    """Whether one request is this project's, and the owner that made it so.
    A request belongs to the project when it carries the project's run or
    session identity, its account is this login, or -- where it reported no
    account -- its connection's owner is this login. The owner is returned
    either way, because a caller with no account is named by it even when it
    names somebody else; the owner only decides the split where the row has no
    account of its own. Every level that splits the load calls this one
    function, so the bar, the detailed rows and the history strip cannot
    disagree about which requests are the project's.
    """
    session = row.get("coordinator_session")
    run_id = row.get("run_id")
    account = _label(row.get("account"))
    owner = None
    if owners is not None and account == UNATTRIBUTED:
        connection_host, connection_port = _caller_connection(row)
        owner = caller_owners.owner_for(owners, connection_host, connection_port)
    is_project = bool(
        (session and str(session).strip())
        or (run_id and str(run_id).strip())
        or account == viewer
        or (owner is not None and owner == viewer)
    )
    return is_project, owner


def _dominant(counts: Counter[str]) -> str:
    """The label a group's rows most often reported, or unattributed for none."""
    return counts.most_common(1)[0][0] if counts else UNATTRIBUTED


def _served_engine(row: dict[str, Any]) -> str | None:
    """The engine that relayed one row, or None for a row the router answered.

    The record names the upstream origin a request was relayed to, and the
    self-answered sentinel for the requests the router answered itself -- a
    catalog read, a refusal, or an expired gate wait. Only the former names an
    engine, so the sentinel is excluded rather than counted as one of the lane's
    engines, which would report a one-engine lane as two.
    """
    upstream = row.get("upstream")
    if not isinstance(upstream, str) or not upstream.strip():
        return None
    if upstream.strip() == SELF_ANSWERED_UPSTREAM:
        return None
    return upstream.strip()


def _engine_label(row: dict[str, Any]) -> str:
    """The engine bucket one row's held time belongs to.

    Every row lands in exactly one bucket so the buckets sum to the caller's
    held figure: a relayed row goes to its upstream, and a row the router
    answered itself goes to the gate engine that held it when the record names
    one and to the self-answered label when it does not.
    """
    engine = _served_engine(row)
    if engine is not None:
        return engine
    gate_engine = row.get("gate_engine")
    if isinstance(gate_engine, str) and gate_engine.strip():
        return gate_engine.strip()
    return SELF_ANSWERED_UPSTREAM


def _served_engines(rows: list[dict[str, Any]]) -> set[str]:
    """The distinct engines *rows* were relayed to."""
    return {
        engine for row in rows if (engine := _served_engine(row)) is not None
    }


def _engine_labels(rows: list[dict[str, Any]]) -> set[str]:
    """Every bucket a row falls in, including the ones no engine served.

    A request the router answered itself belongs to no engine, so it is neither
    dropped from the split nor attributed to one: the split has to account for
    every row, and a request given to an engine it never reached would make the
    split disagree with the total it is a split of.
    """
    return {_engine_label(row) for row in rows}


def _by_engine(counts: dict[str, float]) -> dict[str, float]:
    """One group's held time per engine, heaviest first."""
    return {
        engine: round(value, 2)
        for engine, value in sorted(counts.items(), key=lambda item: -item[1])
    }


def _empty_loads() -> dict[str, dict[str, Any]]:
    """One engine's two load figures, both at zero and awaiting rows.

    A view draws the lane's use as one bar per engine, so each engine carries
    the same pair the whole lane does: this project's in-service time and
    everyone else's, with the wait the others saw.
    """
    return {
        "project": {"in_service": 0.0, "waiting": 0.0, "requests": 0.0},
        "other": {
            "in_service": 0.0,
            "waiting": 0.0,
            "requests": 0.0,
            "longest_wait_s": None,
        },
    }


def _load_fields(load: dict[str, Any]) -> dict[str, Any]:
    """One load figure as it is published: rounded, with the wait as seconds."""
    out = {key: round(value, 2) for key, value in load.items()
           if key != "longest_wait_s"}
    if "longest_wait_s" in load:
        longest = load["longest_wait_s"]
        out["longest_wait_s"] = (
            round(longest, 1) if longest is not None else None
        )
    return out


def _tally(entry: dict[str, Any], session: str | None, run_id: str | None) -> None:
    """Count one row's session and run into a level's totals."""
    if session:
        entry["sessions"].add(session)
    if run_id:
        entry["runs"].add(run_id)


def _mean_gate_wait(entry: dict[str, Any]) -> float | None:
    return (
        round(entry["gate_wait_sum"] / entry["gate_wait_count"], 1)
        if entry["gate_wait_count"]
        else None
    )


def _share(held: float, total_held: float) -> float | None:
    return round(held / total_held, 3) if total_held > 0 else None


def _account_rows(
    accounts: dict[tuple[str, str | None], dict[str, Any]],
    total_held: float,
    *,
    multi: bool = False,
) -> list[dict[str, Any]]:
    """One entry per account: its sessions, runs, held and share of the gate.

    An entry whose account reported nothing carries the owner that names it,
    so the row can be recognised as this project's work by the connection that
    carried it as well as by a declared account.
    """
    rows: list[dict[str, Any]] = []
    for entry in accounts.values():
        runs = len(entry["runs"])
        row: dict[str, Any] = {
            "account": entry["account"],
            "sessions": len(entry["sessions"]),
            "runs": runs,
            "held": round(entry["held"], 2),
            "in_service": round(entry["in_service"], 2),
            "held_per_run": round(entry["held"] / runs, 2) if runs else None,
            "mean_gate_wait_s": _mean_gate_wait(entry),
            "share": _share(entry["held"], total_held),
            "is_project": entry["other_weight"] == 0.0,
        }
        if entry.get("owner") is not None:
            row["owner"] = entry["owner"]
        if multi:
            row["held_by_engine"] = _by_engine(entry["held_by_engine"])
        if entry["account"] == UNATTRIBUTED:
            row["hosts"] = sorted(entry["hosts"])
        rows.append(row)
    rows.sort(key=lambda row: (-row["held"], row["account"]))
    return rows


def _project_rows(
    projects: dict[tuple[str, str | None, str, bool], dict[str, Any]],
    *,
    multi: bool = False,
) -> list[dict[str, Any]]:
    """One entry per ``(account, owner, project, is_project)``.

    Each carries its sessions, runs, held time and mean gate wait.
    """
    rows: list[dict[str, Any]] = []
    for entry in projects.values():
        runs = len(entry["runs"])
        rows.append(
            {
                "account": entry["account"],
                "project": entry["project"],
                "sessions": len(entry["sessions"]),
                "runs": runs,
                "held": round(entry["held"], 2),
                "in_service": round(entry["in_service"], 2),
                "held_per_run": round(entry["held"] / runs, 2) if runs else None,
                "mean_gate_wait_s": _mean_gate_wait(entry),
                "is_project": entry["other_weight"] == 0.0,
            }
        )
        if entry.get("owner") is not None:
            rows[-1]["owner"] = entry["owner"]
        if multi:
            rows[-1]["held_by_engine"] = _by_engine(entry["held_by_engine"])
    rows.sort(key=lambda row: (-row["held"], row["account"], row["project"]))
    return rows


def _weight(row: dict[str, Any]) -> float:
    """How many offered requests one kept row stands for."""
    fraction = row.get("sample_fraction")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        return 1.0
    return 1.0 / fraction if 0.0 < fraction <= 1.0 else 1.0


def _overlap(start: float, end: float, low: float, high: float) -> float:
    return max(0.0, min(end, high) - max(start, low))


def _peak(spans: list[tuple[float, float]]) -> int:
    """The most spans open at once; an end and a start that touch do not overlap."""
    events = sorted(
        [(start, 1) for start, _ in spans] + [(end, -1) for _, end in spans]
    )
    current = peak = 0
    for _, step in events:
        current += step
        peak = max(peak, current)
    return peak


def callers_block(
    directory: str | Path,
    *,
    now: datetime | None = None,
    window_seconds: float = WINDOW_SECONDS,
    owners: dict[str, Any] | None = None,
    account: str | None = None,
) -> dict[str, Any]:
    """The ``callers`` block: each caller's share of the gate over the window.

    *directory* holds the router's request record -- the legacy
    ``requests.jsonl`` and any day files beside the lane document. A directory
    with no record, or a record that cannot be parsed, yields an ``unavailable``
    block naming why rather than an empty list a reader would take for an idle
    lane.

    *owners* is a page of the caller-owner map, when the caller has one. Passing
    it adds the account that owns each unattributed caller's connection and the
    map's per-host standing to the block; omitting it leaves the block exactly
    as it was, so a document shared with other users carries no account name.
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    span_seconds = _read_span(window_seconds)
    try:
        rows, reached = _record_tail(directory, moment, span_seconds)
    except (OSError, ValueError) as error:
        return _unavailable_block(moment, window_seconds, detail=str(error))
    return _callers_from_rows(
        rows,
        covered=_window_covered(rows, moment, window_seconds, reached=reached),
        moment=moment,
        window_seconds=window_seconds,
        owners=owners,
        account=account,
    )


def record_blocks(
    directory: str | Path,
    *,
    now: datetime | None = None,
    owners: dict[str, Any] | None = None,
    account: str | None = None,
    owners_from_rows: Callable[[list[dict[str, Any]]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The ``callers``, ``history`` and ``outcomes`` blocks from one read.

    The three describe one stretch of the router's request record at three
    grains -- who held the gate over five minutes, what the gate held minute by
    minute over thirty, and how many requests ended each way over five -- so
    they are built together from a single bounded read of the record's tail. A
    document builder calls this rather than the blocks separately, so one poll
    costs one pass over a file the router is appending to.

    *owners_from_rows* builds the caller-owner page from the rows of that same
    read, for a publisher that has to choose which hosts to read from the
    record itself. Passing it rather than *owners* is what keeps such a
    publisher to one read of the record: the page is built here, after the
    rows are in hand, and handed straight to the ``callers`` block.
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    span_seconds = _read_span(WINDOW_SECONDS)
    try:
        rows, reached = _record_tail(directory, moment, span_seconds)
    except (OSError, ValueError) as error:
        detail = str(error)
        return {
            "callers": _unavailable_block(moment, WINDOW_SECONDS, detail=detail),
            "history": _history_unavailable(moment, detail),
            "outcomes": _unavailable_block(
                moment, OUTCOMES_WINDOW_SECONDS, detail=detail
            ),
        }
    if owners is None and owners_from_rows is not None:
        owners = owners_from_rows(rows)
    return {
        "callers": _callers_from_rows(
            rows,
            covered=_window_covered(
                rows, moment, WINDOW_SECONDS, reached=reached
            ),
            moment=moment,
            window_seconds=WINDOW_SECONDS,
            owners=owners,
            account=account,
        ),
        "history": _history_from_rows(
            rows,
            moment,
            covered=_window_covered(
                rows, moment, HISTORY_WINDOW_SECONDS, reached=reached
            ),
            owners=owners,
            account=account,
        ),
        "outcomes": _outcomes_from_rows(
            rows,
            moment,
            covered=_window_covered(
                rows, moment, OUTCOMES_WINDOW_SECONDS, reached=reached
            ),
        ),
    }


def _record_tail(
    directory: str | Path, moment: datetime, span_seconds: float
) -> tuple[list[dict[str, Any]], bool]:
    """One bounded read of the record's tail, open over *span_seconds*.

    The read is bounded by
    :data:`~imas_ambix.agent.request_receipts.RECENT_TAIL_MAX_BYTES`, because
    the document is polled while the record grows. The flag it returns says
    whether this read reached its own start, which is a different question from
    whether it covered any one level's window: see :func:`_window_covered`.
    """
    return recent_receipt_rows(
        Path(directory), since=moment - timedelta(seconds=span_seconds)
    )


def _read_span(window_seconds: float) -> float:
    """How far back a read must reach to serve a caller asking for its window.

    The history strip is cut from the same read as the callers level, so the
    read opens over whichever of the two windows is wider, and a caller asking
    for a window narrower than the strip still gets the strip from the same
    single pass.
    """
    return max(window_seconds, HISTORY_WINDOW_SECONDS)


def _window_covered(
    rows: list[dict[str, Any]],
    moment: datetime,
    window_seconds: float,
    *,
    reached: bool,
) -> bool:
    """Whether the read covered the whole of *window_seconds*, not another's.

    A level's own window decides its flag, so a caller asking for a minute is
    not told its figures describe half an hour. The read's *reached* flag
    answers the question for the span it was opened over, which covers every
    window no wider than that span; a cut read still covers a narrower window
    when the rows it did return reach back past that window's start, because
    the rows of a cut read are a contiguous suffix of the record.
    """
    if reached:
        return True
    opened = (moment - timedelta(seconds=window_seconds)).timestamp()
    ended = [interval[2] for row in rows if (interval := receipt_interval(row))]
    return bool(ended) and min(ended) <= opened


def publish_callers_document(
    directory: str | Path,
    *,
    router_origin: str,
    document_path: str | Path | None = None,
    map_path: str | Path | None = None,
    hosts: Sequence[str] | None = None,
    now: datetime | None = None,
    account: str | None = None,
    life_seconds: float = caller_owners.DEFAULT_LIFE_SECONDS,
    timeout: float = caller_owners.DEFAULT_READ_TIMEOUT_SECONDS,
    run: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    resolve_user: Callable[[int], str] = caller_owners._user_name,
) -> dict[str, Any]:
    """Refresh the connection-owner map, then publish the callers document.

    The map is refreshed before it is read, so the owners a publication states
    are the ones holding the connections open at that publication, not the
    ones open when some earlier command last ran. A publisher that runs more
    often than once per lifetime therefore never leaves a reader an expired
    page, and the freshness is a property of publishing rather than of a
    separate step somebody has to remember.

    The cost of a publication is one short read per host in *hosts*, bounded by
    *timeout*; the read is the publisher's own short-lived child, so nothing
    survives the cycle that asked for it. When *hosts* is omitted the
    configured list is used, and when that is unset the hosts the request
    record names as callers are used, so an unconfigured lane still reads the
    hosts that actually called it. Every host in the chosen list is written to
    the map, read or unread with its reason.

    The three request-record blocks come from one bounded read of the record's
    tail -- the same read that chooses hosts when none is configured -- and the
    document is written private beside the map. The refreshed page and the
    written path are returned with the document so a caller can report the
    map's standing without reading it back.
    """
    moment = (now or datetime.now(UTC)).astimezone(UTC)
    router_host, router_port = caller_owners.parse_origin(router_origin)

    def refresh_map(chosen: Sequence[str]) -> dict[str, Any]:
        return caller_owners.refresh(
            chosen,
            router_host=router_host,
            router_port=router_port,
            path=map_path,
            now=moment,
            life_seconds=life_seconds,
            timeout=timeout,
            run=run,
            resolve_user=resolve_user,
        )

    page: dict[str, Any] | None = None

    def map_page(rows: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal page
        chosen = (
            tuple(hosts) if hosts is not None else caller_owners.configured_hosts()
        )
        if not chosen:
            chosen = caller_owners.client_hosts(rows)
        page = refresh_map(chosen)
        return page

    blocks = record_blocks(
        directory, now=moment, account=account, owners_from_rows=map_page
    )
    if page is None:
        # The record could not be read, so it cannot name the hosts; the map
        # still stands for whatever hosts are configured or were named.
        page = refresh_map(
            tuple(hosts) if hosts is not None else caller_owners.configured_hosts()
        )
    document: dict[str, Any] = {
        "generated_at": _isoformat(moment),
        "callers": blocks["callers"],
        "history": blocks["history"],
        "outcomes": blocks["outcomes"],
    }
    written = caller_owners.write_document(document_path, document)
    return {"map": page, "document": document, "path": written}


def _unavailable_block(
    moment: datetime, window_seconds: float, *, detail: str
) -> dict[str, Any]:
    """A block that could not be built, naming what stopped it."""
    opened = moment - timedelta(seconds=window_seconds)
    return {
        "state": "unavailable",
        "window_seconds": window_seconds,
        "window_start": _isoformat(opened),
        "window_end": _isoformat(moment),
        "detail": f"request record unreadable: {detail}",
    }


def _history_unavailable(moment: datetime, detail: str) -> dict[str, Any]:
    block = _unavailable_block(moment, HISTORY_WINDOW_SECONDS, detail=detail)
    block["bin_seconds"] = HISTORY_BIN_SECONDS
    block["bins"] = []
    return block


def _callers_from_rows(
    rows: list[dict[str, Any]],
    *,
    covered: bool,
    moment: datetime,
    window_seconds: float,
    owners: dict[str, Any] | None = None,
    account: str | None = None,
) -> dict[str, Any]:
    """The callers level, from rows already read.

    ``account`` is the login whose work counts as this project's. A request
    belongs to the project when it carries the project's run or session
    identity, or its account (or, through ``owners``, its connection's owner)
    is that login; every other request, the unnamed included, is other load.
    The two totals are published as ``project_load`` and ``other_load`` so a
    view draws the lane's use as one bar split between the project and
    everyone else, and the detailed levels carry an ``is_project`` flag so
    nothing another user did is drawn as a row.
    """
    viewer = _classifier_account(account)
    opened = moment - timedelta(seconds=window_seconds)
    low, high = opened.timestamp(), moment.timestamp()
    block: dict[str, Any] = {
        "state": "unavailable",
        "window_seconds": window_seconds,
        "window_start": _isoformat(opened),
        "window_end": _isoformat(moment),
        "basis": BASIS,
    }
    block["covered"] = covered
    # The per-engine split is published only when the record shows more than
    # one engine, so a one-engine lane's block carries exactly the keys it
    # carried before the engine dimension existed. A reader of a single-engine
    # document sees no new field, which is what makes the dimension cost it
    # nothing.
    multi = len(_served_engines(rows)) > 1

    project_load: dict[str, float] = {
        "in_service": 0.0, "waiting": 0.0, "requests": 0.0,
    }
    other_load: dict[str, Any] = {
        "in_service": 0.0, "waiting": 0.0, "requests": 0.0,
        "longest_wait_s": None,
    }
    engine_loads: dict[str, dict[str, dict[str, Any]]] = {}
    groups: dict[tuple[str, str], dict[str, Any]] = {}
    spans: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    run_held: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: defaultdict(float)
    )
    # An account entry is keyed by the account reported and, where none was,
    # by the connection's owner, so a bucket holding both a resolved caller
    # and one the map could not name does not drop the one that is this
    # project's.
    accounts: dict[tuple[str, str | None], dict[str, Any]] = {}
    # A project entry is keyed by whether its rows are this project's as well
    # as by the reported account, owner and project. Two callers that report
    # nothing else look identical here, so without that term a caller this
    # project owns by its session or its connection would be merged into the
    # unattributed bucket of everyone else's load.
    projects: dict[tuple[str, str | None, str, bool], dict[str, Any]] = {}
    for row in rows:
        interval = receipt_interval(row)
        if interval is None:
            continue
        arrived, admitted, ended = interval
        if ended < low or arrived > high:
            continue
        session = row.get("coordinator_session")
        run_id = row.get("run_id")
        account = _label(row.get("account"))
        project = _label(row.get("project"))
        host, product = _caller_parts(row)
        is_project, owner = _request_identity(row, viewer, owners)
        key = ("session", session) if session else ("host", host)
        group = groups.setdefault(
            key,
            {
                "session": session or None,
                "hosts": set(),
                "clients": set(),
                "runs": set(),
                "account_counts": Counter(),
                "project_counts": Counter(),
                "user_counts": Counter(),
                "requests": 0.0,
                "held": 0.0,
                "in_service": 0.0,
                "waiting": 0.0,
                "gate_wait_sum": 0.0,
                "gate_wait_count": 0.0,
                "prompt_tokens": 0.0,
                "completion_tokens": 0.0,
                "held_by_engine": defaultdict(float),
                "project_weight": 0.0,
                "other_weight": 0.0,
            },
        )
        weight = _weight(row)
        group["hosts"].add(host)
        group["clients"].add(product)
        group["account_counts"][account] += weight
        group["project_counts"][project] += weight
        if owners is not None and account == UNATTRIBUTED:
            group["user_counts"][owner or caller_owners.UNKNOWN_USER] += weight
        held = weight * _overlap(arrived, ended, low, high) / window_seconds
        group["held"] += held
        # The part of the same interval spent admitted. Only this part occupies
        # one of the gate's slots, so only this sums to at most the width.
        serving = weight * _overlap(admitted, ended, low, high) / window_seconds
        group["in_service"] += serving
        engine = _engine_label(row)
        group["held_by_engine"][engine] += held
        queued = weight * _overlap(arrived, admitted, low, high) / window_seconds
        group["waiting"] += queued
        side = "project_weight" if is_project else "other_weight"
        group[side] += weight
        load = project_load if is_project else other_load
        load["in_service"] += serving
        load["waiting"] += queued
        engine_load = engine_loads.setdefault(engine, _empty_loads())[
            "project" if is_project else "other"
        ]
        engine_load["in_service"] += serving
        engine_load["waiting"] += queued
        if run_id:
            group["runs"].add(run_id)
            run_held[key][run_id] += held
        spans[key].append((max(arrived, low), min(ended, high)))
        owner_key = owner if account == UNATTRIBUTED else None
        account_entry = accounts.setdefault(
            (account, owner_key),
            {
                "account": account,
                "owner": owner_key,
                "hosts": set(),
                "sessions": set(),
                "runs": set(),
                "held": 0.0,
                "in_service": 0.0,
                "gate_wait_sum": 0.0,
                "gate_wait_count": 0.0,
                "held_by_engine": defaultdict(float),
                "project_weight": 0.0,
                "other_weight": 0.0,
            },
        )
        project_entry = projects.setdefault(
            (account, owner_key, project, is_project),
            {
                "account": account,
                "owner": owner_key,
                "project": project,
                "sessions": set(),
                "runs": set(),
                "held": 0.0,
                "in_service": 0.0,
                "gate_wait_sum": 0.0,
                "gate_wait_count": 0.0,
                "held_by_engine": defaultdict(float),
                "project_weight": 0.0,
                "other_weight": 0.0,
            },
        )
        for entry in (account_entry, project_entry):
            entry["held"] += held
            entry["in_service"] += serving
            entry["held_by_engine"][engine] += held
            entry[side] += weight
            _tally(entry, session, run_id)
        if account == UNATTRIBUTED:
            account_entry["hosts"].add(host)
        if low <= admitted <= high:
            group["requests"] += weight
            group["gate_wait_sum"] += weight * (admitted - arrived)
            group["gate_wait_count"] += weight
            load["requests"] += weight
            engine_load["requests"] += weight
            if not is_project:
                wait = admitted - arrived
                longest = other_load["longest_wait_s"]
                if longest is None or wait > longest:
                    other_load["longest_wait_s"] = wait
                engine_longest = engine_load["longest_wait_s"]
                if engine_longest is None or wait > engine_longest:
                    engine_load["longest_wait_s"] = wait
            for entry in (account_entry, project_entry):
                entry["gate_wait_sum"] += weight * (admitted - arrived)
                entry["gate_wait_count"] += weight
            for name in ("prompt_tokens", "completion_tokens"):
                value = row.get(name)
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    group[name] += weight * value

    total_held = sum(group["held"] for group in groups.values())
    callers = []
    for key, group in groups.items():
        runs = len(group["runs"])
        heaviest = max(run_held[key].values(), default=None)
        callers.append(
            {
                "session": group["session"],
                "hosts": sorted(group["hosts"]),
                "clients": sorted(group["clients"]),
                "account": _dominant(group["account_counts"]),
                "project": _dominant(group["project_counts"]),
                "runs": runs,
                "requests": round(group["requests"], 1),
                "held": round(group["held"], 2),
                "in_service": round(group["in_service"], 2),
                "waiting": round(group["waiting"], 2),
                "held_per_run": round(group["held"] / runs, 2) if runs else None,
                "heaviest_run_held": round(heaviest, 2)
                if heaviest is not None
                else None,
                "peak": _peak(spans[key]),
                "mean_gate_wait_s": (
                    round(group["gate_wait_sum"] / group["gate_wait_count"], 1)
                    if group["gate_wait_count"]
                    else None
                ),
                "prompt_tokens": round(group["prompt_tokens"]),
                "completion_tokens": round(group["completion_tokens"]),
                "share": round(group["held"] / total_held, 3)
                if total_held > 0
                else None,
                "is_project": group["other_weight"] == 0.0,
            }
        )
        if owners is not None:
            if _dominant(group["account_counts"]) == UNATTRIBUTED:
                counts = group["user_counts"]
                callers[-1]["user"] = (
                    counts.most_common(1)[0][0]
                    if counts
                    else caller_owners.UNKNOWN_USER
                )
                if len(counts) > 1:
                    callers[-1]["users"] = sorted(counts)
            else:
                # The row reported an account, which is the authority: the
                # connection's local owner is not consulted over it.
                callers[-1]["user"] = None
        if multi:
            callers[-1]["held_by_engine"] = _by_engine(group["held_by_engine"])
            callers[-1]["engine"] = next(
                iter(callers[-1]["held_by_engine"]), None
            )
    callers.sort(key=lambda caller: (-caller["held"], -caller["requests"]))
    accounts_rows = _account_rows(accounts, total_held, multi=multi)
    projects_rows = _project_rows(projects, multi=multi)
    block.update(
        state="measured",
        held=round(total_held, 2),
        project_load={
            "in_service": round(project_load["in_service"], 2),
            "waiting": round(project_load["waiting"], 2),
            "requests": round(project_load["requests"], 2),
        },
        other_load={
            "in_service": round(other_load["in_service"], 2),
            "waiting": round(other_load["waiting"], 2),
            "requests": round(other_load["requests"], 2),
            "longest_wait_s": (
                round(other_load["longest_wait_s"], 1)
                if other_load["longest_wait_s"] is not None
                else None
            ),
        },
        load_by_engine=[
            {
                "engine": engine,
                "project": _load_fields(loads["project"]),
                "other": _load_fields(loads["other"]),
            }
            for engine, loads in sorted(engine_loads.items())
        ],
        accounts=accounts_rows,
        projects=projects_rows,
        callers=callers,
    )
    if multi:
        block["engines"] = sorted(_engine_labels(rows))
    if owners is not None:
        # Every configured host's resolution, so a caller reading "unknown"
        # beside a host can tell a host that was read and found nothing from one
        # that could not be read at all.
        block["owners"] = caller_owners.host_report(owners)
    return block


def _gate_expired(row: dict[str, Any]) -> bool:
    """Whether one row records a request whose generation-gate wait ran out.

    The router answers an expired wait itself, so the row carries the
    self-answered upstream sentinel, and it ends ``failed`` after a positive
    wait. Those three together separate it from the other requests the router
    answers without relaying: a refusal before any engine was chosen is
    self-answered with no gate wait, and a caller that left while its request
    waited or uploaded records as ``aborted``.
    """
    if row.get("upstream") != SELF_ANSWERED_UPSTREAM:
        return False
    if row.get("status") != STATUS_FAILED:
        return False
    wait = row.get("gate_wait_s")
    if isinstance(wait, bool) or not isinstance(wait, (int, float)):
        return False
    return wait > 0.0


def _bin_percentile(values: list[float], fraction: float) -> float | None:
    """The *fraction* quantile of a bin's waits, in seconds, or None for none.

    The interpolation is :func:`~imas_ambix.agent.receipt_bins.inclusive_quantile`,
    which is the repository's one quantile; a bin waits report in tenths of a
    second, and a bin that admitted nobody reports no figure at all rather than
    zero, because a bin nobody had to wait in is a different fact from a bin
    nobody used.
    """
    if not values:
        return None
    return round(inclusive_quantile(tuple(values), fraction), 1)


def _history_from_rows(
    rows: list[dict[str, Any]], moment: datetime, covered: bool,
    account: str | None = None,
    owners: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The ``history`` strip: one-minute bins over the last half hour.

    A bin's ``occupancy`` is the same quantity the callers block publishes as
    ``held`` -- the time-averaged requests at the gate, waiting or generating --
    so it exceeds the lane's width whenever a queue stood. ``in_service`` is
    the admitted part of it, which is what fills the gate's slots and is the
    figure to read against the width. ``gate_wait_p50_s`` and
    ``gate_wait_p95_s`` describe the waits
    of the requests admitted inside that bin, and are None for a bin that
    admitted none: a bin nobody had to wait in is a different fact from a bin
    nobody used.
    """
    block: dict[str, Any] = {
        "state": "unavailable",
        "window_seconds": HISTORY_WINDOW_SECONDS,
        "window_start": _isoformat(moment - timedelta(seconds=HISTORY_WINDOW_SECONDS)),
        "window_end": _isoformat(moment),
        "bin_seconds": HISTORY_BIN_SECONDS,
        "covered": covered,
        "bins": [],
    }
    if not rows:
        block["reason"] = "no rows in the trailing window"
        return block
    end = moment.timestamp()
    count = int(round(HISTORY_WINDOW_SECONDS / HISTORY_BIN_SECONDS))
    edges = [end - (count - index) * HISTORY_BIN_SECONDS for index in range(count + 1)]
    held = [0.0] * count
    serving = [0.0] * count
    admitted = [0.0] * count
    project_serving = [0.0] * count
    other_serving = [0.0] * count
    waits: list[list[float]] = [[] for _ in range(count)]
    viewer = _classifier_account(account)
    multi = len(_served_engines(rows)) > 1
    engine_held: dict[str, list[float]] = defaultdict(lambda: [0.0] * count)
    engine_serving: dict[str, list[float]] = defaultdict(lambda: [0.0] * count)
    engine_waits: dict[str, list[list[float]]] = defaultdict(
        lambda: [[] for _ in range(count)]
    )
    for row in rows:
        interval = receipt_interval(row)
        if interval is None:
            continue
        arrived, admitted_at, ended = interval
        weight = _weight(row)
        engine = _engine_label(row) if multi else None
        is_project, _owner = _request_identity(row, viewer, owners)
        for index in range(count):
            low, high = edges[index], edges[index + 1]
            share = weight * _overlap(arrived, ended, low, high) / HISTORY_BIN_SECONDS
            held[index] += share
            served = (
                weight * _overlap(admitted_at, ended, low, high) / HISTORY_BIN_SECONDS
            )
            serving[index] += served
            if is_project:
                project_serving[index] += served
            else:
                other_serving[index] += served
            if engine is not None:
                engine_held[engine][index] += share
                engine_serving[engine][index] += served
            if low <= admitted_at < high:
                admitted[index] += weight
                waits[index].append(admitted_at - arrived)
                if engine is not None:
                    engine_waits[engine][index].append(admitted_at - arrived)
    block["bins"] = _bin_rows(
        edges, held, serving, admitted, waits,
        project_serving=project_serving, other_serving=other_serving,
    )
    block["state"] = "measured"
    if multi:
        block["engines"] = [
            {
                "engine": engine,
                "bins": _bin_rows(
                    edges, engine_held[engine], engine_serving[engine],
                    [0.0] * count, engine_waits[engine],
                ),
            }
            for engine in sorted(
                engine_held, key=lambda name: -sum(engine_held[name])
            )
        ]
    if not covered:
        block["reason"] = "the read stopped at the record's byte ceiling"
    return block


def _bin_rows(
    edges: list[float],
    held: list[float],
    serving: list[float],
    admitted: list[float],
    waits: list[list[float]],
    *,
    project_serving: list[float] | None = None,
    other_serving: list[float] | None = None,
) -> list[dict[str, Any]]:
    """One entry per history bin, from its accumulated figures.

    ``project_serving`` and ``other_serving`` split each bin's in-service
    figure between this project's work and everyone else's, so the strip that
    draws them keeps the same two-colour split the use bar carries.
    """
    split = project_serving is not None and other_serving is not None
    rows = []
    for index in range(len(edges) - 1):
        row: dict[str, Any] = {
            "start": _isoformat(datetime.fromtimestamp(edges[index], UTC)),
            "end": _isoformat(datetime.fromtimestamp(edges[index + 1], UTC)),
            "occupancy": round(0.0 if held[index] is None else held[index], 2),
            "in_service": round(serving[index], 2),
            "requests": round(admitted[index], 1),
            "gate_wait_p50_s": _bin_percentile(waits[index], 0.5),
            "gate_wait_p95_s": _bin_percentile(waits[index], 0.95),
        }
        if split:
            row["project_in_service"] = round(project_serving[index], 2)
            row["other_in_service"] = round(other_serving[index], 2)
        rows.append(row)
    return rows


def _outcomes_from_rows(
    rows: list[dict[str, Any]], moment: datetime, covered: bool
) -> dict[str, Any]:
    """The ``outcomes`` line: how the last five minutes' requests ended.

    Counted by when each request ended, which is when its row was written, so
    the line describes work that finished rather than work still in flight. The
    four figures partition the rows: a request the router answered itself after
    its gate wait ran out is counted as a gate expiry and not also as a
    failure, which would count one request twice.
    """
    opened = moment - timedelta(seconds=OUTCOMES_WINDOW_SECONDS)
    low, high = opened.timestamp(), moment.timestamp()
    counts = dict.fromkeys((*OUTCOME_STATUSES, GATE_EXPIRED), 0.0)
    per_engine: dict[str, dict[str, float]] = defaultdict(
        lambda: dict.fromkeys((*OUTCOME_STATUSES, GATE_EXPIRED), 0.0)
    )
    multi = len(_served_engines(rows)) > 1
    seen = False
    for row in rows:
        interval = receipt_interval(row)
        if interval is None:
            continue
        ended = interval[2]
        if ended < low or ended > high:
            continue
        seen = True
        weight = _weight(row)
        engine = _engine_label(row) if multi else None
        if _gate_expired(row):
            outcome = GATE_EXPIRED
        elif row.get("status") in counts:
            outcome = row["status"]
        else:
            continue
        counts[outcome] += weight
        if engine is not None:
            per_engine[engine][outcome] += weight
    block: dict[str, Any] = {
        "state": "unavailable",
        "window_seconds": OUTCOMES_WINDOW_SECONDS,
        "window_start": _isoformat(opened),
        "window_end": _isoformat(moment),
        "covered": covered,
    }
    if not seen:
        block["reason"] = "no request ended in the trailing window"
        return block
    block["state"] = "measured"
    block.update({name: round(total, 1) for name, total in counts.items()})
    if multi:
        block["by_engine"] = [
            {
                "engine": engine,
                **{name: round(total, 1) for name, total in per_engine[engine].items()},
            }
            for engine in sorted(
                per_engine, key=lambda name: -sum(per_engine[name].values())
            )
        ]
    if not covered:
        block["reason"] = "the read stopped at the record's byte ceiling"
    return block
