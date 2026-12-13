"""ASGI routing for native model-serving protocols and bounded generation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import sys
import time
import zlib
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from fractions import Fraction
from typing import TYPE_CHECKING, Any, Protocol

import aiohttp

from imas_ambix.agent.lane import (
    LaneCapacity,
    availability_percent,
    engine_headroom,
    lane_headroom,
)
from imas_ambix.agent.lane_utilisation import (
    DEFAULT_HOUR_SECONDS,
    DEFAULT_MARGIN,
    RequestInterval,
    capacity_from_offered_load,
    percentile_or_none,
    utilisation_block,
)
from imas_ambix.agent.request_receipts import (
    DEFAULT_MAX_ROWS_PER_S,
    DEFAULT_WINDOW_S,
    RECEIPTS_FILENAME,
    SELF_ANSWERED_UPSTREAM,
    STATUS_ABORTED,
    STATUS_COMPLETED,
    STATUS_FAILED,
    RequestReceiptSink,
    StreamAccounting,
    caller_identity,
    identity_from_headers,
)
from imas_ambix.agent.tool_input_markup import (
    ToolInputMarkupGuard,
    ToolInputWatch,
    markup_event,
    messages_turn_key,
)
from imas_ambix.agent.vllm_catalog import validate_catalog_metadata

AsgiMessage = dict[str, Any]
Receive = Callable[[], Awaitable[AsgiMessage]]
Send = Callable[[AsgiMessage], Awaitable[None]]
if TYPE_CHECKING:
    from pathlib import Path

logger = logging.getLogger(__name__)

# The receipt sampling ceiling is a bound, and a bound that lives only in an
# invocation is one a launch eventually omits -- after which the value in force
# is a source default nobody reasoned about and nothing reports. Naming it in
# the environment lets a full-fidelity campaign raise it or remove it
# (``inf`` keeps every row) without editing source, and the value in force is
# logged when the sink is built. A value that is not a positive number is a
# launch error rather than a silent fallback to the default: a record sampled at
# a rate the operator did not choose reads as complete and is not.
RECEIPT_MAX_ROWS_PER_S_ENV = "AMBIX_ROUTER_RECEIPT_MAX_ROWS_PER_S"
RECEIPT_WINDOW_S_ENV = "AMBIX_ROUTER_RECEIPT_WINDOW_S"

GATE_FILENAME = "router-gate.json"
# The gate's control file is operator input, not a published observation, so its
# location is named explicitly rather than inferred from wherever the lane
# document happens to publish. A path derived from the lane document moves
# silently the day the lane moves, which is how one operator's control input
# came to sit beside a 19 MB request log in a world-readable directory.
# Resolution order is the command-line path, then this environment variable,
# then the site control path in the group-owned control directory, then the lane
# document's sibling -- the last kept so a deployment that names neither keeps
# taking control from exactly where it does today.
GATE_PATH_ENV = "AMBIX_ROUTER_GATE_PATH"
# The width a router admits when it can read no gate file. It is the ceiling
# past which prefill contention costs more than the extra streams return, so a
# lost or unreadable control file narrows the lane to the safe width rather
# than widening it past what the operator last set.
DEFAULT_GENERATION_WIDTH = 12
DEFAULT_GENERATION_WAIT_SECONDS = 300.0
# How long a request pinned to one engine waits at that engine's queue before it
# is placed elsewhere. The pin exists to keep a session's prompt prefix in one
# engine's cache, so it is worth a short wait and no more: the projection study
# measured 96.8% of prompt tokens served from cache, and a turn re-prefilled on
# the other engine costs about 120,000 tokens instead of about 3,700. Thirty
# seconds is longer than a busy engine takes to free a slot and far shorter than
# the queue wait the gate itself allows.
DEFAULT_FAILOVER_WAIT_SECONDS = 30.0
GENERATION_RETRY_AFTER_SECONDS = 5
# A shutdown signal stops admission and answers the FIFO before uvicorn tears
# the process down. Without that, requests the gate is holding die as dropped
# connections -- which a client does not retry -- rather than as the 529 the
# wait bound already produces. The grace afterwards bounds how long a relay
# already streaming may take to finish; it is a launch default rather than an
# invocation argument, because a bound a launch can forget is one that silently
# becomes "wait forever", which is the state this release exists to end.
DEFAULT_GRACEFUL_SHUTDOWN_SECONDS = 30.0
SHUTDOWN_REASON = "router shutdown"
_GATE_CONFIG_REFRESH_SECONDS = 1.0
# A pause can end the relays already in flight instead of waiting for the
# longest turn to finish. The cut is a property of a pause, never a mode on its
# own: cutting with no pause would end each relay at the moment it was admitted,
# so ``cut`` is honoured only while ``paused`` holds. The two forms answer the
# cut client stream differently -- ``close`` drops the connection with no
# terminal chunk, which a streaming client retries as a streaming request, and the
# ``error`` form writes an SSE overloaded_error frame and ends the stream for
# clients that need an explicit signal. Both cancel the upstream request, so the
# engine aborts it rather than finishing a generation nobody will read.
GATE_CUT_FORMS = ("close", "error")
DEFAULT_GATE_CUT_FORM = "close"
# Each firing, pass-through and recognised retry appends one line here, beside
# the request receipts, so a census counts firings from a record a reader can
# reopen rather than from a log nobody kept.
TOOL_INPUT_MARKUP_LOG = "tool-input-markup.jsonl"
# The cut is discovered by polling the same gate file the rest of the settings
# come from, so an operator edit reaches a relay already streaming without
# anyone holding a handle to it. This interval bounds how long an in-flight
# relay can survive a cut that has already been written.
_CUT_POLL_SECONDS = 0.2


def _turn_key_from_body(body: bytes) -> str:
    """The turn key for a request body: the digest of its messages array."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    return messages_turn_key(payload)


def _cut_error_frame() -> bytes:
    """One Anthropic SSE error event carrying an overloaded_error."""
    payload = {
        "type": "error",
        "error": {
            "type": "overloaded_error",
            "message": "generation cut by an operator pause; retry the request",
        },
    }
    return b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n"


def _cut_overload_body() -> bytes:
    """The retryable overload answer for a relay cut before its upstream answered.

    A relay is answered whole here rather than truncated because nothing has
    been handed to the caller yet: the cut won the race against the upstream
    response, so there is no stream to end and no partial body to complete. The
    shape is the gate's own wait expiry -- 529 with a short Retry-After -- so a
    client that honours it re-sends the same turn, which lands in the paused
    FIFO where resume admits it in arrival order.
    """
    return json.dumps(
        {
            "type": "error",
            "error": {
                "type": "overloaded_error",
                "message": "generation cut by an operator pause; retry the request",
            },
        },
        separators=(",", ":"),
    ).encode()


async def _open_upstream(
    session: aiohttp.ClientSession,
    method: str,
    target: str,
    body: bytes,
    headers: list[tuple[str, str]],
) -> aiohttp.ClientResponse:
    """Await the upstream's response, so the wait for it can be raced.

    Kept separate from the relay's body loop because for some relays this is the
    only wait there is: a non-streaming answer sends nothing until its
    generation is complete. A task is the only handle a race can cancel, and
    cancelling this is what drops the upstream request the client never heard
    about.
    """
    return await session.request(method, target, data=body, headers=headers)


# The automatic width mode sizes the gate to the pool the engine actually holds
# rather than to a number an operator picks once and forgets. The width is
# floor(pool tokens x target / context), so it moves with the workload: a lane
# whose sessions hold small contexts admits more of them, and one carrying large
# contexts admits fewer. The floor is the width below which the lane would stop
# serving the sessions already waiting on it; the cap is the engine's own
# running ceiling, which the gate must never advertise past because the engine
# cannot admit more than it regardless.
GATE_AUTO_WIDTH = "auto"
# The memory rule sizes the pool against the same resolved target the lane
# estimator publishes its capacity from, so an operator moving one figure cannot
# leave the two describing the same pool differently. It is read from the
# estimator's resolved attribute rather than the module constant, because the
# constant ignores ``IMAS_AMBIX_LANE_OCCUPANCY_TARGET``: binding to it would let
# an override move the published capacity while the gate kept sizing the pool at
# the unresolved default.
DEFAULT_AUTO_OCCUPANCY_TARGET = LaneCapacity.OCCUPANCY_TARGET
DEFAULT_AUTO_WIDTH_FLOOR = 16
DEFAULT_AUTO_WIDTH_CAP = 36
# The context estimate is deliberately slow: one reading that happens to catch
# an unusual working set must not swing the admitted width. A time constant of
# ten minutes at the thirty-second lane cadence weights each new sample at under
# five percent, so a single outlier moves the estimate by well under a tenth of
# its value while a genuine shift still arrives within a few minutes.
DEFAULT_AUTO_CONTEXT_TIME_CONSTANT_SECONDS = 600.0

# The pool arithmetic above answers "how many contexts fit", which is a
# different question from "how many are worth admitting". The two disagree
# because the prefix cache and the per-stream decode rate fall before the pool
# is full: measured on this lane the aggregate throughput plateaus from about
# twelve running while the pool sits at half occupancy and preemptions stay at
# zero, so a width chosen for pool population admits every stream past the point
# where they all slow down still costs every stream already running and buys no
# aggregate throughput. The controller here searches the lane's own measured
# throughput for the smallest width that holds the plateau. It keeps the pool
# arithmetic as the ceiling it may not exceed -- a width the pool cannot hold is
# wrong however fast it looks -- and as the width before it has any measurement
# to reason from.
GATE_CONTROLLER_STEP = 2
# Scrapes per decision. One scrape of this lane carries roughly sixty tokens per
# second of noise against a rise of a few hundred, so a single scrape cannot
# separate a real step from a draw; sixteen average to a noise near fifteen, and
# a step of that size then clears the threshold many times over. The cost is
# latency rather than correctness: a decision takes several lane intervals, so
# the controller settles in tens of minutes and not seconds.
GATE_CONTROLLER_WINDOWS = 16
GATE_CONTROLLER_NOISE_TOK_S = 60.0
# The throughput change a judged step must show before the controller believes
# it. It is a floor on what counts as evidence rather than a target: above the
# noise the judged average carries, which is what stops the upward walk from
# climbing a plateau that is flat, and below a genuine step, which is what stops
# it discarding one. Derived from the noise and the number of scrapes behind each
# judgement so the number carries its own provenance.
GATE_CONTROLLER_MATERIAL_TOK_S = (
    3.2 * GATE_CONTROLLER_NOISE_TOK_S / math.sqrt(GATE_CONTROLLER_WINDOWS)
)
# Aggregate throughput is not the only thing a width can ruin. A lane that is
# fast in total while every stream crawls is one nobody can use, and the prefix
# cache -- which is what pays for the context every stream shares -- is evicted
# by width long before the pool fills. These two read the lane's health and step
# the width down directly, ahead of the throughput objective, because a reading
# taken while the cache is thrashing describes the damage rather than the width.
GATE_CONTROLLER_PER_STREAM_FLOOR_TOK_S = 10.0
GATE_CONTROLLER_PREFIX_HIT_FLOOR = 0.95
GATE_CONTROLLER_KV_CEILING = 0.6
# The narrowest width the search may resolve. The pool arithmetic's own floor is
# a different kind of number -- it says how many contexts the engine can hold,
# and its default sits above the measured knee -- so it must not also bound a
# search whose whole purpose is to find a width below it. An operator floor lower
# than this one is still honoured, which is why the controller takes the smaller
# of the two.
GATE_CONTROLLER_WIDTH_FLOOR = 4


# The gate offers no new runs while its own record shows requests waiting at
# the gate longer than this. Admitting into a queue that is already slow buys
# the lane nothing and deepens the very wait the figures report, so the bound
# is a setting in the gate's control file and the wait is measured over a
# window long enough to hold a fleet's turn cadence.
DEFAULT_WAIT_BOUND_SECONDS = 30.0
WAIT_BOUND_WINDOW_SECONDS = 300.0
# An optional ceiling on requests carrying neither a run id nor a session.
# It limits their equal share only while keyed requests wait; either tenant
# borrows every idle slot when the other has no eligible request waiting.
DEFAULT_UNTAGGED_WIDTH: int | None = None
# The gate re-opens only when the windowed wait has fallen to this fraction of
# the bound. The window remembers a burst for five minutes, so a gate that
# re-opens as soon as the figure touches the bound admits a fresh batch into a
# record that still holds the last one's waits, and the next window's p90
# overshoots the bound it was meant to hold. The band costs throughput at the
# margin and buys the bound the headroom it needs to be a ceiling rather than
# an oscillation.
WAIT_BOUND_RESUME_FRACTION = 0.5


@dataclass(frozen=True, slots=True)
class _GateSettings:
    width: int
    wait_seconds: float
    # How long a request pinned to this engine waits at its queue before it is
    # routed elsewhere. A session is pinned to one engine so that its prompt
    # prefix stays in that engine's cache; queueing past this bound spends more
    # than the recompute would, so the pin yields. Zero means a pinned request
    # leaves at the first refusal of a slot, which is the ugliest but most
    # legible form of the bound for an operator who wants no waiting at all.
    failover_wait_seconds: float = DEFAULT_FAILOVER_WAIT_SECONDS
    auto: bool = False
    occupancy_target: float = DEFAULT_AUTO_OCCUPANCY_TARGET
    width_floor: int = DEFAULT_AUTO_WIDTH_FLOOR
    width_cap: int = DEFAULT_AUTO_WIDTH_CAP
    # A pause outranks the width: an operator declaring the lane paused wants no
    # NEW generation to start, whatever the gate would otherwise admit. Requests
    # already admitted run to completion unless ``cut`` is also set, in which
    # case they are ended instead and each cut client stream is answered by
    # ``cut_form``: an overloaded_error frame, or the connection dropped without
    # a terminal chunk. The upstream request is cancelled in both forms, and
    # callers that arrive during the pause wait in the same FIFO as any other
    # caller, so clearing the flag admits them in arrival order.
    paused: bool = False
    cut: bool = False
    cut_form: str = DEFAULT_GATE_CUT_FORM
    reason: str | None = None
    # The margin capacity is sized at: the lane admits this multiple of the runs
    # whose average demand fills the gate, so a step up buys a few tokens/s and
    # a few seconds of gate wait. Published beside the capacity it produced, so
    # a reader can reconcile the two without the control file.
    margin: float = DEFAULT_MARGIN
    # The 90th-percentile gate wait, over the last five minutes of the gate's
    # own record, above which the gate offers no new runs. Read at publication
    # like the width, so moving the bound moves the gate without a restart.
    wait_bound_seconds: float = DEFAULT_WAIT_BOUND_SECONDS
    # The unkeyed tenant's optional ceiling while keyed requests wait.
    # Without contention, either tenant may use the whole width.
    untagged_width: int | None = DEFAULT_UNTAGGED_WIDTH


# The window the worker-slot figures average over. It is the horizon long
# enough to see a fleet's turn cadence rather than one request, and short
# enough that a fleet which has stopped is not still counted as live. Its
# length is published beside the figures so a reader never has to assume it.
ADMISSION_WINDOW_SECONDS = 900.0
# Below this many live runs the per-run ratio is a ratio of one or two points,
# and one long turn swings it by half. The figures are withheld rather than
# guessed, because a wrong slot count is dispatched against as if it were right.
MIN_LIVE_RUNS = 3
# The ratio also needs a window's worth of history behind it: a process that has
# been admitting for a few seconds has counted nothing like the traffic the same
# width will see. It runs from this process's first admission and is never read
# from the receipts file, which outlives any one router process.
MIN_HISTORY_SECONDS = 300.0
# How long a session keeps counting as working after its last request. It is
# deliberately short of the window: a session whose wave has ended stops
# counting within minutes, so the working-session count the keyed width is
# sized against is the set of sessions actually sharing the lane.
WORKING_HORIZON_SECONDS = 180.0
# The session a run carrying a session-less identity is grouped under. Every run
# with a run id but no declared session shares one group, because a dispatcher
# working without a session identity still shares the lane with the sessions
# that have one.
UNATTRIBUTED_SESSION = "unattributed"
# How long a session's engine pin stands after its last request. It is the same
# horizon the working-session count uses, so a pin and a session's claim on the
# lane lapse together: a session that has stopped working stops holding an
# engine, and one that is still working keeps the prefix cache it is paying for.
PIN_IDLE_SECONDS = WORKING_HORIZON_SECONDS


class _BusyInterval:
    """One admitted request's occupancy of the lane, from admission to release.

    ``ended`` is None while the request is still in flight, and publication
    treats such a request as released at the moment of publication, so its
    elapsed time within the window counts. ``session`` is the coordinator
    session the request declared, or None when it declared none, and it groups
    runs into the working sessions the keyed width is sized from. It is carried
    as declared rather than resolved here, so the keyed traffic is counted from
    what the caller reported.

    ``arrived`` is when the caller reached the gate, so the time it spent
    waiting there is the difference from ``started``, and ``completion_tokens``
    is what its relay accounted. Both exist for the utilisation figures, which
    read the load a run offers as its service time over its live span less its
    gate wait, and its delivered tokens over the window.
    """

    __slots__ = (
        "run_id",
        "session",
        "started",
        "ended",
        "arrived",
        "completion_tokens",
    )

    def __init__(self, run_id: str | None, session: str | None, started: float) -> None:
        self.run_id = run_id
        self.session = session
        self.started = started
        self.ended: float | None = None
        self.arrived = started
        self.completion_tokens: int | None = None


class _AdmissionLedger:
    """The lane's live runs, capacity and spare slots from one record.

    The figures answer the question a dispatcher actually asks. ``live_runs``
    is how many runs hold the lane now, ``capacity`` is how many runs the gate
    can hold at the load they offer when none of them waits. Publishes the
    margin capacity was sized at beside it, and ``worker_slots`` is capacity
    less the runs. A request carrying no usable run id cannot be attributed to
    a run, so it is excluded from the run-keyed figures and reported separately
    as ``unkeyed_share`` -- itself a share of busy time, because an unkeyed
    consumer that holds the lane is what a dispatcher needs to see.
    """

    def __init__(
        self,
        *,
        window_seconds: float = ADMISSION_WINDOW_SECONDS,
        min_live_runs: int = MIN_LIVE_RUNS,
        min_history_seconds: float = MIN_HISTORY_SECONDS,
        hour_seconds: float = DEFAULT_HOUR_SECONDS,
    ) -> None:
        self._window = window_seconds
        self._min_live_runs = min_live_runs
        self._min_history = min_history_seconds
        # The record outlives the slot window because the utilisation block
        # publishes the last hour beside the averaging window, and an hour of
        # intervals cannot be cut from a ledger that dropped them at fifteen
        # minutes. The slot figures still read only their own window: prune
        # keeps enough for both, and the snapshot filters by its own window.
        self._hour = max(window_seconds, hour_seconds)
        self._intervals: list[_BusyInterval] = []
        self._pauses: list[tuple[float, float | None]] = []
        self._first_admission: float | None = None
        # Whether the wait bound is holding the gate shut. It is state rather
        # than a reading of the latest figure, because the closure is entered at
        # the bound and left at the resume fraction.
        self._wait_closed = False

    def admit(
        self,
        run_id: str | None,
        *,
        session: str | None = None,
        now: float,
        arrived: float | None = None,
    ) -> _BusyInterval:
        """Record one admitted request and return the handle that releases it."""
        if self._first_admission is None:
            self._first_admission = now
        interval = _BusyInterval(run_id, session, now)
        if arrived is not None:
            interval.arrived = min(arrived, now)
        self._intervals.append(interval)
        self._prune(now)
        return interval

    def live_session_runs(
        self,
        *,
        now: float,
        claim_start: float | None = None,
        waiting_runs: Iterable[str] = (),
        waiting_run_sessions: Mapping[str, str | None] | None = None,
        waiting_sessions: Iterable[str] = (),
    ) -> dict[str, set[str]]:
        """The distinct run ids each working session holds on the lane.

        A run is working while it is in service or was admitted within the
        working horizon, grouped under the session its request declared. Runs
        still at the gate have no interval, so the caller names them and the
        session each belongs to; a run whose session is unknown is grouped under
        ``UNATTRIBUTED_SESSION``. The map sizes the keyed tenants sharing the
        gate with unkeyed traffic; it is not published, because the split of
        slots between sessions is reckoned elsewhere.
        """
        horizon_start = now - WORKING_HORIZON_SECONDS
        live: dict[str, set[str]] = {}
        seen: set[str] = set()
        for interval in self._intervals:
            if not interval.run_id:
                continue
            if claim_start is None:
                claimed = interval.started >= horizon_start
            else:
                claimed = interval.ended is not None and interval.ended > claim_start
            if not (interval.ended is None or claimed):
                continue
            seen.add(interval.run_id)
            live.setdefault(interval.session or UNATTRIBUTED_SESSION, set()).add(
                interval.run_id
            )
        known_session = {
            interval.run_id: interval.session
            for interval in self._intervals
            if interval.run_id
        }
        known_session.update(waiting_run_sessions or {})
        for run in {run for run in waiting_runs if run} - seen:
            live.setdefault(known_session.get(run) or UNATTRIBUTED_SESSION, set()).add(
                run
            )
        for index, session in enumerate(waiting_sessions):
            live.setdefault(session or UNATTRIBUTED_SESSION, set()).add(
                f"\0waiting-{index}"
            )
        return live

    def working_sessions(self, *, now: float) -> set[str]:
        """The keyed sessions still in service or admitted within the horizon."""
        return {
            interval.session or UNATTRIBUTED_SESSION
            for interval in self._intervals
            if (interval.run_id or interval.session)
            and (
                interval.ended is None
                or interval.started >= now - WORKING_HORIZON_SECONDS
            )
        }

    def release(
        self,
        interval: _BusyInterval,
        *,
        now: float,
        completion_tokens: int | None = None,
    ) -> None:
        """Stamp a request's release. Idempotent, so a double release cannot lie."""
        if interval.ended is None:
            interval.ended = max(now, interval.started)
            interval.completion_tokens = completion_tokens

    def note_paused(self, paused: bool, *, now: float) -> None:
        """Record the gate's pause state so the split reads what it offered.

        The utilisation split must attribute a paused window's time below width
        to no slots offered, and a pause is a past event by the time a window is
        published. A pause therefore has to be recorded as it happens; reading
        the current flag at publication would label every earlier segment with
        the state of the last one.
        """
        if self._pauses and self._pauses[-1][1] is None:
            if paused:
                return
            self._pauses[-1] = (self._pauses[-1][0], max(now, self._pauses[-1][0]))
            return
        if paused:
            self._pauses.append((now, None))

    def _paused_spans(self, now: float) -> list[tuple[float, float]]:
        return [
            (opened, now if closed is None else closed)
            for opened, closed in self._pauses
            if (now if closed is None else closed > opened)
        ]

    def _prune(self, now: float) -> None:
        cutoff = now - max(self._window, self._hour)
        self._intervals = [
            interval
            for interval in self._intervals
            if interval.ended is None or interval.ended > cutoff
        ]
        self._pauses = [
            (opened, closed)
            for opened, closed in self._pauses
            if closed is None or closed > cutoff
        ]

    def utilisation(
        self,
        *,
        now: float,
        effective_width: int,
        paused: bool = False,
        margin: float = DEFAULT_MARGIN,
    ) -> dict[str, object]:
        """The lane's utilisation over the averaging window and the last hour.

        Computed from the same intervals the slot figures read, so a reader can
        reconcile the mean in service with the runs the capacity was sized from
        rather than with a second, differently-shaped measurement. The gate's
        pause is noted here because this is the one place that publishes: a
        pause seen only after it ended labels every earlier segment with the
        state of the last one.
        """
        self.note_paused(paused, now=now)
        intervals = [
            RequestInterval(
                arrived=interval.arrived,
                admitted=interval.started,
                ended=now if interval.ended is None else interval.ended,
                completion_tokens=interval.completion_tokens,
                run_id=interval.run_id,
            )
            for interval in self._intervals
        ]
        return utilisation_block(
            intervals,
            width=effective_width,
            now=now,
            window_seconds=self._window,
            margin=margin,
            hour_seconds=self._hour,
            paused_spans=self._paused_spans(now),
            working_horizon=WORKING_HORIZON_SECONDS,
            horizon=self._first_admission,
        )

    def snapshot(
        self,
        *,
        now: float,
        effective_width: int,
        verdict: str,
        margin: float = DEFAULT_MARGIN,
        waiting_runs: Iterable[str] = (),
        waiting_count: int = 0,
        waiting_sessions: Iterable[str] = (),
        waiting_keyed_sessions: Iterable[str] = (),
        waiting_run_sessions: Mapping[str, str | None] | None = None,
        untagged_width: int | None = None,
        duty_includes_wait: bool = False,
        claim_seconds: float | None = None,
        wait_bound_seconds: float | None = DEFAULT_WAIT_BOUND_SECONDS,
    ) -> dict[str, object]:
        """The lane's live runs, capacity and spare slots from its record.

        A run holds a slot while one of its requests is in service, or while it
        made a request within the working horizon. Its service and its gate wait
        come from that same record, so the load one run offers is its service
        time over its live span less its gate wait. Capacity is the margin times
        the keyed width over that load: the count whose average demand fills
        the gate when none of them waits. A run that waits longer does not read
        as a lighter run, so the fuller lane cannot buy itself more workers.

        ``waiting_runs`` is the gate's own queue. A request that is waiting has
        not been admitted, so the ledger holds no interval for it, and the run
        it belongs to would otherwise be invisible until its turn came.
        ``waiting_count`` is the same claim for runs whose identity the caller
        does not hold -- a simulation's admitted workers that have not started
        asking yet -- and only the count can matter, because such a run holds a
        slot and offers the load nothing to the record. ``waiting_sessions``
        names the sessions of those unnamed runs, when the caller knows them, so
        those sessions count toward the keyed tenants sharing the gate with
        unkeyed traffic, exactly as the runs ``waiting_count`` adds do.
        ``waiting_run_sessions`` names queued runs' declared sessions, and
        ``waiting_keyed_sessions`` includes tenants whose queued requests carry
        only a session. Together with the working ledger they define the keyed
        tenants sharing with unkeyed traffic. The keyed width reserves the
        unkeyed mean in service, bounded by its equal share and ``untagged_width``.
        ``duty_includes_wait`` states the failing rule the simulation's negative
        control measures itself against; the lane never sets it.

        ``claim_seconds`` is the reproduction's reading of the same record, not
        the lane's: a run is then live while a request of it is in service or
        ended within that many seconds, which is the population of runs whose
        requests the averaging window shows. The lane publishes the shorter
        working-horizon claim, because a run that stopped asking holds no slot.

        ``wait_bound_seconds`` is the 90th-percentile gate wait, over the last
        five minutes of this record, above which the gate offers no new run at
        all: the slots are zeroed and ``worker_slots_reason`` names the wait.
        The closure is left only when that figure falls to
        ``WAIT_BOUND_RESUME_FRACTION`` of the bound, because the window still
        holds the burst that caused it and a gate re-opened at the bound
        admits the next batch into the same record. The bound also caps the
        capacity the margin asked for: the pool is scaled down in proportion to
        the wait it produced, and to the pool a request span can serve inside
        the bound, so a burst the load model did not foresee shrinks the pool by
        the size of the wait it caused. ``None`` disables the bound, which is
        the simulation's negative control.
        The one field carries both closures -- ``paused`` and ``gate_wait`` --
        so a reader can say why slots are shut without learning two vocabularies.
        """
        window_start = now - self._window
        # The ledger's clock starts at its first admission, so a router younger
        # than the window has observed only part of it. Divide by that span, not
        # the full window, or a short history understates requests_per_run and
        # overstates the slots the lane can take. Before the first admission
        # nothing has been observed, so the span is zero rather than the window.
        observed = (
            0.0
            if self._first_admission is None
            else min(self._window, max(0.0, now - self._first_admission))
        )
        horizon_start = now - WORKING_HORIZON_SECONDS
        # The reproduction claims a run for its window of 900 s; the lane claims
        # it for the working horizon from its last admission.
        claim_start = now - claim_seconds if claim_seconds is not None else None
        live_runs_seen: set[str] = set()
        keyed_busy = 0.0
        unkeyed_busy = 0.0
        unkeyed_tenant_busy = 0.0
        unkeyed_in_flight = 0
        working_keyed_sessions = set(waiting_keyed_sessions)
        total_busy = 0.0
        samples = 0
        for interval in self._intervals:
            end = now if interval.ended is None else interval.ended
            if interval.ended is None and not interval.run_id and not interval.session:
                unkeyed_in_flight += 1
            if claim_start is None:
                claimed = interval.started >= horizon_start
            else:
                claimed = interval.ended is not None and interval.ended > claim_start
            if interval.run_id and (interval.ended is None or claimed):
                live_runs_seen.add(interval.run_id)
            if interval.session and (interval.ended is None or claimed):
                working_keyed_sessions.add(interval.session)
            start = max(interval.started, window_start)
            if start >= end:
                continue
            busy = end - start
            samples += 1
            if interval.run_id:
                keyed_busy += busy
            else:
                unkeyed_busy += busy
                if not interval.session:
                    unkeyed_tenant_busy += busy
            total_busy += busy
        # A live run's load is its whole record over its whole span, not only
        # the requests that happened to fall inside the averaging window: the
        # service it did before the window is part of the request span that
        # contains it, and dropping it would read the run as a lighter one than
        # it is.
        live_intervals = [
            RequestInterval(
                arrived=interval.arrived,
                admitted=interval.started,
                ended=now if interval.ended is None else interval.ended,
                completion_tokens=interval.completion_tokens,
                run_id=interval.run_id,
            )
            for interval in self._intervals
            if interval.run_id in live_runs_seen
        ]
        # A run whose only request is still at the gate has no interval, so the
        # gate's queue is the only place it can be counted. It claims a slot,
        # and it is grouped under the session its last admitted request
        # declared so that session counts as working. A run the record has
        # never seen admitted names no session, and only the lane-wide count
        # can hold it.
        live_sessions = self.live_session_runs(
            now=now,
            claim_start=claim_start,
            waiting_runs=waiting_runs,
            waiting_run_sessions=waiting_run_sessions,
            waiting_sessions=waiting_sessions,
        )
        # ``waiting_count`` is the same claim for runs the caller cannot name --
        # a launched worker with no request yet -- and only the lane-wide count
        # can hold it, because it names no session.
        live_run_ids = live_runs_seen
        live_runs = (
            len(live_run_ids)
            + len({run for run in waiting_runs if run} - live_run_ids)
            + max(0, waiting_count)
        )
        # Unkeyed traffic can borrow every idle slot, but keeps only its equal
        # share under keyed demand. Reserve its measured mean, rounded up,
        # bounded by that share and the optional operator ceiling. Session-only
        # requests are keyed tenants even though they cannot name a live run.
        working_keyed_sessions.update(live_sessions)
        unkeyed_reserve = min(
            math.ceil(unkeyed_tenant_busy / observed) if observed > 0 else 0,
            max(0, effective_width) // (max(1, len(working_keyed_sessions)) + 1),
        )
        if untagged_width is not None:
            unkeyed_reserve = min(unkeyed_reserve, untagged_width)
        keyed_width = max(0, effective_width - unkeyed_reserve)
        # The wait bound reads the same record the slots are sized from: a
        # request's wait is the time it waited at the gate, and the window is
        # the last five minutes so a wait that has already eased does not keep
        # the gate shut. A closure caused by the wait is named in the one field
        # that also names a pause. A run id or session keys the request:
        # an unkeyed request waits behind its own share, so its wait says
        # nothing about the attributed work the slots are offered to, and a
        # window holding no attributed request closes nothing.
        gate_wait_p90 = percentile_or_none(
            (
                max(0.0, interval.started - interval.arrived)
                for interval in self._intervals
                if interval.started >= now - WAIT_BOUND_WINDOW_SECONDS
                and (interval.run_id or interval.session)
            ),
            0.9,
        )
        unkeyed_gate_wait_p90 = percentile_or_none(
            (
                max(0.0, interval.started - interval.arrived)
                for interval in self._intervals
                if interval.started >= now - WAIT_BOUND_WINDOW_SECONDS
                and not interval.run_id
                and not interval.session
            ),
            0.9,
        )
        if wait_bound_seconds is None:
            self._wait_closed = False
        elif gate_wait_p90 is None:
            # Nothing was admitted in the window, so nothing is waiting: the
            # record cannot hold the closure open on an empty window.
            self._wait_closed = False
        elif gate_wait_p90 > wait_bound_seconds:
            self._wait_closed = True
        elif gate_wait_p90 <= wait_bound_seconds * WAIT_BOUND_RESUME_FRACTION:
            self._wait_closed = False
        if verdict == "paused":
            closed_reason: str | None = "paused"
        elif self._wait_closed:
            closed_reason = "gate_wait"
        else:
            closed_reason = None
        fields: dict[str, object] = {
            "window_seconds": self._window,
            "observed_seconds": observed,
            "samples": samples,
            "live_runs": live_runs,
            "margin": round(margin, 3),
            "wait_bound_seconds": (
                None if wait_bound_seconds is None else round(wait_bound_seconds, 1)
            ),
            "gate_wait_p90_seconds": (
                None if gate_wait_p90 is None else round(gate_wait_p90, 1)
            ),
            "unkeyed_gate_wait_p90_seconds": (
                None
                if unkeyed_gate_wait_p90 is None
                else round(unkeyed_gate_wait_p90, 1)
            ),
            "worker_slots_reason": closed_reason,
            "unkeyed_share": (unkeyed_busy / total_busy) if total_busy > 0 else None,
            "unkeyed_in_flight": unkeyed_in_flight,
        }
        history_ready = (
            self._first_admission is not None
            and now - self._first_admission >= self._min_history
        )
        capacity = capacity_from_offered_load(
            live_intervals,
            width=keyed_width,
            margin=margin,
            include_gate_wait=duty_includes_wait,
        )
        if capacity is not None and wait_bound_seconds is not None:
            # The margin sizes the pool for throughput, and a pool above what
            # the width can serve inside the bound queues for the rest of it:
            # ``n`` runs against a width ``w`` leave ``n - w`` waiting while one
            # request's span passes, so the pool's own wait is
            # ``(n - w)`` spans in ``w`` slots. Solving that for the bound gives
            # the largest pool the bound allows, and no margin may exceed it.
            # This is the load model's own prediction, so it applies whether or
            # not the wait is above the bound yet: a pool grown now is what the
            # next burst has to wait behind.
            spans = [
                max(
                    0.0,
                    (now if interval.ended is None else interval.ended)
                    - interval.admitted,
                )
                for interval in live_intervals
            ]
            span = sum(spans) / len(spans) if spans else 0.0
            if span > 0.0:
                implied = int(
                    math.floor(keyed_width * (1.0 + wait_bound_seconds / span))
                )
                capacity = min(capacity, max(0, implied))
            if (
                gate_wait_p90 is not None
                and gate_wait_p90 > 0.0
                and gate_wait_p90 > wait_bound_seconds * WAIT_BOUND_RESUME_FRACTION
            ):
                # The pool the lane is actually holding waited for the figure
                # the record shows, so the pool whose wait the bound allows is
                # that count scaled down in proportion. This is feedback from
                # the wait the lane measured on itself, not from the load
                # model, so a burst that the model did not foresee shrinks the
                # pool by the size of the wait it produced. It is read from
                # the release waterline up: a lane whose wait is trivial is
                # not made to shed slots for it.
                scaled = int(math.floor(live_runs * wait_bound_seconds / gate_wait_p90))
                capacity = min(capacity, max(0, scaled))
        if (
            live_runs < self._min_live_runs
            or not history_ready
            or keyed_busy <= 0
            or capacity is None
        ):
            return self._assume_one_request_per_run(
                fields,
                effective_width=keyed_width,
                verdict=verdict,
                live_runs=live_runs,
                closed_reason=closed_reason,
            )
        published_ratio = round(keyed_busy / observed / live_runs, 3)
        fields["requests_per_run"] = published_ratio if published_ratio > 0 else None
        fields["worker_slots_basis"] = "measured"
        fields["capacity"] = capacity
        fields["worker_slots"] = self._slot_count(
            closed_reason=closed_reason, capacity=capacity, live_runs=live_runs
        )
        return fields

    def _assume_one_request_per_run(
        self,
        fields: dict[str, object],
        *,
        effective_width: int,
        verdict: str,
        live_runs: int,
        closed_reason: str | None,
    ) -> dict[str, object]:
        """Publish slots from the keyed width when the load is unstated.

        Capacity needs a load, and a thin record cannot state one: fewer than
        the minimum live runs, less than the minimum history, no keyed busy
        time, or live runs offering no span at all. Rather than guess a load,
        the ledger takes the keyed width as the capacity, which is the bound a
        run holding one request continuously in service would impose with no
        margin. The margin multiplies a measurement, and there is none here, so
        it is published beside the figure and not applied to it. The ratio stays
        null and ``worker_slots_basis`` reads ``assumed``, so a dispatcher can
        tell a level from a bound.
        """
        fields["requests_per_run"] = None
        fields["worker_slots_basis"] = "assumed"
        capacity = max(0, effective_width)
        fields["capacity"] = capacity
        slots = self._slot_count(
            closed_reason=closed_reason, capacity=capacity, live_runs=live_runs
        )
        fields["worker_slots"] = slots
        return fields

    @staticmethod
    def _slot_count(*, closed_reason: str | None, capacity: int, live_runs: int) -> int:
        """The remaining global slots: capacity less the runs, or 0 when closed.

        A congested or full gate is the gate doing its job: the requests beyond
        its width wait here rather than on the engine, so a backlog costs the
        cards nothing and keeps them fed between one worker's turns. A closure does
        admit nothing new, and there is one place it is decided: a pause and a
        gate wait beyond the bound both arrive here, and both are named in the
        one reason field.
        """
        if closed_reason is not None:
            return 0
        return max(0, capacity - live_runs)



@dataclass(frozen=True, slots=True)
class _Admission:
    outcome: str
    disconnect_task: asyncio.Task[None] | None = None
    retry_after_seconds: int = 1
    gate_wait_s: float = 0.0
    # The lane occupancy this admission opened, released by the caller when the
    # relay ends. None for every outcome that never took a slot.
    busy: _BusyInterval | None = None


def resolve_gate_path(
    explicit: Path | None,
    lane_document: Path | None,
) -> Path | None:
    """Resolve the gate control file, most specific source first.

    The order is the command-line option, then ``AMBIX_ROUTER_GATE_PATH``, then
    the site control path (``SiteConfig.gate_control_path``, itself
    ``AMBIX_AGENT_GATE_CONTROL_PATH``) when that value is non-empty, then the
    lane document's sibling. The site branch is where control lives by default,
    in the group-owned directory beside the model store, so the file is not
    derived from wherever the lane publishes. The lane-sibling branch remains as
    the last resort, so a deployment that names nothing and sets the site value
    empty keeps taking control from exactly where it did before this default
    existed. An explicitly named path is honoured whether or not it exists,
    because a gate that has not been written yet must read as an empty gate
    rather than fall back to a different file.
    """
    if explicit is not None:
        return explicit
    from_env = os.environ.get(GATE_PATH_ENV, "").strip()
    if from_env:
        # Imported here rather than at module scope: ``Path`` is otherwise a
        # typing-only name in this module, and this is its only runtime use.
        from pathlib import Path

        return Path(from_env)
    site_control = _site_gate_control_path()
    if site_control is not None:
        return site_control
    if lane_document is not None:
        return lane_document.with_name(GATE_FILENAME)
    return None


def _site_gate_control_path() -> Path | None:
    """The site-configured gate control file, or ``None`` when it is empty.

    ``SiteConfig`` is imported here rather than at module scope so the router's
    import surface does not grow with the model-profile layer; ``profile`` reads
    the router's own gate filename lazily for the same reason.
    """
    from pathlib import Path

    from imas_ambix.agent.profile import SiteConfig

    value = SiteConfig.from_env().gate_control_path.strip()
    return Path(value) if value else None


class _GenerationGate:
    """Share a live generation width between keyed and unkeyed FIFO queues."""

    def __init__(
        self,
        config_path: Path | None,
        *,
        engine_id: str = "",
        default_width: int = DEFAULT_GENERATION_WIDTH,
        default_wait_seconds: float = DEFAULT_GENERATION_WAIT_SECONDS,
        scrape_interval: float = 30.0,
    ) -> None:
        self.config_path = config_path
        # Which engine's queue this gate is. Empty for the gate that holds a
        # request whose engine has not resolved yet, which is also the gate a
        # single-engine router keeps using. The identity selects this engine's
        # entry in the control file's ``engines`` map and names the gate in a
        # refusal row.
        self._engine_id = engine_id
        # How long the lane publisher waits between the readings the width
        # controller differences. The controller uses it to tell a counter read
        # before it advanced from one that has genuinely stopped.
        self._scrape_interval = scrape_interval
        self._defaults = _GateSettings(default_width, default_wait_seconds)
        self._cached_settings = self._defaults
        self._last_integer_width: int | None = None
        self._auto_transition_pending = False
        self._last_logged_settings: _GateSettings | None = None
        self._next_config_refresh_at = 0.0
        self._condition = asyncio.Condition()
        # Filtering by identity gives each tenant its own arrival-order queue.
        self._waiters: deque[tuple[object, float, str | None]] = deque()
        self._waiter_sessions: dict[object, str] = {}
        self._unready_waiters: set[object] = set()
        self._in_flight = 0
        # Only requests carrying neither identity count against this tenant.
        self._untagged_in_flight = 0
        # Set by the shutdown signal, which arrives on the process's main thread
        # and outside the event loop. The flag is therefore the state, and the
        # wake is scheduled onto the loop rather than performed from the signal
        # handler.
        self._shutdown_requested = False
        self._loop: asyncio.AbstractEventLoop | None = None
        # The admitted requests the worker-slot figures are computed from,
        # recorded here because acquire/release is the one place that brackets a
        # request's occupancy of the lane exactly.
        self._admissions = _AdmissionLedger()
        # Automatic width state, fed only by fresh measured readings. The
        # estimate starts undefined so the first reading seeds it whole rather
        # than being averaged against a guess, and the last computed width is
        # retained so a lane that goes quiet holds the width it last justified
        # instead of dropping to nothing.
        self._context_estimate: float | None = None
        self._context_stamp = 0.0
        self._pool_tokens: int | None = None
        self._effective_width: int | None = None
        # The width controller's state, fed by the same fresh readings. The
        # bounds are refreshed on every resolve rather than configured here, so
        # an operator edit to the gate file moves the ceiling without a restart.
        self._controller_width: int | None = None
        self._controller_lower: int | None = None
        self._controller_upper: int | None = None
        self._controller_phase = "climb"
        self._controller_proposal: int | None = None
        self._controller_reference_width: int | None = None
        self._controller_reference_rate: float | None = None
        self._controller_best_rate: float | None = None
        self._controller_rates: list[float] = []
        self._controller_health: list[
            tuple[float | None, float | None, float | None]
        ] = []
        self._controller_note: str | None = "memory rule: no throughput reading"
        self._throughput_tokens: int | None = None
        self._throughput_stamp = 0.0

    @property
    def engine_id(self) -> str:
        """The engine whose queue this gate is, or empty before one resolves."""
        return self._engine_id

    def claim_engine(self, engine_id: str) -> None:
        """Name the engine of a gate created before that engine was known."""
        if self._engine_id and self._engine_id != engine_id:
            raise ValueError("gate already belongs to another engine")
        self._engine_id = engine_id
        # A gate that has already read the control file read it without this
        # engine's entry, so the next read has to resolve again rather than
        # serving the flat defaults for up to one refresh interval.
        self._next_config_refresh_at = 0.0

    @property
    def in_flight(self) -> int:
        return self._in_flight

    @property
    def waiting(self) -> int:
        return len(self._waiters)

    @property
    def shutdown_requested(self) -> bool:
        return self._shutdown_requested

    def initiate_shutdown(self) -> None:
        """Stop admitting and wake every waiter, from the shutdown signal.

        Called before uvicorn is allowed to begin its own shutdown, so the
        requests the gate is holding are answered here rather than cancelled
        with the connections. The signal handler runs outside the event loop,
        so the wake is scheduled onto it: setting the flag is the state change,
        and the condition notification only shortens the wait to the next
        admission attempt. A gate that has never been acquired from has no loop
        and needs no wake, because nothing is waiting on it.
        """
        self._shutdown_requested = True
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._wake_waiters()))

    async def _wake_waiters(self) -> None:
        async with self._condition:
            self._condition.notify_all()

    def _shutdown_admission(self, gate_wait_s: float) -> _Admission:
        return _Admission(
            "shutdown",
            retry_after_seconds=GENERATION_RETRY_AFTER_SECONDS,
            gate_wait_s=max(0.0, gate_wait_s),
        )

    def _queue_snapshot(self) -> tuple[dict[str, object], _GateSettings, str]:
        """Return the queue's demand signal, its settings and its verdict."""
        settings = self.settings()
        if self._waiters:
            oldest_wait_seconds: float | None = max(
                0.0, time.monotonic() - self._waiters[0][1]
            )
        else:
            oldest_wait_seconds = None
        headroom = settings.width - self.in_flight - self.waiting
        if settings.paused:
            headroom = min(headroom, 0)
            verdict = "paused"
        elif self.waiting > 0:
            verdict = "congested"
        elif self.in_flight >= settings.width:
            verdict = "full"
        else:
            verdict = "open"
        return (
            {
                "headroom": headroom,
                "oldest_wait_seconds": oldest_wait_seconds,
                "waiting": self.waiting,
                "verdict": verdict,
            },
            settings,
            verdict,
        )

    def admission_snapshot(self) -> dict[str, object]:
        """Return the queue's demand signal independently of engine capacity."""
        return self._queue_snapshot()[0]

    def admission_document(self) -> dict[str, object]:
        """Return the admission object the lane document publishes.

        The queue's demand signal plus the lane's occupancy in the unit a
        dispatcher works in: how many runs share it, how many requests one of
        them holds, and how many more it can take. The slot count is derived
        from the width in force so it and the headroom describe the same gate,
        and a thin history publishes the keyed width as an assumed capacity.
        """
        queue, settings, verdict = self._queue_snapshot()
        now = time.monotonic()
        # A request waiting at the gate has not been admitted, so the ledger
        # holds no interval for it; the queue is the only record of its run.
        waiting_runs = {entry[2] for entry in self._waiters if entry[2]}
        keyed_waiting = sum(
            bool(entry[2] or self._waiter_sessions.get(entry[0]))
            for entry in self._waiters
        )
        queue.update(
            untagged_width=settings.untagged_width,
            keyed_waiting=keyed_waiting,
            unkeyed_waiting=self.waiting - keyed_waiting,
        )
        queue.update(
            self._admissions.snapshot(
                now=now,
                effective_width=settings.width,
                verdict=verdict,
                margin=settings.margin,
                waiting_runs=waiting_runs,
                waiting_keyed_sessions=self._waiter_sessions.values(),
                waiting_run_sessions={
                    entry[2]: self._waiter_sessions.get(entry[0])
                    for entry in self._waiters
                    if entry[2]
                },
                untagged_width=settings.untagged_width,
                wait_bound_seconds=settings.wait_bound_seconds,
            )
        )
        utilisation = self._admissions.utilisation(
            now=now,
            effective_width=settings.width,
            paused=verdict == "paused",
            margin=settings.margin,
        )
        # The window mean in service is published beside the utilisation block
        # rather than only inside it: the block answers how full the lane ran,
        # and the mean is the occupancy the slots were sized against, so a
        # reader comparing the two must see one record rather than two.
        window = utilisation["window"]
        queue["mean_in_service"] = (
            window["mean_in_service"] if isinstance(window, dict) else None
        )
        queue["utilisation"] = utilisation
        return queue

    def settings(self) -> _GateSettings:
        """Read changed configuration and otherwise return the cached settings."""
        if self.config_path is None:
            return self._defaults
        now = time.monotonic()
        if now < self._next_config_refresh_at:
            return self._cached_settings
        self._next_config_refresh_at = now + _GATE_CONFIG_REFRESH_SECONDS
        try:
            self.config_path.stat()
        except OSError:
            available = False
        else:
            available = True

        settings = self._defaults
        if available:
            try:
                payload = json.loads(self.config_path.read_text(encoding="utf-8"))
                if not isinstance(payload, Mapping):
                    raise ValueError("the root must be an object")
                payload = self._engine_payload(payload)
                self._auto_transition_pending = (
                    payload.get("width") == GATE_AUTO_WIDTH
                    and not self._cached_settings.auto
                    and self._last_integer_width is not None
                )
                settings = self._settings_from_payload(payload)
            except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
                logger.warning(
                    "generation gate config ignored path=%s error=%s: %s; "
                    "using defaults width=%d wait_seconds=%s",
                    self.config_path,
                    type(error).__name__,
                    error,
                    self._defaults.width,
                    self._defaults.wait_seconds,
                )
        if not settings.auto:
            self._last_integer_width = settings.width
        self._auto_transition_pending = False
        self._cached_settings = settings
        if settings != self._last_logged_settings:
            logger.info(
                "generation gate config path=%s engine=%s width=%d "
                "wait_seconds=%s paused=%s margin=%s "
                "wait_bound_seconds=%s reason=%s",
                self.config_path,
                self._engine_id or "(unresolved)",
                settings.width,
                settings.wait_seconds,
                settings.paused,
                settings.margin,
                settings.wait_bound_seconds,
                settings.reason,
            )
            self._last_logged_settings = settings
        return settings

    def _engine_payload(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        """Resolve the control file for this gate's engine.

        The flat keys are the defaults for every engine, so a deployment that
        writes only them behaves exactly as it did with one queue. An
        ``engines`` map, keyed by engine id, overrides width, wait and pause for
        the engine it names -- the throughput knee is a property of that
        engine's hardware and configuration, not of the lane. A top-level
        ``paused`` is applied after the engine's own entry, so it still pauses
        every engine and the lane-cycle runbook keeps working as written.

        A malformed ``engines`` map is an error rather than a quiet fallback:
        silently ignoring it would leave every engine on the flat defaults while
        an operator believes they retuned one.
        """
        engines = payload.get("engines")
        merged = {key: value for key, value in payload.items() if key != "engines"}
        if engines is not None:
            if not isinstance(engines, Mapping):
                raise ValueError("engines must be an object")
            override = engines.get(self._engine_id) if self._engine_id else None
            if override is not None:
                if not isinstance(override, Mapping):
                    raise ValueError("each engines entry must be an object")
                merged.update(override)
        if payload.get("paused") is True:
            merged["paused"] = True
        return merged

    def _settings_from_payload(self, payload: Mapping[str, Any]) -> _GateSettings:
        """Resolve one gate file into settings, including the automatic width.

        ``width`` accepts the literal ``"auto"`` in place of an integer. Every
        other key is optional and a malformed one is an error rather than a
        quiet fallback, so a typo in ``occupancy_target`` cannot leave the gate
        sizing against a number nobody chose.
        """
        wait_seconds = payload.get("wait_seconds", self._defaults.wait_seconds)
        if (
            isinstance(wait_seconds, bool)
            or not isinstance(wait_seconds, int | float)
            or not math.isfinite(wait_seconds)
            or wait_seconds <= 0
        ):
            raise ValueError("wait_seconds must be a finite positive number")
        failover_wait_seconds = payload.get(
            "failover_wait_seconds", self._defaults.failover_wait_seconds
        )
        if (
            isinstance(failover_wait_seconds, bool)
            or not isinstance(failover_wait_seconds, int | float)
            or not math.isfinite(failover_wait_seconds)
            or failover_wait_seconds < 0
        ):
            raise ValueError(
                "failover_wait_seconds must be a finite non-negative number"
            )
        paused = payload.get("paused", False)
        if type(paused) is not bool:
            raise ValueError("paused must be a boolean")
        cut = payload.get("cut", False)
        if type(cut) is not bool:
            raise ValueError("cut must be a boolean")
        cut_form = payload.get("cut_form", DEFAULT_GATE_CUT_FORM)
        if cut_form not in GATE_CUT_FORMS:
            raise ValueError('cut_form must be one of "close" or "error"')
        reason = payload.get("reason")
        if reason is not None and not isinstance(reason, str):
            raise ValueError("reason must be a string")
        margin = payload.get("margin", self._defaults.margin)
        if (
            isinstance(margin, bool)
            or not isinstance(margin, int | float)
            or not math.isfinite(margin)
            or margin <= 0
        ):
            raise ValueError("margin must be a finite positive number")
        wait_bound_seconds = payload.get(
            "wait_bound_seconds", self._defaults.wait_bound_seconds
        )
        if (
            isinstance(wait_bound_seconds, bool)
            or not isinstance(wait_bound_seconds, int | float)
            or not math.isfinite(wait_bound_seconds)
            or wait_bound_seconds <= 0
        ):
            raise ValueError("wait_bound_seconds must be a finite positive number")
        untagged_width = payload.get("untagged_width", self._defaults.untagged_width)
        if untagged_width is not None and (
            type(untagged_width) is not int or untagged_width < 1
        ):
            raise ValueError("untagged_width must be an integer from 1 to width")
        target = payload.get("occupancy_target", DEFAULT_AUTO_OCCUPANCY_TARGET)
        raw_width = payload.get("width", self._defaults.width)
        if raw_width == GATE_AUTO_WIDTH:
            floor = payload.get("width_floor", DEFAULT_AUTO_WIDTH_FLOOR)
            cap = payload.get("width_cap", DEFAULT_AUTO_WIDTH_CAP)
            if type(floor) is not int or floor < 0:
                raise ValueError("width_floor must be a non-negative integer")
            if type(cap) is not int or cap < 0:
                raise ValueError("width_cap must be a non-negative integer")
            if floor > cap:
                raise ValueError("width_floor must not exceed width_cap")
            if (
                isinstance(target, bool)
                or not isinstance(target, int | float)
                or not math.isfinite(target)
                or target <= 0
            ):
                raise ValueError("occupancy_target must be a finite positive number")
            settings = _GateSettings(
                width=0,
                wait_seconds=float(wait_seconds),
                failover_wait_seconds=float(failover_wait_seconds),
                auto=True,
                occupancy_target=float(target),
                width_floor=floor,
                width_cap=cap,
                paused=paused,
                cut=cut,
                cut_form=cut_form,
                reason=reason,
                margin=float(margin),
                wait_bound_seconds=float(wait_bound_seconds),
                untagged_width=untagged_width,
            )
            width = self._auto_width(settings)
            if untagged_width is not None and untagged_width > width:
                raise ValueError("untagged_width must be an integer from 1 to width")
            return replace(settings, width=width)
        if type(raw_width) is not int or raw_width < 0:
            raise ValueError('width must be a non-negative integer or "auto"')
        if untagged_width is not None and untagged_width > raw_width:
            raise ValueError("untagged_width must be an integer from 1 to width")
        return _GateSettings(
            raw_width,
            float(wait_seconds),
            failover_wait_seconds=float(failover_wait_seconds),
            paused=paused,
            cut=cut,
            cut_form=cut_form,
            reason=reason,
            margin=float(margin),
            wait_bound_seconds=float(wait_bound_seconds),
            untagged_width=untagged_width,
        )

    def _memory_width(self, settings: _GateSettings) -> int | None:
        """The pool arithmetic's width, clamped, or ``None`` before it can run."""
        if self._context_estimate is None or not self._pool_tokens:
            return None
        raw = math.floor(
            self._pool_tokens * settings.occupancy_target / self._context_estimate
        )
        return max(settings.width_floor, min(raw, settings.width_cap))

    def _auto_width(self, settings: _GateSettings) -> int:
        """The automatic width: the controller's choice under the pool ceiling.

        A missing reading is a state to hold across, never a zero to compute
        from: with no estimate the last width stands, and before any reading the
        floor does. The cap is the engine's own running ceiling, so the gate must
        never publish past it however large the pool arithmetic comes out.

        Until the controller has a throughput reading to reason from, the pool
        arithmetic is the width, which is what an operator has always gotten from
        ``"auto"``. Past that the pool arithmetic becomes a ceiling instead: it
        is still the figure that says how much the engine can hold, and the
        controller's measured width is clamped under it every time it is
        resolved, so a shrinking pool pulls the published width down at the same
        moment the gate would have noticed it.
        """
        memory = self._memory_width(settings)
        held = self._effective_width
        lower = min(settings.width_floor, GATE_CONTROLLER_WIDTH_FLOOR)
        if self._auto_transition_pending and self._last_integer_width is not None:
            # A live switch from an operator width to auto must not jump to the
            # memory rule. Preserve the width that was in force, then let the
            # throughput controller move it from that safe starting point.
            starting = self._last_integer_width
            width = starting if memory is None else min(starting, memory)
            self._controller_width = width
            self._controller_proposal = width
            self._controller_phase = "climb"
            self._controller_reference_width = None
            self._controller_reference_rate = None
            self._controller_best_rate = None
            self._controller_rates.clear()
            self._controller_health.clear()
        elif memory is None:
            width = held if held is not None else settings.width_floor
        elif self._controller_width is None:
            width = memory
        else:
            width = max(lower, min(self._controller_width, memory))
        self._controller_lower = lower
        self._controller_upper = memory
        self._effective_width = width
        return width

    def observe_lane(
        self,
        pool_tokens: int | None,
        mean_context: int | None,
        *,
        now: float | None = None,
        generation_tokens: int | None = None,
        running: int | None = None,
        waiting: int | None = None,
        prefix_hit_rate: float | None = None,
        kv_occupancy: float | None = None,
    ) -> None:
        """Fold one fresh lane reading into the automatic width estimate.

        The context and pool feed the pool arithmetic exactly as before; the
        counters feed the controller, which differences the cumulative
        generation counter between successive readings rather than reading any
        level out of it. A caller that supplies no counter -- a lane whose engine
        publishes none -- leaves the controller unstarted and the pool arithmetic
        in force.
        """
        stamp = time.monotonic() if now is None else now
        self._fold_capacity(pool_tokens, mean_context, stamp)
        self._step_controller(
            generation_tokens=generation_tokens,
            stamp=stamp,
            running=running,
            waiting=waiting,
            prefix_hit_rate=prefix_hit_rate,
            kv_occupancy=kv_occupancy,
        )

    def _fold_capacity(
        self, pool_tokens: int | None, mean_context: int | None, stamp: float
    ) -> None:
        """Fold one reading into the working-context estimate.

        Only a reading with traffic in it says anything about how large the
        traffic is: an idle lane reports no context, and a reading without a pool
        size reports no shape, so both are held across rather than fed in as a
        small or zero value. The estimate is a time-weighted average so a single
        unusual reading moves it by a fraction of the reading's own distance.
        """
        if pool_tokens is None or pool_tokens <= 0:
            return
        if mean_context is None or mean_context <= 0:
            return
        if self._context_estimate is None:
            self._context_estimate = float(mean_context)
        else:
            elapsed = max(0.0, stamp - self._context_stamp)
            alpha = 1.0 - math.exp(
                -elapsed / DEFAULT_AUTO_CONTEXT_TIME_CONSTANT_SECONDS
            )
            self._context_estimate += alpha * (mean_context - self._context_estimate)
        self._context_stamp = stamp
        self._pool_tokens = pool_tokens

    def _step_controller(
        self,
        *,
        generation_tokens: int | None,
        stamp: float,
        running: int | None,
        waiting: int | None,
        prefix_hit_rate: float | None,
        kv_occupancy: float | None,
    ) -> None:
        """Advance the width controller by one lane reading.

        The counter is an odometer, so the only quantity in it is the difference
        between two readings divided by the time between them. Everything below
        is that rate, judged over enough readings that its own noise is small
        against a step, with the health watches outranking it. A reading that
        repeats its predecessor's counter carries no new movement, so it earns
        no throughput window and neither odometer mark advances -- the next
        reading that does move is then measured across the whole interval its
        movement covers rather than the tail of it. It still feeds the health
        watches, which read the lane's demand, prefix and KV rather than its
        counter, so a prefix collapse is seen at every scrape rather than every
        other one. The one exception is a repeat streak long enough to span two
        scrape intervals while the lane is running: a counter read before it
        advanced returns within one interval, so a silence that has already
        lasted two is an engine that has stopped decoding, and it is scored as
        what it is -- a per-stream rate of zero.
        """
        previous = self._throughput_tokens
        elapsed = stamp - self._throughput_stamp
        if generation_tokens is not None and generation_tokens == previous:
            # A read that lands before the counter advances returns its
            # predecessor's value within one scrape interval, so only a silence
            # spanning two of them is a stalled engine rather than a counter
            # caught between ticks; only then does the repeat score as a zero
            # per-stream rate. Either way a health sample is recorded, so the
            # prefix and KV watches keep sampling every scrape while the
            # throughput marks stay put.
            stalled = (
                running is not None
                and running > 0
                and elapsed >= 2.0 * self._scrape_interval
            )
            health_guard = self._record_health_sample(
                rate=0.0 if stalled else None,
                running=running,
                prefix_hit_rate=prefix_hit_rate,
                kv_occupancy=kv_occupancy,
            )
            if health_guard is not None:
                self._controller_rates.clear()
                self._step_width_down(health_guard)
                return
            if not (self._controller_note or "").startswith("stepping down:"):
                self._controller_note = (
                    "holding: the decoded-token counter did not move, or is "
                    "sampling between advances"
                )
            return
        rate = (
            (generation_tokens - previous) / elapsed
            if generation_tokens is not None
            and previous is not None
            and elapsed > 0
            and generation_tokens >= previous
            else None
        )
        if generation_tokens is not None:
            self._throughput_tokens = generation_tokens
            self._throughput_stamp = stamp
        health_guard = self._record_health_sample(
            rate=rate,
            running=running,
            prefix_hit_rate=prefix_hit_rate,
            kv_occupancy=kv_occupancy,
        )
        if health_guard is not None:
            self._controller_rates.clear()
            self._step_width_down(health_guard)
            return
        if generation_tokens is None:
            return
        if previous is None or elapsed <= 0:
            self._controller_note = "memory rule: throughput needs two readings"
            return
        if generation_tokens < previous:
            # A counter below its own previous value means a new engine is
            # answering: the difference spans two processes and the interval
            # measures nothing, so the window is dropped rather than judged on a
            # rate no width produced.
            self._controller_rates.clear()
            self._controller_health.clear()
            self._controller_note = "memory rule: generation counter reset"
            return
        rate = (generation_tokens - previous) / elapsed

        if waiting is not None and waiting <= 0:
            # A width can only be scored against a lane that wants more than the
            # width allows. With nothing waiting, the reading describes the
            # demand rather than the width, and every width would look alike.
            self._controller_rates.clear()
            self._controller_note = "holding: no demand above the current width"
            return

        if self._controller_proposal is None:
            self._controller_proposal = self._current_width()
        if self._controller_proposal is None:
            self._controller_rates.clear()
            self._controller_health.clear()
            self._controller_note = "holding: no width in force to score"
            return
        self._controller_rates.append(rate)
        if len(self._controller_rates) < GATE_CONTROLLER_WINDOWS:
            if not (self._controller_note or "").startswith("stepping down:"):
                self._controller_note = (
                    f"measuring width {self._controller_proposal}: "
                    f"{len(self._controller_rates)}/{GATE_CONTROLLER_WINDOWS} windows"
                )
            return
        judged = math.fsum(self._controller_rates) / len(self._controller_rates)
        self._controller_rates.clear()
        self._judge_width(judged)

    def _record_health_sample(
        self,
        *,
        rate: float | None,
        running: int | None,
        prefix_hit_rate: float | None,
        kv_occupancy: float | None,
    ) -> str | None:
        """Judge health independently of queued demand and throughput scoring."""
        if running is None or running <= 0:
            self._controller_health.clear()
            return None
        self._controller_health.append(
            self._controller_health_sample(
                rate=rate,
                running=running,
                prefix_hit_rate=prefix_hit_rate,
                kv_occupancy=kv_occupancy,
            )
        )
        if len(self._controller_health) < GATE_CONTROLLER_WINDOWS:
            return None
        guard = self._controller_guard(self._controller_health)
        self._controller_health.clear()
        return guard

    def _judge_width(self, judged: float) -> None:
        """Choose the next width from one judged throughput reading.

        Three questions, in order: is the rise still rising, has the plateau
        started, or is the width already inside it. The objective throughout is
        the SMALLEST width that still holds the plateau, because a width above it
        costs speed on every stream and buys no aggregate throughput -- so the
        search climbs while climbing pays, and once it stops paying it walks back
        down and stops at the first width the plateau no longer survives.
        """
        current = self._controller_proposal
        upper = self._controller_upper
        if current is None:
            return
        if upper is None:
            self._controller_note = "holding: the pool ceiling is not yet known"
            return
        lower = self._controller_lower if self._controller_lower is not None else 0

        if self._controller_phase == "hold":
            self._controller_proposal = self._controller_reference_width
            best = self._controller_best_rate
            if best is None:
                return
            if judged > best + GATE_CONTROLLER_MATERIAL_TOK_S:
                # Faster at an unchanged width means the lane itself grew, so
                # there is room again and the climb re-opens from here.
                self._controller_best_rate = judged
                self._controller_phase = "climb"
            elif judged < best - GATE_CONTROLLER_MATERIAL_TOK_S:
                # Materially slower at an unchanged width: the lane shrank under
                # the width rather than the width having changed, and the safe
                # response to a degraded lane is a narrower one.
                self._controller_phase = "descend"
                self._controller_rates.clear()
                self._controller_proposal = max(lower, current - GATE_CONTROLLER_STEP)
                self._controller_width = self._controller_proposal
            return
        if self._controller_phase == "climb":
            reference = self._controller_reference_rate
            if reference is None or (
                judged > reference + GATE_CONTROLLER_MATERIAL_TOK_S
            ):
                # The rise is still paying: keep this width and reach for the
                # next one.
                self._accept(current, judged)
                if current + GATE_CONTROLLER_STEP <= upper:
                    self._propose(current + GATE_CONTROLLER_STEP, wider=True)
                else:
                    # Already at the memory arithmetic's ceiling, so the wider
                    # width the climb would ask for does not exist. What has been
                    # accepted stands, and the search turns around from it.
                    self._controller_phase = "descend"
                    self._propose(current - GATE_CONTROLLER_STEP, wider=False)
                return
            # The rise has stopped. The width in force held it, and above this
            # point every extra slot costs speed on every stream and buys no
            # aggregate throughput -- so the search turns around and walks down
            # from here.
            self._controller_phase = "descend"
            self._propose(current - GATE_CONTROLLER_STEP, wider=False)
            return

        if self._controller_phase == "descend":
            best = self._controller_best_rate
            if best is None:
                return
            if judged >= best - GATE_CONTROLLER_MATERIAL_TOK_S:
                # The narrower width still holds the plateau, and a narrower one
                # is what the objective asks for, so keep it and try the next
                # one down.
                self._accept(current, judged)
                if current - GATE_CONTROLLER_STEP >= lower:
                    self._propose(current - GATE_CONTROLLER_STEP, wider=False)
                else:
                    self._hold("holding: the narrowest width the plateau survives")
                return
            # Throughput fell materially, so the width below this one does not
            # hold the plateau. The last width that did is the answer, and this
            # reading is discarded rather than taken as its throughput.
            self._hold("holding: the narrowest width the plateau survives")
            return

    def _accept(self, width: int, rate: float) -> None:
        """Record a width as one the lane held, and the throughput it held it at."""
        self._controller_width = width
        self._controller_proposal = width
        self._controller_reference_width = width
        self._controller_reference_rate = rate
        best = self._controller_best_rate
        self._controller_best_rate = rate if best is None else max(best, rate)

    def _propose(self, width: int, *, wider: bool) -> None:
        """Put a width in force so the next window measures it."""
        lower = self._controller_lower if self._controller_lower is not None else 0
        upper = self._controller_upper
        if upper is None:
            self._controller_note = "holding: the pool ceiling is not yet known"
            return
        bounded = max(lower, min(width, upper))
        self._controller_width = bounded
        self._controller_proposal = bounded
        self._controller_note = (
            f"measuring a {'wider' if wider else 'narrower'} width {bounded}"
        )

    def _hold(self, note: str) -> None:
        """Settle on the reference width and go on checking it."""
        self._controller_phase = "hold"
        self._controller_width = self._controller_reference_width
        self._controller_proposal = self._controller_reference_width
        self._controller_note = note

    def _controller_guard(
        self,
        health: list[tuple[float | None, float | None, float | None]],
    ) -> str | None:
        """Report a health watch that fails across one controller window.

        ``None`` running readings are deliberately absent from each health
        column: SGLang publishes zero prefix hits when the lane is idle, and
        that value is not evidence of a cold cache. A loaded window must have
        the same health failure in at least half its readings before it can
        step the width down.
        """
        required = math.ceil(len(health) / 2)
        prefix = [sample[0] for sample in health if sample[0] is not None]
        if (
            sum(value < GATE_CONTROLLER_PREFIX_HIT_FLOOR for value in prefix)
            >= required
        ):
            # The prefix cache pays for the context every stream shares, and it
            # is evicted by width long before the pool fills -- measured at half
            # occupancy with preemptions still at zero -- so a sustained low hit
            # rate is the first signal that the width has gone too far.
            return (
                f"stepping down: prefix hit rate {float(min(prefix)):.3f} "
                f"is below the {GATE_CONTROLLER_PREFIX_HIT_FLOOR:.2f} floor"
            )
        kv = [sample[1] for sample in health if sample[1] is not None]
        if sum(value >= GATE_CONTROLLER_KV_CEILING for value in kv) >= required:
            # The pool ceiling is a second, blunter reading of the same
            # pressure: it fills later than the cache thrashes, which is why a
            # sustained ceiling is a guard and not the objective's measurement.
            return (
                f"stepping down: KV occupancy {float(max(kv)):.3f} is at the "
                f"{GATE_CONTROLLER_KV_CEILING:.2f} ceiling"
            )
        per_stream = [sample[2] for sample in health if sample[2] is not None]
        if (
            sum(value < GATE_CONTROLLER_PER_STREAM_FLOOR_TOK_S for value in per_stream)
            >= required
        ):
            # Aggregate throughput can hold while every stream crawls, which is
            # a lane nobody can use: the floor is on what one stream gets, and
            # one noisy scrape is not enough to declare the lane unusable.
            return (
                f"stepping down: {float(min(per_stream)):.1f} tokens/s per stream is "
                f"below the {GATE_CONTROLLER_PER_STREAM_FLOOR_TOK_S:.0f} floor"
            )
        return None

    @staticmethod
    def _controller_health_sample(
        *,
        rate: float | None,
        running: int | None,
        prefix_hit_rate: float | None,
        kv_occupancy: float | None,
    ) -> tuple[float | None, float | None, float | None]:
        """Capture health values, ignoring the idle lane's sentinel readings."""
        if running is None or running <= 0:
            return (None, None, None)
        return (
            prefix_hit_rate,
            float(kv_occupancy) if kv_occupancy is not None else None,
            rate / running if rate is not None else None,
        )

    def _step_width_down(self, reason: str) -> None:
        """Step the width down on a health watch and re-plan from there."""
        current = self._current_width()
        if current is None:
            return
        lower = self._controller_lower if self._controller_lower is not None else 0
        self._controller_width = max(lower, current - GATE_CONTROLLER_STEP)
        # The watches overrule the objective's evidence rather than adding to it:
        # every judgement made at the old width measured the width that caused
        # the failure, so the search restarts from the width that survives it.
        self._controller_phase = "climb"
        self._controller_proposal = self._controller_width
        self._controller_reference_width = None
        self._controller_reference_rate = None
        self._controller_best_rate = None
        self._controller_rates.clear()
        self._controller_health.clear()
        self._controller_note = reason

    def _current_width(self) -> int | None:
        """The width in force, controller's choice first."""
        if self._controller_width is not None:
            return self._controller_width
        return self._effective_width

    def _next_admissible(self, settings: _GateSettings) -> object | None:
        """Choose an eligible tenant head, sharing only when both can run.

        Each tenant keeps arrival order even when its head has no engine.
        Such a head holds its own queue, while the other tenant can borrow
        every free slot. Keyed sessions share one queue: their dispatcher owns
        the allocation between sessions.
        """
        heads: dict[bool, object] = {}
        sessions = self._admissions.working_sessions(now=time.monotonic())
        for token, _arrived, run_id in self._waiters:
            session = self._waiter_sessions.get(token)
            keyed = bool(run_id or session)
            heads.setdefault(keyed, token)
            if keyed:
                sessions.add(session or UNATTRIBUTED_SESSION)
        keyed_head = heads.get(True)
        unkeyed_head = heads.get(False)
        if keyed_head in self._unready_waiters:
            keyed_head = None
        if unkeyed_head in self._unready_waiters:
            unkeyed_head = None
        if keyed_head is None:
            return unkeyed_head
        if unkeyed_head is None:
            return keyed_head
        share = max(1, settings.width // (max(1, len(sessions)) + 1))
        if settings.untagged_width is not None:
            share = min(share, settings.untagged_width)
        return unkeyed_head if self._untagged_in_flight < share else keyed_head

    def _remove_waiter(self, token: object) -> None:
        """Drop one waiter, wherever it stands in the queue."""
        for index, entry in enumerate(self._waiters):
            if entry[0] is token:
                del self._waiters[index]
                return

    def _take_slot(self, run_id: str | None, session: str | None) -> None:
        """Count occupancy globally and for requests carrying neither identity."""
        self._in_flight += 1
        if not (run_id or session):
            self._untagged_in_flight += 1

    async def acquire(
        self,
        receive: Receive,
        *,
        run_id: str | None = None,
        session: str | None = None,
        ready: Callable[[], Awaitable[bool]] | None = None,
        max_wait_seconds: float | None = None,
    ) -> _Admission:
        """Wait in tenant arrival order, or report timeout/departure.

        A paused gate admits nobody: an in-flight relay finishes and every
        later caller stays in its tenant queue. Clearing the pause admits the
        tenant heads under the same sharing rule.

        ``ready`` lets a caller reach the head of the queue without being
        admitted: the predicate is re-evaluated on every admission attempt and
        only a truthy answer starts the relay. It is how a request whose model
        is known but whose engine is absent holds its tenant position, re-resolving
        the owner each time it would otherwise start, so the caller already
        waiting is the one that reaches an engine when one appears. It is awaited
        outside the lock, because resolving an owner talks to the engines and
        holding the lock across that would stall the whole queue.

        ``max_wait_seconds`` shortens this queue's own ``wait_seconds`` for one
        caller whose placement is worth reconsidering rather than defending: a
        request already pinned to an engine gives up on that engine once its
        wait passes the operator's failover bound, and the caller places it
        afresh. The gate's own timeout still answers a request with nowhere
        else to go.
        """
        arrived_at = time.monotonic()
        self._loop = asyncio.get_running_loop()
        # A shutdown outranks every other outcome, including the disabled-width
        # bypass: a gate whose width is disabled admits everybody, so letting
        # one through after the signal would relay a request into a process
        # that is already going away.
        if self._shutdown_requested:
            return self._shutdown_admission(time.monotonic() - arrived_at)
        initial = self.settings()
        if initial.width == 0 and not initial.paused:
            return _Admission("bypass")

        token = object()
        deadline = asyncio.get_running_loop().time() + initial.wait_seconds
        if max_wait_seconds is not None:
            deadline = min(
                deadline,
                asyncio.get_running_loop().time() + max(0.0, max_wait_seconds),
            )
        disconnect_task = asyncio.create_task(RouterApp._wait_for_disconnect(receive))
        carry_disconnect = False
        async with self._condition:
            self._waiters.append((token, arrived_at, run_id))
            if session:
                self._waiter_sessions[token] = session
            self._condition.notify_all()
        try:
            while True:
                at_head = False
                async with self._condition:
                    if self._shutdown_requested:
                        return self._shutdown_admission(time.monotonic() - arrived_at)
                    if disconnect_task.done():
                        return _Admission(
                            "disconnected",
                            gate_wait_s=max(0.0, time.monotonic() - arrived_at),
                        )
                    settings = self.settings()
                    if settings.width == 0 and not settings.paused:
                        return _Admission(
                            "bypass",
                            gate_wait_s=max(0.0, time.monotonic() - arrived_at),
                        )
                    at_head = bool(
                        not settings.paused
                        and (
                            (
                                self._in_flight < settings.width
                                and self._next_admissible(settings) is token
                            )
                            or token in self._unready_waiters
                        )
                    )
                    if at_head and ready is None:
                        self._remove_waiter(token)
                        self._take_slot(run_id, session)
                        self._condition.notify_all()
                        carry_disconnect = True
                        return _Admission(
                            "acquired",
                            disconnect_task=disconnect_task,
                            gate_wait_s=max(0.0, time.monotonic() - arrived_at),
                            busy=self._admissions.admit(
                                run_id,
                                session=session,
                                now=time.monotonic(),
                                arrived=arrived_at,
                            ),
                        )

                    remaining = deadline - asyncio.get_running_loop().time()
                    if remaining <= 0:
                        return _Admission(
                            "timed-out",
                            retry_after_seconds=GENERATION_RETRY_AFTER_SECONDS,
                            gate_wait_s=max(0.0, time.monotonic() - arrived_at),
                        )
                    wait_timeout = min(_GATE_CONFIG_REFRESH_SECONDS, remaining)

                if at_head:
                    # Re-tested outside the lock: an owner may have appeared, so
                    # admitting without a fresh resolution would relay to
                    # nothing, and a resolution talks to the engines.
                    if await ready():
                        async with self._condition:
                            self._unready_waiters.discard(token)
                            self._condition.notify_all()
                            if self._shutdown_requested:
                                return self._shutdown_admission(
                                    time.monotonic() - arrived_at
                                )
                            current = self.settings()
                            if (
                                not current.paused
                                and self._in_flight < current.width
                                and self._next_admissible(current) is token
                            ):
                                self._remove_waiter(token)
                                self._take_slot(run_id, session)
                                self._condition.notify_all()
                                carry_disconnect = True
                                return _Admission(
                                    "acquired",
                                    disconnect_task=disconnect_task,
                                    gate_wait_s=max(0.0, time.monotonic() - arrived_at),
                                    busy=self._admissions.admit(
                                        run_id,
                                        session=session,
                                        now=time.monotonic(),
                                        arrived=arrived_at,
                                    ),
                                )
                    else:
                        async with self._condition:
                            self._unready_waiters.add(token)
                            self._condition.notify_all()
                        # An owner appearing is an external event nothing here
                        # signals, so a wakeup has to be produced rather than
                        # waited on.
                        await asyncio.sleep(_CUT_POLL_SECONDS)
                    continue

                async with self._condition:
                    with suppress(TimeoutError):
                        await asyncio.wait_for(
                            self._condition.wait(), timeout=wait_timeout
                        )
        finally:
            async with self._condition:
                self._unready_waiters.discard(token)
                self._waiter_sessions.pop(token, None)
                with suppress(ValueError, StopIteration):
                    self._waiters.remove(
                        next(item for item in self._waiters if item[0] is token)
                    )
                self._condition.notify_all()
            if not carry_disconnect:
                disconnect_task.cancel()
                await asyncio.gather(disconnect_task, return_exceptions=True)

    async def release(
        self,
        busy: _BusyInterval | None = None,
        *,
        completion_tokens: int | None = None,
    ) -> None:
        """Return one acquired slot and wake the tenant heads.

        ``busy`` is the occupancy the matching admission opened, if any, so the
        released request's time is attributed to its run rather than to the
        process as a whole. It is optional so a caller that holds no handle --
        a test, or a slot taken through a path predating the ledger -- still
        releases correctly, recording no occupancy. ``completion_tokens`` is
        what the relay accounted; None means it accounted none, which the
        utilisation block reads as a request with no delivered rate rather than
        as one that delivered nothing.
        """
        if busy is not None:
            self._admissions.release(
                busy, now=time.monotonic(), completion_tokens=completion_tokens
            )
        async with self._condition:
            if self._in_flight <= 0:
                raise RuntimeError("generation gate released without an acquired slot")
            self._in_flight -= 1
            # A session alone is keyed too, so its release cannot return an
            # unkeyed slot.
            if (
                busy is not None
                and not (busy.run_id or busy.session)
                and self._untagged_in_flight > 0
            ):
                self._untagged_in_flight -= 1
            self._condition.notify_all()

    async def wait_for_cut(self) -> None:
        """Return once a paused gate declares a cut, so a relay can end itself.

        The setting is re-read from the gate file rather than signalled through
        a handle, which is what lets an operator cut relays in flight, and what
        makes a cut survive a router restart: nothing has to be carried in
        memory for the next process to honour it.
        """
        while True:
            settings = self.settings()
            if settings.paused and settings.cut:
                return
            await asyncio.sleep(_CUT_POLL_SECONDS)

    def snapshot(self) -> dict[str, object]:
        settings = self.settings()
        snapshot: dict[str, object] = {
            "enabled": settings.width > 0,
            "width": settings.width,
            "effective_width": settings.width,
            "context_estimate": self._context_estimate,
            "wait_seconds": settings.wait_seconds,
            "in_flight": self.in_flight,
            "waiting": self.waiting,
            # Published so a reader sees the pause rather than inferring it from
            # a zero admitted count: a lane with nothing running and a lane that
            # is refusing to run anything look identical in the counters alone.
            "paused": settings.paused,
            "wait_bound_seconds": settings.wait_bound_seconds,
            "reason": settings.reason,
            "config_path": (
                str(self.config_path) if self.config_path is not None else None
            ),
        }
        if settings.auto:
            # Only an automatic width has a rule behind it to report. An
            # operator-set integer is the whole explanation of itself, so the
            # extra keys appear for the mode that chose a width rather than for
            # the mode that was handed one.
            snapshot["width_mode"] = (
                "throughput" if self._controller_width is not None else "memory"
            )
            snapshot["width_reason"] = self._controller_note
        return snapshot


def _receipt_setting(name: str, explicit: float | None, default: float) -> float:
    """Resolve one sampling setting: the argument, else the environment, else default.

    ``inf`` is accepted and means no ceiling, which is what a campaign wanting
    the full row-per-call record asks for.
    """
    raw: str | None = None
    if explicit is not None:
        value = float(explicit)
    else:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            return default
        try:
            value = float(raw)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {raw!r}") from None
    # ``not value > 0`` rather than ``value <= 0`` so a nan is refused too: every
    # comparison against nan is false, so it would otherwise reach the sink as a
    # ceiling no arrival count can stay under.
    if not value > 0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


@dataclass(frozen=True, slots=True)
class Upstream:
    """One engine origin, optional auth header, and reported native model id."""

    base_url: str
    auth_header: tuple[str, str] | None = None
    model_id: str | None = None
    # Accelerator width, carried from the registration the serving allocation
    # wrote. Ranking reads it from here rather than from the engine's card so
    # an engine with no way to echo our own metadata back is still rankable.
    # ``None`` where the upstream was discovered without a registration.
    accelerator_count: int | None = None
    # The rest of the topology the same registration states. With the width,
    # these are what the router's catalog card carries as its ``ambix`` block
    # when the engine echoes none, so a consumer learns a release's topology
    # from the router it already talks to and reads no file.
    accelerator_family: str | None = None
    checkpoint_precision: str | None = None


def engine_id_for_origin(origin: str) -> str:
    """Return the engine identity for a serve origin: host short name and port.

    The spelling is the registry's own (``_engine_id``), so a control file's
    ``engines`` map is keyed exactly as an operator reads that engine's identity
    on every endpoint record and published document.
    """
    from urllib.parse import urlsplit

    from imas_ambix.agent.registry import _engine_id

    parts = urlsplit(origin)
    host = parts.hostname or origin
    if parts.port is None:
        return host
    return _engine_id(host, parts.port)


def _pool_document_name(model_id: str) -> str:
    """A pool's model id as one filename component under ``lanes/``.

    A model id carries dots, which are ordinary in a filename, and may carry a
    path separator, which is not: a separator is replaced so one pool can never
    name a file outside the lanes directory.
    """
    name = model_id.strip().replace("/", "_").replace("\\", "_")
    return name or "default"


class UpstreamResolver(Protocol):
    """Return the engine endpoints currently eligible for routing."""

    async def resolve(self) -> Sequence[Upstream]: ...


class DynamicUpstreamResolver:
    """Adapt a synchronous discovery supplier to the router's async interface."""

    def __init__(self, supplier: Callable[[], Sequence[Upstream]]) -> None:
        self._supplier = supplier

    async def resolve(self) -> Sequence[Upstream]:
        return await asyncio.to_thread(self._supplier)


@dataclass(frozen=True, slots=True)
class _Catalog:
    upstream: Upstream
    payload: dict[str, Any]
    cards: tuple[dict[str, Any], ...]


_Owner = tuple[Upstream, dict[str, Any]]


def _routing_rank(
    upstream: Upstream, card: Mapping[str, Any]
) -> tuple[int | None, int | None]:
    """Score one engine by how many accelerators it holds and when it started.

    The width comes from the upstream's registration, which the serving
    allocation wrote from its own profile, and falls back to the engine's card
    where an upstream was discovered without one. Either way ``None`` records
    that the width is unknown rather than substituting a value -- an engine
    that cannot echo site metadata must not be ranked as though it were narrow.

    The start stamp is the card's ``created`` field, which an engine may omit
    or report in a form that cannot be ordered; ``None`` records that absence
    for the same reason, so a pair that only differs there stays unranked
    instead of being separated by an invented default.
    """
    accelerators = upstream.accelerator_count
    if accelerators is None:
        metadata = card.get("ambix")
        if isinstance(metadata, Mapping):
            declared = metadata.get("accelerator_count")
            accelerators = declared if type(declared) is int else None
    created = card.get("created")
    return accelerators, created if type(created) is int else None


def _annotated_card(upstream: Upstream, card: dict[str, Any]) -> dict[str, Any]:
    """Return the card with the registration's topology when it carries none.

    An engine that can echo site metadata states its own ``ambix`` block, and
    that block is served unchanged. An engine that cannot (SGLang takes no
    middleware) is annotated from the registration its serving allocation
    wrote. An upstream discovered without a complete registration is served
    as the engine reported it, so the router never states a topology it was
    not given.
    """
    if card.get("ambix") is not None:
        return card
    family = upstream.accelerator_family
    count = upstream.accelerator_count
    precision = upstream.checkpoint_precision
    if family is None or count is None or precision is None:
        return card
    metadata = {
        "accelerator_family": family,
        "accelerator_count": count,
        "checkpoint_precision": precision,
    }
    try:
        validate_catalog_metadata({card["id"]: metadata})
    except ValueError:
        return card
    return {**card, "ambix": metadata}


def _reported_width(upstream: Upstream, card: Mapping[str, Any]) -> int | None:
    """Return the accelerator width for logging, or None when it is unknown.

    Shares _routing_rank's resolution so a log line never claims a width that
    ranking did not use, and never raises on an engine that carries no site
    metadata.
    """
    width, _ = _routing_rank(upstream, card)
    return width


def _preferred_owner(owners: Sequence[_Owner]) -> _Owner | None:
    """Return the engine that outranks every peer, or None when two are level.

    Several reachable engines advertising one model id is the normal state
    while a serve is being replaced by a wider one: the incoming engine joins
    the catalog the moment it answers, and both are healthy for the length of
    the overlap. Routing to the widest engine keeps that window free of a
    capacity regression, and the later start stamp breaks a tie towards the
    engine that is replacing its peer rather than the one being retired. Where
    the two leaders are indistinguishable on both terms there is no ground for
    preferring either, and the caller refuses instead of choosing arbitrarily.
    """
    ranks = [_routing_rank(upstream, card) for upstream, card in owners]
    widths = [accelerators for accelerators, _ in ranks]
    if any(width is None for width in widths):
        # One unknown width makes the whole comparison unsound: preferring a
        # known 4 over an unknown would be ranking on the absence of metadata
        # rather than on capacity. Drop the width term for everyone and let the
        # start stamp decide, which still favours the engine replacing its peer
        # and still refuses when there is no ground to choose.
        leaders = [
            (owner, started) for owner, (_, started) in zip(owners, ranks, strict=True)
        ]
    else:
        widest = max(widths)
        leaders = [
            (owner, started)
            for owner, (accelerators, started) in zip(owners, ranks, strict=True)
            if accelerators == widest
        ]
    if len(leaders) == 1:
        return leaders[0][0]
    if any(started is None for _, started in leaders):
        return None
    newest = max(started for _, started in leaders)
    latest = [owner for owner, started in leaders if started == newest]
    return latest[0] if len(latest) == 1 else None


def _profile_model_ids() -> frozenset[str]:
    """Return the client-visible model ids the shipped profiles declare.

    A profile's ``served_name`` is the id a consumer sends, so a model this
    process has not yet seen an engine advertise may still be one the
    deployment can serve. The profile layer is imported here rather than at
    module scope so the router's import surface does not grow with it, and a
    profile that fails to load is skipped rather than making an id the lane can
    serve read as unknown.
    """
    from imas_ambix.agent.profile import list_profiles, load_profile

    names: set[str] = set()
    for slug in list_profiles():
        try:
            names.add(load_profile(slug).model.served_name)
        except Exception:  # noqa: BLE001 - a broken profile must not block routing
            continue
    return frozenset(names)


def _origin_host(origin: str) -> str:
    """The server an engine origin sits on: its lowercased host, without a port.

    Two engines of one model on one machine differ by port alone, so the host is
    what makes them a rotation of one server rather than a pool of two. Compared
    case-insensitively because a hostname is not case-sensitive.
    """
    from urllib.parse import urlsplit

    parts = urlsplit(origin)
    return (parts.hostname or origin).lower()


def _by_model_id(owners: Sequence[_Owner]) -> dict[str, list[_Owner]]:
    """Partition reachable engine cards by the native model id they advertise.

    Insertion order preserves first-seen position, so a resolved duplicate
    takes the slot of its first occurrence and the collapsed union keeps a
    deterministic ordering across the source catalogs.
    """
    grouped: dict[str, list[_Owner]] = {}
    for upstream, card in owners:
        grouped.setdefault(card["id"], []).append((upstream, card))
    return grouped


@dataclass(slots=True)
class _EnginePin:
    """The engine one session key is held to, and when it last used it.

    A pin stands so a session's turns keep arriving at the engine whose prefix
    cache already holds its prompt -- a turn re-prefilled elsewhere costs about
    120,000 tokens instead of about 3,700. ``touched`` is the monotonic time of
    the key's last request, which is what lapses an idle pin.
    """

    engine_id: str
    touched: float


class RouterApp:
    """Resolve catalog owners, then FIFO-gate generation relays.

    Catalog listing and token counting bypass decode admission. The router exposes
    no health route.
    """

    _GENERATION_PATHS = frozenset({"/v1/messages", "/v1/chat/completions"})
    _ROUTED_PATHS = frozenset(
        {
            "/v1/messages",
            "/v1/messages/count_tokens",
            "/v1/chat/completions",
        }
    )

    def __init__(
        self,
        resolver: UpstreamResolver,
        *,
        timeout: aiohttp.ClientTimeout | None = None,
        connection_limit: int = 2048,
        lane_document: Path | None = None,
        lane_interval: int = 30,
        request_receipts_path: Path | None = None,
        receipt_max_rows_per_s: float | None = None,
        receipt_window_s: float | None = None,
        gate_file: Path | None = None,
    ) -> None:
        self._resolver = resolver
        # Per-request attribution lands beside the lane document the launching
        # command already names, so it needs no further operator step to be
        # reachable once the router is running. Kept off entirely when there is
        # no document directory to write into, and never able to disturb
        # routing -- the sink logs a failure and discards.
        if request_receipts_path is not None:
            self._receipts_path: Path | None = request_receipts_path
        elif lane_document is not None:
            self._receipts_path = lane_document.with_name(RECEIPTS_FILENAME)
        else:
            self._receipts_path = None
        # The derived record is the router's own and rolls into day files. A
        # path the launch named is one file at that path: the operator named a
        # location to read back.
        self._receipts_roll_daily = request_receipts_path is None
        # Resolved at construction so a malformed setting stops the launch
        # rather than surfacing later as rows sampled at a rate nobody asked
        # for, and so the value in force is fixed for the process's life.
        self._receipt_max_rows_per_s = _receipt_setting(
            RECEIPT_MAX_ROWS_PER_S_ENV, receipt_max_rows_per_s, DEFAULT_MAX_ROWS_PER_S
        )
        self._receipt_window_s = _receipt_setting(
            RECEIPT_WINDOW_S_ENV, receipt_window_s, DEFAULT_WINDOW_S
        )
        self._receipts: RequestReceiptSink | None = None
        # The turns the relay stopped for model markup, so a retry of the same
        # conversation is forwarded rather than stopped again.
        self._tool_input_guard = ToolInputMarkupGuard()
        # The shared lane budget is published from here rather than from its own
        # allocation. A separate job spent a core of a 30-core GPU reservation
        # on one HTTP read every thirty seconds, while a peer's GPU work pended
        # on Resources with two cards idle -- the reservation binds on cores
        # allocated, not on cores used. This process is already standing, is
        # already blocked on IO, and already survives serve rotations, so the
        # refresh costs nothing additional. It must not live in a session:
        # a producer that dies with its coordinator stops silently and looks
        # exactly like a quiet lane.
        self._lane_document = lane_document
        self._lane_interval = lane_interval
        self._lane_task: asyncio.Task[None] | None = None
        # One gate per engine, because a queue width is a property of the
        # engine's own throughput knee rather than of the lane: an engine held
        # to a peer's narrower width would run below the width it can sustain.
        # Each gate owns its queue, width, width controller and admission
        # ledger, and each is fed only the reading taken from its own engine.
        # The first engine to be gated takes this gate over, so a one-engine
        # router queues exactly where it always did.
        self._gate_path = resolve_gate_path(gate_file, lane_document)
        self._generation_gate = _GenerationGate(
            self._gate_path,
            scrape_interval=lane_interval,
        )
        self._engine_gates: dict[str, _GenerationGate] = {}
        # A request whose model is known but whose engine has not appeared yet
        # waits here, at a gate that belongs to no engine. Queueing it at an
        # engine's gate would hold it to that engine's width and name the wrong
        # engine in a refusal, so it waits only until its owner resolves and is
        # then handed to the gate of the engine it is bound for.
        self._owner_wait_gate = _GenerationGate(
            self._gate_path,
            scrape_interval=lane_interval,
        )
        # Model ids this process has resolved an owner for, so a request whose
        # known model has no reachable engine right now waits instead of being
        # refused as if the id were meaningless. The profile set is deployment
        # configuration rather than lane state, so it is read once, lazily.
        self._known_models: set[str] = set()
        self._profile_models: frozenset[str] | None = None
        # The engine each session key is held to. A key is pinned by its first
        # placement and follows that pin until the engine is gone, its gate is
        # paused, the key's queue wait passes the failover bound, or the key has
        # been idle past the pin horizon.
        self._engine_pins: dict[str, _EnginePin] = {}
        # Opt-in, because it logs one line per routed request. Hashes only.
        self._prefix_diagnostic = (
            os.environ.get("AMBIX_ROUTER_PREFIX_PROBE", "").strip() == "1"
        )
        self._timeout = timeout or aiohttp.ClientTimeout(total=None, connect=10)
        self._session: aiohttp.ClientSession | None = None
        # This connector ceiling protects file descriptors and deliberately
        # stays far above the generation gate. Decode admission and transport
        # capacity are separate limits; aiohttp's unset default of 100 would
        # otherwise become an invisible second queue.
        self._connection_limit = connection_limit

    def gate_for(self, engine_id: str | None) -> _GenerationGate:
        """Return the gate one engine's requests queue at, creating it once.

        A request waits only at its own engine's gate, so a gate that is full
        cannot delay work bound for another engine. The first engine to be
        gated takes over the gate this process has always had, which is what
        keeps a one-engine router queueing exactly where it did; every further
        engine gets a gate of its own. An engine that has not resolved yet has
        no identity to key on and so has no gate here: such a request waits at
        the owner-wait gate until one does.
        """
        if not engine_id:
            return self._generation_gate
        gate = self._engine_gates.get(engine_id)
        if gate is not None:
            return gate
        if not self._engine_gates and not self._generation_gate.engine_id:
            gate = self._generation_gate
            gate.claim_engine(engine_id)
        else:
            gate = _GenerationGate(
                self._gate_path,
                engine_id=engine_id,
                scrape_interval=self._lane_interval,
            )
        self._engine_gates[engine_id] = gate
        return gate

    def _session_key(self, scope: Mapping[str, Any]) -> str | None:
        """The identity a session keeps its engine pin under.

        The caller's own coordinator session is the key when it declares one, so
        every run behind one session stays on one engine. Failing that, the run
        id, so a run keeps the prefix cache it paid to build. Failing both, the
        calling host, which is the finest identity a caller that names nothing
        of its own offers. Each spelling carries its own prefix, so a session id
        that happens to equal a host name does not share a pin with it.
        """
        run_id, session, _, _ = self._request_identity(scope)
        if session:
            return f"session:{session}"
        if run_id:
            return f"run:{run_id}"
        client = scope.get("client")
        host = client[0] if isinstance(client, Sequence) and client else None
        return f"host:{host}" if host else None

    def _expire_pins(self, now: float) -> None:
        """Drop every pin that has gone idle beyond the pin horizon."""
        cutoff = now - PIN_IDLE_SECONDS
        stale = [key for key, pin in self._engine_pins.items() if pin.touched < cutoff]
        for key in stale:
            del self._engine_pins[key]

    def _engine_width(self, engine_id: str) -> int:
        """The gate width a pin count is divided by, never zero."""
        return max(1, self.gate_for(engine_id).settings().width)

    def _pin_counts(self, key: str | None) -> dict[str, int]:
        """How many live keys are pinned to each engine, this key excluded.

        The requesting key is excluded so a placement is decided by the other
        sessions on each engine rather than by the key being placed, which has
        no pin yet at that point.
        """
        counts: dict[str, int] = {}
        for other, pin in self._engine_pins.items():
            if other == key:
                continue
            counts[pin.engine_id] = counts.get(pin.engine_id, 0) + 1
        return counts

    @staticmethod
    def _candidate_engines(owners: Sequence[_Owner]) -> list[_Owner] | None:
        """One engine per server eligible to take a new key.

        Several engines of one model on one machine are a rotation, not a pool:
        the engine ``_preferred_owner`` ranks first (wider, then newer) is
        current and the others are draining. A draining engine takes no new keys
        -- which is what keeps a cutover from scattering fresh sessions across
        an engine that is about to be retired -- and the keys already pinned to
        it stay until they expire or fail over.

        None means a server's group cannot be ranked at all, which is the same
        refusal ``_preferred_owner`` makes for one engine pair: with no ground
        to choose, choosing anyway would be arbitrary.
        """
        by_host: dict[str, list[_Owner]] = {}
        for upstream, card in owners:
            by_host.setdefault(_origin_host(upstream.base_url), []).append(
                (upstream, card)
            )
        candidates: list[_Owner] = []
        for group in by_host.values():
            current = _preferred_owner(group)
            if current is None:
                return None
            candidates.append(current)
        return candidates

    def _rank_placement(
        self,
        candidates: Sequence[_Owner],
        *,
        key: str | None,
        exclude: str | None = None,
    ) -> _Owner | None:
        """The candidate a new key belongs on: fewest pins per unit of gate width.

        Dividing by the gate width rather than comparing counts is what spreads
        sessions in proportion to what each engine admits, whatever load it
        happens to be carrying at the moment of placement. A paused gate is
        skipped, because pausing is how an operator removes an engine from
        service. A tie goes to the wider engine, then to the newer one, through
        the same ranking a rotation uses; None when even that cannot separate
        them, so the caller refuses rather than picking arbitrarily.
        """
        live = [
            owner
            for owner in candidates
            if engine_id_for_origin(owner[0].base_url) != exclude
        ]
        unpaused = [
            owner
            for owner in live
            if not self.gate_for(engine_id_for_origin(owner[0].base_url))
            .settings()
            .paused
        ]
        # Every engine paused is not a reason to refuse: the gate itself holds
        # the request until the pause clears, which is the shape a paused
        # one-engine lane already has.
        pool = unpaused or live
        if not pool:
            return None
        counts = self._pin_counts(key)

        def load(owner: _Owner) -> Fraction:
            engine_id = engine_id_for_origin(owner[0].base_url)
            return Fraction(counts.get(engine_id, 0), self._engine_width(engine_id))

        lightest = min(load(owner) for owner in pool)
        tied = [owner for owner in pool if load(owner) == lightest]
        if len(tied) == 1:
            return tied[0]
        return _preferred_owner(tied)

    def _select_engine(
        self, owners: Sequence[_Owner], key: str | None
    ) -> tuple[_Owner | None, str | None]:
        """Pick the engine for one request, and say why it went there.

        A live pin outranks placement: later requests from the same key stay on
        the engine that holds its prefix cache. The pin yields only when the
        engine is no longer in the catalog or its gate is paused, and the row
        then says ``failed-over``. A key with no pin is ``placed`` on the engine
        the placement rule picks, and a key whose pin has gone idle is placed
        afresh.

        ``(None, None)`` means no engine could be chosen on the evidence
        available, which the caller answers as it always has.
        """
        now = time.monotonic()
        self._expire_pins(now)
        by_engine = {
            engine_id_for_origin(upstream.base_url): (upstream, card)
            for upstream, card in owners
        }
        pin = self._engine_pins.get(key) if key else None
        if pin is not None:
            held = by_engine.get(pin.engine_id)
            if held is not None and not self.gate_for(pin.engine_id).settings().paused:
                pin.touched = now
                return held, "pinned"
            candidates = self._candidate_engines(owners)
            chosen = (
                self._rank_placement(candidates, key=key)
                if candidates is not None
                else None
            )
            if chosen is None:
                if held is not None:
                    # Nowhere better to send it: the pinned engine's own gate
                    # holds the request until its pause clears.
                    pin.touched = now
                    return held, "pinned"
                if key:
                    self._engine_pins.pop(key, None)
                return None, None
            chosen_engine = engine_id_for_origin(chosen[0].base_url)
            if chosen_engine == pin.engine_id:
                # Placement can land back on the pinned engine when every gate
                # is paused and its fallback pool holds one candidate. The key
                # did not move, so the row must not claim a failover.
                pin.touched = now
                return chosen, "pinned"
            if key:
                self._engine_pins[key] = _EnginePin(chosen_engine, now)
            return chosen, "failed-over"
        candidates = self._candidate_engines(owners)
        if candidates is None:
            return None, None
        chosen = self._rank_placement(candidates, key=key)
        if chosen is None:
            return None, None
        if key:
            self._engine_pins[key] = _EnginePin(
                engine_id_for_origin(chosen[0].base_url), now
            )
        return chosen, "placed"

    async def __call__(
        self, scope: dict[str, Any], receive: Receive, send: Send
    ) -> None:
        scope_type = scope.get("type")
        if scope_type == "lifespan":
            await self._lifespan(receive, send)
            return
        if scope_type != "http":
            return

        original_send = send

        async def send(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                message = {
                    **message,
                    "headers": [
                        (name, value)
                        for name, value in message.get("headers", [])
                        if name.lower() != b"x-ambix-router-features"
                    ]
                    + [(b"x-ambix-router-features", b"held-registrations")],
                }
            await original_send(message)

        # Stamped before any branch, so a request answered here without a relay
        # still carries the time it spent in the router: a self-answered row
        # whose duration was never observed would read as instantaneous.
        began = time.perf_counter()
        method = scope.get("method")
        path = scope.get("path")
        if method == "GET" and path == "/v1/models":
            await self._serve_catalog(scope, receive, send, began)
            return
        if method != "POST" or path not in self._ROUTED_PATHS:
            await self._json_error(
                scope, receive, send, 404, "unsupported router path", began=began
            )
            return

        body, disconnected = await self._request_body(receive)
        if disconnected:
            # The caller left while still uploading, so no engine was asked
            # anything and no answer was ever sent. That is an outcome the
            # record owes rather than an early return: the request did reach
            # the router and die there, and without a row its only trace is a
            # server-side connection teardown.
            self._record_self_answer(
                scope, "", began, http_status=None, caller_gone=True
            )
            return
        try:
            payload = json.loads(body)
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
        ):
            await self._json_error(
                scope,
                receive,
                send,
                400,
                "request body must be valid JSON",
                began=began,
            )
            return
        model_id = payload.get("model") if isinstance(payload, Mapping) else None
        if not isinstance(model_id, str) or not model_id:
            await self._json_error(
                scope,
                receive,
                send,
                400,
                "request body must contain a model id",
                began=began,
            )
            return

        catalogs = await self._reachable_catalogs()
        owners: list[_Owner] = [
            (catalog.upstream, card)
            for catalog in catalogs
            for card in catalog.cards
            if card["id"] == model_id
        ]
        owner: _Owner | None = None
        # Why this request went where it did: ``pinned`` to the engine its key
        # already holds, ``placed`` by the placement rule, or ``failed-over``
        # after the pinned engine could no longer take it. Recorded on the row.
        routing: str | None = None
        session_key = (
            self._session_key(scope) if path in self._GENERATION_PATHS else None
        )
        if owners:
            if session_key is not None:
                selected, routing = self._select_engine(owners, session_key)
            else:
                selected = _preferred_owner(owners)
            if selected is None:
                await self._json_error(
                    scope,
                    receive,
                    send,
                    409,
                    f"duplicate model id: {model_id}",
                    model_id=model_id,
                    began=began,
                )
                return
            owner = selected
            self._known_models.add(model_id)
            upstream, card = owner
            if len(owners) > 1:
                logger.info(
                    "router preference model=%s candidates=%d origin=%s "
                    "accelerators=%s routing=%s",
                    model_id,
                    len(owners),
                    upstream.base_url,
                    _reported_width(upstream, card),
                    routing,
                )
        elif not (path in self._GENERATION_PATHS and self._model_is_known(model_id)):
            # An id nothing can serve and no profile names is refused as before:
            # holding every unknown id would make the router a queue for typos.
            await self._json_error(
                scope,
                receive,
                send,
                404,
                f"unknown model id: {model_id}",
                model_id=model_id,
                began=began,
            )
            return

        self._log_prefix_divergence(payload, scope)
        payload, body = self._repair_system_roles(payload, body)

        # An owner resolved now, or one re-resolved at admission for a model
        # whose engine is not up yet. Populated by the readiness predicate, so
        # the owner relayed is the one whose appearance admitted the request.
        resolved: list[_Owner] = [owner] if owner is not None else []

        async def _owner_ready() -> bool:
            if resolved:
                return True
            found = [
                (catalog.upstream, card)
                for catalog in await self._reachable_catalogs()
                for card in catalog.cards
                if card["id"] == model_id
            ]
            nonlocal routing
            if session_key is not None:
                selected, reason = (
                    self._select_engine(found, session_key)
                    if found
                    else (
                        None,
                        None,
                    )
                )
            else:
                selected = _preferred_owner(found) if found else None
                reason = None
            if selected is None:
                return False
            # The reason travels out of this closure, because the row is written
            # by the caller and an engine appearing is still a placement.
            routing = reason
            self._known_models.add(model_id)
            resolved.append(selected)
            return True

        gate = (
            self.gate_for(engine_id_for_origin(owner[0].base_url))
            if owner is not None
            else self._owner_wait_gate
        )
        # Time this request spent queued at gates it then left, so a row carries
        # the whole wait rather than the last queue's share of it.
        waited = 0.0
        if path in self._GENERATION_PATHS:
            run_id, session, _, _ = self._request_identity(scope)
            # A pinned request is willing to wait only so long for its own
            # engine: past the operator's bound it moves, because the turn it
            # accepts instead costs a re-prefill it was pinned to avoid. The
            # bound applies only when there is somewhere to move to, so a pool
            # of one keeps the gate's own wait.
            max_wait: float | None = None
            alternate: _Owner | None = None
            if routing == "pinned" and session_key is not None:
                candidates = self._candidate_engines(owners)
                if candidates is not None:
                    alternate = self._rank_placement(
                        candidates,
                        key=session_key,
                        exclude=engine_id_for_origin(owner[0].base_url),
                    )
                    if alternate is not None:
                        max_wait = gate.settings().failover_wait_seconds
            admission = await gate.acquire(
                receive,
                run_id=run_id,
                session=session,
                ready=None if owner is not None else _owner_ready,
                max_wait_seconds=max_wait,
            )
            if (
                max_wait is not None
                and alternate is not None
                and admission.outcome == "timed-out"
            ):
                # The pinned engine did not free a slot within the bound, so the
                # pin yields to the alternate placement.
                waited += admission.gate_wait_s
                owner = alternate
                routing = "failed-over"
                resolved[0] = owner
                gate = self.gate_for(engine_id_for_origin(owner[0].base_url))
                if session_key is not None:
                    self._engine_pins[session_key] = _EnginePin(
                        engine_id_for_origin(owner[0].base_url), time.monotonic()
                    )
                admission = await gate.acquire(receive, run_id=run_id, session=session)
            # A request held before its engine resolved waited at the default
            # gate, which the first engine to be gated has already taken over.
            # That width belongs to a different engine, so the request waits
            # there only until its owner appears and is then handed to the gate
            # of the engine it is actually bound for -- otherwise a peer's
            # narrower width would delay it and the refusal would name the
            # wrong engine.
            bound_engine = (
                engine_id_for_origin(resolved[0][0].base_url) if resolved else None
            )
            while (
                admission.outcome == "acquired"
                and bound_engine
                and gate.engine_id != bound_engine
            ):
                disconnect_task = admission.disconnect_task
                await gate.release(admission.busy)
                if disconnect_task is not None:
                    # The departure watch belongs to the admission that is
                    # ending; leaving it running would race the new admission's
                    # watch for the same receive channel.
                    disconnect_task.cancel()
                    await asyncio.gather(disconnect_task, return_exceptions=True)
                gate = self.gate_for(bound_engine)
                waited += admission.gate_wait_s
                admission = await gate.acquire(receive, run_id=run_id, session=session)
        else:
            admission = _Admission("bypass")
        # The engine whose gate admitted the request, which is the one a reader
        # counting queue cost attributes the wait to. None where the request
        # bypassed admission or never met an engine's gate.
        admitted_engine = (
            (gate.engine_id or None)
            if path in self._GENERATION_PATHS and admission.outcome == "acquired"
            else None
        )
        if admission.outcome == "disconnected":
            self._record_self_answer(
                scope,
                model_id,
                began,
                http_status=None,
                caller_gone=True,
                gate_wait_s=waited + admission.gate_wait_s,
            )
            return
        if admission.outcome in ("timed-out", "shutdown"):
            await self._overloaded_error(
                scope,
                receive,
                send,
                model_id=model_id,
                began=began,
                retry_after_seconds=admission.retry_after_seconds,
                gate_wait_s=waited + admission.gate_wait_s,
                message=(
                    "router is shutting down; retry the request"
                    if admission.outcome == "shutdown"
                    else "router generation queue wait limit exceeded"
                ),
                reason=(SHUTDOWN_REASON if admission.outcome == "shutdown" else None),
                gate_engine=gate.engine_id or None,
            )
            return
        if not resolved:
            # The gate admits a held request only once its owner resolved, so an
            # admitted request with none is a defect: relaying it would target
            # no engine.
            await self._json_error(
                scope,
                receive,
                send,
                503,
                "no upstream catalogs are reachable",
                model_id=model_id,
                began=began,
            )
            return
        upstream, card = resolved[0]
        relay_body = self._clamp_output_tokens(payload, body, card)

        # The relay's own accounting is handed in so the released slot carries
        # the completion tokens the request produced: the utilisation block
        # divides them by the window, and a second, differently-shaped count
        # read from the receipt file would be a different record.
        accounting = StreamAccounting()
        try:
            await self._relay(
                scope,
                receive,
                send,
                relay_body,
                upstream,
                model_id=model_id,
                caller_hint=self._caller_hint(scope),
                started_at=datetime.now(UTC),
                gate_wait_s=waited + admission.gate_wait_s,
                gate_engine=admitted_engine,
                disconnect_task=admission.disconnect_task,
                watch_cut=admission.outcome == "acquired",
                gate=gate,
                routing=routing,
                accounting=accounting,
            )
        finally:
            if admission.outcome == "acquired":
                await gate.release(
                    admission.busy,
                    completion_tokens=accounting.completion_tokens,
                )

    def initiate_shutdown(self) -> None:
        """Answer every request the gates are holding, before uvicorn closes.

        Idempotent and safe from a signal handler, because that is where it is
        called from: the handler runs on the main thread while uvicorn's own
        shutdown signal handler runs immediately after it. Every engine's gate
        is stopped, because a request held at any of them would otherwise wait
        for an admission that can no longer come.
        """
        self._generation_gate.initiate_shutdown()
        self._owner_wait_gate.initiate_shutdown()
        for gate in self._engine_gates.values():
            gate.initiate_shutdown()

    async def _lifespan(self, receive: Receive, send: Send) -> None:
        while True:
            message = await receive()
            if message["type"] == "lifespan.startup":
                await self._client()
                if self._lane_document is not None:
                    self._lane_task = asyncio.create_task(self._publish_lane())
                await send({"type": "lifespan.startup.complete"})
            elif message["type"] == "lifespan.shutdown":
                if self._lane_task is not None:
                    self._lane_task.cancel()
                    self._lane_task = None
                if self._session is not None:
                    await self._session.close()
                    self._session = None
                if self._receipts is not None:
                    self._receipts.close()
                    self._receipts = None
                await send({"type": "lifespan.shutdown.complete"})
                return

    def _log_prefix_divergence(self, payload: object, scope: Mapping[str, Any]) -> None:
        """Record where one caller's prompt stops matching its previous turn.

        A prefix cache that is consulted and still misses is being asked about a
        prefix that genuinely differs. Measured 2026-09-15: queries ran at 1.12x
        prompt tokens, so every token was looked up, while the hit rate sat near
        37% on an almost empty lane -- which contention cannot explain. The
        remaining candidate is that something varies at the HEAD of the prompt,
        because a single changed byte early invalidates every block after it.

        Hashes only, at increasing depths, so the log carries no prompt content:
        the first depth whose digest changes between two consecutive turns is
        where reuse dies. Divergence at the shallowest depth means the very top
        of the prompt moves per request and no reuse is possible at all.
        """
        if not self._prefix_diagnostic:
            return
        try:
            messages = payload.get("messages") if isinstance(payload, dict) else None
            if not isinstance(messages, list):
                return
            flat = json.dumps(messages, separators=(",", ":"), sort_keys=False)
        except (TypeError, ValueError):
            return
        digests = []
        for depth in (512, 2048, 8192, 32768, 131072):
            chunk = flat[:depth]
            digests.append(f"{depth}:{hashlib.sha256(chunk.encode()).hexdigest()[:8]}")
            if len(flat) <= depth:
                break
        logger.info(
            "prefix-probe consumer=%s chars=%d %s",
            self._caller_hint(scope),
            len(flat),
            " ".join(digests),
        )

    @staticmethod
    def _request_identity(
        scope: Mapping[str, Any],
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """The run id, session, account and project the request declared.

        The same reader the receipt uses, called once at admission so the run's
        occupancy and the session it shares the lane with are attributed when it
        starts rather than when it ends. A header sequence that is not pairs of
        bytes is read as absent, matching the receipt rule, so an unreadable
        header lands in ``unkeyed_share`` instead of raising into the relay.
        """
        try:
            return identity_from_headers(scope.get("headers") or ())
        except (TypeError, ValueError):
            return None, None, None, None

    @staticmethod
    def _caller_hint(scope: Mapping[str, Any]) -> str:
        """Identify the calling process well enough to group its own turns."""
        headers = scope.get("headers") or ()
        agent = b""
        for name, value in headers:
            if bytes(name).lower() == b"user-agent":
                agent = bytes(value)
                break
        client = scope.get("client")
        host = client[0] if isinstance(client, Sequence) and client else "unknown"
        port = client[1] if isinstance(client, Sequence) and len(client) > 1 else 0
        return f"{host}:{port}|{agent.decode('utf-8', 'replace')[:32]}"

    def observe_engine(self, upstream: Upstream, capacity: LaneCapacity) -> None:
        """Fold one engine's own reading into that engine's width controller.

        Each engine's knee is a property of its hardware and configuration, so
        a reading is fed to the gate of the engine it was taken from and to no
        other. That is what lets a wide engine run at its own width beside a
        narrow one instead of being capped at the narrow engine's knee.

        The FIFO depth fed to the controller is the same gate's own, because a
        width is justified by the demand queued at it rather than by a peer's.
        """
        gate = self.gate_for(engine_id_for_origin(upstream.base_url))
        gate.observe_lane(
            capacity.pool_tokens,
            capacity.mean_context,
            generation_tokens=capacity.generation_tokens,
            running=capacity.running,
            waiting=gate.waiting,
            prefix_hit_rate=capacity.prefix_hit_rate,
            kv_occupancy=capacity.kv_occupancy,
        )

    async def _observe_peer_engines(self, upstreams: Sequence[Upstream]) -> None:
        """Feed every engine beyond the primary its own lane reading.

        A peer that cannot be read is skipped rather than disturbing the
        primary engine's reading or the published document: the lane document
        describes the primary, and a peer's outage must not blank it. The
        skipped engine's gate holds the width it last justified, exactly as it
        does across any missing reading.
        """
        from imas_ambix.agent.lane import fetch_lane_capacity

        for upstream in upstreams:
            try:
                capacity = await asyncio.to_thread(
                    fetch_lane_capacity, upstream.base_url
                )
            except (
                aiohttp.ClientError,
                OSError,
                RuntimeError,
                ValueError,
                EOFError,
                zlib.error,
            ) as error:
                logger.warning(
                    "peer engine reading unavailable engine=%s error=%s: %s",
                    engine_id_for_origin(upstream.base_url),
                    type(error).__name__,
                    error,
                )
                continue
            self.observe_engine(upstream, capacity)

    async def _publish_lane(self) -> None:
        """Compose one lane document per pool from each engine's own reading.

        Never allowed to disturb routing: every failure publishes an explicit
        unavailable state and the loop continues, because a relay that stopped
        serving requests to keep a metrics file current would have inverted its
        own purpose.

        One composer writes every lane document. The default pool's document is
        ``lane.json`` itself and carries a ``lanes`` index mapping each model to
        its own document, so a reader of today's shape is unaffected while a
        backend for a second model names ``lanes/<model id>.json`` and needs no
        reckon change. Engines are grouped into pools by the model each serves,
        and a pool spanning engines composes their readings into one document.
        """
        from collections import deque

        from imas_ambix.agent.lane import (
            LaneWindow,
            build_lane_document,
            compose_pool_document,
            detect_settling,
            fetch_lane_capacity,
            write_document,
            write_lane_document,
            write_unavailable_document,
        )

        # Five samples, so the published budget rests on ~2.5 minutes at the
        # default cadence rather than on one draw. The window is what makes the
        # figure a level instead of a ratio caught mid-flicker; the length is a
        # trade the reader should know about, since a genuine ramp is reported
        # late by up to that span. `settling` and `volatile` both cover that gap
        # by marking the figure an upper bound, which is the safe direction.
        windows: dict[str, deque] = {}
        previous: dict[str, LaneCapacity] = {}
        while True:
            try:
                upstreams = await self._resolver.resolve()
                if not upstreams:
                    raise RuntimeError("no upstream is registered")
            # Any failure to resolve the upstreams publishes the unavailable
            # state and the loop goes on. Resolution reaches the scheduler, and
            # a scheduler error arrives as an exception type no list of
            # transport and parse failures names, which ended this task
            # silently while the router kept serving and the lane document
            # went stale. Cancellation is not an Exception, so shutdown still
            # stops the loop.
            except Exception as error:  # noqa: BLE001 - the publisher must outlive any one read
                logger.warning(
                    "lane publisher unavailable error=%s: %s",
                    type(error).__name__,
                    error,
                )
                write_unavailable_document(str(error), self._lane_document)
                self._publish_gate_snapshot()
                # Both histories are dropped, not just the last sample. A window
                # spanning an outage would average across a gap of unknown
                # length and publish it as a continuous measurement.
                windows.clear()
                previous.clear()
            except asyncio.CancelledError:
                raise
            else:
                measured: dict[str, tuple[Upstream, LaneCapacity]] = {}
                failures: dict[str, str] = {}
                for upstream in upstreams:
                    engine_id = engine_id_for_origin(upstream.base_url)
                    try:
                        capacity = await asyncio.to_thread(
                            fetch_lane_capacity, upstream.base_url
                        )
                    except Exception as error:  # noqa: BLE001 - one engine cannot end the publisher
                        logger.warning(
                            "lane publisher unavailable target=%s error=%s: %s",
                            f"{upstream.base_url.rstrip('/')}/metrics",
                            type(error).__name__,
                            error,
                        )
                        failures[engine_id] = str(error)
                        windows.pop(engine_id, None)
                        previous.pop(engine_id, None)
                        continue
                    # The automatic width mode sizes the gate from the pool the
                    # engine reports and the working context its sessions carry,
                    # so the fresh reading is folded in here while it is known to
                    # be a measurement rather than re-read from the published
                    # document the gate itself is writing. The counters ride
                    # along with the same reading: the decoded-token odometer is
                    # what the width controller differences, the health readings
                    # are what its watches trip on, and the gate's own FIFO depth
                    # is the demand that says whether the width in force is the
                    # thing limiting the lane or merely idle under it.
                    self.observe_engine(upstream, capacity)
                    measured[engine_id] = (upstream, capacity)

                pools = self._pool_engines(upstreams, measured)
                default_pool = self._default_pool(pools)
                lanes_index = {
                    pool: (
                        "lane.json"
                        if pool == default_pool
                        else f"lanes/{_pool_document_name(pool)}.json"
                    )
                    for pool in pools
                }
                for pool, engine_ids in pools.items():
                    path = (
                        self._lane_document
                        if pool == default_pool
                        else self._lane_document.with_name("lanes").joinpath(
                            f"{_pool_document_name(pool)}.json"
                        )
                    )
                    engines = []
                    for engine_id in engine_ids:
                        entry = measured.get(engine_id)
                        if entry is None:
                            continue
                        _, capacity = entry
                        bucket = windows.setdefault(engine_id, deque(maxlen=5))
                        bucket.append(capacity)
                        engines.append((engine_id, capacity, bucket))
                    if not engines:
                        reason = "; ".join(
                            failures.get(engine_id, "engine could not be read")
                            for engine_id in engine_ids
                        )
                        write_unavailable_document(
                            reason or "no engine for this pool could be read",
                            path,
                            model_id=pool,
                        )
                        continue
                    if len(engines) == 1:
                        # One engine: every field is that engine's own, with an
                        # unchanged meaning, plus the index when it is the
                        # default pool. No second copy is written under lanes/,
                        # so two files never carry the same fields.
                        engine_id, capacity, bucket = engines[0]
                        settling = detect_settling(previous.get(engine_id), capacity)
                        window = LaneWindow(readings=tuple(bucket))
                        extra = self._gate_fields(
                            build_lane_document(
                                capacity,
                                settling=settling,
                                refresh_interval=self._lane_interval,
                                window=window,
                            ),
                            self.gate_for(engine_id),
                        )
                        if pool == default_pool:
                            extra["lanes"] = lanes_index
                        write_lane_document(
                            capacity,
                            path,
                            settling=settling,
                            refresh_interval=self._lane_interval,
                            window=window,
                            extra=extra,
                        )
                        previous[engine_id] = capacity
                        continue
                    documents = []
                    for engine_id, capacity, bucket in engines:
                        settling = detect_settling(previous.get(engine_id), capacity)
                        document = build_lane_document(
                            capacity,
                            settling=settling,
                            refresh_interval=self._lane_interval,
                            window=LaneWindow(readings=tuple(bucket)),
                        )
                        document.update(
                            self._gate_fields(document, self.gate_for(engine_id))
                        )
                        document["engine_id"] = engine_id
                        documents.append(document)
                        previous[engine_id] = capacity
                    document = compose_pool_document(documents, model_id=pool)
                    if pool == default_pool:
                        document["lanes"] = lanes_index
                    write_document(document, path)
            await asyncio.sleep(self._lane_interval)

    @staticmethod
    def _pool_engines(
        upstreams: Sequence[Upstream],
        measured: Mapping[str, tuple[Upstream, LaneCapacity]],
    ) -> dict[str, list[str]]:
        """Group this tick's engines by the model each serves.

        The pool key is the served model the engine itself reports, falling
        back to the model its registration declared, then to the empty pool for
        an engine that names neither. Grouping on the engine's own reading is
        what makes several engines serving one model one pool, and it is taken
        after the reading so a stopped engine still lands in the pool its
        registration names.
        """
        pools: dict[str, list[str]] = {}
        for upstream in upstreams:
            engine_id = engine_id_for_origin(upstream.base_url)
            entry = measured.get(engine_id)
            pool = (
                (entry[1].model_id if entry is not None else None)
                or upstream.model_id
                or ""
            )
            pools.setdefault(pool, []).append(engine_id)
        return pools

    @staticmethod
    def _default_pool(pools: Mapping[str, list[str]]) -> str:
        """The pool whose document is ``lane.json`` itself.

        The preferred release the deployment names, when it is one of the pools
        this router serves; otherwise the first pool it resolved, which keeps a
        one-pool router publishing exactly where it always did.
        """
        preferred = os.environ.get("AMBIX_AGENT_PREFERRED_RELEASE", "").strip()
        if preferred and preferred in pools:
            return preferred
        return next(iter(pools))

    def _gate_fields(
        self,
        document: Mapping[str, object],
        gate: _GenerationGate,
    ) -> dict[str, object]:
        """The gate fields one document carries, including its bounded headroom.

        The top-level headroom is the engine's own figure -- published when it
        sized, its withheld estimate when it refused to -- bounded by what the
        gate admits. With no numeric engine figure the gate's figure stands
        alone. ``engine_headroom`` records whichever engine figure entered the
        minimum, so a reader can still see that the engine refused to size even
        while the lane reads as open.
        """
        gate_snapshot = gate.snapshot()
        admission = gate.admission_document()
        fields: dict[str, object] = {
            "router_generation_gate": gate_snapshot,
            "admission": admission,
        }
        selected = lane_headroom({**document, **fields})
        if selected is not None:
            engine_figure = engine_headroom({**document, **fields})
            if engine_figure is not None:
                fields["engine_headroom"] = engine_figure
            fields["headroom"] = selected
        # Both inputs are final here: `headroom` is the admission-clamped figure
        # above, and the gate snapshot carries the width in force and the pause.
        # Publishing the percentage beside the field it derives from keeps the
        # two reconcilable by a reader with no router source.
        availability = availability_percent(
            selected,
            gate_snapshot.get("effective_width"),
            paused=gate_snapshot.get("paused") is True,
        )
        if availability is not None:
            fields["availability_percent"] = availability
        return fields

    def _publish_gate_snapshot(self) -> None:
        """Add router admission counts to the latest atomic lane reading."""
        if self._lane_document is None:
            return
        try:
            document = json.loads(self._lane_document.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise ValueError("lane document root is not an object")
            gate_snapshot = self._generation_gate.snapshot()
            admission = self._generation_gate.admission_document()
            document["router_generation_gate"] = gate_snapshot
            document["admission"] = admission
            # The top-level headroom is the engine's own figure -- published
            # when it sized, its withheld estimate when it refused to -- bounded
            # by what the gate admits. With no numeric engine figure the gate's
            # figure stands alone. `engine_headroom` records whichever engine
            # figure entered the minimum, so a reader can still see that the
            # engine refused to size even while the lane reads as open.
            selected = lane_headroom(document)
            if selected is not None:
                engine_figure = engine_headroom(document)
                if engine_figure is not None:
                    document["engine_headroom"] = engine_figure
                document["headroom"] = selected
            # Both inputs are final here: `headroom` is the admission-clamped
            # figure above, and the gate snapshot carries the width in force and
            # the pause. Publishing the percentage beside the field it derives
            # from keeps the two reconcilable by a reader with no router source.
            availability = availability_percent(
                document.get("headroom"),
                gate_snapshot.get("effective_width"),
                paused=gate_snapshot.get("paused") is True,
            )
            if availability is not None:
                document["availability_percent"] = availability
            scratch = self._lane_document.with_suffix(".gate.tmp")
            scratch.write_text(
                json.dumps(document, indent=2, sort_keys=True), encoding="utf-8"
            )
            scratch.replace(self._lane_document)
            self._lane_document.chmod(0o644)
        except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as error:
            logger.warning(
                "generation gate lane snapshot dropped path=%s error=%s: %s",
                self._lane_document,
                type(error).__name__,
                error,
            )

    async def _client(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                timeout=self._timeout,
                auto_decompress=False,
                connector=aiohttp.TCPConnector(limit=self._connection_limit),
            )
        return self._session

    def _model_is_known(self, model_id: str) -> bool:
        """Whether the router could ever serve this id with no owner reachable.

        An id is known once this process has resolved an owner for it, or when a
        shipped profile names it as its client-visible id. The profile set is
        read once and cached, because it is deployment configuration rather than
        lane state, so a fresh router that has resolved nothing still recognises
        a model its own profiles declare.
        """
        if model_id in self._known_models:
            return True
        if self._profile_models is None:
            self._profile_models = _profile_model_ids()
        return model_id in self._profile_models

    async def _reachable_catalogs(self) -> list[_Catalog]:
        upstreams = await self._resolver.resolve()
        results = await asyncio.gather(
            *(self._fetch_catalog(upstream) for upstream in upstreams),
            return_exceptions=True,
        )
        return [result for result in results if isinstance(result, _Catalog)]

    async def _fetch_catalog(self, upstream: Upstream) -> _Catalog:
        session = await self._client()
        headers = dict([upstream.auth_header] if upstream.auth_header else [])
        async with session.get(
            f"{upstream.base_url.rstrip('/')}/v1/models", headers=headers
        ) as response:
            if not 200 <= response.status < 300:
                raise RuntimeError(f"catalog returned {response.status}")
            payload = await response.json(content_type=None)
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise ValueError("catalog must contain a data list")

        cards: list[dict[str, Any]] = []
        for card in payload["data"]:
            if not isinstance(card, dict) or not isinstance(card.get("id"), str):
                raise ValueError("catalog cards must carry native ids")
            # Validate the site metadata when the engine carries it, and accept
            # the card when it does not. Requiring it here made routing a
            # vLLM-only surface, because the block is launch-owned data echoed
            # back through a middleware that only vLLM accepts -- so an engine
            # without that channel was unroutable regardless of health. The
            # width used for ranking now comes from the registration instead.
            if card.get("ambix") is not None:
                validate_catalog_metadata({card["id"]: card["ambix"]})
            cards.append(card)
        return _Catalog(upstream=upstream, payload=payload, cards=tuple(cards))

    async def _serve_catalog(
        self,
        scope: Mapping[str, Any],
        receive: Receive,
        send: Send,
        began: float,
    ) -> None:
        catalogs = await self._reachable_catalogs()
        if not catalogs:
            await self._json_error(
                scope,
                receive,
                send,
                503,
                "no upstream catalogs are reachable",
                began=began,
            )
            return
        owners = [
            (catalog.upstream, card) for catalog in catalogs for card in catalog.cards
        ]
        cards: list[dict[str, Any]] = []
        duplicates: list[str] = []
        for model_id, peers in _by_model_id(owners).items():
            if len(peers) == 1:
                cards.append(_annotated_card(*peers[0]))
                continue
            preferred = _preferred_owner(peers)
            if preferred is None:
                duplicates.append(model_id)
                continue
            upstream, card = preferred
            logger.info(
                "router preference model=%s candidates=%d origin=%s accelerators=%s",
                model_id,
                len(peers),
                upstream.base_url,
                _reported_width(upstream, card),
            )
            cards.append(_annotated_card(upstream, card))
        if duplicates:
            await self._json_error(
                scope,
                receive,
                send,
                409,
                f"duplicate model id: {', '.join(sorted(duplicates))}",
                began=began,
            )
            return
        payload = dict(catalogs[0].payload)
        payload["data"] = cards
        body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode()
        caller_gone = await self._response(
            receive,
            send,
            200,
            [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
            body,
        )
        # The listing names no model and is served from the merged catalogs, so
        # the row records what it answered without an engine behind it.
        self._record_self_answer(
            scope, "", began, http_status=200, caller_gone=caller_gone
        )

    async def _cut_before_upstream(self, send: Send) -> None:
        """Answer a relay the cut won before its upstream response arrived.

        Nothing has been sent to the caller at this point -- the upstream was
        still generating and had not written its headers -- so the answer is a
        whole response rather than a truncated stream. The 529 and its short
        Retry-After match the gate's wait expiry, so a client that honours them
        re-sends the same turn and lands in the paused FIFO, where resume admits
        it in arrival order.
        """
        body = _cut_overload_body()
        await send(
            {
                "type": "http.response.start",
                "status": 529,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode()),
                    (b"retry-after", str(GENERATION_RETRY_AFTER_SECONDS).encode()),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def _relay(
        self,
        scope: dict[str, Any],
        receive: Receive,
        send: Send,
        body: bytes,
        upstream: Upstream,
        *,
        model_id: str,
        caller_hint: str,
        started_at: datetime,
        gate_wait_s: float = 0.0,
        disconnect_task: asyncio.Task[None] | None = None,
        watch_cut: bool = False,
        gate: _GenerationGate | None = None,
        routing: str | None = None,
        gate_engine: str | None = None,
        accounting: StreamAccounting | None = None,
    ) -> None:
        # The gate this request was admitted at, so a cut or a shutdown is read
        # from that engine's own control entry rather than from a peer's.
        gate = self._generation_gate if gate is None else gate
        session = await self._client()
        # content-length and transfer-encoding describe the body the CLIENT
        # sent, and this relay may forward a different one: both
        # _repair_system_roles and _clamp_output_tokens re-encode the payload,
        # and re-labelling a role shortens the body by two bytes per message.
        # Forwarding the original length makes the upstream wait forever for
        # bytes that will never arrive -- the request hangs rather than failing,
        # so it reads as a slow serve rather than a malformed relay. Measured
        # 2026-09-16: every relabelled request hung for six minutes and then
        # retried, taking the lane down for agent traffic while small probes
        # that needed no rewrite passed in 0.2 s. Dropping both lets the client
        # library set the framing from the body actually being sent.
        drop = {b"host", b"content-length", b"transfer-encoding"}
        request_headers = [
            (name.decode("latin-1"), value.decode("latin-1"))
            for name, value in scope.get("headers", [])
            if name.lower() not in drop
            and (
                upstream.auth_header is None
                or name.decode("latin-1").lower() != upstream.auth_header[0].lower()
            )
        ]
        if upstream.auth_header is not None:
            request_headers.append(upstream.auth_header)
        raw_path = scope.get("raw_path", scope["path"].encode()).decode("ascii")
        query = scope.get("query_string", b"")
        target = f"{upstream.base_url.rstrip('/')}{raw_path}"
        if query:
            target = f"{target}?{query.decode('ascii')}"

        # Handed in by the caller when it also wants the relay's own token count
        # for the released slot's utilisation. A relay running without one makes
        # its own, so the accounting is the relay's either way.
        if accounting is None:
            accounting = StreamAccounting()
        # The turn is keyed on the conversation rather than the whole body, and
        # the watch reads the tool input out of the same decoded events the
        # accounting already parses.
        turn_key = _turn_key_from_body(body)
        body_digest = hashlib.sha256(body).hexdigest()
        if self._tool_input_guard.note_request(turn_key):
            self._record_markup_event(
                kind="recognised-retry",
                turn_key=turn_key,
                body_digest=body_digest,
                caller_hint=caller_hint,
                opening=None,
            )
        watch = ToolInputWatch()
        accounting.observe(watch.observe)
        began = time.perf_counter()
        # Anything that is not a 2xx reads as failed, so a request the engine
        # refused is recorded as such rather than dropped or counted as a
        # success. The outcome is only rewritten by the two paths that can tell
        # better: a 2xx relay, and a caller that left mid-relay.
        status = STATUS_FAILED
        # Set only by the paths that can name why a relay ended early. None
        # means the row's own status already says everything observable.
        reason: str | None = None
        disconnected = disconnect_task or asyncio.create_task(
            self._wait_for_disconnect(receive)
        )
        # Armed only for a relay the gate admitted, so the cut reaches exactly
        # the relays holding decode width and never a catalog or token-count
        # request that consumes none.
        cut_task = asyncio.create_task(gate.wait_for_cut()) if watch_cut else None
        try:
            # Opening the upstream is itself a wait the cut has to be able to
            # end, and for some relays it is the only one. A streaming answer
            # sends its headers before its first token, so the body loop below
            # sees the cut; a non-streaming answer sends nothing at all until
            # its generation is complete, so a relay in that shape holds its
            # decode width here from the pause until the engine finishes -- the
            # whole wait a cut exists to shorten. Racing the two is what lets a
            # cut pause end exactly the relays that are longest in flight.
            opened = asyncio.create_task(
                _open_upstream(session, scope["method"], target, body, request_headers)
            )
            if cut_task is not None:
                done, _ = await asyncio.wait(
                    {opened, cut_task}, return_when=asyncio.FIRST_COMPLETED
                )
                if cut_task in done:
                    # Nothing has been handed to the caller yet, so the cut is
                    # answered with a whole response rather than a truncated
                    # stream: the retryable overload the gate's own wait expiry
                    # uses, which a client re-sends into the paused FIFO.
                    opened.cancel()
                    await asyncio.gather(opened, return_exceptions=True)
                    status = STATUS_ABORTED
                    await self._cut_before_upstream(send)
                    return
            response = await opened
            async with response:
                # The response's status describes what the ENGINE accepted, not
                # what the caller received. Holding it here and promoting it to
                # the row's outcome only once the body has been relayed whole is
                # what keeps the two apart: an engine that answers 200 and then
                # aborts its transport leaves this block through an exception
                # out of readany(), so an outcome taken from the headers alone
                # would record a truncated relay as a completed one.
                answered_ok = 200 <= response.status < 300
                await send(
                    {
                        "type": "http.response.start",
                        "status": response.status,
                        "headers": [
                            (name, value)
                            for name, value in response.raw_headers
                            if name.lower() != b"x-ambix-upstream"
                        ]
                        + [
                            (
                                b"x-ambix-upstream",
                                upstream.base_url.rstrip("/").encode(),
                            )
                        ],
                    }
                )
                while True:
                    next_chunk = asyncio.create_task(response.content.readany())
                    watched = {next_chunk, disconnected}
                    if cut_task is not None:
                        watched.add(cut_task)
                    done, _ = await asyncio.wait(
                        watched,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if disconnected in done:
                        status = STATUS_ABORTED
                        next_chunk.cancel()
                        await asyncio.gather(next_chunk, return_exceptions=True)
                        response.close()
                        return
                    if cut_task is not None and cut_task in done:
                        # A cut is not a completed turn: the relay stops reading
                        # the upstream, cancels it, and answers the client in the
                        # form the operator chose. The receipt records ABORTED so
                        # a cut turn is never recorded as one that finished.
                        status = STATUS_ABORTED
                        next_chunk.cancel()
                        await asyncio.gather(next_chunk, return_exceptions=True)
                        await self._end_stream_for_retry(response)
                        if gate.settings().cut_form == "error":
                            await send(
                                {
                                    "type": "http.response.body",
                                    "body": _cut_error_frame(),
                                    "more_body": True,
                                }
                            )
                            await send({"type": "http.response.body", "body": b""})
                        # The close form deliberately sends no terminal chunk: an
                        # ASGI app that returns without completing its response
                        # makes the server drop the connection, and a streaming
                        # client retries a stream closed mid-stream, keeping the
                        # turn alive rather than ending it.
                        return
                    chunk = next_chunk.result()
                    if not chunk:
                        break
                    accounting.feed(chunk)
                    opening = watch.consume_opening()
                    if opening is not None:
                        kind = self._tool_input_guard.classify(turn_key)
                        self._record_markup_event(
                            kind=kind,
                            turn_key=turn_key,
                            body_digest=body_digest,
                            caller_hint=caller_hint,
                            opening=opening,
                        )
                        if kind == "firing":
                            # Stop the turn in the same retryable close the
                            # operator cut uses, so the client re-samples it.
                            self._tool_input_guard.record_stop(turn_key)
                            status = STATUS_ABORTED
                            reason = "tool input carried model markup"
                            next_chunk.cancel()
                            await asyncio.gather(next_chunk, return_exceptions=True)
                            await self._end_stream_for_retry(response)
                            return
                    await send(
                        {
                            "type": "http.response.body",
                            "body": chunk,
                            "more_body": True,
                        }
                    )
                accounting.finish()
                if answered_ok:
                    status = STATUS_COMPLETED
                await send({"type": "http.response.body", "body": b""})
        except asyncio.CancelledError:
            # The router is shutting down under an in-flight request; the
            # caller's answer is incomplete, which is exactly what the row
            # should say.
            status = STATUS_ABORTED
            # A relay the process cancels at shutdown is a cut, and naming it
            # here is what distinguishes it from a caller that left: both
            # record aborted, and only one of them is the router's doing.
            reason = (
                "router shutdown cut the relay" if gate.shutdown_requested else None
            )
            raise
        finally:
            # The row is written before any await. A relay cancelled from
            # outside -- which is exactly the shutdown cut this release
            # exists to record -- has its cancellation re-raised at the first
            # await in this block, so a record placed after the cleanup would
            # be skipped in the one case nothing else describes.
            self._record_receipt(
                accounting=accounting,
                status=status,
                model_id=model_id,
                upstream=upstream.base_url,
                caller_hint=caller_hint,
                scope=scope,
                started_at=started_at,
                began=began,
                gate_wait_s=gate_wait_s,
                reason=reason,
                gate_engine=gate_engine,
                routing=routing,
            )
            disconnected.cancel()
            with suppress(asyncio.CancelledError):
                await asyncio.gather(disconnected, return_exceptions=True)
            if cut_task is not None:
                cut_task.cancel()
                with suppress(asyncio.CancelledError):
                    await asyncio.gather(cut_task, return_exceptions=True)

    async def _end_stream_for_retry(self, response: aiohttp.ClientResponse) -> None:
        """End an in-flight response so a streaming client retries the turn.

        No terminal chunk is sent: an ASGI app that returns without completing
        its response makes the server drop the connection, and a streaming
        client retries a stream closed mid-stream rather than treating it as a
        finished turn. The caller returns immediately after this, and the
        return is half of the ending this helper performs.
        """
        response.close()

    def _record_markup_event(
        self,
        *,
        kind: str,
        turn_key: str,
        body_digest: str,
        caller_hint: str,
        opening: str | None,
    ) -> None:
        """Append one guard event beside the request receipts, never raising.

        The line is the census instrument: a firing is recorded on its receipt
        as an ordinary abort, so only this record tells a guard stop from an
        operator cut. A router with no receipts path keeps the guard but names
        nowhere to write, which is the same choice the receipt sink itself makes.
        """
        if self._receipts_path is None:
            return
        path = self._receipts_path.parent / TOOL_INPUT_MARKUP_LOG
        row = markup_event(
            kind=kind,
            turn_key=turn_key,
            body_digest=body_digest,
            caller_hint=caller_hint,
            opening=opening,
            now=datetime.now(UTC).isoformat(),
        )
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
        except OSError as error:
            logger.warning(
                "tool-input-markup event dropped kind=%s error=%s: %s",
                kind,
                type(error).__name__,
                error,
            )

    def _receipt_sink(self) -> RequestReceiptSink | None:
        """The process's receipt sink, built on first use.

        Built lazily so a router with no receipts path pays nothing, and
        constructed without IO so a bad path cannot fail a request.
        """
        if self._receipts_path is None:
            return None
        if self._receipts is None:
            self._receipts = RequestReceiptSink(
                self._receipts_path,
                roll_daily=self._receipts_roll_daily,
                max_rows_per_s=self._receipt_max_rows_per_s,
                window_s=self._receipt_window_s,
            )
            # Publish the ceiling in force. Sampling is visible in the rows only
            # to a reader who already suspects it, and a bound inferable from
            # behaviour alone is one that a later reader measures from scratch.
            logger.info(
                "request receipts sink path=%s max_rows_per_s=%s window_s=%s",
                self._receipts.path,
                self._receipt_max_rows_per_s,
                self._receipt_window_s,
            )
        return self._receipts

    def _record_receipt(
        self,
        *,
        accounting: StreamAccounting,
        status: str,
        model_id: str,
        upstream: str,
        caller_hint: str,
        scope: Mapping[str, Any],
        started_at: datetime,
        began: float,
        gate_wait_s: float = 0.0,
        reason: str | None = None,
        gate_engine: str | None = None,
        routing: str | None = None,
    ) -> None:
        """Append the row for one request, whatever its outcome and whoever answered it.

        The session identity is read from the request's own headers here, so
        every row that is written -- relayed, cut, refused or timed out -- is
        keyed from the request that produced it rather than from anything the
        router might infer about the caller.

        Nothing here raises into the relay: this runs in a ``finally`` whose
        exception may still be propagating, so a failure here would replace the
        real error with a bookkeeping one. That governs the header read as much
        as the write, so a header sequence that is not pairs of bytes is read as
        absent and the row is still written with both identities null.
        """
        sink = self._receipt_sink()
        if sink is None:
            return
        run_id: str | None = None
        coordinator_session: str | None = None
        account: str | None = None
        account_source: str | None = None
        project: str | None = None
        try:
            (
                run_id,
                coordinator_session,
                account,
                project,
                account_source,
            ) = caller_identity(scope.get("headers") or ())
        except (TypeError, ValueError) as error:
            logger.warning(
                "request identity unreadable error=%s: %s",
                type(error).__name__,
                error,
            )
        try:
            sink.record(
                model=model_id,
                upstream=upstream,
                caller_hint=caller_hint,
                status=status,
                duration_s=time.perf_counter() - began,
                accounting=accounting,
                gate_wait_s=gate_wait_s,
                run_id=run_id,
                coordinator_session=coordinator_session,
                account=account,
                account_source=account_source,
                project=project,
                timestamp=started_at,
                reason=reason,
                gate_engine=gate_engine,
                routing=routing,
            )
        except (OSError, TypeError, ValueError) as error:
            logger.warning(
                "request receipt dropped model=%s error=%s: %s",
                model_id,
                type(error).__name__,
                error,
            )

    def _record_self_answer(
        self,
        scope: Mapping[str, Any],
        model_id: str,
        began: float,
        *,
        http_status: int | None,
        caller_gone: bool,
        gate_wait_s: float = 0.0,
        reason: str | None = None,
        gate_engine: str | None = None,
    ) -> None:
        """Record a request this process answered without relaying it.

        A request refused before any engine was chosen -- an unroutable path, a
        body that is not JSON, a missing, unknown or ambiguous model id -- and
        the catalog listing are answered here, so no engine served them and
        there is no usage to report. So is a caller that left while still
        uploading, for which no answer was ever sent. They belong in the record
        anyway: a record of what the router served that holds only what it did
        not forward omits precisely the requests a caller reports as broken,
        whose only other trace is a log line. The row carries the model id the
        caller named, and the empty string where none was ever read.

        The upstream is the self-answered sentinel rather than an engine origin,
        so a reader attributing rows per upstream never folds the router's own
        answers into a sink's traffic.

        The status is what the caller was sent, not what the router composed:
        a departure reported before the answer was handed over records as
        ``aborted`` whatever status the router put on it. That is a statement
        about the send and not about receipt, and ``_response`` states exactly
        what a ``completed`` row does and does not promise.

        ``http_status`` is the status the router composed, or None when the
        caller had gone before any answer was sent. ``caller_gone`` is the
        departure the answer's own send observed -- the caller's side of the
        exchange, which the router's own status line does not describe: a
        refusal answered to a caller that is no longer there is not the same
        event as a refusal received, and recording both as ``failed`` makes the
        record unable to distinguish a caller that got an empty answer from one
        that got nothing.
        """
        if caller_gone or http_status is None:
            status = STATUS_ABORTED
        elif 200 <= http_status < 300:
            status = STATUS_COMPLETED
        else:
            status = STATUS_FAILED
        self._record_receipt(
            accounting=StreamAccounting(),
            status=status,
            model_id=model_id,
            upstream=SELF_ANSWERED_UPSTREAM,
            caller_hint=self._caller_hint(scope),
            scope=scope,
            started_at=datetime.now(UTC),
            began=began,
            gate_wait_s=gate_wait_s,
            reason=reason,
            gate_engine=gate_engine,
        )

    @staticmethod
    def _repair_system_roles(
        payload: Mapping[str, Any], body: bytes
    ) -> tuple[Mapping[str, Any], bytes]:
        """Re-label mid-conversation system messages so the prefix can be reused.

        The DeepSeek-V4.1 encoder re-emits the ENTIRE tool block after every
        message whose role is ``system``, and agent harnesses inject one such
        message per turn -- a session hook, server instructions, a remaining-token
        notice. With a large tool set that rewrites tens of thousands of tokens at
        a fresh position on every request, so no two consecutive turns share a
        prefix and the cache can never be consulted usefully.

        Measured on this deployment 2026-09-16, one worker, identical task:
        conversational turns reused 1.6-4.2% of their prompt with the roles as
        sent, and 99.3-99.7% with them re-labelled. An ablation isolated the
        cause: removing ``context_management``, ``output_config`` or ``metadata``
        changed nothing, while re-labelling alone moved a 48,159-token turn from
        0.0% to 99.4%. Across a fleet the waste was the dominant cost of serving
        -- a width-1 phase spent 23.0 of 23.7 minutes of card time re-computing a
        prefix the engine would otherwise have had.

        ``user`` is the encoder's own reading rather than an invention: it treats
        a mid-conversation system message as a user turn when deciding where the
        assistant header goes, and says so. Only messages after the first are
        touched, because a leading system message is the conventional way to open
        a conversation and the encoder handles it without re-emitting tools. The
        body is re-encoded only when a message actually changed, so an untouched
        request passes through byte-for-byte.
        """
        messages = payload.get("messages") if isinstance(payload, Mapping) else None
        if not isinstance(messages, list):
            return payload, body
        repaired: list[Any] = []
        changed = False
        for index, message in enumerate(messages):
            if (
                index > 0
                and isinstance(message, Mapping)
                and message.get("role") == "system"
            ):
                amended = dict(message)
                amended["role"] = "user"
                repaired.append(amended)
                changed = True
            else:
                repaired.append(message)
        if not changed:
            return payload, body
        amended_payload = dict(payload)
        amended_payload["messages"] = repaired
        logger.info(
            "router prefix-repair relabelled=%d messages=%d",
            sum(
                1
                for index, message in enumerate(messages)
                if index > 0
                and isinstance(message, Mapping)
                and message.get("role") == "system"
            ),
            len(messages),
        )
        return amended_payload, json.dumps(
            amended_payload, ensure_ascii=False, separators=(",", ":")
        ).encode()

    @staticmethod
    def _clamp_output_tokens(
        payload: Mapping[str, Any], body: bytes, card: Mapping[str, Any]
    ) -> bytes:
        """Cap requested output so a prompt plus response fits the model window.

        The engine rejects a request whose declared output exceeds what the
        model window leaves after the prompt. Agent harnesses fix a large
        output reservation at launch and do not re-derive it when the model is
        switched mid-session, so a prompt that fits one engine can overflow a
        narrower one merely because the old reservation was carried over.
        Leaving a quarter of the window for the response mirrors the launcher
        convention and bounds every request without tokenizing the prompt here;
        a prompt beyond three quarters of the window is handled by the engine
        as before. The body is re-encoded only when a cap actually applied, so
        otherwise the request passes through byte-for-byte.
        """
        maximum = card.get("max_model_len")
        if not isinstance(maximum, int) or maximum <= 0:
            return body
        ceiling = max(1, maximum // 4)
        clamped: dict[str, Any] | None = None
        for field in ("max_tokens", "max_completion_tokens"):
            requested = payload.get(field)
            if isinstance(requested, int) and requested > ceiling:
                if clamped is None:
                    clamped = dict(payload)
                clamped[field] = ceiling
        if clamped is None:
            return body
        return json.dumps(clamped, ensure_ascii=False, separators=(",", ":")).encode()

    @staticmethod
    async def _request_body(receive: Receive) -> tuple[bytes, bool]:
        parts: list[bytes] = []
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return b"", True
            if message["type"] != "http.request":
                continue
            parts.append(message.get("body", b""))
            if not message.get("more_body", False):
                return b"".join(parts), False

    @staticmethod
    async def _wait_for_disconnect(receive: Receive) -> None:
        while True:
            if (await receive())["type"] == "http.disconnect":
                return

    @staticmethod
    async def _response(
        receive: Receive,
        send: Send,
        status: int,
        headers: list[tuple[bytes, bytes]],
        body: bytes,
    ) -> bool:
        """Send an answer this process composed, and report if the caller had gone.

        The departure is read on the same channel the relay reads, and read
        while the answer is still unsent: uvicorn marks a response complete
        inside the send that writes its body, and its channel then answers
        http.disconnect for a completed response exactly as it does for a
        caller that left, so a watch read after the hand-over reports every
        caller as gone. The hand-over carries no signal of its own either: a
        server that finds the caller gone when it writes the body returns from
        that send without raising, so the outcome of the send reports nothing
        either way.

        The sample is therefore taken here, before the answer changes hands,
        and the row's ``completed`` is what the answer's own send can promise
        -- the router composed the answer and handed it over with no departure
        reported first. It is not a promise that the caller read it, which
        nothing on this side of the server can state, and a departure landing
        in the gap between this read and the hand-over is not observable. A
        reader summing completed rows is counting answers sent, not answers
        received.

        Returns True when the caller had already gone, so the row records what
        the caller's side of the exchange showed rather than the status the
        router composed.
        """
        watcher = asyncio.create_task(RouterApp._wait_for_disconnect(receive))
        try:
            await send(
                {"type": "http.response.start", "status": status, "headers": headers}
            )
            # One turn of the loop, so a watcher that has an answer to give --
            # the caller is already gone -- gives it before the body is sent.
            # This is the last read the channel can answer: once the response
            # is complete it reports a departure for every caller alike.
            await asyncio.sleep(0)
            caller_gone = watcher.done()
            await send({"type": "http.response.body", "body": body})
        finally:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
        return caller_gone

    async def _json_error(
        self,
        scope: Mapping[str, Any],
        receive: Receive,
        send: Send,
        status: int,
        detail: str,
        *,
        model_id: str = "",
        began: float,
    ) -> None:
        """Answer a request this process refuses, and record that it did.

        Every error response the router produces itself leaves through here, so
        a new refusal path cannot widen what it answers without widening the
        record too -- which a call site remembered per branch cannot promise.
        """
        body = json.dumps(
            {"error": {"message": detail}}, separators=(",", ":")
        ).encode()
        caller_gone = await self._response(
            receive,
            send,
            status,
            [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
            ],
            body,
        )
        self._record_self_answer(
            scope, model_id, began, http_status=status, caller_gone=caller_gone
        )

    async def _overloaded_error(
        self,
        scope: Mapping[str, Any],
        receive: Receive,
        send: Send,
        *,
        model_id: str,
        began: float,
        retry_after_seconds: int,
        gate_wait_s: float = 0.0,
        message: str = "router generation queue wait limit exceeded",
        reason: str | None = None,
        gate_engine: str | None = None,
    ) -> None:
        """Return the native overload shape after a generation wait expires.

        ``reason`` distinguishes the two events that produce this same 529: a
        wait that outlasted its bound, and the gate answering a held request
        because the router is shutting down. Both are retried by a client that
        honours ``Retry-After``; the receipt keeps them apart so a reader can
        count what a restart cost rather than infer it from a status alone.

        ``gate_engine`` names the queue the request expired at, in the
        receipt's own field rather than appended to ``reason``. With one gate
        per engine, a refusal says which engine's width was saturated, and the
        self-answered sentinel still says the router rather than an engine
        produced the row.
        """
        body = json.dumps(
            {
                "type": "error",
                "error": {
                    "type": "overloaded_error",
                    "message": message,
                },
            },
            separators=(",", ":"),
        ).encode()
        caller_gone = await self._response(
            receive,
            send,
            529,
            [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode()),
                (b"retry-after", str(retry_after_seconds).encode()),
            ],
            body,
        )
        self._record_self_answer(
            scope,
            model_id,
            began,
            http_status=529,
            caller_gone=caller_gone,
            gate_wait_s=gate_wait_s,
            reason=reason,
            gate_engine=gate_engine,
        )


def create_router_app(
    resolver: UpstreamResolver,
    *,
    lane_document: Path | None = None,
    gate_file: Path | None = None,
    request_receipts_path: Path | None = None,
    receipt_max_rows_per_s: float | None = None,
    receipt_window_s: float | None = None,
) -> RouterApp:
    """Build the ASGI application around an injected upstream resolver."""
    return RouterApp(
        resolver,
        lane_document=lane_document,
        gate_file=gate_file,
        request_receipts_path=request_receipts_path,
        receipt_max_rows_per_s=receipt_max_rows_per_s,
        receipt_window_s=receipt_window_s,
    )


def serve_router(
    resolver: UpstreamResolver,
    *,
    host: str = "0.0.0.0",
    port: int,
    lane_document: Path | None = None,
    gate_file: Path | None = None,
    request_receipts_path: Path | None = None,
    receipt_max_rows_per_s: float | None = None,
    receipt_window_s: float | None = None,
    timeout_graceful_shutdown: float = DEFAULT_GRACEFUL_SHUTDOWN_SECONDS,
) -> None:
    """Run the router ASGI application with the serving runtime."""
    import uvicorn

    # uvicorn configures its own loggers and leaves everyone else on the root
    # logger, which defaults to WARNING -- so every INFO this module emits was
    # dropped before reaching the job log. Measured 2026-09-15: 32 requests
    # routed with zero lines from this module, including the upstream-preference
    # diagnostic that has been silently absent since it was written. A
    # diagnostic that cannot be read is not a diagnostic, so attach a handler
    # rather than assume one.
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    app = create_router_app(
        resolver,
        lane_document=lane_document,
        gate_file=gate_file,
        request_receipts_path=request_receipts_path,
        receipt_max_rows_per_s=receipt_max_rows_per_s,
        receipt_window_s=receipt_window_s,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host=host,
            port=port,
            # The grace that bounds a relay already streaming when the signal
            # arrives. It is named here rather than left unset because unset
            # means "wait forever", so a shutdown could never complete while a
            # long generation held its connection.
            timeout_graceful_shutdown=timeout_graceful_shutdown,
        )
    )
    # uvicorn installs its own handler for SIGTERM and SIGINT, so the release
    # is chained in front of it rather than installed beside it: uvicorn's
    # handler is what begins closing connections, and the gate must have
    # answered its waiters before that happens. Wrapping the bound method on
    # the server instance works because uvicorn installs `self.handle_exit`.
    uvicorn_handle_exit = server.handle_exit

    def handle_exit(sig: int, frame: object = None) -> None:
        app.initiate_shutdown()
        uvicorn_handle_exit(sig, frame)

    server.handle_exit = handle_exit
    server.run()
