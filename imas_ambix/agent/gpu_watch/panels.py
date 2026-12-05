"""The view: every server, every lane, the ledger and the queue in one column.

The page is a stack of sections from :mod:`imas_ambix.agent.watch_style`, each
a bold title over a table as wide as the terminal; nothing is framed. In
reading order:

* one section per server: its state and totals on the title line, then one
  row per job with its cards' utilisation now, their rolling mean and their
  memory as bars that fill their columns;
* one section per lane, which is ``llm-watch``'s own, so a lane here and the
  same lane there are one set of figures drawn one way;
* the period ledger;
* the queue of every watched server, which takes the lines that are left.

Temperature and power are a server's, not a card's, on this page: the hottest
card and the summed draw sit on the server's title line.

A figure nothing measured is a dash, never a zero.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from rich.markup import escape
from rich.padding import Padding
from rich.table import Table
from rich.text import Text

from imas_ambix.agent import llm_watch
from imas_ambix.agent.watch_style import (
    DASH,
    DEFAULT_WIDTH,
    NARROW_WIDTH,
    fmt_ctx,
    head,
    line_count,
    meter,
    page,
    ramp,
    section,
)

if TYPE_CHECKING:
    from rich.constrain import Constrain

    from imas_ambix.agent.gpu_watch.fleet import Card, Job, Reading
    from imas_ambix.agent.gpu_watch.lane import Lane

#: Queue rows the page keeps whenever there are that many jobs to show.
MIN_QUEUE_ROWS = 10

#: Die temperature at which the cards start to throttle, °C.
THROTTLE_C = 84.0

#: Lines the queue spends on its title and its row of labels.
QUEUE_HEAD_LINES = 2

#: The longest a card's bar is drawn, in cells.
MAX_BAR_CELLS = 40


def ranges(indices: list[int]) -> str:
    """Card indices as ``0-1 3``, so a row naming many cards stays short."""
    out: list[str] = []
    run: list[int] = []
    for index in [*sorted(indices), None]:
        if run and index == run[-1] + 1:
            run.append(index)
            continue
        if run:
            out.append(f"{run[0]}-{run[-1]}" if len(run) > 1 else f"{run[0]}")
        run = [index] if index is not None else []
    return " ".join(out)


def clock() -> str:
    return f"[dim]{time.strftime('%H:%M:%S')}[/]"


# ── servers ──────────────────────────────────────────────────────────


def _down(reading: Reading) -> bool:
    low = (reading.state or "").lower()
    return "drain" in low or "down" in low


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def server_title(reading: Reading) -> str:
    """The server in one line: what it is, its state, the cards held, its totals.

    The hottest card and the summed draw are over the cards that were read,
    which may be fewer than the server holds.
    """
    server = reading.server
    word = (reading.state or "unknown").split()[0]
    low = word.lower()
    if _down(reading):
        state = f"[bold red]{word.upper()}[/]"
    elif "alloc" in low or "mix" in low:
        state = f"[green]{word}[/]"
    else:
        state = f"[dim]{word}[/]"
    bits = [f"[bold]{server.name}[/]", server.hardware, state]
    if reading.group:
        bits.append(f"Group {reading.group}")
    if server.cards:
        # An unallocated card is idle capacity, so only a full server is green.
        share = 100.0 * reading.allocated_count / server.cards
        bits.append(
            f"[{ramp(share, 100.0, 50.0)}]{reading.allocated_count}/"
            f"{server.cards}[/] cards allocated"
        )
    elif reading.allocated_count:
        bits.append(f"{reading.allocated_count} cards allocated")
    temps = [card.temp for card in reading.cards if card.temp is not None]
    if temps:
        hottest = max(temps)
        colour = ramp(hottest, 75.0, THROTTLE_C, inverted=True)
        bits.append(f"[{colour}]{hottest:.0f} °C[/] max")
    draws = [card.watts for card in reading.cards if card.watts is not None]
    if draws:
        bits.append(f"{sum(draws) / 1000.0:.2f} kW")
    return " [dim]·[/] ".join(bits)


#: Blank cells to the left of every column after the first.
GAP = 2

#: Cells the card rows are set in from the server's title, which groups them
#: under it.
CARD_INDENT = 2


def column_cells(width: int) -> int:
    """Cells each of a card's three bar columns holds on a page ``width`` wide."""
    name = 28 if width >= NARROW_WIDTH else 20
    return (width - CARD_INDENT - name) // 3 - GAP


def bar_cells(width: int) -> int:
    """Cells a card's bar takes: its column, less the percentage after it.

    The bar and its percentage fill the column exactly, so the last
    percentage ends on the page's right edge.
    """
    return max(6, column_cells(width) - 5)


def _card_table(width: int) -> Table:
    """A naming column, then three equal columns that end on the right edge."""
    column = column_cells(width)
    table = Table(box=None, padding=(0, 0, 0, GAP), pad_edge=False, show_header=False)
    table.add_column(
        "",
        width=width - CARD_INDENT - 3 * (column + GAP),
        no_wrap=True,
        overflow="ellipsis",
    )
    for _ in range(3):
        table.add_column("", width=column, no_wrap=True, overflow="ellipsis")
    return table


def _level(value: float | None, cells: int) -> str:
    """A bar that is green when full, with a red figure when nearly empty.

    An empty bar has no filled cell to carry its colour, so the percentage
    takes the red: an idle card is the waste, and must not be the quietest
    row on the page.
    """
    text = meter(value, "good", cells)
    if value is None or ramp(value, 80, 40) != "red":
        return text
    bar, _, figure = text.rpartition(" ")
    return f"{bar} [red]{figure}[/]"


def job_groups(reading: Reading) -> list[tuple[str, list[Card]]]:
    """The readable cards as ``(job name, cards)``, one per job, in card order.

    Cards of different jobs carry unrelated loads, so a mean is only taken
    within one job. Readable cards no job holds form a last, unnamed group.
    """
    names = {job.id: job.label for job in reading.jobs}
    groups: list[tuple[str, list[Card]]] = []
    placed: set[int] = set()
    held = sorted(reading.job_cards.items(), key=lambda item: min(item[1], default=0))
    for job, indices in held:
        group = [
            c for c in reading.cards if c.index in indices and c.index not in placed
        ]
        if group:
            groups.append((names.get(job, ""), group))
            placed.update(c.index for c in group)
    rest = [c for c in reading.cards if c.index not in placed]
    if rest:
        groups.append(("", rest))
    return groups


def _card_name(indices: list[int], job: str = "") -> str:
    """A card range, then the name of the job holding those cards."""
    label = f"gpu {ranges(indices)}"
    return f"{label}  [dim]{escape(job)}[/]" if job else label


def server_section(
    reading: Reading, window: int, width: int, note: str = ""
) -> list[object]:
    """One server: its title line, then one row for each job's cards.

    A row is three bars: utilisation now, its mean over the window, and
    memory, each averaged over the cards one job holds and never across jobs,
    with the job named beside its cards. Every bar is green when full and red
    when empty, because an idle card is the waste. Cards another account's
    job holds cannot be read, so they are named together on one row of
    dashes, and the host's own load closes the table. ``note`` is set at the
    right of the title.
    """
    cells = bar_cells(width)
    table = _card_table(width)
    groups = job_groups(reading)
    head(table, ["card", "util now", f"util {window}s", "memory"])
    read = reading.cards
    hidden = reading.unreadable
    if hidden:
        table.add_row(_card_name(hidden, "other accounts"), *[f"[dim]{DASH}[/]"] * 3)
    for job, group in groups:
        table.add_row(
            _card_name([c.index for c in group], job),
            _level(_mean([c.util for c in group]), cells),
            _level(_mean([c.util_mean for c in group]), cells),
            _level(_mean([c.mem for c in group]), cells),
        )
    if reading.host is not None:
        cpu, cpu_mean, ram = reading.host
        table.add_row(
            "[dim]host[/]",
            f"[dim]cpu {cpu:.0f}%[/]",
            f"[dim]cpu {cpu_mean:.0f}%[/]",
            f"[dim]ram {ram:.0f}%[/]",
        )
    body: list[object] = []
    if _down(reading):
        # A drained or down node is the usual reason there are no card rows.
        detail = f" — {escape(reading.reason)}" if reading.reason else ""
        body.append(
            Text.from_markup(
                f"[red]no job can start here{detail}; an administrator must "
                f"resume the node[/]"
            )
        )
    if read or hidden or reading.host is not None:
        body.append(Padding(table, (0, 0, 0, CARD_INDENT)))
    else:
        body.append(
            Text.from_markup(
                "[dim]no card readings — cards are read through a running "
                "job of this account[/]"
            )
        )
    return section(server_title(reading), body, width, note=note)


# ── lanes and ledger ─────────────────────────────────────────────────


def lane_section(
    lane: Lane, width: int, where: str = "", queue: dict | None = None
) -> list[object]:
    """One lane as ``llm-watch`` draws it, titled with its model and context.

    ``where`` is the server and the cards the lane runs on. It is given only
    when the page draws several lanes, which it tells apart; a lone lane's
    cards are the row of the card table that carries its job. ``queue`` is
    the work lined up for the lane, drawn as a band of its own when given.
    """
    facts = [where]
    if lane.context is not None:
        facts.append(f"{fmt_ctx(lane.context)} ctx")
    return llm_watch.lane_section(
        {"lane": lane.lane, "live": lane.live, "queue": queue,
         "callers": lane.callers},
        width,
        title=llm_watch.lane_title(lane.model, [fact for fact in facts if fact]),
        note="",
    )


def no_document(reason: str = "") -> Text:
    """The line that stands where the lanes would be, with why when known."""
    detail = f"[dim] — {escape(reason)}[/]" if reason else ""
    return Text.from_markup(f"[yellow]no lane document read[/]{detail}")


def lane_sections(
    readings: list[Reading],
    lanes: list[Lane],
    width: int,
    reason: str = "",
    queue: dict | None = None,
) -> list[object]:
    """Every lane; several are each titled with where they are served from.

    The cards are read from the server's job that holds the lane, so a lane
    and the card rows above it can be matched. ``queue`` is the work lined
    up behind the router that every lane shares, so it is drawn once, under
    the first lane.
    """
    if not lanes:
        return section("[bold]lane[/]", [no_document(reason)], width)
    held = {
        job_id: (reading.server.name, cards)
        for reading in readings
        for job_id, cards in reading.job_cards.items()
    }
    several = len(readings) > 1
    parts: list[object] = []
    for lane in lanes:
        server, cards = held.get(lane.job_id or "", (lane.server, set()))
        bits = [
            server if several or not cards else "",
            f"gpu {ranges(sorted(cards))}" if cards else "",
        ]
        where = " ".join(bit for bit in bits if bit) if len(lanes) > 1 else ""
        parts += lane_section(lane, width, where, None if parts else queue)
    return parts


def ledger_section(
    ledger: list | None, published_at: object, width: int,
    slots: float | None = None,
) -> list:
    """Tokens and their cost per period, as ``llm-watch`` draws them."""
    return section(
        "[bold]ledger[/]",
        [llm_watch.ledger_table(
            ledger, published_at=published_at, width=width, slots=slots)],
        width,
    )


# ── queue ────────────────────────────────────────────────────────────


def ordered_jobs(jobs: list[Job]) -> list[Job]:
    """Running jobs first, then pending; within each, group A, B, the rest."""
    return sorted(
        jobs,
        key=lambda job: (1 if job.pending else 0, job.group or "Z"),
    )


def _placement(job: Job, where: str) -> str:
    """Where a job runs, or why it does not yet."""
    if job.pending:
        return " · ".join(bit for bit in ("pending", job.waits_on) if bit)
    if job.running:
        return where or DASH
    return " · ".join(bit for bit in (where, job.state.lower()) if bit)


def queue_section(
    readings: list[Reading], width: int, rows: int | None = None
) -> list[object]:
    """The queue of every watched server, any user: running, then pending.

    This is where another account's load shows, since its cards cannot be
    read. ``rows`` bounds the table to the lines the screen has left; jobs
    that do not fit are counted on a last line, never cut silently. The title
    counts the jobs, so the totals are read without counting rows. The
    ``server`` column is where a job runs, and for a pending job the
    scheduler's reason it has not started, as ``squeue`` itself pairs them;
    a state other than running or pending is named beside the server.
    """
    jobs: dict[str, tuple[Job, str, int]] = {}
    for reading in readings:
        for job in reading.jobs:
            where = reading.server.name if job.running else ""
            jobs.setdefault(job.id, (job, where, reading.gpus(job)))
    table = Table(
        box=None, padding=(0, 0, 0, GAP), pad_edge=False, show_header=False, expand=True
    )
    for name_width in (8, 10):
        table.add_column("", width=name_width, no_wrap=True, overflow="ellipsis")
    table.add_column("", ratio=1, no_wrap=True, overflow="ellipsis")
    table.add_column(
        "",
        width=24 if width >= NARROW_WIDTH else 18,
        no_wrap=True,
        overflow="ellipsis",
    )
    table.add_column("", width=9, justify="right", no_wrap=True)
    table.add_column("", width=5, justify="right", no_wrap=True)
    head(table, ["job", "user", "name", "server", "elapsed", "cards"])
    every = [job for job, _, _ in jobs.values()]
    running = sum(1 for job in every if job.running)
    waiting = sum(1 for job in every if job.pending)
    title = f"[bold]slurm[/]  [dim]{running} running · {waiting} pending[/]"
    if not every:
        table.add_row("[dim]idle[/]", "", "", "", "", "")
        return section(title, [table], width)
    ordered = ordered_jobs(every)
    shown = ordered
    if rows is not None and len(ordered) > rows:
        shown = ordered[: max(1, rows - 1)]
    for job in shown:
        _, where, held = jobs[job.id]
        colour = (
            "dim"
            if job.pending
            else {"A": "green", "B": "cyan"}.get(job.group or "", "default")
        )
        cells = (
            job.id,
            job.user,
            job.label,
            _placement(job, where),
            DASH if job.pending else job.span,
            f"{held}" if held else DASH,
        )
        table.add_row(*[f"[{colour}]{escape(cell)}[/]" for cell in cells])
    rest = ordered[len(shown) :]
    if rest:
        pending = sum(1 for job in rest if job.pending)
        table.add_row(
            f"[dim]+{len(rest)} more[/]",
            "",
            f"[dim]{pending} of them pending[/]",
            "",
            "",
            "",
        )
    return section(title, [table], width)


# ── the page ─────────────────────────────────────────────────────────


def view(
    readings: list[Reading],
    lanes: list[Lane],
    ledger: list | None,
    window: int,
    *,
    published_at: object = None,
    size: tuple[int, int] | None = None,
    footer: str = "",
    reason: str = "",
    width: int = DEFAULT_WIDTH,
    work: dict | None = None,
) -> Constrain:
    """The whole page: servers, lanes, the ledger, then the queue.

    ``size`` is the screen as ``(columns, lines)``, with zero lines for a
    page that is printed and not fitted. Fitted, the queue takes every line
    left to it. When that is fewer than :data:`MIN_QUEUE_ROWS` for the jobs
    there are, the ledger is left out.
    ``reason`` is why there is no lane document, shown where the lanes would
    be. ``work`` is the dispatcher's count of the work lined up for the lanes.
    """
    tail: list[object] = [Text.from_markup(footer)] if footer else []
    jobs = len({job.id for reading in readings for job in reading.jobs})
    wanted = min(MIN_QUEUE_ROWS, jobs)
    fitted = bool(size and size[1])

    def above(with_ledger: bool) -> list[object]:
        parts: list[object] = []
        for at, reading in enumerate(readings):
            parts += server_section(reading, window, width, note="" if at else clock())
        if not readings:
            parts += section(
                "[bold]servers[/]",
                [Text.from_markup("[yellow]no server found[/]")],
                width,
            )
        parts += lane_sections(readings, lanes, width, reason, work)
        if with_ledger:
            parts += ledger_section(
                ledger, published_at, width,
                llm_watch.gate_slots(lane.lane for lane in lanes),
            )
        return parts

    def rows_left(parts: list[object]) -> int | None:
        if not fitted:
            return None
        # The footer stands one blank line below the queue.
        foot = line_count(tail, width) + 1 if tail else 0
        return size[1] - line_count(parts, width) - QUEUE_HEAD_LINES - foot

    parts = above(True)
    rows = rows_left(parts)
    if rows is not None and rows < wanted:
        parts = above(False)
        rows = rows_left(parts)
    queue = queue_section(readings, width, None if rows is None else max(1, rows))
    if tail:
        return page([*parts, *queue, *tail], width)
    return page([*parts, *queue[:-1]], width)
