"""Draw the receipt record's extent against the ledger rows before and after the
index was rebuilt from the whole record.

Run with any interpreter carrying matplotlib; it writes
``ledger-windows-over-the-record.svg`` beside itself. The instants are the
published document's own: the pre-rebuild capture published at 01:24:35Z and
the rebuild's publish at 02:08:26Z on 2026-12-05, each row's covered seconds
taken backwards from that instant, with the first and last receipt the
independent pass read. The right panel zooms on the segment boundary, where the
earliest segment's name and its first receipt's timestamp differ by a day.
"""

from datetime import datetime, timedelta, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).with_name("ledger-windows-over-the-record.svg")

UTC = timezone.utc
DATE = mdates.date2num


def at(text: str) -> float:
    return DATE(datetime.fromisoformat(text).astimezone(UTC))


FIRST_RECEIPT = at("2026-11-20T00:00:05.826767+00:00")
LAST_RECEIPT = at("2026-12-05T02:08:21.566362+00:00")
CAPTURED_PUBLISH = at("2026-12-05T01:24:35+00:00")
REBUILT_PUBLISH = at("2026-12-05T02:08:26+00:00")

CAPTURED_WEEK = 210_266.69
REBUILT_WEEK = 604_797.07
REBUILT_MONTH = 1_303_695.74

BLUE = "#2b6cb0"
GREY = "#929292"
DARK = "#4a4a4a"
MARKER = "#777777"

RECORD_ROW = 2.0
ROWS = [
    ("week row, before rebuild", 1.0, CAPTURED_WEEK, CAPTURED_PUBLISH, GREY),
    ("week row", 0.0, REBUILT_WEEK, REBUILT_PUBLISH, BLUE),
    ("month row", -1.0, REBUILT_MONTH, REBUILT_PUBLISH, BLUE),
]


def days(seconds: float) -> str:
    return f"{seconds / 86400.0:.2f} d"


def main() -> None:
    plt.style.use(
        Path.home() / ".config" / "matplotlib" / "stylelib" / "data-ink.mplstyle"
    )
    fig, (ax, zoom) = plt.subplots(
        1, 2, figsize=(14.0, 7.2), gridspec_kw={"width_ratios": [3.0, 1.15]}
    )

    height = 0.55
    for label, y, covered, ends, colour in ROWS:
        start = ends - covered / 86400.0
        ax.barh(y, ends - start, height=height, left=start, color=colour, zorder=3)
        ax.text(
            (start + ends) / 2,
            y,
            days(covered),
            va="center",
            ha="center",
            color="white" if colour == BLUE else "#1a1a1a",
            zorder=4,
        )

    ax.hlines(RECORD_ROW, FIRST_RECEIPT, LAST_RECEIPT, color=GREY, linewidth=2.4, zorder=3)
    ax.axvline(FIRST_RECEIPT, color=MARKER, linewidth=1.2, linestyle=":", zorder=2)

    ax.set_yticks([RECORD_ROW] + [row[1] for row in ROWS])
    ax.set_yticklabels(["receipt record"] + [row[0] for row in ROWS])
    ax.set_ylim(-1.75, 2.6)
    ax.set_xlim(at("2026-11-16T00:00:00+00:00"),
                at("2026-12-06T12:00:00+00:00"))
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)

    zoom.set_xlim(at("2026-11-18T18:00:00+00:00"),
                  at("2026-11-20T18:00:00+00:00"))
    zoom.axvline(at("2026-11-19T00:00:00+00:00"), color=MARKER, linewidth=1.2,
                 linestyle=":", zorder=2)
    zoom.annotate(
        "segment name\nsays 19 Nov",
        xy=(at("2026-11-19T00:00:00+00:00"), 0.12),
        xytext=(8, 34),
        textcoords="offset points",
        ha="left",
        va="center",
        color=DARK,
    )
    zoom.plot([FIRST_RECEIPT], [0.0], marker="o", markersize=9, color=BLUE, zorder=4)
    zoom.hlines(0.0, FIRST_RECEIPT, at("2026-11-20T18:00:00+00:00"),
                color=BLUE, linewidth=3.0, zorder=3)
    zoom.annotate(
        "first receipt\n20 Nov 00:00:05",
        xy=(FIRST_RECEIPT, 0.0),
        xytext=(6, -40),
        textcoords="offset points",
        ha="left",
        va="center",
        color="#1a1a1a",
    )
    zoom.set_ylim(-0.55, 0.55)
    zoom.set_yticks([])
    zoom.xaxis.set_major_locator(mdates.DayLocator())
    zoom.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    zoom.set_xlabel("the segment boundary")
    for side in ("top", "right", "left"):
        zoom.spines[side].set_visible(False)

    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()