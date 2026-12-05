"""Draw the seconds a period row's use figure covers, before and after counting once.

The left panel reads two measurements of the live receipts record, at one fixed
instant, one with each revision's index code. The record holds one stretch of
readings in two daily files, so the revision that counts both gives the week row
a use figure covering more seconds than the week holds. The right panel is the
two-file fixture, whose day row overruns its own period at the base revision and
stops at the period here.

Run with the two measurement outputs as arguments, base revision first:

    python a_window_held_twice_doubles_its_span.py base.json this.json

Each measurement's ``index.week`` carries the week row drawn. The fixture
figures are the two test arms' day rows at the same revisions. The period each
row is measured against is drawn as a dotted line.

The SVG is written beside this file.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

STYLE = Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle"
SVG = Path(__file__).with_name("a_window_held_twice_doubles_its_span.svg")
BASE = "base revision"
THIS = "this revision"
COLOURS = {THIS: "#2b6cb0", BASE: "#929292"}
LIMIT = "#5c5c5c"

#: The two-file fixture's day row: seconds its use figure covers, per revision.
FIXTURE = {BASE: 122400.0, THIS: 86400.0}


def live_week(base_path: str, this_path: str) -> dict[str, float]:
    rows: dict[str, float] = {}
    for name, path in ((BASE, base_path), (THIS, this_path)):
        document = json.loads(Path(path).read_text(encoding="utf-8"))
        week = document.get("index", document)["week"][0]
        rows[name] = float(week["mean_running_covers"])
        rows[name] = float(week["mean_running_covers"])
    return rows


def draw(ax, values, period, unit, ticks, labels, xlabel):
    xmax = max(max(float(value) for value in values.values()), period) / unit * 1.12
    for offset, name in ((-0.16, BASE), (0.16, THIS)):
        seconds = float(values[name])
        ax.barh(
            [offset],
            [seconds / unit],
            height=0.26,
            color=COLOURS[name],
            zorder=3,
        )
        ax.text(
            seconds / unit + xmax * 0.02,
            offset,
            f"{seconds:,.0f} s",
            va="center",
            ha="left",
            color=COLOURS[name],
            zorder=4,
        )
    ax.axvline(period / unit, color=LIMIT, linestyle=":", linewidth=1.2, zorder=2)
    ax.text(
        period / unit,
        0.42,
        f"the period: {period:,.0f} s",
        ha="center",
        va="bottom",
        color=LIMIT,
    )
    ax.set_yticks([])
    ax.set_ylim(-0.55, 0.55)
    ax.set_xlim(0.0, xmax)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlabel(xlabel)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    plt.style.use(STYLE)
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.0, 7.2))
    draw(
        left,
        live_week(argv[1], argv[2]),
        604800.0,
        86400.0,
        [0, 2, 4, 6, 8],
        ["0", "2", "4", "6", "8 days"],
        "seconds the week row covers, live record",
    )
    draw(
        right,
        FIXTURE,
        86400.0,
        3600.0,
        [0, 6, 12, 18, 24, 30, 36],
        ["0", "6", "12", "18", "24", "30", "36 h"],
        "seconds the day row covers, two-file fixture",
    )
    handles = [
        Patch(color=COLOURS[BASE], label=BASE),
        Patch(color=COLOURS[THIS], label=THIS),
    ]
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
    )
    figure.tight_layout(rect=(0.01, 0.0, 0.99, 0.9))
    figure.savefig(SVG)


if __name__ == "__main__":
    main(sys.argv)
