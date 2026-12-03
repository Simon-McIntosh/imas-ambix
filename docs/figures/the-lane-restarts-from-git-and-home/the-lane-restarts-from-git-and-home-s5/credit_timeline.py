"""Draw the credited coverage across a silence in the serve record.

The top row is the coverage the receipts alone support: the spans the record
accounts for, with a gap where the recorder stopped. The bottom row is what the
report states: one continuous coverage, with the silent stretch credited and
named at its source. The two rows share one time axis, so the credit is visible
as the difference it makes rather than as a number beside it.

Credits under a minute are counted by the ledger but not drawn: at this scale
they are a hairline, and everything a reader can see is a stretch long enough
to read.
Reads the published index snapshot, because the day files no longer hold the
rows for the silent stretch.
"""

from __future__ import annotations

import datetime as _dt
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from imas_ambix.agent import watch  # noqa: E402
from imas_ambix.agent.telemetry_index import TelemetryIndex  # noqa: E402

try:
    plt.style.use("data-ink")
except OSError:
    # The sheet is installed under the user config directory, which matplotlib
    # only searches when it can write its cache there.
    plt.style.use(str(Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle"))

LANE_DIR = Path.home() / "public" / "imas-ambix"
RECORDED = "#929292"
CREDITED = "#2e8b57"

WINDOW_START = _dt.datetime(2026, 11, 19, 0, 0, tzinfo=_dt.UTC)
WINDOW_END = _dt.datetime(2026, 11, 19, 12, 0, tzinfo=_dt.UTC)
HERE = Path(__file__).resolve().parent


def _hours(epoch: float) -> float:
    return (epoch - WINDOW_START.timestamp()) / 3600.0


def _draw_spans(axis, spans, row: float, colour: str, height: float) -> None:
    for begin, finish in spans:
        left = max(_hours(begin), 0.0)
        right = min(_hours(finish), 12.0)
        if right <= left:
            continue
        axis.add_patch(
            plt.Rectangle(
                (left, row - height / 2),
                right - left,
                height,
                facecolor=colour,
                edgecolor="none",
                zorder=3,
            )
        )


def main(argv: list[str]) -> int:
    snapshot = Path(argv[1])
    scratch = Path(os.environ["TMPDIR"])
    target = scratch / "watch-index-figure.sqlite3"
    with target.open("wb") as out:
        subprocess.run(["zstd", "-d", "-c", str(snapshot)], stdout=out, check=True)

    now = _dt.datetime(2026, 12, 3, 0, 0, tzinfo=_dt.UTC).timestamp()
    start, end = WINDOW_START.timestamp(), WINDOW_END.timestamp()
    with TelemetryIndex.readonly(target, timeout=60.0) as index:
        part = index.partitioned_total(watch.PROMPT_TOKENS, start, end)
        month = watch.ledger(index, now=now, requests=watch.RequestLog(LANE_DIR), prices=[])
    spans = [span for span in part.spans if span[1] > start and span[0] < end]
    credits = [
        credit
        for period in month
        if period.label == "1 month"
        for credit in period.credits
        if credit.end > start and credit.start < end and credit.seconds >= 60.0
    ]

    figure, axis = plt.subplots(figsize=(14, 4.6))
    _draw_spans(axis, spans, 1.0, RECORDED, 0.34)
    _draw_spans(axis, spans, 0.0, RECORDED, 0.34)
    for credit in credits:
        _draw_spans(axis, [(credit.start, credit.end)], 0.0, CREDITED, 0.34)

    for credit in credits:
        midpoint = (_hours(credit.start) + _hours(credit.end)) / 2
        hours = credit.seconds / 3600.0
        axis.annotate(
            f"credited {hours:.2f} h\n{credit.source}",
            xy=(midpoint, 0.0),
            xytext=(midpoint, -0.55),
            ha="center",
            va="top",
            fontsize=14,
            color=CREDITED,
            arrowprops={"arrowstyle": "-", "color": CREDITED, "linewidth": 1.2},
        )

    axis.set_xlim(0, 12)
    axis.set_ylim(-0.95, 1.45)
    axis.set_yticks([1.0, 0.0])
    axis.set_yticklabels(["receipts alone", "reported"])
    axis.set_xticks(range(0, 13, 2))
    axis.set_xlabel("19 November 2026 [h UTC]")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0.0)
    axis.legend(
        handles=[
            Patch(facecolor=RECORDED, edgecolor="none", label="recorded"),
            Patch(facecolor=CREDITED, edgecolor="none", label="credited"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=2,
        frameon=False,
        fontsize=14,
    )
    figure.tight_layout()
    figure.savefig(HERE / "credit-timeline.svg", format="svg")
    print("# recorded spans:", len(spans), flush=True)
    for begin, finish in spans:
        print(f"# span {begin:.0f} {finish:.0f} {(finish - begin) / 3600.0:.3f} h", flush=True)
    for credit in credits:
        print(
            f"# credit {credit.seconds / 3600.0:.3f} h {credit.source} "
            f"in={credit.tokens_in} out={credit.tokens_out}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))