"""Draw what the recovered hours add, and the one day they leave short.

The left panel is each day of 13-19 November 2026: the prompt tokens the
durable record holds against the snapshot's own first-to-last counter
difference for that day. Six days agree exactly; 19 November falls short
because the live receipts cover 16.9 of its hours before the snapshot hours
are consulted, and an hour the receipts already hold is taken once, so the
snapshot's fuller hours for those hours are not used.

The right panel is the prompt-token difference of every comparison the node
made, in percent, against the 2 percent bound each is judged by.

Run with the two measurement outputs as arguments:

    python recovered_hours_reach_back_and_a_sparse_day_falls_short.py \
        evidence-report.json compare-report.json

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
SVG = Path(__file__).with_name(
    "recovered_hours_reach_back_and_a_sparse_day_falls_short.svg"
)
RECORD = "durable record"
SNAPSHOT = "snapshot counter difference"
COLOURS = {RECORD: "#2b6cb0", SNAPSHOT: "#929292"}
SHORT = "#c0392b"
LIMIT = "#5c5c5c"


def days(path: str):
    report = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = sorted(report["snapshot_days"].items())
    return [label[5:] for label, _ in rows], [row for _, row in rows]


def comparisons(evidence: str, compare: str):
    report = json.loads(Path(compare).read_text(encoding="utf-8"))
    ev = json.loads(Path(evidence).read_text(encoding="utf-8"))
    out = []
    for label, row in report["windows"].items():
        out.append((label, row["prompt_delta_pct"]))
    for label, row in report["receipt_days"].items():
        out.append((label[5:], row["prompt_delta_pct"]))
    for label, row in ev["snapshot_days"].items():
        if abs(row["prompt_delta_pct"]) > 2.0:
            out.append((label[5:], row["prompt_delta_pct"]))
    return out


def draw_days(ax, labels, rows):
    unit = 1e9
    width = 0.36
    for index, row in enumerate(rows):
        measured = float(row["record"]["prompt"]) / unit
        independent = float(row["snapshot"]["prompt"]["total"]) / unit
        short = abs(row["prompt_delta_pct"]) > 2.0
        ax.bar(
            index - width / 2,
            independent,
            width,
            color=COLOURS[SNAPSHOT],
            zorder=2,
        )
        ax.bar(
            index + width / 2,
            measured,
            width,
            color=SHORT if short else COLOURS[RECORD],
            zorder=3,
        )
        if short:
            ax.text(
                index + width / 2,
                measured + 0.25,
                f"{measured:.2f}\nof {independent:.2f}",
                ha="center",
                va="bottom",
                color=SHORT,
                fontsize=11,
            )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, 10.6)
    ax.set_ylabel("prompt tokens [10⁹]")
    ax.set_xlabel("day of November 2026")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_percent(ax, rows):
    positions = list(range(len(rows)))
    for position, (_, value) in enumerate(rows):
        short = abs(value) > 2.0
        if short:
            ax.barh(
                position,
                value,
                height=0.5,
                color=SHORT,
                zorder=3,
            )
        ax.plot(
            [value],
            [position],
            marker="o",
            markersize=5,
            color=SHORT if short else COLOURS[RECORD],
            zorder=4,
        )
        ax.text(
            -24.0 if short else value + 1.2,
            position - 0.42 if short else position,
            f"{value:+.2f}%" if abs(value) < 10 else f"{value:+.1f}%",
            va="bottom" if short else "center",
            ha="center" if short else "left",
            color=SHORT if short else COLOURS[RECORD],
            fontsize=11,
            zorder=5,
        )
    for bound in (-2.0, 2.0):
        ax.axvline(bound, color=LIMIT, linestyle=":", linewidth=1.2, zorder=2)
    ax.text(
        -32.0,
        -0.9,
        "dotted: the ±2% bound",
        ha="center",
        va="bottom",
        color=LIMIT,
        fontsize=11,
    )
    ax.set_yticks(positions)
    ax.set_yticklabels([label for label, _ in rows])
    ax.set_xlim(-60.0, 26.0)
    ax.set_ylim(len(rows) - 0.2, -1.2)
    ax.set_xlabel("difference from the independent count [%]")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__)
    plt.style.use(STYLE)
    labels, rows = days(argv[1])
    figure, (left, right) = plt.subplots(1, 2, figsize=(14.0, 7.2))
    draw_days(left, labels, rows)
    draw_percent(right, comparisons(argv[1], argv[2]))
    handles = [Patch(color=COLOURS[RECORD], label=RECORD)]
    handles.append(Patch(color=COLOURS[SNAPSHOT], label=SNAPSHOT))
    handles.append(Patch(color=SHORT, label="past the 2% bound"))
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=3,
        frameon=False,
    )
    figure.tight_layout(rect=(0.01, 0.0, 0.99, 0.9))
    figure.savefig(SVG)


if __name__ == "__main__":
    main(sys.argv)
