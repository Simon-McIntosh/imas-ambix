"""Draw what the recovered hours add, and the agreement they restore.

The left panel is each day of 13-19 November 2026: the prompt tokens the
durable record holds against the snapshot's own first-to-last counter
difference for that day. Every day agrees, so each pair is two bars of equal
height.

The right panel is the prompt-token difference of every comparison the record
arm made, in percent, against the 2 percent bound each is judged by.

Run with the two measurement outputs as arguments:

    python recovered_hours_reach_back_and_every_source_agrees.py \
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
    "recovered_hours_reach_back_and_every_source_agrees.svg"
)
RECORD = "durable record"
SNAPSHOT = "snapshot counter difference"
COLOURS = {RECORD: "#2b6cb0", SNAPSHOT: "#929292"}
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
        out.append((label[5:], row["prompt_delta_pct"]))
    return out


def draw_days(ax, labels, rows):
    unit = 1e9
    width = 0.36
    top = 0.0
    for index, row in enumerate(rows):
        measured = float(row["record"]["prompt"]) / unit
        independent = float(row["snapshot"]["prompt"]["total"]) / unit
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
            color=COLOURS[RECORD],
            zorder=3,
        )
        top = max(top, measured, independent)
    # The tallest day carries one label naming both bars, placed clear above
    # them: the two agree, so a label per bar would say the same thing twice.
    tallest = max(range(len(rows)), key=lambda i: float(
        rows[i]["snapshot"]["prompt"]["total"]
    ))
    ax.text(
        tallest,
        top + 0.45,
        f"{top:.2f} on both",
        ha="center",
        va="bottom",
        color=COLOURS[RECORD],
        fontsize=12,
    )
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_ylim(0.0, top * 1.24)
    ax.set_ylabel("prompt tokens [10⁹]")
    ax.set_xlabel("day of November 2026")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def draw_percent(ax, rows):
    positions = list(range(len(rows)))
    for position, (_, value) in enumerate(rows):
        ax.plot(
            [value],
            [position],
            marker="o",
            markersize=5,
            color=COLOURS[RECORD],
            zorder=4,
        )
        ax.text(
            value,
            position - 0.30,
            f"{value:+.2f}%",
            va="bottom",
            ha="center",
            color=COLOURS[RECORD],
            fontsize=12,
            zorder=5,
        )
    for bound in (-2.0, 2.0):
        ax.axvline(bound, color=LIMIT, linestyle=":", linewidth=1.2, zorder=2)
    ax.set_yticks(positions)
    ax.set_yticklabels([label for label, _ in rows])
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(len(rows) - 0.3, -1.0)
    ax.set_xlabel(
        "difference from the independent count [%]\ndotted: the ±2% bound"
    )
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
    figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.98),
        ncol=2,
        frameon=False,
    )
    figure.tight_layout(rect=(0.01, 0.0, 0.99, 0.92))
    figure.savefig(SVG)


if __name__ == "__main__":
    main(sys.argv)
