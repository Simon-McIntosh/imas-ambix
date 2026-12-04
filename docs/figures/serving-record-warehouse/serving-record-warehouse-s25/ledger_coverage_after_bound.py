"""Draw what each ledger period still covers once the index bound sheds samples.

Run with any interpreter carrying matplotlib; it writes
``ledger-coverage-after-bound.svg`` beside itself. The data are the ledger rows
read before and after the size bound at 2,000,000 bytes, over a thirty-day
record of five-minute samples written through the service's own receipt path,
once with each revision's index code. The base revision deletes an hour's
summary with the samples it described, so its week row then covers 42 % of its
period and the month row is not reported at all; the revision drawn here keeps
every recorded share. The measurement record and the command that produced it
are named on the node's manifest.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = Path(__file__).with_name("ledger-coverage-after-bound.svg")

PERIODS = ["1 month", "1 week", "1 day", "1 hour"]
PERIOD_SECONDS = [2592000.0, 604800.0, 86400.0, 3600.0]

#: Covered seconds per period after the bound, read from the ledger both ways.
AFTER = {
    "this revision": [2591700.0, 604500.0, 86100.0, 3300.0],
    "base revision": [None, 255300.0, 86100.0, 3300.0],
}
COLOURS = {"this revision": "#2b6cb0", "base revision": "#929292"}


def main() -> None:
    plt.style.use(Path.home() / ".config/matplotlib/stylelib/data-ink.mplstyle")
    fig, ax = plt.subplots(figsize=(14.0, 7.2))
    height = 0.34
    for offset, (name, covered) in zip((-height / 2, height / 2), AFTER.items(), strict=True):
        shares = [
            None if value is None else 100.0 * value / period
            for value, period in zip(covered, PERIOD_SECONDS, strict=True)
        ]
        positions = [index + offset for index in range(len(PERIODS))]
        ax.barh(
            positions,
            [0.0 if share is None else share for share in shares],
            height,
            color=COLOURS[name],
            label=name,
            zorder=3,
        )
        for position, share in zip(positions, shares, strict=True):
            if share is None:
                ax.text(
                    0.6,
                    position,
                    "not reported\n(no record reaches it)",
                    va="center",
                    ha="left",
                    color="#5c5c5c",
                )
                continue
            ax.text(
                min(share, 100.0) + 0.6,
                position,
                f"{share:.1f} %",
                va="center",
                ha="left",
                zorder=4,
            )
    ax.set_yticks(range(len(PERIODS)))
    ax.set_yticklabels(PERIODS)
    ax.invert_yaxis()
    ax.set_xlim(0.0, 112.0)
    ax.set_xlabel("covered share of the period [%]")
    ax.set_ylabel("ledger period")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.07), frameon=False, ncol=2)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()