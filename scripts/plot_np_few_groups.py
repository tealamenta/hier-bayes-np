"""Draw the regret against the number of training groups.

Usage: python scripts/plot_np_few_groups.py [--csv results/...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hbnp import context_error  # noqa: E402

TAU, SIGMA = 1.0, 1.0
STYLES = {
    "regret_eb": ("#4d4d4d", "s", "-", "empirical Bayes"),
    "regret_np_stopped": (
        "#1b7837",
        "^",
        "-",
        "neural process, early stopping",
    ),
    "regret_np_last": (
        "#b35806",
        "o",
        (0, (3, 1.5)),
        "neural process, no early stopping",
    ),
}


def draw(data: pd.DataFrame) -> plt.Figure:
    """Return the figure: one panel per context size of the new group."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 8,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    sizes = sorted(data["n_new"].unique())
    fig, axes = plt.subplots(
        1, len(sizes), figsize=(7.2, 3.0), sharex=True, sharey=True
    )
    for ax, n in zip(axes, sizes, strict=True):
        panel = data[data["n_new"] == n]
        floor = context_error(TAU, SIGMA, n)
        ax.axhline(floor, color="#6b6b6b", lw=0.9, ls=(0, (1, 1.5)))
        if n == sizes[0]:
            ax.text(
                3000,
                floor * 1.25,
                "context error",
                fontsize=7,
                color="#6b6b6b",
                ha="right",
            )
        for column, (colour, marker, dash, label) in STYLES.items():
            ax.scatter(
                panel["m"],
                panel[column],
                s=5,
                color=colour,
                alpha=0.3,
                linewidths=0,
            )
            median = panel.groupby("m")[column].median()
            ax.plot(
                median.index,
                median,
                color=colour,
                marker=marker,
                mfc="white" if column == "regret_np_last" else colour,
                ms=3.5,
                lw=1.2,
                ls=dash,
                label=label,
            )
        plural = "s" if n > 1 else ""
        ax.set_title(f"context of {n} observation{plural}", loc="left")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("training groups")
    axes[0].set_ylabel("regret to the exact predictive (nats)")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3)
    fig.subplots_adjust(wspace=0.08, bottom=0.27)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default="results/np_few_groups.csv")
    parser.add_argument("--out", default="figures/np_few_groups.png")
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(pd.read_csv(args.csv)).savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
