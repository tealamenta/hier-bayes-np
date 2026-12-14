"""Draw the regret of the empirical Bayes predictor from its CSV.

Usage: python scripts/plot_eb_regret.py [--csv results/eb_regret.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hbnp import plugin_regret_no_context  # noqa: E402

SHADES = {0: "#08306b", 1: "#2171b5", 5: "#4f9bcb", 20: "#7fb3d9"}
MARKERS = {0: "o", 1: "s", 5: "^", 20: "D"}
TAU, SIGMA = 1.0, 1.0


def draw(data: pd.DataFrame) -> plt.Figure:
    """Return the figure: one panel per training group size."""
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.labelsize": 9,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.direction": "out",
            "ytick.direction": "out",
        }
    )
    sizes = sorted(data["n"].unique())
    fig, axes = plt.subplots(
        1, len(sizes), figsize=(7.2, 2.9), sharex=True, sharey=True
    )
    for ax, n in zip(axes, sizes, strict=True):
        panel = data[data["n"] == n]
        groups = sorted(panel["m"].unique())
        theory = [plugin_regret_no_context(TAU, SIGMA, n, m) for m in groups]
        ax.plot(groups, theory, color="#c2c2c2", lw=4.0, zorder=1)
        for n_new, rows in panel.groupby("n_new"):
            rows = rows.sort_values("m")
            ax.plot(
                rows["m"],
                rows["regret_kl"],
                color=SHADES[n_new],
                marker=MARKERS[n_new],
                ms=3.2,
                lw=1.1,
                zorder=2,
            )
            last = rows.iloc[-1]
            ax.annotate(
                f"{n_new}",
                (last["m"], last["regret_kl"]),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color=SHADES[n_new] if n_new < 5 else "#2c6a99",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{n} observation{'s' if n > 1 else ''} per group")
        ax.set_xlim(1.5, 4000)
    axes[0].set_ylabel("Regret against the oracle (nats)")
    axes[0].set_ylim(2e-6, 2.0)
    axes[1].set_xlabel("Number of training groups, m")
    axes[0].text(
        25,
        0.6,
        "labels: context size\nof the new group",
        fontsize=8,
        color="#3a3a3a",
        va="center",
    )
    axes[0].text(
        2.2,
        3.5e-6,
        "grey band: large-m\nexpansion, no context",
        fontsize=8,
        color="#3a3a3a",
        va="bottom",
    )
    fig.subplots_adjust(wspace=0.08)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--csv", type=Path, default=Path("results/eb_regret.csv")
    )
    parser.add_argument(
        "--out", type=Path, default=Path("figures/eb_regret.png")
    )
    args = parser.parse_args()
    fig = draw(pd.read_csv(args.csv))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
