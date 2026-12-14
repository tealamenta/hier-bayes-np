"""Draw the regret of the neural process against the context size.

Usage: python scripts/plot_np_context_size.py [--csv results/...]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from hbnp import context_error, size_blind_regret  # noqa: E402

TAU, SIGMA = 1.0, 1.0
TRAIN_SIZES = range(1, 21)
STYLES = {
    "mean": ("#b2182b", "o", "mean (standard)"),
    "sum": ("#2166ac", "s", "sum"),
    "mean_size": ("#1b7837", "^", "mean + size"),
}


def draw(data: pd.DataFrame) -> plt.Figure:
    """Return the figure: regret (left) and predicted variance (right)."""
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
    mixed = data[data["train_sizes"] == "1-20"]
    main = mixed[mixed["steps"] == mixed["steps"].min()]
    longer = mixed[mixed["steps"] == mixed["steps"].max()]
    longer = longer.groupby("n_new")[["regret", "var_network"]].mean()
    sizes = sorted(main["n_new"].unique())
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    for ax in (left, right):
        ax.axvspan(1, 20, color="#f0f0f0", zorder=0)
        ax.set_xscale("log")
        ax.set_xticks(sizes)
        ax.set_xticklabels([str(n) for n in sizes])
        ax.minorticks_off()
        ax.set_xlabel("observations of the new group")

    left.plot(
        sizes,
        [context_error(TAU, SIGMA, n) for n in sizes],
        color="#6b6b6b",
        lw=1.0,
        ls=(0, (4, 2)),
        label="context error of the exact predictive",
    )
    left.plot(
        sizes,
        [size_blind_regret(TAU, SIGMA, TRAIN_SIZES, n) for n in sizes],
        color="#b2182b",
        lw=1.0,
        ls=(0, (1, 1.5)),
        label="best size-blind linear predictor",
    )
    for name, (colour, marker, label) in STYLES.items():
        runs = main[main["aggregation"] == name]
        for _, run in runs.groupby("seed"):
            run = run.sort_values("n_new")
            for ax, column in ((left, "regret"), (right, "var_network")):
                ax.plot(
                    run["n_new"], run[column], color=colour, lw=0.5, alpha=0.35
                )
        average = runs.groupby("n_new")[["regret", "var_network"]].mean()
        left.plot(
            average.index,
            average["regret"],
            color=colour,
            marker=marker,
            ms=3.5,
            lw=1.2,
            label=label,
        )
        right.plot(
            average.index,
            average["var_network"],
            color=colour,
            marker=marker,
            ms=3.5,
            lw=1.2,
        )
    for ax, column in ((left, "regret"), (right, "var_network")):
        ax.plot(
            longer.index,
            longer[column],
            color=STYLES["mean"][0],
            marker="o",
            mfc="white",
            ms=3.5,
            lw=1.0,
            ls=(0, (3, 1.5)),
            label="mean, trained 4 times longer" if ax is left else None,
        )
    exact = main.groupby("n_new")["var_oracle"].first()
    right.plot(
        exact.index,
        exact,
        color="black",
        lw=1.0,
        ls=(0, (4, 2)),
        label="exact",
    )
    left.set_yscale("log")
    left.set_ylabel("regret to the exact predictive (nats)")
    left.set_title("Regret by aggregation", loc="left")
    left.legend(loc="upper center", bbox_to_anchor=(1.1, -0.2), ncol=3)
    right.set_ylabel("predictive variance")
    right.set_title("Variance announced by the network", loc="left")
    right.legend(loc="upper right")
    right.text(
        1.1,
        0.93,
        "context sizes\nseen in training",
        fontsize=7,
        color="#6b6b6b",
        va="bottom",
    )
    fig.subplots_adjust(wspace=0.3, bottom=0.3)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", default="results/np_context_size.csv")
    parser.add_argument("--out", default="figures/np_context_size.png")
    args = parser.parse_args()
    data = pd.read_csv(args.csv, dtype={"train_sizes": str})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    draw(data).savefig(out, dpi=300, bbox_inches="tight")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
