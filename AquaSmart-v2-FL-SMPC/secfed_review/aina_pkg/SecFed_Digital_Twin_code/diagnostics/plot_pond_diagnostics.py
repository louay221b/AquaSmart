"""Generate the manuscript's matched-window pond comparison as a vector PDF."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data = pd.read_csv(args.csv)
    sites = data.groupby("pond", sort=False)
    counts = sites["test_windows"].first()
    locations = np.arange(len(counts))

    fig, ax = plt.subplots(figsize=(7.3, 3.15), layout="constrained")
    styles = [
        ("persistence", "Persistence", "#333333", "o", -0.21),
        ("local_history", "Local history ridge", "#6959a1", "D", -0.07),
        ("fedavg", "SecFed global", "#007894", "s", 0.07),
        ("personalized", "SecFed personalized", "#a84413", "^", 0.21),
    ]
    for method, label, color, marker, offset in styles:
        values = sites[method]
        ax.errorbar(
            locations + offset, values.mean(), yerr=values.std(),
            color=color, marker=marker, linestyle="none", markersize=5,
            elinewidth=1.15, capsize=2.5, label=label,
        )
    names = counts.index.str.extract(r"(\d+)$", expand=False)
    ax.set_xticks(locations, [f"{name}\n({count:,})" for name, count in zip(names, counts)])
    ax.set_xlabel("Pond (matched test windows)", labelpad=7)
    ax.set_ylabel("RMSE (recorded DO units)")
    ax.set_ylim(0, 2.02)
    ax.grid(axis="y", color="#e7e7e7")
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12), fontsize=9)
    fig.savefig(args.output)


if __name__ == "__main__":
    main()
