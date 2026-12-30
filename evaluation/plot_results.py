"""Plot mean success rate with std error bars for raw, filtered, random data."""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DATASETS = ["raw", "filtered", "random"]
LABELS = {"raw": "Raw", "filtered": "Filtered", "random": "Random removal"}
METHODS = ["bc", "iql"]
METHOD_LABELS = {"bc": "BC (imitation learning)", "iql": "IQL (offline RL)"}
COLORS = {"raw": "#999999", "filtered": "#4c72b0", "random": "#dd8452"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", type=str, default="results/fixed/summary.json")
    ap.add_argument("--out", type=str, default="report/success_comparison.png")
    args = ap.parse_args()
    with open(args.summary) as f:
        summary = json.load(f)

    x = np.arange(len(METHODS))
    width = 0.25
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, ds in enumerate(DATASETS):
        means = []
        stds = []
        for m in METHODS:
            v = summary.get(f"{m}|{ds}")
            means.append(v["success_mean"] if v else 0.0)
            stds.append(v["success_std"] if v else 0.0)
        bars = ax.bar(x + (i - 1) * width, means, width, yerr=stds,
                      capsize=4, label=LABELS[ds], color=COLORS[ds])
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([METHOD_LABELS[m] for m in METHODS])
    ax.set_ylabel("Success rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Success rate by data quality (mean ± std, 3 seeds, 100 rollouts)")
    ax.legend()
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plt.savefig(args.out)
    plt.close()
    print("saved", args.out)


if __name__ == "__main__":
    main()
