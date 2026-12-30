"""Generate plots: success rate comparison and learning curves."""
import argparse
import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_success(metrics_dict, out_path):
    # metrics_dict: {label: success_rate}
    labels = list(metrics_dict.keys())
    vals = [metrics_dict[l] for l in labels]
    plt.figure(figsize=(8, 5))
    bars = plt.bar(labels, vals, color=["#999", "#999", "#4c72b0", "#4c72b0"])
    plt.ylabel("Success rate")
    plt.title("Raw vs High-Quality data: policy success rate")
    plt.ylim(0, 1)
    for b, v in zip(bars, vals):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}", ha="center")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print("saved", out_path)


def plot_losses(loss_files, out_path):
    plt.figure(figsize=(8, 5))
    for label, path in loss_files.items():
        if not os.path.exists(path):
            continue
        with open(path) as f:
            data = json.load(f)
        if isinstance(data, dict):
            # rl losses
            for k, v in data.items():
                plt.plot(v, label=f"{label}-{k}")
        else:
            plt.plot(data, label=label)
    plt.xlabel("step/epoch")
    plt.ylabel("loss")
    plt.title("Training losses")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print("saved", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="+", help="label=path.json pairs", required=True)
    ap.add_argument("--out", type=str, default="report/success_comparison.png")
    args = ap.parse_args()
    md = {}
    for m in args.metrics:
        label, path = m.split("=", 1)
        with open(path) as f:
            d = json.load(f)
        md[label] = d["success_rate"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    plot_success(md, args.out)
