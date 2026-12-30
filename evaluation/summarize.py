"""Summarize multi-seed results: mean and std per method and dataset."""
import argparse
import csv
import glob
import json
import os
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=str, default="results/fixed")
    ap.add_argument("--out", type=str, default="results/fixed/summary.json")
    args = ap.parse_args()

    groups = {}
    for path in sorted(glob.glob(os.path.join(args.dir, "*.json"))):
        base = os.path.basename(path)
        if base == "summary.json":
            continue
        with open(path) as f:
            d = json.load(f)
        key = (d["method"], d["dataset"])
        groups.setdefault(key, []).append(d)

    summary = {}
    for (method, dataset), runs in sorted(groups.items()):
        succ = np.array([r["success_rate"] for r in runs], dtype=float)
        ret = np.array([r["mean_return"] for r in runs], dtype=float)
        summary[f"{method}|{dataset}"] = {
            "method": method,
            "dataset": dataset,
            "n_seeds": int(len(runs)),
            "seeds": [r["seed"] for r in runs],
            "success_mean": float(succ.mean()),
            "success_std": float(succ.std(ddof=1)) if len(succ) > 1 else 0.0,
            "return_mean": float(ret.mean()),
            "return_std": float(ret.std(ddof=1)) if len(ret) > 1 else 0.0,
            "success_per_seed": [float(x) for x in succ],
        }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    csv_path = args.out.replace(".json", ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "dataset", "n_seeds", "success_mean", "success_std",
                    "return_mean", "return_std"])
        for k, v in summary.items():
            w.writerow([v["method"], v["dataset"], v["n_seeds"],
                        f"{v['success_mean']:.4f}", f"{v['success_std']:.4f}",
                        f"{v['return_mean']:.4f}", f"{v['return_std']:.4f}"])
    print(f"{'method':6s} {'dataset':9s} {'succ_mean':>9s} {'succ_std':>9s}")
    for k, v in summary.items():
        print(f"{v['method']:6s} {v['dataset']:9s} {v['success_mean']:9.3f} {v['success_std']:9.3f}")


if __name__ == "__main__":
    main()
