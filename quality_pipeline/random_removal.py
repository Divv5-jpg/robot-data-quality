"""Random-removal baseline: drop the same number of episodes as the filter."""
import argparse
import json
import os
import numpy as np
import h5py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/trajectories.h5")
    ap.add_argument("--out", type=str, default="data/random_removal.h5")
    ap.add_argument("--quality_report", type=str, default="report/quality_report.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    drop = None
    if os.path.exists(args.quality_report):
        with open(args.quality_report) as f:
            drop = int(json.load(f)["rejected_count"])
    if drop is None:
        drop = 197

    with h5py.File(args.input, "r") as src:
        keys = sorted(src.keys(), key=lambda k: int(k.split("_")[1]))
        n = len(keys)
        drop = min(drop, n - 1)
        rng = np.random.default_rng(args.seed)
        drop_idx = set(rng.choice(n, size=drop, replace=False).tolist())
        keep = [k for i, k in enumerate(keys) if i not in drop_idx]
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with h5py.File(args.out, "w") as dst:
            for k in keep:
                src.copy(k, dst)
            dst.attrs["removed_count"] = int(drop)
            dst.attrs["kept_count"] = int(len(keep))
            dst.attrs["removal_seed"] = int(args.seed)
            dst.attrs["source"] = args.input
    print(f"Random removal: removed {drop} of {n}, kept {len(keep)} -> {args.out}")


if __name__ == "__main__":
    main()
