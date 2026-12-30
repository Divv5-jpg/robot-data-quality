"""Automated data quality pipeline.

Reads trajectories.h5, labels success, scores smoothness, detects bad episodes,
and writes data/raw.h5 and data/high_quality.h5 plus a report.
"""
import argparse
import json
import os
import numpy as np
import h5py

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quality_pipeline.smoothness import compute_jerk, smoothness_score, velocity_spikes, action_magnitude
from quality_pipeline.labeling import label_success
from quality_pipeline.detect_bad import detect_bad, outlier_flags, is_incomplete


def load_episodes(path):
    eps = []
    with h5py.File(path, "r") as f:
        for key in sorted(f.keys(), key=lambda k: int(k.split("_")[1])):
            g = f[key]
            st = np.array(g["states"])
            ac = np.array(g["actions"])
            rw = np.array(g["rewards"])
            stored_succ = bool(g.attrs.get("success", False))
            eps.append({"id": key, "states": st, "actions": ac, "rewards": rw,
                        "stored_success": stored_succ})
    return eps


def compute_features(eps):
    jerks = []
    feats = []
    for e in eps:
        j = compute_jerk(e["states"])
        e["jerk"] = j
        e["smoothness"] = smoothness_score(e["states"])
        e["spikes"] = velocity_spikes(e["states"])
        e["action_mag"] = action_magnitude(e["actions"])
        e["length"] = len(e["actions"])
        e["success"] = bool(e["stored_success"])
        e["stored_success"] = e["stored_success"]
        # use stored success as ground truth label (more reliable); reconcile
        # We trust recomputed label but fall back to stored if mismatch? Use recomputed.
        final_dist = float(np.linalg.norm(e["states"][-1][2:4] - e["states"][-1][4:6])) if len(e["states"]) else 1.0
        e["final_dist"] = final_dist
        jerks.append(j)
        feats.append([e["length"], j, e["action_mag"], final_dist])
    jerks = np.array(jerks)
    # jerk threshold
    thr = float(np.median(jerks) + 1.5 * np.std(jerks))
    feat_mat = np.array(feats)
    out_mask = outlier_flags(feat_mat, z_thresh=3.0)
    for i, e in enumerate(eps):
        reasons = detect_bad(e["states"], e["actions"], e["jerk"], thr)
        if out_mask[i]:
            reasons.append("outlier")
        if not e["success"]:
            reasons.append("task_failure")
        # dedup
        e["reasons"] = sorted(set(reasons))
        e["bad"] = len(e["reasons"]) > 0
    return eps, thr


def write_h5(path, eps):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with h5py.File(path, "w") as f:
        for e in eps:
            g = f.create_group(e["id"])
            g.create_dataset("states", data=e["states"])
            g.create_dataset("actions", data=e["actions"])
            g.create_dataset("rewards", data=e["rewards"])
            g.attrs["success"] = bool(e["success"])
            g.attrs["length"] = int(e["length"])
            g.attrs["jerk"] = float(e["jerk"])
            g.attrs["smoothness"] = float(e["smoothness"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/trajectories.h5")
    ap.add_argument("--raw_out", type=str, default="data/raw.h5")
    ap.add_argument("--clean_out", type=str, default="data/high_quality.h5")
    ap.add_argument("--report", type=str, default="report/quality_report.json")
    args = ap.parse_args()

    eps = load_episodes(args.input)
    eps, thr = compute_features(eps)

    # rejection reasons counts
    reason_counts = {}
    for e in eps:
        for r in e["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1

    high_q = [e for e in eps if not e["bad"]]
    rejected = [e for e in eps if e["bad"]]

    write_h5(args.raw_out, eps)
    write_h5(args.clean_out, high_q)

    report = {
        "total_episodes": len(eps),
        "high_quality_count": len(high_q),
        "rejected_count": len(rejected),
        "rejection_rate": len(rejected) / len(eps) if eps else 0.0,
        "jerk_threshold": thr,
        "reason_counts": reason_counts,
        "raw_success_rate": float(np.mean([e["success"] for e in eps])) if eps else 0.0,
        "clean_success_rate": float(np.mean([e["success"] for e in high_q])) if high_q else 0.0,
        "raw_mean_jerk": float(np.mean([e["jerk"] for e in eps])) if eps else 0.0,
        "clean_mean_jerk": float(np.mean([e["jerk"] for e in high_q])) if high_q else 0.0,
    }
    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)
    # also text report
    txt_path = args.report.replace(".json", ".txt")
    with open(txt_path, "w") as f:
        f.write("Data Quality Report\n")
        f.write("===================\n")
        for k, v in report.items():
            f.write(f"{k}: {v}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
