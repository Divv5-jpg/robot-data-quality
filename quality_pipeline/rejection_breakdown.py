"""Break down rejected episodes by rejection reason and generation source.

Uses the same quality pipeline functions and thresholds (unchanged).
Generation source: collect_data.py wrote the expert episodes first
(indices 0..num_expert-1) and noisy episodes after.
"""
import argparse
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from quality_pipeline.run_pipeline import load_episodes, compute_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=str, default="data/trajectories.h5")
    ap.add_argument("--num_expert", type=int, default=400)
    ap.add_argument("--out", type=str, default="report/rejection_breakdown.json")
    args = ap.parse_args()

    eps = load_episodes(args.input)
    eps, thr = compute_features(eps)

    def idx_of(e):
        return int(e["id"].split("_")[1])

    def gen_of(e):
        return "expert" if idx_of(e) < args.num_expert else "noisy"

    rejected = [e for e in eps if e["bad"]]
    kept = [e for e in eps if not e["bad"]]

    reason_counts = {}
    reason_by_gen = {}
    reason_by_failure = {}
    for e in rejected:
        g = gen_of(e)
        fail = "failed" if not e["success"] else "succeeded"
        for r in e["reasons"]:
            reason_counts[r] = reason_counts.get(r, 0) + 1
            reason_by_gen.setdefault(r, {"expert": 0, "noisy": 0})
            reason_by_gen[r][g] += 1
            reason_by_failure.setdefault(r, {"failed": 0, "succeeded": 0})
            reason_by_failure[r][fail] += 1

    by_gen = {"expert": {"total": 0, "rejected": 0, "kept": 0},
              "noisy": {"total": 0, "rejected": 0, "kept": 0}}
    for e in eps:
        by_gen[gen_of(e)]["total"] += 1
    for e in rejected:
        by_gen[gen_of(e)]["rejected"] += 1
    for e in kept:
        by_gen[gen_of(e)]["kept"] += 1

    by_failure = {"failed": 0, "succeeded": 0}
    for e in rejected:
        by_failure["failed" if not e["success"] else "succeeded"] += 1

    crosstab = {"expert_failed": 0, "expert_succeeded": 0,
                "noisy_failed": 0, "noisy_succeeded": 0}
    for e in rejected:
        key = gen_of(e) + ("_failed" if not e["success"] else "_succeeded")
        crosstab[key] += 1

    # multi-reason breakdown
    combo = {}
    for e in rejected:
        key = "+".join(e["reasons"])
        combo[key] = combo.get(key, 0) + 1

    report = {
        "total_episodes": len(eps),
        "rejected_count": len(rejected),
        "kept_count": len(kept),
        "jerk_threshold": thr,
        "generation_note": "expert = first num_expert episodes (index < %d), noisy = rest" % args.num_expert,
        "by_generation": by_gen,
        "rejected_by_generation": {"expert": by_gen["expert"]["rejected"],
                                    "noisy": by_gen["noisy"]["rejected"]},
        "rejected_by_outcome": by_failure,
        "reason_counts": reason_counts,
        "reason_by_generation": reason_by_gen,
        "reason_by_outcome": reason_by_failure,
        "crosstab_generation_outcome": crosstab,
        "reason_combinations": combo,
    }
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    txt = args.out.replace(".json", ".md")
    with open(txt, "w") as f:
        f.write("# Rejected episodes breakdown\n\n")
        f.write(f"- Total episodes: {len(eps)}\n")
        f.write(f"- Rejected: {len(rejected)}\n\n")
        f.write("## By generation\n\n")
        f.write("| Source | Total | Rejected | Kept |\n|---|---|---|---|\n")
        for g in ["expert", "noisy"]:
            d = by_gen[g]
            f.write(f"| {g} | {d['total']} | {d['rejected']} | {d['kept']} |\n")
        f.write("\n## By reason (multi-label)\n\n")
        f.write("| Reason | Count | Expert | Noisy | Failed | Succeeded |\n|---|---|---|---|---|---|\n")
        for r in sorted(reason_counts):
            rg = reason_by_gen[r]
            rf = reason_by_failure[r]
            f.write(f"| {r} | {reason_counts[r]} | {rg['expert']} | {rg['noisy']} | "
                    f"{rf['failed']} | {rf['succeeded']} |\n")
        f.write("\n## Rejected by outcome\n\n")
        f.write(f"- failed: {by_failure['failed']}\n")
        f.write(f"- succeeded: {by_failure['succeeded']}\n")
        f.write("\n## Reason combinations\n\n")
        for k, v in sorted(combo.items(), key=lambda x: -x[1]):
            f.write(f"- {k}: {v}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
