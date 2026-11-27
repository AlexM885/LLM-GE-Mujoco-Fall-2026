#!/usr/bin/env python3
"""Turn finished XQC arm jobs into one value per independent unit.

Each training job (one emission, or one control replicate) writes
<root>/<ARM>/results.json with per_seed_mean_reward. The unit value is the MEAN
over that job's seeds. Also prints a one-way variance decomposition so you can
size K for the full run (between-unit variance vs within-unit seed variance).

    python scripts/video_vlm/collect_arms.py --root $VLM_PILOT_ROOT \
        --prefix gemma3_images_e --out-dir $VLM_PILOT_ROOT/values
    -> values/gemma3_images.csv   (columns: unit,value,sd_seeds,n_seeds)
"""
import argparse
import csv
import glob
import json
import math
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--prefix", required=True, help="arm dirs are <prefix><index>, e.g. gemma_images_e")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    rows, groups = [], []
    for res in sorted(glob.glob(os.path.join(args.root, f"{args.prefix}*", "results.json"))):
        arm = os.path.basename(os.path.dirname(res))
        with open(res) as f:
            seeds = [float(x) for x in (json.load(f).get("per_seed_mean_reward") or [])]
        if not seeds:
            print(f"skip {arm}: no per_seed_mean_reward")
            continue
        m = sum(seeds) / len(seeds)
        sd = math.sqrt(sum((x - m) ** 2 for x in seeds) / max(1, len(seeds) - 1))
        rows.append({"unit": arm, "value": m, "sd_seeds": sd, "n_seeds": len(seeds)})
        groups.append(seeds)
    name = args.prefix[:-2] if args.prefix.endswith("_e") else args.prefix.rstrip("_")
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, f"{name}.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["unit", "value", "sd_seeds", "n_seeds"])
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} units)")

    k = len(groups)
    if k >= 2 and all(len(g) == len(groups[0]) for g in groups) and len(groups[0]) >= 2:
        s = len(groups[0])
        means = [sum(g) / s for g in groups]
        grand = sum(means) / k
        msb = s * sum((m - grand) ** 2 for m in means) / (k - 1)
        msw = sum(sum((x - m) ** 2 for x in g) for g, m in zip(groups, means)) / (k * (s - 1))
        var_between = max(0.0, (msb - msw) / s)
        print(f"units={k} seeds/unit={s}  within-seed var={msw:.4g}  "
              f"between-unit var (true emission effect)={var_between:.4g}")
        print(f"sd of a unit mean = {math.sqrt(var_between + msw / s):.4g}  "
              f"(use this sd, not the per-seed sd, to size K)")


if __name__ == "__main__":
    main()
