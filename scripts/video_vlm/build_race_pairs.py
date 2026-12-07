#!/usr/bin/env python3
"""Turn a pool of captured windows into race queries (pairs stacked as two lanes).

Reads  POOL/policy_*/windows.json  (from sota/XQC/capture_xqc_race_pool.py) and writes
    OUT/pairs.json                  every query: policy, truth lane, speeds, gap, frame files
    OUT/queries/<query_id>/frame_XX.png   16 stacked frames (top lane over bottom lane)
    OUT/report.md                   what was available and what was chosen

Pairs are chosen from MEASURED speeds only (never from model answers), within a policy,
with a relative speed gap of at least --margin-rel and an absolute gap of at least
--min-abs m/s. Every pair is written in both lane orders so a model that always says
"top" (or "bottom") scores exactly 50%.

    python scripts/video_vlm/build_race_pairs.py --pool-root $ROOT/race --out-dir $ROOT/race_pairs
"""
import argparse
import json
import os
import sys
from collections import Counter

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import race_clips as rc  # noqa: E402


def load_pool(pool_root):
    """policy name -> (windows.json dir, list of window records with a 'dir' key)."""
    pool = {}
    for name in sorted(os.listdir(pool_root)):
        d = os.path.join(pool_root, name)
        wj = os.path.join(d, "windows.json")
        if not os.path.isfile(wj):
            continue
        with open(wj, encoding="utf-8") as f:
            meta = json.load(f)
        pool[name] = (d, meta["windows"])
    return pool


def build(pool_root, out_dir, per_policy=8, margin_rel=0.25, min_abs=0.5, max_reuse=2,
          seed=0, min_pairs_required=4, write_images=True):
    import imageio.v2 as imageio
    pool = load_pool(pool_root)
    if not pool:
        raise SystemExit(f"no policy_*/windows.json under {pool_root}")
    wins_by_policy = {p: recs for p, (_, recs) in pool.items()}
    pairs = rc.select_pairs(wins_by_policy, per_policy, margin_rel, min_abs, max_reuse, seed)

    lines = ["# Race pairs", "",
             f"margin_rel={margin_rel}  min_abs={min_abs} m/s  per_policy={per_policy}  seed={seed}", "",
             "| policy | windows ok | on screen | eligible pairs | chosen | speed range (m/s) |",
             "|---|---|---|---|---|---|"]
    short = []
    for p, (_, recs) in pool.items():
        ok = [w for w in recs if w.get("complete")]
        on = [w for w in ok if w.get("onscreen")]
        elig = rc.eligible_pairs(recs, margin_rel, min_abs)
        chosen = [x for x in pairs if x["policy"] == p]
        sp = [w["speed"] for w in on]
        lines.append(f"| {p} | {len(ok)}/{len(recs)} | {len(on)} | {len(elig)} | {len(chosen)} | "
                     f"{min(sp):.1f} to {max(sp):.1f} |" if sp else
                     f"| {p} | {len(ok)}/{len(recs)} | 0 | 0 | 0 | n/a |")
        if len(chosen) < min_pairs_required:
            short.append((p, len(chosen)))
    lines += ["", "Chosen pairs by gap bin: " + ", ".join(
        f"{k}={v}" for k, v in sorted(Counter(x["gap_bin"] for x in pairs).items()))]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    if short:
        raise SystemExit(f"too few pairs for {short} (need >= {min_pairs_required} each); "
                         "lower --margin-rel/--min-abs or capture more windows")

    queries = []
    for pair in pairs:
        pdir = pool[pair["policy"]][0]
        by_id = {w["window_id"]: w for w in pool[pair["policy"]][1]}
        for q in rc.queries_for_pair(pair):
            top, bot = by_id[q["top"]], by_id[q["bottom"]]
            qdir = os.path.join(out_dir, "queries", q["query_id"])
            files = []
            if write_images:
                os.makedirs(qdir, exist_ok=True)
            for k, (ft, fb) in enumerate(zip(top["frames"], bot["frames"])):
                path = os.path.join(qdir, f"frame_{k:02d}.png")
                if write_images:
                    img = rc.compose_lanes(imageio.imread(os.path.join(pdir, ft)),
                                           imageio.imread(os.path.join(pdir, fb)))
                    imageio.imwrite(path, img)
                files.append(os.path.relpath(path, out_dir))
            q = dict(q)
            q.update({"top_window": q.pop("top"), "bottom_window": q.pop("bottom"), "frames": files})
            queries.append(q)
    with open(os.path.join(out_dir, "pairs.json"), "w", encoding="utf-8") as f:
        json.dump({"margin_rel": margin_rel, "min_abs": min_abs, "per_policy": per_policy,
                   "seed": seed, "queries": queries}, f, indent=2)
    print(f"wrote {len(queries)} queries ({len(pairs)} pairs x 2 orders) to {out_dir}")
    return queries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-root", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--per-policy", type=int, default=8)
    ap.add_argument("--margin-rel", type=float, default=0.25)
    ap.add_argument("--min-abs", type=float, default=0.5)
    ap.add_argument("--max-reuse", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-pairs-required", type=int, default=4)
    a = ap.parse_args()
    build(a.pool_root, a.out_dir, a.per_policy, a.margin_rel, a.min_abs, a.max_reuse, a.seed,
          a.min_pairs_required)


if __name__ == "__main__":
    main()
