#!/usr/bin/env python3
"""Coach pilot analysis (scripts/multiaux/COACH.md): fixed paired contrasts.

    python scripts/multiaux/coach_analyze.py CAPTURE_ROOT [--json out.json]

CAPTURE_ROOT holds one capture per walker, named <arm>_s<outer>_i<inner>
(arms none, equal, random, vlm, text, blank). The gait index is z-scored over
every walker found. A pair is one (outer, inner) seed; the statistic is the
difference between two arms' children (the parent cancels), with mean, 95% CI
(t), dz and an exact two-sided sign-flip permutation p.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from gait_index import COMPONENTS, composite, walker_components  # noqa: E402

ARMS = ("none", "equal", "random", "blank", "text", "vlm")
CONTRASTS = (("vlm", "random"), ("vlm", "equal"), ("vlm", "text"), ("vlm", "blank"),
             ("vlm", "none"), ("text", "random"), ("text", "equal"), ("random", "none"), ("equal", "none"))
T975 = {19: 2.093, 18: 2.101, 17: 2.110, 16: 2.120, 15: 2.131, 14: 2.145, 13: 2.160, 12: 2.179, 11: 2.201, 10: 2.228, 9: 2.262}


def signflip_p(d: np.ndarray) -> float:
    n = len(d)
    if n == 0:
        return float("nan")
    if n > 22:
        rng = np.random.default_rng(0)
        signs = rng.choice([-1.0, 1.0], size=(200000, n))
    else:
        bits = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1
        signs = 1.0 - 2.0 * bits
    means = np.abs(signs @ d) / n
    return float(np.mean(means >= abs(d.mean()) - 1e-12))


def paired(d: np.ndarray) -> dict:
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return {"n": n}
    sd = d.std(ddof=1)
    half = T975.get(n - 1, 1.96) * sd / np.sqrt(n)
    return {"n": n, "mean": float(d.mean()), "lo": float(d.mean() - half), "hi": float(d.mean() + half),
            "dz": float(d.mean() / sd) if sd > 0 else float("nan"), "p": signflip_p(d),
            "wins": int((d > 0).sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--json")
    args = ap.parse_args()

    table, where = {}, {}
    for name in sorted(os.listdir(args.root)):
        m = re.fullmatch(r"([a-z]+)_s(\d+)_i(\d+)", name)
        if not m or m.group(1) not in ARMS:
            continue
        table[name] = walker_components(os.path.join(args.root, name))
        where[name] = (m.group(1), (int(m.group(2)), int(m.group(3))))
    index = composite(table)
    for name in table:
        table[name]["index"] = index[name]
    seeds = sorted({s for _, s in where.values()})
    metrics = ("index", "return") + COMPONENTS

    def vec(arm: str, metric: str) -> np.ndarray:
        by = {where[n][1]: table[n][metric] for n in table if where[n][0] == arm}
        return np.array([by.get(s, np.nan) for s in seeds], float)

    print(f"{len(table)} walkers, {len(seeds)} seeds")
    print("\narm means")
    print(f"{'arm':8s}{'n':>4s}{'no-ep':>6s}" + "".join(f"{m:>13s}" for m in metrics))
    for arm in ARMS:
        n = sum(1 for a, _ in where.values() if a == arm)
        if not n:
            continue
        bad = sum(1 for k in table if where[k][0] == arm and table[k]["episodes"] == 0)
        print(f"{arm:8s}{n:4d}{bad:6d}" + "".join(f"{np.nanmean(vec(arm, m)):13.4f}" for m in metrics))

    out = {"walkers": table, "contrasts": {}}
    print("\npaired contrasts (a - b over seeds; index, alternation: higher better; other components: lower better)")
    for a, b in CONTRASTS:
        if not np.isfinite(vec(a, "index")).any() or not np.isfinite(vec(b, "index")).any():
            continue
        print(f"\n{a} - {b}")
        for m in metrics:
            r = paired(vec(a, m) - vec(b, m))
            out["contrasts"][f"{a}-{b}:{m}"] = r
            if r["n"] < 2:
                continue
            print(f"  {m:13s} n={r['n']:2d} mean {r['mean']:+10.4f}  95% CI [{r['lo']:+10.4f}, {r['hi']:+10.4f}]"
                  f"  dz {r['dz']:+.2f}  p {r['p']:.4f}  a>b in {r['wins']}/{r['n']}")
    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
