#!/usr/bin/env python3
"""One-tailed Welch's t-test of each arm vs a baseline (method of the EMADE stats slides).

H0: mean(arm) <= mean(baseline)      H1: mean(arm) > mean(baseline)
    t  = (x1 - x2) / sqrt(s1^2/n1 + s2^2/n2)
    df = Welch-Satterthwaite;  p = one-tailed upper tail of t(df)

Adds what the slides leave out but a many-arm study needs: Holm correction
across arms, Cohen's d, a 95 % CI on the difference, and the number of units
per arm needed to reach 80 % power at the observed and at standard effect sizes.

Input files (one per arm/baseline), each one of:
    .csv  with a header; --value-col (default "value"); optional --unit-col to
          average rows per unit first (e.g. several clips -> one policy)
    .json a list of numbers
    .txt  one number per line

    python analysis/welch_compare.py \
        --baseline gemma3_images=vals/gemma3_images.csv \
        --arm gemma4_video=vals/gemma4_video.csv --arm smolvlm2_video=vals/smolvlm2_video.csv

The replication unit must be INDEPENDENT. For aux-reward runs that is one
emission's mean over its training seeds, not one training seed.
"""
import argparse
import csv
import json
import math
import sys
from collections import defaultdict

import numpy as np
from scipy import stats


def read_values(path, value_col="value", unit_col=None):
    if path.endswith(".json"):
        with open(path) as f:
            return np.asarray(json.load(f), dtype=float), None
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        if unit_col:
            g = defaultdict(list)
            for r in rows:
                g[r[unit_col]].append(float(r[value_col]))
            units = sorted(g)
            return np.asarray([np.mean(g[u]) for u in units]), units
        units = [r.get("unit", str(i)) for i, r in enumerate(rows)]
        return np.asarray([float(r[value_col]) for r in rows]), units
    with open(path) as f:
        return np.asarray([float(x) for x in f.read().split()], dtype=float), None


def welch(x_arm, x_base):
    """Return dict with t, df, one-tailed p (H1: arm > base), diff, CI, Cohen's d."""
    n1, n2 = len(x_arm), len(x_base)
    m1, m2 = float(np.mean(x_arm)), float(np.mean(x_base))
    v1, v2 = float(np.var(x_arm, ddof=1)), float(np.var(x_base, ddof=1))
    se = math.sqrt(v1 / n1 + v2 / n2)
    if se > 0:
        t = (m1 - m2) / se
        df = (v1 / n1 + v2 / n2) ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
        p = float(stats.t.sf(t, df))
    else:
        # Both arms constant (zero variance): the t-test is undefined. Equal means
        # means no evidence of a difference (p = 1); unequal means are a perfect split.
        df = float(n1 + n2 - 2)
        d0 = m1 - m2
        t = 0.0 if d0 == 0 else math.copysign(float("inf"), d0)
        p = 1.0 if d0 <= 0 else 0.0
    tcrit = stats.t.ppf(0.975, df)
    pooled = math.sqrt((v1 + v2) / 2)
    return {"n_arm": n1, "n_base": n2, "mean_arm": m1, "mean_base": m2,
            "sd_arm": math.sqrt(v1), "sd_base": math.sqrt(v2), "diff": m1 - m2,
            "ci_lo": (m1 - m2) - tcrit * se, "ci_hi": (m1 - m2) + tcrit * se,
            "t": t, "df": df, "p_one_tailed": p,
            "cohens_d": (m1 - m2) / pooled if pooled > 0 else float("nan")}


def paired(x_arm, x_base):
    """Secondary: paired t on units present in both arms (same clips / same seeds)."""
    d = np.asarray(x_arm) - np.asarray(x_base)
    if float(np.var(d)) == 0.0:   # identical differences: t-test undefined
        return {"n_pairs": len(d), "mean_diff": float(d.mean()),
                "t": 0.0 if d.mean() == 0 else math.copysign(float("inf"), d.mean()),
                "p_one_tailed": 1.0 if d.mean() <= 0 else 0.0}
    r = stats.ttest_1samp(d, 0.0, alternative="greater")
    return {"n_pairs": len(d), "mean_diff": float(d.mean()), "t": float(r.statistic),
            "p_one_tailed": float(r.pvalue)}


def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * pvals[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def power_one_tailed(n, d, alpha):
    df = 2 * n - 2
    tcrit = stats.t.ppf(1 - alpha, df)
    return float(1 - stats.nct.cdf(tcrit, df, d * math.sqrt(n / 2)))


def n_needed(d, alpha=0.05, power=0.8, n_max=5000):
    if not (d > 0) or math.isnan(d):
        return None
    for n in range(2, n_max):
        if power_one_tailed(n, d, alpha) >= power:
            return n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", required=True, help="NAME=path")
    ap.add_argument("--arm", action="append", required=True, help="NAME=path (repeatable)")
    ap.add_argument("--value-col", default="value")
    ap.add_argument("--unit-col", default=None)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--paired", action="store_true",
                    help="also report a paired t (needs identical unit ids in both files)")
    ap.add_argument("--out", default=None, help="write the markdown table here too")
    args = ap.parse_args()

    bname, bpath = args.baseline.split("=", 1)
    base, bunits = read_values(bpath, args.value_col, args.unit_col)
    res = []
    for spec in args.arm:
        name, path = spec.split("=", 1)
        x, units = read_values(path, args.value_col, args.unit_col)
        r = welch(x, base)
        r["name"] = name
        if args.paired and units and bunits and units == bunits:
            r["paired"] = paired(x, base)
        res.append(r)
    for r, ph in zip(res, holm([r["p_one_tailed"] for r in res])):
        r["p_holm"] = ph

    lines = [f"Baseline: {bname} (n={len(base)}, mean={np.mean(base):.4g}, sd={np.std(base, ddof=1):.4g})",
             f"One-tailed Welch, H1: arm > baseline; alpha={args.alpha}; Holm across {len(res)} arm(s)", "",
             "| arm | n | mean | diff | 95% CI of diff | t | df | p (1-tail) | p (Holm) | d | sig |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in res:
        sig = "YES" if r["p_holm"] < args.alpha else "no"
        lines.append(f"| {r['name']} | {r['n_arm']} | {r['mean_arm']:.4g} | {r['diff']:+.4g} | "
                     f"[{r['ci_lo']:+.4g}, {r['ci_hi']:+.4g}] | {r['t']:.3f} | {r['df']:.2f} | "
                     f"{r['p_one_tailed']:.4f} | {r['p_holm']:.4f} | {r['cohens_d']:.2f} | {sig} |")
    lines += ["", "Units per arm for 80% power (one-tailed):", "",
              "| arm | at observed d | at d=0.5 | d=0.8 | d=1.0 | same, alpha/arms (Holm-worst) |",
              "|---|---|---|---|---|---|"]
    a_adj = args.alpha / max(1, len(res))
    for r in res:
        lines.append(f"| {r['name']} | {n_needed(r['cohens_d'], args.alpha) or 'n/a (d<=0)'} | "
                     f"{n_needed(0.5, args.alpha)} | {n_needed(0.8, args.alpha)} | "
                     f"{n_needed(1.0, args.alpha)} | {n_needed(r['cohens_d'], a_adj) or 'n/a'} |")
    for r in res:
        if "paired" in r:
            p = r["paired"]
            lines.append(f"\nPaired (secondary) {r['name']}: n={p['n_pairs']} mean diff={p['mean_diff']:+.4g} "
                         f"t={p['t']:.3f} p={p['p_one_tailed']:.4f}")
    text = "\n".join(lines)
    print(text)
    if args.out:
        with open(args.out, "w") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
