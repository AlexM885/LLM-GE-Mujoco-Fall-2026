"""Repeat statistics for the tiered runs: mean/spread per tier, Welch's t-tests vs control,
and how many repeats a test needs.

Each tier has one generation_stats.csv per repeat (cap_<tier>_r<n>/island_llama3_Mujoco-XQC/).
Runs are compared at equal compute: at each budget point (32 successful evaluations = one
generation's worth of training), every repeat contributes the row it had reached by then.

    uv run --with numpy --with scipy python analysis/scripts/tier_stats.py \
        --group control=r1.csv,r2.csv,r3.csv [--group emitters=e1.csv,e2.csv,e3.csv ...] \
        [--metrics best,archive_cells,qd_score] [--step 32] [--out results/tier_stats]

The first --group is the baseline. Output: <out>/summary.csv (per tier, budget point and metric:
n, mean, sd, min, max), <out>/welch.csv (each other tier vs the baseline: difference, Welch t,
df, two-sided p, Cohen's d), <out>/power.csv (repeats per tier needed for 80% power at
alpha 0.05, from the baseline's spread), and the same as text on stdout.
"""

import argparse
import csv
import math
import os

import numpy as np
from scipy import stats

DEFAULT_METRICS = ["best", "archive_cells", "qd_score", "median_archive"]
EFFECT_SIZES = [0.5, 1.0, 1.5, 2.0, 3.0]  # Cohen's d to report repeats-needed for
ALPHA, POWER = 0.05, 0.80


def read_rows(path):
    with open(path, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("generation", "").strip() != ""]
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def at_budget(rows, budget, metric):
    """The metric from the last row whose successful_evals_total <= budget (None if no row yet,
    or the run hasn't reached the budget, so short runs don't count as if they had)."""
    last = None
    for r in rows:
        if float(r["successful_evals_total"]) <= budget:
            last = r
    reached = float(rows[-1]["successful_evals_total"]) >= budget
    if last is None or not reached or last.get(metric, "") == "":
        return None
    return float(last[metric])


def welch(a, b):
    """Welch's t-test of b vs a: (diff, t, df, p two-sided, Cohen's d with pooled sd)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    va, vb = a.var(ddof=1), b.var(ddof=1)
    diff = b.mean() - a.mean()
    se2 = va / len(a) + vb / len(b)
    if se2 == 0:
        return diff, math.nan, math.nan, math.nan, math.nan
    t = diff / math.sqrt(se2)
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1))
    p = 2 * stats.t.sf(abs(t), df)
    pooled = math.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    d = diff / pooled if pooled > 0 else math.nan
    return diff, t, df, p, d


def power_two_sample(d, n, alpha=ALPHA):
    """Power of a two-sided two-sample t-test, n per group, equal variances (noncentral t)."""
    df = 2 * n - 2
    nc = d * math.sqrt(n / 2)
    tcrit = stats.t.ppf(1 - alpha / 2, df)
    return stats.nct.sf(tcrit, df, nc) + stats.nct.cdf(-tcrit, df, nc)


def repeats_needed(d, alpha=ALPHA, power=POWER, n_max=200):
    for n in range(2, n_max + 1):
        if power_two_sample(d, n, alpha) >= power:
            return n
    return None


def detectable_d(n, alpha=ALPHA, power=POWER):
    """Smallest Cohen's d detected with the given power at n repeats per tier."""
    lo, hi = 0.01, 20.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if power_two_sample(mid, n, alpha) < power else (lo, mid)
    return hi


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, help="tier=csv1,csv2,... (first = baseline)")
    ap.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    ap.add_argument("--step", type=float, default=32, help="budget step in successful evaluations")
    ap.add_argument("--out", default="results/tier_stats")
    args = ap.parse_args()

    groups = {}
    for g in args.group:
        name, paths = g.split("=", 1)
        groups[name] = [read_rows(p) for p in paths.split(",") if p]
    metrics = args.metrics.split(",")
    base = next(iter(groups))
    max_evals = max(float(rows[-1]["successful_evals_total"]) for runs in groups.values() for rows in runs)
    budgets = [args.step * k for k in range(1, int(max_evals // args.step) + 1)]

    summary, tests, power = [], [], []
    for budget in budgets:
        for metric in metrics:
            vals = {name: [v for v in (at_budget(rows, budget, metric) for rows in runs) if v is not None]
                    for name, runs in groups.items()}
            for name, v in vals.items():
                if v:
                    summary.append(dict(tier=name, budget_evals=int(budget), metric=metric, n=len(v),
                                        mean=np.mean(v), sd=np.std(v, ddof=1) if len(v) > 1 else math.nan,
                                        min=min(v), max=max(v)))
            a = vals[base]
            if len(a) >= 2:
                sd = np.std(a, ddof=1)
                row = dict(budget_evals=int(budget), metric=metric, baseline_n=len(a), baseline_sd=sd)
                for d in EFFECT_SIZES:
                    row[f"n_for_d{d:g}"] = repeats_needed(d)
                for n in (3, 5, 10):
                    row[f"detectable_diff_n{n}"] = detectable_d(n) * sd
                power.append(row)
            for name, b in vals.items():
                if name != base and len(a) >= 2 and len(b) >= 2:
                    diff, t, df, p, d = welch(a, b)
                    tests.append(dict(tier=name, vs=base, budget_evals=int(budget), metric=metric,
                                      n_tier=len(b), n_base=len(a), diff=diff, t=t, df=df, p=p, cohens_d=d))

    os.makedirs(args.out, exist_ok=True)
    for fname, rows in (("summary.csv", summary), ("welch.csv", tests), ("power.csv", power)):
        if rows:
            with open(os.path.join(args.out, fname), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)

    print(f"Budget step {args.step:g} successful evals; baseline = {base}; outputs in {args.out}/\n")
    print("tier        budget metric           n      mean        sd       min       max")
    for r in summary:
        print(f"{r['tier']:<11} {r['budget_evals']:>6} {r['metric']:<15} {r['n']:>2} {fmt(r['mean']):>9} "
              f"{fmt(r['sd']):>9} {fmt(r['min']):>9} {fmt(r['max']):>9}")
    if tests:
        print(f"\nWelch's t vs {base} (diff = tier - {base})")
        for r in tests:
            print(f"{r['tier']:<11} {r['budget_evals']:>6} {r['metric']:<15} diff {fmt(r['diff']):>9}  "
                  f"t {fmt(r['t'])}  df {fmt(r['df'], 1)}  p {fmt(r['p'], 4)}  d {fmt(r['cohens_d'])}")
    if power:
        last = {r["metric"]: r for r in power}  # largest budget with >= 2 baseline repeats
        print(f"\nRepeats per tier for {POWER:.0%} power at alpha {ALPHA} (budget {int(power[-1]['budget_evals'])}):")
        print("  Cohen's d:  " + "  ".join(f"d={d:g}: n={repeats_needed(d)}" for d in EFFECT_SIZES))
        print(f"  Smallest difference detectable (raw units, baseline sd), per metric:")
        for m, r in last.items():
            print(f"  {m:<15} sd {fmt(r['baseline_sd'])}:  n=3 -> {fmt(r['detectable_diff_n3'])}, "
                  f"n=5 -> {fmt(r['detectable_diff_n5'])}, n=10 -> {fmt(r['detectable_diff_n10'])}")


if __name__ == "__main__":
    main()
