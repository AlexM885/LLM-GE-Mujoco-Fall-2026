#!/usr/bin/env python3
"""Statistics for the speed probe (same method as race_stats.py).

Unit = one policy. Primary score per policy = Spearman rho between the model's speed
estimates and the true window speeds (scale free; constant answers score 0).

    A  every other arm vs the current-pipeline baseline (gemma3_8f)    one-tailed Welch + Holm
    B  every non-baseline arm vs the 16-image baseline (gemma3_16f)    one-tailed Welch + Holm
    gate  one-sample t of the per-policy rho against 0 (does the arm track speed at all?)

Only rho is tested. Percentage error, the share within 25 %, the steady-only rho and the
best-constant reference are DESCRIPTIVE (no p-values), so there is one pre-declared test
per arm per baseline and Holm is honest.

    python analysis/speed_stats.py --results-root $ROOT/speed_results --out $ROOT/speed_results/stats.md
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import race_stats as rs  # noqa: E402  (family, tier, fmt, BASE_*, ARM_ORDER)


def read_rho(path, col="rho"):
    with open(path, newline="") as f:
        return {r["policy"]: (float(r[col]), int(r["n"])) for r in csv.DictReader(f)}


def load(root):
    arms, summ = {}, {}
    for n in rs.ARM_ORDER:
        d = os.path.join(root, n)
        if os.path.isfile(os.path.join(d, "scores.csv")):
            arms[n] = {"rho": read_rho(os.path.join(d, "scores.csv")),
                       "steady": read_rho(os.path.join(d, "scores.csv"), "rho_steady")}
            with open(os.path.join(d, "summary.json")) as f:
                summ[n] = json.load(f)
    return arms, summ


def vec(arm_scores, policies):
    return np.array([arm_scores[p][0] for p in policies])


def gate(v):
    """One-sided one-sample t of per-policy rho vs 0; zero-variance safe."""
    if len(v) > 1 and float(np.var(v)) > 0:
        return float(stats.ttest_1samp(v, 0.0, alternative="greater").pvalue)
    return 1.0 if float(np.mean(v)) <= 0 else 0.0


def table(title, baseline, rows):
    lines = [f"### {title}", "", f"Baseline `{baseline}`. One-tailed Welch on per-policy rho, Holm within this table.", "",
             "| arm | mean rho | diff | 95% CI of diff | t | p (raw) | p (Holm) | matched-pairs p | d | tier |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['mean_arm']:.3f} | {r['diff']:+.3f} | [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | "
                     f"{rs.fmt(r['t'], 3)} | {r['p_one_tailed']:.4f} | {r['p_holm']:.4f} | {r['paired_p']:.4f} | "
                     f"{rs.fmt(r['cohens_d'], 3)} | {r['tier']} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    arms, summ = load(a.results_root)
    for need in (rs.BASE_8F, rs.BASE_16F):
        if need not in arms:
            raise SystemExit(f"missing baseline results: {a.results_root}/{need}/scores.csv")
    policies = sorted(set.intersection(*[set(v["rho"]) for v in arms.values()]))
    names = [n for n in rs.ARM_ORDER if n in arms]
    vecs = {n: vec(arms[n]["rho"], policies) for n in names}
    lines = ["# Speed probe statistics", "",
             f"arms: {', '.join(names)}  |  matched units (policies): {len(policies)}  |  alpha={a.alpha}", ""]
    lines += table("A. vs the current-pipeline baseline (8 frames)", rs.BASE_8F,
                   rs.family(vecs, rs.BASE_8F, [n for n in names if n != rs.BASE_8F], a.alpha))
    lines += table("B. vs the 16-image baseline", rs.BASE_16F,
                   rs.family(vecs, rs.BASE_16F, [n for n in names if n not in (rs.BASE_8F, rs.BASE_16F)], a.alpha))

    lines += ["### Does the arm track speed at all? (gate)", "",
              "| arm | mean rho | policies with rho > 0 | p (one-sample t vs 0) |", "|---|---|---|---|"]
    for n in names:
        v = vecs[n]
        lines.append(f"| {n} | {np.mean(v):.3f} | {int((v > 0).sum())} / {len(v)} | {gate(v):.4f} |")

    oracle = next(iter(summ.values()))["oracle_constant_within_25pct"]
    lines += ["", "### Descriptive (no p-values)", "",
              f"Best single constant answer would be within 25% on {oracle:.0%} of clips (shortcut reference).", "",
              "| arm | median % error | within 25% | mean rho, steady windows only | parse failures | distinct answers |",
              "|---|---|---|---|---|---|"]
    for n in names:
        s = summ[n]
        mape = "n/a" if s["median_ape"] is None else f"{100 * s['median_ape']:.0f}%"
        st = float(np.mean(vec(arms[n]["steady"], policies)))
        lines.append(f"| {n} | {mape} | {s['within_25pct']:.0%} | {st:.3f} | {s['parse_failures']} | {s['distinct_answers']} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
