#!/usr/bin/env python3
"""Statistics for the race probe (method of the EMADE stats slides + Holm).

Unit = one policy (its accuracy over all of its queries); every arm answered the
same queries, so there are N matched units per arm.

Two families of one-tailed Welch tests (H0: arm <= baseline, H1: arm > baseline):
    A  every other arm vs  the current-pipeline baseline (8 frames) (is perception above what we use now?)
    B  every non-baseline arm vs the 16-image baseline (is it better than simply giving
                                                       the same model all the frames?)
Holm is applied WITHIN each family. Each row reports the raw one-tailed p, the Holm p,
the difference with a 95% CI, Cohen's d, and a matched-pairs t-test (secondary).

Tiers (fixed before looking at data):
    significant   Holm p < alpha
    suggestive    raw p < alpha but Holm p >= alpha   -> confirm on fresh clips with ONE test
    no            otherwise

Chance gate (does the arm beat guessing at all?), one-sided, for every arm:
    policy-level one-sample t-test of the per-policy accuracies against 0.5 (conservative)
    exact binomial on all queries against 0.5 (assumes independent queries, so optimistic)

    python analysis/race_stats.py --results-root $ROOT/race_results --out $ROOT/race_results/stats.md
"""
import argparse
import csv
import math
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import welch_compare as wc  # noqa: E402

BASE_8F, BASE_16F = "gemma3_8f", "gemma3_16f"
ARM_ORDER = ["gemma3_8f", "gemma3_16f", "gemma4_16f", "gemma4_video", "cosmos_video",
             "molmo2o_video", "llava_video", "smolvlm2_video"]


def read_scores(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return {r["policy"]: (float(r["accuracy"]), int(r["n"])) for r in rows}


def load_arms(root, names=None):
    arms = {}
    for n in (names or ARM_ORDER):
        p = os.path.join(root, n, "scores.csv")
        if os.path.isfile(p):
            arms[n] = read_scores(p)
    return arms


def aligned(arms):
    """Per-policy accuracy vectors over the policies every arm has."""
    common = sorted(set.intersection(*[set(v) for v in arms.values()]))
    return {n: np.array([v[p][0] for p in common]) for n, v in arms.items()}, common


def tier(raw_p, holm_p, alpha):
    if holm_p < alpha:
        return "significant"
    if raw_p < alpha:
        return "suggestive"
    return "no"


def family(vecs, baseline, arm_names, alpha=0.05):
    rows = []
    for n in arm_names:
        r = wc.welch(vecs[n], vecs[baseline])
        pr = wc.paired(vecs[n], vecs[baseline])
        rows.append({"arm": n, **r, "paired_p": pr["p_one_tailed"]})
    adj = wc.holm([r["p_one_tailed"] for r in rows]) if rows else []
    for r, a in zip(rows, adj):
        r["p_holm"] = a
        r["tier"] = tier(r["p_one_tailed"], a, alpha)
    return rows


def chance_gate(arms, vecs):
    out = []
    for n, v in vecs.items():
        if len(v) > 1 and float(np.var(v)) > 0:
            t = stats.ttest_1samp(v, 0.5, alternative="greater")
            p_unit = float(t.pvalue)
        else:
            p_unit = 1.0 if float(np.mean(v)) <= 0.5 else 0.0
        k = sum(round(acc * cnt) for acc, cnt in arms[n].values())
        total = sum(cnt for _, cnt in arms[n].values())
        p_bin = float(stats.binomtest(k, total, 0.5, alternative="greater").pvalue)
        out.append({"arm": n, "mean_acc": float(np.mean(v)), "p_policy_t": p_unit,
                    "k": k, "n": total, "p_binomial": p_bin})
    return out


def fmt(x, d=4):
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return str(x)
    return f"{x:.{d}g}"


def table(title, baseline, rows):
    lines = [f"### {title}", "",
             f"Baseline `{baseline}`. One-tailed Welch, Holm within this table.", "",
             "| arm | mean acc | diff | 95% CI of diff | t | p (raw) | p (Holm) | matched-pairs p | d | tier |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['arm']} | {r['mean_arm']:.3f} | {r['diff']:+.3f} | "
                     f"[{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}] | {fmt(r['t'], 3)} | "
                     f"{r['p_one_tailed']:.4f} | {r['p_holm']:.4f} | {r['paired_p']:.4f} | "
                     f"{fmt(r['cohens_d'], 3)} | {r['tier']} |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-root", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    arms = load_arms(a.results_root)
    for need in (BASE_8F, BASE_16F):
        if need not in arms:
            raise SystemExit(f"missing baseline results: {a.results_root}/{need}/scores.csv")
    vecs, units = aligned(arms)
    names = [n for n in ARM_ORDER if n in vecs]
    lines = ["# Race probe statistics", "",
             f"arms: {', '.join(names)}  |  matched units (policies): {len(units)}  |  alpha={a.alpha}", ""]
    lines += table("A. vs the current-pipeline baseline (8 frames)", BASE_8F,
                   family(vecs, BASE_8F, [n for n in names if n != BASE_8F], a.alpha))
    lines += table("B. vs the 16-image baseline", BASE_16F,
                   family(vecs, BASE_16F, [n for n in names if n not in (BASE_8F, BASE_16F)], a.alpha))
    lines += ["### Chance gate (does the arm beat guessing?)", "",
              "| arm | mean acc | p (policy-level t vs 0.5) | correct / queries | p (binomial) |",
              "|---|---|---|---|---|"]
    for g in chance_gate({n: arms[n] for n in names}, {n: vecs[n] for n in names}):
        lines.append(f"| {g['arm']} | {g['mean_acc']:.3f} | {g['p_policy_t']:.4f} | "
                     f"{g['k']} / {g['n']} | {g['p_binomial']:.4f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            f.write(text)


if __name__ == "__main__":
    main()
