#!/usr/bin/env python3
"""Pick the genes whose rollouts the VLM perception probe shows (src/vlm_probe.py).

A deterministic stratified pick across the return distribution, so the clips
range from parents that fall at once to fast runners and the ground-truth
answers are not all alike. Reads the trained LLM-GE XQC genes under
RUNS_ROOT/<gene_id>/ exactly like select_parents.py (config.json env,
actor.pkl present, return = descriptors.json mean_return_per_seed[0], the seed
capture.sbatch rolls out) and writes to --out-dir:

  genes.txt    "<gene_id> probe <run_dir>" per line (capture.sbatch with
               MIN_TOP=0 MIN_BOTTOM=0, then vlm_probe.py --genes-file)
  genes.json   the selection with returns, quantile bins, the rule and skips

Rule: the eligible genes (return >= --min-return, training budget per
--max-steps) are sorted by (return, gene id) and cut into N bins of equal
count (bin i holds ranks floor(i*M/N) .. floor((i+1)*M/N) - 1 of M); each bin
contributes its median-rank gene (the lower one of two middles).

Standard library only: runs on the login node with any Python 3.8+.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from select_parents import DEFAULT_RUNS_ROOT, scan_genes  # noqa: E402


def pick_budget(genes: list, max_steps: str):
    """None (any budget), the most common one (auto; ties: the larger), or the given number."""
    if max_steps == "any":
        return None
    if max_steps == "auto":
        budgets = collections.Counter(g["max_steps"] for g in genes)
        if not budgets:
            raise SystemExit("no eligible genes")
        return max(budgets, key=lambda b: (budgets[b], b if isinstance(b, int) else -1))
    return int(max_steps)


def stratified(pool: list, n: int) -> list:
    """N genes, one per equal-count bin of the (return, gene id) order; each with its bin."""
    ranked = sorted(pool, key=lambda g: (g["return"], g["gene_id"]))
    m = len(ranked)
    if n > m:
        raise SystemExit(f"only {m} eligible genes, cannot pick {n}")
    picks = []
    for i in range(n):
        lo, hi = (i * m) // n, ((i + 1) * m) // n
        g = ranked[(lo + hi - 1) // 2]
        picks.append(dict(g, bin=i, bin_ranks=[lo, hi - 1],
                          bin_returns=[ranked[lo]["return"], ranked[hi - 1]["return"]],
                          quantile=round(((lo + hi - 1) / 2 + 0.5) / m, 4)))
    return picks


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--n", type=int, default=24, help="genes to pick")
    p.add_argument("--min-return", type=float, default=None,
                   help="leave out genes below this seed-0 return (default: none)")
    p.add_argument("--max-steps", default="any",
                   help="training budget of eligible genes: any (default), auto (most common) or a number")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    if args.n < 1:
        p.error("--n must be >= 1")

    genes, skipped = scan_genes(args.runs_root, args.env)
    budget = pick_budget(genes, args.max_steps)
    pool = []
    for g in genes:
        if budget is not None and g["max_steps"] != budget:
            skipped[f"training budget is not {budget}"] += 1
        elif args.min_return is not None and g["return"] < args.min_return:
            skipped[f"return below {args.min_return:g}"] += 1
        else:
            pool.append(g)
    picks = stratified(pool, args.n)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "genes.txt"), "w", encoding="utf-8") as fh:
        for g in picks:
            fh.write(f"{g['gene_id']} probe {g['run_dir']}\n")
    record = {
        "runs_root": os.path.abspath(args.runs_root), "env": args.env, "n": args.n,
        "rule": ("eligible genes sorted by (seed-0 return, gene id), cut into n equal-count bins; "
                 "each bin's median-rank gene (lower middle)"),
        "min_return": args.min_return, "max_steps": budget, "eligible": len(genes), "pool": len(pool),
        "skipped": dict(skipped),
        "pool_returns": {"min": min(g["return"] for g in pool), "max": max(g["return"] for g in pool)},
        "selected": picks,
    }
    with open(os.path.join(args.out_dir, "genes.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)

    print(f"[probe-genes] {len(genes)} {args.env} genes with actor.pkl, pool {len(pool)} "
          f"(budget {budget if budget is not None else 'any'}); skipped: {dict(skipped) or 'none'}")
    for g in picks:
        print(f"[probe-genes] bin {g['bin']:>2} q={g['quantile']:.3f} {g['gene_id']:<40} "
              f"return {g['return']:9.1f}")
    print(f"[probe-genes] wrote genes.txt, genes.json to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
