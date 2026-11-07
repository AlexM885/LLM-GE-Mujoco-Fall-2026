#!/usr/bin/env python3
"""Pick the parents the VLM watches in Stage 1 of the multi-aux experiment.

Reads the trained LLM-GE XQC genes under RUNS_ROOT/<gene_id>/ (descriptors.json
for the return, config.json for env and budget, actor.pkl to roll them out) and
writes three files to --out-dir:

  parents.txt       "<gene_id> <top|bottom> <run_dir>" per line (capture.sbatch)
  parents.json      the selection with returns, the rule, and why genes were skipped
  fitness_map.json  {gene_id: return}, the --fitness-map of src/aux_library.py

Selection (deterministic; ties broken by gene id):
  top     the --n-top genes with the highest return
  bottom  the --n-bottom lowest-return genes whose return is still above --floor.
          A floor, because a gene that falls over at reset shows the VLM nothing
          about gait; the bottom parents should move and fail visibly.
A gene's return is seed 0's 10-episode deterministic return
(descriptors.json mean_return_per_seed[0]): capture.sbatch rolls out seed 0.

Only genes trained on --env with the most common training budget (--max-steps
auto) are eligible, so "bad" never just means "trained for fewer steps".

Standard library only: runs on the login node with any Python 3.8+.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys

DEFAULT_RUNS_ROOT = "/storage/ice1/5/8/nsani3/xqc-baseline/runs/llmge"
GENE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def scan_genes(runs_root: str, env: str) -> tuple[list[dict], collections.Counter]:
    """Every gene dir under runs_root trained on ``env`` with a usable actor."""
    genes, skipped = [], collections.Counter()
    if not os.path.isdir(runs_root):
        raise SystemExit(f"runs root {runs_root} does not exist")
    for gene_id in sorted(os.listdir(runs_root)):
        run_dir = os.path.join(runs_root, gene_id)
        if not os.path.isdir(run_dir):
            continue
        if not GENE_ID_RE.match(gene_id):
            skipped["unsafe gene id"] += 1
            continue
        try:
            with open(os.path.join(run_dir, "config.json"), encoding="utf-8") as fh:
                cfg = json.load(fh)
        except (OSError, json.JSONDecodeError):
            skipped["no readable config.json"] += 1
            continue
        if (cfg.get("env") or {}).get("name") != env:
            skipped[f"env is not {env}"] += 1
            continue
        if not os.path.isfile(os.path.join(run_dir, "actor.pkl")):
            skipped["no actor.pkl"] += 1
            continue
        try:
            with open(os.path.join(run_dir, "descriptors.json"), encoding="utf-8") as fh:
                desc = json.load(fh)
            per_seed = [float(r) for r in desc["mean_return_per_seed"]]
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
            skipped["no usable descriptors.json"] += 1
            continue
        if not per_seed or not all(math.isfinite(r) for r in per_seed):
            skipped["non-finite return"] += 1
            continue
        genes.append({
            "gene_id": gene_id,
            "run_dir": os.path.abspath(run_dir),
            "return": per_seed[0],
            "mean_return": sum(per_seed) / len(per_seed),
            "num_seeds": len(per_seed),
            "max_steps": cfg.get("max_steps"),
        })
    return genes, skipped


def select(genes: list[dict], n_top: int, n_bottom: int, floor: float,
           max_steps: str = "auto") -> dict:
    """Apply the selection rule (module docstring). Raises SystemExit if impossible."""
    budgets = collections.Counter(g["max_steps"] for g in genes)
    if max_steps == "auto":
        if not budgets:
            raise SystemExit("no eligible genes")
        # Most common budget; on a tie the larger one (better trained parents).
        budget = max(budgets, key=lambda b: (budgets[b], b if isinstance(b, int) else -1))
    elif max_steps == "any":
        budget = None
    else:
        budget = int(max_steps)
    pool = [g for g in genes if budget is None or g["max_steps"] == budget]
    by_return = sorted(pool, key=lambda g: (-g["return"], g["gene_id"]))
    top = by_return[:n_top]
    if len(top) < n_top:
        raise SystemExit(f"only {len(pool)} eligible genes, need {n_top} top parents")
    taken = {g["gene_id"] for g in top}
    above = sorted((g for g in pool if g["return"] > floor and g["gene_id"] not in taken),
                   key=lambda g: (g["return"], g["gene_id"]))
    bottom = above[:n_bottom]
    if len(bottom) < n_bottom:
        raise SystemExit(f"only {len(above)} non-top genes have return > {floor:g}; need {n_bottom} "
                         "bottom parents (lower --floor or --n-bottom)")
    if bottom and top and max(g["return"] for g in bottom) >= min(g["return"] for g in top):
        raise SystemExit("bottom parents are not worse than the top parents; "
                         "the pool is too small for a contrast")
    return {"budget": budget, "budgets_seen": {str(k): v for k, v in sorted(budgets.items(), key=str)},
            "pool_size": len(pool), "top": top, "bottom": bottom}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs-root", default=DEFAULT_RUNS_ROOT)
    p.add_argument("--env", default="Walker2d-v5")
    p.add_argument("--n-top", type=int, default=2)
    p.add_argument("--n-bottom", type=int, default=2)
    p.add_argument("--floor", type=float, default=300.0,
                   help="bottom parents must have return strictly above this")
    p.add_argument("--max-steps", default="auto",
                   help="training budget of eligible genes: auto (most common), any, or a number")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args(argv)
    if args.n_top < 1 or args.n_bottom < 0:
        p.error("--n-top must be >= 1 and --n-bottom >= 0")

    genes, skipped = scan_genes(args.runs_root, args.env)
    chosen = select(genes, args.n_top, args.n_bottom, args.floor, args.max_steps)
    selected = ([dict(g, role="top") for g in chosen["top"]]
                + [dict(g, role="bottom") for g in chosen["bottom"]])

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "parents.txt"), "w", encoding="utf-8") as fh:
        for g in selected:
            fh.write(f"{g['gene_id']} {g['role']} {g['run_dir']}\n")
    record = {
        "runs_root": os.path.abspath(args.runs_root), "env": args.env,
        "rule": (f"top {args.n_top} by seed-0 return; bottom {args.n_bottom} = lowest seed-0 return "
                 f"above floor {args.floor:g}; ties by gene id; training budget {chosen['budget']}"),
        "floor": args.floor, "max_steps": chosen["budget"], "budgets_seen": chosen["budgets_seen"],
        "eligible": len(genes), "pool": chosen["pool_size"], "skipped": dict(skipped),
        "selected": selected,
    }
    with open(os.path.join(args.out_dir, "parents.json"), "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    with open(os.path.join(args.out_dir, "fitness_map.json"), "w", encoding="utf-8") as fh:
        json.dump({g["gene_id"]: g["return"] for g in selected}, fh, indent=2)

    print(f"[parents] {len(genes)} {args.env} genes with actor.pkl ({chosen['pool_size']} at budget "
          f"{chosen['budget']}); skipped: {dict(skipped) or 'none'}")
    for g in selected:
        print(f"[parents] {g['role']:<6} {g['gene_id']:<40} return {g['return']:9.1f}")
    print(f"[parents] wrote parents.txt, parents.json, fitness_map.json to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
