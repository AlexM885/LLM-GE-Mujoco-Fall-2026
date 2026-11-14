#!/usr/bin/env python3
"""Read-out of the matched VLM-loop runs (scripts/multiaux/VLMLOOP.md, step 2).

    python3 scripts/multiaux/vlmloop_analyze.py RUN [RUN...] [--reeval-suffix R] [--top 5]

Each RUN is a run directory of the checkout (launch_vlmloop.sh). Reads only
RUN/island_*/gene_log.csv (one row per evaluated gene: generation, id, valid,
fitness, cell) and the genes' results files. The archive is rebuilt from the
log: a cell's elite is its best valid gene so far. Per run:

1. offspring quality per generation (genes evaluated, trained, mean / median /
   best fitness of those that trained) and over generations 1..last, with the
   share scoring at least 3,000 and the number below 1,500;
2. the archive after the last generation: cells, mean elite, QD score, best,
   mean of the top N elites;
3. if results for <gene id><suffix> exist (the top elites retrained on fresh
   seeds, gene_eval.sbatch with SEED=100), the top N on those numbers.

Standard library only.
"""
import argparse
import csv
import glob
import os
import statistics

FAILED = -999998.0


def result(results_dir, gene, column="mean_reward"):
    try:
        with open(os.path.join(results_dir, f"{gene}_results.csv"), newline="") as f:
            value = float(next(csv.DictReader(f))[column])
    except (OSError, StopIteration, KeyError, ValueError):
        return None
    return value if value > FAILED else None


def read_run(run):
    logs = glob.glob(os.path.join(run, "island_*", "gene_log.csv"))
    if not logs:
        raise SystemExit(f"{run}: no island_*/gene_log.csv")
    with open(logs[0], newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = []
        for r in reader:
            if len(r) < 5:
                continue
            valid = r[2] == "1" and r[3] != ""
            rows.append({"generation": int(r[0]), "gene": r[1], "valid": valid,
                         "fitness": float(r[3]) if valid else None, "cell": r[4] if valid else ""})
    return header, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--results", default="sota/XQC/llmge/results")
    ap.add_argument("--reeval-suffix", default="R")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    summary = {}
    for run in args.runs:
        name = os.path.basename(os.path.normpath(run))
        _, rows = read_run(run)
        generations = sorted({r["generation"] for r in rows})
        print(f"\n== {name}: {len(rows)} genes over generations {generations[0]}..{generations[-1]}")
        print(f"{'gen':>4s} {'evaluated':>9s} {'trained':>7s} {'mean':>7s} {'median':>7s} {'best':>7s} | "
              f"{'cells':>5s} {'QD score':>9s} {'archive best':>12s} {'top-' + str(args.top) + ' mean':>10s}")
        elites, seen = {}, set()
        per_gen = {}
        for g in generations:
            new = [r for r in rows if r["generation"] == g and r["gene"] not in seen]
            seen.update(r["gene"] for r in new)
            fit = [r["fitness"] for r in new if r["valid"]]
            for r in new:
                if r["valid"] and r["cell"] and (r["cell"] not in elites or r["fitness"] > elites[r["cell"]]["fitness"]):
                    elites[r["cell"]] = r
            top = sorted((e["fitness"] for e in elites.values()), reverse=True)[:args.top]
            per_gen[g] = fit
            print(f"{g:4d} {len(new):9d} {len(fit):7d} "
                  + (f"{statistics.mean(fit):7.0f} {statistics.median(fit):7.0f} {max(fit):7.0f}" if fit else f"{'-':>7s} {'-':>7s} {'-':>7s}")
                  + f" | {len(elites):5d} {sum(e['fitness'] for e in elites.values()):9.0f} "
                  + (f"{max(top):12.0f} {statistics.mean(top):10.0f}" if top else ""))
        offspring = [f for g in generations if g > 0 for f in per_gen[g]]
        top = sorted(elites.values(), key=lambda e: -e["fitness"])[:args.top]
        print(f"offspring of generations 1..{generations[-1]}: {len(offspring)} trained, "
              + (f"mean {statistics.mean(offspring):.0f}, median {statistics.median(offspring):.0f}, "
                 f"sd {statistics.pstdev(offspring):.0f}; at least 3,000: {sum(f >= 3000 for f in offspring)} "
                 f"({100 * sum(f >= 3000 for f in offspring) / len(offspring):.0f}%), below 1,500: "
                 f"{sum(f < 1500 for f in offspring)}" if offspring else "none"))
        elite_fit = [e["fitness"] for e in elites.values()]
        print(f"final archive: {len(elite_fit)} cells, mean elite {statistics.mean(elite_fit):.0f}, "
              f"QD score {sum(elite_fit):.0f}, elites below 1,500: {sum(f < 1500 for f in elite_fit)}")
        print(f"top {args.top} elites: " + ", ".join(f"{e['gene'][-6:]} {e['fitness']:.0f} (gen {e['generation']})" for e in top))
        fresh = [(e, result(args.results, e["gene"] + args.reeval_suffix)) for e in top]
        have = [(e, v) for e, v in fresh if v is not None]
        if have:
            print(f"  on fresh seeds ({len(have)}/{len(top)} done): "
                  + ", ".join(f"{e['gene'][-6:]} {v:.0f}" for e, v in have)
                  + f"; mean {statistics.mean(v for _, v in have):.0f}")
        summary[name] = {"offspring_mean": statistics.mean(offspring) if offspring else None,
                         "mean_elite": statistics.mean(elite_fit), "qd": sum(elite_fit),
                         "top_mean": statistics.mean(e["fitness"] for e in top) if top else None,
                         "best": max((e["fitness"] for e in top), default=None),
                         "fresh_mean": statistics.mean(v for _, v in have) if len(have) == len(top) and have else None,
                         "top": [e["gene"] for e in top]}
    print("\nsummary")
    for name, s in summary.items():
        print(f"  {name}: offspring mean {s['offspring_mean'] and round(s['offspring_mean'])}, mean elite "
              f"{round(s['mean_elite'])}, QD {round(s['qd'])}, archive best "
              f"{s['best'] and round(s['best'])}, top-{args.top} mean {s['top_mean'] and round(s['top_mean'])}, "
              f"top-{args.top} on fresh seeds {s['fresh_mean'] and round(s['fresh_mean'])}; top genes: {' '.join(s['top'])}")


if __name__ == "__main__":
    main()
