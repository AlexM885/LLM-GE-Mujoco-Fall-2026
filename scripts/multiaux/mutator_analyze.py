#!/usr/bin/env python3
"""Mutator pilot analysis (scripts/multiaux/MUTATOR.md).

    python scripts/multiaux/mutator_analyze.py EVALS_DIR CHILD_RUNS_JSON

EVALS_DIR/<run>.csv is each run's eval.csv (parents: parent_G1..G4; children:
the run names in CHILD_RUNS_JSON, which maps <arm>_<parent>_<draw> -> run).
Score = mean over seeds of the final evaluation return; AUC = mean over seeds
and evaluation steps. Effect = child - parent. Contrasts permute arm labels
among the children of the same parent.
"""
import csv, json, os, sys
import numpy as np

ARMS = ("code", "curve", "tele", "clip")


def load(path):
    by = {}
    for r in csv.DictReader(open(path)):
        by.setdefault(int(r["seed"]), {})[int(r["env_step"])] = float(r["return"])
    last = max(max(v) for v in by.values())
    final = np.array([by[s][last] for s in sorted(by)])
    auc = np.array([np.mean([v for k, v in by[s].items() if k > 1]) for s in sorted(by)])
    return {"final": final, "auc": auc, "last": last, "seeds": len(by)}


def main():
    evals, cmap = sys.argv[1], json.load(open(sys.argv[2]))
    runs = {f[:-4]: load(os.path.join(evals, f)) for f in os.listdir(evals) if f.endswith(".csv")}
    print("parents")
    for p in ("G1", "G2", "G3", "G4"):
        r = runs[f"parent_{p}"]
        print(f"  {p}: final {r['final'].mean():7.0f} (sd {r['final'].std(ddof=1):5.0f})  auc {r['auc'].mean():7.0f}  steps {r['last']} seeds {r['seeds']}")
    rows = []
    for name, run in sorted(cmap.items()):
        arm, parent, draw = name.split("_")
        if run not in runs:
            print("  MISSING", name, run)
            continue
        c, p = runs[run], runs[f"parent_{parent}"]
        d = c["final"] - p["final"]
        rows.append({"arm": arm, "parent": parent, "run": run, "final": c["final"].mean(),
                     "effect": d.mean(), "se": d.std(ddof=1) / np.sqrt(len(d)),
                     "auc_effect": (c["auc"] - p["auc"]).mean()})
    print("\nchildren (effect = child - parent, mean over 10 paired seeds)")
    for r in rows:
        print(f"  {r['arm']:5s} {r['parent']} {r['run']:16s} final {r['final']:7.0f}  effect {r['effect']:+7.0f} (se {r['se']:4.0f})  auc effect {r['auc_effect']:+7.0f}")
    print("\narms")
    for metric in ("effect", "auc_effect"):
        print(f" {metric}")
        for arm in ARMS:
            v = np.array([r[metric] for r in rows if r["arm"] == arm])
            per = {p: np.mean([r[metric] for r in rows if r["arm"] == arm and r["parent"] == p]) for p in ("G1", "G2", "G3", "G4")}
            print(f"  {arm:5s} n={len(v)} mean {v.mean():+7.0f}  above parent {int((v > 0).sum())}/{len(v)}  by parent "
                  + " ".join(f"{p} {x:+6.0f}" for p, x in per.items()))
    rng = np.random.default_rng(0)
    print("\ncontrasts (difference of arm means; permutation of arm labels within parent, 100k draws)")
    for metric in ("effect", "auc_effect"):
        for a, b in (("clip", "code"), ("clip", "curve"), ("clip", "tele"), ("curve", "code"), ("tele", "code")):
            sub = [r for r in rows if r["arm"] in (a, b)]
            x = np.array([r[metric] for r in sub]); lab = np.array([r["arm"] == a for r in sub])
            par = np.array([r["parent"] for r in sub])
            obs = x[lab].mean() - x[~lab].mean()
            hits = 0
            for _ in range(100000):
                l2 = lab.copy()
                for p in set(par):
                    idx = np.where(par == p)[0]
                    l2[idx] = rng.permutation(lab[idx])
                hits += abs(x[l2].mean() - x[~l2].mean()) >= abs(obs) - 1e-9
            print(f"  {metric:10s} {a} - {b}: {obs:+7.0f}  p {hits / 100000:.3f}")


if __name__ == "__main__":
    main()
