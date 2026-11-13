#!/usr/bin/env python3
"""Aux-reward screen analysis (scripts/multiaux/AUXOPT.md).

    python scripts/multiaux/auxopt_analyze.py EVALS_DIR [DESIGN_JSON]

EVALS_DIR/<job>.csv is each job's eval.csv, named as in the design
(pbrs0_s10, ...), plus none_s10.csv / none_s20.csv for the unshaped controls.
Per mode: outcome ~ seed fixed effects + on_k + on_k * (log w_k - mean log w)
for every term k. `on` = effect of switching the term on at the geometric-mean
weight of the mode's range; `slope` = change per e-fold more weight.
"""
import csv
import json
import os
import sys

import numpy as np

OUTCOMES = ("final", "auc", "at100k")


def load(path):
    by = {}
    for r in csv.DictReader(open(path)):
        by.setdefault(int(r["seed"]), {})[int(r["env_step"])] = float(r["return"])
    out = {}
    for s, c in by.items():
        last = max(c)
        out[s] = {"final": c[last], "auc": float(np.mean([v for k, v in c.items() if k > 1])),
                  "at100k": c.get(100000, float("nan")), "last": last}
    return out


def main():
    evals = sys.argv[1]
    design = json.load(open(sys.argv[2] if len(sys.argv) > 2 else
                            os.path.join(os.path.dirname(os.path.abspath(__file__)), "auxopt_design.json")))
    terms = list(next(iter(design.values()))["weights"][0])
    control = {}
    for outer in (10, 20):
        control.update(load(os.path.join(evals, f"none_s{outer}.csv")))
    for mode in ("pbrs", "bonus"):
        rows = []
        for name, job in design.items():
            path = os.path.join(evals, name + ".csv")
            if job["mode"] != mode or not os.path.exists(path):
                continue
            res = load(path)
            for i, s in enumerate(sorted(res)):
                if res[s]["last"] >= 300000:
                    rows.append((s, job["weights"][i], res[s]))
        if not rows:
            continue
        seeds = sorted(control)
        logs = np.log([w[t] for _, w, _ in rows for t in terms if w[t] > 0])
        centre = float(logs.mean())
        print(f"\n== {mode}: {len(rows)} shaped runs + {len(seeds)} controls; weight centre {np.exp(centre):.2f}")
        for oc in OUTCOMES:
            y = np.array([r[2][oc] for r in rows] + [control[s][oc] for s in seeds])
            on = np.array([[float(w[t] > 0) for t in terms] for _, w, _ in rows] + [[0.0] * len(terms)] * len(seeds))
            lw = np.array([[np.log(w[t]) - centre if w[t] > 0 else 0.0 for t in terms] for _, w, _ in rows]
                          + [[0.0] * len(terms)] * len(seeds))
            sd = [r[0] for r in rows] + seeds
            D = np.array([[x == s for s in seeds] for x in sd], float)
            A = np.hstack([on, lw, D])
            b = np.linalg.lstsq(A, y, rcond=None)[0]
            resid = y - A @ b
            s2 = resid @ resid / (len(y) - np.linalg.matrix_rank(A))
            se = np.sqrt(np.diag(s2 * np.linalg.pinv(A.T @ A)))
            diff = np.array([r[2][oc] - control[r[0]][oc] for r in rows])
            print(f" {oc}: shaped - control mean {diff.mean():+.0f} (se {diff.std(ddof=1) / np.sqrt(len(diff)):.0f}), "
                  f"better than control {int((diff > 0).sum())}/{len(diff)}, resid sd {np.sqrt(s2):.0f}")
            k = len(terms)
            for i, t in enumerate(terms):
                print(f"   {t:16s} on {b[i]:+7.0f} (t {b[i] / se[i]:+.1f})   slope {b[k + i]:+7.0f} (t {b[k + i] / se[k + i]:+.1f})"
                      f"   n on {int(on[:, i].sum())}")
        best = sorted(rows, key=lambda r: r[2]["auc"] - control[r[0]]["auc"], reverse=True)[:5]
        print(" top 5 runs by AUC gain over their control seed:")
        for s, w, r in best:
            print(f"   seed {s}: auc {r['auc'] - control[s]['auc']:+.0f} final {r['final'] - control[s]['final']:+.0f}  "
                  + ", ".join(f"{t}={v:g}" for t, v in w.items() if v > 0))


if __name__ == "__main__":
    main()
