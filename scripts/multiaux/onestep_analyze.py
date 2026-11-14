#!/usr/bin/env python3
"""One-step operator test, read-out (scripts/multiaux/VLMLOOP.md, step 1).

    python3 scripts/multiaux/onestep_analyze.py [TEST_DIR] [RESULTS_DIR]

TEST_DIR (default $MULTIAUX_ROOT/vlmloop/onestep) holds children.tsv and
evals.tsv (onestep.sbatch); RESULTS_DIR (default sota/XQC/llmge/results) the
<gene>_results.csv files. Fitness = mean_reward. A child that was not written
or did not train (a failed results row, or its id in TEST_DIR/failed.txt for a job
that hit the time limit) is scored as its parent. D = mean over (parent, draw) pairs of
vlm child - text child; one-sided exact sign-flip p. Standard library only.
"""
import csv
import itertools
import os
import sys

FAILED = -999998.0


def fitness(results_dir, gene):
    try:
        with open(os.path.join(results_dir, f"{gene}_results.csv"), newline="") as f:
            value = float(next(csv.DictReader(f))["mean_reward"])
    except (OSError, StopIteration, KeyError, ValueError):
        return None
    return value if value > FAILED else float("nan")


def signflip_one_sided(diffs):
    """P(mean of sign-flipped diffs >= observed mean)."""
    n, observed = len(diffs), sum(diffs)
    if n == 0:
        return float("nan")
    if n <= 22:
        hits = sum(1 for signs in itertools.product((1, -1), repeat=n)
                   if sum(s * d for s, d in zip(signs, diffs)) >= observed - 1e-9)
        return hits / 2 ** n
    import random
    rng = random.Random(0)
    draws = 200000
    hits = sum(1 for _ in range(draws)
               if sum(d if rng.random() < 0.5 else -d for d in diffs) >= observed - 1e-9)
    return hits / draws


def main():
    root = os.environ.get("MULTIAUX_ROOT", "/storage/ice1/5/8/nsani3/multiaux")
    test = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "vlmloop", "onestep")
    results = sys.argv[2] if len(sys.argv) > 2 else "sota/XQC/llmge/results"
    evals = dict(line.rstrip("\n").split("\t") for line in open(os.path.join(test, "evals.tsv")) if line.strip())
    # Genes whose job ended without a results file (Slurm time limit), one id per line.
    failed_path = os.path.join(test, "failed.txt")
    failed = set(open(failed_path).read().split()) if os.path.exists(failed_path) else set()
    children = {}
    for line in open(os.path.join(test, "children.tsv")):
        if line.strip():
            arm, parent, draw, tno, child, written = line.rstrip("\n").split("\t")[:6]
            children[(parent, int(draw), arm)] = (child, written == "1", tno)
    parents = sorted({k[0] for k in children})
    pfit = {p: fitness(results, p) for p in parents}
    print(f"{len(parents)} parents, {len(children)} children; parent fitness: "
          + ", ".join(f"{p[-6:]} {pfit[p]:.0f}" for p in parents))
    pairs, pending, scored_as_parent = [], 0, {"text": 0, "vlm": 0}
    effects = {"text": [], "vlm": []}
    print(f"\n{'parent':>8s} {'draw':>4s} {'tpl':>3s} {'parent fit':>10s} {'text child':>18s} {'vlm child':>18s} {'vlm - text':>10s}")
    for parent in parents:
        for draw in sorted({k[1] for k in children if k[0] == parent}):
            fit, label = {}, {}
            for arm in ("text", "vlm"):
                if (parent, draw, arm) not in children:
                    fit[arm] = None
                    continue
                child, written, tno = children[(parent, draw, arm)]
                eval_id = evals.get(child, "")
                value = fitness(results, eval_id) if written and eval_id else float("nan")
                if value is None and eval_id in failed:
                    value = float("nan")
                if value is None:
                    fit[arm], label[arm] = None, f"{child} pending"
                elif value != value:  # not written, or failed to train: the loop keeps the parent
                    fit[arm], label[arm] = pfit[parent], f"{child} =parent"
                    scored_as_parent[arm] += 1
                else:
                    fit[arm], label[arm] = value, f"{eval_id} {value:.0f}"
            if fit.get("text") is None or fit.get("vlm") is None or pfit[parent] is None:
                pending += 1
                print(f"{parent[-8:]:>8s} {draw:4d} {'':3s} {'':10s} {label.get('text', '-'):>18s} {label.get('vlm', '-'):>18s}    pending")
                continue
            same = evals.get(children[(parent, draw, 'text')][0]) == evals.get(children[(parent, draw, 'vlm')][0]) != ""
            diff = 0.0 if same else fit["vlm"] - fit["text"]
            pairs.append((parent, draw, diff))
            for arm in ("text", "vlm"):
                effects[arm].append(fit[arm] - pfit[parent])
            print(f"{parent[-8:]:>8s} {draw:4d} {children[(parent, draw, 'text')][2]:>3s} {pfit[parent]:10.0f} "
                  f"{label['text']:>18s} {label['vlm']:>18s} {diff:+10.0f}{'  (same gene)' if same else ''}")
    diffs = [d for _, _, d in pairs]
    print(f"\npairs scored: {len(diffs)}, pending: {pending}; scored as parent: {scored_as_parent}")
    if not diffs:
        return
    n = len(diffs)
    mean = sum(diffs) / n
    sd = (sum((d - mean) ** 2 for d in diffs) / (n - 1)) ** 0.5 if n > 1 else float("nan")
    p = signflip_one_sided(diffs)
    print(f"D = mean(vlm child - text child) = {mean:+.0f}  (sd {sd:.0f}, se {sd / n ** 0.5:.0f}, "
          f"vlm ahead in {sum(d > 0 for d in diffs)}/{n}, behind in {sum(d < 0 for d in diffs)}/{n}); "
          f"one-sided sign-flip p = {p:.4f}")
    for arm in ("text", "vlm"):
        e = effects[arm]
        print(f"  {arm:4s} child - parent: mean {sum(e) / len(e):+.0f}, above parent {sum(x > 0 for x in e)}/{len(e)}")
    print("\nper parent (mean over draws): " + "; ".join(
        f"{p[-6:]} {sum(d for q, _, d in pairs if q == p) / max(1, sum(1 for q, _, _ in pairs if q == p)):+.0f}"
        for p in parents if any(q == p for q, _, _ in pairs)))
    for label, keep in (("failing parents (below 1,500)", lambda q: pfit[q] < 1500),
                        ("healthy parents", lambda q: pfit[q] >= 1500)):
        sub = [d for q, _, d in pairs if keep(q)]
        if sub:
            m = sum(sub) / len(sub)
            sd_sub = (sum((d - m) ** 2 for d in sub) / (len(sub) - 1)) ** 0.5 if len(sub) > 1 else float("nan")
            print(f"  {label}: {len(sub)} pairs, mean vlm - text {m:+.0f} (se {sd_sub / len(sub) ** 0.5:.0f}), "
                  f"vlm ahead by more than 1,500 in {sum(d > 1500 for d in sub)}")
    rule = "GO" if (mean >= 250 and p <= 0.10 and not pending) else ("EXTEND or wait" if mean > 0 else "STOP")
    print(f"\ndecision rule (VLMLOOP.md): D >= +250 and p <= 0.10 -> {rule}")


if __name__ == "__main__":
    main()
