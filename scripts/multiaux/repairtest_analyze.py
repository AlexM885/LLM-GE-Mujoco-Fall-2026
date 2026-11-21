#!/usr/bin/env python3
"""Read-out of the repair test (scripts/multiaux/VLMLOOP.md, "Repair test").

    python3 scripts/multiaux/repairtest_analyze.py TEST_DIR [--models DIR] [--results DIR] [--final]
        [--train-draws 2] [--csv FILE]

TEST_DIR is $MULTIAUX_ROOT/vlmloop/<test> (faults.tsv, parents.tsv,
children.tsv, evals.tsv). Prints

1. every fault-injected parent with its score (which faults break training);
2. the edit outcome per arm: the child moves the faulty setting back
   (booleans: the base's value; layer lists: total units nearer the base's
   than the fault's on a log scale; numbers: nearer the base's value on a log
   scale; a fault of two keys counts when both are back);
3. the score outcome per arm for the trained children: at least 3,000, and
   child minus parent. Only the draws that the protocol trains count (draw
   number below --train-draws): a later draw has a score only when its
   settings happen to equal a trained gene's, which is not a fair sample.
   Without --final a child with no result yet is left out; with --final it
   counts as not repaired, at its parent's score;
4. the same per fault;
5. contrasts between arms, paired within parent and draw: exact McNemar for
   the two yes/no outcomes, sign-flip permutation for the score difference.

Standard library only.
"""
import argparse
import ast
import csv
import itertools
import json
import math
import os
import random
import statistics

FUNCTIONS = ("get_architecture_kwargs", "get_xqc_kwargs")
WORKING = 3000.0
FAILED = -999998.0
CONTRASTS = (("V", "N"), ("C", "N"), ("S", "N"), ("V", "C"), ("V", "S"), ("C", "S"))


def settings(path):
    out = {}
    with open(path) as f:
        tree = ast.parse(f.read())
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS:
            value = node.body[-1].value
            if isinstance(value, ast.Call):
                out.update({kw.arg: ast.literal_eval(kw.value) for kw in value.keywords})
            else:
                out.update(ast.literal_eval(value))
    return out


def score(results, gene):
    try:
        with open(os.path.join(results, f"{gene}_results.csv"), newline="") as f:
            value = float(next(csv.DictReader(f))["mean_reward"])
    except (OSError, StopIteration, KeyError, ValueError):
        return None
    return value if value > FAILED else None


def back(child, base, fault):
    """Is the child's value of one faulty key back on the base's side?"""
    if isinstance(base, bool) or isinstance(fault, bool):
        return child == base
    if isinstance(base, (list, tuple)):
        if not isinstance(child, (list, tuple)) or not child:
            return False
        child, base, fault = sum(child), sum(base), sum(fault)
    try:
        child, base, fault = float(child), float(base), float(fault)
    except (TypeError, ValueError):
        return False
    if min(child, base, fault) <= 0:
        return abs(child - base) < abs(child - fault)
    return abs(math.log(child / base)) < abs(math.log(child / fault))


def mcnemar(pairs):
    """(a only, b only, exact two-sided p) over pairs of booleans (a, b)."""
    only_a = sum(1 for a, b in pairs if a and not b)
    only_b = sum(1 for a, b in pairs if b and not a)
    n = only_a + only_b
    if n == 0:
        return only_a, only_b, 1.0
    k = min(only_a, only_b)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return only_a, only_b, p


def signflip(diffs, draws=100000, seed=20261120):
    """Two-sided sign-flip permutation p of the mean of paired differences."""
    diffs = [d for d in diffs if d is not None]
    if not diffs:
        return None
    observed = abs(sum(diffs))
    if len(diffs) <= 16:
        sums = [abs(sum(s * d for s, d in zip(signs, diffs))) for signs in itertools.product((1, -1), repeat=len(diffs))]
    else:
        rng = random.Random(seed)
        sums = [abs(sum(d if rng.random() < 0.5 else -d for d in diffs)) for _ in range(draws)]
    return sum(s >= observed - 1e-9 for s in sums) / len(sums)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("test")
    ap.add_argument("--models", default="sota/XQC/llmge/models")
    ap.add_argument("--results", default="sota/XQC/llmge/results")
    ap.add_argument("--final", action="store_true", help="every job has ended: a missing result is a failure")
    ap.add_argument("--train-draws", type=int, default=2, help="draws 0..N-1 are the trained ones (TRAIN_DRAWS)")
    ap.add_argument("--csv", help="also write one row per mutation to this file")
    args = ap.parse_args()

    faults = {}
    for line in open(os.path.join(args.test, "faults.tsv")):
        gene, letter, base, fault, keys, base_values, fault_values = line.rstrip("\n").split("\t")
        faults[gene] = {"letter": letter, "base": base, "fault": fault,
                        "base_values": json.loads(base_values), "fault_values": json.loads(fault_values)}
    print("1. fault-injected parents (score: mean final return, 10 seeds x 100k steps)")
    by_fault = {}
    for gene, f in faults.items():
        by_fault.setdefault(f["fault"], {})[f["letter"]] = score(args.results, gene)
    letters = sorted({f["letter"] for f in faults.values()})
    bases = {f["letter"]: f["base"] for f in faults.values()}
    print(f"   {'fault':18s} " + " ".join(f"{'base ' + l:>9s}" for l in letters))
    print(f"   {'(base gene itself)':18s} " + " ".join(
        f"{score(args.results, bases[l]):9.0f}" if score(args.results, bases[l]) is not None else f"{'-':>9s}"
        for l in letters))
    for fault, per in by_fault.items():
        print(f"   {fault:18s} " + " ".join(f"{per[l]:9.0f}" if per.get(l) is not None else f"{'-':>9s}" for l in letters))

    parents_file = os.path.join(args.test, "parents.tsv")
    if not os.path.isfile(parents_file):
        print("\nno parents.tsv yet: the test has not started")
        return
    parents = {}
    for line in open(parents_file):
        gene, fault, value = line.rstrip("\n").split("\t")
        parents[gene] = float(value)
    evals = {}
    if os.path.isfile(os.path.join(args.test, "evals.tsv")):
        for line in open(os.path.join(args.test, "evals.tsv")):
            child, _, eval_id = line.rstrip("\n").partition("\t")
            evals[child] = eval_id
    children = []
    for line in open(os.path.join(args.test, "children.tsv")):
        arm, parent, draw, tno, child, written, focus = line.rstrip("\n").split("\t")
        row = {"arm": arm, "parent": parent, "draw": int(draw), "child": child, "focus": focus,
               "written": written == "1", "back": None, "score": None, "trained": False}
        if row["written"]:
            f = faults[parent]
            got = settings(os.path.join(args.models, f"network_{child}.py"))
            row["back"] = all(back(got.get(k), f["base_values"][k], f["fault_values"][k]) for k in f["base_values"])
            eval_id = evals.get(child, "")
            row["eval_id"], row["settings"] = eval_id, got
            if eval_id and int(draw) >= args.train_draws:
                # scored only because its settings equal a trained gene's: kept for the CSV, not counted
                row["extra_score"] = score(args.results, eval_id)
            elif eval_id:
                row["trained"] = True
                value = score(args.results, eval_id)
                if value is None and args.final:
                    value, row["failed"] = parents[parent], True
                row["score"] = value
        children.append(row)
    arms = sorted({r["arm"] for r in children}, key="NSCPFV".index)
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["child", "arm", "parent", "fault", "base", "parent_score", "draw", "focus", "valid",
                        "setting_back", "trained_gene", "score", "counted", "settings"])
            for r in children:
                f_ = faults[r["parent"]]
                value = r["score"] if r["trained"] else r.get("extra_score")
                w.writerow([r["child"], r["arm"], r["parent"], f_["fault"], f_["letter"], f"{parents[r['parent']]:.1f}",
                            r["draw"], r["focus"], int(r["written"]), "" if r["back"] is None else int(r["back"]),
                            r.get("eval_id", ""), "" if value is None else f"{value:.1f}", int(r["trained"]),
                            json.dumps(r.get("settings", {}), sort_keys=True)])
    print(f"\n{len(parents)} broken parents, {len(children)} mutations, arms {' '.join(arms)}")

    print("\n2. edit outcome: the child moves the faulty setting back")
    for arm in arms:
        rows = [r for r in children if r["arm"] == arm]
        ok = [r for r in rows if r["written"]]
        print(f"   {arm}: {sum(r['back'] for r in ok):3d} of {len(ok):3d} "
              f"({100 * sum(r['back'] for r in ok) / max(1, len(ok)):.0f}%); no valid child: {len(rows) - len(ok)}")

    print(f"\n3. score outcome of the trained children (working = at least {WORKING:,.0f})")
    for arm in arms:
        rows = [r for r in children if r["arm"] == arm and r["trained"]]
        have = [r for r in rows if r["score"] is not None]
        if not rows:
            continue
        gains = [r["score"] - parents[r["parent"]] for r in have]
        print(f"   {arm}: trained {len(rows):3d}, scored {len(have):3d}, working {sum(r['score'] >= WORKING for r in have):3d}"
              + (f", mean child {statistics.mean(r['score'] for r in have):6.0f}, mean child - parent "
                 f"{statistics.mean(gains):+6.0f}" if have else "")
              + (f", failed to train {sum(1 for r in have if r.get('failed'))}" if args.final else ""))

    print("\n4. per broken parent: setting moved back (of draws) | scores of the trained children")
    for parent in parents:
        f = faults[parent]
        print(f"   {parent} {f['fault']} on base {f['letter']} (parent {parents[parent]:.0f})")
        for arm in arms:
            rows = sorted((r for r in children if r["arm"] == arm and r["parent"] == parent), key=lambda r: r["draw"])
            ok = [r for r in rows if r["written"]]
            scores = ["-" if r["score"] is None else f"{r['score']:.0f}" for r in rows if r["trained"]]
            print(f"      {arm}: {sum(r['back'] for r in ok)} of {len(ok)} | {' '.join(scores) or '-'}")

    print("\n5. contrasts, paired within parent and draw")
    index = {(r["arm"], r["parent"], r["draw"]): r for r in children}
    keys = sorted({(r["parent"], r["draw"]) for r in children})
    for a, b in CONTRASTS:
        if a not in arms or b not in arms:
            continue
        pairs = [(index.get((a, p, d)), index.get((b, p, d))) for p, d in keys]
        edit = [(x["back"], y["back"]) for x, y in pairs if x and y and x["written"] and y["written"]]
        only_a, only_b, p_edit = mcnemar(edit)
        line = (f"   {a} vs {b}: setting back {sum(x for x, _ in edit)}/{len(edit)} vs {sum(y for _, y in edit)}/{len(edit)} "
                f"(only {a} {only_a}, only {b} {only_b}, McNemar p = {p_edit:.4f})")
        scored = [(x["score"], y["score"]) for x, y in pairs
                  if x and y and x["score"] is not None and y["score"] is not None]
        if scored:
            wa, wb, p_work = mcnemar([(x >= WORKING, y >= WORKING) for x, y in scored])
            diffs = [x - y for x, y in scored]
            line += (f"; working {sum(x >= WORKING for x, _ in scored)}/{len(scored)} vs "
                     f"{sum(y >= WORKING for _, y in scored)}/{len(scored)} (McNemar p = {p_work:.4f}); "
                     f"score difference {statistics.mean(diffs):+.0f} (sign-flip p = {signflip(diffs):.4f}, {len(scored)} pairs)")
        print(line)


if __name__ == "__main__":
    main()
