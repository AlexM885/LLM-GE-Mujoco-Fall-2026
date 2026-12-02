#!/usr/bin/env python3
"""Score a replay of the repair-test prompts through another model (cheap check, no training).

    python3 scripts/repair_replay_analyze.py --requests LIST --answers DIR --faults FAULTS.TSV \
        [--models sota/XQC/llmge/models]

LIST and DIR as given to scripts/vlm_spool_server.py --replay; FAULTS.TSV is the repair test's
fault table (gene id, base letter, base gene, fault, keys, base values, fault values; written by
make_faults.py). Each request is one mutation of a fault-injected parent; its child id tells the
arm: rc<N|S|C|V><parent index>d<draw>, N = no evidence, S = score line, C = score + curves as
numbers, V = score + plot + frames. For every answer: does the returned code move the faulty
setting back toward the base gene's value (booleans: equal to the base; layer lists: total units
nearer the base's than the fault's on a log scale; numbers: nearer the base's value on a log scale;
a two-key fault counts when both are back)? Prints the share per arm and paired exact McNemar
tests within parent and draw. Standard library only.
"""
import argparse
import ast
import json
import math
import os
import re

FUNCTIONS = ("get_architecture_kwargs", "get_xqc_kwargs")


def settings_from_code(code):
    out = {}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in FUNCTIONS and node.body:
            value = getattr(node.body[-1], "value", None)
            try:
                if isinstance(value, ast.Call):
                    out.update({kw.arg: ast.literal_eval(kw.value) for kw in value.keywords})
                elif value is not None:
                    out.update(ast.literal_eval(value))
            except (ValueError, SyntaxError):
                return None
    return out


def answer_settings(text):
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text or "", re.S)
    return settings_from_code(m.group(1)) if m else None


def back(child, base, fault):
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
    a = sum(1 for x, y in pairs if x and not y)
    b = sum(1 for x, y in pairs if y and not x)
    n = a + b
    if not n:
        return a, b, 1.0
    return a, b, min(1.0, 2 * sum(math.comb(n, i) for i in range(min(a, b) + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--requests", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--faults", required=True)
    ap.add_argument("--models", default="sota/XQC/llmge/models")
    args = ap.parse_args()

    faults = {}
    for line in open(args.faults):
        gene, letter, base, fault, keys, base_values, fault_values = line.rstrip("\n").split("\t")
        faults[gene] = (fault, json.loads(base_values), json.loads(fault_values))
    rows, model = [], None
    for path in (l.strip() for l in open(args.requests) if l.strip()):
        request = json.load(open(path))
        answer_path = os.path.join(args.answers, f"{request['id']}.json")
        if not os.path.exists(answer_path):
            continue
        answer = json.load(open(answer_path))
        model = answer.get("model", model)
        child = request["child"]
        m = re.match(r"rc([NSCV])(\d+)d(\d+)", child)
        parent = request["parent"]
        fault, base_values, fault_values = faults[parent]
        with open(os.path.join(args.models, f"network_{parent}.py")) as f:
            parent_settings = settings_from_code(f.read())
        got = answer_settings(answer.get("generated_text"))
        valid = got is not None and any(k in got for k in parent_settings)
        merged = {**parent_settings, **(got or {})}
        moved = valid and all(back(merged.get(k), base_values[k], fault_values[k]) for k in base_values)
        changed = sorted(k for k in parent_settings if merged.get(k) != parent_settings[k]) if valid else []
        reason = re.search(r"#\s*reason:\s*(.*)", answer.get("generated_text") or "")
        rows.append({"arm": m.group(1), "parent": parent, "draw": int(m.group(3)), "fault": fault, "valid": valid,
                     "back": moved, "changed": changed, "images": answer.get("n_images", 0),
                     "reason": reason.group(1)[:200] if reason else "", "error": answer.get("error")})
    print(f"model: {model}; {len(rows)} answers")
    arms = [a for a in "NSCV" if any(r["arm"] == a for r in rows)]
    names = {"N": "no evidence", "S": "score line", "C": "score + curves as numbers", "V": "score + plot + frames"}
    print(f"\n{'arm':4s} {'evidence':28s} {'answers':>7s} {'valid':>5s} {'setting moved back':>19s}")
    for arm in arms:
        rs = [r for r in rows if r["arm"] == arm]
        print(f"{arm:4s} {names[arm]:28s} {len(rs):7d} {sum(r['valid'] for r in rs):5d} "
              f"{sum(r['back'] for r in rs):10d} of {len(rs)}")
    index = {(r["arm"], r["parent"], r["draw"]): r for r in rows}
    keys = sorted({(r["parent"], r["draw"]) for r in rows})
    print("\npaired within parent and draw (exact McNemar):")
    for a, b in (("V", "N"), ("C", "N"), ("S", "N"), ("V", "C"), ("V", "S"), ("C", "S")):
        if a in arms and b in arms:
            pairs = [(index[(a, p, d)]["back"], index[(b, p, d)]["back"]) for p, d in keys
                     if (a, p, d) in index and (b, p, d) in index]
            x, y, pv = mcnemar(pairs)
            print(f"  {a} vs {b}: {sum(u for u, _ in pairs)}/{len(pairs)} vs {sum(v for _, v in pairs)}/{len(pairs)} "
                  f"(only {a} {x}, only {b} {y}), p = {pv:.4f}")
    print("\nper fault (moved back, of draws):")
    for fault in sorted({r["fault"] for r in rows}):
        print(f"  {fault:18s} " + "  ".join(
            f"{arm} {sum(r['back'] for r in rows if r['fault'] == fault and r['arm'] == arm)}/"
            f"{sum(1 for r in rows if r['fault'] == fault and r['arm'] == arm)}" for arm in arms))
    print("\nsample reasons (V):")
    for r in [r for r in rows if r["arm"] == "V"][:6]:
        print(f"  {r['fault']:16s} {'BACK' if r['back'] else 'no  '} {r['reason']}")


if __name__ == "__main__":
    main()
