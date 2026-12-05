"""Setting moved back, per condition, paired with a baseline condition (same parent and draw). Exact McNemar.
Usage: compare_conditions.py FAULTS MODELS name=LIST:ANSWERS:ARM [name=...]   (first is the baseline)"""
import json, math, os, re, sys
sys.path.insert(0, "scripts")
from repair_replay_analyze import settings_from_code, answer_settings, back
faults = {}
for line in open(sys.argv[1]):
    g, _, _, fault, _, bv, fv = line.rstrip("\n").split("\t")
    faults[g] = (fault, json.loads(bv), json.loads(fv))
models = sys.argv[2]
conds = []
for spec in sys.argv[3:]:
    name, rest = spec.split("=", 1)
    lst, answers, arm = rest.split(":")
    res = {}
    for path in (l.strip() for l in open(lst) if l.strip()):
        r = json.load(open(path))
        if r["child"][2] != arm:
            continue
        a_path = os.path.join(answers, r["id"] + ".json")
        if not os.path.exists(a_path):
            continue
        a = json.load(open(a_path))
        parent = settings_from_code(open(os.path.join(models, "network_%s.py" % r["parent"])).read())
        got = answer_settings(a.get("generated_text"))
        fault, bv, fv = faults[r["parent"]]
        ok = got is not None and all(back({**parent, **got}.get(k), bv[k], fv[k]) for k in bv)
        m = re.match(r"rc[NSCV](\d+)d(\d+)", r["child"])
        res[(r["parent"], int(m.group(2)))] = (ok, a.get("error"))
    conds.append((name, res))
base_name, base = conds[0]
for name, res in conds:
    n_err = sum(1 for ok, e in res.values() if e)
    line = f"{name:28s} {sum(ok for ok, _ in res.values()):3d}/{len(res):<3d} moved back" + (f" ({n_err} errors)" if n_err else "")
    if name != base_name:
        keys = [k for k in res if k in base]
        a = sum(1 for k in keys if res[k][0] and not base[k][0]); b = sum(1 for k in keys if base[k][0] and not res[k][0])
        p = min(1.0, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0
        line += f" | vs {base_name}: only this {a}, only baseline {b}, McNemar p = {p:.4f}"
    print(line)
