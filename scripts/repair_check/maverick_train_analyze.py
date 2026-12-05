"""Trained scores of Maverick's repair children, with vs without evidence (paired within broken parent)."""
import csv, itertools, math, os, statistics as st, sys
O, results, parents_tsv = sys.argv[1], sys.argv[2], sys.argv[3]
FAILED = -999998.0

def score(gene):
    try:
        with open(os.path.join(results, gene + "_results.csv")) as f:
            v = float(next(csv.DictReader(f))["mean_reward"])
    except (OSError, StopIteration, KeyError, ValueError):
        return None
    return v if v > FAILED else "failed"

parents = {l.split("\t")[0]: (l.split("\t")[1], float(l.split("\t")[2])) for l in open(parents_tsv)}
rows = [l.rstrip("\n").split("\t") for l in open(os.path.join(O, "children.tsv"))]
res, pending = {}, 0
for gene, arm, parent, draw, train, kind in rows:
    s = parents[parent][1] if kind == "parent" else score(train)
    if s is None:
        pending += 1; continue
    if s == "failed":
        s = parents[parent][1]          # failed to train: counted as not repaired, at the parent's score
    res[(arm, parent, int(draw))] = s
print(f"{len(res)} of {len(rows)} children scored, {pending} still training")
for arm, name in (("N", "no evidence"), ("V", "score + plot + frames")):
    v = [s for (a, _, _), s in res.items() if a == arm]
    if v:
        print(f"{arm} {name:22s}: {len(v)} children, walking (>=3000) {sum(x >= 3000 for x in v)}, mean {st.mean(v):.0f}")
keys = sorted({(p, d) for (_, p, d) in res})
pairs = [(res[("V", p, d)], res[("N", p, d)]) for p, d in keys if ("V", p, d) in res and ("N", p, d) in res]
if pairs:
    a = sum(1 for v, n in pairs if v >= 3000 and n < 3000); b = sum(1 for v, n in pairs if n >= 3000 and v < 3000)
    mp = min(1.0, 2 * sum(math.comb(a + b, i) for i in range(min(a, b) + 1)) / 2 ** (a + b)) if a + b else 1.0
    print(f"pairs {len(pairs)}: walking V {sum(v >= 3000 for v, _ in pairs)} vs N {sum(n >= 3000 for _, n in pairs)} (McNemar p = {mp:.4f})")
bypar = {}
for (arm, p, d), s in res.items():
    bypar.setdefault(p, {}).setdefault(arm, []).append(s)
diffs = [st.mean(v["V"]) - st.mean(v["N"]) for p, v in bypar.items() if "V" in v and "N" in v
         and len(v["V"]) == len(v["N"])]
if len(diffs) >= 3:
    m, sd = st.mean(diffs), st.stdev(diffs); n = len(diffs); t = m / (sd / math.sqrt(n)) if sd else float("inf")
    sums = [abs(sum(s * x for s, x in zip(sg, diffs))) for sg in itertools.product((1, -1), repeat=n)]
    pf = sum(x >= abs(sum(diffs)) - 1e-9 for x in sums) / len(sums)
    print(f"broken parent as unit (n={n}): V - N mean {m:+.0f}, t({n-1}) = {t:.2f}, sign-flip p = {pf:.4f}, parents won {sum(x > 0 for x in diffs)} lost {sum(x < 0 for x in diffs)}")
for p, v in sorted(bypar.items()):
    print(f"  {p} {parents[p][0]:16s} parent {parents[p][1]:5.0f} | N {[round(x) for x in v.get('N', [])]} | V {[round(x) for x in v.get('V', [])]}")
