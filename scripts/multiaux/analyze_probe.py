#!/usr/bin/env python3
"""Report for the VLM perception probe (src/vlm_probe.py). EXPLORATORY: no gate.

Reads one or more probe jsonl files (one record per model x clip x condition x
question) and writes OUT_DIR/report.md and OUT_DIR/report.json with, per model
(model id + input format):

  per condition x question  n, accuracy, the majority-class baseline (the
      accuracy of always answering the most common true answer among these
      clips), chance (1/k options), and exact binomial tests of the correct
      count against the majority baseline (one-sided "greater" and two-sided);
  paired, per question      real vs shuffled and real vs blank on the clips
      answered in both conditions: McNemar exact test on per-clip correctness
      (b = right on real only, c = right on the other condition only);
  pooled by question kind   motion (alternation, speed: need the frames'
      order), event (fall) and static (flight, lean: answerable from single
      frames, so shuffling should not hurt them) separately: accuracy against
      the per-question majority baselines (exact Poisson-binomial test) and
      paired McNemar over (clip, question) pairs;
  answer distributions      which option each condition's answers chose, so a
      model that always gives one answer is visible.

Records with an ``error`` (no model reply) are left out and counted; a reply
without a parseable letter counts as wrong and is counted as unparsed. The
majority baseline is estimated from the same clips (in-sample), and every
p-value is unadjusted for the number of tests: read the numbers as
descriptive. Pattern expected if a model perceives motion: on motion
questions, real-clip accuracy above the majority baseline and above the
shuffled-clip accuracy.

Usage:
    python3 scripts/multiaux/analyze_probe.py probe/*.jsonl --out-dir probe/report

Standard library only (Python 3.8+).
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys

SCHEMA = "vlm-probe-v1"
QUESTION_ORDER = ("alternation", "speed", "flight", "fall", "lean")
KINDS = {"motion": ("alternation", "speed"), "event": ("fall",), "static": ("flight", "lean")}
CONDITION_ORDER = ("real", "shuffled", "blank")
ALPHA = 0.05


class ProbeInputError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Exact tests
# --------------------------------------------------------------------------- #
def binom_pmf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 1.0 if k == 0 else 0.0
    if p >= 1:
        return 1.0 if k == n else 0.0
    return math.exp(math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
                    + k * math.log(p) + (n - k) * math.log(1 - p))


def binom_sf(k: int, n: int, p: float) -> float:
    """P(X >= k), X ~ Binomial(n, p)."""
    return min(1.0, sum(binom_pmf(i, n, p) for i in range(max(k, 0), n + 1)))


def binom_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided p: total probability of outcomes no more likely than k."""
    ref = binom_pmf(k, n, p) * (1 + 1e-7)
    return min(1.0, sum(q for q in (binom_pmf(i, n, p) for i in range(n + 1)) if q <= ref))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def poisson_binomial_sf(k: int, ps) -> float:
    """P(X >= k) for X the number of successes of independent trials with success rates ps."""
    dist = [1.0]
    for p in ps:
        nxt = [0.0] * (len(dist) + 1)
        for i, q in enumerate(dist):
            nxt[i] += q * (1 - p)
            nxt[i + 1] += q * p
        dist = nxt
    return min(1.0, sum(dist[max(k, 0):]))


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def model_label(rec: dict) -> str:
    return f"{rec['model_id']} [{rec['input_format']}]"


def load_records(paths) -> list:
    records, seen = [], {}
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ProbeInputError(f"{path}:{n}: not JSON ({exc})") from exc
                if rec.get("schema") != SCHEMA:
                    raise ProbeInputError(f"{path}:{n}: schema {rec.get('schema')!r}, expected {SCHEMA}")
                key = (model_label(rec), rec["clip_id"], rec["condition"], rec["question"])
                if key in seen:
                    raise ProbeInputError(f"{path}:{n}: duplicate record {key} (also in {seen[key]})")
                seen[key] = f"{path}:{n}"
                records.append(rec)
    if not records:
        raise ProbeInputError("no records in " + ", ".join(paths))
    return records


def _ordered(values, order):
    return [v for v in order if v in values] + sorted(v for v in values if v not in order)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def question_stats(recs: list) -> dict | None:
    """One (model, condition, question) cell."""
    valid = [r for r in recs if r.get("error") is None]
    out = {"n": len(valid), "errors": len(recs) - len(valid)}
    if not valid:
        return dict(out, accuracy=None)
    n = len(valid)
    correct = sum(1 for r in valid if r["correct"])
    truth = collections.Counter(r["correct_key"] for r in valid)
    majority_key, majority_count = sorted(truth.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    majority = majority_count / n
    k = len(valid[0]["options"])
    answers = collections.Counter(r.get("parsed_key") or "unparsed" for r in valid)
    return dict(out, correct=correct, accuracy=correct / n, majority_key=majority_key,
                majority_accuracy=majority, chance=1.0 / k, n_options=k,
                p_greater_than_majority=binom_sf(correct, n, majority),
                p_two_sided_vs_majority=binom_two_sided(correct, n, majority),
                unparsed=answers.get("unparsed", 0),
                truth_distribution=dict(sorted(truth.items())),
                answer_distribution=dict(sorted(answers.items())),
                letter_distribution=dict(sorted(collections.Counter(
                    r.get("parsed_letter") or "-" for r in valid).items())))


def paired_stats(real: dict, other: dict) -> dict:
    """McNemar on the keys answered (no error) in both: dicts key -> record."""
    keys = sorted(set(real) & set(other))
    b = sum(1 for k in keys if real[k]["correct"] and not other[k]["correct"])
    c = sum(1 for k in keys if not real[k]["correct"] and other[k]["correct"])
    n = len(keys)
    real_acc = sum(1 for k in keys if real[k]["correct"]) / n if n else None
    other_acc = sum(1 for k in keys if other[k]["correct"]) / n if n else None
    return {"n_pairs": n, "real_accuracy": real_acc, "other_accuracy": other_acc,
            "difference": (real_acc - other_acc) if n else None, "b_real_only": b,
            "c_other_only": c, "p_mcnemar": mcnemar_exact(b, c)}


def analyze(records: list) -> dict:
    by_model = collections.defaultdict(list)
    for r in records:
        by_model[model_label(r)].append(r)
    models = {}
    n_tests = 0
    for label in sorted(by_model):
        recs = by_model[label]
        conditions = _ordered({r["condition"] for r in recs}, CONDITION_ORDER)
        questions = _ordered({r["question"] for r in recs}, QUESTION_ORDER)
        cell = collections.defaultdict(list)
        for r in recs:
            cell[(r["condition"], r["question"])].append(r)
        per_q = {}
        for cond in conditions:
            for q in questions:
                if cell[(cond, q)]:
                    per_q.setdefault(q, {})[cond] = question_stats(cell[(cond, q)])
                    n_tests += 1

        def valid_map(cond, qs):
            return {(r["clip_id"], r["question"]): r for q in qs for r in cell[(cond, q)]
                    if r.get("error") is None}

        paired = {}
        for q in questions:
            for other in ("shuffled", "blank"):
                if "real" in conditions and other in conditions:
                    paired.setdefault(q, {})[other] = paired_stats(valid_map("real", [q]),
                                                                    valid_map(other, [q]))
                    n_tests += 1
        kinds = {}
        for kind, qs in KINDS.items():
            qs = [q for q in qs if q in questions]
            if not qs:
                continue
            entry = {"questions": qs, "conditions": {}, "paired": {}}
            for cond in conditions:
                valid = [r for q in qs for r in cell[(cond, q)] if r.get("error") is None]
                if not valid:
                    continue
                rates = [per_q[r["question"]][cond]["majority_accuracy"] for r in valid]
                correct = sum(1 for r in valid if r["correct"])
                entry["conditions"][cond] = {
                    "n": len(valid), "correct": correct, "accuracy": correct / len(valid),
                    "majority_baseline": sum(rates) / len(rates),
                    "p_greater_than_baseline": poisson_binomial_sf(correct, rates)}
                n_tests += 1
            for other in ("shuffled", "blank"):
                if "real" in conditions and other in conditions:
                    entry["paired"][other] = paired_stats(valid_map("real", qs), valid_map(other, qs))
                    n_tests += 1
            kinds[kind] = entry
        motion = kinds.get("motion", {})
        real_m = motion.get("conditions", {}).get("real")
        shuf_m = motion.get("paired", {}).get("shuffled")
        pattern = None
        if real_m and shuf_m and shuf_m["n_pairs"]:
            pattern = bool(real_m["accuracy"] > real_m["majority_baseline"]
                           and real_m["p_greater_than_baseline"] < ALPHA
                           and shuf_m["difference"] > 0 and shuf_m["p_mcnemar"] < ALPHA)
        models[label] = {
            "model_id": recs[0]["model_id"], "input_format": recs[0]["input_format"],
            "backend": recs[0].get("backend"), "temperature": recs[0].get("temperature"),
            "clips": sorted({r["clip_id"] for r in recs}), "conditions": conditions,
            "questions": questions, "n_records": len(recs),
            "errors": sum(1 for r in recs if r.get("error") is not None),
            "unparsed": sum(1 for r in recs if r.get("error") is None and not r.get("parsed_letter")),
            "per_question": per_q, "paired": paired, "kinds": kinds,
            "motion_pattern_unadjusted": pattern,
        }
    return {"exploratory": True, "alpha_descriptive": ALPHA, "n_tests": n_tests, "models": models}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _f(x, digits=3) -> str:
    return "-" if x is None else f"{x:.{digits}f}"


def _p(x) -> str:
    if x is None:
        return "-"
    return f"{x:.2g}" if x < 0.001 else f"{x:.3f}"


def _dist(d: dict) -> str:
    return ", ".join(f"{k} {v}" for k, v in d.items()) if d else "-"


def render_markdown(report: dict, inputs) -> str:
    lines = [
        "# VLM perception probe: report (exploratory)", "",
        "**Exploratory. No decision or gate depends on these numbers.** All p-values are exact and "
        f"unadjusted ({report['n_tests']} tests in this report); the majority-class baseline is "
        "estimated from the same clips. Errors (no reply) are left out; unparsed replies count as wrong.",
        "",
        "Inputs: " + ", ".join(f"`{p}`" for p in inputs), "",
        "Reading: if a model perceives motion, on motion questions (alternation, speed) its "
        "real-clip accuracy should beat the majority baseline and drop on shuffled clips (same frames, "
        "wrong order, same 'in time order' label). Static questions (flight: both feet off the ground "
        "in some shown frame; lean) can be answered from single frames, so shuffling should not hurt "
        "them; blank frames should bring every question to the baseline.", ""]
    for label, m in report["models"].items():
        lines += [f"## {label}", "",
                  f"Backend {m['backend']}, temperature {m['temperature']}; {len(m['clips'])} clips, "
                  f"{m['n_records']} records, {m['errors']} errors, {m['unparsed']} unparsed replies.", ""]
        pat = m["motion_pattern_unadjusted"]
        if pat is not None:
            lines += ["Motion pattern (real above baseline AND above shuffled, each p < "
                      f"{report['alpha_descriptive']} unadjusted): **{'seen' if pat else 'not seen'}**.", ""]
        lines += ["### Pooled by question kind", "",
                  "| kind | condition | n | accuracy | majority baseline | p (acc > baseline) |",
                  "|---|---|---|---|---|---|"]
        for kind, k in m["kinds"].items():
            for cond, c in k["conditions"].items():
                lines.append(f"| {kind} | {cond} | {c['n']} | {_f(c['accuracy'])} | "
                             f"{_f(c['majority_baseline'])} | {_p(c['p_greater_than_baseline'])} |")
        lines += ["", "| kind | real vs | pairs | real acc | other acc | real - other | b (real only) | "
                      "c (other only) | McNemar p |", "|---|---|---|---|---|---|---|---|---|"]
        for kind, k in m["kinds"].items():
            for other, s in k["paired"].items():
                lines.append(f"| {kind} | {other} | {s['n_pairs']} | {_f(s['real_accuracy'])} | "
                             f"{_f(s['other_accuracy'])} | {_f(s['difference'])} | {s['b_real_only']} | "
                             f"{s['c_other_only']} | {_p(s['p_mcnemar'])} |")
        lines += ["", "### Per question", "",
                  "| question | condition | n | accuracy | majority (class) | chance | p (> majority) | "
                  "p two-sided | unparsed |", "|---|---|---|---|---|---|---|---|---|"]
        for q, conds in m["per_question"].items():
            for cond, s in conds.items():
                if s.get("accuracy") is None:
                    lines.append(f"| {q} | {cond} | 0 | - | - | - | - | - | - |")
                    continue
                lines.append(f"| {q} | {cond} | {s['n']} | {_f(s['accuracy'])} | "
                             f"{_f(s['majority_accuracy'])} ({s['majority_key']}) | {_f(s['chance'])} | "
                             f"{_p(s['p_greater_than_majority'])} | {_p(s['p_two_sided_vs_majority'])} | "
                             f"{s['unparsed']} |")
        lines += ["", "| question | real vs | pairs | real acc | other acc | b | c | McNemar p |",
                  "|---|---|---|---|---|---|---|---|"]
        for q, others in m["paired"].items():
            for other, s in others.items():
                lines.append(f"| {q} | {other} | {s['n_pairs']} | {_f(s['real_accuracy'])} | "
                             f"{_f(s['other_accuracy'])} | {s['b_real_only']} | {s['c_other_only']} | "
                             f"{_p(s['p_mcnemar'])} |")
        lines += ["", "### Answers given (parsed option) vs truth", "",
                  "| question | condition | truth | answers | letters |", "|---|---|---|---|---|"]
        for q, conds in m["per_question"].items():
            for cond, s in conds.items():
                if s.get("accuracy") is None:
                    continue
                lines.append(f"| {q} | {cond} | {_dist(s['truth_distribution'])} | "
                             f"{_dist(s['answer_distribution'])} | {_dist(s['letter_distribution'])} |")
        lines.append("")
    return "\n".join(lines)


def _write(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="probe jsonl files (vlm_probe.py --out)")
    p.add_argument("--out-dir", default=None, help="default: <first input's dir>/probe_report")
    args = p.parse_args(argv)
    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.inputs[0])), "probe_report")
    try:
        records = load_records(args.inputs)
    except (OSError, ProbeInputError, KeyError) as exc:
        print(f"[analyze_probe] ERROR: {exc}", file=sys.stderr)
        return 2
    report = analyze(records)
    report["inputs"] = [os.path.abspath(x) for x in args.inputs]
    os.makedirs(out_dir, exist_ok=True)
    _write(os.path.join(out_dir, "report.json"), json.dumps(report, indent=2) + "\n")
    _write(os.path.join(out_dir, "report.md"), render_markdown(report, args.inputs))
    for label, m in report["models"].items():
        motion = m["kinds"].get("motion", {}).get("conditions", {})
        summary = ", ".join(f"{c} {_f(v['accuracy'])} (baseline {_f(v['majority_baseline'])})"
                            for c, v in motion.items())
        print(f"[analyze_probe] {label}: motion accuracy {summary or '-'}")
    print(f"[analyze_probe] wrote {out_dir}/report.md and report.json (exploratory)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
