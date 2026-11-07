#!/usr/bin/env python3
"""Stage 2 analysis: paired comparison of training arms against the control.

    python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/stage2b --control control

Layout read (train_arm.sbatch): STAGE_ROOT/<arm>/seed<OUTER>/{eval.csv, run.env,
DONE, aux_audit.json, probe.json, library.json}. eval.csv's seed column is the
agent seed (OUTER + inner index), so one (outer seed, seed) key names the same
agent seed in every arm: arms are paired on it (common random numbers).

Per arm vs the control, over the pairs that are complete (both runs have every
eval step of the design grid):
  AUC     normalized area under the eval-return curve: trapezoid over the grid's
          env steps divided by the step span, i.e. the mean return over training
          (the pre-registered primary endpoint)
  final   return at the last grid step
For each the paired differences d (arm - control) give: mean, 95% bootstrap CI
of the mean (10,000 resamples, fixed RNG), Cohen's dz = mean(d) / sd(d), a
two-sided sign-flip permutation p (exact up to 22 pairs, else 200,000 random
flips), and wins/N. Per-step mean differences are reported too. Arm-vs-arm
comparisons (visual vs text, ...) use the same pairing.

Nothing is dropped silently: missing outer seeds, runs without eval.csv or not
DONE, and pairs missing eval steps are listed per arm, and statistics use only
complete pairs (n is always printed).

Also: shaping scale per arm from aux_audit.json (sum_k |w_k F_k| per step over
|base reward per step|; a control with an aux_audit.json is flagged, it was
shaped), and the mechanism check from probe.json (probe_components.py): each
library component's mean on the unshaped rollouts, arm vs control, paired by seed.

Writes report.md and report.json to --out-dir (default: the stage root), and
learning_curves.png when matplotlib is importable. Pre-registered decisions
(README.md) are evaluated when their arms exist. numpy only (XQC venv).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import sys
import time

import numpy as np

SEED_DIR_RE = re.compile(r"^seed(\d+)$")
N_BOOT = 10_000
EXACT_MAX_N = 22
N_SIGNFLIP_MC = 200_000
ALPHA = 0.05
RNG_SEED = 20251107
DEFAULT_COMPARISONS = (
    ["visual:text", "visual:blank", "visual:shuffled", "visual:hand"]
    + [f"{a}:{b}" for a in ("visual", "blank", "shuffled", "text", "hand") for b in ("dummy", "velocity")]
)


# --------------------------------------------------------------------------- #
# Reading runs
# --------------------------------------------------------------------------- #
def read_run_env(path: str) -> dict:
    """KEY=value lines written with printf %q (train_arm.sbatch)."""
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, raw = line.partition("=")
            try:
                parts = shlex.split(raw)
            except ValueError:
                parts = [raw]
            out[key] = parts[0] if parts else ""
    return out


def read_eval(path: str) -> tuple:
    """{seed: {env_step: return}} and warnings (duplicate rows keep the last)."""
    curves, warnings = {}, []
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            seed, step, ret = int(row["seed"]), int(row["env_step"]), float(row["return"])
            if step in curves.setdefault(seed, {}):
                warnings.append(f"duplicate eval row seed {seed} step {step}")
            curves[seed][step] = ret
    return curves, warnings


def _load_json(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path: str):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def discover(stage_root: str) -> dict:
    """{arm: {outer_seed: run}} for every STAGE_ROOT/<arm>/seed<N>/ directory."""
    arms = {}
    for arm in sorted(os.listdir(stage_root)):
        arm_dir = os.path.join(stage_root, arm)
        if not os.path.isdir(arm_dir):
            continue
        for name in sorted(os.listdir(arm_dir)):
            m = SEED_DIR_RE.match(name)
            run_dir = os.path.join(arm_dir, name)
            if not m or not os.path.isdir(run_dir):
                continue
            outer = int(m.group(1))
            run = {"dir": run_dir, "outer": outer, "problems": [], "warnings": [],
                   "done": os.path.isfile(os.path.join(run_dir, "DONE")),
                   "run_env": read_run_env(os.path.join(run_dir, "run.env")),
                   "audit": _load_json(os.path.join(run_dir, "aux_audit.json")),
                   "probe": _load_json(os.path.join(run_dir, "probe.json")),
                   "library_sha": _sha256(os.path.join(run_dir, "library.json")),
                   "eval": {}}
            eval_path = os.path.join(run_dir, "eval.csv")
            if os.path.isfile(eval_path):
                run["eval"], run["warnings"] = read_eval(eval_path)
            else:
                run["problems"].append("no eval.csv")
            if not run["done"]:
                run["problems"].append("not DONE")
            arms.setdefault(arm, {})[outer] = run
    return arms


def expected_grid(run_env: dict):
    """train_xqc.py evaluates at step 1, every eval_interval, and at max_steps."""
    try:
        max_steps, interval = int(run_env["MAX_STEPS"]), int(run_env["EVAL_INTERVAL"])
    except (KeyError, ValueError):
        return None
    return {1, max_steps} | set(range(interval, max_steps + 1, interval))


def design(arms: dict) -> dict:
    """The design every run should match: outer seeds, seed labels and eval grid."""
    outers = sorted({o for runs in arms.values() for o in runs})
    keys, grid, settings, notes = set(), set(), {}, []
    for arm, runs in arms.items():
        for outer, run in runs.items():
            env = run["run_env"]
            keys |= {(outer, s) for s in run["eval"]}
            try:
                n = int(env["NUM_SEEDS"])
                keys |= {(outer, outer + i) for i in range(n)}
            except (KeyError, ValueError):
                pass
            g = expected_grid(env)
            if g:
                grid |= g
            for k in ("MAX_STEPS", "EVAL_INTERVAL", "NUM_SEEDS", "ENV_ID", "EVAL_EPISODES"):
                if k in env:
                    settings.setdefault(k, set()).add(env[k])
            for curve in run["eval"].values():
                grid |= set(curve)
    for k, values in settings.items():
        if len(values) > 1:
            notes.append(f"runs disagree on {k}: {sorted(values)}")
    # Every outer seed has the full set of inner seeds in the design.
    inner = sorted({s - o for o, s in keys})
    keys |= {(o, o + i) for o in outers for i in inner}
    return {"outer_seeds": outers, "keys": sorted(keys), "grid": sorted(grid), "notes": notes,
            "settings": {k: sorted(v) for k, v in settings.items()}}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def normalized_auc(curve: dict, steps) -> float:
    xs = np.asarray(steps, dtype=float)
    ys = np.asarray([curve[s] for s in steps], dtype=float)
    if len(xs) < 2:
        return float(ys[0])
    area = float(np.sum((xs[1:] - xs[:-1]) * (ys[1:] + ys[:-1]) / 2.0))
    return area / float(xs[-1] - xs[0])


def signflip_p(d: np.ndarray, seed: int = RNG_SEED) -> tuple:
    """Two-sided sign-flip permutation p of mean(d) = 0. Exact for small n."""
    n = len(d)
    observed = abs(d.sum())
    tol = 1e-9 * max(1.0, float(np.abs(d).sum()))
    if n <= EXACT_MAX_N:
        sums = np.zeros(1)
        for x in d:
            sums = np.concatenate([sums + x, sums - x])
        return float(np.mean(np.abs(sums) >= observed - tol)), "exact"
    rng = np.random.default_rng(seed)
    hits = 0
    for start in range(0, N_SIGNFLIP_MC, 20_000):
        m = min(20_000, N_SIGNFLIP_MC - start)
        signs = rng.choice((-1.0, 1.0), size=(m, n))
        hits += int(np.sum(np.abs(signs @ d) >= observed - tol))
    return (hits + 1) / (N_SIGNFLIP_MC + 1), f"monte-carlo ({N_SIGNFLIP_MC})"


def paired_stats(diffs, seed: int = RNG_SEED) -> dict:
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    out = {"n": n, "mean": None, "sd": None, "dz": None, "ci95": None, "p": None, "p_method": None,
           "wins": int(np.sum(d > 0)), "losses": int(np.sum(d < 0)), "ties": int(np.sum(d == 0))}
    if n == 0:
        return out
    out["mean"] = float(d.mean())
    if n >= 2:
        sd = float(d.std(ddof=1))
        out["sd"] = sd
        # Identical diffs (sd at rounding level) have no meaningful standardized size.
        out["dz"] = out["mean"] / sd if sd > 1e-9 * max(1.0, abs(out["mean"])) else None
        rng = np.random.default_rng(seed)
        boot = d[rng.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
        out["ci95"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
    out["p"], out["p_method"] = signflip_p(d, seed)
    return out


def holm(pvalues: dict) -> dict:
    """Holm-Bonferroni adjusted p-values for one family {name: p or None}."""
    items = sorted(((p, k) for k, p in pvalues.items() if p is not None))
    m = len(items)
    out, running = {k: None for k in pvalues}, 0.0
    for i, (p, k) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# --------------------------------------------------------------------------- #
# Comparisons
# --------------------------------------------------------------------------- #
def _compress_steps(steps) -> str:
    steps = sorted(steps)
    if len(steps) <= 4:
        return ",".join(map(str, steps))
    return f"{len(steps)} steps ({steps[0]}..{steps[-1]})"


def compare(runs_a: dict, runs_b: dict, des: dict, name_a: str, name_b: str) -> dict:
    grid = des["grid"]
    final = grid[-1] if grid else None
    auc_d, final_d, by_outer, incomplete, per_key = [], [], {}, [], []
    step_diffs = {s: [] for s in grid}
    for outer, seed in des["keys"]:
        ca = runs_a.get(outer, {}).get("eval", {}).get(seed) if outer in runs_a else None
        cb = runs_b.get(outer, {}).get("eval", {}).get(seed) if outer in runs_b else None
        for s in grid:
            if ca is not None and cb is not None and s in ca and s in cb:
                step_diffs[s].append(ca[s] - cb[s])
        miss_a = [s for s in grid if ca is None or s not in ca]
        miss_b = [s for s in grid if cb is None or s not in cb]
        if miss_a or miss_b:
            what = []
            if ca is None:
                what.append(f"{name_a}: no run/seed")
            elif miss_a:
                what.append(f"{name_a} missing {_compress_steps(miss_a)}")
            if cb is None:
                what.append(f"{name_b}: no run/seed")
            elif miss_b:
                what.append(f"{name_b} missing {_compress_steps(miss_b)}")
            incomplete.append({"outer": outer, "seed": seed, "what": "; ".join(what)})
            continue
        a_auc, b_auc = normalized_auc(ca, grid), normalized_auc(cb, grid)
        auc_d.append(a_auc - b_auc)
        final_d.append(ca[final] - cb[final])
        by_outer.setdefault(outer, []).append(a_auc - b_auc)
        per_key.append({"outer": outer, "seed": seed, "auc_a": a_auc, "auc_b": b_auc,
                        "final_a": ca[final], "final_b": cb[final]})
    return {
        "a": name_a, "b": name_b, "pairs_expected": len(des["keys"]), "pairs_complete": len(auc_d),
        "incomplete": incomplete,
        "auc": paired_stats(auc_d), "final": paired_stats(final_d), "final_step": final,
        "mean_auc_a": float(np.mean([k["auc_a"] for k in per_key])) if per_key else None,
        "mean_auc_b": float(np.mean([k["auc_b"] for k in per_key])) if per_key else None,
        "mean_final_a": float(np.mean([k["final_a"] for k in per_key])) if per_key else None,
        "mean_final_b": float(np.mean([k["final_b"] for k in per_key])) if per_key else None,
        "by_outer_seed": {str(o): {"n": len(v), "auc_mean_diff": float(np.mean(v)),
                                   "wins": int(np.sum(np.asarray(v) > 0))} for o, v in sorted(by_outer.items())},
        "per_step": [{"env_step": s, "n": len(v), "mean_diff": float(np.mean(v)) if v else None}
                     for s, v in step_diffs.items()],
        "pairs": per_key,
    }


def shaping_scale(runs: dict, is_control: bool) -> dict:
    ratios, weight_totals, signed, problems, steps = [], [], [], [], set()
    for outer, run in sorted(runs.items()):
        audit = run["audit"]
        if audit is None:
            if not is_control and run["run_env"].get("LIBRARY"):
                problems.append(f"seed{outer}: no aux_audit.json")
            continue
        if is_control or not run["run_env"].get("LIBRARY"):
            problems.append(f"seed{outer}: has aux_audit.json but trained WITHOUT a library: shaping leaked in")
        steps.add(audit.get("env_step"))
        for entry in audit.get("seeds", []):
            comps = entry.get("components", {})
            abs_sum = sum(c.get("abs_shaping_per_step", 0.0) for c in comps.values())
            base = abs(entry.get("base_reward_per_step", 0.0))
            ratios.append(abs_sum / base if base > 0 else float("inf"))
            weight_totals.append(sum(c.get("weight", 0.0) for c in comps.values()))
            signed.append(sum(c.get("shaping_per_step", 0.0) for c in comps.values()))
    finite = [r for r in ratios if math.isfinite(r)]
    return {"seeds": len(ratios), "ratio_mean": float(np.mean(finite)) if finite else None,
            "ratio_min": min(finite) if finite else None, "ratio_max": max(finite) if finite else None,
            "infinite_ratios": len(ratios) - len(finite),
            "weight_total": sorted(set(round(w, 6) for w in weight_totals)),
            "signed_shaping_per_step_mean": float(np.mean(signed)) if signed else None,
            "audit_env_steps": sorted(s for s in steps if s is not None), "problems": problems}


def mechanism(runs_arm: dict, runs_ctrl: dict) -> dict:
    """Probe component means, arm vs control, paired by (outer, seed label)."""
    own_shas = {r["library_sha"] for r in runs_arm.values() if r["library_sha"]}
    table = {}
    for outer, run in runs_arm.items():
        ctrl = runs_ctrl.get(outer)
        pa, pc = run["probe"], ctrl["probe"] if ctrl else None
        if not pa or not pc:
            continue
        seeds_a, seeds_c = pa.get("seeds", []), pc.get("seeds", [])
        common = [s for s in seeds_a if s in seeds_c]
        for lib, data in pa.get("libraries", {}).items():
            cdata = pc.get("libraries", {}).get(lib)
            if not cdata or cdata.get("sha256") != data.get("sha256"):
                continue
            entry = table.setdefault(lib, {"own": data.get("sha256") in own_shas, "components": {}})
            for comp, values in data.get("components", {}).items():
                cvals = cdata.get("components", {}).get(comp)
                if cvals is None:
                    continue
                rec = entry["components"].setdefault(comp, {"arm": [], "control": []})
                for s in common:
                    va, vc = values[seeds_a.index(s)], cvals[seeds_c.index(s)]
                    if va is not None and vc is not None:
                        rec["arm"].append(va)
                        rec["control"].append(vc)
        ra, rc = pa.get("mean_return_per_seed"), pc.get("mean_return_per_seed")
        if ra and rc:
            rec = table.setdefault("_probe_return", {"own": False, "components": {}})
            r = rec["components"].setdefault("return", {"arm": [], "control": []})
            for s in common:
                r["arm"].append(ra[seeds_a.index(s)])
                r["control"].append(rc[seeds_c.index(s)])
    out = {}
    for lib, entry in table.items():
        comps = {}
        for comp, rec in entry["components"].items():
            d = np.asarray(rec["arm"]) - np.asarray(rec["control"])
            st = paired_stats(d) if len(d) else paired_stats([])
            comps[comp] = {"n": len(d), "arm_mean": float(np.mean(rec["arm"])) if len(d) else None,
                           "control_mean": float(np.mean(rec["control"])) if len(d) else None,
                           "mean_diff": st["mean"], "dz": st["dz"], "p": st["p"], "ci95": st["ci95"]}
        out[lib] = {"own_library": entry["own"], "components": comps}
    return out


def decisions(arm_vs_control: dict, arm_vs_arm: dict, treatment: str, frame_controls, scale_controls) -> dict:
    """Pre-registered decision rules (README.md) on the primary endpoint (AUC).

    A comparison passes when its mean paired diff is > 0, the 95% bootstrap CI
    excludes 0 and its p (Holm-adjusted within the family) is < ALPHA. A
    hypothesis has a verdict only when every comparison in it exists and has all
    of its pairs complete; before that ``provisional`` shows where it stands.
    """
    def passes(comp, p_adj=None):
        if comp is None or comp["auc"]["n"] < 2 or comp["auc"]["ci95"] is None:
            return None
        st = comp["auc"]
        p = p_adj if p_adj is not None else st["p"]
        return bool(st["mean"] > 0 and st["ci95"][0] > 0 and p is not None and p < ALPHA)

    def complete(comp):
        return comp is not None and comp["pairs_complete"] == comp["pairs_expected"] and comp["pairs_expected"] > 0

    def family(comps: dict) -> dict:
        adj = holm({c: (v["auc"]["p"] if v else None) for c, v in comps.items()})
        rows = {c: {"p_holm": adj[c], "pass": passes(v, adj[c]), "complete": complete(v),
                    "missing_arm": v is None} for c, v in comps.items()}
        provisional = None if not rows or any(r["pass"] is None for r in rows.values()) \
            else all(r["pass"] for r in rows.values())
        done = bool(rows) and all(r["complete"] for r in rows.values())
        return {"comparisons": rows, "provisional": provisional, "complete": done,
                "verdict": provisional if done else None}

    h1 = arm_vs_control.get(treatment)
    h1_pass = passes(h1)
    out = {"alpha": ALPHA, "endpoint": "normalized AUC of eval return (paired diff)",
           "H1_treatment_beats_control": {"arm": treatment, "provisional": h1_pass, "complete": complete(h1),
                                          "verdict": h1_pass if complete(h1) else None},
           "H2_frames_matter": family({c: arm_vs_arm.get(f"{treatment}:{c}") for c in frame_controls}),
           "H3_not_velocity_or_scale": family({c: arm_vs_arm.get(f"{treatment}:{c}") for c in scale_controls})}
    v1, v3 = out["H1_treatment_beats_control"]["verdict"], out["H3_not_velocity_or_scale"]["verdict"]
    out["stage3_gate"] = {"library_arm": treatment, "rule": "H1 and H3 both pass, all their runs complete",
                          "passed": None if (v1 is None or v3 is None) else bool(v1 and v3)}
    return out


def sweep_choice(arm_vs_control: dict, prefix: str):
    """Stage 2a: TOTAL = sweep value with the highest mean AUC diff vs control."""
    pat = re.compile("^" + re.escape(prefix) + r"(\d+(?:\.\d+)?)$")
    rows = []
    for arm, comp in arm_vs_control.items():
        m = pat.match(arm)
        if m:
            rows.append((float(m.group(1)), arm, comp))
    if not rows:
        return None
    incomplete = [arm for _, arm, comp in rows if comp["incomplete"] or comp["auc"]["n"] == 0]
    scored = [(comp["auc"]["mean"], -total, total, arm) for total, arm, comp in rows if comp["auc"]["mean"] is not None]
    best = max(scored) if scored else None
    return {"rule": "argmax over the sweep of the mean paired AUC diff vs control; ties -> smaller total",
            "values": {arm: comp["auc"]["mean"] for _, arm, comp in rows},
            "chosen_total": best[2] if best else None, "chosen_arm": best[3] if best else None,
            "final": not incomplete, "incomplete_arms": incomplete}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _f(v, nd=1):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        if not math.isfinite(v):
            return "inf"
        return f"{v:.{nd}f}"
    return str(v)


def _p(v):
    return "n/a" if v is None else (f"{v:.4f}" if v >= 1e-4 else f"{v:.1e}")


def _ci(ci, nd=1):
    return "n/a" if not ci else f"[{ci[0]:.{nd}f}, {ci[1]:.{nd}f}]"


def _stat_cells(st):
    return (f"{_f(st['mean'])} {_ci(st['ci95'])} | {_f(st['dz'], 2)} | {_p(st['p'])} | "
            f"{st['wins']}/{st['n']}")


def write_report(res: dict, out_dir: str) -> None:
    des = res["design"]
    L = ["# Multi-aux training screen report", "",
         f"Stage root `{res['stage_root']}`, control arm `{res['control']}`, generated {res['generated']}.",
         f"Design: outer seeds {des['outer_seeds']}, {len(des['keys'])} (outer, seed) pairs per arm, "
         f"{len(des['grid'])} eval steps (final {des['grid'][-1] if des['grid'] else 'n/a'}). "
         f"Settings seen: " + ", ".join(f"{k}={'/'.join(v)}" for k, v in des["settings"].items()) + ".", ""]
    for note in des["notes"]:
        L.append(f"**DESIGN WARNING**: {note}")
    L += ["## Completeness", "", "| arm | runs | DONE | complete pairs vs control | problems |", "|---|---|---|---|---|"]
    for arm, info in res["arms"].items():
        comp = res["vs_control"].get(arm)
        pairs = f"{comp['pairs_complete']}/{comp['pairs_expected']}" if comp else "-"
        probs = info["problems"] + ([f"{len(comp['incomplete'])} incomplete pairs, e.g. {comp['incomplete'][0]['what']}"]
                                    if comp and comp["incomplete"] else [])
        L.append(f"| {arm} | {info['runs']} | {info['done']} | {pairs} | {'; '.join(probs) or 'ok'} |")
    L += ["", "Statistics below use complete pairs only; n is the number of (outer, seed) pairs.", "",
          "## Arms vs control", "",
          "AUC = mean eval return over training (normalized trapezoid). Cells: mean diff [95% bootstrap CI] | dz | "
          "sign-flip p | wins/n.", "",
          "| arm | mean AUC arm / control | AUC diff [CI] | dz | p | wins | final arm / control | final diff [CI] | dz | p | wins |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, c in res["vs_control"].items():
        mark = f" (INCOMPLETE {c['pairs_complete']}/{c['pairs_expected']})" if c["incomplete"] else ""
        L.append(f"| {arm}{mark} | {_f(c['mean_auc_a'])} / {_f(c['mean_auc_b'])} | {_stat_cells(c['auc'])} | "
                 f"{_f(c['mean_final_a'])} / {_f(c['mean_final_b'])} | {_stat_cells(c['final'])} |")
    if res.get("sweep"):
        s = res["sweep"]
        L += ["", "## Stage 2a lambda sweep", "", f"Rule: {s['rule']}.", ""]
        L += [f"- {arm}: mean AUC diff {_f(v)}" for arm, v in s["values"].items()]
        L.append("")
        L.append(f"**Chosen TOTAL = {_f(s['chosen_total'], 4)}** ({s['chosen_arm']})"
                 + ("" if s["final"] else f" PROVISIONAL: incomplete arms {', '.join(s['incomplete_arms'])}"))
    if res.get("decisions"):
        d = res["decisions"]
        L += ["", "## Pre-registered decisions", "", f"Endpoint: {d['endpoint']}; alpha {d['alpha']}; a test passes "
              "when the mean diff > 0, the 95% CI excludes 0 and p (Holm-adjusted within its family) < alpha.", ""]
        h1 = d["H1_treatment_beats_control"]
        L.append(f"- H1 {h1['arm']} beats control: **{_verdict(h1['verdict'])}**"
                 + ("" if h1["complete"] else f" (runs incomplete; provisional: {_verdict(h1['provisional'])})"))
        for key, label in (("H2_frames_matter", "H2 frames matter"), ("H3_not_velocity_or_scale", "H3 not velocity / scale")):
            fam = d[key]
            parts = ", ".join(f"vs {c}: " + ("arm missing" if v["missing_arm"] else
                                            f"{_verdict(v['pass'])} (p_holm {_p(v['p_holm'])})")
                              for c, v in fam["comparisons"].items())
            L.append(f"- {label}: **{_verdict(fam['verdict'])}** ({parts})"
                     + ("" if fam["complete"] else f"; incomplete, provisional: {_verdict(fam['provisional'])}"))
        g = d["stage3_gate"]
        L.append(f"- Stage 3 gate ({g['rule']}): **{_verdict(g['passed'])}**")
    if res["vs_arm"]:
        L += ["", "## Arm vs arm (same pairing)", "",
              "| comparison | complete pairs | AUC diff [CI] | dz | p | wins | final diff [CI] | dz | p | wins |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for name, c in res["vs_arm"].items():
            L.append(f"| {c['a']} - {c['b']} | {c['pairs_complete']}/{c['pairs_expected']} | {_stat_cells(c['auc'])} | "
                     f"{_stat_cells(c['final'])} |")
    if res["skipped_comparisons"]:
        L.append("")
        L.append("Comparisons not run (arm missing): " + ", ".join(res["skipped_comparisons"]))
    L += ["", "## AUC diff vs control by outer seed", "", "| arm | " + " | ".join(f"seed{o}" for o in des["outer_seeds"]) + " |",
          "|---|" + "---|" * len(des["outer_seeds"])]
    for arm, c in res["vs_control"].items():
        cells = []
        for o in des["outer_seeds"]:
            b = c["by_outer_seed"].get(str(o))
            cells.append(f"{_f(b['auc_mean_diff'])} ({b['wins']}/{b['n']})" if b else "n/a")
        L.append(f"| {arm} | " + " | ".join(cells) + " |")
    L += ["", "## Shaping scale (aux_audit.json)", "",
          "Ratio = sum_k |w_k F_k| per step / |base reward per step|, per seed, over the steps since the run's last (re)start.", "",
          "| arm | seeds | ratio mean | min | max | weight total | signed shaping/step | problems |", "|---|---|---|---|---|---|---|---|"]
    for arm, s in res["shaping"].items():
        L.append(f"| {arm} | {s['seeds']} | {_f(s['ratio_mean'], 3)} | {_f(s['ratio_min'], 3)} | {_f(s['ratio_max'], 3)} | "
                 f"{', '.join(_f(w, 3) for w in s['weight_total']) or '-'} | {_f(s['signed_shaping_per_step_mean'], 4)} | "
                 f"{'; '.join(s['problems']) or 'ok'} |")
    L += ["", "## Mechanism (probe.json): component means on unshaped rollouts, arm - control", ""]
    any_probe = False
    for arm, libs in res["mechanism"].items():
        for lib, data in libs.items():
            if not (data["own_library"] or lib == "_probe_return"):
                continue
            any_probe = True
            for comp, r in data["components"].items():
                L.append(f"- {arm} / {'probe return' if lib == '_probe_return' else lib + '.' + comp}: "
                         f"arm {_f(r['arm_mean'], 3)} vs control {_f(r['control_mean'], 3)}, diff {_f(r['mean_diff'], 3)} "
                         f"{_ci(r['ci95'], 3)}, dz {_f(r['dz'], 2)}, p {_p(r['p'])}, n {r['n']}")
    if not any_probe:
        L.append("No probe.json pairs yet (run probe.sbatch on the finished stage). Cross-library results are in report.json.")
    L += ["", "## Per-step mean diff vs control", ""]
    steps = des["grid"]
    show = steps if len(steps) <= 14 else steps[:: max(1, len(steps) // 12)] + ([steps[-1]] if steps[-1] not in steps[:: max(1, len(steps) // 12)] else [])
    L += ["| arm | " + " | ".join(str(s) for s in show) + " |", "|---|" + "---|" * len(show)]
    for arm, c in res["vs_control"].items():
        per = {r["env_step"]: r for r in c["per_step"]}
        L.append(f"| {arm} | " + " | ".join(f"{_f(per[s]['mean_diff'])} (n={per[s]['n']})" for s in show) + " |")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2, default=_json_default)


def _verdict(v):
    return "not evaluable" if v is None else ("PASS" if v else "fail")


def _json_default(o):
    if isinstance(o, (set, tuple)):
        return sorted(o)
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(f"not JSON serializable: {type(o)}")


#: Categorical slots (dataviz reference palette, light mode) in fixed order.
PALETTE = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948")
CONTROL_COLOR = "#52514e"
#: Fixed slot per arm, so an arm keeps its colour in every figure. The Stage 2a
#: sweep arms never share a figure with the Stage 2b arms.
ARM_SLOTS = {"visual": 0, "hand": 1, "text": 2, "blank": 3, "shuffled": 4, "velocity": 5, "dummy": 6,
             "hand_t1": 0, "hand_t3": 1, "hand_t10": 2, "hand_t30": 3}


def plot_curves(arms: dict, des: dict, out_path: str, control: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    # Colour follows the arm, never its position in this stage: fixed slots from
    # the dataviz reference palette, the control in neutral ink.
    order = sorted((a for a in arms if a != control), key=lambda a: (ARM_SLOTS.get(a, 99), a))
    extra = iter(i for i in range(len(PALETTE)) if i not in {ARM_SLOTS[a] for a in order if a in ARM_SLOTS})
    colors = {a: PALETTE[ARM_SLOTS[a]] if a in ARM_SLOTS else PALETTE[next(extra, 7)] for a in order}
    colors[control] = CONTROL_COLOR
    fig, ax = plt.subplots(figsize=(8, 5), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    for arm in [control] + order:
        runs = arms[arm]
        steps, means, ses = [], [], []
        for s in des["grid"]:
            vals = [c[s] for r in runs.values() for c in r["eval"].values() if s in c]
            if vals:
                steps.append(s)
                means.append(np.mean(vals))
                ses.append(np.std(vals, ddof=1) / np.sqrt(len(vals)) if len(vals) > 1 else 0.0)
        if steps:
            means, ses = np.asarray(means), np.asarray(ses)
            ax.plot(steps, means, label=arm, linewidth=1.5, color=colors[arm])
            ax.fill_between(steps, means - ses, means + ses, color=colors[arm], alpha=0.12, linewidth=0)
    ax.set_xlabel("env steps", color="#52514e")
    ax.set_ylabel("eval return (mean over seeds, +-1 s.e.)", color="#52514e")
    ax.tick_params(colors="#52514e")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.legend(frameon=False, fontsize=8, ncol=2, labelcolor="#0b0b0b")
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return True


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def analyze(stage_root: str, control: str, comparisons, treatment: str, frame_controls, scale_controls,
            sweep_prefix: str) -> tuple:
    arms = discover(stage_root)
    if control not in arms:
        raise SystemExit(f"control arm {control!r} not found under {stage_root} (arms: {sorted(arms)})")
    des = design(arms)
    if not des["grid"]:
        raise SystemExit(f"no eval steps found under {stage_root}")
    res = {"stage_root": os.path.abspath(stage_root), "control": control,
           "generated": time.strftime("%Y-%m-%d %H:%M:%S"),
           "design": {**des, "keys": [list(k) for k in des["keys"]]}, "arms": {}, "vs_control": {},
           "vs_arm": {}, "skipped_comparisons": [], "shaping": {}, "mechanism": {}}
    for arm, runs in arms.items():
        problems = [f"missing seed{o}" for o in des["outer_seeds"] if o not in runs]
        for o, r in sorted(runs.items()):
            problems += [f"seed{o}: {p}" for p in r["problems"]] + [f"seed{o}: {w}" for w in r["warnings"]]
        res["arms"][arm] = {"runs": len(runs), "done": sum(r["done"] for r in runs.values()),
                            "problems": problems, "dirs": [r["dir"] for _, r in sorted(runs.items())]}
        res["shaping"][arm] = shaping_scale(runs, arm == control)
        if arm != control:
            res["vs_control"][arm] = compare(runs, arms[control], des, arm, control)
            res["mechanism"][arm] = mechanism(runs, arms[control])
    for spec in comparisons:
        a, _, b = spec.partition(":")
        if a in arms and b in arms:
            res["vs_arm"][spec] = compare(arms[a], arms[b], des, a, b)
        else:
            res["skipped_comparisons"].append(spec)
    if treatment in arms:
        res["decisions"] = decisions(res["vs_control"], res["vs_arm"], treatment, frame_controls, scale_controls)
    res["sweep"] = sweep_choice(res["vs_control"], sweep_prefix) if sweep_prefix else None
    return res, arms, des


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage-root", required=True)
    p.add_argument("--control", default="control")
    p.add_argument("--compare", default=",".join(DEFAULT_COMPARISONS),
                   help="comma-separated A:B arm-vs-arm comparisons (pairs whose arms are absent are listed as skipped)")
    p.add_argument("--treatment", default="visual")
    p.add_argument("--frame-controls", default="blank,shuffled,text")
    p.add_argument("--scale-controls", default="velocity,dummy")
    p.add_argument("--sweep-prefix", default="hand_t", help="Stage 2a arms <prefix><TOTAL>; empty = off")
    p.add_argument("--out-dir", default=None, help="default: the stage root")
    args = p.parse_args(argv)
    split = lambda s: [x.strip() for x in s.split(",") if x.strip()]  # noqa: E731

    res, arms, des = analyze(args.stage_root, args.control, split(args.compare), args.treatment,
                             split(args.frame_controls), split(args.scale_controls), args.sweep_prefix)
    out_dir = args.out_dir or args.stage_root
    os.makedirs(out_dir, exist_ok=True)
    write_report(res, out_dir)
    plotted = plot_curves(arms, des, os.path.join(out_dir, "learning_curves.png"), args.control)

    for arm, c in res["vs_control"].items():
        st = c["auc"]
        flag = "" if not c["incomplete"] else f"  INCOMPLETE ({len(c['incomplete'])} pairs)"
        print(f"[screen] {arm:<14} AUC diff {_f(st['mean'])} {_ci(st['ci95'])} dz {_f(st['dz'], 2)} "
              f"p {_p(st['p'])} wins {st['wins']}/{st['n']}{flag}")
    for arm, info in res["arms"].items():
        if info["problems"]:
            print(f"[screen] {arm}: {'; '.join(info['problems'][:6])}" + (" ..." if len(info["problems"]) > 6 else ""))
    if res.get("sweep"):
        s = res["sweep"]
        print(f"[screen] sweep: chosen TOTAL={_f(s['chosen_total'], 4)} ({s['chosen_arm']})"
              + ("" if s["final"] else " PROVISIONAL (incomplete arms)"))
    if res.get("decisions"):
        g = res["decisions"]["stage3_gate"]
        print(f"[screen] stage 3 gate: {_verdict(g['passed'])}")
    print(f"[screen] wrote {os.path.join(out_dir, 'report.md')}, report.json"
          + (", learning_curves.png" if plotted else " (no matplotlib: no plot)"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
