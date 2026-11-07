"""Tests for the multi-aux experiment scripts (scripts/multiaux/) and probe_components.py.

Run from the repo root in the XQC venv:
    MUJOCO_GL=disable JAX_PLATFORMS=cpu python -m pytest sota/XQC/tests/test_multiaux_analysis.py -q
MULTIAUX_E2E=1 also runs train_arm.sbatch end to end on a tiny local XQC run
(trains two short runs on the CPU, then probes and analyzes them).
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import pickle
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

XQC_DIR = Path(__file__).resolve().parents[1]
REPO = XQC_DIR.parents[1]
SCRIPTS = REPO / "scripts" / "multiaux"
LIB_DIR = XQC_DIR / "aux_libraries"
HAND = LIB_DIR / "hand_walker2d.json"
SMOKE_RUN = Path("/tmp/claude-1001/-home-xpd-projects-llmge/0374cd9e-9f55-4d81-ba8a-f40c77e05857/scratchpad/smoke_run")
sys.path.insert(0, str(XQC_DIR))


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"multiaux_{name}", SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


screen = load_script("analyze_screen")
libs = load_script("analyze_libraries")
parents = load_script("select_parents")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code(body):
    return "def aux_reward(obs, action, info):\n    return " + body + "\n"


# --------------------------------------------------------------------------- #
# Synthetic Stage 2 root
# --------------------------------------------------------------------------- #
STEPS = [1, 25_000, 50_000, 75_000, 100_000]
OUTERS = (0, 10)
N_SEEDS = 10


def base_curve(seed, step):
    """A seed-specific learning curve shared by every arm (the CRN pairing)."""
    return 50.0 * (seed % 7) + 3000.0 * step / STEPS[-1]


def write_run(root, arm, outer, curve_fn, *, library=None, done=True, drop_steps=(), audit=None, probe=None,
              env_extra=None):
    run = root / arm / f"seed{outer}"
    run.mkdir(parents=True)
    with open(run / "eval.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["env", "seed", "env_step", "return", "wall_time_s", "slurm_job_id"])
        for step in STEPS:
            if step in drop_steps:
                continue
            for i in range(N_SEEDS):
                w.writerow(["Walker2d-v5", outer + i, step, curve_fn(outer + i, step), 1.0, "1"])
    lines = ["# identity begin", f"ARM={arm}", "STAGE=stage2b", f"OUTER_SEED={outer}", f"NUM_SEEDS={N_SEEDS}",
             f"MAX_STEPS={STEPS[-1]}", "EVAL_INTERVAL=25000", f"LIBRARY={library or ''}"]
    lines += [f"{k}={v}" for k, v in (env_extra or {}).items()] + ["# identity end"]
    (run / "run.env").write_text("\n".join(lines) + "\n")
    if library:
        shutil.copy(library, run / "library.json")
    if done:
        (run / "DONE").write_text("env_step=100000\n")
    if audit is not None:
        (run / "aux_audit.json").write_text(json.dumps(audit))
    if probe is not None:
        (run / "probe.json").write_text(json.dumps(probe))
    return run


def audit_for(weight=2.0, abs_shaping=0.5, base=3.0, n_components=1):
    """aux_audit.json with n_components components, each |shaping| abs_shaping per step."""
    comp = {"weight": weight, "phi_mean": 0.5, "phi_std": 0.1, "phi_fail_rate": 0.0,
            "shaping_per_step": 0.01, "abs_shaping_per_step": abs_shaping}
    names = ["upright"] + [f"c{j}" for j in range(1, n_components)]
    return {"env_step": 100000, "seeds": [{"env_index": i, "mode": "pbrs", "gamma": 0.995, "steps_taken": 1000,
                                           "base_reward_per_step": base, "components": {n: dict(comp) for n in names}}
                                          for i in range(N_SEEDS)]}


def probe_for(outer, lib_sha, values):
    return {"schema": "multiaux-probe-v1", "seeds": [outer + i for i in range(N_SEEDS)],
            "mean_return_per_seed": [1000.0 + v for v in values],
            "libraries": {"visual": {"sha256": lib_sha, "components": {"upright": list(values)}}}}


@pytest.fixture()
def stage_root(tmp_path):
    root = tmp_path / "stage2b"
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 200, size=N_SEEDS)
    lib = str(HAND)
    for outer in OUTERS:
        write_run(root, "control", outer, base_curve,
                  probe=probe_for(outer, sha256(lib), [0.2] * N_SEEDS))
        # Planted effect: +400 return at every step after the first, on every seed.
        write_run(root, "visual", outer, lambda s, t: base_curve(s, t) + (400.0 if t > 1 else 0.0) + noise[s % 10] * 0.1,
                  library=lib, audit=audit_for(),
                  probe=probe_for(outer, sha256(lib), [0.6] * N_SEEDS))
        # Null: antithetic noise, +e on outer 0 and -e on outer 10, so the mean diff is exactly 0.
        sign = 1.0 if outer == 0 else -1.0
        write_run(root, "blank", outer, lambda s, t, sign=sign: base_curve(s, t) + sign * noise[s % 10],
                  library=lib, audit=audit_for())
        # Incomplete: outer 10 never reached the final eval.
        write_run(root, "text", outer, base_curve, library=lib, audit=audit_for(),
                  done=(outer == 0), drop_steps=(STEPS[-1],) if outer == 10 else ())
    return root


def test_screen_pairs_planted_null_and_incomplete(stage_root):
    res, _, des = screen.analyze(str(stage_root), "control", ["visual:blank", "visual:text", "visual:hand"],
                                 "visual", ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    assert des["grid"] == STEPS
    assert len(des["keys"]) == len(OUTERS) * N_SEEDS
    vis = res["vs_control"]["visual"]
    assert vis["pairs_complete"] == 20 and not vis["incomplete"]
    # AUC of +400 on all but the first step: trapezoid over [1, 100000].
    expected_auc = 400.0 * (1 - 0.5 * (25_000 - 1) / (100_000 - 1))
    assert vis["auc"]["mean"] == pytest.approx(expected_auc, abs=5.0)  # + small per-seed noise
    assert vis["auc"]["ci95"][0] > 0 and vis["auc"]["p"] < 0.001
    assert vis["auc"]["wins"] == 20 and vis["final"]["mean"] == pytest.approx(400.0, abs=50)
    assert set(vis["by_outer_seed"]) == {"0", "10"}

    blank = res["vs_control"]["blank"]
    assert blank["auc"]["mean"] == pytest.approx(0.0, abs=1e-6)
    assert blank["auc"]["ci95"][0] < 0 < blank["auc"]["ci95"][1]
    assert blank["auc"]["p"] > 0.5

    text = res["vs_control"]["text"]
    assert text["pairs_complete"] == 10 and len(text["incomplete"]) == 10
    assert all(i["outer"] == 10 and "text missing 100000" in i["what"] for i in text["incomplete"])
    assert text["auc"]["n"] == 10
    assert any("seed10: not DONE" in p for p in res["arms"]["text"]["problems"])

    # Arm vs arm uses the same pairing; a comparison with an absent arm is listed, not run.
    assert res["vs_arm"]["visual:blank"]["auc"]["mean"] > 0
    assert res["vs_arm"]["visual:text"]["pairs_complete"] == 10
    assert res["skipped_comparisons"] == ["visual:hand"]
    d = res["decisions"]
    assert d["H1_treatment_beats_control"]["verdict"] is True
    h2 = d["H2_picks_differ_single_draws"]
    assert h2["verdict"] is None and h2["comparisons"]["shuffled"]["missing_arm"]   # shuffled arm absent
    assert h2["comparisons"]["blank"]["pass"] is True and not h2["comparisons"]["text"]["complete"]
    assert d["stage3_gate"]["passed"] is None           # velocity / dummy absent


def full_design_root(root, gains, dummy_abs_shaping=0.5, dummy_audit=True):
    """Every Stage 2b arm on both outer seeds; library arms carry aux audits
    (5 components for the visual pick, 1 for the dummy, same per-component scale
    unless dummy_abs_shaping says otherwise)."""
    jitter = np.random.default_rng(1).normal(0, 30, size=40)
    for k, (arm, gain) in enumerate(gains.items()):
        if arm == "control":
            audit = None
        elif arm == "dummy":
            audit = audit_for(abs_shaping=dummy_abs_shaping) if dummy_audit else None
        else:
            audit = audit_for(n_components=5)
        for outer in OUTERS:
            write_run(root, arm, outer,
                      lambda s, t, g=gain, k=k, arm=arm: base_curve(s, t) + g + (jitter[(s + 7 * k) % 40] if arm != "control" else 0.0),
                      library=None if arm == "control" else str(HAND), audit=audit)
    return root


FULL_GAINS = {"control": 0.0, "visual": 400.0, "blank": 0.0, "shuffled": 100.0, "text": 0.0,
              "velocity": 0.0, "dummy": 0.0}


@pytest.mark.parametrize("velocity_gain, gate", [(0.0, True), (400.0, False)])
def test_screen_decisions_full_design(tmp_path, velocity_gain, gate):
    root = full_design_root(tmp_path / "stage2b", dict(FULL_GAINS, velocity=velocity_gain))
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    d = res["decisions"]
    assert d["H1_treatment_beats_control"]["verdict"] is True
    h2 = d["H2_picks_differ_single_draws"]
    assert h2["verdict"] is True and h2["complete"] and "not evidence about the modality" in h2["reading"]
    assert res["scale_check"]["status"] == "ok" and res["scale_check"]["ratio"] == pytest.approx(1.0)
    assert d["H3_not_velocity_or_scale"]["verdict"] is gate
    assert d["stage3_gate"]["passed"] is gate
    assert "visual:hand" in res["skipped_comparisons"]


def test_screen_shaping_and_mechanism(stage_root):
    # A control that wrote an aux audit was shaped: flagged.
    (stage_root / "control" / "seed0" / "aux_audit.json").write_text(json.dumps(audit_for()))
    res, _, _ = screen.analyze(str(stage_root), "control", [], "visual", [], [], "")
    s = res["shaping"]["visual"]
    assert s["seeds"] == 20 and s["ratio_mean"] == pytest.approx(0.5 / 3.0)
    assert s["weight_total"] == [2.0] and not s["problems"]
    assert any("leaked" in p for p in res["shaping"]["control"]["problems"])
    mech = res["mechanism"]["visual"]["visual"]
    assert mech["own_library"] is True
    up = mech["components"]["upright"]
    assert up["n"] == 20 and up["mean_diff"] == pytest.approx(0.4)
    assert res["mechanism"]["visual"]["_probe_return"]["components"]["return"]["mean_diff"] == pytest.approx(0.4)


def test_screen_report_files(stage_root, tmp_path):
    out = tmp_path / "out"
    assert screen.main(["--stage-root", str(stage_root), "--out-dir", str(out)]) == 0
    md = (out / "report.md").read_text()
    assert "## Arms vs control" in md and "## Pre-registered decisions" in md
    assert "10 incomplete pairs" in md and "text missing 100000" in md
    data = json.loads((out / "report.json").read_text())
    assert set(data["vs_control"]) == {"visual", "blank", "text"}
    assert data["decisions"]["H1_treatment_beats_control"]["verdict"] is True


def test_screen_missing_control_is_an_error(stage_root):
    with pytest.raises(SystemExit, match="control arm"):
        screen.analyze(str(stage_root), "nope", [], "visual", [], [], "")


def test_sweep_choice(tmp_path):
    root = tmp_path / "stage2a"
    write_run(root, "control", 0, base_curve)
    for total, gain in ((1, 50.0), (3, 300.0), (10, 300.0), (30, -100.0)):
        write_run(root, f"hand_t{total}", 0, lambda s, t, g=gain: base_curve(s, t) + g, library=str(HAND))
    res, _, _ = screen.analyze(str(root), "control", [], "visual", [], [], "hand_t")
    sweep = res["sweep"]
    assert sweep["chosen_total"] == 3.0 and sweep["final"]   # tie 3 vs 10 -> smaller


def test_stats_helpers():
    p, method = screen.signflip_p(np.array([1.0, 1.0, 1.0, 1.0]))
    assert method == "exact" and p == pytest.approx(2 / 16)
    p, _ = screen.signflip_p(np.array([1.0, -1.0, 1.0, -1.0]))
    assert p == pytest.approx(1.0)
    p_mc, method = screen.signflip_p(np.ones(30))
    assert method.startswith("monte-carlo") and p_mc < 1e-4
    st = screen.paired_stats([1.0, 2.0, 3.0, 4.0])
    assert st["mean"] == 2.5 and st["dz"] == pytest.approx(2.5 / np.std([1, 2, 3, 4], ddof=1))
    assert st["ci95"][0] >= 1.0 and st["ci95"][1] <= 4.0 and st["wins"] == 4
    assert screen.paired_stats([])["mean"] is None
    adj = screen.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
    assert adj["a"] == pytest.approx(0.03) and adj["c"] == pytest.approx(0.06) and adj["b"] == pytest.approx(0.06)
    assert adj["d"] is None
    assert screen.normalized_auc({0: 0.0, 10: 10.0}, [0, 10]) == pytest.approx(5.0)
    assert screen.normalized_auc({0: 2.0, 5: 2.0, 10: 2.0}, [0, 5, 10]) == pytest.approx(2.0)


def test_run_env_parsing(tmp_path):
    p = tmp_path / "run.env"
    # printf %q output, as train_arm.sbatch writes it
    out = subprocess.run(["bash", "-c", "printf '%s=%q\\n' WEIGHTS '{\"a\": 1, \"b\": 2}' LIBRARY ''"],
                         capture_output=True, text=True, check=True).stdout
    p.write_text("# header\n" + out)
    env = screen.read_run_env(str(p))
    assert env["WEIGHTS"] == '{"a": 1, "b": 2}' and env["LIBRARY"] == ""


def test_screen_dummy_scale_gate(tmp_path):
    """H3's dummy comparison counts only when the dummy's realized per-component
    scale is within SCALE_TOLERANCE of the treatment's; otherwise H3 is not decided."""
    # 5x the treatment's per-component |shaping|: mismatch.
    root = full_design_root(tmp_path / "mismatch", FULL_GAINS, dummy_abs_shaping=2.5)
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    sc = res["scale_check"]
    assert sc["status"] == "mismatch" and sc["ratio"] == pytest.approx(5.0)
    assert sc["treatment"] == pytest.approx(0.5 / 3.0) and sc["dummy"] == pytest.approx(2.5 / 3.0)
    h3 = res["decisions"]["H3_not_velocity_or_scale"]
    assert h3["comparisons"]["dummy"]["evaluable"] is False
    assert h3["comparisons"]["dummy"]["note"] == "not evaluable (scale mismatch)"
    assert h3["comparisons"]["dummy"]["pass"] is True        # would pass, but does not count
    assert h3["verdict"] is None and h3["provisional"] is None and h3["complete"]
    assert res["decisions"]["stage3_gate"]["passed"] is None
    assert res["decisions"]["H1_treatment_beats_control"]["verdict"] is True
    out = tmp_path / "out"
    assert screen.main(["--stage-root", str(root), "--out-dir", str(out)]) == 0
    md = (out / "report.md").read_text()
    assert "not evaluable (scale mismatch)" in md and "H3 dummy scale check" in md and "**mismatch**" in md

    # Within the factor-2 tolerance (1.8x): evaluable, H3 decided.
    root = full_design_root(tmp_path / "close", FULL_GAINS, dummy_abs_shaping=0.9)
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    assert res["scale_check"]["status"] == "ok" and res["decisions"]["H3_not_velocity_or_scale"]["verdict"] is True

    # No audit for the dummy: the scale cannot be checked, so H3 is not decided either.
    root = full_design_root(tmp_path / "noaudit", FULL_GAINS, dummy_audit=False)
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    assert res["scale_check"]["status"] == "unknown"
    assert res["decisions"]["H3_not_velocity_or_scale"]["comparisons"]["dummy"]["note"].startswith("not evaluable (scale unknown")
    assert res["decisions"]["stage3_gate"]["passed"] is None


def test_screen_per_arm_settings_consistency(tmp_path):
    root = tmp_path / "stage2b"
    write_run(root, "control", 0, base_curve, env_extra={"WEIGHTS": "''", "LIB_SHA": "''", "AUX_MODE": "''"})
    write_run(root, "control", 10, base_curve, env_extra={"WEIGHTS": "''", "LIB_SHA": "''", "AUX_MODE": "''"})
    sha = sha256(HAND)
    write_run(root, "visual", 0, base_curve, library=str(HAND),
              env_extra={"WEIGHTS": "equal:10", "LIB_SHA": sha, "AUX_MODE": "pbrs"})
    write_run(root, "visual", 10, base_curve, library=str(HAND),
              env_extra={"WEIGHTS": "equal:3", "LIB_SHA": sha, "AUX_MODE": "bonus"})
    res, _, _ = screen.analyze(str(root), "control", [], "visual", [], [], "")
    probs = res["arms"]["visual"]["problems"]
    assert any(p.startswith("arm visual runs disagree on WEIGHTS: equal:10 (seed0); equal:3 (seed10)") for p in probs)
    assert any("arm visual runs disagree on AUX_MODE" in p for p in probs)
    assert not any("LIB_SHA" in p or "MAX_STEPS" in p for p in probs)
    assert res["arms"]["visual"]["weights"] == ["equal:10", "equal:3"]
    assert not any("disagree" in p for p in res["arms"]["control"]["problems"])
    out = tmp_path / "out"
    assert screen.main(["--stage-root", str(root), "--out-dir", str(out)]) == 0
    md = (out / "report.md").read_text()
    assert "| visual | `equal:10` / `equal:3` |" in md and "| control | none |" in md
    assert "arm visual runs disagree on WEIGHTS" in md


def test_library_permutation():
    perm = screen.library_permutation([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    assert perm["method"] == "exact" and perm["relabelings"] == 20
    assert perm["p"] == pytest.approx(2 / 20) and perm["min_attainable_p"] == pytest.approx(2 / 20)
    assert screen.library_permutation([1.0], [2.0])["p"] == pytest.approx(1.0)
    assert screen.library_permutation([1.0, 2.0], [])["p"] is None


def test_screen_h2_library_replicates(tmp_path):
    """Replicate library arms (first outer seed only) feed H2-library; H2 itself is renamed and
    the Stage 3 gate still depends on H1 and H3 only."""
    root = full_design_root(tmp_path / "stage2b", FULL_GAINS)
    jitter = np.random.default_rng(2).normal(0, 30, size=10)
    reps = {"visual_s1": 380.0, "visual_s2": 420.0, "text_s1": 20.0, "text_s2": -20.0}
    for arm, gain in reps.items():
        mode, k = arm.split("_s")
        lib = tmp_path / f"library_{mode}_s{k}.json"
        shutil.copy(HAND, lib)
        write_run(root, arm, OUTERS[0], lambda s, t, g=gain: base_curve(s, t) + g + jitter[s % 10],
                  library=str(lib), audit=audit_for(n_components=5))
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    # Replicates are expected on the first outer seed only: no "missing seed10", 10/10 pairs.
    rep = res["arms"]["visual_s1"]
    assert rep["replicate"] and rep["expected_outer_seeds"] == [OUTERS[0]] and not rep["problems"]
    assert res["vs_control"]["visual_s1"]["pairs_complete"] == res["vs_control"]["visual_s1"]["pairs_expected"] == 10
    assert not res["arms"]["visual"]["replicate"]
    h = res["h2_library"]
    assert h["status"] == "exploratory, not gating" and h["outer_seeds"] == [OUTERS[0]]
    assert set(h["libraries"]) == {"visual", "visual_s1", "visual_s2", "text", "text_s1", "text_s2", "blank", "shuffled"}
    assert h["libraries"]["visual_s2"]["library"] == "library_visual_s2.json" and h["libraries"]["visual_s2"]["replicate"]
    assert h["libraries"]["visual"]["n"] == 10                 # the pick, on the first outer seed
    c = h["contrasts"]["visual_vs_text"]
    assert c["n"] == [3, 3] and sorted(c["libraries"]["visual"]) == ["visual", "visual_s1", "visual_s2"]
    assert c["difference"] == pytest.approx(400.0, abs=40.0)
    assert c["sd_across_draws"]["visual"] is not None and c["sd_across_draws"]["visual"] > 5
    assert c["permutation"]["method"] == "exact" and c["permutation"]["relabelings"] == 20
    assert c["permutation"]["p"] == pytest.approx(0.1) and "descriptive only" in c["note"]
    d = res["decisions"]
    assert "H2_frames_matter" not in d and d["H2_picks_differ_single_draws"]["verdict"] is True
    assert d["stage3_gate"]["passed"] is True and d["stage3_gate"]["rule"].startswith("H1 and H3")

    # An incomplete replicate is left out of the library contrast, and listed.
    shutil.rmtree(root / "text_s2")
    write_run(root, "text_s2", OUTERS[0], base_curve, library=str(HAND), done=False, drop_steps=(STEPS[-1],))
    res, _, _ = screen.analyze(str(root), "control", screen.DEFAULT_COMPARISONS, "visual",
                               ["blank", "shuffled", "text"], ["velocity", "dummy"], "hand_t")
    c = res["h2_library"]["contrasts"]["visual_vs_text"]
    assert c["n"] == [3, 2] and c["excluded_incomplete"] == ["text_s2"]
    out = tmp_path / "out"
    assert screen.main(["--stage-root", str(root), "--out-dir", str(out)]) == 0
    md = (out / "report.md").read_text()
    assert "## H2-library (exploratory, not gating)" in md and "visual_s1 (replicate)" in md
    assert "H2 the picks differ (single library draws)" in md and "not evidence about the modality" in md
    assert "Left out (incomplete): text_s2" in md


# --------------------------------------------------------------------------- #
# analyze_libraries
# --------------------------------------------------------------------------- #
def test_code_references():
    refs = libs.code_references(
        "def aux_reward(obs, action, info):\n"
        "    o = np.asarray(obs, dtype=float)\n"
        "    a = obs[1] + obs[-1] + o[0] + np.sum(obs[2:5]) + obs[11:17:3].sum()\n"
        "    v = info['x_velocity'] + info.get('x_position', 0.0)\n"
        "    i = 3\n"
        "    return float(a + v + obs[i])\n")
    assert refs["obs"] == [0, 1, 2, 3, 4, 11, 14, 16]
    assert refs["info"] == ["x_position", "x_velocity"]
    assert refs["dynamic_obs_index"] is True
    assert libs.code_references(code("float(obs[20])"))["out_of_range"] == [20]


def test_chi_square_without_scipy():
    from scipy.stats import chi2
    for x, k in ((0.5, 1), (3.84, 1), (10.0, 4), (25.0, 9), (100.0, 16), (2.0, 30)):
        assert libs._gamma_q(k / 2, x / 2) == pytest.approx(chi2.sf(x, k), rel=1e-6, abs=1e-12)
    stat, dof = libs.chi_square(np.array([[10, 0, 5], [0, 10, 5], [0, 0, 0]]))
    assert dof == 2 and stat == pytest.approx(20.0)


def write_library(path, components, unused=(), flags=None, **meta):
    """A library file in src/aux_library.py's format (copy flags per component)."""
    def comp(n, c):
        out = {"name": n, "code": c, "description": ""}
        if flags is not None:
            out["flags"] = dict(flags)
        return out
    payload = {"schema": "aux-reward-library-v1", "components": [comp(n, c) for n, c in components],
               "unused_valid_components": [comp(n, c) for n, c in unused], **meta}
    path.write_text(json.dumps(payload))


@pytest.fixture()
def library_dir(tmp_path):
    d = tmp_path / "libraries"
    d.mkdir()
    gait = [("lean", code("float(np.exp(-obs[1] ** 2))")), ("knees", code("float(np.tanh(obs[3] - obs[6]))")),
            ("feet", code("float(np.clip(obs[4] + obs[7], 0, 1))"))]
    speed = [("speed", code("float(np.clip(obs[8] / 4.0, 0.0, 1.0))"))]
    # visual s0: too few valid components; the emitter writes it unusable with an empty library.
    write_library(d / "library_visual_s0.json", [], unused=gait[:2], mode="visual", sample=0, usable=False,
                  rejected=[{"name": "x", "reason": "duplicate: same formula as accepted component 'lean'"},
                            {"name": "y", "reason": "constant on 2000 states"}])
    # visual s1: the emitter calls it usable, but a component reads the action, so it is
    # no PBRS potential and the training env would refuse it.
    write_library(d / "library_visual_s1.json", gait + [("effort", code("float(np.sum(action ** 2))"))],
                  mode="visual", sample=1, usable=True)
    for k in (2, 3):
        write_library(d / f"library_visual_s{k}.json", gait, mode="visual", sample=k, usable=True)
    for k in range(4):
        write_library(d / f"library_text_s{k}.json", speed, mode="text", sample=k, usable=True,
                      flags={"matches_hand": k == 0, "matches_legacy_example": False})
    write_library(d / "library_blank_s0.json", speed + gait[:1])            # mode/sample from the file name
    write_library(d / "library_shuffled_s0.json", speed, mode="shuffled", sample=0, usable=False)
    return d


def test_analyze_libraries_picks_and_stats(library_dir, tmp_path):
    out = tmp_path / "report"
    rc = libs.main(["--library-dir", str(library_dir), "--out-dir", str(out), "--permutations", "2000"])
    assert rc == 2                                     # shuffled has no usable library
    rep = json.loads((out / "report.json").read_text())
    picks = rep["picks"]
    assert picks["visual"]["sample"] == 2 and "sample 0 not usable (library has no components)" in picks["visual"]["why"]
    assert picks["visual"]["components"] == ["lean", "knees", "feet"]
    assert picks["text"]["sample"] == 0 and picks["blank"]["sample"] == 0
    assert picks["shuffled"] is None
    # Replicates: the other usable samples in index order (s1 is unusable: loader refuses it).
    reps = rep["replicates"]
    assert [r["sample"] for r in reps["visual"]] == [3] and reps["visual"][0]["file"] == "library_visual_s3.json"
    assert [r["sample"] for r in reps["text"]] == [1, 2, 3]
    assert reps["blank"] == [] and reps["shuffled"] == [] and "index order" in rep["replicate_rule"]
    vis = rep["modes"]["visual"]
    assert vis["samples"] == 4 and vis["usable"] == 2
    assert vis["valid_components_per_sample"]["mean"] == pytest.approx(2.75)   # 2, 3 (+ effort), 3, 3
    assert vis["rejection_reasons"] == {"duplicate: same formula as accepted component '…'": 1,
                                        "constant on # states": 1}
    assert list(vis["loader_errors"]) == ["library has no components",
                                          "reads `action`; a PBRS potential must depend on the state only (obs, info)"]
    assert vis["emitter_loader_disagree"] == ["library_visual_s1.json"]
    assert vis["obs_index_counts"]["1"] == 4 and vis["obs_index_counts"]["8"] == 0
    assert vis["copy_flag_rates"]["matches_hand"] is None   # visual files carry no flags
    text = rep["modes"]["text"]
    assert text["copy_flag_rates"]["matches_hand"] == pytest.approx(0.25)
    assert text["component_copy_flag_rates"]["matches_legacy_example"] == 0.0
    assert text["near_copies_of_hand"] == 4                 # identical to hand forward_speed
    assert rep["modes"]["shuffled"]["emitter_loader_disagree"] == ["library_shuffled_s0.json"]
    cmp_vt = rep["comparisons"]["visual_vs_text"]
    assert cmp_vt["libraries"] == [4, 4] and cmp_vt["p_chi2"] < 1e-3
    # Only the two unmixed 4/4 splits of the 8 libraries are as extreme: p ~ 2/70.
    assert cmp_vt["p_perm"] == pytest.approx(2 / 70, abs=0.02)
    sim = rep["similarity"]
    assert sim["text|text"]["mean"] == pytest.approx(1.0) and sim["text|text"]["pairs"] == 6
    assert sim["visual|text"]["mean"] < 0.5
    md = (out / "report.md").read_text()
    assert "NO USABLE LIBRARY" in md and "visual_vs_text" in md and "FLAGGED matches_hand" in md
    assert "- text: sample 1 (`library_text_s1.json`), sample 2" in md and "## Replicate draws" in md


def test_analyze_libraries_reads_real_emitter_output(tmp_path):
    """Contract with src/aux_library.py: analyze its mock-backend output end to end."""
    helpers_path = XQC_DIR / "tests" / "test_aux_library.py"
    if not helpers_path.exists():
        pytest.skip("sota/XQC/tests/test_aux_library.py (emitter test helpers) not present")
    spec = importlib.util.spec_from_file_location("multiaux_emitter_helpers", helpers_path)
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    captures = helpers.make_capture_root(str(tmp_path / "captures"))
    out = tmp_path / "libraries"
    rc = helpers.al.main(helpers.cli_args(captures, out, samples=2))
    assert rc == 0
    assert libs.main(["--library-dir", str(out), "--permutations", "200"]) in (0, 2)
    rep = json.loads((out / "report.json").read_text())
    assert len(rep["samples"]) == 8 and {s["mode"] for s in rep["samples"]} == set(libs.DEFAULT_MODES)
    for sample in rep["samples"]:
        # The emitter's verdict and the training loader's agree on every file.
        assert sample["emitter_usable"] == sample["loader_ok"], sample["file"]
    for mode in libs.DEFAULT_MODES:
        r = rep["modes"][mode]
        assert r["samples"] == 2 and r["component_copy_flag_rates"]["matches_hand"] is not None
        assert (rep["picks"][mode] is not None) == (r["usable"] > 0)


def test_analyze_libraries_rejects_ambiguous_files(library_dir):
    write_library(library_dir / "library_visual_s9.json", [("a", code("0.5"))], mode="visual", sample=1)
    with pytest.raises(libs.LibraryFileError, match="same"):
        libs.analyze(libs.load_samples(str(library_dir), 17, []), ["visual"], 17, 10, 0)
    write_library(library_dir / "lib.json", [("a", code("0.5"))])
    (library_dir / "library_oops.json").write_text(json.dumps({"schema": "aux-reward-library-v1", "components": []}))
    with pytest.raises(libs.LibraryFileError, match="mode"):
        libs.load_samples(str(library_dir), 17, [])


# --------------------------------------------------------------------------- #
# select_parents
# --------------------------------------------------------------------------- #
def make_gene(root, gene_id, ret, env="Walker2d-v5", actor=True, max_steps=500_000, descriptors=True):
    d = root / gene_id
    d.mkdir(parents=True)
    (d / "config.json").write_text(json.dumps({"env": {"name": env}, "max_steps": max_steps}))
    if descriptors:
        (d / "descriptors.json").write_text(json.dumps({"mean_return_per_seed": [ret]}))
    if actor:
        (d / "actor.pkl").write_bytes(b"x")


def test_select_parents(tmp_path):
    runs = tmp_path / "runs"
    for gid, ret in (("g_a", 7000.0), ("g_b", 6900.0), ("g_c", 2500.0), ("g_d", 450.0),
                     ("g_e", 320.0), ("g_f", 120.0), ("g_g", 320.0)):
        make_gene(runs, gid, ret)
    make_gene(runs, "cheetah", 9000.0, env="HalfCheetah-v4")
    make_gene(runs, "no_actor", 8000.0, actor=False)
    make_gene(runs, "short", 9500.0, max_steps=100_000)
    make_gene(runs, "broken", 0.0, descriptors=False)
    out = tmp_path / "stage1"
    assert parents.main(["--runs-root", str(runs), "--out-dir", str(out)]) == 0
    lines = [l.split() for l in (out / "parents.txt").read_text().splitlines()]
    assert [(l[0], l[1]) for l in lines] == [("g_a", "top"), ("g_b", "top"), ("g_e", "bottom"), ("g_g", "bottom")]
    assert lines[0][2] == str((runs / "g_a").resolve())
    rec = json.loads((out / "parents.json").read_text())
    assert rec["max_steps"] == 500_000 and rec["skipped"]["no actor.pkl"] == 1
    assert rec["skipped"]["env is not Walker2d-v5"] == 1 and rec["skipped"]["no usable descriptors.json"] == 1
    assert json.loads((out / "fitness_map.json").read_text()) == {"g_a": 7000.0, "g_b": 6900.0, "g_e": 320.0, "g_g": 320.0}
    # Deterministic: same answer twice. A floor nobody clears fails loudly.
    assert parents.main(["--runs-root", str(runs), "--out-dir", str(out)]) == 0
    assert [l.split()[0] for l in (out / "parents.txt").read_text().splitlines()] == ["g_a", "g_b", "g_e", "g_g"]
    with pytest.raises(SystemExit, match="floor|> 5000"):
        parents.main(["--runs-root", str(runs), "--out-dir", str(out), "--floor", "5000"])
    assert parents.main(["--runs-root", str(runs), "--out-dir", str(out), "--max-steps", "any",
                         "--n-bottom", "1", "--floor", "400"]) == 0
    assert (out / "parents.txt").read_text().split()[0] == "short"


# --------------------------------------------------------------------------- #
# Shell scripts
# --------------------------------------------------------------------------- #
SHELL_SCRIPTS = sorted(p.name for p in SCRIPTS.iterdir() if p.suffix in (".sh", ".sbatch"))


@pytest.mark.parametrize("name", SHELL_SCRIPTS)
def test_shell_syntax(name):
    subprocess.run(["bash", "-n", str(SCRIPTS / name)], check=True)


FAKE_SQUEUE = """#!/usr/bin/env bash
# FAKE_SQUEUE_FAIL=1: fail. "-j <id> -o %L": $FAKE_SQUEUE_LEFT (time left).
# Otherwise: the ids of $FAKE_SQUEUE_JOBS ("id:name ...") whose name is in -n (a comma list).
[ "${FAKE_SQUEUE_FAIL:-0}" = 1 ] && exit 1
case " $* " in *" -j "*) echo "${FAKE_SQUEUE_LEFT:-}"; exit 0 ;; esac
names=""
while [ $# -gt 0 ]; do case "$1" in -n) names="$2"; shift 2 ;; *) shift ;; esac; done
for job in ${FAKE_SQUEUE_JOBS:-}; do
    id="${job%%:*}"; name="${job#*:}"
    if [ -z "$names" ] || [[ ",$names," == *",$name,"* ]]; then echo "$id"; fi
done
"""
# scontrol show job: EndTime=$FAKE_SCONTROL_END, or a failure when it is unset.
FAKE_SCONTROL = """#!/usr/bin/env bash
[ -n "${FAKE_SCONTROL_END:-}" ] || exit 1
echo "JobId=$3 JobName=fake"
echo "   StartTime=2026-01-01T00:00:00 EndTime=$FAKE_SCONTROL_END Deadline=N/A"
"""


@pytest.fixture()
def fake_slurm(tmp_path):
    """sbatch / squeue / scontrol stand-ins: sbatch records ARM, OUTER_SEED, LIBRARY, WEIGHTS and its args.
    nvidia-smi always fails (no GPU here); python runs this interpreter."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text(
        "#!/usr/bin/env bash\n"
        "n=$(( $(cat \"$FAKE_SLURM/count\" 2>/dev/null || echo 1000) + 1 ))\n"
        "echo $n > \"$FAKE_SLURM/count\"\n"
        "printf '%s\\t%s\\t%s\\t%s\\t%s\\t%s\\n' \"$n\" \"${ARM:-}\" \"${OUTER_SEED:-}\" \"${LIBRARY:-}\" \"${WEIGHTS:-}\" \"$*\""
        " >> \"$FAKE_SLURM/calls.tsv\"\n"
        "echo $n\n")
    (bin_dir / "squeue").write_text(FAKE_SQUEUE)
    (bin_dir / "scontrol").write_text(FAKE_SCONTROL)
    (bin_dir / "nvidia-smi").write_text("#!/usr/bin/env bash\nexit 1\n")
    (bin_dir / "python").write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    for f in bin_dir.iterdir():
        f.chmod(0o755)
    root = tmp_path / "multiaux"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", FAKE_SLURM=str(tmp_path),
               MULTIAUX_ROOT=str(root), MULTIAUX_REPO=str(REPO), USER=os.environ.get("USER", "tester"))
    for k in ("TOTAL", "WEIGHTS", "LIBRARY", "ARM", "OUTER_SEEDS", "ARMS", "NUM_SEEDS", "MULTIAUX_SBATCH_EXTRA",
              "SLURM_JOB_ID", "SLURM_JOB_GPUS", "SLURM_GPUS_ON_NODE", "CUDA_VISIBLE_DEVICES", "REQUIRE_GPU",
              "HF_HOME", "MULTIAUX_HF_HOME", "HF_HUB_OFFLINE", "MODEL_ID", "INPUT_FORMAT", "OUT_NAME",
              "EXTRA_DRAWS", "RESUBMITS_LEFT",
              "MODE", "MAX_STEPS", "EVAL_INTERVAL"):
        env.pop(k, None)

    def calls():
        p = tmp_path / "calls.tsv"
        rows = [l.split("\t") for l in p.read_text().splitlines()] if p.exists() else []
        p.unlink(missing_ok=True)
        return rows
    return root, env, calls


def run_script(name, env, *args, scripts=SCRIPTS):
    return subprocess.run(["bash", str(scripts / name), *args], env=env, capture_output=True, text=True)


# A checkout stand-in for running train_arm.sbatch and launch_stage3.sh without
# XQC: the real scripts/multiaux, a stub env.sh, a stub train_xqc.py whose
# behaviour FAKE_TRAIN picks, and stub jax / xqc.envs.multi_aux for the preflight.
FAKE_TRAIN_XQC = r'''
import json, os, signal, sys, time
args = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
run_dir = args["run_dir"]
with open(os.path.join(run_dir, "fake_train_args.json"), "w") as fh:
    json.dump(sys.argv[1:], fh)
with open(os.path.join(run_dir, "fake_train_calls.log"), "a") as fh:
    fh.write(" ".join(sys.argv[1:]) + "\n")
ckpt = os.path.join(run_dir, "checkpoints")
os.makedirs(ckpt, exist_ok=True)


def step():
    p = os.path.join(ckpt, "latest")
    return int(open(p).read().strip().replace("step_", "")) if os.path.exists(p) else 0


def checkpoint_and_exit(*_):
    new_step = step() + 1000
    with open(os.path.join(ckpt, "latest"), "w") as fh:
        fh.write(f"step_{new_step:08d}")
    sys.exit(0)


how = os.environ.get("FAKE_TRAIN", "done")
if how == "done":
    open(os.path.join(run_dir, "DONE"), "w").close()
elif how == "advance":
    checkpoint_and_exit()
elif how == "crash":                       # dies mid-write: an empty checkpoints/latest
    open(os.path.join(ckpt, "latest"), "w").close()
    sys.exit(1)
elif how == "wait":
    signal.signal(signal.SIGTERM, checkpoint_and_exit)
    signal.signal(signal.SIGUSR1, checkpoint_and_exit)
    open(os.path.join(run_dir, "fake_train_waiting"), "w").close()
    time.sleep(60)
    sys.exit(3)
'''
FAKE_JAX = """import os


class _Device:
    def __init__(self, platform):
        self.platform = platform

    def __repr__(self):
        return f"FakeDevice({self.platform})"


def default_backend():
    return os.environ.get("FAKE_JAX_BACKEND", "cpu")


def devices():
    return [_Device(default_backend())]
"""
FAKE_MULTI_AUX = """import json
import numpy as np


class _Component:
    def __init__(self, name):
        self.name = name


def load_library(path, state_only=True):
    with open(path) as fh:
        data = json.load(fh)
    return data, [_Component(c["name"]) for c in data["components"]]


def parse_weights(spec, names, index):
    return np.ones(len(names))
"""
FAKE_CHAIN = """#!/bin/bash
cd "$(dirname "$0")/.."
mkdir -p "$1"
echo "$*" >> "$1/fake_chain_calls.log"
{ echo "servers: 701"; echo "controllers: 801"; } | tee -a "$1/chain_jobs.txt"
"""


@pytest.fixture()
def fake_repo(tmp_path):
    repo = tmp_path / "repo"
    shutil.copytree(SCRIPTS, repo / "scripts" / "multiaux", ignore=shutil.ignore_patterns("__pycache__"))
    xqc = repo / "sota" / "XQC"
    (xqc / "pace").mkdir(parents=True)
    (xqc / "pace" / "env.sh").write_text('export XQC_CODE="$XQC_REPO/sota/XQC"\n')
    (xqc / "train_xqc.py").write_text(FAKE_TRAIN_XQC)
    (xqc / "jax.py").write_text(FAKE_JAX)
    (xqc / "xqc" / "envs").mkdir(parents=True)
    (xqc / "xqc" / "__init__.py").write_text("")
    (xqc / "xqc" / "envs" / "__init__.py").write_text("")
    (xqc / "xqc" / "envs" / "multi_aux.py").write_text(FAKE_MULTI_AUX)
    (repo / "src" / "cfg").mkdir(parents=True)
    (repo / "src" / "make_multiaux_seed.py").write_text("raise SystemExit('stub')\n")
    (repo / "src" / "cfg" / "run_options.py").write_text("MULTI_AUX = 'LLMGE_MULTI_AUX'\n")
    (repo / "scripts" / "llmge_chain.sh").write_text(FAKE_CHAIN)
    return repo


def arm_env(env, repo, **kv):
    """train_arm.sbatch environment on the fake checkout: a control arm unless kv says otherwise."""
    out = dict(env, MULTIAUX_REPO=str(repo), ARM="a", STAGE="s", OUTER_SEED="0", NUM_SEEDS="10",
               RESUBMITS_LEFT="0", FAKE_TRAIN="done")
    out.update(kv)
    return out


def train_args(run):
    return json.loads((run / "fake_train_args.json").read_text())


def test_launch_stage2a(fake_slurm):
    root, env, calls = fake_slurm
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode == 0, r.stderr
    rows = calls()
    assert [(c[1], c[2], c[4]) for c in rows] == [("control", "0", ""), ("hand_t1", "0", "equal:1"),
                                                 ("hand_t3", "0", "equal:3"), ("hand_t10", "0", "equal:10"),
                                                 ("hand_t30", "0", "equal:30")]
    assert rows[0][3] == "" and rows[1][3] == str(HAND)
    assert "--job-name=ma-stage2a-hand_t1-s0" in rows[1][5] and "train_arm.sbatch" in rows[1][5]
    jobs = (root / "stage2a" / "jobs.txt").read_text()
    assert "hand_t30 seed0" in jobs and (root / "stage2a" / "hand_t3" / "seed0" / "jobs.txt").exists()

    # DONE runs are reused; a started run with other settings is refused.
    (root / "stage2a" / "control" / "seed0" / "DONE").write_text("")
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode == 0 and "DONE, reusing" in r.stdout
    assert [c[1] for c in calls()] == ["hand_t1", "hand_t3", "hand_t10", "hand_t30"]
    (root / "stage2a" / "hand_t1" / "seed0" / "run.env").write_text("WEIGHTS=equal:2\n")
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode != 0 and "other weights" in r.stderr

    r = run_script("launch_stage2a.sh", dict(env, OUTER_SEED="5"))
    assert r.returncode != 0 and "multiple of NUM_SEEDS" in r.stderr


def test_launch_stage2b(fake_slurm, tmp_path):
    root, env, calls = fake_slurm
    picks_dir = root / "stage1" / "libraries"
    picks_dir.mkdir(parents=True)
    picks = {}
    for mode in ("visual", "blank", "shuffled", "text"):
        p = picks_dir / f"library_{mode}_s0.json"
        shutil.copy(HAND, p)
        picks[mode] = {"path": str(p), "sample": 0}
    (picks_dir / "report.json").write_text(json.dumps({"picks": picks}))
    r = run_script("launch_stage2b.sh", env, "10")
    assert r.returncode == 0, r.stderr
    rows = calls()
    assert len(rows) == 16 and {c[2] for c in rows} == {"10", "20"}
    weights = {c[1]: c[4] for c in rows}
    assert weights == {"control": "", "hand": "equal:10", "velocity": "equal:2", "dummy": "equal:2",
                       "visual": "equal:10", "blank": "equal:10", "shuffled": "equal:10", "text": "equal:10"}
    assert {c[1]: c[3] for c in rows}["visual"] == picks["visual"]["path"]

    r = run_script("launch_stage2b.sh", dict(env, SINGLE_COMPONENT_WEIGHT="total", MULTIAUX_ROOT=str(tmp_path / "r2"),
                                             PICKS_REPORT=str(picks_dir / "report.json")), "10")
    assert r.returncode == 0, r.stderr
    assert {c[1]: c[4] for c in calls()}["velocity"] == "equal:10"

    picks["shuffled"] = None
    (picks_dir / "report.json").write_text(json.dumps({"picks": picks}))
    r = run_script("launch_stage2b.sh", dict(env, MULTIAUX_ROOT=str(tmp_path / "r3"),
                                             PICKS_REPORT=str(picks_dir / "report.json")), "10")
    assert r.returncode != 0 and "no usable shuffled" in r.stderr
    r = run_script("launch_stage2b.sh", dict(env, MULTIAUX_ROOT=str(tmp_path / "r3"), SKIP_MISSING_PICKS="1",
                                             PICKS_REPORT=str(picks_dir / "report.json")), "10")
    assert r.returncode == 0 and "shuffled" not in {c[1] for c in calls()}
    r = run_script("launch_stage2b.sh", dict(env, OUTER_SEEDS="0 5"), "10")
    assert r.returncode != 0 and "multiple of NUM_SEEDS" in r.stderr
    assert run_script("launch_stage2b.sh", env).returncode != 0          # TOTAL required


def test_launch_stage3_requires_the_stage2_gate(fake_slurm):
    root, env, calls = fake_slurm
    env = dict(env, TOTAL="10")
    r = run_script("launch_stage3.sh", env, "ma_run", "1", "1")
    assert r.returncode != 0 and "analyze Stage 2b first" in r.stderr
    (root / "stage2b").mkdir(parents=True)
    (root / "stage2b" / "report.json").write_text(json.dumps({"decisions": {"stage3_gate": {"passed": False}}}))
    r = run_script("launch_stage3.sh", env, "ma_run", "1", "1")
    assert r.returncode != 0 and "gate not passed" in r.stderr
    r = run_script("launch_stage3.sh", dict(env, TOTAL="ten"), "ma_run", "1", "1")
    assert r.returncode != 0 and "bad TOTAL" in r.stderr
    assert not (REPO / "ma_run").exists() and not calls()


@pytest.mark.parametrize("overrides, message", [
    ({"OUTER_SEED": "5"}, "not a multiple of NUM_SEEDS"),
    ({"WEIGHTS": "equal:3"}, "without a LIBRARY"),
    ({"LIBRARY": str(HAND)}, "neither WEIGHTS nor TOTAL"),
    ({"LIBRARY": "/nonexistent.json", "WEIGHTS": "equal:1"}, "does not exist"),
    ({"MODE": "shaped"}, "pbrs or bonus"),
])
def test_train_arm_rejects_misconfiguration(fake_slurm, overrides, message):
    root, env, _ = fake_slurm
    env = {**env, "ARM": "a", "STAGE": "s", "OUTER_SEED": "0", "NUM_SEEDS": "10", **overrides}
    r = run_script("train_arm.sbatch", env)
    assert r.returncode == 1 and message in r.stderr, r.stderr
    assert not (root / "s").exists()


def test_gpu_jobs_run_on_nvidia_nodes_only():
    for name in ("train_arm.sbatch", "capture.sbatch"):
        assert "#SBATCH -C nvidia-gpu" in (SCRIPTS / name).read_text().splitlines(), name


@pytest.mark.parametrize("env_vars, allocated", [
    ({}, False), ({"SLURM_JOB_GPUS": "0"}, True), ({"SLURM_GPUS_ON_NODE": "1"}, True),
    ({"SLURM_GPUS_ON_NODE": "0"}, False), ({"CUDA_VISIBLE_DEVICES": "0"}, True),
    ({"CUDA_VISIBLE_DEVICES": ""}, False), ({"CUDA_VISIBLE_DEVICES": "-1"}, False),
    ({"CUDA_VISIBLE_DEVICES": "NoDevFiles"}, False)])
def test_ma_gpu_allocated(fake_slurm, env_vars, allocated):
    _, env, _ = fake_slurm
    r = subprocess.run(["bash", "-c", f'source "{SCRIPTS}/common.sh"; ma_gpu_allocated'], env=dict(env, **env_vars))
    assert (r.returncode == 0) is allocated


def test_train_arm_require_gpu_auto_follows_the_allocation(fake_slurm, fake_repo):
    """A GPU allocation on a node where JAX only finds the CPU (an AMD node) fails the
    preflight instead of training on the CPU; nvidia-smi is absent here throughout."""
    root, env, _ = fake_slurm
    scripts = fake_repo / "scripts" / "multiaux"
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM="amd", SLURM_JOB_GPUS="0", FAKE_JAX_BACKEND="cpu"),
                   scripts=scripts)
    assert r.returncode == 1, r.stdout + r.stderr
    assert "REQUIRE_GPU=auto -> 1 (Slurm GPU allocation: 1" in r.stdout
    assert "although a GPU was allocated" in r.stdout and "preflight failed" in r.stdout
    assert not (root / "s" / "amd" / "seed0" / "fake_train_args.json").exists()
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM="nv", CUDA_VISIBLE_DEVICES="0", FAKE_JAX_BACKEND="gpu"),
                   scripts=scripts)
    assert r.returncode == 0 and "[preflight] JAX backend gpu" in r.stdout and (root / "s" / "nv" / "seed0" / "DONE").exists()
    # No GPU in the allocation: auto -> 0, no JAX check. An explicit 0 overrides an allocation.
    for arm, extra in (("cpu", {}), ("forced", {"REQUIRE_GPU": "0", "SLURM_JOB_GPUS": "0"})):
        r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM=arm, FAKE_JAX_BACKEND="cpu", **extra), scripts=scripts)
        assert r.returncode == 0 and "-> 0" in r.stdout and "JAX backend" not in r.stdout, r.stdout
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM="bad", REQUIRE_GPU="yes"), scripts=scripts)
    assert r.returncode == 1 and "expected auto, 0 or 1" in r.stderr and not (root / "s" / "bad").exists()


@pytest.mark.parametrize("require_gpu", [None, "1"])
def test_train_arm_resubmit_passes_the_original_require_gpu(fake_slurm, fake_repo, require_gpu):
    root, env, calls = fake_slurm
    extra = {} if require_gpu is None else {"REQUIRE_GPU": require_gpu}
    e = arm_env(env, fake_repo, SLURM_JOB_ID="4242", SLURM_JOB_GPUS="0", FAKE_JAX_BACKEND="gpu",
                FAKE_TRAIN="advance", RESUBMITS_LEFT="2", FAKE_SQUEUE_LEFT="2:00:00", **extra)
    r = run_script("train_arm.sbatch", e, scripts=fake_repo / "scripts" / "multiaux")
    assert r.returncode == 0, r.stdout + r.stderr
    rows = calls()
    # auto stays auto: the next job resolves it on its own node.
    assert len(rows) == 1 and f"--export=ALL,RESUBMITS_LEFT=1,REQUIRE_GPU={require_gpu or 'auto'} " in rows[0][5] + " "
    assert "max_runtime_s=7080" in train_args(root / "s" / "a" / "seed0")     # squeue %L 2:00:00 = 7200 s


@pytest.mark.parametrize("sig, resubmits", [(signal.SIGTERM, 0), (signal.SIGUSR1, 1)])
def test_train_arm_sigterm_stops_the_chain(fake_slurm, fake_repo, sig, resubmits):
    """scancel (TERM) checkpoints and stops the arm; USR1 (wall limit ahead) checkpoints and resubmits."""
    root, env, calls = fake_slurm
    run = root / "s" / "a" / "seed0"
    e = arm_env(env, fake_repo, SLURM_JOB_ID="4242", FAKE_TRAIN="wait", RESUBMITS_LEFT="2", FAKE_SQUEUE_LEFT="2:00:00")
    proc = subprocess.Popen(["bash", str(fake_repo / "scripts" / "multiaux" / "train_arm.sbatch")], env=e,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        deadline = time.time() + 30
        while not (run / "fake_train_waiting").exists():
            assert proc.poll() is None, proc.communicate()
            assert time.time() < deadline, "fake training never started"
            time.sleep(0.05)
        proc.send_signal(sig)
        out, err = proc.communicate(timeout=30)
    finally:
        if proc.poll() is None:
            proc.kill()
    history = (run / "history.log").read_text()
    assert f"received {sig.name[3:]}, forwarding" in history, out + err
    assert "checkpoint step 0 -> 1000" in history
    assert len(calls()) == resubmits
    if sig == signal.SIGTERM:
        assert proc.returncode == 143
        assert "STOPPED: SIGTERM" in history and "not resubmitting; rerun the launcher to continue" in history
    else:
        assert proc.returncode == 0 and "resubmitted as job" in history and "STOPPED" not in history


def test_train_arm_crash_with_unreadable_checkpoint_is_not_progress(fake_slurm, fake_repo):
    root, env, calls = fake_slurm
    e = arm_env(env, fake_repo, SLURM_JOB_ID="4242", FAKE_TRAIN="crash", RESUBMITS_LEFT="2", FAKE_SQUEUE_LEFT="2:00:00")
    r = run_script("train_arm.sbatch", e, scripts=fake_repo / "scripts" / "multiaux")
    assert r.returncode == 1 and "STOPPED: no progress (rc=1" in r.stdout and not calls()
    assert "integer expected" not in r.stderr


def test_train_arm_time_left_falls_back_to_scontrol(fake_slurm, fake_repo):
    root, env, _ = fake_slurm
    scripts = fake_repo / "scripts" / "multiaux"
    end = (datetime.now() + timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%S")
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM="sc", SLURM_JOB_ID="4242", FAKE_SQUEUE_LEFT="",
                                               FAKE_SCONTROL_END=end), scripts=scripts)
    assert r.returncode == 0, r.stdout + r.stderr
    limit = [int(a.split("=")[1]) for a in train_args(root / "s" / "sc" / "seed0") if a.startswith("max_runtime_s=")]
    assert len(limit) == 1 and 7200 - 120 - 60 <= limit[0] <= 7200 - 120
    # Neither squeue nor scontrol answers: no max_runtime_s at all (never 60 s), USR1 stops the job.
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, ARM="none", SLURM_JOB_ID="4242", FAKE_SQUEUE_FAIL="1"),
                   scripts=scripts)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not any(a.startswith("max_runtime_s") for a in train_args(root / "s" / "none" / "seed0"))
    assert "relying on USR1" in (root / "s" / "none" / "seed0" / "history.log").read_text()


def test_train_arm_checks_identity_before_done(fake_slurm, fake_repo, tmp_path):
    root, env, _ = fake_slurm
    scripts = fake_repo / "scripts" / "multiaux"
    run = root / "s" / "a" / "seed0"
    lib = tmp_path / "lib.json"
    shutil.copy(HAND, lib)
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, LIBRARY=str(lib), WEIGHTS="equal:10"), scripts=scripts)
    assert r.returncode == 0 and (run / "DONE").exists(), r.stdout + r.stderr
    assert f"LIB_SHA={sha256(lib)}" in (run / "run.env").read_text()
    # A DONE run is no excuse: other weights are refused, not waved through as "nothing to do".
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, LIBRARY=str(lib), WEIGHTS="equal:3"), scripts=scripts)
    assert r.returncode == 1 and "settings changed" in r.stdout and "DONE already present" not in r.stdout
    r = run_script("train_arm.sbatch", arm_env(env, fake_repo, LIBRARY=str(lib), WEIGHTS="equal:10"), scripts=scripts)
    assert r.returncode == 0 and "DONE already present" in r.stdout


def test_train_arm_restarts_from_the_frozen_library(fake_slurm, fake_repo, tmp_path):
    root, env, _ = fake_slurm
    scripts = fake_repo / "scripts" / "multiaux"
    run = root / "s" / "a" / "seed0"
    lib = tmp_path / "lib.json"
    shutil.copy(HAND, lib)
    e = arm_env(env, fake_repo, LIBRARY=str(lib), WEIGHTS="equal:10", FAKE_TRAIN="advance")
    r = run_script("train_arm.sbatch", e, scripts=scripts)
    assert r.returncode == 1 and "no resubmits left" in r.stdout, r.stdout + r.stderr   # RESUBMITS_LEFT=0
    frozen = sha256(run / "library.json")
    lib.unlink()                                       # the source moved away
    r = run_script("train_arm.sbatch", e, scripts=scripts)
    assert "no longer exists; training continues from the frozen copy" in r.stdout and "no resubmits left" in r.stdout
    lib.write_text(json.dumps(dict(json.loads(HAND.read_text()), note="edited later")))   # the source changed
    r = run_script("train_arm.sbatch", e, scripts=scripts)
    assert "changed since this run started" in r.stdout and "no resubmits left" in r.stdout
    assert len((run / "fake_train_calls.log").read_text().splitlines()) == 3
    assert sha256(run / "library.json") == frozen
    # The frozen copy itself no longer matches run.env's LIB_SHA: refused.
    (run / "library.json").write_text(lib.read_text())
    r = run_script("train_arm.sbatch", e, scripts=scripts)
    assert r.returncode == 1 and "settings changed" in r.stdout
    assert len((run / "fake_train_calls.log").read_text().splitlines()) == 3


def run_env_text(**kv):
    """A run.env identity block as train_arm.sbatch writes it (printf %q: '' for empty)."""
    return "# identity begin\n" + "".join(f"{k}={v or chr(39) * 2}\n" for k, v in kv.items()) + "# identity end\n"


def test_launch_reuses_done_runs_only_with_their_settings(fake_slurm, tmp_path):
    root, env, calls = fake_slurm
    budget = {"NUM_SEEDS": "10", "MAX_STEPS": "300000", "EVAL_INTERVAL": "25000"}
    hand_sha = sha256(HAND)
    for arm, w in (("control", ""), ("hand_t1", "equal:1"), ("hand_t3", "equal:3"), ("hand_t10", "equal:10"),
                   ("hand_t30", "equal:30")):
        run = root / "stage2a" / arm / "seed0"
        run.mkdir(parents=True)
        (run / "run.env").write_text(run_env_text(WEIGHTS=w, LIB_SHA=hand_sha if w else "", AUX_MODE="pbrs" if w else "",
                                                  **budget))
        (run / "DONE").write_text("")
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode == 0, r.stderr
    assert r.stdout.count("DONE, reusing") == 5 and not calls()
    t3 = root / "stage2a" / "hand_t3" / "seed0" / "run.env"
    t3.write_text(run_env_text(WEIGHTS="equal:2", LIB_SHA=hand_sha, AUX_MODE="pbrs", **budget))
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode != 0 and "other weights" in r.stderr and "WEIGHTS: run.env equal:2, now equal:3" in r.stderr
    assert "hand_t3" not in r.stdout and not calls()
    t3.write_text(run_env_text(WEIGHTS="equal:3", LIB_SHA=hand_sha, AUX_MODE="pbrs", **dict(budget, MAX_STEPS="100000")))
    r = run_script("launch_stage2a.sh", env)
    assert r.returncode != 0 and "MAX_STEPS: run.env 100000, now 300000" in r.stderr
    # A started run whose source library moved is checked against its frozen copy, not refused.
    run = tmp_path / "moved" / "seed0"
    run.mkdir(parents=True)
    shutil.copy(HAND, run / "library.json")
    (run / "run.env").write_text(run_env_text(WEIGHTS="equal:10", LIB_SHA=hand_sha, AUX_MODE="pbrs", **budget))
    check = f'source "{SCRIPTS}/common.sh"; NUM_SEEDS=10 MAX_STEPS=300000 EVAL_INTERVAL=25000; ' \
            f'ma_check_run_env "{run}" /gone/library.json equal:10'
    r = subprocess.run(["bash", "-c", check], env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "is gone; checking" in r.stderr, r.stderr


def stage1_root(root):
    s1 = root / "stage1"
    s1.mkdir(parents=True)
    (s1 / "parents.txt").write_text("g_a top /x\ng_b top /x\ng_c bottom /x\ng_d bottom /x\n")
    (s1 / "fitness_map.json").write_text("{}")
    return s1


def hf_cache(path, model="google/gemma-3-27b-it"):
    snap = path / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / "0123abcd"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    return path


def test_launch_stage1_preflight_and_dependencies(fake_slurm, tmp_path):
    root, env, calls = fake_slurm
    stage1_root(root)
    empty = tmp_path / "empty_hf"
    empty.mkdir()
    hf = hf_cache(tmp_path / "hf")
    # Offline and no snapshot where the job will look (MULTIAUX_HF_HOME; the shell's HF_HOME does not count).
    r = run_script("launch_stage1.sh", dict(env, HF_HOME=str(hf), MULTIAUX_HF_HOME=str(empty)))
    assert r.returncode != 0 and "has no snapshot of google/gemma-3-27b-it" in r.stderr and not calls()
    r = run_script("launch_stage1.sh", dict(env, HF_HOME=str(empty), MULTIAUX_HF_HOME=str(hf)))
    assert r.returncode == 0, r.stderr
    cap, emit = calls()
    assert "--job-name=ma-capture" in cap[5] and "capture.sbatch" in cap[5]
    assert f"--dependency=afterok:{cap[0]}" in emit[5] and "--kill-on-invalid-dep=yes" in emit[5]
    assert "--job-name=ma-emit" in emit[5]
    # A relaunch while this stage's capture or emit job is queued or running is refused.
    for job in (f"{cap[0]}:ma-capture", f"{emit[0]}:ma-emit"):
        r = run_script("launch_stage1.sh", dict(env, MULTIAUX_HF_HOME=str(hf), FAKE_SQUEUE_JOBS=f"{job} 77:other"))
        assert r.returncode != 0 and f"job(s) {job.split(':')[0]} still queued or running" in r.stderr
        assert not calls()
    # Online loading needs no local snapshot.
    r = run_script("launch_stage1.sh", dict(env, MULTIAUX_HF_HOME=str(empty), HF_HUB_OFFLINE="0",
                                            FAKE_SQUEUE_JOBS="77:other"))
    assert r.returncode == 0, r.stderr
    assert len(calls()) == 2


def test_emit_ignores_the_shell_hf_home(fake_slurm, tmp_path):
    root, env, _ = fake_slurm
    s1 = stage1_root(root)
    for gene in ("g_a", "g_b", "g_c", "g_d"):
        (s1 / "captures" / gene).mkdir(parents=True)
        (s1 / "captures" / gene / "manifest.json").write_text("{}")
        (s1 / "captures" / gene / "states.npz").write_text("")
    empty = tmp_path / "empty_hf"
    empty.mkdir()
    # env.sh's HF_HOME in the submitting shell has the model; MULTIAUX_HF_HOME (what the job uses) does not.
    r = run_script("emit.sbatch", dict(env, HF_HOME=str(hf_cache(tmp_path / "hf")), MULTIAUX_HF_HOME=str(empty)))
    assert r.returncode != 0 and f"{empty}/hub has no snapshot of google/gemma-3-27b-it" in r.stderr, r.stderr


def test_launch_stage3_refuses_while_its_chain_runs(fake_slurm, fake_repo):
    root, env, _ = fake_slurm
    (root / "stage2b").mkdir(parents=True)
    (root / "stage2b" / "report.json").write_text(json.dumps({"decisions": {"stage3_gate": {"passed": True}}}))
    run = fake_repo / "ma_run"
    run.mkdir()
    (run / "network_multiaux_seed.py").write_text("# seed gene\n")
    (run / "chain_jobs.txt").write_text("# earlier launch\nservers: 501\ncontrollers: 601 602\n")
    e = dict(env, MULTIAUX_REPO=str(fake_repo), TOTAL="10", LIBRARY=str(HAND))
    scripts = fake_repo / "scripts" / "multiaux"
    r = run_script("launch_stage3.sh", dict(e, FAKE_SQUEUE_JOBS="602:run.sh 9:other"), "ma_run", "1", "1", scripts=scripts)
    assert r.returncode != 0 and "still has queued or running jobs: 602" in r.stderr
    r = run_script("launch_stage3.sh", dict(e, FAKE_SQUEUE_FAIL="1"), "ma_run", "1", "1", scripts=scripts)
    assert r.returncode != 0 and "squeue failed" in r.stderr
    assert not (run / "fake_chain_calls.log").exists()
    # Every recorded job finished (not in squeue): the relaunch goes ahead.
    r = run_script("launch_stage3.sh", dict(e, FAKE_SQUEUE_JOBS="9:other"), "ma_run", "1", "1", scripts=scripts)
    assert r.returncode == 0, r.stderr
    assert (run / "fake_chain_calls.log").read_text().split() == ["ma_run", "1", "1"]
    # The new chain's ids are recorded too: relaunching while they run is refused.
    r = run_script("launch_stage3.sh", dict(e, FAKE_SQUEUE_JOBS="801:run.sh"), "ma_run", "1", "1", scripts=scripts)
    assert r.returncode != 0 and "still has queued or running jobs: 801" in r.stderr
    assert len((run / "fake_chain_calls.log").read_text().splitlines()) == 1


def test_launch_stage2b_library_replicates(fake_slurm, tmp_path):
    import re
    root, env, calls = fake_slurm
    lib_dir = root / "stage1" / "libraries"
    lib_dir.mkdir(parents=True)
    path = {}
    for mode in ("visual", "blank", "shuffled", "text"):
        for k in range(4):
            path[mode, k] = lib_dir / f"library_{mode}_s{k}.json"
            shutil.copy(HAND, path[mode, k])
    picks = {m: {"path": str(path[m, 0]), "sample": 0} for m in ("visual", "blank", "shuffled", "text")}
    reps = {"visual": [{"sample": 1, "path": str(path["visual", 1])}, {"sample": 3, "path": str(path["visual", 3])}],
            "text": [{"sample": 2, "path": str(path["text", 2])}],
            "blank": [{"sample": 1, "path": str(path["blank", 1])}]}
    (lib_dir / "report.json").write_text(json.dumps({"picks": picks, "replicates": reps}))
    r = run_script("launch_stage2b.sh", env, "10")
    assert r.returncode == 0, r.stderr
    rows = calls()
    is_rep = lambda c: re.fullmatch(r"[a-z]+_s\d+", c[1]) is not None  # noqa: E731
    assert len([c for c in rows if not is_rep(c)]) == 16
    # visual and text only (not blank), first outer seed only, same weights as the picks.
    assert [(c[1], c[2], c[3], c[4]) for c in rows if is_rep(c)] == [
        ("visual_s1", "10", str(path["visual", 1]), "equal:10"), ("visual_s3", "10", str(path["visual", 3]), "equal:10"),
        ("text_s2", "10", str(path["text", 2]), "equal:10")]
    assert "only 1 usable text libraries besides the pick (EXTRA_DRAWS=2)" in r.stderr
    assert "replicates=[visual_s1 visual_s3 text_s2] on outer 10" in (root / "stage2b" / "jobs.txt").read_text()
    # A report without "replicates" (older analyze_libraries.py): usable samples by index, the pick left out.
    samples = [{"mode": m, "sample": k, "usable": not (m == "visual" and k == 1), "path": str(path[m, k])}
               for m in ("visual", "text") for k in range(4)]
    (tmp_path / "old_report.json").write_text(json.dumps({"picks": picks, "samples": samples}))
    r = run_script("launch_stage2b.sh", dict(env, MULTIAUX_ROOT=str(tmp_path / "r2"), EXTRA_DRAWS="1",
                                             PICKS_REPORT=str(tmp_path / "old_report.json")), "10")
    assert r.returncode == 0, r.stderr
    assert [c[1] for c in calls() if is_rep(c)] == ["visual_s2", "text_s1"]
    r = run_script("launch_stage2b.sh", dict(env, MULTIAUX_ROOT=str(tmp_path / "r3"), EXTRA_DRAWS="0",
                                             PICKS_REPORT=str(lib_dir / "report.json")), "10")
    assert r.returncode == 0 and len(calls()) == 16


# --------------------------------------------------------------------------- #
# probe_components
# --------------------------------------------------------------------------- #
def tiny_run_dir(path, num_seeds=2, seed=0):
    """A run dir with config.json and a freshly initialized (untrained) actor.pkl."""
    from omegaconf import OmegaConf
    from xqc.agents.xqc.xqc_learner import XQCLearner
    from xqc.envs.envs import make_env

    agent_cfg = OmegaConf.merge(OmegaConf.load(XQC_DIR / "conf/agent/base_agent.yaml"),
                                {k: v for k, v in OmegaConf.to_container(OmegaConf.load(XQC_DIR / "conf/agent/xqc.yaml")).items()
                                 if k != "defaults"})
    agent_cfg = OmegaConf.to_container(agent_cfg)
    agent_cfg.update(hidden_dims_actor=[16, 16], hidden_dims_critic=[16, 16])
    cfg = {"seed": seed, "num_seeds": num_seeds, "max_steps": 1000, "updates_per_step": 2, "agent": agent_cfg,
           "env": {"name": "Walker2d-v5", "benchmark": "mujoco", "action_repeat": 1}}
    path.mkdir(parents=True)
    (path / "config.json").write_text(json.dumps(cfg))
    env = make_env("Walker2d-v5", seed=0, aux_reward=False)
    kwargs = dict(agent_cfg, seed=seed, num_seeds=num_seeds, updates_per_step=2, num_interactions=1000,
                  observations=env.observation_space.sample()[None], actions=env.action_space.sample()[None])
    env.close()
    agent = XQCLearner(**kwargs)
    import jax
    with open(path / "actor.pkl", "wb") as fh:
        pickle.dump({"params": jax.device_get(agent.actor.params),
                     "batch_stats": jax.device_get(agent.actor.batch_stats), "env_step": 1000}, fh)
    return path


@pytest.fixture(scope="module")
def tiny_run(tmp_path_factory):
    return tiny_run_dir(tmp_path_factory.mktemp("probe") / "arm" / "seed0")


def test_probe_components_tiny_run(tiny_run):
    import probe_components as pc
    spec = f"hand={HAND},{LIB_DIR / 'velocity_walker2d.json'}"
    assert pc.main([str(tiny_run), "--libraries", spec, "--episodes", "2", "--max-steps", "25"]) == 0
    probe = json.loads((tiny_run / "probe.json").read_text())
    assert probe["seeds"] == [0, 1] and probe["episodes"] == 2 and probe["actor"]["env_step"] == 1000
    assert len(probe["returns"]) == 2 and all(len(r) == 2 for r in probe["returns"])
    assert all(0 < n <= 25 for row in probe["episode_lengths"] for n in row)
    hand = probe["libraries"]["hand"]
    assert hand["sha256"] == sha256(HAND)
    assert set(hand["components"]) == {"upright", "height_margin", "forward_speed", "leg_alternation", "steady_pitch"}
    for vals in hand["components"].values():
        assert len(vals) == 2 and all(v is not None and 0.0 <= v <= 1.0 for v in vals)
    assert all(f == 0.0 for fails in hand["fail_rate"].values() for f in fails)
    assert set(probe["libraries"]) == {"hand", "velocity_walker2d"}
    # Deterministic rollouts: a forced re-probe gives the same numbers; an unchanged one is skipped.
    assert pc.main([str(tiny_run), "--libraries", spec, "--episodes", "2", "--max-steps", "25", "--force"]) == 0
    again = json.loads((tiny_run / "probe.json").read_text())
    assert again["returns"] == probe["returns"] and again["libraries"] == probe["libraries"]
    mtime = (tiny_run / "probe.json").stat().st_mtime_ns
    assert pc.main([str(tiny_run), "--libraries", spec, "--episodes", "2", "--max-steps", "25"]) == 0
    assert (tiny_run / "probe.json").stat().st_mtime_ns == mtime


def test_probe_prefers_actor_over_stale_checkpoint(tiny_run, monkeypatch):
    """A periodic checkpoint left in the run dir must not replace the final actor."""
    import capture_xqc_rollout
    import probe_components as pc
    calls = {}
    real = capture_xqc_rollout.build_agent_from_run_dir

    def fake_build(run_dir, env_name):
        agent, n = real(run_dir, env_name)
        calls["before"] = np.asarray(next(iter(_leaves(agent.actor.params)))).copy()
        # Pretend the loader picked an older checkpoint: scramble the actor.
        import jax
        agent.actor = agent.actor.replace(params=jax.tree_util.tree_map(lambda x: x * 0 + 0.123, agent.actor.params))
        return agent, n
    monkeypatch.setattr(capture_xqc_rollout, "build_agent_from_run_dir", fake_build)
    agent, n, actor = pc.load_final_agent(tiny_run, "Walker2d-v5")
    assert n == 2 and actor["env_step"] == 1000
    assert np.allclose(np.asarray(next(iter(_leaves(agent.actor.params)))), calls["before"])


def _leaves(tree):
    import jax
    return jax.tree_util.tree_leaves(tree)


def test_probe_requires_actor(tmp_path):
    import probe_components as pc
    (tmp_path / "run").mkdir()
    (tmp_path / "run" / "config.json").write_text(json.dumps({"env": {"name": "Walker2d-v5"}, "seed": 0}))
    assert pc.main([str(tmp_path / "run"), "--libraries", str(HAND)]) == 1


@pytest.mark.skipif(not (SMOKE_RUN / "actor.pkl").exists(),
                    reason=f"no finished smoke run at {SMOKE_RUN} (actor.pkl appears when it reaches max_steps)")
def test_probe_components_smoke_run(tmp_path):
    import probe_components as pc
    run = tmp_path / "smoke"
    shutil.copytree(SMOKE_RUN, run, ignore=shutil.ignore_patterns("checkpoints", "hydra", "wandb"))
    assert pc.main([str(run), "--libraries", str(HAND), "--episodes", "1", "--max-steps", "50"]) == 0
    probe = json.loads((run / "probe.json").read_text())
    cfg = json.loads((run / "config.json").read_text())
    assert len(probe["seeds"]) == cfg["num_seeds"]
    assert all(v is not None for vals in probe["libraries"]["hand_walker2d"]["components"].values() for v in vals)


# --------------------------------------------------------------------------- #
# End to end (opt-in): train_arm.sbatch -> probe -> analyze_screen
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(os.environ.get("MULTIAUX_E2E") != "1", reason="set MULTIAUX_E2E=1 (trains two tiny XQC runs on the CPU)")
def test_train_arm_end_to_end(fake_slurm, tmp_path):
    root, env, _ = fake_slurm
    env = dict(env, STAGE="e2e", OUTER_SEED="0", NUM_SEEDS="2", MAX_STEPS="400", EVAL_INTERVAL="200",
               EVAL_EPISODES="1", CHECKPOINT_INTERVAL="200", RESUBMITS_LEFT="0", REQUIRE_GPU="0",
               XQC_BASE=str(tmp_path / "xqcbase"), XQC_VENV=str(Path(sys.executable).parents[1]),
               MUJOCO_GL="disable", JAX_PLATFORMS="cpu",
               EXTRA_OVERRIDES="start_training=100 batch_size=32 replay_buffer_size=2000 "
                               "agent.hidden_dims_actor=[16,16] agent.hidden_dims_critic=[16,16] "
                               "hydra.job.env_set.MUJOCO_GL=disable")
    for arm, lib, weights in (("control", "", ""), ("hand", str(HAND), "equal:10")):
        r = run_script("train_arm.sbatch", dict(env, ARM=arm, LIBRARY=lib, WEIGHTS=weights))
        run = root / "e2e" / arm / "seed0"
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
        assert (run / "DONE").exists() and (run / "actor.pkl").exists() and not (run / "checkpoints").exists()
        assert "LIB_SHA=" in (run / "run.env").read_text()
        assert (run / "aux_audit.json").exists() == bool(lib)
    # Restarting a DONE run is a no-op; changing its weights is refused.
    r = run_script("train_arm.sbatch", dict(env, ARM="hand", LIBRARY=str(HAND), WEIGHTS="equal:10"))
    assert r.returncode == 0 and "DONE already present" in r.stdout
    (root / "e2e" / "hand" / "seed0" / "DONE").rename(root / "e2e" / "hand" / "seed0" / "DONE.bak")
    r = run_script("train_arm.sbatch", dict(env, ARM="hand", LIBRARY=str(HAND), WEIGHTS="equal:3"))
    assert r.returncode == 1 and "settings changed" in r.stdout
    (root / "e2e" / "hand" / "seed0" / "DONE.bak").rename(root / "e2e" / "hand" / "seed0" / "DONE")

    import probe_components as pc
    runs = [str(root / "e2e" / a / "seed0") for a in ("control", "hand")]
    assert pc.main(runs + ["--libraries", f"hand={root / 'e2e' / 'hand' / 'seed0' / 'library.json'}",
                           "--episodes", "1", "--max-steps", "50"]) == 0
    res, _, des = screen.analyze(str(root / "e2e"), "control", [], "visual", [], [], "")
    assert des["grid"] == [1, 200, 400]
    assert res["vs_control"]["hand"]["pairs_complete"] == 2
    assert res["mechanism"]["hand"]["hand"]["own_library"] is True
    assert res["shaping"]["hand"]["weight_total"] == [10.0]


@pytest.mark.skipif(os.environ.get("MULTIAUX_E2E") != "1", reason="set MULTIAUX_E2E=1 (trains a tiny XQC run on the CPU)")
def test_train_arm_resubmits_after_progress(fake_slurm, tmp_path):
    """Out of wall time with a newer checkpoint: the job resubmits itself, one resubmit fewer."""
    root, env, calls = fake_slurm
    env = dict(env, ARM="resub", STAGE="e2e", OUTER_SEED="0", NUM_SEEDS="2", MAX_STEPS="200000",
               EVAL_INTERVAL="100000", EVAL_EPISODES="1", CHECKPOINT_INTERVAL="100000", RESUBMITS_LEFT="2",
               REQUIRE_GPU="0", SLURM_JOB_ID="4242", FAKE_SQUEUE_LEFT="1:05",   # 65 s left -> max_runtime_s=60
               XQC_BASE=str(tmp_path / "xqcbase"), XQC_VENV=str(Path(sys.executable).parents[1]),
               MUJOCO_GL="disable", JAX_PLATFORMS="cpu", LIBRARY="", WEIGHTS="",
               EXTRA_OVERRIDES="start_training=100 batch_size=32 replay_buffer_size=2000 "
                               "agent.hidden_dims_actor=[16,16] agent.hidden_dims_critic=[16,16] "
                               "hydra.job.env_set.MUJOCO_GL=disable")
    r = run_script("train_arm.sbatch", env)
    run = root / "e2e" / "resub" / "seed0"
    history = (run / "history.log").read_text()
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert not (run / "DONE").exists() and (run / "checkpoints" / "latest").exists()
    rows = calls()
    assert len(rows) == 1 and "--export=ALL,RESUBMITS_LEFT=1" in rows[0][5]
    assert "--job-name=ma-e2e-resub-s0" in rows[0][5] and "resubmitted as job" in history
    assert (run / "jobs.txt").read_text().split() == [rows[0][0]]
    assert (root / "e2e" / "jobs.txt").read_text().count("resubmitted by 4242") == 1


def test_component_contrast_alignment():
    import importlib.util as _u
    spec = _u.spec_from_file_location("al_mod", os.path.join(REPO, "scripts", "multiaux", "analyze_libraries.py"))
    al_mod = _u.module_from_spec(spec)
    spec.loader.exec_module(al_mod)
    roles = {"P1": "top", "P2": "top", "P3": "bottom", "P4": "bottom"}
    good = {"stats": {"std": 0.2, "parent_means": {"P1": 0.8, "P2": 0.6, "P3": 0.2, "P4": 0.2}}}
    bad = {"stats": {"std": 0.5, "parent_means": {"P1": 0.1, "P2": 0.1, "P3": 0.6, "P4": 0.6}}}
    c = al_mod.component_contrast(good, roles)
    assert c["aligned"] and c["effect"] == pytest.approx((0.7 - 0.2) / 0.2)
    assert al_mod.component_contrast(bad, roles)["aligned"] is False
    assert al_mod.component_contrast({"stats": {"synthetic": True, "parent_means": good["stats"]["parent_means"]}}, roles) is None
    assert al_mod.component_contrast({"stats": {}}, roles) is None
    t = al_mod._mean_diff_permutation([1.0, 1.0, 0.8], [0.2, 0.0, 0.4], 2000, 0)
    assert t["diff"] == pytest.approx(0.7333, abs=1e-3) and t["p_perm"] < 0.2
    assert al_mod._mean_diff_permutation([], [0.1], 10, 0)["p_perm"] is None
