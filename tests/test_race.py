"""Race probe: pure helpers, pair selection, the full mock pipeline, and the statistics."""
import csv
import json
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for sub in ("src", "analysis", "scripts/video_vlm"):
    sys.path.insert(0, os.path.join(ROOT, sub))

import race_clips as rc  # noqa: E402
import race_stats as rs  # noqa: E402


# ---- helpers ---------------------------------------------------------------- #
def test_window_steps_and_speed():
    assert rc.window_steps(100, 4, 2) == [100, 102, 104, 106]
    # 16 frames, stride 2, dt 0.05 -> 30 steps = 1.5 s between first and last frame
    assert rc.window_speed(0.0, 7.5, 16, 2, 0.05) == pytest.approx(5.0)
    assert rc.window_speed(3.0, 3.0) == 0.0
    with pytest.raises(ValueError):
        rc.window_speed(0, 1, n_frames=1)


def test_render_plan_keeps_overlapping_windows():
    starts = (0, 10, 20, 40, 60)           # these overlap in time
    plan = rc.render_plan(starts, 16, 2)
    got = {wi: sorted(k for lst in plan.values() for w, k in lst if w == wi) for wi in range(len(starts))}
    assert all(v == list(range(16)) for v in got.values())      # every window gets all 16 frames
    assert len(plan[20]) == 3                                   # windows 0, 10, 20 all render at step 20
    for step, lst in plan.items():
        for wi, k in lst:
            assert step == starts[wi] + 2 * k


def test_camera_math():
    import math
    d = rc.camera_distance(20.0, 640 / 192)
    # visible height at that distance must equal width / aspect
    assert 2 * d * math.tan(math.radians(22.5)) == pytest.approx(20.0 / (640 / 192))
    assert rc.camera_center_x(10.0, 20.0, 0.08) == pytest.approx(10.0 + 0.42 * 20.0)
    c = rc.camera_center_x(0.0, 20.0, 0.08)
    assert rc.onscreen([0.0, 5.0, 12.0], c, 20.0)
    assert not rc.onscreen([0.0, 25.0], c, 20.0)          # leaves the view
    assert not rc.onscreen([-5.0], c, 20.0)               # starts left of the view


def test_pipeline_subset_matches_vlm_aux_reward():
    import re
    src = open(os.path.join(ROOT, "src", "vlm_aux_reward.py"), encoding="utf-8").read()
    assert "step = len(frame_files) / max_frames" in src      # same rule as the live pipeline
    assert "frame_files[int(i * step)]" in src
    f = [f"f{i}" for i in range(16)]
    assert rc.pipeline_subset(f, 4) == ["f0", "f4", "f8", "f12"]
    assert rc.pipeline_subset(f, 8) == [f"f{i}" for i in range(0, 16, 2)]   # the live default
    assert rc.pipeline_subset(f, 16) == f
    assert rc.pipeline_subset(f[:3], 4) == f[:3]


def test_prompt_forces_a_choice_and_is_versioned():
    assert "still choose" in rc.Q_RACE and "top or bottom" in rc.Q_RACE
    assert rc.PROMPT_VERSION.startswith("v2")


def test_parse_lane():
    assert rc.parse_lane("Top") == "top"
    assert rc.parse_lane("bottom.") == "bottom"
    assert rc.parse_lane("top or bottom") is None
    assert rc.parse_lane("") is None and rc.parse_lane(None) is None


def test_compose_lanes():
    a, b = np.zeros((10, 20, 3), np.uint8), np.full((10, 20, 3), 255, np.uint8)
    c = rc.compose_lanes(a, b, sep_px=2)
    assert c.shape == (22, 20, 3) and c[0].max() == 0 and c[-1].min() == 255
    with pytest.raises(ValueError):
        rc.compose_lanes(a, b[:5])


def win(policy, start, speed, ok=True, complete=True):
    return {"window_id": f"w{start:04d}", "start_step": start, "speed": speed,
            "onscreen": ok, "complete": complete}


def test_pair_selection_rules():
    ws = {"p0": [win("p0", 0, 0.5), win("p0", 10, 2.0), win("p0", 100, 5.0), win("p0", 200, 5.2),
                 win("p0", 300, 9.0, ok=False), win("p0", 400, -1.0)]}
    pairs = rc.eligible_pairs(ws["p0"], margin_rel=0.25, min_abs=0.5)
    ids = {(f["window_id"], s["window_id"]) for f, s in pairs}
    assert ("w0100", "w0010") in ids and ("w0010", "w0000") in ids
    assert not any("w0300" in p for p in ids)           # off screen never used
    assert not any("w0400" in p for p in ids)           # moving backwards: ratio meaningless
    assert ("w0200", "w0100") not in ids                # 4% gap < margin
    for f, s in pairs:
        assert f["speed"] > s["speed"]


def test_select_pairs_balanced_and_deterministic():
    rng = np.random.default_rng(0)
    ws = {f"policy_{i}": [win(f"policy_{i}", s, float(v)) for s, v in
                          zip(rc.DEFAULT_STARTS, np.linspace(0.3, 8, len(rc.DEFAULT_STARTS)))]
          for i in range(3)}
    a = rc.select_pairs(ws, per_policy=8, seed=1)
    b = rc.select_pairs(ws, per_policy=8, seed=1)
    assert a == b
    assert all(sum(p["policy"] == k for p in a) == 8 for k in ws)
    assert {p["gap_bin"] for p in a} == {"small", "medium", "large"}
    use = {}
    for p in a:
        for w in (p["fast"], p["slow"]):
            use[(p["policy"], w)] = use.get((p["policy"], w), 0) + 1
    assert max(use.values()) <= 2                       # max_reuse
    assert all(p["rel_gap"] >= 0.25 for p in a)


def test_both_lane_orders_make_always_top_score_half():
    pair = {"pair_id": "p_00", "policy": "p", "fast": "w1", "slow": "w0", "speed_fast": 5.0,
            "speed_slow": 2.0, "rel_gap": 1.5, "gap_bin": "large"}
    qs = rc.queries_for_pair(pair)
    assert {q["truth"] for q in qs} == {"top", "bottom"}
    by = {q["order"]: q for q in qs}
    assert by["top_fast"]["top"] == "w1" and by["bottom_fast"]["bottom"] == "w1"


def test_policy_accuracy_counts_unparsed_as_wrong():
    rows = [{"policy": "a", "correct": 1}, {"policy": "a", "correct": 0},
            {"policy": "b", "correct": 1}]
    assert rc.policy_accuracy(rows) == [{"policy": "a", "n": 2, "accuracy": 0.5},
                                        {"policy": "b", "n": 1, "accuracy": 1.0}]


# ---- full mock pipeline: pool -> pairs -> probe -> stats -------------------- #
def write_pool(root, n_policies=4):
    import imageio.v2 as imageio
    rng = np.random.default_rng(0)
    for i in range(n_policies):
        d = os.path.join(root, f"policy_{i}")
        recs = []
        for s, v in zip(rc.DEFAULT_STARTS, np.linspace(0.3, 8, len(rc.DEFAULT_STARTS))):
            wid = f"w{s:04d}"
            os.makedirs(os.path.join(d, "windows", wid), exist_ok=True)
            files = []
            for k in range(16):
                p = f"windows/{wid}/frame_{k:02d}.png"
                imageio.imwrite(os.path.join(d, p), rng.integers(0, 255, (24, 64, 3), dtype=np.uint8))
                files.append(p)
            recs.append({"window_id": wid, "start_step": s, "complete": True, "onscreen": True,
                         "speed": float(v), "frames": files})
        with open(os.path.join(d, "windows.json"), "w") as f:
            json.dump({"windows": recs}, f)


def run(args):
    r = subprocess.run([sys.executable, "-I"] + args, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_end_to_end_mock(tmp_path):
    pool, pairs, res = (str(tmp_path / x) for x in ("pool", "pairs", "res"))
    write_pool(pool)
    run(["scripts/video_vlm/build_race_pairs.py", "--pool-root", pool, "--out-dir", pairs,
         "--per-policy", "6", "--min-pairs-required", "3"])
    q = json.load(open(os.path.join(pairs, "pairs.json")))["queries"]
    assert len(q) == 4 * 6 * 2 and len(q[0]["frames"]) == 16
    import imageio.v2 as imageio
    assert imageio.imread(os.path.join(pairs, q[0]["frames"][0])).shape == (24 + 4 + 24, 64, 3)
    for arm in ("gemma3_8f", "gemma3_16f", "gemma4_16f"):
        run(["scripts/video_vlm/race_probe.py", "--queries", pairs, "--arm", arm, "--mock",
             "--out-dir", os.path.join(res, arm)])
    rows = [json.loads(x) for x in open(os.path.join(res, "gemma3_8f", "rows.jsonl"))]
    assert rows[0]["n_frames_sent"] == 8
    assert json.loads(open(os.path.join(res, "gemma3_16f", "rows.jsonl")).readline())["n_frames_sent"] == 16
    out = run(["analysis/race_stats.py", "--results-root", res])
    assert "A. vs the current-pipeline baseline (8 frames)" in out and "B. vs the 16-image baseline" in out
    assert "Chance gate" in out


def test_build_pairs_fails_loudly_when_too_few(tmp_path):
    pool = str(tmp_path / "pool")
    write_pool(pool, 2)
    for i in range(2):                     # make every window the same speed
        p = os.path.join(pool, f"policy_{i}", "windows.json")
        d = json.load(open(p))
        for w in d["windows"]:
            w["speed"] = 5.0
        json.dump(d, open(p, "w"))
    r = subprocess.run([sys.executable, "-I", "scripts/video_vlm/build_race_pairs.py", "--pool-root",
                        pool, "--out-dir", str(tmp_path / "o")], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "too few pairs" in (r.stdout + r.stderr)


# ---- statistics ------------------------------------------------------------- #
def vecs(**kw):
    return {k: np.asarray(v, float) for k, v in kw.items()}


def test_family_holm_and_tiers():
    base = [0.5, 0.55, 0.45, 0.5, 0.6, 0.4, 0.5, 0.55, 0.45, 0.5]
    strong = [x + 0.3 for x in base]                               # clearly better
    noise = [0.5, 0.45, 0.55, 0.5, 0.5, 0.5, 0.45, 0.55, 0.5, 0.5]    # same as baseline
    v = vecs(b=base, strong=strong, noise=noise)
    rows = rs.family(v, "b", ["strong", "noise"], alpha=0.05)
    by = {r["arm"]: r for r in rows}
    assert by["strong"]["tier"] == "significant"
    assert by["strong"]["p_holm"] == pytest.approx(min(1.0, 2 * by["strong"]["p_one_tailed"]))
    assert by["noise"]["tier"] == "no"
    assert by["strong"]["p_holm"] >= by["strong"]["p_one_tailed"]


def test_tier_suggestive():
    assert rs.tier(0.03, 0.2, 0.05) == "suggestive"
    assert rs.tier(0.001, 0.007, 0.05) == "significant"
    assert rs.tier(0.2, 1.0, 0.05) == "no"


def test_constant_chance_arm_does_not_crash():
    arms = {"a": {f"p{i}": (0.5, 16) for i in range(10)}}
    g = rs.chance_gate(arms, {"a": np.full(10, 0.5)})[0]
    assert g["p_policy_t"] == 1.0 and g["p_binomial"] > 0.5
    v = vecs(b=np.full(10, 0.5), c=np.full(10, 0.5))
    assert rs.family(v, "b", ["c"])[0]["tier"] == "no"


def test_chance_gate_detects_skill():
    acc = {f"p{i}": (0.9, 16) for i in range(10)}
    vv = np.array([0.9, 0.85, 0.95, 0.9, 0.9, 0.85, 0.95, 0.9, 0.9, 0.9])
    g = rs.chance_gate({"a": acc}, {"a": vv})[0]
    assert g["p_policy_t"] < 0.001 and g["p_binomial"] < 0.001
