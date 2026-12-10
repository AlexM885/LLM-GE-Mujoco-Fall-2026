"""Speed probe: parsing, scoring (rank correlation, % error, shortcut reference), mock pipeline, stats."""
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


def test_parse_speed():
    assert rc.parse_speed("8.5") == 8.5
    assert rc.parse_speed("About 8.5 m/s") == 8.5
    assert rc.parse_speed("approximately 8 to 10 m/s") == 9.0
    assert rc.parse_speed("7.5-9") == pytest.approx(8.25)
    assert rc.parse_speed("In 1.5 seconds it moves 12 m, so 8 m/s.") == 8.0   # conclusion, not the echo
    assert rc.parse_speed("30 km/h") == pytest.approx(30 / 3.6)
    assert rc.parse_speed("1,000") is None and rc.parse_speed("100") is None   # implausible
    assert rc.parse_speed("fast") is None and rc.parse_speed("") is None and rc.parse_speed(None) is None


def test_shown_duration_matches_frames_sent():
    assert rc.shown_duration(16, 16) == pytest.approx(1.5)
    assert rc.shown_duration(16, 8) == pytest.approx(1.4)      # frames 0,2,..,14
    q = rc.speed_question(20.0, 1.5)
    assert "20 metres wide" in q and "1.5 seconds" in q


def test_percentage_error_is_relative_and_log_ratio_symmetric():
    assert rc.abs_pct_error(4.0, 2.0) == pytest.approx(1.0)
    assert rc.abs_pct_error(9.0, 10.0) == pytest.approx(0.1)          # same 1 m/s miss: 50% vs 10%
    assert rc.abs_pct_error(3.0, 2.0) == pytest.approx(0.5)
    assert rc.log_ratio(4.0, 2.0) == pytest.approx(-rc.log_ratio(1.0, 2.0))   # x2 and x0.5 cost the same


def test_spearman():
    assert rc.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert rc.spearman([4, 3, 2, 1], [10, 20, 30, 40]) == pytest.approx(-1.0)
    assert rc.spearman([5, 5, 5, 5], [1, 2, 3, 4]) == 0.0            # constant answer
    assert rc.spearman([1, 2], [1, 2]) == 0.0                         # too few points
    assert rc.spearman([1, 2, 2, 3], [1, 2, 3, 4]) == pytest.approx(0.9486833, abs=1e-6)   # ties


def mk_rows(policy, ests, trues, starts=None):
    starts = starts or list(range(len(trues)))
    return [{"policy": policy, "start_step": s, "true": t, "est": e}
            for s, t, e in zip(starts, trues, ests)]


def test_constant_guess_cannot_win_and_unparsed_does_not_help():
    trues = [2.7, 4.0, 5.2, 6.5, 8.0, 8.5, 9.0, 10.0]
    const = mk_rows("p", [8.0] * 8, trues)
    sc = rc.speed_policy_scores(const)[0]
    assert sc["rho"] == 0.0 and sc["within_tol"] > 0.4                 # looks ok on % error, scores 0 on rho
    good = rc.speed_policy_scores(mk_rows("p", trues, trues))[0]
    assert good["rho"] == pytest.approx(1.0) and good["median_ape"] == 0.0 and good["within_tol"] == 1.0
    refuse = mk_rows("p", [None] * 8, trues)
    sr = rc.speed_policy_scores(refuse)[0]
    assert sr["rho"] == 0.0 and sr["within_tol"] == 0.0 and sr["parsed"] == 0
    half = mk_rows("p", trues[:4] + [None] * 4, trues)                 # unparsed -> median fill, not credit
    assert rc.speed_policy_scores(half)[0]["rho"] < 1.0


def test_oracle_constant_reference():
    trues = [2.7, 4.0, 5.2, 6.5, 8.0, 8.5, 9.0, 10.0]
    ref = rc.oracle_constant_within(trues)
    assert 0.5 <= ref <= 0.9                                           # a constant covers the steady cluster
    assert rc.oracle_constant_within([5.0] * 6) == 1.0


def test_steady_only_rho_uses_late_windows():
    trues = [3, 5, 7, 8, 9, 10]
    starts = [0, 10, 100, 200, 300, 400]
    rows = mk_rows("p", [3, 5, 7, 10, 9, 8], trues, starts)            # perfect ramp, scrambled steady part
    sc = rc.speed_policy_scores(rows)[0]
    assert sc["rho"] > 0.5 and sc["rho_steady"] < 0.0


# ---- mock end to end -------------------------------------------------------- #
def write_pool(root, n_policies=4):
    import imageio.v2 as imageio
    rng = np.random.default_rng(0)
    for i in range(n_policies):
        d = os.path.join(root, f"policy_{i}")
        recs = []
        for s, v in zip(rc.DEFAULT_STARTS, np.linspace(2.5, 9, len(rc.DEFAULT_STARTS))):
            wid = f"w{s:04d}"
            os.makedirs(os.path.join(d, "windows", wid), exist_ok=True)
            files = []
            for k in range(16):
                p = f"windows/{wid}/frame_{k:02d}.png"
                imageio.imwrite(os.path.join(d, p), rng.integers(0, 255, (24, 64, 3), dtype=np.uint8))
                files.append(p)
            recs.append({"window_id": wid, "start_step": s, "complete": True, "onscreen": True,
                         "speed": float(v), "frames": files, "stride": 2, "dt": 0.05, "view_width_m": 20.0})
        with open(os.path.join(d, "windows.json"), "w") as f:
            json.dump({"view_width_m": 20.0, "windows": recs}, f)


def run(args):
    r = subprocess.run([sys.executable, "-I"] + args, capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def test_end_to_end_mock(tmp_path):
    pool, res = str(tmp_path / "pool"), str(tmp_path / "res")
    write_pool(pool)
    for arm in ("gemma3_8f", "gemma3_16f", "gemma4_16f", "molmo2o_video"):
        run(["scripts/video_vlm/speed_probe.py", "--pool-root", pool, "--arm", arm, "--mock",
             "--out-dir", os.path.join(res, arm)])
    rows = [json.loads(x) for x in open(os.path.join(res, "gemma3_8f", "rows.jsonl"))]
    assert len(rows) == 4 * 14 and rows[0]["n_frames_sent"] == 8 and rows[0]["seconds_stated"] == pytest.approx(1.4)
    r16 = json.loads(open(os.path.join(res, "gemma3_16f", "rows.jsonl")).readline())
    assert r16["n_frames_sent"] == 16 and r16["seconds_stated"] == pytest.approx(1.5)
    summ = json.load(open(os.path.join(res, "gemma3_8f", "summary.json")))
    assert summ["parse_failures"] == 0 and "oracle_constant_within_25pct" in summ
    out = run(["analysis/speed_stats.py", "--results-root", res])
    assert "A. vs the current-pipeline baseline (8 frames)" in out and "B. vs the 16-image baseline" in out
    assert "gate" in out and "Descriptive" in out


def test_stats_detects_a_model_that_tracks_speed(tmp_path):
    import csv
    res = str(tmp_path)
    rng = np.random.default_rng(1)

    def write(arm, rhos):
        d = os.path.join(res, arm)
        os.makedirs(d)
        with open(os.path.join(d, "scores.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["policy", "n", "parsed", "rho", "rho_steady", "median_ape", "within_tol", "median_log_ratio"])
            for i, r in enumerate(rhos):
                w.writerow([f"policy_{i}", 14, 14, r, r / 2, 0.2, 0.5, 0.0])
        json.dump({"median_ape": 0.2, "within_25pct": 0.5, "parse_failures": 0, "distinct_answers": 9,
                   "oracle_constant_within_25pct": 0.6}, open(os.path.join(d, "summary.json"), "w"))

    write("gemma3_8f", np.zeros(10))
    write("gemma3_16f", rng.normal(0.0, 0.05, 10))
    write("molmo2o_video", rng.normal(0.8, 0.05, 10))
    out = run(["analysis/speed_stats.py", "--results-root", res])
    line = [x for x in out.splitlines() if x.startswith("| molmo2o_video") and "significant" in x]
    assert line, out
