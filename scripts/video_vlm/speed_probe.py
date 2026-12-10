#!/usr/bin/env python3
"""Stage 1 speed probe: how fast is the robot moving? (the model answers a number, m/s)

One clip per query: every complete, on-screen window of every policy in the race pool
(14 windows x 10 policies = 140 clips). Ground truth is the measured window speed that
capture_xqc_race_pool.py already stored, so nothing is re-captured.

Writes (per arm)
    rows.jsonl     every clip: policy, window, start step, true speed, parsed estimate, raw answer
    scores.csv     one row per policy  <- the independent units for the statistics
                   (rho = Spearman(estimate, truth) over the policy's windows = PRIMARY score)
    summary.json   pooled numbers: parse failures, median % error, share within 25 %, the
                   best-constant shortcut reference, and the median answer per window start

Arms are the same as the race probe (race_probe.ARMS).

    python scripts/video_vlm/speed_probe.py --pool-root $ROOT/race --arm molmo2o_video \
        --out-dir $ROOT/speed_results/molmo2o_video
"""
import argparse
import csv
import json
import os
import statistics
import sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import race_clips as rc  # noqa: E402
from race_probe import ARMS  # noqa: E402


class MockObserver:
    """Random plausible numbers; checks the whole pipeline without a GPU."""
    def __init__(self, seed=0):
        import random
        self.rng = random.Random(seed)

    def observe(self, system_prompt, user_text, frame_files, mode):
        return f"{self.rng.uniform(1, 12):.1f} m/s"


def load_clips(pool_root):
    """All complete, on-screen windows: list of dicts with absolute frame paths."""
    clips = []
    for name in sorted(os.listdir(pool_root)):
        d = os.path.join(pool_root, name)
        wj = os.path.join(d, "windows.json")
        if not os.path.isfile(wj):
            continue
        with open(wj, encoding="utf-8") as f:
            meta = json.load(f)
        for w in meta["windows"]:
            if not (w.get("complete") and w.get("onscreen", True)) or w.get("speed", 0) <= 0:
                continue
            clips.append({"policy": name, "window_id": w["window_id"], "start_step": w["start_step"],
                          "true": w["speed"], "view_width_m": w.get("view_width_m") or meta.get("view_width_m", 20.0),
                          "stride": w.get("stride", 2), "dt": w.get("dt", 0.05),
                          "frames": [os.path.join(d, p) for p in w["frames"]]})
    return clips


def summarize(tag, rows):
    parsed = [r for r in rows if r["est"] is not None]
    apes = [rc.abs_pct_error(r["est"], r["true"]) for r in parsed]
    by_start = defaultdict(lambda: ([], []))
    for r in parsed:
        by_start[r["start_step"]][0].append(r["est"])
        by_start[r["start_step"]][1].append(r["true"])
    return {
        "model": tag, "prompt_version": rc.SPEED_PROMPT_VERSION, "n_clips": len(rows),
        "parse_failures": len(rows) - len(parsed),
        "distinct_answers": len({round(r["est"], 2) for r in parsed}),
        "median_ape": statistics.median(apes) if apes else None,
        "within_25pct": sum(a <= 0.25 for a in apes) / max(1, len(rows)),
        "oracle_constant_within_25pct": rc.oracle_constant_within([r["true"] for r in rows]),
        "median_answer_by_start": {str(k): {"median_est": statistics.median(v[0]),
                                            "median_true": statistics.median(v[1])}
                                   for k, v in sorted(by_start.items())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool-root", required=True, help="race pool dir holding policy_*/windows.json")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="max clips (0 = all)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = ARMS[a.arm]
    os.environ["VLM_INPUT_MODE"] = cfg["mode"]

    clips = load_clips(a.pool_root)
    if not clips:
        raise SystemExit(f"no complete windows under {a.pool_root}")
    if a.limit:
        clips = clips[: a.limit]

    from video_observer import make_observer  # lazy: no torch needed until here
    obs = MockObserver() if a.mock else make_observer(cfg["model_id"], max_new_tokens=a.max_new_tokens)
    if getattr(obs, "reasoning", False):
        a.max_new_tokens = max(a.max_new_tokens, 4096)
    print(f"{len(clips)} clips; arm={a.arm} model={cfg['model_id']} mode={cfg['mode']} "
          f"frames={cfg['n_frames']}", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    with open(os.path.join(a.out_dir, "rows.jsonl"), "w", encoding="utf-8") as out:
        for c in clips:
            frames = rc.pipeline_subset(c["frames"], cfg["n_frames"])
            seconds = rc.shown_duration(len(c["frames"]), len(frames), c["stride"], c["dt"])
            raw = obs.observe(rc.SPEED_SYSTEM, rc.speed_question(c["view_width_m"], seconds), frames, "visual")
            est = rc.parse_speed(raw)
            row = {"model": a.arm, "policy": c["policy"], "window_id": c["window_id"],
                   "start_step": c["start_step"], "true": c["true"], "est": est,
                   "parse_failed": int(est is None), "n_frames_sent": len(frames),
                   "seconds_stated": seconds, "raw": raw[:300]}
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if len(rows) % 10 == 0:
                print(f"  {len(rows)}/{len(clips)} done", flush=True)

    with open(os.path.join(a.out_dir, "scores.csv"), "w", newline="") as f:
        cols = ["policy", "n", "parsed", "rho", "rho_steady", "median_ape", "within_tol", "median_log_ratio"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rc.speed_policy_scores(rows))
    summ = summarize(a.arm, rows)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
