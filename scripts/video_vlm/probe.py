#!/usr/bin/env python3
"""Stage 1 perception probe: does the model use temporal information?

For every captured clip (one episode = one contiguous window of frames) we ask
two questions on the ORIGINAL clip and on the TIME-REVERSED clip. Ground truth
is known by construction, so no human labelling is needed:

    arrow      "normal or reversed?"            original -> normal,  reversed -> reversed
    direction  "left or right?"                 original -> --forward-label, reversed -> opposite

A model that only reads a single frame (facing direction, pose) answers the
direction question the same way on both variants and lands near 50 %.

Output (in --out-dir):
    rows.jsonl     every query with raw answer, parsed answer, correct flag
    scores.csv     one row per clip: policy, clip, score, arrow_acc, direction_acc
    summary.json   overall accuracy per task/variant, parse-failure count

    python scripts/video_vlm/probe.py --captures-root $VLM_PILOT_ROOT/probe \
        --model-id google/gemma-4-E4B-it --tag gemma4_video \
        --out-dir $VLM_PILOT_ROOT/probe_results/gemma4_video
"""
import argparse
import csv
import json
import os
import re
import sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

SYSTEM = "You are a careful visual observer. Answer with exactly one word."
Q_ARROW = ("These frames are a short clip of a robot running in a simulator. The "
           "clip was either played normally or played in reverse (time-reversed). "
           "Which is it? Answer with exactly one word: normal or reversed.")
Q_DIRECTION = ("Look at how the scene changes across these frames. Is the robot "
               "travelling toward the left or toward the right of the image? "
               "Answer with exactly one word: left or right.")


# ---- pure helpers (unit tested) ------------------------------------------- #
def parse_arrow(text):
    t = (text or "").lower()
    hit = set()
    if re.search(r"\b(reversed?|backwards?|rewound)\b", t):
        hit.add("reversed")
    if re.search(r"\bnormal(ly)?\b|\bforwards?\b", t):
        hit.add("normal")
    return hit.pop() if len(hit) == 1 else None


def parse_direction(text):
    t = (text or "").lower()
    hit = {w for w in ("left", "right") if re.search(rf"\b{w}\b", t)}
    return hit.pop() if len(hit) == 1 else None


def opposite(label):
    return "left" if label == "right" else "right"


def truth(task, variant, forward_label):
    if task == "arrow":
        return "normal" if variant == "original" else "reversed"
    return forward_label if variant == "original" else opposite(forward_label)


def load_clips(capture_dir, min_distance=0.5):
    """Group a capture's frames by episode -> list of (clip_id, [frame paths])."""
    with open(os.path.join(capture_dir, "telemetry.json"), encoding="utf-8") as f:
        tel = json.load(f)
    dist = {int(e["index"]): float(e.get("distance", 0.0)) for e in tel.get("episodes", [])}
    by_ep = defaultdict(list)
    for fr in tel.get("frames", []):
        by_ep[int(fr["episode"])].append((int(fr["index"]), os.path.join(capture_dir, fr["file"])))
    clips = []
    for ep, items in sorted(by_ep.items()):
        if dist.get(ep, 0.0) < min_distance:   # not travelling forward: no direction ground truth
            continue
        clips.append((f"{os.path.basename(capture_dir.rstrip('/'))}_ep{ep}",
                      [p for _, p in sorted(items)]))
    return clips


def score_rows(rows):
    """rows -> per-clip score table (score = mean correct over that clip's queries)."""
    per = defaultdict(lambda: {"all": [], "arrow": [], "direction": []})
    pol = {}
    for r in rows:
        d = per[r["clip"]]
        d["all"].append(r["correct"])
        d[r["task"]].append(r["correct"])
        pol[r["clip"]] = r["policy"]
    mean = lambda x: sum(x) / len(x) if x else float("nan")
    return [{"policy": pol[c], "clip": c, "score": mean(d["all"]),
             "arrow_acc": mean(d["arrow"]), "direction_acc": mean(d["direction"])}
            for c, d in sorted(per.items())]


class MockObserver:
    """Random answers; lets you dry-run the whole pipeline without a GPU."""
    def __init__(self, seed=0):
        import random
        self.rng = random.Random(seed)

    def observe(self, system_prompt, user_text, frame_files, mode):
        words = ("normal", "reversed") if "normal or reversed" in user_text else ("left", "right")
        return self.rng.choice(words)


# ---- main ------------------------------------------------------------------ #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures-root", required=True,
                    help="directory whose sub-dirs each hold telemetry.json + frames/")
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--input-mode", choices=("video", "images"), default=None)
    ap.add_argument("--forward-label", choices=("left", "right"), default="right",
                    help="which way the robot travels ON SCREEN in the original clip "
                         "(check a captured clip once; HalfCheetah normally runs right)")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="max clips (0 = all)")
    ap.add_argument("--mock", action="store_true",
                    help="no model: answer at random (checks plumbing on a laptop; expect ~50%%)")
    args = ap.parse_args()
    if args.input_mode:
        os.environ["VLM_INPUT_MODE"] = args.input_mode

    from video_observer import make_observer, reorder_frames  # lazy: needs no torch until now
    obs = MockObserver() if args.mock else make_observer(args.model_id, max_new_tokens=args.max_new_tokens)
    if getattr(obs, "reasoning", False):
        args.max_new_tokens = max(args.max_new_tokens, 4096)

    os.makedirs(args.out_dir, exist_ok=True)
    cap_dirs = sorted(d for d in (os.path.join(args.captures_root, x)
                                  for x in os.listdir(args.captures_root))
                      if os.path.isfile(os.path.join(d, "telemetry.json")))
    clips = [(os.path.basename(d), c) for d in cap_dirs for c in load_clips(d)]
    if args.limit:
        clips = clips[: args.limit]
    print(f"{len(clips)} clips from {len(cap_dirs)} captures; model={args.model_id}", flush=True)

    rows = []
    with open(os.path.join(args.out_dir, "rows.jsonl"), "w", encoding="utf-8") as out:
        for policy, (clip_id, frames) in clips:
            for variant in ("original", "reversed"):
                seq = frames if variant == "original" else reorder_frames(frames, "reversed")
                for task, q, parse in (("arrow", Q_ARROW, parse_arrow),
                                       ("direction", Q_DIRECTION, parse_direction)):
                    raw = obs.observe(SYSTEM, q, seq, "visual")
                    pred, gt = parse(raw), truth(task, variant, args.forward_label)
                    row = {"model": args.tag, "policy": policy, "clip": clip_id,
                           "task": task, "variant": variant, "truth": gt,
                           "pred": pred, "correct": int(pred == gt),
                           "parse_failed": int(pred is None), "raw": raw[:300]}
                    rows.append(row)
                    out.write(json.dumps(row) + "\n")
                    out.flush()
            print(f"  {clip_id}: " + " ".join(
                f"{r['task'][:3]}/{r['variant'][:3]}={r['correct']}" for r in rows[-4:]), flush=True)

    scores = score_rows(rows)
    with open(os.path.join(args.out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "clip", "score", "arrow_acc", "direction_acc"])
        w.writeheader()
        w.writerows(scores)
    summ = {"model": args.tag, "n_clips": len(scores), "parse_failures": sum(r["parse_failed"] for r in rows),
            "overall_acc": sum(r["correct"] for r in rows) / max(1, len(rows))}
    for task in ("arrow", "direction"):
        for variant in ("original", "reversed"):
            sel = [r["correct"] for r in rows if r["task"] == task and r["variant"] == variant]
            summ[f"{task}_{variant}_acc"] = sum(sel) / max(1, len(sel))
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
