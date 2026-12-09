#!/usr/bin/env python3
"""Stage 1 race probe: which lane's robot is moving forward faster?

Runs ONE arm over the queries written by build_race_pairs.py and writes
    rows.jsonl     every query: truth, parsed answer, correct, raw answer, speeds, gap
    scores.csv     one row per policy: n, accuracy   <- the independent units for the statistics
    summary.json   overall accuracy, accuracy by gap bin, parse failures

Arms (the packaging is the point of the comparison):
    gemma3_8f      Gemma 3 12B, the pipeline exactly as it runs today: 8 evenly spaced images
                   (vlm_aux_reward.py default --max-frames-per-parent 8, legacy HFObserver)
    gemma3_16f     Gemma 3 12B, all 16 images
    gemma4_16f     Gemma 4 E4B, all 16 images
    gemma4_video   Gemma 4 E4B, the 16 frames as one video
    cosmos_video, molmo2o_video, llava_video, smolvlm2_video   video-native models, 16 frames

    python scripts/video_vlm/race_probe.py --queries $ROOT/race_pairs --arm gemma4_video \
        --out-dir $ROOT/race_results/gemma4_video
"""
import argparse
import csv
import json
import os
import sys
from collections import defaultdict

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import race_clips as rc  # noqa: E402

ARMS = {
    "gemma3_8f": {"model_id": "google/gemma-3-12b-it", "mode": "images", "n_frames": 8},
    "gemma3_16f": {"model_id": "google/gemma-3-12b-it", "mode": "images", "n_frames": 16},
    "gemma4_16f": {"model_id": "google/gemma-4-E4B-it", "mode": "images", "n_frames": 16},
    "gemma4_video": {"model_id": "google/gemma-4-E4B-it", "mode": "video", "n_frames": 16},
    "cosmos_video": {"model_id": "nvidia/Cosmos-Reason1-7B", "mode": "video", "n_frames": 16},
    "molmo2o_video": {"model_id": "allenai/Molmo2-O-7B", "mode": "video", "n_frames": 16},
    "llava_video": {"model_id": "llava-hf/LLaVA-NeXT-Video-7B-hf", "mode": "video", "n_frames": 16},
    "smolvlm2_video": {"model_id": "HuggingFaceTB/SmolVLM2-2.2B-Instruct", "mode": "video", "n_frames": 16},
}


class MockObserver:
    """Random answers; checks the whole pipeline without a GPU (expect ~50%)."""
    def __init__(self, seed=0):
        import random
        self.rng = random.Random(seed)

    def observe(self, system_prompt, user_text, frame_files, mode):
        return self.rng.choice(("top", "bottom"))


def summarize(tag, rows):
    s = {"model": tag, "prompt_version": rc.PROMPT_VERSION, "n_queries": len(rows),
         "parse_failures": sum(r["parse_failed"] for r in rows),
         "overall_acc": sum(r["correct"] for r in rows) / max(1, len(rows)),
         "answered_top_share": sum(r["pred"] == "top" for r in rows) / max(1, len(rows))}
    by_bin = defaultdict(list)
    for r in rows:
        by_bin[r["gap_bin"]].append(r["correct"])
    s["acc_by_gap_bin"] = {k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_bin.items())}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queries", required=True, help="directory holding pairs.json (build_race_pairs.py --out-dir)")
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="max queries (0 = all)")
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()
    cfg = ARMS[a.arm]
    os.environ["VLM_INPUT_MODE"] = cfg["mode"]

    with open(os.path.join(a.queries, "pairs.json"), encoding="utf-8") as f:
        queries = json.load(f)["queries"]
    if a.limit:
        queries = queries[: a.limit]

    from video_observer import make_observer  # lazy: no torch needed until here
    obs = MockObserver() if a.mock else make_observer(cfg["model_id"], max_new_tokens=a.max_new_tokens)
    if getattr(obs, "reasoning", False):
        a.max_new_tokens = max(a.max_new_tokens, 4096)
    print(f"{len(queries)} queries; arm={a.arm} model={cfg['model_id']} mode={cfg['mode']} "
          f"frames={cfg['n_frames']}", flush=True)

    os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    with open(os.path.join(a.out_dir, "rows.jsonl"), "w", encoding="utf-8") as out:
        for q in queries:
            frames = [os.path.join(a.queries, p) for p in q["frames"]]
            frames = rc.pipeline_subset(frames, cfg["n_frames"])
            raw = obs.observe(rc.SYSTEM, rc.Q_RACE, frames, "visual")
            pred = rc.parse_lane(raw)
            row = {"model": a.arm, "policy": q["policy"], "query_id": q["query_id"],
                   "order": q["order"], "truth": q["truth"], "pred": pred,
                   "correct": int(pred == q["truth"]), "parse_failed": int(pred is None),
                   "gap_bin": q["gap_bin"], "rel_gap": q["rel_gap"],
                   "speed_fast": q["speed_fast"], "speed_slow": q["speed_slow"],
                   "n_frames_sent": len(frames), "raw": raw[:300]}
            rows.append(row)
            out.write(json.dumps(row) + "\n")
            out.flush()
            if len(rows) % 10 == 0:
                print(f"  {len(rows)}/{len(queries)} acc so far "
                      f"{sum(r['correct'] for r in rows) / len(rows):.2f}", flush=True)

    with open(os.path.join(a.out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["policy", "n", "accuracy"])
        w.writeheader()
        w.writerows(rc.policy_accuracy(rows))
    summ = summarize(a.arm, rows)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summ, f, indent=2)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
