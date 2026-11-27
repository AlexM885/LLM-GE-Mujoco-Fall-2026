#!/usr/bin/env python3
"""Stage 2: emit K INDEPENDENT aux-reward snippets from one model.

Why: one greedy emission + N training seeds only measures that single snippet.
To say anything about the MODEL we need many independent emissions (the
replication unit). Each emission uses temperature > 0 and its own sampling seed.
The model is loaded once and reused.

    python scripts/video_vlm/emit_many.py --tag gemma4_video \
        --model-id google/gemma-4-E4B-it --n 6 \
        --capture-root $VLM_PILOT_ROOT/emit_capture --gene-id emit_clip \
        --out-dir $VLM_PILOT_ROOT/emissions/gemma4_video

Writes emit_00.json ... emit_{n-1}.json (same schema as aux_reward_cache.json,
plus observer_config) and emit_summary_<start>.json with the validation counts.
Fallback emissions (zero aux reward) are KEPT: they are part of what the model
does in this pipeline. Report the fallback rate next to the result.
"""
import argparse
import collections
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--n", type=int, required=True, help="number of independent emissions")
    ap.add_argument("--capture-root", required=True)
    ap.add_argument("--gene-id", required=True, help="capture sub-directory name (one contiguous clip)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--seed-base", type=int, default=0)
    ap.add_argument("--start-index", type=int, default=0,
                    help="first emission index; use to ADD more emissions later without "
                         "overwriting earlier ones (files emit_<k>.json, sampling seed seed-base+k)")
    ap.add_argument("--max-frames-per-parent", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--input-mode", choices=("video", "images"), default=None)
    ap.add_argument("--frame-order", choices=("original", "reversed", "shuffled"), default=None)
    ap.add_argument("--backend", choices=("hf", "mock"), default="hf")
    args = ap.parse_args()

    os.environ["VLM_OBSERVER_TEMPERATURE"] = str(args.temperature)
    if args.input_mode:
        os.environ["VLM_INPUT_MODE"] = args.input_mode
    if args.frame_order:
        os.environ["VLM_FRAME_ORDER"] = args.frame_order

    from vlm_aux_reward import emit_aux_reward, write_cache_record
    from video_observer import make_observer

    os.makedirs(args.out_dir, exist_ok=True)
    observer = None
    if args.backend == "hf":
        observer = make_observer(args.model_id, max_new_tokens=args.max_new_tokens)

    counts = collections.Counter()
    for k in range(args.start_index, args.start_index + args.n):
        os.environ["VLM_OBSERVER_SEED"] = str(args.seed_base + k)
        rec = emit_aux_reward(
            top_gene_ids=[args.gene_id], bottom_gene_ids=[], generation=0,
            backend=args.backend, observer=observer, model_id=args.model_id,
            max_new_tokens=args.max_new_tokens,
            max_frames_per_parent=args.max_frames_per_parent,
            capture_root=args.capture_root)
        rec["emission_index"] = k
        rec["sampling_seed"] = args.seed_base + k
        rec["tag"] = args.tag
        write_cache_record(rec, os.path.join(args.out_dir, f"emit_{k:02d}.json"))
        counts[rec["validation"]] += 1
        print(f"[{args.tag}] emission {k}: {rec['validation']}"
              f" lam={rec['lam']} {rec.get('fallback_reason') or ''}", flush=True)

    summary = {"tag": args.tag, "model_id": args.model_id, "n": args.n,
               "start_index": args.start_index,
               "validation_counts": dict(counts),
               "fallback_rate": counts.get("fallback", 0) / max(1, args.n),
               "temperature": args.temperature}
    with open(os.path.join(args.out_dir, f"emit_summary_{args.start_index:02d}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
