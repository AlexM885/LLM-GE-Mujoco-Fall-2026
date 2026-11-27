#!/usr/bin/env python3
"""One-minute check that a model loads and actually uses video / frame order.

Builds 8 synthetic frames (a white square moving left->right), asks which way
it moves, then repeats with the frames reversed. A model that uses temporal
information answers "right" then "left". Run once per model before any real
experiment:

    python scripts/video_vlm/smoke_model.py --model-id google/gemma-4-E4B-it
    python scripts/video_vlm/smoke_model.py --model-id google/gemma-4-E4B-it --input-mode images
"""
import argparse
import os
import sys
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from video_observer import detect_family, make_observer  # noqa: E402

QUESTION = ("A small white square moves across a dark background over these "
            "frames. Is it moving toward the left or toward the right of the "
            "image? Answer with exactly one word: left or right.")


def make_frames(out_dir, n=8, size=224):
    paths = []
    for i in range(n):
        img = np.zeros((size, size, 3), dtype=np.uint8)
        x = int(10 + i * (size - 50) / (n - 1))
        img[size // 2 - 15: size // 2 + 15, x: x + 30] = 255
        p = os.path.join(out_dir, f"f{i:02d}.png")
        Image.fromarray(img).save(p)
        paths.append(p)
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--input-mode", choices=("video", "images"), default=None)
    ap.add_argument("--max-new-tokens", type=int, default=32)
    args = ap.parse_args()
    if args.input_mode:
        os.environ["VLM_INPUT_MODE"] = args.input_mode

    print(f"family={detect_family(args.model_id)} "
          f"input_mode={os.environ.get('VLM_INPUT_MODE', 'auto')}", flush=True)
    t0 = time.time()
    obs = make_observer(args.model_id, max_new_tokens=args.max_new_tokens)
    print(f"loaded in {time.time() - t0:.0f}s: {getattr(obs, 'config', 'legacy HFObserver')}",
          flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        frames = make_frames(tmp)
        results = {}
        for name, seq in (("forward", frames), ("reversed", frames[::-1])):
            t1 = time.time()
            # Reverse at the file level here so both observers see the same thing.
            ans = obs.observe("You are a careful visual observer.", QUESTION, seq, "visual")
            results[name] = ans.strip().lower()
            print(f"[{name}] ({time.time() - t1:.1f}s) -> {ans.strip()[:200]!r}", flush=True)
    ok_fwd = "right" in results["forward"] and "left" not in results["forward"]
    ok_rev = "left" in results["reversed"] and "right" not in results["reversed"]
    print(f"RESULT forward_correct={ok_fwd} reversed_correct={ok_rev}")
    print("PASS: model runs and tracks direction" if ok_fwd and ok_rev else
          "NOTE: model ran but did not get both directions right "
          "(OK for image-list models; a video model should pass)")
    try:
        import torch
        if torch.cuda.is_available():
            print(f"peak GPU mem: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    except Exception:
        pass


if __name__ == "__main__":
    main()
