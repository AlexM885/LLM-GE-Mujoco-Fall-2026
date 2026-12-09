"""Pure helpers for the Stage 1 "race" perception probe (no torch / mujoco / xqc imports).

Task: two clips of the same robot are stacked as two lanes (top / bottom) of one
image sequence; the model says which lane's robot is moving forward faster.
Ground truth is the measured displacement of the torso over the clip window, so
no human labelling is needed.

    window      16 rendered frames (stride 2 env steps = 1.6 s) cut from a policy's episode
    speed       (x at last frame - x at first frame) / duration between those frames   [m/s]
    pair        two windows of the SAME policy whose speeds differ by a margin
    query       one pair in one lane order (each pair is asked in both orders)

Everything that can go wrong silently (camera maths, speed, pair choice, lane order,
answer parsing, the evenly spaced frame subset) lives here so it can be unit tested on a laptop.
"""
from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from typing import Iterable, Sequence

# Window start steps inside a 1000-step episode. Early starts are still
# accelerating from rest (slow); later ones are steady running (fast). The mix
# is what gives pairs with a clear, measured speed gap.
DEFAULT_STARTS = (0, 10, 20, 40, 60, 100, 200, 300, 400, 500, 600, 700, 800, 900)

SYSTEM = "You are a careful visual observer. Answer with exactly one word."
# v1 let models answer "equal"; Gemma 4 did so for ~all clips, which says "cannot tell" but
# is not scoreable. v2 forces a choice, the same for every arm.
PROMPT_VERSION = "v2-forced-choice"
Q_RACE = ("Two simulated robots are shown, one in the top lane and one in the bottom lane. "
          "Both robots start at the same position and run from left to right. "
          "Which robot is moving forward faster? If they look similar, still choose the one "
          "that looks slightly faster. Answer with exactly one word: top or bottom.")


# ---- windows ---------------------------------------------------------------- #
def window_steps(start: int, n_frames: int = 16, stride: int = 2) -> list[int]:
    """Env steps at which the frames of a window are rendered."""
    return [start + k * stride for k in range(n_frames)]


def render_plan(starts: Sequence[int], n_frames: int = 16, stride: int = 2) -> dict[int, list[tuple[int, int]]]:
    """env step -> every (window index, frame index) that needs a render at that step.

    Windows may overlap in time (e.g. starts 0, 10, 20 share steps); each overlapping
    window still gets its own render because each has its own fixed camera."""
    plan: dict[int, list[tuple[int, int]]] = {}
    for wi, s in enumerate(starts):
        for k, step in enumerate(window_steps(s, n_frames, stride)):
            plan.setdefault(step, []).append((wi, k))
    return plan


def window_speed(x_first: float, x_last: float, n_frames: int = 16, stride: int = 2,
                 dt: float = 0.05) -> float:
    """Mean forward speed (m/s) between the first and the last frame of a window."""
    if n_frames < 2:
        raise ValueError("a window needs at least 2 frames")
    return (x_last - x_first) / ((n_frames - 1) * stride * dt)


# ---- camera ----------------------------------------------------------------- #
def camera_distance(view_width_m: float, aspect: float, fovy_deg: float = 45.0) -> float:
    """Free-camera distance giving a horizontal view of `view_width_m` metres.

    MuJoCo's fovy is the vertical field of view, so the visible height is
    width / aspect and distance = (height / 2) / tan(fovy / 2)."""
    height = view_width_m / aspect
    return (height / 2.0) / math.tan(math.radians(fovy_deg) / 2.0)


def camera_center_x(x_first: float, view_width_m: float, start_frac: float = 0.08) -> float:
    """Camera x so that the robot at `x_first` appears `start_frac` of the way
    in from the left edge. The same rule for every clip => the same view."""
    return x_first + (0.5 - start_frac) * view_width_m


def onscreen(xs: Sequence[float], center_x: float, view_width_m: float,
             margin_m: float = 1.0) -> bool:
    """True if the robot's torso stays inside the view (with a margin) in every frame."""
    lo, hi = center_x - view_width_m / 2 + margin_m, center_x + view_width_m / 2 - margin_m
    return all(lo <= x <= hi for x in xs)


# ---- pairs ------------------------------------------------------------------ #
def rel_gap(fast: float, slow: float) -> float:
    return (fast - slow) / max(abs(slow), 1e-9)


def gap_bin(gap: float, edges: Sequence[float] = (0.5, 1.0)) -> str:
    """Relative-gap difficulty bin: 'small' < edges[0] <= 'medium' < edges[1] <= 'large'."""
    if gap < edges[0]:
        return "small"
    if gap < edges[1]:
        return "medium"
    return "large"


def eligible_pairs(windows: Sequence[dict], margin_rel: float = 0.25,
                   min_abs: float = 0.5) -> list[tuple[dict, dict]]:
    """All (fast, slow) window pairs of one policy that are complete, on screen,
    moving forward, and separated by `margin_rel` (relative) AND `min_abs` (m/s)."""
    ok = [w for w in windows if w.get("complete", True) and w.get("onscreen", True)]
    out = []
    for i in range(len(ok)):
        for j in range(i + 1, len(ok)):
            a, b = ok[i], ok[j]
            fast, slow = (a, b) if a["speed"] >= b["speed"] else (b, a)
            if slow["speed"] <= 0:       # not moving forward: ratio meaningless
                continue
            if fast["speed"] - slow["speed"] < min_abs:
                continue
            if rel_gap(fast["speed"], slow["speed"]) < margin_rel:
                continue
            out.append((fast, slow))
    return out


def select_pairs(windows_by_policy: dict[str, list[dict]], per_policy: int = 8,
                 margin_rel: float = 0.25, min_abs: float = 0.5, max_reuse: int = 2,
                 seed: int = 0) -> list[dict]:
    """Choose up to `per_policy` pairs per policy, spread over the gap bins.

    Selection looks ONLY at measured speeds (never at model answers). Each window
    appears in at most `max_reuse` pairs, and the bins are filled round-robin so
    easy and hard gaps are both represented."""
    rng = random.Random(seed)
    pairs: list[dict] = []
    for policy in sorted(windows_by_policy):
        cands = eligible_pairs(windows_by_policy[policy], margin_rel, min_abs)
        bins: dict[str, list] = defaultdict(list)
        for fast, slow in cands:
            bins[gap_bin(rel_gap(fast["speed"], slow["speed"]))].append((fast, slow))
        for b in bins.values():
            rng.shuffle(b)
        used: dict[str, int] = defaultdict(int)
        chosen = []
        order = ["small", "medium", "large"]
        while len(chosen) < per_policy and any(bins[k] for k in order):
            for k in order:
                while bins[k]:
                    fast, slow = bins[k].pop()
                    if used[fast["window_id"]] < max_reuse and used[slow["window_id"]] < max_reuse:
                        used[fast["window_id"]] += 1
                        used[slow["window_id"]] += 1
                        chosen.append((fast, slow))
                        break
                if len(chosen) >= per_policy:
                    break
        for n, (fast, slow) in enumerate(chosen):
            g = rel_gap(fast["speed"], slow["speed"])
            pairs.append({"pair_id": f"{policy}_p{n:02d}", "policy": policy,
                          "fast": fast["window_id"], "slow": slow["window_id"],
                          "speed_fast": fast["speed"], "speed_slow": slow["speed"],
                          "rel_gap": g, "gap_bin": gap_bin(g)})
    return pairs


def queries_for_pair(pair: dict) -> list[dict]:
    """Both lane orders of one pair. truth = the lane that holds the faster robot."""
    return [{"query_id": f"{pair['pair_id']}__{order}", "order": order,
             "top": pair["fast"] if order == "top_fast" else pair["slow"],
             "bottom": pair["slow"] if order == "top_fast" else pair["fast"],
             "truth": "top" if order == "top_fast" else "bottom", **pair}
            for order in ("top_fast", "bottom_fast")]


# ---- images ----------------------------------------------------------------- #
def compose_lanes(top, bottom, sep_px: int = 4, sep_value: int = 40):
    """Stack two equally sized HxWx3 uint8 frames into one (top lane over bottom lane)."""
    import numpy as np
    top, bottom = np.asarray(top), np.asarray(bottom)
    if top.shape != bottom.shape:
        raise ValueError(f"lane shapes differ: {top.shape} vs {bottom.shape}")
    sep = np.full((sep_px, top.shape[1], top.shape[2]), sep_value, dtype=top.dtype)
    return np.concatenate([top, sep, bottom], axis=0)


# ---- frame subsets / answers ------------------------------------------------ #
def pipeline_subset(frame_files: Sequence[str], max_frames: int) -> list[str]:
    """Exactly the selection rule of src/vlm_aux_reward.py::_frame_subset
    (evenly spaced, int(i * len / max_frames)); copied so tests need no torch."""
    if not frame_files:
        return []
    if len(frame_files) <= max_frames:
        return list(frame_files)
    step = len(frame_files) / max_frames
    return [frame_files[int(i * step)] for i in range(max_frames)]


def parse_lane(text: str | None) -> str | None:
    t = (text or "").lower()
    hit = set()
    if re.search(r"\b(top|upper|first)\b", t):
        hit.add("top")
    if re.search(r"\b(bottom|lower|second)\b", t):
        hit.add("bottom")
    return hit.pop() if len(hit) == 1 else None


def policy_accuracy(rows: Iterable[dict]) -> list[dict]:
    """Per-policy accuracy (the independent unit for the statistics).
    Unparsed answers count as wrong, so a model cannot gain by refusing to answer."""
    per: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        per[r["policy"]].append(int(r["correct"]))
    return [{"policy": p, "n": len(v), "accuracy": sum(v) / len(v)} for p, v in sorted(per.items())]
