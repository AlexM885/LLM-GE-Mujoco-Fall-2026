#!/usr/bin/env python3
"""Gait-quality index for Walker2d-v5 rollouts, fixed before any coach output was read.

Used by the coach pilot (scripts/multiaux/COACH.md) to score a walker's gait from
simulator state only (captures of sota/XQC/capture_xqc_rollout.py, loaded with
axis_discovery.load_episodes). Six components, each "lower raw value = better"
except alternation:

    lean          |mean torso pitch| (rad)
    alternation   1 - 2 * mean |phi - 0.5|, phi = where in the right foot's stride
                  the left foot touches down (0.5 = alternating, 0 or 1 = hopping
                  on both feet); higher is better. 0 without two right strides.
    asymmetry     mean of the Robinson index |R - L| / (0.5 (R + L)) over the
                  feet's contact shares and the hips' 5-95 percentile ranges
    irregularity  coefficient of variation of the right foot's stride durations
                  (1.0 without three strides)
    transport     sum |action * joint velocity| * dt / max(distance, 1 m)
    roughness     mean squared change of the action between steps

A touchdown is a contact that follows at least DEBOUNCE steps without contact.
A walker's value is the mean over its episodes of at least MIN_STEPS steps
(none: every component NaN). The composite is the mean over components of the
z-score across all walkers in one analysis (sign flipped where lower is better,
clipped to +-Z_CLIP, a NaN component counted as -Z_CLIP); higher = better gait.
"""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from axis_discovery import MIN_STEPS, load_episodes  # noqa: E402

DEBOUNCE = 8
Z_CLIP = 3.0
COMPONENTS = ("lean", "alternation", "asymmetry", "irregularity", "transport", "roughness")
HIGHER_IS_BETTER = {"alternation"}


def touchdowns(contact: np.ndarray) -> np.ndarray:
    """Steps at which a foot lands after at least DEBOUNCE steps in the air."""
    out, off = [], DEBOUNCE
    for t, c in enumerate(np.asarray(contact) > 0.5):
        if c:
            if off >= DEBOUNCE:
                out.append(t)
            off = 0
        else:
            off += 1
    return np.asarray(out, dtype=int)


def _robinson(right: float, left: float) -> float:
    mean = 0.5 * (abs(right) + abs(left))
    return float(abs(right - left) / mean) if mean > 1e-9 else 0.0


def episode_components(ep: dict) -> dict:
    obs, action, contact = np.asarray(ep["obs"], float), np.asarray(ep["action"], float), ep["foot_contact"]
    dt = float(ep.get("dt", 0.008))
    right, left = touchdowns(contact[:, 0]), touchdowns(contact[:, 1])
    strides = np.diff(right)
    phases = []
    for a, b in zip(right[:-1], right[1:]):
        inside = left[(left >= a) & (left < b)]
        if len(inside):
            phases.append((inside[0] - a) / (b - a))
    hip_r = np.percentile(obs[:, 2], 95) - np.percentile(obs[:, 2], 5)
    hip_l = np.percentile(obs[:, 5], 95) - np.percentile(obs[:, 5], 5)
    share = np.asarray(contact, float).mean(axis=0)
    distance = max(float(ep["x_position"][-1] - ep["x_position"][0]), 1.0)
    return {
        "lean": float(abs(np.mean(ep["pitch"]))),
        "alternation": float(1.0 - 2.0 * np.mean(np.abs(np.asarray(phases) - 0.5))) if phases else 0.0,
        "asymmetry": 0.5 * (_robinson(share[0], share[1]) + _robinson(hip_r, hip_l)),
        "irregularity": float(np.std(strides) / np.mean(strides)) if len(strides) >= 3 else 1.0,
        "transport": float(np.sum(np.abs(action * obs[:, 11:17])) * dt / distance),
        "roughness": float(np.mean(np.sum(np.diff(action, axis=0) ** 2, axis=1))) if len(action) > 1 else 0.0,
    }


def walker_components(capture_dir: str) -> dict:
    """Mean components over the capture's qualifying episodes, plus return and episode count."""
    episodes = [ep for ep in load_episodes(capture_dir) if len(ep["step"]) >= MIN_STEPS]
    all_eps = load_episodes(capture_dir)
    out = {"episodes": len(episodes),
           "return": float(np.mean([np.sum(ep["reward"]) for ep in all_eps])) if all_eps else float("nan")}
    rows = [episode_components(ep) for ep in episodes]
    for name in COMPONENTS:
        out[name] = float(np.mean([r[name] for r in rows])) if rows else float("nan")
    return out


def composite(table: dict) -> dict:
    """{walker: components} -> {walker: index}, z-scored over the walkers given."""
    names = sorted(table)
    total = np.zeros(len(names))
    for comp in COMPONENTS:
        v = np.array([table[n][comp] for n in names], dtype=float)
        ok = np.isfinite(v)
        sd = np.std(v[ok]) if ok.sum() > 1 else 0.0
        z = np.where(ok, (v - np.mean(v[ok])) / sd if sd > 0 else 0.0, np.nan)
        if comp not in HIGHER_IS_BETTER:
            z = -z
        total += np.where(np.isfinite(z), np.clip(z, -Z_CLIP, Z_CLIP), -Z_CLIP)
    return {n: float(t / len(COMPONENTS)) for n, t in zip(names, total)}
