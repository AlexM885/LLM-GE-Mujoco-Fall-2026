"""Behaviour measures logged for every LLM-GE XQC gene on Walker2d-v5.

Each measure is a function of one evaluation episode ``ep``: a dict of per-step
numpy arrays with the keys and semantics of capture_xqc_rollout.py's states
(obs, action, step, x_position, x_velocity, reward, reward_forward,
reward_ctrl, reward_survive, torso_z, pitch, terminated, foot_contact) plus
``dt``; see the docstring of src/axis_discovery.py for the obs layout.
llmge_descriptors.rollout_descriptors builds one ``ep`` per (seed, episode) of
the final evaluation rollouts and logs, for every gene of every run:

  the four archive axes chosen by the offline axis discovery
  (scripts/multiaux/AXES.md), MEASURES below. Their code is copied from
  scripts/multiaux/axes_selected.json (``arms.<arm>[i].code``, only the function
  name changed); tests/test_behavior_axes.py checks both the source and the
  values against the JSON, so the two cannot drift.
    stance_knee_crouch, touchdown_foot_placement     arm ``vlm``
    vertical_bounce, torso_pitch_oscillation         arm ``text``

  the 12 held-out PANEL measures of src/axis_discovery.py as ``panel_<name>``
  (the neutral yardstick; the functions are imported, not copied).

So an archive grown on one pair of axes can later be re-binned on any other
pair and compared on the panel without new rollouts (axis_discovery.py runs).

Walker2d only: the measures index obs columns and feet by position. For any
other env SUPPORTED_ENVS says no and nothing is logged.

A measure that raises or returns a non-finite number on an episode is NaN for
that episode (axis_discovery.evaluate_measure). A gene's value is the mean
over the episodes where the measure is finite, over all seeds and episodes
like foot_contact_<i>; with no finite episode it is NaN, which
run_improved.get_bin treats as a missing descriptor: the gene trains and
scores as usual but does not enter an archive that uses that axis.
"""
import math
import os
import sys

import numpy as np

_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "src")

PANEL_PREFIX = "panel_"
SUPPORTED_ENVS = ("Walker2d",)


def supported(env_name):
    """True for the envs these measures are written for (Walker2d-v4/-v5)."""
    return str(env_name).startswith(SUPPORTED_ENVS)


# --------------------------------------------------------------------------- #
# The four archive axes. Bodies verbatim from scripts/multiaux/axes_selected.json.
# --------------------------------------------------------------------------- #
def stance_knee_crouch(ep):
    o = ep["obs"]
    fc = ep["foot_contact"] > 0.5
    T = len(o)
    tot = 0.0
    n = 0
    for k, kj in ((0, 3), (1, 6)):
        ss = fc[:, k] & ~fc[:, 1 - k]
        t = 0
        while t < T:
            if ss[t]:
                s = t
                while t < T and ss[t]:
                    t += 1
                L = t - s
                a = s + L // 3
                b = max(a + 1, t - L // 3)
                tot += float(np.sum(-o[a:b, kj]))
                n += b - a
            else:
                t += 1
    if n == 0:
        for k, kj in ((0, 3), (1, 6)):
            m = fc[:, k]
            tot += float(np.sum(-o[m, kj]))
            n += int(np.sum(m))
    if n == 0:
        return float(np.mean(-0.5 * (o[:, 3] + o[:, 6])))
    return float(tot / n)


def touchdown_foot_placement(ep):
    o = np.asarray(ep["obs"], dtype=float)
    c = np.asarray(ep["foot_contact"]) > 0.5
    T = len(o)
    p = o[:, 1]
    rel = []
    for k, (h, n, a) in ((0, (2, 3, 4)), (1, (5, 6, 7))):
        at = p - o[:, h]
        ash = at - o[:, n]
        af = ash - o[:, a]
        rel.append(-0.45 * np.sin(at) - 0.5 * np.sin(ash) + 0.1 * np.cos(af))
    vals = []
    for k in range(2):
        off = 0
        for t in range(T):
            if c[t, k]:
                if off >= 3:
                    e = t
                    while e < min(T, t + 6) and c[e, k]:
                        e += 1
                    vals.append(float(np.mean(rel[k][t:e])))
                off = 0
            else:
                off += 1
    if len(vals) > 0:
        return float(np.mean(vals))
    allc = np.concatenate([rel[0][c[:, 0]], rel[1][c[:, 1]]])
    if len(allc) > 0:
        return float(np.mean(allc))
    return 0.0


def vertical_bounce(ep):

    fc = ep["foot_contact"] > 0.5
    best = np.zeros(0, dtype=int)
    for k in range(2):
        td = np.nonzero(np.diff(fc[:, k].astype(int)) == 1)[0] + 1
        kept = []
        for t in td:
            if len(kept) == 0 or t - kept[-1] >= 20:
                kept.append(int(t))
        if len(kept) > len(best):
            best = np.array(kept, dtype=int)

    h = ep["obs"][:, 0]
    amps = []
    if len(best) >= 2:
        for i in range(len(best) - 1):
            seg = h[best[i]:best[i + 1]]
            amps.append(float(np.max(seg) - np.min(seg)))
    else:
        for s in range(0, len(h), 125):
            seg = h[s:s + 125]
            if len(seg) >= 10:
                amps.append(float(np.max(seg) - np.min(seg)))
    return float(np.mean(amps)) if len(amps) > 0 else 0.0


def torso_pitch_oscillation(ep):
    p = ep["pitch"]
    c = ep["foot_contact"]
    on = None
    for j in range(2):
        q = np.where(np.diff(c[:, j].astype(float)) > 0)[0] + 1
        if on is None or len(q) > len(on):
            on = q
    segs = [(a, b) for a, b in zip(on[:-1], on[1:]) if b - a >= 2]
    if len(segs) == 0:
        segs = [(0, len(c) - 1)]
    v = [float(np.max(p[a:b + 1]) - np.min(p[a:b + 1])) for a, b in segs]
    return float(np.degrees(np.mean(v)))


#: (results column, function, arm of axes_selected.json), in column order.
MEASURES = (
    ("stance_knee_crouch", stance_knee_crouch, "vlm"),
    ("touchdown_foot_placement", touchdown_foot_placement, "vlm"),
    ("vertical_bounce", vertical_bounce, "text"),
    ("torso_pitch_oscillation", torso_pitch_oscillation, "text"),
)


def _axis_discovery():
    """src/axis_discovery.py (numpy + stdlib), wherever this file is run from."""
    if _SRC not in sys.path:
        sys.path.insert(0, _SRC)
    import axis_discovery
    return axis_discovery


def all_measures():
    """[(results column, function)]: MEASURES, then the PANEL as panel_<name>."""
    panel = _axis_discovery().PANEL
    return [(name, fn) for name, fn, _ in MEASURES] + [(PANEL_PREFIX + name, fn) for name, fn in panel]


def column_names():
    return [name for name, _ in all_measures()]


def episode_measures(ep):
    """{results column: value on this episode, NaN where the measure fails}."""
    evaluate = _axis_discovery().evaluate_measure
    return {name: evaluate(fn, ep) for name, fn in all_measures()}


def make_episode(rows, dt):
    """The ``ep`` dict of one episode from per-step lists, with the dtypes and
    shapes of capture_xqc_rollout.py's states.npz (read-only, like
    axis_discovery.load_episodes)."""
    n = len(rows["step"])
    ep = {
        "obs": np.stack(rows["obs"]).astype(np.float32),
        "action": np.stack(rows["action"]).astype(np.float32),
        "step": np.asarray(rows["step"], dtype=np.int32),
        "terminated": np.asarray(rows["terminated"], dtype=np.uint8),
        "foot_contact": np.asarray(rows["foot_contact"], dtype=np.uint8).reshape(n, -1),
    }
    for key in ("x_position", "x_velocity", "reward", "reward_forward", "reward_ctrl",
                "reward_survive", "torso_z", "pitch"):
        ep[key] = np.asarray(rows[key], dtype=np.float64)
    for values in ep.values():
        values.setflags(write=False)
    ep["dt"] = float(dt)
    return ep


def measure_rows(rows, dt):
    """episode_measures of the episode recorded in ``rows``; all NaN (and a log
    line) if the episode itself cannot be built. Never raises: the measures are
    extra logging and must not fail a gene that trained."""
    try:
        return episode_measures(make_episode(rows, dt))
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[descriptors] behaviour measures skipped for one episode: {type(exc).__name__}: {exc}",
              flush=True)
        return {}


def aggregate(per_episode):
    """Gene values from the per-episode dicts of every (seed, episode).

    Returns ({column: mean over the finite episodes, NaN if there is none},
    {column: number of failed episodes} for the columns with any).
    """
    means, failures = {}, {}
    for name in column_names():
        values = np.asarray([e.get(name, float("nan")) for e in per_episode], dtype=float)
        finite = np.isfinite(values)
        means[name] = float(values[finite].mean()) if finite.any() else float("nan")
        if not finite.all():
            failures[name] = int((~finite).sum())
    return means, failures


def json_number(value):
    """A finite float, or None: descriptors.json stays strict JSON."""
    value = float(value)
    return value if math.isfinite(value) else None
