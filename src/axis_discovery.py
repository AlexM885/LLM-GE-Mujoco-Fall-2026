#!/usr/bin/env python3
"""Offline archive-axis discovery: screen proposed behaviour axes on saved rollouts.

The MAP-Elites archive of the Walker2d-v5 runs uses foot_contact_0 / foot_contact_1
(share of steps each foot touches the ground; 0 = right foot ``foot_geom``, 1 =
left foot ``foot_left_geom``), which correlate about -0.93 with return. Here a
VLM watching clips and, as control, the same model reading a telemetry text
digest of the same frames each propose new axes as Python measure functions.
This module screens those proposals on already captured policies and compares
the archives they would induce with a yardstick that no arm optimises. It only
reads captures (sota/XQC/capture_xqc_rollout.py); it never trains or rolls out.

Captures. ``<captures>/<gene_id>/states.npz`` holds every step of every episode
(rows carry ``episode`` and ``step``, step t = the state after t env steps). A
gene is split into per-episode dicts ``ep`` of read-only numpy arrays:
    obs (T, 17), action (T, 6), step (T,), x_position, x_velocity, reward,
    reward_forward, reward_ctrl, reward_survive, torso_z, pitch, terminated (T,),
    foot_contact (T, 2) [0 = right foot, 1 = left foot], and ``dt`` (seconds per
    step, from telemetry.json, else 0.008).
Walker2d-v5 obs (gymnasium 1.0.0 walker2d_v5.py: qpos[1:] ++ clip(qvel, -10, 10);
the unsuffixed thigh/leg/foot joints are the right leg, as in
capture_xqc_rollout.LEG_COLORS):
    0 torso height (m)   1 torso pitch (rad, positive = leaning forward)
    2 right hip  3 right knee  4 right ankle   5 left hip  6 left knee  7 left ankle
    8 x velocity  9 z velocity  10 pitch velocity
    11-13 right hip/knee/ankle velocity   14-16 left hip/knee/ankle velocity
A gene's return is the mean over its episodes of the summed ``reward``.

Candidate axes. One JSON file per arm:
    {"arm": "<name>", "axes": [{"name": ..., "description": ..., "code": ...}]}
``code`` defines ``def measure(ep) -> float`` using only ``np``, ``math`` and the
``ep`` dict. It is compiled in a restricted namespace: an AST check rejects
imports, any name or attribute starting with "__", exec/eval/open/globals and
the like, numpy's file and code-loading entry points, and class/global
statements; the builtins are SAFE_BUILTINS only. This guards against a
proposer's accidents, it is not a security boundary (nothing stops an endless
loop). A measure that raises or returns a non-finite number makes that
(gene, episode) value NaN.

Gene values. Only episodes of at least MIN_STEPS steps count ("qualifying"). A
gene with none is a non-walker: invalid for every axis, left out of screening
and of every archive, and counted. A gene's value on an axis is the mean of the
axis over its qualifying episodes, NaN if any of them is NaN.

Screening (thresholds fixed in advance, module constants; change them only
before a proposal is read). Per axis, over the valid genes:
    valid fraction  share of valid genes with a finite value      >= MIN_VALID_FRACTION
    corr_return     Spearman with return (average ranks on ties)  |.| <= MAX_ABS_CORR_RETURN
    spread          occupied bins of SPREAD_BINS equal-width bins
                    between the 2nd and 98th percentile           >= MIN_OCCUPIED_BINS
                    (entropy = that histogram's normalised Shannon entropy)
    stability       Spearman between the axis on each gene's first and on its
                    second qualifying episode alone (episodes 0 and 1 unless one
                    was short); not evaluable (NaN) unless more than half of the
                    valid genes have two qualifying episodes   >= MIN_STABILITY
    redundancy      max |Spearman| with foot_contact_0/1 and with every axis
                    already accepted in the same arm              <= MAX_REDUNDANCY
Within an arm the axes are processed in descending
score = entropy * stability * (1 - |corr_return|) (NaN scores last, ties in file
order) and accepted greedily. A stability that cannot be evaluated fails the
rule, so captures need at least 2 episodes per gene (capture.sbatch EPISODES).
The arm's archive axes are its first two accepted axes; an arm with fewer has
no archive. The baseline arm (foot_contact_0/1) is not screened: its numbers
are shown for reference and its archive is always built.

Comparison. Per arm a GRID x GRID archive: equal-width bins between the 2nd and
98th percentile of each axis over the valid genes, values clipped into range,
elite per cell = highest return. Reported: cells filled, QD score (sum over
elites of return minus the minimum return over valid genes), best and mean
elite return, |Spearman| of each axis with return.

Neutral yardstick. PANEL below is a fixed held-out set of gait measures. It was
written down before any proposal was seen, no arm is shown it, the gene sets
shown to the proposers are chosen without it, and it must not be edited after
proposals exist:
    pitch_mean            mean torso pitch (rad)
    pitch_std             std of torso pitch (rad)
    stride_frequency      dominant frequency (Hz, FFT without the DC term) of
                          the right-foot contact signal; 0 if it never changes
    duty_asymmetry        |foot_contact_0 - foot_contact_1|
    flight_fraction       share of steps with both feet off the ground
    double_support        share of steps with both feet on the ground
    torso_height_mean     mean torso height (m)
    knee_range            mean over both knees of the angle's p95 - p5 (rad)
    hip_range             the same for both hips (rad)
    energy_per_metre      sum of squared actions / max(distance, MIN_DISTANCE m)
    hip_antiphase         minus the Pearson correlation of right and left hip
                          angle; 0 if either does not move
    forward_speed_mean    mean x velocity (m/s)
The panel is z-scored over all valid genes (a missing value becomes the mean;
z clipped to +-PANEL_Z_CLIP so one runaway feature cannot own the distances).
On an arm's elite set: mean pairwise Euclidean distance, Vendi score (exp of
the Shannon entropy of the eigenvalues of K/n, RBF kernel, bandwidth = median
pairwise distance over all valid genes) and panel coverage (per feature the
occupied share of SPREAD_BINS equal-width p2-p98 bins, averaged over features).
All three grow with the size of the set, and arms fill different numbers of
cells, so each is also given for (i) the K genes of highest return and (ii)
N_SUBSETS random K-subsets of the valid genes (fixed seed: mean, 2.5 / 97.5
percentiles, and the arm's percentile within that distribution), K = that arm's
elite count. An arm beats "any K genes" only above the random interval.
Overlap: |Spearman| between every pair of axes from different arms; pairs above
SAME_AXIS_CORR are listed as the same axis.

Subcommands (see scripts/multiaux/AXES.md for the protocol):
    sets    choose the gene sets shown to both proposers (walkers by return
            tercile, seeded; uses returns and episode lengths only)
    digest  the telemetry text the text-only arm reads instead of the clip: one
            row per shown frame step, nothing a viewer could not see, no return
    report  screen the arms' axes and compare the induced archives ->
            OUT/report.json, OUT/report.md   (aliases: screen, compare)
    runs    compare evolution runs that used different archive axes, from their
            results CSVs alone -> OUT/runs.json, OUT/runs.md (see "Evolution runs")

Evolution runs. Every Walker2d XQC gene logs foot_contact_0/1, the four axes of
scripts/multiaux/axes_selected.json and the panel as panel_<name> in its results
CSV (sota/XQC/behavior_axes.py), whatever axes its run's archive used, so runs
are compared without captures. ``runs`` takes NAME=RUN_DIR per run: the driver's
RUN_DIR/island_*/gene_log.csv lists the run's genes in evaluation order and
archive_log.csv its own grid (axes, ranges, bins). Valid genes = trained (a
finite mean_reward above the failure sentinel); --first N keeps each run's
first N of them, to compare runs at equal progress. Per run and per axis pair
(the run's own, every other run's, and the arms of --axes-file plus the
foot-contact baseline) all its valid genes are re-binned on that pair's fixed
[lo, hi] ranges, GRID bins per axis, values clipped into the edge bins as the
driver does, elite = highest return (ties: the earlier gene): cells filled, raw
QD (sum of elite returns, what the driver prints), QD above the lowest return
of any compared run, best and mean elite. The yardstick is the panel z-scored
over the valid genes of all compared runs together, so its numbers share one
scale; each elite set is read against the top-K-by-return and random-K subsets
of its own run's valid genes.

Usage:
    python src/axis_discovery.py sets --captures ROOT/axes/captures --out ROOT/axes
    python src/axis_discovery.py digest --captures ROOT/axes/captures \
        --sets ROOT/axes/sets.json --out ROOT/axes/digests
    python src/axis_discovery.py report --captures ROOT/axes/captures \
        --axes ROOT/axes/proposals/*.json --out ROOT/axes/report
    python src/axis_discovery.py runs --run baseline=REPO/axes_baseline_s0 \
        --run vlm=REPO/axes_vlm_s0 --run text=REPO/axes_text_s0 --out ROOT/axes/runs

numpy + standard library only (Python 3.8+).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import json
import math
import os
import sys
from typing import Callable, Sequence

import numpy as np

SCHEMA = "axis-discovery-v1"
DEFAULT_DT = 0.008          # Walker2d-v5 control timestep (s)
MIN_STEPS = 200             # an episode shorter than this is not a walk

# Acceptance thresholds: fixed before any proposal was read.
MIN_VALID_FRACTION = 0.9
MAX_ABS_CORR_RETURN = 0.7
MIN_OCCUPIED_BINS = 6
MIN_STABILITY = 0.7
MAX_REDUNDANCY = 0.8
SPREAD_BINS = 10
ARCHIVE_AXES = 2

GRID = 10
PCT_LO, PCT_HI = 2.0, 98.0
N_SUBSETS = 2000
SUBSET_SEED = 0
SAME_AXIS_CORR = 0.9
PANEL_Z_CLIP = 3.0
MIN_DISTANCE = 1.0          # m; energy_per_metre divides by at least this

BASELINE_ARM = "baseline"
PANEL_ARM = "panel"
OBS_NAMES = ("torso_height", "torso_pitch", "right_hip", "right_knee", "right_ankle",
             "left_hip", "left_knee", "left_ankle", "x_velocity", "z_velocity",
             "pitch_velocity", "right_hip_velocity", "right_knee_velocity",
             "right_ankle_velocity", "left_hip_velocity", "left_knee_velocity",
             "left_ankle_velocity")
STATE_KEYS = ("obs", "action", "step", "x_position", "x_velocity", "reward", "reward_forward",
              "reward_ctrl", "reward_survive", "torso_z", "pitch", "terminated", "foot_contact")

# Digest defaults when a capture records no frame steps (capture.sbatch's clip).
DIGEST_STEPS = tuple(range(400, 521, 8))
DEFAULT_MIN_RETURN = 1000.0
TERCILES = ("low", "mid", "high")


class AxisError(ValueError):
    """A bad input (captures, arm file, arguments) or a rejected measure."""


# --------------------------------------------------------------------------- #
# Captures
# --------------------------------------------------------------------------- #
def load_episodes(gene_dir: str) -> list:
    """Per-episode dicts of read-only arrays from <gene_dir>/states.npz, by episode."""
    with np.load(os.path.join(gene_dir, "states.npz"), allow_pickle=False) as data:
        missing = [k for k in STATE_KEYS + ("episode",) if k not in data.files]
        if missing:
            raise AxisError(f"{gene_dir}/states.npz lacks {missing}")
        arrays = {k: np.asarray(data[k]) for k in STATE_KEYS}
        episode = np.asarray(data["episode"])
    dts = {}
    try:
        with open(os.path.join(gene_dir, "telemetry.json"), encoding="utf-8") as f:
            for summary in json.load(f).get("episodes") or []:
                dts[int(summary["index"])] = float(summary["dt"])
    except (OSError, ValueError, KeyError, TypeError):
        pass
    episodes = []
    for index in sorted(set(episode.tolist())):
        rows = episode == index
        ep = {}
        for key, values in arrays.items():
            part = np.ascontiguousarray(values[rows])
            part.setflags(write=False)
            ep[key] = part
        ep["dt"] = dts.get(int(index), DEFAULT_DT)
        episodes.append(ep)
    return episodes


def load_captures(root: str) -> tuple:
    """({gene_id: {"episodes": [ep, ...], "return": float}}, skipped gene ids).

    Every directory under root is a gene (hidden ones, such as capture.sbatch's
    .partial, are ignored); one without states.npz is skipped and listed. Return = mean episode return from the reward sums.
    """
    if not os.path.isdir(root):
        raise AxisError(f"captures root {root} is not a directory")
    genes, skipped = {}, []
    for name in sorted(os.listdir(root)):
        gene_dir = os.path.join(root, name)
        if name.startswith(".") or not os.path.isdir(gene_dir):
            continue
        if not os.path.isfile(os.path.join(gene_dir, "states.npz")):
            skipped.append(name)
            continue
        episodes = load_episodes(gene_dir)
        if not episodes:
            skipped.append(name)
            continue
        genes[name] = {"episodes": episodes,
                       "return": float(np.mean([ep["reward"].sum() for ep in episodes]))}
    return genes, skipped


class Dataset:
    """The valid genes (at least one episode of min_steps steps), in id order."""

    def __init__(self, genes: dict, skipped: Sequence[str] = (), min_steps: int = MIN_STEPS):
        self.min_steps = int(min_steps)
        self.skipped = list(skipped)
        self.ids, self.episodes, self.non_walkers = [], [], []
        returns = []
        for gene_id in sorted(genes):
            qualifying = [ep for ep in genes[gene_id]["episodes"] if len(ep["step"]) >= self.min_steps]
            if not qualifying:
                self.non_walkers.append(gene_id)
                continue
            self.ids.append(gene_id)
            self.episodes.append(qualifying)
            returns.append(genes[gene_id]["return"])
        self.returns = np.asarray(returns, dtype=float)
        self.n_genes = len(genes)

    def __len__(self):
        return len(self.ids)


# --------------------------------------------------------------------------- #
# Sandbox for proposed measures
# --------------------------------------------------------------------------- #
SAFE_BUILTINS = {name: getattr(builtins, name)
                 for name in ("abs", "min", "max", "len", "range", "float", "int", "sum",
                              "enumerate", "zip", "sorted", "bool", "round", "any", "all")}
BANNED_NAMES = frozenset((
    "exec", "eval", "open", "compile", "globals", "locals", "vars", "dir", "getattr", "setattr",
    "delattr", "hasattr", "input", "breakpoint", "help", "exit", "quit", "type", "object",
    "super", "memoryview", "classmethod", "staticmethod", "property", "print",
))
#: numpy entry points that read or write files or load code.
BANNED_ATTRS = frozenset((
    "load", "save", "savez", "savez_compressed", "loadtxt", "savetxt", "genfromtxt", "fromfile",
    "tofile", "memmap", "open_memmap", "fromregex", "dump", "dumps", "DataSource", "ctypeslib",
    "f2py", "distutils", "testing", "lib", "core", "os", "sys", "setflags", "ctypes", "base",
    "show_config", "info", "source", "lookfor", "get_include",
))
_BANNED_NODES = (ast.Import, ast.ImportFrom, ast.ClassDef, ast.Global, ast.Nonlocal,
                 ast.AsyncFunctionDef, ast.Await, ast.Yield, ast.YieldFrom, ast.With,
                 ast.AsyncWith, ast.AsyncFor)


def check_measure_source(code: str) -> None:
    """Raise AxisError unless ``code`` passes the sandbox's AST rules."""
    if not isinstance(code, str) or not code.strip():
        raise AxisError("measure code is empty")
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        raise AxisError(f"syntax error: {exc.msg} (line {exc.lineno})") from exc
    for node in ast.walk(tree):
        if isinstance(node, _BANNED_NODES):
            raise AxisError(f"{type(node).__name__} statements are not allowed "
                            f"(line {getattr(node, 'lineno', '?')})")
        names = []
        if isinstance(node, ast.Name):
            names.append(node.id)
        elif isinstance(node, ast.Attribute):
            names.append(node.attr)
            if node.attr in BANNED_ATTRS:
                raise AxisError(f"attribute .{node.attr} is not allowed (line {node.lineno})")
        elif isinstance(node, (ast.FunctionDef, ast.Lambda)):
            args = node.args
            names.extend(a.arg for a in args.posonlyargs + args.args + args.kwonlyargs)
            names.extend(a.arg for a in (args.vararg, args.kwarg) if a is not None)
            if isinstance(node, ast.FunctionDef):
                names.append(node.name)
                if node.decorator_list:
                    raise AxisError(f"decorators are not allowed (line {node.lineno})")
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.append(node.name)
        elif isinstance(node, ast.keyword) and node.arg:
            names.append(node.arg)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and "__" in node.value:
            raise AxisError(f"string constants may not contain '__' (line {node.lineno})")
        for name in names:
            if name.startswith("__"):
                raise AxisError(f"dunder name {name!r} is not allowed")
            if name in BANNED_NAMES:
                raise AxisError(f"name {name!r} is not allowed")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "measure" for n in tree.body):
        raise AxisError("code must define a top-level `def measure(ep)`")


def compile_measure(code: str) -> Callable:
    """The ``measure`` function of a proposal, compiled with np/math and SAFE_BUILTINS only."""
    check_measure_source(code)
    namespace = {"__builtins__": dict(SAFE_BUILTINS), "np": np, "math": math}
    try:
        exec(compile(code, "<measure>", "exec"), namespace)  # pylint: disable=exec-used
    except Exception as exc:  # pylint: disable=broad-except
        raise AxisError(f"measure code failed on definition: {type(exc).__name__}: {exc}") from exc
    measure = namespace.get("measure")
    if not callable(measure):
        raise AxisError("code must define a top-level `def measure(ep)`")
    return measure


def evaluate_measure(measure: Callable, ep: dict) -> float:
    """measure(ep) as a finite float, else NaN (it raised, or returned something else)."""
    try:
        with np.errstate(all="ignore"):
            value = float(measure(dict(ep)))
    except Exception:  # pylint: disable=broad-except
        return float("nan")
    return value if math.isfinite(value) else float("nan")


# --------------------------------------------------------------------------- #
# Built-in axes: the baseline arm and the held-out panel
# --------------------------------------------------------------------------- #
def _foot_contact(index: int) -> Callable:
    def measure(ep):
        return float(ep["foot_contact"][:, index].mean())
    return measure


def _pitch_mean(ep):
    return float(ep["pitch"].mean())


def _pitch_std(ep):
    return float(ep["pitch"].std())


def _stride_frequency(ep):
    signal = ep["foot_contact"][:, 0].astype(float)
    signal = signal - signal.mean()
    if len(signal) < 4 or not np.any(signal):
        return 0.0
    power = np.abs(np.fft.rfft(signal)) ** 2
    freqs = np.fft.rfftfreq(len(signal), d=ep["dt"])
    return float(freqs[1:][int(np.argmax(power[1:]))])


def _duty_asymmetry(ep):
    share = ep["foot_contact"].mean(axis=0)
    return float(abs(share[0] - share[1]))


def _flight_fraction(ep):
    return float((ep["foot_contact"].sum(axis=1) == 0).mean())


def _double_support(ep):
    return float((ep["foot_contact"].sum(axis=1) == 2).mean())


def _torso_height_mean(ep):
    return float(ep["torso_z"].mean())


def _joint_range(columns: Sequence[int]) -> Callable:
    def measure(ep):
        p5, p95 = np.percentile(ep["obs"][:, list(columns)].astype(float), [5, 95], axis=0)
        return float(np.mean(p95 - p5))
    return measure


def _energy_per_metre(ep):
    distance = float(ep["x_position"][-1] - ep["x_position"][0])
    return float(np.square(ep["action"].astype(float)).sum() / max(distance, MIN_DISTANCE))


def _hip_antiphase(ep):
    right, left = ep["obs"][:, 2].astype(float), ep["obs"][:, 5].astype(float)
    if right.std() < 1e-9 or left.std() < 1e-9:
        return 0.0
    return float(-np.corrcoef(right, left)[0, 1])


def _forward_speed_mean(ep):
    return float(ep["x_velocity"].mean())


BASELINE_AXES = (("foot_contact_0", _foot_contact(0)), ("foot_contact_1", _foot_contact(1)))
#: The held-out yardstick. FIXED before any proposal was seen: do not edit.
PANEL = (
    ("pitch_mean", _pitch_mean),
    ("pitch_std", _pitch_std),
    ("stride_frequency", _stride_frequency),
    ("duty_asymmetry", _duty_asymmetry),
    ("flight_fraction", _flight_fraction),
    ("double_support", _double_support),
    ("torso_height_mean", _torso_height_mean),
    ("knee_range", _joint_range((3, 6))),
    ("hip_range", _joint_range((2, 5))),
    ("energy_per_metre", _energy_per_metre),
    ("hip_antiphase", _hip_antiphase),
    ("forward_speed_mean", _forward_speed_mean),
)


# --------------------------------------------------------------------------- #
# Axis values
# --------------------------------------------------------------------------- #
def episode_values(measure: Callable | None, dataset: Dataset) -> list:
    """Per valid gene, the measure on each qualifying episode (NaN where it fails)."""
    if measure is None:
        return [[float("nan")] * len(eps) for eps in dataset.episodes]
    return [[evaluate_measure(measure, ep) for ep in eps] for eps in dataset.episodes]


def gene_values(per_episode: Sequence[Sequence[float]]) -> np.ndarray:
    """Mean over each gene's qualifying episodes; NaN if any of them is NaN."""
    return np.asarray([float(np.mean(v)) if len(v) and np.all(np.isfinite(v)) else float("nan")
                       for v in per_episode], dtype=float)


def read_arm_file(path: str) -> dict:
    """{"arm", "axes": [{"name", "description", "code", "measure", "error"}]} from a proposal file.

    A measure the sandbox rejects stays in the arm with measure None and the
    reason in ``error``: it is reported (all values NaN), not silently dropped.
    """
    try:
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
    except (OSError, ValueError) as exc:
        raise AxisError(f"cannot read arm file {path}: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("arm"), str) \
            or not payload["arm"].strip() or not isinstance(payload.get("axes"), list):
        raise AxisError(f'{path}: expected {{"arm": str, "axes": [...]}}')
    arm = payload["arm"].strip()
    if arm in (BASELINE_ARM, PANEL_ARM):
        raise AxisError(f"{path}: arm name {arm!r} is reserved")
    axes, seen = [], set()
    for i, entry in enumerate(payload["axes"]):
        if not isinstance(entry, dict) or not isinstance(entry.get("name"), str) \
                or not entry["name"].strip():
            raise AxisError(f"{path}: axes[{i}] needs a name")
        name = entry["name"].strip()
        if name in seen:
            raise AxisError(f"{path}: duplicate axis name {name!r}")
        seen.add(name)
        axis = {"name": name, "description": str(entry.get("description") or ""),
                "code": entry.get("code"), "measure": None, "error": None}
        try:
            axis["measure"] = compile_measure(entry.get("code"))
        except AxisError as exc:
            axis["error"] = str(exc)
        axes.append(axis)
    return {"arm": arm, "axes": axes, "file": path}


def builtin_arm(name: str, axes: Sequence[tuple]) -> dict:
    return {"arm": name, "file": None,
            "axes": [{"name": axis, "description": "", "code": None, "measure": fn, "error": None}
                     for axis, fn in axes]}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def rankdata(values: Sequence[float]) -> np.ndarray:
    """1-based ranks, ties sharing their average rank."""
    values = np.asarray(values, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    ordered = values[order]
    start = 0
    for end in range(1, len(values) + 1):
        if end == len(values) or ordered[end] != ordered[start]:
            ranks[order[start:end]] = (start + end + 1) / 2.0
            start = end
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation over the pairs finite in both; NaN if fewer
    than 3 such pairs or either side is constant."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = np.isfinite(x) & np.isfinite(y)
    if keep.sum() < 3:
        return float("nan")
    rx, ry = rankdata(x[keep]), rankdata(y[keep])
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denom = math.sqrt(float(rx @ rx) * float(ry @ ry))
    return float(rx @ ry) / denom if denom > 0 else float("nan")


def bin_indices(values: Sequence[float], bins: int, lo: float | None = None,
                hi: float | None = None) -> tuple:
    """(bin index per value, lo, hi): ``bins`` equal-width bins between lo and hi
    (default: the 2nd and 98th percentile of the finite values), values clipped
    into range. Non-finite values get -1; a zero-width range puts all in bin 0."""
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    index = np.full(len(values), -1, dtype=int)
    if not finite.any():
        return index, float("nan"), float("nan")
    if lo is None or hi is None:
        lo, hi = (float(v) for v in np.percentile(values[finite], [PCT_LO, PCT_HI]))
    if hi > lo:
        scaled = (np.clip(values[finite], lo, hi) - lo) / (hi - lo) * bins
        index[finite] = np.minimum(scaled.astype(int), bins - 1)
    else:
        index[finite] = 0
    return index, lo, hi


def spread(values: Sequence[float], bins: int = SPREAD_BINS) -> tuple:
    """(occupied bins, normalised entropy) of the p2-p98 equal-width histogram."""
    index, _, _ = bin_indices(values, bins)
    index = index[index >= 0]
    if not len(index):
        return 0, 0.0
    share = np.bincount(index, minlength=bins) / len(index)
    share = share[share > 0]
    return int(len(share)), float(-(share * np.log(share)).sum() / math.log(bins))


def stability(per_episode: Sequence[Sequence[float]]) -> tuple:
    """(Spearman between first- and second-qualifying-episode values, genes with two).

    NaN ("not evaluable") unless more than half of the genes have two qualifying episodes.
    """
    pairs = [(v[0], v[1]) for v in per_episode if len(v) >= 2]
    if not pairs or 2 * len(pairs) <= len(per_episode):
        return float("nan"), len(pairs)
    first, second = zip(*pairs)
    return spearman(first, second), len(pairs)


# --------------------------------------------------------------------------- #
# Screening
# --------------------------------------------------------------------------- #
def axis_metrics(per_episode: Sequence[Sequence[float]], returns: np.ndarray) -> dict:
    """The arm-independent screening numbers of one axis."""
    values = gene_values(per_episode)
    occupied, entropy = spread(values)
    stab, n_pairs = stability(per_episode)
    corr = spearman(values, returns)
    score = entropy * stab * (1.0 - abs(corr))
    return {"values": values, "valid_fraction": float(np.isfinite(values).mean()) if len(values) else 0.0,
            "corr_return": corr, "occupied_bins": occupied, "entropy": entropy,
            "stability": stab, "stability_genes": n_pairs,
            "score": score if math.isfinite(score) else float("nan")}


def failed_rules(metrics: dict, redundancy: float) -> list:
    """Why an axis is rejected (empty: accepted)."""
    reasons = []
    if not metrics["valid_fraction"] >= MIN_VALID_FRACTION:
        reasons.append(f"valid fraction {metrics['valid_fraction']:.2f} < {MIN_VALID_FRACTION}")
    corr = metrics["corr_return"]
    if not math.isfinite(corr):
        reasons.append("correlation with return undefined")
    elif abs(corr) > MAX_ABS_CORR_RETURN:
        reasons.append(f"abs corr with return {abs(corr):.2f} > {MAX_ABS_CORR_RETURN}")
    if metrics["occupied_bins"] < MIN_OCCUPIED_BINS:
        reasons.append(f"occupied bins {metrics['occupied_bins']} < {MIN_OCCUPIED_BINS}")
    if not math.isfinite(metrics["stability"]):
        reasons.append("stability not evaluable")
    elif metrics["stability"] < MIN_STABILITY:
        reasons.append(f"stability {metrics['stability']:.2f} < {MIN_STABILITY}")
    if math.isfinite(redundancy) and redundancy > MAX_REDUNDANCY:
        reasons.append(f"redundancy {redundancy:.2f} > {MAX_REDUNDANCY}")
    return reasons


def _max_abs_corr(values: np.ndarray, others: Sequence[tuple]) -> tuple:
    """(max |Spearman|, name of the axis reaching it) against (name, values) pairs."""
    best, partner = float("nan"), None
    for name, other in others:
        rho = abs(spearman(values, other))
        if math.isfinite(rho) and not best >= rho:
            best, partner = rho, name
    return best, partner


def screen_arm(arm: dict, dataset: Dataset, baseline: Sequence[tuple], gate: bool = True) -> dict:
    """Screen one arm's axes: metrics, greedy acceptance, archive axes.

    baseline: [(name, gene values)] of foot_contact_0/1. gate=False (the
    baseline arm itself) reports the numbers without accepting or rejecting;
    its redundancy is against the other baseline axis.
    """
    rows = []
    for position, axis in enumerate(arm["axes"]):
        metrics = axis_metrics(episode_values(axis["measure"], dataset), dataset.returns)
        rows.append({"name": axis["name"], "description": axis["description"],
                     "error": axis["error"], "position": position, **metrics})
    rows.sort(key=lambda r: (not math.isfinite(r["score"]),
                             -r["score"] if math.isfinite(r["score"]) else 0.0, r["position"]))
    accepted = []
    for row in rows:
        if gate:
            others = list(baseline) + [(a["name"], a["values"]) for a in accepted]
        else:
            others = [(n, v) for n, v in baseline if n != row["name"]]
        row["redundancy"], row["redundant_with"] = _max_abs_corr(row["values"], others)
        if gate:
            row["reasons"] = ([f"sandbox: {row['error']}"] if row["error"] else []) \
                + failed_rules(row, row["redundancy"])
            row["accepted"] = not row["reasons"]
            if row["accepted"]:
                accepted.append(row)
        else:
            row["reasons"], row["accepted"] = [], None
    chosen = accepted[:ARCHIVE_AXES] if gate else \
        sorted(rows, key=lambda r: r["position"])[:ARCHIVE_AXES]
    return {"arm": arm["arm"], "file": arm["file"], "gated": gate, "axes": rows,
            "accepted": [a["name"] for a in accepted],
            "archive_axes": [a["name"] for a in chosen] if len(chosen) == ARCHIVE_AXES else None}


# --------------------------------------------------------------------------- #
# Archives
# --------------------------------------------------------------------------- #
def build_archive(x: Sequence[float], y: Sequence[float], returns: Sequence[float],
                  grid: int = GRID, ranges: Sequence | None = None,
                  floor: float | None = None) -> dict:
    """GRID x GRID archive over two axes; elite per cell = highest return (ties:
    the earlier gene). Genes with a non-finite value on either axis are unplaced.

    ranges ((x_lo, x_hi), (y_lo, y_hi)) fixes the bin ranges (default: each
    axis' 2nd..98th percentile); floor is the return subtracted in the QD score
    (default: the lowest of ``returns``)."""
    returns = np.asarray(returns, dtype=float)
    (x_lo, x_hi), (y_lo, y_hi) = ranges if ranges is not None else ((None, None), (None, None))
    ix, x_lo, x_hi = bin_indices(x, grid, x_lo, x_hi)
    iy, y_lo, y_hi = bin_indices(y, grid, y_lo, y_hi)
    cells = {}
    for gene in range(len(returns)):
        if ix[gene] < 0 or iy[gene] < 0:
            continue
        cell = (int(ix[gene]), int(iy[gene]))
        if cell not in cells or returns[gene] > returns[cells[cell]]:
            cells[cell] = gene
    elites = sorted(cells.values())
    elite_returns = returns[elites]
    if floor is None:
        floor = float(returns.min()) if len(returns) else float("nan")
    return {"grid": grid, "cells": grid * grid, "filled": len(elites), "elites": elites,
            "elite_cells": {gene: cell for cell, gene in cells.items()},
            "unplaced": int(np.sum((ix < 0) | (iy < 0))),
            "qd_score": float((elite_returns - floor).sum()) if elites else 0.0,
            "best_return": float(elite_returns.max()) if elites else float("nan"),
            "mean_return": float(elite_returns.mean()) if elites else float("nan"),
            "ranges": [[x_lo, x_hi], [y_lo, y_hi]]}


# --------------------------------------------------------------------------- #
# Neutral yardstick
# --------------------------------------------------------------------------- #
def pairwise_distances(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    diff = points[:, None, :] - points[None, :, :]
    return np.sqrt((diff * diff).sum(axis=2))


def mean_pairwise_distance(dist: np.ndarray) -> float:
    """Mean of the off-diagonal entries of a distance matrix (0 for one point)."""
    n = len(dist)
    if n < 2:
        return 0.0 if n == 1 else float("nan")
    return float(dist[np.triu_indices(n, k=1)].mean())


def vendi_from_distances(dist: np.ndarray, bandwidth: float) -> float:
    """exp(Shannon entropy of the eigenvalues of K/n), K = exp(-d^2 / (2 bandwidth^2))."""
    n = len(dist)
    if n == 0:
        return float("nan")
    kernel = np.exp(-np.square(dist) / (2.0 * bandwidth * bandwidth))
    eigenvalues = np.linalg.eigvalsh(kernel / n)
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    return float(math.exp(-(eigenvalues * np.log(eigenvalues)).sum()))


def vendi_score(points: np.ndarray, bandwidth: float) -> float:
    """Vendi score of a point set: the effective number of distinct points (1..n)."""
    return vendi_from_distances(pairwise_distances(points), bandwidth)


class Yardstick:
    """The z-scored PANEL over the valid genes and the three set diversity numbers."""

    METRICS = ("mean_pairwise_distance", "vendi", "panel_coverage")

    def __init__(self, panel: np.ndarray, names: Sequence[str] = ()):
        panel = np.array(panel, dtype=float)
        self.names = list(names) or [f"panel_{i}" for i in range(panel.shape[1])]
        self.missing = int((~np.isfinite(panel)).sum())
        self.bins = np.zeros(panel.shape, dtype=int)
        z = np.zeros(panel.shape)
        for j in range(panel.shape[1]):
            column = panel[:, j]
            finite = np.isfinite(column)
            mean = float(column[finite].mean()) if finite.any() else 0.0
            column = np.where(finite, column, mean)
            self.bins[:, j] = bin_indices(column, SPREAD_BINS)[0]
            std = float(column.std())
            if std > 0:
                z[:, j] = np.clip((column - mean) / std, -PANEL_Z_CLIP, PANEL_Z_CLIP)
        self.z = z
        self.dist = pairwise_distances(z)
        upper = self.dist[np.triu_indices(len(z), k=1)]
        median = float(np.median(upper)) if len(upper) else 0.0
        self.bandwidth = median if median > 0 else 1.0

    def restrict(self, members: Sequence[int]) -> "Yardstick":
        """The same yardstick (scaling, bins, bandwidth) over a subset of its genes:
        its baselines are then drawn from those genes only."""
        members = np.asarray(members, dtype=int)
        part = object.__new__(Yardstick)
        part.names, part.missing, part.bandwidth = self.names, self.missing, self.bandwidth
        part.bins, part.z = self.bins[members], self.z[members]
        part.dist = self.dist[np.ix_(members, members)]
        return part

    def measure(self, members: Sequence[int]) -> dict:
        """The three numbers for the gene subset ``members`` (indices into the valid genes)."""
        members = np.asarray(members, dtype=int)
        if not len(members):
            return {m: float("nan") for m in self.METRICS}
        dist = self.dist[np.ix_(members, members)]
        occupied = [len(np.unique(self.bins[members, j])) / SPREAD_BINS
                    for j in range(self.bins.shape[1])]
        return {"mean_pairwise_distance": mean_pairwise_distance(dist),
                "vendi": vendi_from_distances(dist, self.bandwidth),
                "panel_coverage": float(np.mean(occupied))}

    def random_baseline(self, k: int, n_subsets: int = N_SUBSETS, seed: int = SUBSET_SEED) -> dict:
        """{metric: sorted values over n_subsets random k-subsets of the valid genes}.

        The generator is seeded from (seed, k) alone, so the result does not
        depend on which arms were evaluated before.
        """
        rng = np.random.default_rng([int(seed), int(k)])
        n = len(self.z)
        draws = {m: np.empty(n_subsets) for m in self.METRICS}
        for i in range(n_subsets):
            result = self.measure(rng.choice(n, size=min(k, n), replace=False))
            for m in self.METRICS:
                draws[m][i] = result[m]
        return {m: np.sort(v) for m, v in draws.items()}


def compare_to_baselines(yardstick: Yardstick, elites: Sequence[int], returns: np.ndarray,
                         n_subsets: int = N_SUBSETS, seed: int = SUBSET_SEED,
                         cache: dict | None = None) -> dict:
    """Per yardstick metric: the elite set's value, the top-K-by-return value, and
    the random K-subset mean / 2.5 / 97.5 percentiles with the elite set's
    percentile in that distribution (share of random subsets below it, ties half)."""
    k = len(elites)
    if k == 0:
        return {}
    cache = {} if cache is None else cache
    if k not in cache:
        cache[k] = yardstick.random_baseline(k, n_subsets, seed)
    random = cache[k]
    top_k = np.argsort(-np.asarray(returns), kind="mergesort")[:k]
    mine, top = yardstick.measure(elites), yardstick.measure(top_k)
    out = {}
    for m in Yardstick.METRICS:
        draws = random[m]
        below = float(np.sum(draws < mine[m]) + 0.5 * np.sum(draws == mine[m]))
        out[m] = {"elites": mine[m], "top_k_by_return": top[m],
                  "random_mean": float(draws.mean()),
                  "random_p2_5": float(np.percentile(draws, 2.5)),
                  "random_p97_5": float(np.percentile(draws, 97.5)),
                  "percentile_in_random": 100.0 * below / len(draws)}
    return out


def axis_overlap(screens: Sequence[dict]) -> dict:
    """|Spearman| of gene values for every pair of axes from different arms."""
    axes = [(s["arm"], a["name"], a["values"]) for s in screens for a in s["axes"]]
    pairs = []
    for i, (arm_a, name_a, values_a) in enumerate(axes):
        for arm_b, name_b, values_b in axes[i + 1:]:
            if arm_a == arm_b:
                continue
            rho = spearman(values_a, values_b)
            pairs.append({"a": f"{arm_a}/{name_a}", "b": f"{arm_b}/{name_b}",
                          "abs_spearman": abs(rho) if math.isfinite(rho) else float("nan")})
    same = sorted((p for p in pairs if p["abs_spearman"] > SAME_AXIS_CORR),
                  key=lambda p: -p["abs_spearman"])
    return {"pairs": pairs, "same_axis": same, "threshold": SAME_AXIS_CORR}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def build_report(genes: dict, skipped: Sequence[str], arms: Sequence[dict], grid: int = GRID,
                 min_steps: int = MIN_STEPS, n_subsets: int = N_SUBSETS, seed: int = SUBSET_SEED,
                 panel_arm: bool = False) -> dict:
    """Screen every arm and compare the archives. arms: read_arm_file results."""
    names = [arm["arm"] for arm in arms]
    if len(set(names)) != len(names):
        raise AxisError(f"duplicate arm names in {names}")
    dataset = Dataset(genes, skipped, min_steps)
    if len(dataset) < 3:
        raise AxisError(f"only {len(dataset)} valid genes (need at least 3); "
                        f"{len(dataset.non_walkers)} non-walkers, {len(dataset.skipped)} skipped")
    baseline_arm = builtin_arm(BASELINE_ARM, BASELINE_AXES)
    baseline = [(a["name"], gene_values(episode_values(a["measure"], dataset)))
                for a in baseline_arm["axes"]]
    screens = [screen_arm(baseline_arm, dataset, baseline, gate=False)]
    screens += [screen_arm(arm, dataset, baseline) for arm in arms]
    panel_rows = builtin_arm(PANEL_ARM, PANEL)
    panel_screen = screen_arm(panel_rows, dataset, baseline)
    if panel_arm:
        screens.append(panel_screen)
    by_position = sorted(panel_screen["axes"], key=lambda a: a["position"])
    yardstick = Yardstick(np.column_stack([a["values"] for a in by_position]),
                          [a["name"] for a in by_position])

    cache = {}
    for screen in screens:
        screen["archive"] = screen["yardstick"] = None
        if screen["archive_axes"] is None:
            continue
        values = {a["name"]: a for a in screen["axes"]}
        x, y = (values[name] for name in screen["archive_axes"])
        archive = build_archive(x["values"], y["values"], dataset.returns, grid)
        archive["axis_abs_corr_return"] = [abs(x["corr_return"]), abs(y["corr_return"])]
        archive["elite_genes"] = [dataset.ids[i] for i in archive["elites"]]
        archive["elite_cells"] = {dataset.ids[i]: list(cell)
                                  for i, cell in archive["elite_cells"].items()}
        screen["archive"] = archive
        screen["yardstick"] = compare_to_baselines(yardstick, archive["elites"], dataset.returns,
                                                   n_subsets, seed, cache)
    return {
        "schema": SCHEMA,
        "genes": {"captured": dataset.n_genes, "skipped_no_states": list(dataset.skipped),
                  "non_walkers": list(dataset.non_walkers), "valid": len(dataset),
                  "min_steps": dataset.min_steps, "ids": list(dataset.ids),
                  "episodes_per_gene": [len(eps) for eps in dataset.episodes]},
        "returns": {"min": float(dataset.returns.min()), "max": float(dataset.returns.max()),
                    "mean": float(dataset.returns.mean()), "values": dataset.returns},
        "thresholds": {"min_valid_fraction": MIN_VALID_FRACTION,
                       "max_abs_corr_return": MAX_ABS_CORR_RETURN,
                       "min_occupied_bins": MIN_OCCUPIED_BINS, "spread_bins": SPREAD_BINS,
                       "min_stability": MIN_STABILITY, "max_redundancy": MAX_REDUNDANCY,
                       "same_axis_corr": SAME_AXIS_CORR},
        "settings": {"grid": grid, "n_subsets": n_subsets, "seed": seed,
                     "panel_z_clip": PANEL_Z_CLIP, "panel_arm": bool(panel_arm)},
        "panel": {"features": yardstick.names, "bandwidth": yardstick.bandwidth,
                  "missing_values": yardstick.missing,
                  "abs_corr_return": {a["name"]: abs(a["corr_return"]) for a in by_position}},
        "arms": screens,
        "overlap": axis_overlap(screens),
    }


def _jsonable(value):
    """numpy -> plain Python; NaN/inf -> None (strict JSON)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(v) for v in value.tolist()]
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _fmt(value, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    return f"{value:.{digits}f}" if math.isfinite(value) else "n/a"


def _table(header: Sequence[str], rows: Sequence[Sequence]) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c).replace("|", "/") for c in row) + " |" for row in rows]
    return lines + [""]


def render_markdown(report: dict) -> str:
    genes, thresholds, settings = report["genes"], report["thresholds"], report["settings"]
    lines = ["# Archive axis discovery: offline screen and archive comparison", ""]
    lines += [
        f"Genes: {genes['captured']} captured with states, {len(genes['skipped_no_states'])} "
        f"skipped (no states.npz), {len(genes['non_walkers'])} non-walkers (no episode of "
        f"{genes['min_steps']} steps; excluded everywhere), **{genes['valid']} valid**.",
        f"Return over valid genes: min {_fmt(report['returns']['min'], 1)}, mean "
        f"{_fmt(report['returns']['mean'], 1)}, max {_fmt(report['returns']['max'], 1)}.",
        "",
        f"Acceptance (fixed in advance): valid fraction >= {thresholds['min_valid_fraction']}, "
        f"|Spearman with return| <= {thresholds['max_abs_corr_return']}, occupied bins >= "
        f"{thresholds['min_occupied_bins']} of {thresholds['spread_bins']}, stability >= "
        f"{thresholds['min_stability']}, redundancy <= {thresholds['max_redundancy']}. Axes are "
        "taken greedily in descending score = entropy x stability x (1 - |corr with return|); "
        "an arm's archive uses its first two accepted axes.",
        "",
    ]
    if min(genes["episodes_per_gene"]) < 2:
        short = sum(1 for n in genes["episodes_per_gene"] if n < 2)
        lines += [f"Note: {short} of {genes['valid']} valid genes have fewer than 2 qualifying "
                  "episodes; stability uses the others and is not evaluable unless they are "
                  "the majority.", ""]

    lines += ["## Screening", ""]
    for arm in report["arms"]:
        title = f"### Arm `{arm['arm']}`"
        if not arm["gated"]:
            title += " (reference, not screened)"
        elif arm["arm"] == PANEL_ARM:
            title += " (the yardstick's own features: an upper reference, not a neutral arm)"
        lines += [title, ""]
        rows = []
        for axis in arm["axes"]:
            if not arm["gated"]:
                verdict = "baseline"
            else:
                verdict = "accepted" if axis["accepted"] else "rejected: " + "; ".join(axis["reasons"])
            redundancy = _fmt(axis["redundancy"])
            if axis["redundant_with"]:
                redundancy += f" ({axis['redundant_with']})"
            rows.append([axis["name"], _fmt(axis["valid_fraction"]), _fmt(axis["corr_return"]),
                         axis["occupied_bins"], _fmt(axis["entropy"]), _fmt(axis["stability"]),
                         redundancy, _fmt(axis["score"], 3), verdict])
        lines += _table(["axis", "valid", "corr return", "bins", "entropy", "stability",
                         "redundancy (with)", "score", "verdict"], rows)
        if arm["archive_axes"]:
            lines += ["Archive axes: " + ", ".join(f"`{a}`" for a in arm["archive_axes"]) + ".", ""]
        else:
            lines += [f"**No archive**: {len(arm['accepted'])} accepted axes, need {ARCHIVE_AXES}.", ""]

    lines += ["## Archives", "",
              f"{settings['grid']} x {settings['grid']} cells, equal-width bins between the 2nd and "
              "98th percentile of each axis, elite = highest return in the cell. QD score = sum "
              "over elites of (return - minimum return over valid genes).", ""]
    rows = []
    for arm in report["arms"]:
        archive = arm["archive"]
        if archive is None:
            rows.append([arm["arm"], "no archive", "", "", "", "", "", ""])
            continue
        rows.append([arm["arm"], " x ".join(arm["archive_axes"]),
                     f"{archive['filled']} / {archive['cells']}", _fmt(archive["qd_score"], 0),
                     _fmt(archive["best_return"], 0), _fmt(archive["mean_return"], 0),
                     " / ".join(_fmt(c) for c in archive["axis_abs_corr_return"]),
                     archive["unplaced"]])
    lines += _table(["arm", "axes", "cells filled", "QD score", "best elite", "mean elite",
                     "axes: abs corr return", "unplaced genes"], rows)

    panel = report["panel"]
    lines += ["## Neutral yardstick (held-out panel)", "",
              f"Panel ({len(panel['features'])} features, z-scored over valid genes, fixed before "
              "any proposal): " + ", ".join(panel["features"]) + ".",
              f"RBF bandwidth (median pairwise distance) {_fmt(panel['bandwidth'])}; "
              f"{panel['missing_values']} missing panel values set to the mean.",
              "",
              "All three numbers grow with the size of the set, so read each arm against the "
              f"baselines of its own K (elite count): the K genes of highest return, and "
              f"{settings['n_subsets']} random K-subsets of the valid genes (seed "
              f"{settings['seed']}). `pct` is the arm's percentile within the random subsets; "
              "inside the 2.5-97.5 interval the arm is no more diverse than K genes drawn at "
              "random.", ""]
    labels = {"mean_pairwise_distance": "Mean pairwise distance", "vendi": "Vendi score",
              "panel_coverage": "Panel coverage"}
    for metric in Yardstick.METRICS:
        rows = []
        for arm in report["arms"]:
            if not arm["yardstick"]:
                rows.append([arm["arm"], "no archive", "", "", "", "", ""])
                continue
            r = arm["yardstick"][metric]
            rows.append([arm["arm"], arm["archive"]["filled"], _fmt(r["elites"]),
                         _fmt(r["top_k_by_return"]), _fmt(r["random_mean"]),
                         f"{_fmt(r['random_p2_5'])} .. {_fmt(r['random_p97_5'])}",
                         _fmt(r["percentile_in_random"], 1)])
        lines += [f"### {labels[metric]}", ""]
        lines += _table(["arm", "K", "elites", "top-K by return", "random mean",
                         "random 2.5 .. 97.5", "pct"], rows)

    overlap = report["overlap"]
    lines += ["## Overlap between arms", "",
              f"Pairs of axes from different arms with |Spearman| > {overlap['threshold']} over "
              "the valid genes (the same axis under two names):", ""]
    if overlap["same_axis"]:
        lines += _table(["axis", "axis", "abs Spearman"],
                        [[f"`{p['a']}`", f"`{p['b']}`", _fmt(p["abs_spearman"])]
                         for p in overlap["same_axis"]])
    else:
        lines += ["None.", ""]
    chosen = [(arm["arm"], name) for arm in report["arms"] for name in arm["archive_axes"] or []]
    lookup = {(p["a"], p["b"]): p["abs_spearman"] for p in overlap["pairs"]}
    lookup.update({(b, a): v for (a, b), v in list(lookup.items())})
    if len({arm for arm, _ in chosen}) > 1:
        keys = [f"{arm}/{name}" for arm, name in chosen]
        lines += ["|Spearman| between the arms' archive axes (blank within an arm):", ""]
        lines += _table([""] + [f"`{k}`" for k in keys],
                        [[f"`{a}`"] + ["" if a.split("/")[0] == b.split("/")[0]
                                       else _fmt(lookup.get((a, b))) for b in keys] for a in keys])
    return "\n".join(lines).rstrip() + "\n"


def _write_text(path: str, text: str) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _write_json(path: str, payload) -> None:
    _write_text(path, json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n")


# --------------------------------------------------------------------------- #
# Gene sets shown to the proposers
# --------------------------------------------------------------------------- #
def choose_sets(genes: dict, min_return: float = DEFAULT_MIN_RETURN, min_steps: int = MIN_STEPS,
                sets_per_tercile: int = 4, set_size: int = 4, seed: int = 0) -> dict:
    """Deterministic gene sets by return tercile; uses returns and episode lengths only.

    Walkers (an episode of min_steps steps and return >= min_return) are sorted
    by return (ties by id) and cut into low / mid / high terciles. Within a
    tercile the sets come off a seeded shuffle, so they share no gene until the
    tercile runs out; then it is reshuffled and ``reuses_genes`` is set on the
    sets drawn from then on. A tercile smaller than set_size gives smaller sets.
    """
    if sets_per_tercile < 1 or set_size < 1:
        raise AxisError("sets_per_tercile and set_size must be >= 1")
    walkers = sorted((g["return"], gene_id) for gene_id, g in genes.items()
                     if g["return"] >= min_return
                     and any(len(ep["step"]) >= min_steps for ep in g["episodes"]))
    if len(walkers) < len(TERCILES):
        raise AxisError(f"only {len(walkers)} walking genes (return >= {min_return}); need "
                        f"at least {len(TERCILES)}")
    sets = []
    bounds = [round(i * len(walkers) / len(TERCILES)) for i in range(len(TERCILES) + 1)]
    for t, tercile in enumerate(TERCILES):
        members = [gene_id for _, gene_id in walkers[bounds[t]:bounds[t + 1]]]
        rng = np.random.default_rng([int(seed), t])
        pool, reused = [members[i] for i in rng.permutation(len(members))], False
        size = min(set_size, len(members))
        for s in range(sets_per_tercile):
            if len(pool) < size:
                refill = [members[i] for i in rng.permutation(len(members))]
                pool += [g for g in refill if g not in pool]
                reused = True
            chosen, pool = pool[:size], pool[size:]
            sets.append({"id": f"{tercile}-{s}", "tercile": tercile, "genes": chosen,
                         "reuses_genes": reused})
    return {"schema": SCHEMA, "seed": int(seed), "min_return": float(min_return),
            "min_steps": int(min_steps), "set_size": int(set_size),
            "sets_per_tercile": int(sets_per_tercile), "walkers": len(walkers),
            "not_walking": len(genes) - len(walkers),
            "tercile_sizes": {name: bounds[t + 1] - bounds[t] for t, name in enumerate(TERCILES)},
            "sets": sets}


# --------------------------------------------------------------------------- #
# Telemetry digest (what the text-only arm reads instead of the clip)
# --------------------------------------------------------------------------- #
DIGEST_HEADER = (
    "Each table lists the simulator state of one Walker2d policy at the moments its clip "
    "shows, one row per frame, in time order.\n"
    "Columns: step = control steps since the episode began ({dt_ms:g} ms each); height = torso "
    "height (m); pitch = torso pitch (degrees, positive = leaning forward); hipR kneeR ankR "
    "hipL kneL ankL = right / left hip, knee and ankle joint angles (degrees, 0 = the straight "
    "standing pose); vx = forward velocity (m/s); feet = which feet touch the ground (R, L, "
    "R+L, or none)."
)
_DIGEST_COLUMNS = ("step", "height", "pitch", "hipR", "kneeR", "ankR", "hipL", "kneL", "ankL",
                   "vx", "feet")


def shown_steps(gene_dir: str, episode: int = 0) -> tuple:
    """(steps of the frames a capture shows for one episode, where that came from).

    manifest.json's frame_index (one entry per written frame, with episode and
    step) first; an unrendered capture has none, then the episode summary's
    frame_steps in telemetry.json (what would have been rendered); else None
    (the caller falls back to DIGEST_STEPS).
    """
    try:
        with open(os.path.join(gene_dir, "manifest.json"), encoding="utf-8") as f:
            index = json.load(f).get("frame_index") or []
        steps = [int(e["step"]) for e in index if int(e["episode"]) == episode]
        if steps:
            return steps, "manifest"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    try:
        with open(os.path.join(gene_dir, "telemetry.json"), encoding="utf-8") as f:
            for summary in json.load(f).get("episodes") or []:
                if int(summary["index"]) == episode and summary.get("frame_steps"):
                    return [int(t) for t in summary["frame_steps"]], "telemetry"
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return None, "default"


def digest_rows(ep: dict, steps: Sequence[int]) -> list:
    """One dict per shown step (rounded as printed). Every step must have its state row."""
    row_of = {int(t): i for i, t in enumerate(ep["step"])}
    missing = [t for t in steps if t not in row_of]
    if missing:
        raise AxisError(f"no state rows for frame steps {missing}")
    rows = []
    for t in steps:
        i = row_of[t]
        joints = np.degrees(ep["obs"][i, 2:8].astype(float))
        contact = ep["foot_contact"][i]
        feet = "+".join(side for side, on in zip("RL", contact) if on) or "none"
        rows.append({"step": int(t), "height": round(float(ep["torso_z"][i]), 2),
                     "pitch": int(round(math.degrees(float(ep["pitch"][i])))),
                     **{name: int(round(float(angle)))
                        for name, angle in zip(_DIGEST_COLUMNS[3:9], joints)},
                     "vx": round(float(ep["x_velocity"][i]), 1) + 0.0, "feet": feet})
    return rows


def digest_table(label: str, rows: Sequence[dict]) -> str:
    cells = [[f"{r['step']}", f"{r['height']:.2f}", f"{r['pitch']:d}"]
             + [f"{r[c]:d}" for c in _DIGEST_COLUMNS[3:9]] + [f"{r['vx']:.1f}", r["feet"]]
             for r in rows]
    widths = [max(len(c), *(len(row[i]) for row in cells)) for i, c in enumerate(_DIGEST_COLUMNS)]
    lines = [label, "  ".join(c.rjust(w) for c, w in zip(_DIGEST_COLUMNS, widths))]
    lines += ["  ".join(c.rjust(w) for c, w in zip(row, widths)) for row in cells]
    return "\n".join(lines)


def build_digest(root: str, gene_ids: Sequence[str], episode: int = 0) -> tuple:
    """(text, key) for the given genes. The text names them "Policy A", "Policy B", ...
    in the given order (no gene ids, no returns); key records which gene and
    steps each label stands for."""
    tables, key, dt = [], [], DEFAULT_DT
    for n, gene_id in enumerate(gene_ids):
        gene_dir = os.path.join(root, gene_id)
        if not os.path.isfile(os.path.join(gene_dir, "states.npz")):
            raise AxisError(f"gene {gene_id} has no states.npz under {root}")
        episodes = load_episodes(gene_dir)
        if episode >= len(episodes):
            raise AxisError(f"gene {gene_id} has no episode {episode}")
        ep = episodes[episode]
        steps, source = shown_steps(gene_dir, episode)
        if steps is None:
            last = int(ep["step"][-1])
            steps = [t for t in DIGEST_STEPS if t <= last]
            if not steps:
                raise AxisError(f"gene {gene_id}: episode {episode} ends at step {last}, before "
                                f"the default window; capture it with frames or frame_steps")
        label = f"Policy {chr(ord('A') + n)}" if n < 26 else f"Policy {n + 1}"
        tables.append(digest_table(label, digest_rows(ep, steps)))
        key.append({"label": label, "gene": gene_id, "episode": episode, "steps": list(steps),
                    "steps_source": source})
        dt = ep["dt"]
    text = DIGEST_HEADER.format(dt_ms=dt * 1000.0) + "\n\n" + "\n\n".join(tables) + "\n"
    return text, key


# --------------------------------------------------------------------------- #
# Evolution runs (results CSVs, no captures)
# --------------------------------------------------------------------------- #
FAILED_RETURN = -999999.0   # train_xqc_gene.py's sentinel for a gene that did not train
RETURN_COLUMN = "mean_reward"
PANEL_PREFIX = "panel_"     # sota/XQC/behavior_axes.py
_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_RESULTS = os.path.join(_REPO, "sota", "XQC", "llmge", "results")
DEFAULT_AXES_FILE = os.path.join(_REPO, "scripts", "multiaux", "axes_selected.json")
BASELINE_PAIR = (("foot_contact_0", 0.0, 1.0), ("foot_contact_1", 0.0, 1.0))


def read_results_row(path: str) -> dict | None:
    """{column: float} of a gene's results CSV (last row, by name), or None if
    there is no readable file. A cell that is not a number is NaN."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
    except OSError:
        return None
    if len(lines) < 2:
        return None
    row = {}
    for name, value in zip(lines[0].split(","), lines[-1].split(",")):
        try:
            row[name.strip()] = float(value)
        except ValueError:
            row[name.strip()] = float("nan")
    return row


def parse_axis_pair(text: str) -> tuple:
    """((name, lo, hi), (name, lo, hi)) from "name:lo:hi;name:lo:hi" ("," also separates)."""
    pair = []
    for part in text.replace(";", ",").split(","):
        fields = part.strip().split(":")
        try:
            pair.append((fields[0].strip(), float(fields[1]), float(fields[2])))
        except (IndexError, ValueError):
            raise AxisError(f"bad axis {part!r} in {text!r}: expected name:lo:hi") from None
    if len(pair) != ARCHIVE_AXES:
        raise AxisError(f"{text!r}: the comparison needs exactly {ARCHIVE_AXES} axes, got {len(pair)}")
    return tuple(pair)


def selected_axis_pairs(path: str) -> dict:
    """{arm: axis pair} from axes_selected.json, plus the foot-contact baseline."""
    pairs = {BASELINE_ARM: BASELINE_PAIR}
    try:
        with open(path, encoding="utf-8") as f:
            arms = json.load(f)["arms"]
        for arm, axes in arms.items():
            pairs[arm] = tuple((a["name"], float(a["lo"]), float(a["hi"])) for a in axes)
            if len(pairs[arm]) != ARCHIVE_AXES:
                raise AxisError(f"{path}: arm {arm} has {len(pairs[arm])} axes, need {ARCHIVE_AXES}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise AxisError(f"cannot read the selected axes {path}: {exc}") from exc
    return pairs


def _read_csv_rows(path: str) -> list:
    with open(path, encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f if line.strip()]
    header = lines[0].split(",")
    return [dict(zip(header, line.split(","))) for line in lines[1:]]


def load_run(name: str, run_dir: str, results_dir: str, first: int | None = None) -> dict:
    """One run's genes from the driver's logs and the results CSVs.

    Returns {"name", "dir", "own": axis pair, "bins", "logged", "evaluated"
    (distinct genes), "ids"/"rows" of the valid genes in evaluation order (cut
    to ``first``), "logged_cells" (the driver's own count, None if
    the cut makes it incomparable), "generations"}.
    """
    islands = [d for d in sorted(os.listdir(run_dir)) if d.startswith("island_")] \
        if os.path.isdir(run_dir) else []
    logs = [os.path.join(run_dir, d) for d in islands
            if os.path.isfile(os.path.join(run_dir, d, "gene_log.csv"))]
    if len(logs) != 1:
        raise AxisError(f"run {name}: expected one {run_dir}/island_*/gene_log.csv, found {len(logs)} "
                        "(written by run_improved.py after each generation)")
    try:
        gene_rows = _read_csv_rows(os.path.join(logs[0], "gene_log.csv"))
        archive_rows = _read_csv_rows(os.path.join(logs[0], "archive_log.csv"))
        own = parse_axis_pair(archive_rows[-1]["descriptors"])
        bins = int(archive_rows[-1]["bins"])
        logged_cells = int(archive_rows[-1]["cells"])
    except (OSError, IndexError, KeyError, ValueError) as exc:
        raise AxisError(f"run {name}: cannot read gene_log.csv / archive_log.csv in {logs[0]}: {exc}") from exc
    seen, ids, rows = set(), [], []
    for entry in gene_rows:
        gene_id = entry.get("gene_id", "")
        if not gene_id or gene_id in seen:
            continue    # an unchanged offspring is its parent again, not a new gene
        seen.add(gene_id)
        row = read_results_row(os.path.join(results_dir, f"{gene_id}_results.csv"))
        if row is None or not math.isfinite(row.get(RETURN_COLUMN, float("nan"))) \
                or row[RETURN_COLUMN] <= FAILED_RETURN:
            continue
        if first is not None and len(ids) >= first:
            continue
        ids.append(gene_id)
        rows.append(row)
    cut = first is not None and len(ids) >= first
    return {"name": name, "dir": os.path.abspath(run_dir), "own": own, "bins": bins,
            "logged": len(gene_rows), "evaluated": len(seen), "ids": ids, "rows": rows,
            "logged_cells": None if cut else logged_cells,
            "generations": len({e.get("generation") for e in gene_rows})}


def build_runs_report(runs: Sequence[dict], extra_pairs: dict | None = None, grid: int = GRID,
                      n_subsets: int = N_SUBSETS, seed: int = SUBSET_SEED) -> dict:
    """Compare runs (load_run results): archives on every axis pair, and the yardstick."""
    names = [run["name"] for run in runs]
    if len(set(names)) != len(names):
        raise AxisError(f"duplicate run names in {names}")
    # Axis pairs by label: each run's own grid first, then the other arms.
    pairs = {}
    for run in runs:
        if run["own"] not in pairs.values():
            pairs[run["name"]] = run["own"]
    for label, pair in (extra_pairs or {}).items():
        if pair not in pairs.values():
            pairs[label if label not in pairs else f"{label} (axes file)"] = pair
    total = sum(len(run["ids"]) for run in runs)
    if total < 3:
        raise AxisError(f"only {total} valid genes over all runs (need at least 3)")

    def column(run, name):
        return np.asarray([row.get(name, float("nan")) for row in run["rows"]], dtype=float)

    panel_names = [name for name, _ in PANEL]
    panel = np.vstack([np.column_stack([column(run, PANEL_PREFIX + name) for name in panel_names])
                       for run in runs if run["ids"]])
    yardstick = Yardstick(panel, panel_names)
    floor = min(float(column(run, RETURN_COLUMN).min()) for run in runs if run["ids"])

    out_runs, offset = [], 0
    for run in runs:
        n = len(run["ids"])
        returns = column(run, RETURN_COLUMN)
        mine = yardstick.restrict(np.arange(offset, offset + n))
        offset += n
        cache, archives = {}, []
        for label, pair in pairs.items():
            (x_name, x_lo, x_hi), (y_name, y_lo, y_hi) = pair
            own = pair == run["own"]
            archive = build_archive(column(run, x_name), column(run, y_name), returns,
                                    run["bins"] if own else grid,
                                    ranges=((x_lo, x_hi), (y_lo, y_hi)), floor=floor)
            elites = archive["elites"]
            archives.append({
                "axes": label, "own": own, "names": [x_name, y_name],
                "ranges": archive["ranges"], "grid": archive["grid"], "cells": archive["cells"],
                "filled": archive["filled"], "unplaced": archive["unplaced"],
                "qd_raw": float(returns[elites].sum()) if elites else 0.0,
                "qd_score": archive["qd_score"], "best_return": archive["best_return"],
                "mean_return": archive["mean_return"],
                "elite_genes": [run["ids"][i] for i in elites],
                "yardstick": compare_to_baselines(mine, elites, returns, n_subsets, seed, cache)})
        own_filled = next((a["filled"] for a in archives if a["own"]), None)
        out_runs.append({
            "name": run["name"], "dir": run["dir"], "own_axes": [list(a) for a in run["own"]],
            "bins": run["bins"], "generations": run["generations"], "logged": run["logged"],
            "evaluated": run["evaluated"], "valid": n,
            "best_return": float(returns.max()) if n else float("nan"),
            "mean_return": float(returns.mean()) if n else float("nan"),
            "missing_panel_values": int((~np.isfinite(np.column_stack(
                [column(run, PANEL_PREFIX + name) for name in panel_names]))).sum()) if n else 0,
            "logged_cells": run["logged_cells"],
            "cells_match_log": None if run["logged_cells"] is None else run["logged_cells"] == own_filled,
            "archives": archives})
    return {"schema": SCHEMA, "kind": "runs",
            "settings": {"grid": grid, "n_subsets": n_subsets, "seed": seed, "qd_floor": floor,
                         "panel_z_clip": PANEL_Z_CLIP},
            "axis_pairs": {label: [list(a) for a in pair] for label, pair in pairs.items()},
            "panel": {"features": yardstick.names, "bandwidth": yardstick.bandwidth,
                      "missing_values": yardstick.missing, "genes": total},
            "runs": out_runs}


def render_runs_markdown(report: dict) -> str:
    settings = report["settings"]
    lines = ["# Evolution runs: archives on every arm's axes, and the neutral yardstick", ""]
    lines += _table(["run", "own axes", "bins", "generations", "genes evaluated", "valid",
                     "best return", "mean return"],
                    [[r["name"], " x ".join(a[0] for a in r["own_axes"]), r["bins"], r["generations"],
                      r["evaluated"], r["valid"], _fmt(r["best_return"], 0), _fmt(r["mean_return"], 0)]
                     for r in report["runs"]])
    for r in report["runs"]:
        if r["cells_match_log"] is False:
            lines += [f"Note: run `{r['name']}`: {r['logged_cells']} cells in the driver's log, but its "
                      "valid genes re-binned on its own axes fill another number (a results CSV "
                      "changed or is missing, or a generation is not in gene_log.csv).", ""]
    lines += ["## Axis pairs", ""]
    lines += _table(["label", "x [lo, hi]", "y [lo, hi]"],
                    [[label] + [f"`{n}` [{_fmt(lo, 3)}, {_fmt(hi, 3)}]" for n, lo, hi in pair]
                     for label, pair in report["axis_pairs"].items()])
    lines += ["## Archives", "",
              "Every valid gene of the run re-binned on the pair's fixed ranges (values outside "
              "fall in the edge bins), elite = highest return in the cell. A run's own pair uses "
              f"its own bins per axis, the others {settings['grid']}. QD raw = sum of elite "
              f"returns; QD = sum of (elite return - {_fmt(settings['qd_floor'], 1)}), the lowest "
              "return of any compared gene. A run fills its own axes because it selected on them: "
              "read the rows on the other pairs and the yardstick.", ""]
    rows = []
    for r in report["runs"]:
        for a in r["archives"]:
            rows.append([r["name"], a["axes"] + (" (own)" if a["own"] else ""),
                         f"{a['filled']} / {a['cells']}", _fmt(a["qd_raw"], 0), _fmt(a["qd_score"], 0),
                         _fmt(a["best_return"], 0), _fmt(a["mean_return"], 0), a["unplaced"]])
    lines += _table(["run", "binned on", "cells filled", "QD raw", "QD", "best elite", "mean elite",
                     "unplaced genes"], rows)
    panel = report["panel"]
    lines += ["## Neutral yardstick (held-out panel, logged as panel_ columns)", "",
              f"Panel z-scored over the {panel['genes']} valid genes of all runs together "
              f"({panel['missing_values']} missing values set to the mean; RBF bandwidth "
              f"{_fmt(panel['bandwidth'])}). K = elites of the run on that pair; top-K and the "
              f"{settings['n_subsets']} random K-subsets (seed {settings['seed']}) are drawn from the "
              "same run's valid genes. `pct` = the elites' percentile within the random subsets.", ""]
    labels = {"mean_pairwise_distance": "Mean pairwise distance", "vendi": "Vendi score",
              "panel_coverage": "Panel coverage"}
    for metric in Yardstick.METRICS:
        rows = []
        for r in report["runs"]:
            for a in r["archives"]:
                y = (a["yardstick"] or {}).get(metric)
                if not y:
                    rows.append([r["name"], a["axes"], 0, "", "", "", "", ""])
                    continue
                rows.append([r["name"], a["axes"] + (" (own)" if a["own"] else ""), a["filled"],
                             _fmt(y["elites"]), _fmt(y["top_k_by_return"]), _fmt(y["random_mean"]),
                             f"{_fmt(y['random_p2_5'])} .. {_fmt(y['random_p97_5'])}",
                             _fmt(y["percentile_in_random"], 1)])
        lines += [f"### {labels[metric]}", ""]
        lines += _table(["run", "binned on", "K", "elites", "top-K by return", "random mean",
                         "random 2.5 .. 97.5", "pct"], rows)
    return "\n".join(lines).rstrip() + "\n"


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p):
        p.add_argument("--captures", required=True,
                       help="captures root: <root>/<gene_id>/states.npz (capture_xqc_rollout.py)")
        p.add_argument("--out", required=True, help="output directory")
        p.add_argument("--min-steps", type=int, default=MIN_STEPS,
                       help="an episode needs this many steps to count (default %(default)s)")

    p = sub.add_parser("sets", help="choose the gene sets shown to both proposers")
    common(p)
    p.add_argument("--min-return", type=float, default=DEFAULT_MIN_RETURN)
    p.add_argument("--sets-per-tercile", type=int, default=4)
    p.add_argument("--set-size", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("digest", help="telemetry text for the text-only arm")
    common(p)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--genes", nargs="+", help="gene ids -> OUT/digest.txt")
    group.add_argument("--sets", help="sets.json from `sets` -> OUT/<set id>.txt each")
    p.add_argument("--episode", type=int, default=0,
                   help="the episode whose clip is shown (default %(default)s)")

    p = sub.add_parser("report", aliases=["screen", "compare"],
                       help="screen the arms' axes and compare the induced archives")
    common(p)
    p.add_argument("--axes", nargs="+", default=[], metavar="FILE",
                   help='arm files {"arm": ..., "axes": [...]}; the baseline arm is built in')
    p.add_argument("--grid", type=int, default=GRID, help="archive cells per axis")
    p.add_argument("--subsets", type=int, default=N_SUBSETS,
                   help="random K-subsets for the yardstick baseline")
    p.add_argument("--seed", type=int, default=SUBSET_SEED, help="seed of the random subsets")
    p.add_argument("--panel-arm", action="store_true",
                   help="also screen the held-out panel's own features as an arm (an upper "
                        "reference: the yardstick is not neutral for it)")

    p = sub.add_parser("runs", help="compare evolution runs from their results CSVs")
    p.add_argument("--run", action="append", required=True, metavar="NAME=RUN_DIR",
                   help="a run directory (holds island_*/gene_log.csv); repeat per run")
    p.add_argument("--results", default=DEFAULT_RESULTS,
                   help="directory of <gene_id>_results.csv (default %(default)s)")
    p.add_argument("--axes-file", default=DEFAULT_AXES_FILE,
                   help="axes_selected.json: its arms' pairs are compared too, whether or not a "
                        "run used them ('' = only the given runs' own pairs)")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--first", type=int, default=None, metavar="N",
                   help="use only each run's first N valid genes (equal progress)")
    p.add_argument("--grid", type=int, default=GRID, help="cells per axis on another run's pair")
    p.add_argument("--subsets", type=int, default=N_SUBSETS,
                   help="random K-subsets for the yardstick baseline")
    p.add_argument("--seed", type=int, default=SUBSET_SEED, help="seed of the random subsets")
    return parser


def main_runs(args) -> int:
    if args.grid < 1 or args.subsets < 1 or (args.first is not None and args.first < 1):
        raise AxisError("--grid, --subsets and --first must be >= 1")
    runs = []
    for spec in args.run:
        name, sep, run_dir = spec.partition("=")
        if not sep or not name.strip() or not run_dir.strip():
            raise AxisError(f"--run {spec!r}: expected NAME=RUN_DIR")
        runs.append(load_run(name.strip(), run_dir.strip(), args.results, args.first))
    extra = selected_axis_pairs(args.axes_file) if args.axes_file else {}
    report = build_runs_report(runs, extra, args.grid, args.subsets, args.seed)
    report["results"] = os.path.abspath(args.results)
    report["first"] = args.first
    os.makedirs(args.out, exist_ok=True)
    _write_json(os.path.join(args.out, "runs.json"), report)
    _write_text(os.path.join(args.out, "runs.md"), render_runs_markdown(_jsonable(report)))
    for run in report["runs"]:
        own = next(a for a in run["archives"] if a["own"])
        print(f"[axes] run {run['name']}: {run['valid']} valid of {run['evaluated']} genes; own axes "
              f"{' x '.join(own['names'])}: {own['filled']} / {own['cells']} cells, QD raw "
              f"{own['qd_raw']:.0f}")
    print(f"[axes] wrote runs.json and runs.md to {args.out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "runs":
            return main_runs(args)
        if args.min_steps < 1:
            raise AxisError("--min-steps must be >= 1")
        os.makedirs(args.out, exist_ok=True)
        if args.command == "digest":
            if args.genes:
                jobs = [("digest", args.genes)]
            else:
                with open(args.sets, encoding="utf-8") as f:
                    jobs = [(s["id"], s["genes"]) for s in json.load(f)["sets"]]
            keys = {}
            for name, gene_ids in jobs:
                text, keys[name] = build_digest(args.captures, gene_ids, args.episode)
                _write_text(os.path.join(args.out, f"{name}.txt"), text)
            _write_json(os.path.join(args.out, "digest_key.json"), keys)
            print(f"[axes] wrote {len(jobs)} digest(s) + digest_key.json to {args.out}")
            return 0

        genes, skipped = load_captures(args.captures)
        if skipped:
            print(f"[axes] skipped {len(skipped)} gene(s) without states.npz: "
                  f"{', '.join(skipped[:10])}{' ...' if len(skipped) > 10 else ''}")
        if args.command == "sets":
            sets = choose_sets(genes, args.min_return, args.min_steps, args.sets_per_tercile,
                               args.set_size, args.seed)
            sets["captures"] = os.path.abspath(args.captures)
            _write_json(os.path.join(args.out, "sets.json"), sets)
            print(f"[axes] {sets['walkers']} walkers of {len(genes)} genes -> "
                  f"{len(sets['sets'])} sets in {os.path.join(args.out, 'sets.json')}")
            return 0

        if args.grid < 1 or args.subsets < 1:
            raise AxisError("--grid and --subsets must be >= 1")
        arms = [read_arm_file(path) for path in args.axes]
        report = build_report(genes, skipped, arms, args.grid, args.min_steps, args.subsets,
                              args.seed, args.panel_arm)
        report["captures"] = os.path.abspath(args.captures)
        _write_json(os.path.join(args.out, "report.json"), report)
        _write_text(os.path.join(args.out, "report.md"), render_markdown(_jsonable(report)))
        counts = report["genes"]
        print(f"[axes] {counts['valid']} valid genes ({len(counts['non_walkers'])} non-walkers, "
              f"{len(counts['skipped_no_states'])} skipped)")
        for arm in report["arms"]:
            archive = arm["archive"]
            state = (f"archive {' x '.join(arm['archive_axes'])}: {archive['filled']} cells, "
                     f"QD {archive['qd_score']:.0f}") if archive else "no archive"
            screened = (f"{len(arm['accepted'])} accepted of {len(arm['axes'])}"
                        if arm["gated"] else "not screened")
            print(f"[axes] arm {arm['arm']}: {screened}; {state}")
        print(f"[axes] wrote report.json and report.md to {args.out}")
        return 0
    except AxisError as exc:
        print(f"[axes] ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
