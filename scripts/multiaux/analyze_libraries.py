#!/usr/bin/env python3
"""Stage 1 analysis: what did the VLM write in each emission mode?

Reads every LIBRARY_DIR/library_*.json written by src/aux_library.py (one file
per mode x sample) and writes LIBRARY_DIR/report.md and report.json:

per mode
  samples, usable rate, valid components per sample, the emitter's rejection
  reasons, copy-flag rates (matches_hand, matches_legacy_example; per library
  and per component), the obs indices and info keys the components read, and
  each component's highest token similarity to the hand-written library.
  Component statistics cover every valid component the model wrote, including
  those of unusable samples (unused_valid_components): they describe what the
  model writes in that mode, not only what Stage 2 trains with.
between modes
  obs-index usage, visual vs text and visual vs blank: chi-square on the
  mode x index table of component counts, plus a permutation p-value that
  shuffles whole libraries between the two modes (components of one library are
  not independent, so the permutation p is the one the README pre-registers)
  mean pairwise code similarity (normalized-token Jaccard) of components from
  different samples, within each mode and across modes
picks
  the library each mode contributes to Stage 2, by the pre-registered rule
  PICK_RULE below. launch_stage2b.sh reads report.json["picks"].
replicates
  per mode, the other usable libraries in sample-index order (REPLICATE_RULE):
  the extra library draws Stage 2b trains for visual and text
  (launch_stage2b.sh EXTRA_DRAWS reads report.json["replicates"]).

Usable means the file loads as a PBRS library with the exact loader the training
env uses (xqc/envs/multi_aux.py: load as state-only components) and the emitter
did not mark it unusable. Every library is re-validated here, so a pick is
always a library train_arm.sbatch can load.

Run in the XQC venv (xqc.envs imports gymnasium):
    python scripts/multiaux/analyze_libraries.py --library-dir $MULTIAUX_ROOT/stage1/libraries
Exit code 2 when a requested mode has no usable library (reports still written).

Fields read from a library file (src/aux_library.py owns the format; the
accessors accept a few spellings and fail loudly when the mode or sample index
cannot be found): schema, components[{name, code, flags}],
unused_valid_components, mode, sample, usable, error, model_id,
rejected[{name, reason}], and the copy flags matches_hand /
matches_legacy_example (per component under "flags", or at library level).
File names library_<mode>_s<k>.json are the fallback for mode and sample.
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import io
import itertools
import json
import math
import os
import re
import sys
import tokenize

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
XQC_DIR = os.path.join(REPO, "sota", "XQC")
if XQC_DIR not in sys.path:
    sys.path.insert(0, XQC_DIR)

DEFAULT_MODES = ("visual", "blank", "shuffled", "text")
COMPARISONS = (("visual", "text"), ("visual", "blank"))
#: Component-direction alignment (exploratory) also compares visual with shuffled.
ALIGN_COMPARISONS = COMPARISONS + (("visual", "shuffled"),)
COPY_FLAGS = ("matches_hand", "matches_legacy_example")
PICK_RULE = ("each mode contributes its sample 0 if usable, else its lowest-index usable "
             "sample; copy flags and similarity do not enter the rule")
REPLICATE_RULE = ("the mode's usable samples other than its pick, in sample-index order; "
                  "Stage 2b trains the first EXTRA_DRAWS of them")
FILENAME_RE = re.compile(r"^library_(?P<mode>[a-z]+)[_-](?:s|sample)?(?P<sample>\d+)\.json$")
COMPONENT_PREFIX_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}:\s+")
SIGNATURE_RE = re.compile(r"^\s*def\s+aux_reward\s*\([^)]*\)\s*:", re.MULTILINE)
#: Walker2d-v5 observation layout (qpos[1:] + qvel), for readable tables.
WALKER_OBS = ("torso_z", "torso_pitch", "r_thigh", "r_knee", "r_foot", "l_thigh", "l_knee", "l_foot",
              "vx", "vz", "pitch_rate", "r_thigh_vel", "r_knee_vel", "r_foot_vel", "l_thigh_vel",
              "l_knee_vel", "l_foot_vel")
NEAR_COPY = 0.8


class LibraryFileError(ValueError):
    pass


# --------------------------------------------------------------------------- #
# Reading library files
# --------------------------------------------------------------------------- #
def _lookup(payload: dict, keys) -> object:
    """First present key, at top level or under a metadata sub-dict."""
    for scope in (payload, payload.get("emission"), payload.get("meta"), payload.get("metadata")):
        if isinstance(scope, dict):
            for key in keys:
                if scope.get(key) is not None:
                    return scope[key]
    return None


def library_mode(payload: dict, path: str) -> str:
    mode = _lookup(payload, ("mode", "emission_mode", "condition"))
    if isinstance(mode, str) and mode:
        return mode
    m = FILENAME_RE.match(os.path.basename(path))
    if m:
        return m.group("mode")
    raise LibraryFileError(f"{path}: cannot tell the emission mode (no 'mode' field, name not library_<mode>_s<k>.json)")


def library_sample(payload: dict, path: str) -> int:
    value = _lookup(payload, ("sample", "sample_index", "sample_idx"))
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    m = FILENAME_RE.match(os.path.basename(path))
    if m:
        return int(m.group("sample"))
    raise LibraryFileError(f"{path}: cannot tell the sample index (no 'sample' field or library_<mode>_s<k>.json name)")


def emitter_usable(payload: dict):
    """The emitter's own verdict: True / False, or None when it gives none."""
    value = _lookup(payload, ("usable",))
    if isinstance(value, bool):
        return value
    status = _lookup(payload, ("status",))
    if isinstance(status, str):
        return status.lower() in ("ok", "usable", "repaired")
    return None


def rejection_reasons(payload: dict) -> list:
    raw = _lookup(payload, ("rejected", "rejected_components", "rejections")) or []
    out = []
    for item in raw if isinstance(raw, list) else [raw]:
        text = item.get("reason") if isinstance(item, dict) else item
        out.append(normalize_reason(str(text)))
    return out


def normalize_reason(text: str, names=()) -> str:
    """Histogram key: quoted names and digits folded, one line, bounded.

    ``names``: component names a "<name>: " prefix may carry (multi_aux's
    loader messages); stripped so one reason counts once across libraries.
    """
    text = text.strip()
    m = COMPONENT_PREFIX_RE.match(text)
    if m and text[:m.end()].split(":")[0] in set(names):
        text = text[m.end():]
    text = re.sub(r"'[^']*'|\"[^\"]*\"", "'…'", text)
    text = re.sub(r"\d+", "#", text)
    text = re.sub(r"\s+", " ", text)
    return text[:90] or "(empty)"


def _flag_value(d, flag):
    if not isinstance(d, dict):
        return None
    for scope in (d, d.get("copy_flags"), d.get("flags")):
        if isinstance(scope, dict) and isinstance(scope.get(flag), bool):
            return scope[flag]
    return None


def written_components(payload: dict) -> list:
    """Every valid component the model wrote: the library's own, plus those the
    emitter kept aside because the sample had too few (unused_valid_components)."""
    out = []
    for key, in_library in (("components", True), ("unused_valid_components", False)):
        for spec in payload.get(key) or []:
            out.append((spec if isinstance(spec, dict) else {}, in_library))
    return out


def copy_flags(payload: dict) -> dict:
    """Library-level copy flags: a library field, else any flagged written
    component; None when nothing records the flag."""
    out = {}
    for flag in COPY_FLAGS:
        value = _flag_value(payload, flag)
        if value is None:
            known = [v for v in (_flag_value(c, flag) for c, _ in written_components(payload)) if v is not None]
            value = any(known) if known else None
        out[flag] = value
    return out


# --------------------------------------------------------------------------- #
# What a component reads
# --------------------------------------------------------------------------- #
_AST_INDEX = getattr(ast, "Index", ())  # Python < 3.9 wraps subscripts in ast.Index


def _const(node):
    if isinstance(node, _AST_INDEX):
        node = node.value
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        inner = _const(node.operand)
        if isinstance(inner, (int, float)) and not isinstance(inner, bool):
            return -inner
    return None


def _is_obs_expr(node, aliases) -> bool:
    """obs, an alias of it, or np.asarray(obs) / np.array(obs, ...) / obs.copy()."""
    if isinstance(node, ast.Name):
        return node.id in aliases
    if isinstance(node, ast.Call):
        if node.args and isinstance(node.func, ast.Attribute) and node.func.attr in ("asarray", "array", "ravel", "float32", "float64"):
            return _is_obs_expr(node.args[0], aliases)
        if isinstance(node.func, ast.Attribute) and node.func.attr in ("copy", "ravel", "flatten"):
            return _is_obs_expr(node.func.value, aliases)
    return False


def _indices(slice_node, obs_dim: int):
    """Set of obs indices for a constant index or slice; None when not constant."""
    if isinstance(slice_node, _AST_INDEX):
        slice_node = slice_node.value
    if isinstance(slice_node, ast.Slice):
        parts = []
        for part in (slice_node.lower, slice_node.upper, slice_node.step):
            if part is None:
                parts.append(None)
                continue
            value = _const(part)
            if not isinstance(value, int) or isinstance(value, bool):
                return None
            parts.append(value)
        return set(range(obs_dim)[slice(*parts)])
    value = _const(slice_node)
    if isinstance(value, int) and not isinstance(value, bool):
        return {value + obs_dim if value < 0 else value}
    return None


def code_references(code: str, obs_dim: int = 17) -> dict:
    """Obs indices and info keys a snippet reads (constant subscripts only)."""
    tree = ast.parse(code)
    aliases = {"obs"}
    for _ in range(4):  # aliases of aliases
        for node in ast.walk(tree):
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name) and _is_obs_expr(node.value, aliases)):
                aliases.add(node.targets[0].id)
    obs, info, dynamic = set(), set(), False
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            if _is_obs_expr(node.value, aliases):
                idx = _indices(node.slice, obs_dim)
                if idx is None:
                    dynamic = True
                else:
                    obs |= idx
            elif isinstance(node.value, ast.Name) and node.value.id == "info":
                key = _const(node.slice)
                if isinstance(key, str):
                    info.add(key)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "get" and isinstance(node.func.value, ast.Name)
              and node.func.value.id == "info" and node.args):
            key = _const(node.args[0])
            if isinstance(key, str):
                info.add(key)
    return {"obs": sorted(obs), "info": sorted(info), "dynamic_obs_index": dynamic,
            "out_of_range": sorted(i for i in obs if not 0 <= i < obs_dim)}


# --------------------------------------------------------------------------- #
# Code similarity
# --------------------------------------------------------------------------- #
_SKIP_OPS = {"(", ")", ",", ":", "{", "}"}


def code_tokens(code: str) -> frozenset:
    """Normalized-token features of a snippet: its token unigrams and bigrams.

    Normalization: the shared aux_reward signature, comments and layout are
    dropped, as are parentheses and commas; float literals fold to <num> (scales
    and thresholds are tuning, not content) while integer literals stay, since
    obs[1] (pitch) and obs[8] (forward speed) are different components. Bigrams
    keep structure: exp(-obs[1]**2) and exp(-square(obs[1]/0.3)) share most
    unigrams but few bigrams.
    """
    body = SIGNATURE_RE.sub("", code, count=1)
    seq = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(body).readline):
            if tok.type == tokenize.NAME:
                seq.append(tok.string)
            elif tok.type == tokenize.NUMBER:
                seq.append(tok.string if tok.string.isdigit() else "<num>")
            elif tok.type == tokenize.STRING:
                seq.append(tok.string.strip("'\""))
            elif tok.type == tokenize.OP and tok.string not in _SKIP_OPS:
                seq.append(tok.string)
    except (tokenize.TokenError, IndentationError, SyntaxError):
        seq = re.findall(r"[A-Za-z_]\w*|\d+", body)
    return frozenset(seq) | frozenset(zip(seq, seq[1:]))


def jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


# --------------------------------------------------------------------------- #
# Chi-square without scipy
# --------------------------------------------------------------------------- #
def _gamma_q(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) (series / Lentz continued fraction)."""
    if x <= 0:
        return 1.0
    log_pre = -x + a * math.log(x) - math.lgamma(a)
    if x < a + 1:
        term = total = 1.0 / a
        ap = a
        for _ in range(10000):
            ap += 1
            term *= x / ap
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return max(0.0, 1.0 - total * math.exp(log_pre))
    tiny = 1e-300
    b = x + 1 - a
    c = 1 / tiny
    d = 1 / b
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1 / d
        delta = d * c
        h *= delta
        if abs(delta - 1) < 1e-15:
            break
    return min(1.0, math.exp(log_pre) * h)


def chi2_sf(x: float, dof: int) -> float:
    try:
        from scipy.stats import chi2  # type: ignore
        return float(chi2.sf(x, dof))
    except ImportError:
        return _gamma_q(dof / 2.0, x / 2.0)


def chi_square(table: np.ndarray) -> tuple:
    """Pearson chi-square of a contingency table, all-zero rows/columns dropped."""
    t = np.asarray(table, dtype=float)
    t = t[t.sum(axis=1) > 0][:, t.sum(axis=0) > 0]
    if t.shape[0] < 2 or t.shape[1] < 2:
        return float("nan"), 0
    expected = np.outer(t.sum(axis=1), t.sum(axis=0)) / t.sum()
    stat = float(((t - expected) ** 2 / expected).sum())
    return stat, (t.shape[0] - 1) * (t.shape[1] - 1)


def compare_index_usage(rows_a: list, rows_b: list, permutations: int, seed: int) -> dict:
    """Chi-square on summed index counts of two modes + library-level permutation p."""
    a, b = np.asarray(rows_a, dtype=float), np.asarray(rows_b, dtype=float)
    out = {"libraries": [len(a), len(b)]}
    if len(a) == 0 or len(b) == 0:
        return dict(out, chi2=None, dof=0, p_chi2=None, p_perm=None, note="a mode has no libraries")
    stat, dof = chi_square(np.vstack([a.sum(axis=0), b.sum(axis=0)]))
    if not math.isfinite(stat):
        return dict(out, chi2=None, dof=0, p_chi2=None, p_perm=None, note="too few referenced indices")
    pooled = np.vstack([a, b])
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        perm = rng.permutation(len(pooled))
        s, _ = chi_square(np.vstack([pooled[perm[:len(a)]].sum(axis=0), pooled[perm[len(a):]].sum(axis=0)]))
        hits += bool(math.isfinite(s) and s >= stat - 1e-12)
    return dict(out, chi2=stat, dof=dof, p_chi2=chi2_sf(stat, dof),
                p_perm=(hits + 1) / (permutations + 1), permutations=permutations)


# --------------------------------------------------------------------------- #
# Analysis
# --------------------------------------------------------------------------- #
def component_contrast(spec: dict, roles: dict):
    """Does a component score the top parents above the bottom ones on their real states?

    Every component claims "higher = more desirable state". The emitter records
    its mean on each parent's recorded states (stats.parent_means); a component
    is *aligned* when the top group's mean exceeds the bottom group's. Effect =
    (top mean - bottom mean) / the component's std over all recorded states.
    Exploratory: it measures whether what the model wrote matches what the
    parents actually did, which frames could make more accurate than telemetry.
    None when the stats or roles are missing.
    """
    stats = spec.get("stats") if isinstance(spec.get("stats"), dict) else {}
    means = stats.get("parent_means") if isinstance(stats.get("parent_means"), dict) else None
    if not means or stats.get("synthetic"):
        return None
    top = [v for pid, v in means.items() if roles.get(pid) == "top" and isinstance(v, (int, float))]
    bottom = [v for pid, v in means.items() if roles.get(pid) == "bottom" and isinstance(v, (int, float))]
    if not top or not bottom:
        return None
    diff = float(np.mean(top) - np.mean(bottom))
    std = stats.get("std")
    effect = diff / std if isinstance(std, (int, float)) and std > 0 else None
    return {"diff": diff, "effect": effect, "aligned": diff > 0}


def load_samples(library_dir: str, obs_dim: int, hand_tokens: list) -> list:
    from xqc.envs import multi_aux as ma

    paths = sorted(glob.glob(os.path.join(library_dir, "library_*.json")))
    samples = []
    for path in paths:
        with open(path, encoding="utf-8") as fh:
            try:
                payload = json.load(fh)
            except json.JSONDecodeError as exc:
                raise LibraryFileError(f"{path}: not JSON ({exc})") from exc
        if not isinstance(payload, dict):
            raise LibraryFileError(f"{path}: not a JSON object")
        try:
            ma.library_components(payload, state_only=True)
            loader_ok, loader_error = True, None
        except ma.LibraryError as exc:
            loader_ok, loader_error = False, str(exc)
        names = [c.get("name") for c, _ in written_components(payload)]
        roles = {pid: (info or {}).get("role") for pid, info in (payload.get("parents") or {}).items()
                 if isinstance(info, dict)}
        comps = []
        for spec, in_library in written_components(payload):
            code = spec.get("code") if isinstance(spec.get("code"), str) else ""
            ok, reason = ma.validate_component_spec(spec, state_only=True)
            try:
                refs = code_references(code, obs_dim)
            except SyntaxError:
                refs = {"obs": [], "info": [], "dynamic_obs_index": False, "out_of_range": []}
            tokens = code_tokens(code)
            comps.append({
                "name": spec.get("name"), "in_library": in_library, "valid": ok,
                "invalid_reason": reason or None,
                "obs": refs["obs"], "info": refs["info"], "dynamic_obs_index": refs["dynamic_obs_index"],
                "out_of_range": refs["out_of_range"],
                "flags": {f: _flag_value(spec, f) for f in COPY_FLAGS},
                "max_jaccard_hand": max((jaccard(tokens, h) for h in hand_tokens), default=None),
                "contrast": component_contrast(spec, roles),
                "_tokens": tokens,
            })
        verdict = emitter_usable(payload)
        error = _lookup(payload, ("error",))
        samples.append({
            "path": os.path.abspath(path), "file": os.path.basename(path),
            "mode": library_mode(payload, path), "sample": library_sample(payload, path),
            "emitter_usable": verdict, "loader_ok": loader_ok,
            "loader_error": normalize_reason(loader_error, names) if loader_error else None,
            "usable": loader_ok and verdict is not False,
            "n_components": sum(c["in_library"] for c in comps), "n_valid": sum(c["valid"] for c in comps),
            "rejected": rejection_reasons(payload), "copy_flags": copy_flags(payload),
            "error": str(error)[:200] if error else None,
            "components": comps,
            "model_id": _lookup(payload, ("model_id", "model")),
        })
    return samples


def pick_libraries(samples: list, modes) -> dict:
    """The pre-registered pick (PICK_RULE) per mode, or None when no sample is usable."""
    picks = {}
    for mode in modes:
        mine = sorted((s for s in samples if s["mode"] == mode), key=lambda s: s["sample"])
        usable = [s for s in mine if s["usable"]]
        if not usable:
            picks[mode] = None
            continue
        chosen = usable[0]
        first = mine[0] if mine else None
        if chosen["sample"] == 0:
            why = "sample 0 is usable"
        elif first is not None and first["sample"] == 0:
            why = f"sample 0 not usable ({first['loader_error'] or 'emitter marked it unusable'}); lowest-index usable"
        else:
            why = "no sample 0 file; lowest-index usable"
        picks[mode] = {"sample": chosen["sample"], "path": chosen["path"], "file": chosen["file"],
                       "n_components": chosen["n_components"],
                       "components": [c["name"] for c in chosen["components"] if c["in_library"]],
                       "copy_flags": chosen["copy_flags"], "why": why}
    return picks


def replicate_libraries(samples: list, modes, picks: dict) -> dict:
    """Per mode, the usable samples other than the pick, ordered by sample index."""
    out = {}
    for mode in modes:
        pick = picks.get(mode)
        mine = sorted((s for s in samples if s["mode"] == mode and s["usable"]), key=lambda s: s["sample"])
        out[mode] = [{"sample": s["sample"], "path": s["path"], "file": s["file"],
                      "n_components": s["n_components"],
                      "components": [c["name"] for c in s["components"] if c["in_library"]],
                      "copy_flags": s["copy_flags"]}
                     for s in mine if pick is None or s["sample"] != pick["sample"]]
    return out


def _summary(values):
    if not values:
        return {"mean": None, "min": None, "max": None}
    return {"mean": float(np.mean(values)), "min": min(values), "max": max(values)}


def _mean_diff_permutation(a: list, b: list, permutations: int, seed: int) -> dict:
    """Two-sided permutation test of mean(a) - mean(b) over library-level values."""
    out = {"n": [len(a), len(b)], "diff": None, "p_perm": None}
    if not a or not b:
        out["note"] = "not enough libraries"
        return out
    obs = float(np.mean(a) - np.mean(b))
    pooled = np.asarray(list(a) + list(b), dtype=float)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(permutations):
        rng.shuffle(pooled)
        if abs(pooled[:len(a)].mean() - pooled[len(a):].mean()) >= abs(obs) - 1e-12:
            hits += 1
    out.update(diff=obs, p_perm=(hits + 1) / (permutations + 1))
    return out


def analyze(samples: list, modes, obs_dim: int, permutations: int, seed: int) -> dict:
    keys = collections.Counter((s["mode"], s["sample"]) for s in samples)
    dupes = [k for k, n in keys.items() if n > 1]
    if dupes:
        raise LibraryFileError(f"several files claim the same (mode, sample): {sorted(dupes)}")
    all_modes = list(modes) + sorted({s["mode"] for s in samples} - set(modes))
    per_mode = {}
    index_rows = {}
    for mode in all_modes:
        mine = [s for s in samples if s["mode"] == mode]
        comps = [c for s in mine for c in s["components"]]
        flag_rates, comp_flag_rates = {}, {}
        for flag in COPY_FLAGS:
            known = [s["copy_flags"][flag] for s in mine if s["copy_flags"][flag] is not None]
            flag_rates[flag] = (sum(known) / len(known)) if known else None
            known_c = [c["flags"][flag] for c in comps if c["flags"][flag] is not None]
            comp_flag_rates[flag] = (sum(known_c) / len(known_c)) if known_c else None
        obs_counts = collections.Counter(i for c in comps for i in c["obs"])
        info_counts = collections.Counter(k for c in comps for k in c["info"])
        hand_sims = [c["max_jaccard_hand"] for c in comps if c["max_jaccard_hand"] is not None]
        lib_comps = [c for c in comps if c["in_library"] and c["valid"] and c.get("contrast")]
        lib_rates = [float(np.mean([c["contrast"]["aligned"] for c in s["components"]
                                    if c["in_library"] and c["valid"] and c.get("contrast")]))
                     for s in mine if any(c["in_library"] and c["valid"] and c.get("contrast")
                                          for c in s["components"])]
        index_rows[mode] = [[sum(i in c["obs"] for c in s["components"]) for i in range(obs_dim)] for s in mine]
        per_mode[mode] = {
            "samples": len(mine),
            "sample_indices": sorted(s["sample"] for s in mine),
            "usable": sum(s["usable"] for s in mine),
            "usable_rate": (sum(s["usable"] for s in mine) / len(mine)) if mine else None,
            "emitter_loader_disagree": [s["file"] for s in mine
                                        if s["emitter_usable"] is not None and s["emitter_usable"] != s["loader_ok"]],
            "components_per_sample": _summary([s["n_components"] for s in mine]),
            "valid_components_per_sample": _summary([s["n_valid"] for s in mine]),
            "rejection_reasons": dict(collections.Counter(r for s in mine for r in s["rejected"]).most_common()),
            "loader_errors": dict(collections.Counter(s["loader_error"] for s in mine if s["loader_error"]).most_common()),
            "copy_flag_rates": flag_rates,
            "component_copy_flag_rates": comp_flag_rates,
            "emitter_errors": sum(bool(s["error"]) for s in mine),
            "obs_index_counts": {str(i): obs_counts.get(i, 0) for i in range(obs_dim)},
            "components_reading_no_obs_index": sum(not c["obs"] for c in comps),
            "components_with_dynamic_obs_index": sum(c["dynamic_obs_index"] for c in comps),
            "out_of_range_obs_refs": sum(bool(c["out_of_range"]) for c in comps),
            "info_key_counts": dict(info_counts.most_common()),
            "max_jaccard_to_hand": _summary(hand_sims),
            "near_copies_of_hand": sum(v >= NEAR_COPY for v in hand_sims),
            "model_ids": sorted({str(s["model_id"]) for s in mine if s["model_id"]}),
            "contrast_alignment": {
                "components": len(lib_comps),
                "aligned_rate": (float(np.mean([c["contrast"]["aligned"] for c in lib_comps]))
                                 if lib_comps else None),
                "mean_effect": _summary([c["contrast"]["effect"] for c in lib_comps
                                         if c["contrast"]["effect"] is not None]),
                "library_aligned_rates": lib_rates,
            },
        }

    comparisons = {}
    for a, b in COMPARISONS:
        comparisons[f"{a}_vs_{b}"] = compare_index_usage(index_rows.get(a, []), index_rows.get(b, []),
                                                         permutations, seed)

    alignment_tests = {}
    for a, b in ALIGN_COMPARISONS:
        ra = per_mode.get(a, {}).get("contrast_alignment", {}).get("library_aligned_rates") or []
        rb = per_mode.get(b, {}).get("contrast_alignment", {}).get("library_aligned_rates") or []
        alignment_tests[f"{a}_vs_{b}"] = _mean_diff_permutation(ra, rb, permutations, seed)

    by_mode = {m: [(s["sample"], c["_tokens"]) for s in samples if s["mode"] == m for c in s["components"]]
               for m in all_modes}
    similarity = {}
    for ma_, mb in itertools.combinations_with_replacement(all_modes, 2):
        pairs = (itertools.combinations(by_mode[ma_], 2) if ma_ == mb
                 else itertools.product(by_mode[ma_], by_mode[mb]))
        # Components of one library are distinct by design; compare across samples only.
        sims = [jaccard(ta, tb) for (sa, ta), (sb, tb) in pairs if ma_ != mb or sa != sb]
        similarity[f"{ma_}|{mb}"] = {"mean": float(np.mean(sims)) if sims else None, "pairs": len(sims)}
    picks = pick_libraries(samples, modes)
    return {"modes": per_mode, "comparisons": comparisons, "similarity": similarity,
            "contrast_alignment_tests": alignment_tests,
            "picks": picks, "pick_rule": PICK_RULE,
            "replicates": replicate_libraries(samples, modes, picks), "replicate_rule": REPLICATE_RULE,
            "all_modes": all_modes}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _fmt(v, nd=2):
    if v is None:
        return "n/a"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if abs(v) >= 10 ** -nd or v == 0 else f"{v:.1e}"
    return str(v)


def write_report(result: dict, samples: list, out_dir: str, obs_dim: int, library_dir: str) -> None:
    modes = result["all_modes"]
    names = WALKER_OBS if obs_dim == len(WALKER_OBS) else tuple(str(i) for i in range(obs_dim))
    lines = ["# Multi-aux Stage 1: library emission report", "",
             f"Libraries: `{library_dir}` ({len(samples)} files). Pick rule: {PICK_RULE}.", "",
             "## Per mode", "",
             "| mode | samples | usable | errors | valid comps/sample | matches_hand lib / comp | "
             "matches_legacy lib / comp | max sim to hand (mean) | near-copies of hand |",
             "|---|---|---|---|---|---|---|---|---|"]
    for m in modes:
        r = result["modes"][m]
        lib_f, comp_f = r["copy_flag_rates"], r["component_copy_flag_rates"]
        lines.append(
            f"| {m} | {r['samples']} | {r['usable']} ({_fmt(r['usable_rate'])}) | {r['emitter_errors']} | "
            f"{_fmt(r['valid_components_per_sample']['mean'])} | "
            f"{_fmt(lib_f['matches_hand'])} / {_fmt(comp_f['matches_hand'])} | "
            f"{_fmt(lib_f['matches_legacy_example'])} / {_fmt(comp_f['matches_legacy_example'])} | "
            f"{_fmt(r['max_jaccard_to_hand']['mean'])} | {r['near_copies_of_hand']} |")
    lines += ["", "Copy-flag rates: share of libraries with any flagged component / share of components; "
              "n/a = the emitter recorded no such flag.",
              f"Near-copy: normalized-token Jaccard >= {NEAR_COPY} to a hand_walker2d component.", "",
              "## Picks for Stage 2", ""]
    for m in modes:
        p = result["picks"].get(m)
        if p is None:
            lines.append(f"- **{m}**: NO USABLE LIBRARY" if m in result["picks"] else f"- {m}: not a requested mode")
        else:
            flagged = [f for f, v in p["copy_flags"].items() if v]
            lines.append(f"- **{m}**: sample {p['sample']} (`{p['file']}`, {p['n_components']} components: "
                         f"{', '.join(map(str, p['components']))}); {p['why']}"
                         + (f"; FLAGGED {', '.join(flagged)}" if flagged else ""))
    lines += ["", f"## Replicate draws (Stage 2b EXTRA_DRAWS): {REPLICATE_RULE}", ""]
    for m in modes:
        reps = result["replicates"].get(m)
        if reps is not None:
            lines.append(f"- {m}: " + (", ".join(f"sample {r['sample']} (`{r['file']}`)" for r in reps) or "none"))
    lines += ["", "## Obs-index usage (components reading each index)", "",
              "| index | name | " + " | ".join(modes) + " |", "|---|---|" + "---|" * len(modes)]
    for i in range(obs_dim):
        lines.append(f"| {i} | {names[i]} | " + " | ".join(
            str(result["modes"][m]["obs_index_counts"][str(i)]) for m in modes) + " |")
    lines.append("| - | reads no obs index | " + " | ".join(
        str(result["modes"][m]["components_reading_no_obs_index"]) for m in modes) + " |")
    lines += ["", "## Mode comparisons (obs-index usage)", "",
              "| comparison | libraries | chi2 | dof | p (chi2) | p (permutation, pre-registered) |",
              "|---|---|---|---|---|---|"]
    for name, c in result["comparisons"].items():
        lines.append(f"| {name} | {c['libraries'][0]} vs {c['libraries'][1]} | {_fmt(c['chi2'])} | {c['dof']} | "
                     f"{_fmt(c['p_chi2'], 4)} | {_fmt(c['p_perm'], 4)} |" + (f" {c['note']}" if c.get("note") else ""))
    lines += ["", "## Code similarity (mean normalized-token Jaccard, components of different samples)", "",
              "| | " + " | ".join(modes) + " |", "|---|" + "---|" * len(modes)]
    for a in modes:
        row = []
        for b in modes:
            key = f"{a}|{b}" if f"{a}|{b}" in result["similarity"] else f"{b}|{a}"
            row.append(_fmt(result["similarity"][key]["mean"]))
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    lines += ["", "## Do the components point the right way? (exploratory, not a Stage 2 input)", "",
              "A component is *aligned* when its mean on the top parents' recorded states exceeds its mean on "
              "the bottom parents' (every component claims higher = more desirable). Effect = top-bottom "
              "difference over the component's std. Library-level permutation tests compare modes.", "",
              "| mode | components | aligned rate | mean effect | libraries |", "|---|---|---|---|---|"]
    for m in modes:
        ca = result["modes"][m]["contrast_alignment"]
        lines.append(f"| {m} | {ca['components']} | {_fmt(ca['aligned_rate'])} | "
                     f"{_fmt(ca['mean_effect']['mean'])} | {len(ca['library_aligned_rates'])} |")
    lines += ["", "| comparison | libraries | aligned-rate diff | p (permutation) |", "|---|---|---|---|"]
    for name, t in result.get("contrast_alignment_tests", {}).items():
        lines.append(f"| {name} | {t['n'][0]} vs {t['n'][1]} | {_fmt(t['diff'])} | {_fmt(t['p_perm'], 4)} |"
                     + (f" {t['note']}" if t.get("note") else ""))
    lines += ["", "## Info keys read", ""]
    for m in modes:
        keys = result["modes"][m]["info_key_counts"]
        lines.append(f"- {m}: " + (", ".join(f"{k} ({n})" for k, n in keys.items()) or "none"))
    lines += ["", "## Rejections and load failures", ""]
    for m in modes:
        r = result["modes"][m]
        lines.append(f"- {m}: emitter rejections " + (
            "; ".join(f"{k} ({n})" for k, n in r["rejection_reasons"].items()) or "none")
                     + "; loader errors " + ("; ".join(f"{k} ({n})" for k, n in r["loader_errors"].items()) or "none")
                     + (f"; emitter/loader disagree on {', '.join(r['emitter_loader_disagree'])}"
                        if r["emitter_loader_disagree"] else ""))
    lines += ["", "## Files", "", "| file | mode | sample | usable | components | valid | loader error |",
              "|---|---|---|---|---|---|---|"]
    for s in sorted(samples, key=lambda s: (s["mode"], s["sample"])):
        lines.append(f"| {s['file']} | {s['mode']} | {s['sample']} | {s['usable']} | {s['n_components']} | "
                     f"{s['n_valid']} | {s['loader_error'] or ''} |")
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    clean = [{**{k: v for k, v in s.items() if k != "components"},
              "components": [{k: v for k, v in c.items() if k != "_tokens"} for c in s["components"]]}
             for s in samples]
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(result, library_dir=os.path.abspath(library_dir), samples=clean), fh, indent=2)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--library-dir", required=True)
    p.add_argument("--out-dir", default=None, help="default: --library-dir")
    p.add_argument("--modes", default=",".join(DEFAULT_MODES))
    p.add_argument("--hand-library", default=os.path.join(XQC_DIR, "aux_libraries", "hand_walker2d.json"))
    p.add_argument("--obs-dim", type=int, default=17)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    out_dir = args.out_dir or args.library_dir

    with open(args.hand_library, encoding="utf-8") as fh:
        hand = json.load(fh)
    hand_tokens = [code_tokens(c["code"]) for c in hand["components"]]
    samples = load_samples(args.library_dir, args.obs_dim, hand_tokens)
    if not samples:
        print(f"[libraries] no library_*.json in {args.library_dir}", file=sys.stderr)
        return 1
    result = analyze(samples, modes, args.obs_dim, args.permutations, args.seed)
    os.makedirs(out_dir, exist_ok=True)
    write_report(result, samples, out_dir, args.obs_dim, args.library_dir)

    print(f"[libraries] {len(samples)} libraries; pick rule: {PICK_RULE}")
    missing = []
    for m in modes:
        r, pick = result["modes"][m], result["picks"][m]
        print(f"[libraries] {m:<9} {r['samples']} samples, {r['usable']} usable; pick: "
              + (f"sample {pick['sample']} {pick['path']} ({pick['why']})" if pick else "NONE"))
        if pick is None:
            missing.append(m)
    for name, c in result["comparisons"].items():
        print(f"[libraries] {name}: chi2={_fmt(c['chi2'])} dof={c['dof']} p_chi2={_fmt(c['p_chi2'], 4)} "
              f"p_perm={_fmt(c['p_perm'], 4)}")
    print(f"[libraries] wrote {os.path.join(out_dir, 'report.md')} and report.json")
    if missing:
        print(f"[libraries] ERROR: no usable library for mode(s) {', '.join(missing)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
