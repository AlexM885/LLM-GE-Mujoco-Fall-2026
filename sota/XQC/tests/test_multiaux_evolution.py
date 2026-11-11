"""Tests for the multi-aux evolution plumbing: per-gene reward weights.

Covers src/aux_weights.py (numeric mutation and crossover of the
get_reward_kwargs() chunk), src/make_multiaux_seed.py, the run options that
export the library to every training job (src/cfg/run_options.py), the
dispatch in src/llm_mutation.py / src/llm_crossover_fixed.py (no LLM ever
sees the weights), and the legacy single-snippet VLM fixes
(src/vlm_aux_reward.py, templates/AuxReward). Runs in the XQC venv, without
torch or transformers: those are stubbed where the LLM modules import them.

    python -m pytest sota/XQC/tests/test_multiaux_evolution.py -q
"""

from __future__ import annotations

import argparse
import ast
import importlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(XQC_DIR))
SRC = os.path.join(REPO, "src")
for path in (XQC_DIR, SRC):
    if path not in sys.path:
        sys.path.insert(0, path)

import aux_weights as aw  # noqa: E402
import make_multiaux_seed  # noqa: E402
import train_xqc_gene  # noqa: E402

LIB_DIR = os.path.join(XQC_DIR, "aux_libraries")
HAND = os.path.join(LIB_DIR, "hand_walker2d.json")
VELOCITY = os.path.join(LIB_DIR, "velocity_walker2d.json")
HAND_CHEETAH = os.path.join(LIB_DIR, "hand_halfcheetah.json")
HAND_NAMES = ["upright", "height_margin", "forward_speed", "leg_alternation", "steady_pitch"]
BASE_GENE = os.path.join(XQC_DIR, "llmge", "network.py")
LLM_UTILS = os.path.join(SRC, "llm_utils.py")
RUN_OPTIONS = os.path.join(SRC, "cfg", "run_options.py")
CONSTANTS = os.path.join(SRC, "cfg", "constants_Mujoco.py")

ENV_VARS = (
    "LLMGE_ROBOT", "LLMGE_SEED", "LLMGE_ALGO", "USE_LLM_EMITTERS", "LLMGE_SLIDING_BOUNDARIES",
    "LLMGE_PARETO_FRONT_PER_CELL", "LLMGE_ARCHIVE", "LLMGE_USE_VLM", "LLMGE_MULTI_AUX",
    "LLMGE_AUX_LIBRARY", "LLMGE_AUX_MODE", "LLMGE_AUX_INIT_TOTAL", "LLMGE_AUX_WEIGHT_SIGMA",
    "LLMGE_AUX_WEIGHTS", "LLMGE_AUX_GAMMA", "LLMGE_AUX_REWARD_CACHE", "LLMGE_AUX_REWARD_LAM",
    "LLMGE_AUX_REWARD_ANNEAL", "LLMGE_SEED_NETWORK", "LLMGE_FIX_CROSSOVER", "VLM_ENV_ID",
    "MUJOCO_ENV_ID")
AUX_SHAPING_VARS = ("LLMGE_AUX_REWARD_CACHE", "LLMGE_AUX_REWARD_LAM", "LLMGE_AUX_LIBRARY",
                    "LLMGE_AUX_WEIGHTS", "LLMGE_AUX_MODE")


@pytest.fixture(autouse=True)
def _clean_env():
    """Run every test without the run's variables and restore the environment
    after it (autouse, so it is set up before, and undone after, monkeypatch)."""
    saved = dict(os.environ)
    for name in ENV_VARS:
        os.environ.pop(name, None)
    yield
    os.environ.clear()
    os.environ.update(saved)


@pytest.fixture
def seed_path(tmp_path):
    out = tmp_path / "seed_network.py"
    make_multiaux_seed.main(["--library", HAND, "--total", "10", "--out", str(out)])
    return str(out)


def reward_idx(parts):
    (idx,) = [i for i, p in enumerate(parts) if aw.is_reward_chunk(p)]
    return idx


def real_llm_utils():
    """The real split_file / chunk_interface_problem / extract_note / str2bool,
    lifted out of src/llm_utils.py (whose imports need torch and an LLM stack)."""
    names = {"split_file", "_chunk_interface", "chunk_interface_problem", "extract_note", "str2bool"}
    tree = ast.parse(open(LLM_UTILS).read())
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert {n.name for n in nodes} == names
    ns = {"re": re, "argparse": argparse}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), LLM_UTILS, "exec"), ns)
    return ns


# --------------------------------------------------------------------------- #
# Constants mirrored from multi_aux.py (which needs gymnasium)
# --------------------------------------------------------------------------- #
def test_constants_match_multi_aux():
    from xqc.envs import multi_aux as ma
    assert aw.MAX_WEIGHT == ma.MAX_WEIGHT
    assert aw.MAX_COMPONENTS == ma.MAX_COMPONENTS
    assert aw.NAME_RE.pattern == ma.NAME_RE.pattern
    assert aw.LIBRARY_SCHEMA == ma.LIBRARY_SCHEMA


def test_lam_cap_matches_wrapper():
    sys.path.insert(0, os.path.join(REPO, "sota", "MujocoRL"))
    try:
        from aux_reward_wrapper import AuxRewardWrapper
    finally:
        sys.path.remove(os.path.join(REPO, "sota", "MujocoRL"))
    import vlm_aux_reward
    assert vlm_aux_reward.MAX_LAM == AuxRewardWrapper.MAX_LAM
    ro = load_run_options()
    assert ro.VLM_MAX_LAM == AuxRewardWrapper.MAX_LAM


# --------------------------------------------------------------------------- #
# Seed gene
# --------------------------------------------------------------------------- #
def test_seed_gene_validates_with_trainer(seed_path, monkeypatch):
    monkeypatch.setenv("LLMGE_AUX_LIBRARY", HAND)
    gene = train_xqc_gene.load_gene(seed_path)
    overrides, config = train_xqc_gene.gene_overrides(seed_path, gene)
    assert overrides and "hidden_dims_critic" in config
    names = train_xqc_gene.library_names()
    assert names == HAND_NAMES
    weights = train_xqc_gene.reward_weights(gene, names)
    assert list(weights) == HAND_NAMES and all(w == 2.0 for w in weights.values())


def test_seed_gene_layout(seed_path):
    text = open(seed_path).read()
    parts = aw.split_gene(text)
    base = aw.split_gene(open(BASE_GENE).read())
    assert len(parts) == len(base) + 1
    assert [p.strip() for p in parts[:-1]] == [p.strip() for p in base]
    assert reward_idx(parts) == len(parts) - 1
    chunk = parts[-1]
    assert chunk.count("# -- NOTE --") == 2 and "never shown to the LLM" in chunk
    assert "hand_walker2d.json" in chunk
    assert aw.parse_weights(chunk) == dict.fromkeys(HAND_NAMES, 2.0)


def test_check_seed_gene(seed_path):
    assert aw.check_seed_gene(seed_path, HAND, 10.0) == dict.fromkeys(HAND_NAMES, 2.0)
    with pytest.raises(aw.RewardChunkError, match="LLMGE_AUX_INIT_TOTAL"):
        aw.check_seed_gene(seed_path, HAND, 20.0)
    with pytest.raises(aw.RewardChunkError, match="rebuild the seed"):
        aw.check_seed_gene(seed_path, VELOCITY)
    with pytest.raises(aw.RewardChunkError, match="exactly one"):
        aw.check_seed_gene(BASE_GENE, HAND)


def test_seed_total_rounding_and_limits(tmp_path):
    out = tmp_path / "seed3.py"
    make_multiaux_seed.main(["--library", HAND_CHEETAH, "--total", "10", "--out", str(out)])
    w = aw.check_seed_gene(str(out), HAND_CHEETAH, 10.0)
    assert set(w.values()) == {2.5}
    with pytest.raises(aw.RewardChunkError):
        aw.seed_weights(["a"], 101.0)
    with pytest.raises(aw.RewardChunkError):
        aw.seed_weights(["a", "b"], 0.0)


def test_seed_refuses_bad_library_and_overwrite(tmp_path, seed_path):
    bad = json.load(open(HAND))
    bad["components"][0]["code"] = "def aux_reward(obs, action, info):\n    return float(action[0])\n"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(aw.RewardChunkError, match="state-only"):
        make_multiaux_seed.main(["--library", str(path), "--out", str(tmp_path / "x.py")])
    # bonus mode allows action-reading components
    make_multiaux_seed.main(["--library", str(path), "--mode", "bonus", "--out", str(tmp_path / "x.py")])
    bad["components"][0]["code"] = "def aux_reward(obs, action, info):\n    import os\n    return 0.0\n"
    path.write_text(json.dumps(bad))
    with pytest.raises(aw.RewardChunkError):
        make_multiaux_seed.main(["--library", str(path), "--out", str(tmp_path / "y.py")])
    with pytest.raises(SystemExit):
        make_multiaux_seed.main(["--library", HAND, "--total", "5", "--out", seed_path])
    make_multiaux_seed.main(["--library", HAND, "--total", "10", "--out", seed_path])  # same text: ok


# --------------------------------------------------------------------------- #
# Parsing and rendering
# --------------------------------------------------------------------------- #
def chunk_of(body):
    return f"\n# -- NOTE --\n# keep me\n# -- NOTE --\n\ndef get_reward_kwargs():\n{body}\n"


@pytest.mark.parametrize("body, match", [
    ("    return dict(a=True)", "plain number"),
    ("    return dict(a=-1.0)", "plain number"),
    ("    return dict(a=101.0)", "outside"),
    ("    return dict(a=float('nan'))", "plain number"),
    ("    return dict(a=x)", "plain number"),
    ("    return dict(**w)", r"\*\*kwargs"),
    ("    return {'a': 1.0, 'a': 2.0}", "twice"),
    ("    return dict(A=1.0)", "must match"),
    ("    return dict()", "no weights"),
    ("    w = 1.0\n    return dict(a=w)", "single return"),
    ("    return [1.0]", "must return dict"),
])
def test_parse_rejects(body, match):
    with pytest.raises(aw.RewardChunkError, match=match):
        aw.parse_weights(chunk_of(body))


def test_parse_rejects_extra_code_and_args():
    with pytest.raises(aw.RewardChunkError, match="nothing else"):
        aw.parse_weights(chunk_of("    return dict(a=1.0)") + "X = 1\n")
    with pytest.raises(aw.RewardChunkError, match="no arguments"):
        aw.parse_weights("def get_reward_kwargs(scale):\n    return dict(a=1.0)\n")
    with pytest.raises(aw.RewardChunkError, match="does not parse"):
        aw.parse_weights("def get_reward_kwargs(:\n")


def test_is_reward_chunk():
    assert aw.is_reward_chunk(chunk_of("    return dict(a=1.0)"))
    assert aw.is_reward_chunk("def get_reward_kwargs(:\n  broken")  # recognised even unparseable
    assert not aw.is_reward_chunk("# def get_reward_kwargs(): mentioned in a comment\n")
    assert not aw.is_reward_chunk(open(BASE_GENE).read())


def test_render_keeps_everything_but_the_function():
    chunk = chunk_of("    return {'a': 1, 'b_2': 0.5}") + "# trailing comment\n"
    out = aw.render_weights(chunk, {"a": 3.14159265, "b_2": 0.0})
    assert out.startswith("\n# -- NOTE --\n# keep me\n# -- NOTE --\n\n")
    assert out.endswith("    )\n# trailing comment\n")
    assert aw.parse_weights(out) == {"a": 3.142, "b_2": 0.0}
    # a component named like a keyword cannot be a dict(...) keyword argument
    out = aw.render_weights(chunk_of("    return {'a': 1.0}"), {"a": 1.0, "pass": 2.0})
    assert '"pass": 2.0' in out and aw.parse_weights(out) == {"a": 1.0, "pass": 2.0}


def test_chunks_round_trip_through_llm_utils(seed_path, tmp_path):
    lu = real_llm_utils()
    parts = lu["split_file"](seed_path)
    assert parts == aw.split_gene(open(seed_path).read())
    idx = reward_idx(parts)
    note = parts[idx][parts[idx].index("# -- NOTE --"):parts[idx].rindex("# -- NOTE --")]
    child = aw.mutate_reward_parts(parts, idx, 0.5, "network_child.py")
    assert lu["chunk_interface_problem"](parts[idx], child[idx]) is None
    assert note in child[idx]
    assert child[1:idx] == parts[1:idx]
    out = tmp_path / "network_child.py"
    out.write_text("# --OPTION--".join(child))
    reparsed = lu["split_file"](str(out))
    assert len(reparsed) == len(parts) and aw.parse_weights(reparsed[idx]) == aw.parse_weights(child[idx])
    assert lu["extract_note"](reparsed[idx]).startswith("# -- NOTE --\n# Reward-weight gene")


# --------------------------------------------------------------------------- #
# Mutation
# --------------------------------------------------------------------------- #
def test_mutation_keeps_keys_order_and_bounds():
    rng = np.random.default_rng(0)
    for start in ({"a": 0.0, "b": 0.001, "c": 99.9, "d": 100.0}, dict.fromkeys(HAND_NAMES, 2.0)):
        w = dict(start)
        for _ in range(300):
            w = aw.mutate_weights(w, 1.0, rng)
            assert list(w) == list(start)
            assert all(0.0 <= v <= aw.MAX_WEIGHT and math.isfinite(v) for v in w.values())
            assert aw.parse_weights(aw.render_weights(chunk_of("    return dict(a=1.0)"), w)) == w


def test_mutation_revives_and_switches_off():
    revived = switched_off = 0
    for i in range(200):
        rng, _ = aw.rng_for(f"network_{i}.py")
        w = aw.mutate_weights({"dead": 0.0, "small": 0.05, "big": 4.0}, 0.5, rng)
        revived += w["dead"] > 0
        switched_off += w["small"] == 0
    assert 50 < revived < 150          # about half
    assert switched_off > 0


def test_mutation_all_zero_gene_moves():
    rng = np.random.default_rng(1)
    for _ in range(20):
        assert aw.mutate_weights({"a": 0.0}, 0.5, rng) != {"a": 0.0}


def test_mutation_reproducible_per_filename(seed_path):
    parts = aw.split_gene(open(seed_path).read())
    idx = reward_idx(parts)
    a = aw.mutate_reward_parts(parts, idx, 0.5, "/x/models/network_xXxAAA.py")
    b = aw.mutate_reward_parts(parts, idx, 0.5, "/elsewhere/network_xXxAAA.py")
    c = aw.mutate_reward_parts(parts, idx, 0.5, "/x/models/network_xXxBBB.py")
    assert a == b
    assert aw.parse_weights(a[idx]) != aw.parse_weights(c[idx])
    assert "RewardWeightsMutated" in a[0] and "sigma=0.5" in a[0]
    assert a[0].endswith(parts[0])


def test_sigma_zero_freezes_weights(seed_path):
    parts = aw.split_gene(open(seed_path).read())
    idx = reward_idx(parts)
    assert idx in aw.mutable_chunk_indices(parts, 0.5)
    assert idx not in aw.mutable_chunk_indices(parts, 0.0)
    assert aw.mutable_chunk_indices(parts, 0.0) == [i for i in range(1, len(parts)) if i != idx]
    assert aw.mutate_weights({"a": 1.0}, 0.0, np.random.default_rng(0)) == {"a": 1.0}
    with pytest.raises(aw.RewardChunkError):
        aw.mutate_weights({"a": 1.0}, -0.1, np.random.default_rng(0))


# --------------------------------------------------------------------------- #
# Crossover
# --------------------------------------------------------------------------- #
def test_crossover_mixes_keys():
    names = [f"c{i}" for i in range(8)]
    wx = {n: float(i + 1) for i, n in enumerate(names)}
    wy = {n: float(10 * (i + 1)) for i, n in enumerate(names)}
    seen_x = seen_y = 0
    for i in range(50):
        rng, _ = aw.rng_for(f"network_{i}.py")
        child, from_y = aw.crossover_weights(wx, wy, rng)
        assert list(child) == names
        for n in names:
            assert child[n] == (wy[n] if n in from_y else wx[n])
        assert from_y                       # never a copy of x
        seen_x += len(names) - len(from_y)
        seen_y += len(from_y)
    assert seen_x > 100 and seen_y > 100


def test_crossover_single_component_and_identical_parents():
    rng = np.random.default_rng(0)
    for _ in range(10):
        assert aw.crossover_weights({"v": 1.0}, {"v": 3.0}, rng)[0] == {"v": 3.0}
    assert aw.crossover_weights({"v": 1.0}, {"v": 1.0}, rng)[0] == {"v": 1.0}
    with pytest.raises(aw.RewardChunkError, match="different components"):
        aw.crossover_weights({"a": 1.0}, {"b": 1.0}, rng)


def test_crossover_parts(seed_path):
    px = aw.split_gene(open(seed_path).read())
    idx = reward_idx(px)
    py = aw.mutate_reward_parts(px, idx, 0.5, "network_y.py")
    child = aw.crossover_reward_parts(px, py, idx, "network_child.py")
    wx, wy, wc = (aw.parse_weights(p[idx]) for p in (px, py, child))
    assert all(wc[n] in (wx[n], wy[n]) for n in HAND_NAMES) and wc != wx
    assert "RewardWeightsCrossed" in child[0]
    assert child[1:idx] == px[1:idx]
    with pytest.raises(aw.RewardChunkError, match="only one parent"):
        aw.crossover_reward_parts(px, aw.split_gene(open(BASE_GENE).read()) + [""], idx, "n.py")


def test_llm_chunk_pairs_skip_reward_chunk(seed_path):
    parts = aw.split_gene(open(seed_path).read())
    pairs = aw.llm_chunk_pairs(parts, parts)
    assert [i for _, _, i in pairs] == [i for i in range(1, len(parts)) if i != reward_idx(parts)]
    assert not any("get_reward_kwargs" in x for x, _, _ in pairs)


# --------------------------------------------------------------------------- #
# Run options
# --------------------------------------------------------------------------- #
def load_run_options(**env):
    """A fresh run_options module, imported with exactly ``env`` set."""
    for name in ENV_VARS:
        os.environ.pop(name, None)
    os.environ.update(env)
    spec = importlib.util.spec_from_file_location("run_options_under_test", RUN_OPTIONS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def multi_aux_env(library=HAND, **extra):
    return {"LLMGE_SEED": "xqc", "LLMGE_MULTI_AUX": "1", "LLMGE_AUX_LIBRARY": library, **extra}


def run_prefix(prefix, tmp_path):
    """Environment a job sees after the prefix, starting from stray values."""
    env = {"PATH": os.environ["PATH"], "LLMGE_AUX_REWARD_CACHE": "/stray/cache.json",
           "LLMGE_AUX_REWARD_LAM": "7", "LLMGE_AUX_LIBRARY": "/stray/lib.json",
           "LLMGE_AUX_WEIGHTS": '{"x": 1}', "LLMGE_AUX_MODE": "bonus"}
    out = subprocess.run(["bash", "-c", prefix + "env -0"], env=env, capture_output=True,
                         check=True, cwd=tmp_path).stdout.decode()
    seen = dict(line.split("=", 1) for line in out.split("\0") if "=" in line)
    return {k: v for k, v in seen.items() if k in AUX_SHAPING_VARS}


def test_prefix_off_clears_everything(tmp_path):
    ro = load_run_options()
    assert run_prefix(ro.aux_reward_shell_prefix("/some/file.json"), tmp_path) == {}
    environ = dict.fromkeys(AUX_SHAPING_VARS, "stray")
    ro.apply_aux_reward_env("/some/file.json", environ)
    assert environ == {}


def test_prefix_vlm(tmp_path):
    odd = str(tmp_path / "it's a dir" / "aux gen 3.json")
    ro = load_run_options(LLMGE_USE_VLM="1")
    assert ro.VLM_AUX_LAM == ""
    assert run_prefix(ro.aux_reward_shell_prefix(odd), tmp_path) == {"LLMGE_AUX_REWARD_CACHE": odd}
    assert run_prefix(ro.aux_reward_shell_prefix(None), tmp_path) == {}
    ro = load_run_options(LLMGE_USE_VLM="1", LLMGE_AUX_REWARD_LAM="2.5")
    assert run_prefix(ro.aux_reward_shell_prefix(odd), tmp_path) == {
        "LLMGE_AUX_REWARD_CACHE": odd, "LLMGE_AUX_REWARD_LAM": "2.5"}
    environ = {"LLMGE_AUX_LIBRARY": "stray"}
    ro.apply_aux_reward_env(odd, environ)
    assert environ == {"LLMGE_AUX_REWARD_CACHE": odd, "LLMGE_AUX_REWARD_LAM": "2.5"}


def test_prefix_multi_aux(tmp_path):
    lib = tmp_path / "lib's dir" / "hand walker.json"
    lib.parent.mkdir()
    shutil.copy(HAND, lib)
    ro = load_run_options(**multi_aux_env(str(lib), LLMGE_AUX_MODE="Bonus"))
    expected = {"LLMGE_AUX_LIBRARY": str(lib), "LLMGE_AUX_MODE": "bonus"}
    assert run_prefix(ro.aux_reward_shell_prefix("/vlm/file.json"), tmp_path) == expected
    environ = dict.fromkeys(AUX_SHAPING_VARS, "stray")
    ro.apply_aux_reward_env(None, environ)
    assert environ == expected
    assert "multi_aux=on (hand walker.json, bonus" in ro.describe_run_options()


def test_relative_library_is_from_repo_root(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    ro = load_run_options(**multi_aux_env(os.path.relpath(HAND, REPO)))
    assert ro.AUX_LIBRARY == HAND and ro.AUX_MODE == "pbrs"
    assert ro.AUX_INIT_TOTAL == 10.0 and ro.AUX_WEIGHT_SIGMA == 0.5


@pytest.mark.parametrize("env, match", [
    (multi_aux_env(LLMGE_SEED="td3"), "LLMGE_SEED=xqc"),
    (multi_aux_env(LLMGE_USE_VLM="1"), "turn one of them off"),
    (multi_aux_env(LLMGE_SLIDING_BOUNDARIES="1", USE_LLM_EMITTERS="0"), "sliding boundaries"),
    (multi_aux_env(LLMGE_AUX_MODE="potential"), "LLMGE_AUX_MODE"),
    (multi_aux_env(""), "needs LLMGE_AUX_LIBRARY"),
    (multi_aux_env("/nonexistent/lib.json"), "not a readable file"),
    (multi_aux_env(HAND_CHEETAH), "written for HalfCheetah-v4"),
    (multi_aux_env(LLMGE_AUX_WEIGHT_SIGMA="-0.5"), "LLMGE_AUX_WEIGHT_SIGMA"),
    (multi_aux_env(LLMGE_AUX_INIT_TOTAL="0"), "LLMGE_AUX_INIT_TOTAL"),
    (multi_aux_env(LLMGE_AUX_INIT_TOTAL="ten"), "expected a number"),
    ({"LLMGE_USE_VLM": "1", "LLMGE_AUX_REWARD_LAM": "10"}, r"\[0, 5\]"),
    ({"LLMGE_USE_VLM": "1", "LLMGE_AUX_REWARD_LAM": "abc"}, r"\[0, 5\]"),
])
def test_check_run_options_rejects(env, match):
    with pytest.raises(ValueError, match=match):
        load_run_options(**env)


def test_check_run_options_accepts(tmp_path):
    load_run_options(**multi_aux_env(LLMGE_AUX_WEIGHT_SIGMA="0"))
    load_run_options(**multi_aux_env(HAND_CHEETAH, LLMGE_ROBOT="halfcheetah"))
    load_run_options(LLMGE_USE_VLM="1", LLMGE_AUX_REWARD_LAM="5")
    # a stray library without MULTI_AUX is ignored (and cleared for every job)
    load_run_options(LLMGE_AUX_LIBRARY="/nonexistent.json", LLMGE_AUX_MODE="nonsense")
    bad = tmp_path / "bad.json"
    bad.write_text("[1, 2]")
    with pytest.raises(ValueError, match="not a library JSON object"):
        load_run_options(**multi_aux_env(str(bad)))


# --------------------------------------------------------------------------- #
# constants_Mujoco: the multi-aux seed gene is required
# --------------------------------------------------------------------------- #
@pytest.fixture
def no_cached_run_options():
    # constants_Mujoco.py, loaded outside its package, imports run_options by name.
    sys.modules.pop("run_options", None)
    yield
    sys.modules.pop("run_options", None)


def load_constants(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    sys.modules.pop("run_options", None)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("constants_under_test", CONSTANTS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_constants_require_seed_network(monkeypatch, seed_path, no_cached_run_options):
    for k, v in multi_aux_env().items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ValueError, match="LLMGE_SEED_NETWORK"):
        load_constants(monkeypatch)
    monkeypatch.setenv("LLMGE_SEED_NETWORK", "/nonexistent/seed.py")
    with pytest.raises(FileNotFoundError):
        load_constants(monkeypatch)
    monkeypatch.setenv("LLMGE_SEED_NETWORK", seed_path)
    c = load_constants(monkeypatch)
    assert c.SEED_NETWORK == seed_path and c.TRAIN_FILE == "sota/XQC/train_xqc_gene.py"
    assert c.VARIANT_DIR == os.path.join(REPO, "sota/XQC/llmge", "models")
    # run_improved.py's SEED_GENE_PATH rule keeps the absolute path
    assert os.path.join(c.SOTA_ROOT, c.SEED_NETWORK) == seed_path
    monkeypatch.delenv("LLMGE_MULTI_AUX")
    assert load_constants(monkeypatch).SEED_NETWORK == BASE_GENE


# --------------------------------------------------------------------------- #
# llm_mutation / llm_crossover dispatch (torch, transformers, the LLM stubbed)
# --------------------------------------------------------------------------- #
@pytest.fixture
def operators(monkeypatch, seed_path):
    """llm_mutation, llm_crossover_fixed and llm_crossover with the real
    constants (torch stubbed) and llm_utils' real chunk helpers; the LLM is a
    stub that records prompts and returns ``llm.answer``."""
    for k, v in multi_aux_env(LLMGE_SEED_NETWORK=seed_path).items():
        monkeypatch.setenv(k, v)
    monkeypatch.setitem(sys.modules, "torch", types.ModuleType("torch"))
    monkeypatch.setitem(sys.modules, "transformers", types.ModuleType("transformers"))
    llm = types.SimpleNamespace(prompts=[], answer="")

    def generate_augmented_code(txt2llm, *args):
        llm.prompts.append(txt2llm)
        return llm.answer

    fake = types.ModuleType("llm_utils")
    for name, fn in real_llm_utils().items():
        if callable(fn) and not isinstance(fn, type(re)):
            setattr(fake, name, fn)
    fake.generate_augmented_code = generate_augmented_code
    for name in ("submit_mixtral", "submit_mixtral_hf", "llm_code_qc", "clean_code_from_llm",
                 "retrieve_base_code"):
        setattr(fake, name, lambda *a, **k: pytest.fail("unexpected LLM helper call"))
    monkeypatch.setitem(sys.modules, "llm_utils", fake)
    for name in ("cfg", "cfg.constants", "cfg.run_options", "llm_mutation", "llm_crossover",
                 "llm_crossover_fixed", "utils", "utils.print_utils"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    mods = types.SimpleNamespace(mutation=importlib.import_module("llm_mutation"),
                                 crossover=importlib.import_module("llm_crossover"),
                                 crossover_fixed=importlib.import_module("llm_crossover_fixed"),
                                 llm=llm, seed=seed_path)
    yield mods
    for name in ("cfg", "cfg.constants", "cfg.run_options", "llm_mutation", "llm_crossover",
                 "llm_crossover_fixed"):
        sys.modules.pop(name, None)


def test_mutation_of_reward_chunk_calls_no_llm(operators, monkeypatch, tmp_path, capsys):
    parts = aw.split_gene(open(operators.seed).read())
    idx = reward_idx(parts)
    assert operators.mutation.AUX_WEIGHT_SIGMA == 0.5
    monkeypatch.setattr(np.random, "randint", lambda n: idx - 1)
    out = tmp_path / "models" / "network_xXxchild.py"
    operators.mutation.augment_network(operators.seed, str(out), template_txt="unused.txt")
    assert operators.llm.prompts == []
    assert "Job Done" in capsys.readouterr().out
    child = aw.split_gene(out.read_text())
    assert child[1:idx] == parts[1:idx]
    assert aw.parse_weights(child[idx]) != aw.parse_weights(parts[idx])
    assert child == aw.mutate_reward_parts(parts, idx, 0.5, str(out))
    monkeypatch.setenv("LLMGE_AUX_LIBRARY", HAND)
    gene = train_xqc_gene.load_gene(str(out))
    train_xqc_gene.gene_overrides(str(out), gene)
    assert set(train_xqc_gene.reward_weights(gene, HAND_NAMES)) == set(HAND_NAMES)


def test_mutation_of_other_chunk_never_shows_weights(operators, monkeypatch, tmp_path):
    parts = aw.split_gene(open(operators.seed).read())
    xqc_idx = next(i for i, p in enumerate(parts) if "def get_xqc_kwargs" in p)
    monkeypatch.setattr(np.random, "randint", lambda n: xqc_idx - 1)
    template = os.path.join(REPO, "templates", "Mujoco", "XQC", "1.txt")
    operators.llm.answer = "def get_xqc_kwargs():\n    return dict(tau=0.01)\n"
    out = tmp_path / "network_a.py"
    operators.mutation.augment_network(operators.seed, str(out), template_txt=template)
    (prompt,) = operators.llm.prompts
    assert "upright" not in prompt and "Reward-weight" not in prompt
    child = aw.split_gene(out.read_text())
    assert "tau=0.01" in child[xqc_idx] and child[reward_idx(parts)] == parts[reward_idx(parts)]
    # an LLM answer that sneaks in reward weights writes no child
    operators.llm.answer += "\ndef get_reward_kwargs():\n    return dict(upright=100.0)\n"
    out = tmp_path / "network_b.py"
    operators.mutation.augment_network(operators.seed, str(out), template_txt=template)
    assert not out.exists()


def test_frozen_weights_are_never_picked(operators, monkeypatch, tmp_path):
    monkeypatch.setattr(operators.mutation, "AUX_WEIGHT_SIGMA", 0.0)
    parts = aw.split_gene(open(operators.seed).read())
    picked = []
    monkeypatch.setattr(np.random, "randint", lambda n: picked.append(n) or n - 1)
    operators.llm.answer = "def get_xqc_kwargs():\n    return dict(tau=0.01)\n"
    template = os.path.join(REPO, "templates", "Mujoco", "XQC", "1.txt")
    operators.mutation.augment_network(operators.seed, str(tmp_path / "n.py"), template_txt=template)
    assert picked == [len(parts) - 2] and len(operators.llm.prompts) == 1


def test_crossover_of_reward_chunk_calls_no_llm(operators, tmp_path, capsys):
    px = aw.split_gene(open(operators.seed).read())
    idx = reward_idx(px)
    y = tmp_path / "network_y.py"
    y.write_text("# --OPTION--".join(aw.mutate_reward_parts(px, idx, 0.5, "network_y.py")))
    out = tmp_path / "network_xy.py"
    operators.crossover_fixed.augment_network_fixed(operators.seed, str(y), str(out),
                                                    llm_model="llama3")
    assert operators.llm.prompts == []
    assert "Job done" in capsys.readouterr().out
    text = out.read_text()
    assert "Start: GeneCrossed" in text and "Start: RewardWeightsCrossed" in text
    wx, wy = aw.parse_weights(px[idx]), aw.parse_weights(aw.split_gene(y.read_text())[idx])
    wc = aw.parse_weights(aw.split_gene(text)[idx])
    assert all(wc[n] in (wx[n], wy[n]) for n in HAND_NAMES)
    # the original crossover would show one chunk and overwrite another: refused
    with pytest.raises(ValueError, match="llm_crossover_fixed"):
        operators.crossover.augment_network(operators.seed, str(y), str(tmp_path / "o.py"))


def test_crossover_rejects_llm_reward_weights(operators, tmp_path):
    text = open(operators.seed).read()
    y = tmp_path / "network_y.py"
    y.write_text(text.replace("tau=0.005", "tau=0.02"))
    operators.llm.answer = ("def get_xqc_kwargs():\n    return dict(tau=0.01)\n\n"
                            "def get_reward_kwargs():\n    return dict(upright=1.0)\n")
    out = tmp_path / "network_c.py"
    operators.crossover_fixed.augment_network_fixed(operators.seed, str(y), str(out))
    (prompt,) = operators.llm.prompts
    assert "upright" not in prompt
    assert not out.exists()


# --------------------------------------------------------------------------- #
# Legacy single-snippet VLM path
# --------------------------------------------------------------------------- #
@pytest.fixture
def vlm():
    import vlm_aux_reward
    return vlm_aux_reward


def test_frame_subset_zero(vlm):
    frames = [f"f{i}.png" for i in range(10)]
    assert vlm._frame_subset(frames, 0) == []
    assert vlm._frame_subset(frames, -3) == []
    assert vlm._frame_subset(frames, 5) == ["f0.png", "f2.png", "f4.png", "f6.png", "f8.png"]


def test_parse_lam_clamp(vlm):
    def parse(lam):
        return vlm.parse_vlm_aux_response(json.dumps({
            "aux_reward_code": "def aux_reward(obs, action, info):\n    return 0.0\n",
            "lam": lam, "rationale": "x"}))["lam"]
    assert parse(99.0) == 5.0
    assert parse(2.5) == 2.5
    assert parse(-1.0) == 0.0
    with pytest.raises(ValueError, match="finite"):
        parse("nan")


def test_reflection_shows_lam_training_used(vlm, monkeypatch):
    record = {"aux_reward_code": "def aux_reward(obs, action, info):\n    return 0.0\n",
              "lam": 0.3, "anneal_steps": 0}
    assert "lam training used: 0.3 (your proposal)" in vlm._reflection_block(record)
    monkeypatch.setenv("LLMGE_AUX_REWARD_LAM", "10")
    text = vlm._reflection_block(record)
    assert "lam training used: 5 (the run's LLMGE_AUX_REWARD_LAM override" in text
    assert "capped from 10 at 5" in text
    monkeypatch.setenv("LLMGE_AUX_REWARD_LAM", "")
    monkeypatch.setenv("LLMGE_AUX_REWARD_ANNEAL", "50000")
    text = vlm._reflection_block({k: v for k, v in record.items() if k != "lam"})
    assert "lam training used: 0.1 (default" in text and "over 50000 environment steps" in text


def test_prompts_name_the_run_env(vlm, monkeypatch):
    monkeypatch.setenv("VLM_ENV_ID", "HalfCheetah-v4")
    assert "HalfCheetah-v4" in vlm.role_preamble() and "Walker2d" not in vlm.role_preamble()
    template = vlm.load_prompt_template("emit")
    text = vlm.build_user_text(template, top_parents=[], bottom_parents=[], generation=1,
                               best_so_far=None, archive_coverage=None, reflection=None)
    assert "- env: HalfCheetah-v4" in text and "Walker2d" not in text
    monkeypatch.setenv("VLM_ENV_ID", "Walker2d-v5")
    assert "Walker2d-v5" in vlm.load_prompt_template("emit") and "TD3 training" not in vlm.role_preamble()


@pytest.mark.parametrize("name", ["emit.txt", "emit_walker2d.txt"])
def test_emit_templates_have_no_worked_examples(name):
    text = open(os.path.join(REPO, "templates", "AuxReward", name)).read()
    for pattern in (r"np\.[a-z_.]+\(", r"\b(exp|tanh|sin|cos|square|sqrt)\(", r"return float\(",
                    r"\bmax\(0", r"Example", r"FEW-SHOT", r"centering", r"PBRS", r"Φ", r"\*\*2"):
        assert not re.search(pattern, text), f"{name} still has {pattern!r}"
    assert text.count("def aux_reward(obs, action, info)") == 2   # sandbox rule + output format
    assert "[0.01, 5.0]" in text
    for token in ("<<ROLE_PREAMBLE>>", "<<GEN_CONTEXT>>", "<<TOP_PARENTS>>", "<<BOTTOM_PARENTS>>",
                  "<<REFLECTION_BLOCK>>"):
        assert token in text


def test_island_llms_are_allowed_models():
    tree = ast.parse(open(os.path.join(SRC, "cfg", "constants_island_migration.py")).read())
    (node,) = [n for n in tree.body if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "ISLAND_LLMS" for t in n.targets)]
    names = {n.id for n in ast.walk(node.value) if isinstance(n, ast.Name)}
    assert names and not names & {"LLM_DEEPSEEK", "LLM_QWEN"}


# --------------------------------------------------------------------------- #
# run_improved.py checkpoints (functions lifted out: the module needs deap/torch)
# --------------------------------------------------------------------------- #
def checkpoint_functions():
    import pickle
    path = os.path.join(REPO, "run_improved.py")
    tree = ast.parse(open(path).read())
    names = {"_dump_pickle", "save_checkpoint", "extract_generation", "load_checkpoint", "archive_grid"}
    nodes = [n for n in tree.body
             if (isinstance(n, ast.FunctionDef) and n.name in names)
             or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) == "GEN_PATTERNS"
                                                   for t in n.targets))]
    ns = {"os": os, "pickle": pickle, "re": re, "population": ["g0"], "hof": [],
          "MAP_ELITES_ARCHIVE": {}, "MAP_ELITES_CURIOSITY": {}, "MAP_ELITES_EMITTER_HISTORY": [],
          "MAP_ELITES_DESCRIPTORS": [("foot_contact_0", 0.0, 1.0), ("foot_contact_1", 0.0, 1.0)],
          "MAP_BINS": 32,
          "VLM_AUX_REWARD_FILE": None, "GLOBAL_DATA": {"g0": {"fitness": (1.0,)}},
          "GLOBAL_DATA_HIST": {}, "GLOBAL_DATA_ANCESTRY": {}}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), ns)
    assert names <= set(ns)
    return ns


def test_checkpoint_resume_numbering_and_vlm_pending(tmp_path):
    ns = checkpoint_functions()
    ckpt, glob_dir = str(tmp_path / "island"), str(tmp_path / "global_data")
    # generation 0: written pending (VLM on), then again once the VLM step is done
    ns["save_checkpoint"](0, folder_name=ckpt, global_path=glob_dir, vlm_pending=True)
    data, start_gen, global_data = ns["load_checkpoint"](folder_name=ckpt, global_path=glob_dir)
    assert start_gen == 1 and data["VLM_STEP_PENDING"] is True and data["VLM_AUX_REWARD_FILE"] is None
    assert global_data["GLOBAL_DATA"] == {"g0": {"fitness": (1.0,)}}
    ns["VLM_AUX_REWARD_FILE"] = "/run/vlm/aux_reward_gen_0.json"
    ns["save_checkpoint"](0, folder_name=ckpt, global_path=None)
    data, start_gen, _ = ns["load_checkpoint"](folder_name=ckpt, global_path=glob_dir)
    assert start_gen == 1 and not data["VLM_STEP_PENDING"]
    assert data["VLM_AUX_REWARD_FILE"] == "/run/vlm/aux_reward_gen_0.json"
    ns["save_checkpoint"](1, folder_name=ckpt, global_path=glob_dir)
    (tmp_path / "island" / "checkpoint_gen_7.pkl.tmp").write_bytes(b"truncated")
    data, start_gen, _ = ns["load_checkpoint"](folder_name=ckpt, global_path=glob_dir)
    assert start_gen == 2 and data["VLM_STEP_PENDING"] is False
    assert not list(tmp_path.glob("**/*.tmp"))[1:]          # only the planted one
    # checkpoints packed by islands_wrapper.py carry no flag: not pending
    ns["save_checkpoint"](2, folder_name=ckpt, checkpoint_data={"population": []})
    data, start_gen, _ = ns["load_checkpoint"](folder_name=ckpt, global_path=glob_dir)
    assert start_gen == 3 and not data.get("VLM_STEP_PENDING")
