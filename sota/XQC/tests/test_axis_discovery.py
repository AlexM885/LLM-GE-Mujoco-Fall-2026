"""Tests for src/axis_discovery.py (offline archive-axis screening and comparison).

Synthetic captures in the real states.npz schema (capture_xqc_rollout.py). A
gene's planted feature values sit in otherwise unused obs columns (constant
over an episode), so a proposed measure such as ``ep["obs"][0, 9]`` has an
exactly known value per (gene, episode). No simulator, no GL.

Run from the repo root:
    python -m pytest sota/XQC/tests/test_axis_discovery.py -q
"""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(REPO, "src"))

import axis_discovery as ad  # noqa: E402

STEPS = 250
N_GENES = 60
# obs columns the synthetic captures plant per-episode constants in.
COL_A, COL_C, COL_NOISY, COL_FLAG = 9, 10, 11, 12


def write_capture(root, gene, episodes, manifest_steps=None):
    """episodes: [{"steps", "reward", "planted": {col: value}, "fc": (p0, p1), "seed"}]."""
    parts = {k: [] for k in ad.STATE_KEYS + ("episode",)}
    for index, spec in enumerate(episodes):
        n = spec.get("steps", STEPS)
        rng = np.random.default_rng(spec.get("seed", 0) * 7919 + index)
        t = np.arange(1, n + 1)
        obs = np.zeros((n, 17), np.float32)
        obs[:, 0] = 1.2 + 0.01 * np.sin(t / 5.0)
        obs[:, 1] = 0.1 * np.sin(t / 9.0)
        obs[:, 2], obs[:, 5] = 0.4 * np.sin(t / 6.0), -0.4 * np.sin(t / 6.0)
        obs[:, 3], obs[:, 6] = -0.5 + 0.2 * np.sin(t / 6.0), -0.5 - 0.2 * np.sin(t / 6.0)
        for col, value in spec.get("planted", {}).items():
            obs[:, col] = value
        p0, p1 = spec.get("fc", (0.5, 0.5))
        parts["obs"].append(obs)
        parts["action"].append(rng.uniform(-1, 1, (n, 6)).astype(np.float32))
        parts["episode"].append(np.full(n, index, np.int32))
        parts["step"].append(t.astype(np.int32))
        parts["x_position"].append(0.01 * t.astype(np.float64))
        parts["x_velocity"].append(np.full(n, 1.25))
        parts["reward"].append(np.full(n, float(spec.get("reward", 1.0))))
        parts["reward_forward"].append(np.full(n, 1.25))
        parts["reward_ctrl"].append(np.full(n, -0.001))
        parts["reward_survive"].append(np.ones(n))
        parts["torso_z"].append(obs[:, 0].astype(np.float64))
        parts["pitch"].append(obs[:, 1].astype(np.float64))
        terminated = np.zeros(n, np.uint8)
        terminated[-1] = int(n < STEPS)
        parts["terminated"].append(terminated)
        parts["foot_contact"].append(
            np.column_stack([rng.random(n) < p0, rng.random(n) < p1]).astype(np.uint8))
    gene_dir = root / gene
    gene_dir.mkdir(parents=True)
    merged = {k: np.concatenate(v) for k, v in parts.items()}
    merged["foot_geom_names"] = np.asarray(["foot_geom", "foot_left_geom"], dtype=str)
    np.savez_compressed(gene_dir / "states.npz", **merged)
    if manifest_steps is not None:
        index = [{"index": i, "episode": 0, "step": int(t), "file": f"frames/f{i}.png"}
                 for i, t in enumerate(manifest_steps)]
        (gene_dir / "manifest.json").write_text(json.dumps(
            {"gene_id": gene, "num_frames": len(index), "frame_index": index}))
    return gene_dir


def planted(col):
    return f"def measure(ep):\n    return float(ep['obs'][0, {col}])\n"


@pytest.fixture(scope="module")
def population(tmp_path_factory):
    """60 walkers x 2 episodes with planted features, one non-walker, one empty dir.

    return = 250 * reward, reward spread over the genes in a fixed shuffle.
    COL_A      uniform, identical in both episodes, independent of return
    COL_C      another such feature, with a little episode noise
    COL_NOISY  independent draws in the two episodes
    COL_FLAG   1 for every fifth gene (a measure can be made to raise there)
    foot_contact_0 share = 0.1 + 0.8 * u0 (independent of the rest), _1 = 0.5
    """
    root = tmp_path_factory.mktemp("captures")
    rng = np.random.default_rng(42)
    rewards = 4.0 + 12.0 * rng.permutation(N_GENES) / N_GENES
    a, c, u0 = rng.random(N_GENES), rng.random(N_GENES), rng.random(N_GENES)
    for g in range(N_GENES):
        episodes = [{"reward": rewards[g], "seed": g, "fc": (0.1 + 0.8 * u0[g], 0.5),
                     "planted": {COL_A: a[g], COL_C: c[g] + 0.01 * rng.standard_normal(),
                                 COL_NOISY: rng.random(), COL_FLAG: float(g % 5 == 0)}}
                    for _ in range(2)]
        write_capture(root, f"g{g:02d}", episodes)
    write_capture(root, "faller", [{"steps": 50}, {"steps": 60}])
    (root / "unfinished").mkdir()
    genes, skipped = ad.load_captures(str(root))
    return root, genes, skipped, {"reward": rewards, "a": a, "c": c}


def arm(name, axes):
    return {"arm": name, "file": None,
            "axes": [{"name": n, "description": "", "code": code, "error": None,
                      "measure": ad.compile_measure(code)} for n, code in axes]}


def screen(population, axes, name="test"):
    _, genes, skipped, _ = population
    dataset = ad.Dataset(genes, skipped)
    baseline = [(n, ad.gene_values(ad.episode_values(fn, dataset))) for n, fn in ad.BASELINE_AXES]
    result = ad.screen_arm(arm(name, axes), dataset, baseline)
    return result, {a["name"]: a for a in result["axes"]}


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def test_load_captures_schema_returns_and_skips(population):
    _, genes, skipped, truth = population
    assert skipped == ["unfinished"] and len(genes) == N_GENES + 1
    gene = genes["g03"]
    assert len(gene["episodes"]) == 2
    ep = gene["episodes"][1]
    assert set(ep) == set(ad.STATE_KEYS) | {"dt"} and ep["dt"] == ad.DEFAULT_DT
    assert ep["obs"].shape == (STEPS, 17) and ep["foot_contact"].shape == (STEPS, 2)
    assert ep["step"][0] == 1 and ep["step"][-1] == STEPS
    assert gene["return"] == pytest.approx(STEPS * truth["reward"][3])
    with pytest.raises(ValueError):
        ep["obs"][0, 0] = 1.0  # read-only: a measure cannot corrupt the next one's input
    dataset = ad.Dataset(genes, skipped)
    assert dataset.non_walkers == ["faller"] and len(dataset) == N_GENES
    assert "faller" not in dataset.ids


def test_dt_comes_from_telemetry(tmp_path):
    gene_dir = write_capture(tmp_path, "g", [{}])
    (gene_dir / "telemetry.json").write_text(json.dumps({"episodes": [{"index": 0, "dt": 0.05}]}))
    assert ad.load_episodes(str(gene_dir))[0]["dt"] == 0.05


# --------------------------------------------------------------------------- #
# Sandbox
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("code", [
    "import os\ndef measure(ep):\n    return 1.0\n",
    "from math import sqrt\ndef measure(ep):\n    return 1.0\n",
    "def measure(ep):\n    import os\n    return 1.0\n",
    "def measure(ep):\n    return ep.__class__.__name__\n",
    "def measure(ep):\n    return np.__dict__['load']\n",
    "def measure(ep):\n    return (1).__class__.__bases__[0]\n",
    "def measure(ep):\n    return len(open('/etc/passwd').read())\n",
    "def measure(ep):\n    return eval('1')\n",
    "def measure(ep):\n    return exec('x = 1')\n",
    "def measure(ep):\n    return len(globals())\n",
    "def measure(ep):\n    return getattr(np, 'load')\n",
    "def measure(ep):\n    return np.load('/tmp/x.npy')\n",
    "def measure(ep):\n    return '{0.__class__}'.format(ep)\n",
    "def measure(ep):\n    return __builtins__\n",
    "class A:\n    pass\ndef measure(ep):\n    return 1.0\n",
    "def other(ep):\n    return 1.0\n",
    "def measure(ep):\n    return (\n",
    "",
])
def test_sandbox_rejects(code):
    with pytest.raises(ad.AxisError):
        ad.compile_measure(code)


def test_sandbox_runs_an_ordinary_measure_with_restricted_builtins(population):
    _, genes, _, _ = population
    ep = genes["g00"]["episodes"][0]
    code = ("def helper(x):\n    return float(np.mean(x))\n"
            "def measure(ep):\n"
            "    both = [bool(a and b) for a, b in zip(ep['foot_contact'][:, 0], ep['foot_contact'][:, 1])]\n"
            "    return round(sum(both) / max(len(both), 1), 6) + 0 * helper(ep['obs'][:, 0]) + 0 * math.pi * ep['dt']\n")
    value = ad.evaluate_measure(ad.compile_measure(code), ep)
    assert value == pytest.approx(float((ep["foot_contact"].sum(axis=1) == 2).mean()), abs=1e-6)
    # Builtins outside SAFE_BUILTINS do not exist inside a measure: NameError -> NaN.
    listy = ad.compile_measure("def measure(ep):\n    return len(list(ep['step']))\n")
    assert math.isnan(ad.evaluate_measure(listy, ep))
    # A measure cannot change the episode for the next one.
    pop = ad.compile_measure("def measure(ep):\n    ep.pop('obs')\n    return 1.0\n")
    assert ad.evaluate_measure(pop, ep) == 1.0 and "obs" in ep


@pytest.mark.parametrize("body", ["1 / 0", "float('x' + 1)", "np.nan", "np.inf", "ep['nope']",
                                  "ep['obs']", "None"])
def test_raising_or_non_finite_measure_is_nan(population, body):
    _, genes, _, _ = population
    measure = ad.compile_measure(f"def measure(ep):\n    return {body}\n")
    assert math.isnan(ad.evaluate_measure(measure, genes["g00"]["episodes"][0]))


def test_raising_measure_fails_valid_fraction(population):
    code = (f"def measure(ep):\n    return ep['obs'][0, {COL_A}] / (1 - int(ep['obs'][0, {COL_FLAG}]))"
            f" if ep['obs'][0, {COL_FLAG}] < 0.5 else [][0]\n")
    result, axes = screen(population, [("raises_on_a_fifth", code)])
    axis = axes["raises_on_a_fifth"]
    assert np.isnan(axis["values"]).sum() == N_GENES // 5
    assert axis["valid_fraction"] == pytest.approx(0.8)
    assert not axis["accepted"] and any("valid fraction" in r for r in axis["reasons"])
    assert result["accepted"] == [] and result["archive_axes"] is None


def test_gene_value_needs_every_qualifying_episode():
    assert np.allclose(ad.gene_values([[1.0, 3.0], [2.0]]), [2.0, 2.0])
    assert np.isnan(ad.gene_values([[1.0, float("nan")], []])).all()


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_spearman_hand_computed_with_ties():
    # ranks x = [1, 2.5, 2.5, 4], y = [1, 3, 2, 4]; centred products sum to 4.5,
    # squares to 4.5 and 5 -> 4.5 / sqrt(22.5).
    assert ad.rankdata([1, 2, 2, 3]).tolist() == [1.0, 2.5, 2.5, 4.0]
    assert ad.rankdata([5, 5, 5]).tolist() == [2.0, 2.0, 2.0]
    assert ad.spearman([1, 2, 2, 3], [1, 3, 2, 4]) == pytest.approx(4.5 / math.sqrt(22.5))
    assert ad.spearman([1, 2, 3, 4], [10, 100, 1000, 10000]) == pytest.approx(1.0)
    assert ad.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # NaN pairs are dropped; a constant side or fewer than 3 pairs is undefined.
    assert ad.spearman([1, 2, float("nan"), 3, 4], [1, 2, 9, 3, 4]) == pytest.approx(1.0)
    assert math.isnan(ad.spearman([1, 1, 1], [1, 2, 3]))
    assert math.isnan(ad.spearman([1, 2], [1, 2]))


def test_spread_bins_and_entropy():
    occupied, entropy = ad.spread(np.linspace(0.0, 1.0, 1000))
    assert occupied == 10 and entropy == pytest.approx(1.0, abs=5e-3)  # the clipped tails sit in the edge bins
    assert ad.spread([3.0] * 20) == (1, 0.0)
    occupied, entropy = ad.spread([0.0] * 50 + [1.0] * 50)
    assert occupied == 2 and entropy == pytest.approx(math.log(2) / math.log(10))
    # One wild value does not stretch the range: bins lie between p2 and p98.
    assert ad.spread(list(np.linspace(0.0, 1.0, 200)) + [1e9])[0] == 10
    assert ad.spread([float("nan")] * 5) == (0, 0.0)


def test_stability_needs_two_episodes_for_most_genes():
    rho, n = ad.stability([[1, 1.1], [2, 2.1], [3, 3.2], [4, 3.9]])
    assert rho == pytest.approx(1.0) and n == 4
    rho, n = ad.stability([[1, 1], [2, 2], [3], [4], [5]])
    assert math.isnan(rho) and n == 2
    assert math.isnan(ad.stability([[1], [2], [3]])[0])


# --------------------------------------------------------------------------- #
# Screening rules
# --------------------------------------------------------------------------- #
def test_axis_equal_to_return_is_rejected_for_correlation(population):
    _, axes = screen(population, [("is_return", "def measure(ep):\n    return float(ep['reward'].sum())\n")])
    axis = axes["is_return"]
    assert axis["corr_return"] == pytest.approx(1.0)
    assert not axis["accepted"] and any("corr with return" in r for r in axis["reasons"])
    assert axis["score"] == pytest.approx(0.0, abs=1e-9)


def test_noisy_axis_fails_stability(population):
    _, axes = screen(population, [("noisy", planted(COL_NOISY))])
    axis = axes["noisy"]
    assert abs(axis["stability"]) < 0.5 and axis["stability_genes"] == N_GENES
    assert axis["reasons"] == [f"stability {axis['stability']:.2f} < {ad.MIN_STABILITY}"]


def test_stability_not_evaluable_with_one_episode_rejects(tmp_path):
    rng = np.random.default_rng(1)
    for g in range(12):
        write_capture(tmp_path, f"g{g:02d}", [{"reward": 1 + g, "seed": g,
                                              "planted": {COL_A: rng.random()}}])
    genes, skipped = ad.load_captures(str(tmp_path))
    report = ad.build_report(genes, skipped, [arm("one_episode", [("a", planted(COL_A))])],
                             n_subsets=20)
    axis = report["arms"][1]["axes"][0]
    assert math.isnan(axis["stability"]) and axis["reasons"] == ["stability not evaluable"]
    assert "not evaluable" in ad.render_markdown(ad._jsonable(report))


def test_duplicate_of_foot_contact_is_rejected_for_redundancy(population):
    code = "def measure(ep):\n    return 3.0 * float(np.mean(ep['foot_contact'][:, 0])) + 1.0\n"
    _, axes = screen(population, [("right_foot_again", code)])
    axis = axes["right_foot_again"]
    assert axis["redundancy"] == pytest.approx(1.0) and axis["redundant_with"] == "foot_contact_0"
    assert axis["reasons"] == [f"redundancy 1.00 > {ad.MAX_REDUNDANCY}"]


def test_greedy_acceptance_order(population):
    # B is a monotone, skewed copy of A: same ranks (same stability and
    # correlation with return) but a lower-entropy histogram, hence a lower
    # score. A is processed first and accepted, B then fails on redundancy with
    # A; the independent C is accepted whatever its place in the order.
    cube = f"def measure(ep):\n    return float(ep['obs'][0, {COL_A}]) ** 3\n"
    result, axes = screen(population, [("B", cube), ("C", planted(COL_C)), ("A", planted(COL_A)),
                                       ("noisy", planted(COL_NOISY))])
    scores = [a["score"] for a in result["axes"]]
    assert scores == sorted(scores, reverse=True)
    assert axes["A"]["score"] > axes["B"]["score"] > 0
    assert axes["A"]["accepted"] and axes["C"]["accepted"]
    assert axes["A"]["stability"] == pytest.approx(1.0) and 0.9 < axes["C"]["stability"] < 1.0
    assert not axes["B"]["accepted"] and axes["B"]["redundant_with"] == "A"
    assert axes["B"]["redundancy"] == pytest.approx(1.0)
    assert not axes["noisy"]["accepted"]
    order = [a["name"] for a in result["axes"] if a["accepted"]]
    assert result["accepted"] == order and sorted(order) == ["A", "C"]
    assert result["archive_axes"] == order[:2]
    # A alone: one accepted axis is not an archive.
    alone, _ = screen(population, [("A", planted(COL_A)), ("B", cube)])
    assert alone["accepted"] == ["A"] and alone["archive_axes"] is None


def test_sandbox_rejected_axis_is_reported_not_dropped(tmp_path, population):
    path = tmp_path / "arm.json"
    path.write_text(json.dumps({"arm": "vlm", "axes": [
        {"name": "ok", "description": "planted", "code": planted(COL_A)},
        {"name": "bad", "description": "imports", "code": "import os\ndef measure(ep):\n    return 1\n"}]}))
    loaded = ad.read_arm_file(str(path))
    assert loaded["arm"] == "vlm" and loaded["axes"][1]["measure"] is None
    _, genes, skipped, _ = population
    dataset = ad.Dataset(genes, skipped)
    result = ad.screen_arm(loaded, dataset, [])
    bad = {a["name"]: a for a in result["axes"]}["bad"]
    assert not bad["accepted"] and bad["reasons"][0].startswith("sandbox: Import")
    assert bad["valid_fraction"] == 0.0


@pytest.mark.parametrize("payload", [
    [], {"arm": "x"}, {"arm": "", "axes": []}, {"arm": "baseline", "axes": []},
    {"arm": "x", "axes": [{"code": "def measure(ep):\n    return 1\n"}]},
    {"arm": "x", "axes": [{"name": "a", "code": ""}, {"name": "a", "code": ""}]},
])
def test_bad_arm_files(tmp_path, payload):
    path = tmp_path / "arm.json"
    path.write_text(json.dumps(payload))
    with pytest.raises(ad.AxisError):
        ad.read_arm_file(str(path))


# --------------------------------------------------------------------------- #
# Archives
# --------------------------------------------------------------------------- #
def test_archive_coverage_and_qd_by_hand():
    # 2 x 2 grid; cells (0,0)=g0, (0,1)=g1, (1,0)=g2, (1,1)={g3, g4} -> elite g4.
    x, y = [0, 0, 1, 1, 1], [0, 1, 0, 1, 1]
    archive = ad.build_archive(x, y, [10, 20, 30, 40, 50], grid=2)
    assert archive["filled"] == 4 and archive["cells"] == 4 and archive["elites"] == [0, 1, 2, 4]
    assert archive["qd_score"] == pytest.approx(0 + 10 + 20 + 40)  # minus the minimum return, 10
    assert archive["best_return"] == 50 and archive["mean_return"] == pytest.approx(27.5)
    assert archive["elite_cells"][4] == (1, 1) and archive["unplaced"] == 0
    # All genes in one cell; a gene with a NaN axis value is not placed.
    one = ad.build_archive([1, 1, 1, float("nan")], [2, 2, 2, 2], [5, 7, 6, 100], grid=10)
    assert one["filled"] == 1 and one["elites"] == [1] and one["unplaced"] == 1
    assert one["qd_score"] == pytest.approx(7 - 5)
    # Values beyond p2 / p98 are clipped into the edge cells, not dropped.
    values = list(range(100)) + [10_000]
    wide = ad.build_archive(values, [0] * 101, list(range(101)), grid=10)
    assert wide["filled"] == 10 and wide["elite_cells"][100][0] == 9


# --------------------------------------------------------------------------- #
# Yardstick
# --------------------------------------------------------------------------- #
def test_vendi_score_extremes():
    far = 100.0 * np.eye(6)
    assert ad.vendi_score(far, bandwidth=1.0) == pytest.approx(6.0, rel=1e-6)
    same = np.ones((6, 4))
    assert ad.vendi_score(same, bandwidth=1.0) == pytest.approx(1.0, abs=1e-6)
    # Two tight clusters far apart count as about two things.
    clusters = np.vstack([np.zeros((5, 3)), 100.0 + np.zeros((5, 3))])
    assert ad.vendi_score(clusters, bandwidth=1.0) == pytest.approx(2.0, rel=1e-6)
    assert ad.mean_pairwise_distance(ad.pairwise_distances(np.array([[0.0, 0], [3, 4], [0, 0]]))) \
        == pytest.approx(10.0 / 3.0)


def test_yardstick_zscore_coverage_and_missing_values():
    rng = np.random.default_rng(0)
    panel = rng.standard_normal((200, 3))
    panel[:, 2] = 7.0             # a constant feature carries no distance
    panel[0, 0] = float("nan")    # a missing value becomes the mean
    panel[1, 1] = 1e6             # a runaway value is clipped (and lies beyond p98)
    yardstick = ad.Yardstick(panel)
    assert yardstick.missing == 1 and yardstick.z[0, 0] == 0.0
    assert np.all(yardstick.z[:, 2] == 0) and yardstick.z[1, 1] == ad.PANEL_Z_CLIP
    assert yardstick.bandwidth == pytest.approx(
        float(np.median(yardstick.dist[np.triu_indices(200, k=1)])))
    everything = yardstick.measure(range(200))
    assert everything["panel_coverage"] == pytest.approx((1.0 + 1.0 + 0.1) / 3)
    single = yardstick.measure([5])
    assert single == {"mean_pairwise_distance": 0.0, "vendi": pytest.approx(1.0),
                      "panel_coverage": pytest.approx(0.1)}


def test_random_subset_baseline_is_deterministic():
    yardstick = ad.Yardstick(np.random.default_rng(3).standard_normal((50, 4)))
    first = yardstick.random_baseline(8, n_subsets=200, seed=0)
    again = yardstick.random_baseline(8, n_subsets=200, seed=0)
    other = yardstick.random_baseline(8, n_subsets=200, seed=1)
    for metric in ad.Yardstick.METRICS:
        assert np.array_equal(first[metric], again[metric]) and len(first[metric]) == 200
    assert not np.array_equal(first["vendi"], other["vendi"])
    # Evaluating another K in between changes nothing (arms come in any order).
    yardstick.random_baseline(5, n_subsets=10, seed=0)
    assert np.array_equal(yardstick.random_baseline(8, 200, 0)["vendi"], first["vendi"])
    returns = np.arange(50.0)
    result = ad.compare_to_baselines(yardstick, [0, 7, 9, 20, 21, 30, 44, 49], returns, 200, 0)
    for metric in ad.Yardstick.METRICS:
        r = result[metric]
        assert r["random_p2_5"] <= r["random_mean"] <= r["random_p97_5"]
        assert 0.0 <= r["percentile_in_random"] <= 100.0
        assert r["top_k_by_return"] == pytest.approx(yardstick.measure(range(42, 50))[metric])
    # The most spread-out subset by construction sits at the top of the random draws.
    spread_out = np.argsort(-np.linalg.norm(yardstick.z, axis=1))[:8]
    top = ad.compare_to_baselines(yardstick, spread_out, returns, 200, 0)
    assert top["mean_pairwise_distance"]["percentile_in_random"] > 97.5


def test_panel_is_fixed_and_total(population):
    assert [name for name, _ in ad.PANEL] == [
        "pitch_mean", "pitch_std", "stride_frequency", "duty_asymmetry", "flight_fraction",
        "double_support", "torso_height_mean", "knee_range", "hip_range", "energy_per_metre",
        "hip_antiphase", "forward_speed_mean"]
    _, genes, _, _ = population
    ep = genes["g00"]["episodes"][0]
    values = {name: fn(ep) for name, fn in ad.PANEL}
    assert all(math.isfinite(v) for v in values.values())
    assert values["hip_antiphase"] == pytest.approx(1.0)       # the hips are planted in anti-phase
    assert values["forward_speed_mean"] == pytest.approx(1.25)
    assert values["hip_range"] == pytest.approx(values["knee_range"] * 2, rel=0.02)
    distance = 0.01 * (STEPS - 1)
    assert values["energy_per_metre"] == pytest.approx(
        float(np.square(ep["action"].astype(float)).sum()) / distance)
    # Stride frequency: a 0.5 s square wave on the right foot -> 2 Hz.
    t = np.arange(500)
    gait = {"foot_contact": np.column_stack([(t // 31) % 2, 1 - (t // 31) % 2]).astype(np.uint8),
            "dt": 0.008}
    assert dict(ad.PANEL)["stride_frequency"](gait) == pytest.approx(1 / (62 * 0.008), abs=0.13)
    still = {"foot_contact": np.ones((300, 2), np.uint8), "dt": 0.008}
    assert dict(ad.PANEL)["stride_frequency"](still) == 0.0
    assert dict(ad.PANEL)["flight_fraction"](still) == 0.0
    assert dict(ad.PANEL)["double_support"](still) == 1.0


# --------------------------------------------------------------------------- #
# Report end to end
# --------------------------------------------------------------------------- #
def write_arm(path, name, axes):
    path.write_text(json.dumps({"arm": name, "axes": [
        {"name": n, "description": f"{n} axis", "code": code} for n, code in axes]}))
    return str(path)


def test_report_cli_end_to_end(population, tmp_path, capsys):
    root, _, _, truth = population
    vlm = write_arm(tmp_path / "vlm.json", "vlm",
                    [("A", planted(COL_A)), ("C", planted(COL_C)), ("noisy", planted(COL_NOISY))])
    text = write_arm(tmp_path / "text.json", "text",
                     [("A_again", f"def measure(ep):\n    return -2.0 * ep['obs'][0, {COL_A}]\n"),
                      ("is_return", "def measure(ep):\n    return float(np.sum(ep['reward']))\n")])
    out = tmp_path / "report"
    argv = ["report", "--captures", str(root), "--axes", vlm, text, "--out", str(out),
            "--subsets", "100", "--grid", "5"]
    assert ad.main(argv) == 0
    printed = capsys.readouterr().out
    assert "skipped 1 gene(s) without states.npz: unfinished" in printed
    assert "60 valid genes (1 non-walkers, 1 skipped)" in printed

    raw = (out / "report.json").read_text()
    assert "NaN" not in raw and "Infinity" not in raw
    report = json.loads(raw)
    assert report["schema"] == ad.SCHEMA
    assert report["genes"]["valid"] == N_GENES and report["genes"]["non_walkers"] == ["faller"]
    assert report["genes"]["skipped_no_states"] == ["unfinished"]
    arms = {a["arm"]: a for a in report["arms"]}
    assert list(arms) == ["baseline", "vlm", "text"]

    base = arms["baseline"]
    assert base["archive_axes"] == ["foot_contact_0", "foot_contact_1"] and not base["gated"]
    assert sorted(arms["vlm"]["archive_axes"]) == ["A", "C"]
    assert arms["text"]["archive_axes"] is None and arms["text"]["archive"] is None
    assert arms["text"]["accepted"] == ["A_again"]

    # The vlm archive, recomputed from the planted values.
    order = arms["vlm"]["archive_axes"]
    planted_values = {"A": truth["a"], "C": truth["c"]}
    returns = STEPS * truth["reward"]
    archive = arms["vlm"]["archive"]
    cells = {}
    for g in range(N_GENES):
        cell = []
        for name in order:
            values = np.asarray(arms["vlm"]["axes"][[a["name"] for a in arms["vlm"]["axes"]].index(name)]["values"])
            lo, hi = np.percentile(values, [2, 98])
            cell.append(min(int((np.clip(values[g], lo, hi) - lo) / (hi - lo) * 5), 4))
        cells.setdefault(tuple(cell), []).append(g)
    assert np.allclose(np.asarray(arms["vlm"]["axes"][0]["values"]),
                       planted_values[arms["vlm"]["axes"][0]["name"]], atol=0.05)
    elites = sorted(max(members, key=lambda g: returns[g]) for members in cells.values())
    assert archive["filled"] == len(cells) and archive["cells"] == 25
    assert archive["elite_genes"] == [f"g{g:02d}" for g in elites]
    assert archive["qd_score"] == pytest.approx(float((returns[elites] - returns.min()).sum()))
    assert archive["best_return"] == pytest.approx(float(returns[elites].max()))
    assert archive["mean_return"] == pytest.approx(float(returns[elites].mean()))
    for metric in ad.Yardstick.METRICS:
        assert set(arms["vlm"]["yardstick"][metric]) == {
            "elites", "top_k_by_return", "random_mean", "random_p2_5", "random_p97_5",
            "percentile_in_random"}

    same = {(p["a"], p["b"]) for p in report["overlap"]["same_axis"]}
    assert same == {("vlm/A", "text/A_again")}
    assert len(report["overlap"]["pairs"]) == 2 * 3 + 2 * 2 + 3 * 2
    assert len(report["panel"]["features"]) == len(ad.PANEL)

    md = (out / "report.md").read_text()
    for needle in ("### Arm `baseline` (reference, not screened)", "### Arm `vlm`", "**No archive**",
                   "rejected: stability", "## Neutral yardstick", "### Vendi score",
                   "`vlm/A` | `text/A_again`", "| text | no archive |"):
        assert needle in md, needle

    # Same inputs, same report; the panel arm is opt-in.
    assert ad.main(argv[:-4] + ["--out", str(tmp_path / "again"), "--subsets", "100", "--grid", "5"]) == 0
    assert (tmp_path / "again" / "report.json").read_text() == raw
    assert ad.main(["compare", "--captures", str(root), "--out", str(tmp_path / "panel"),
                    "--subsets", "20", "--panel-arm"]) == 0
    with_panel = json.loads((tmp_path / "panel" / "report.json").read_text())
    assert [a["arm"] for a in with_panel["arms"]] == ["baseline", "panel"]


def test_report_errors(tmp_path, capsys):
    assert ad.main(["report", "--captures", str(tmp_path / "missing"), "--out", str(tmp_path / "o")]) == 2
    write_capture(tmp_path / "caps", "only", [{}])
    assert ad.main(["report", "--captures", str(tmp_path / "caps"), "--out", str(tmp_path / "o")]) == 2
    assert "valid genes" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Digest
# --------------------------------------------------------------------------- #
def test_digest_has_exactly_the_shown_steps_and_no_return(tmp_path):
    root = tmp_path / "caps"
    shown = list(range(400, 521, 8))
    write_capture(root, "walker", [{"steps": 530, "reward": 3.21987, "seed": 5}, {"steps": 530}],
                  manifest_steps=shown)
    write_capture(root, "tail", [{"steps": 230, "reward": 7.77123}],
                  manifest_steps=list(range(110, 231, 8)))
    text, key = ad.build_digest(str(root), ["walker", "tail"])
    assert [k["gene"] for k in key] == ["walker", "tail"]
    assert key[0]["steps"] == shown and key[0]["steps_source"] == "manifest"
    blocks = text.strip().split("\n\n")
    assert len(blocks) == 3 and blocks[1].startswith("Policy A\n") and blocks[2].startswith("Policy B\n")
    rows = [line.split() for line in blocks[1].splitlines()[2:]]
    assert [int(r[0]) for r in rows] == shown
    assert [int(line.split()[0]) for line in blocks[2].splitlines()[2:]] == list(range(110, 231, 8))
    assert blocks[1].splitlines()[1].split() == list(ad._DIGEST_COLUMNS)

    # The numbers are the state rows of those steps, rounded.
    ep = ad.load_episodes(str(root / "walker"))[0]
    i = 408 - 1
    row = rows[1]
    assert float(row[1]) == pytest.approx(ep["torso_z"][i], abs=0.005)
    assert int(row[2]) == round(math.degrees(ep["pitch"][i]))
    assert [int(v) for v in row[3:9]] == [round(math.degrees(float(a))) for a in ep["obs"][i, 2:8]]
    assert float(row[9]) == pytest.approx(1.25, abs=0.06)
    r, l = ep["foot_contact"][i]
    assert row[10] == {(1, 1): "R+L", (1, 0): "R", (0, 1): "L", (0, 0): "none"}[(int(r), int(l))]
    assert {r[10] for r in rows} <= {"R+L", "R", "L", "none"}

    # Nothing the clip does not show: no return or reward, no gene ids, no summary rows.
    lowered = text.lower()
    for word in ("return", "reward", "walker", "tail", "mean", "fitness", "3.2", "7.7"):
        assert word not in lowered.replace("walker2d", ""), word
    assert len(text.splitlines()) == 1 + 1 + 2 * (2 + 16) + 1 + 1  # header, tables, blank lines


def test_digest_step_sources_and_cli(tmp_path):
    root = tmp_path / "caps"
    plain = write_capture(root, "plain", [{"steps": 530}])              # no manifest at all
    summary = write_capture(root, "summary", [{"steps": 530}])
    (summary / "telemetry.json").write_text(json.dumps(
        {"episodes": [{"index": 0, "dt": 0.008, "frame_steps": [10, 20, 30]}]}))
    short = write_capture(root, "short", [{"steps": 420}])
    assert ad.shown_steps(str(plain)) == (None, "default")
    _, key = ad.build_digest(str(root), ["plain", "summary", "short"])
    assert key[0]["steps"] == list(ad.DIGEST_STEPS) and key[0]["steps_source"] == "default"
    assert key[1]["steps"] == [10, 20, 30] and key[1]["steps_source"] == "telemetry"
    assert key[2]["steps"] == [400, 408, 416]
    # A frame step without its state row is an error, not a silently shorter table.
    write_capture(root, "liar", [{"steps": 300}], manifest_steps=[296, 304])
    with pytest.raises(ad.AxisError, match="304"):
        ad.build_digest(str(root), ["liar"])
    with pytest.raises(ad.AxisError):
        ad.build_digest(str(root), ["absent"])

    sets = tmp_path / "sets.json"
    sets.write_text(json.dumps({"sets": [{"id": "low-0", "tercile": "low", "genes": ["plain", "summary"]},
                                         {"id": "high-0", "tercile": "high", "genes": ["short"]}]}))
    out = tmp_path / "digests"
    assert ad.main(["digest", "--captures", str(root), "--sets", str(sets), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["digest_key.json", "high-0.txt", "low-0.txt"]
    key = json.loads((out / "digest_key.json").read_text())
    assert [k["gene"] for k in key["low-0"]] == ["plain", "summary"]
    assert ad.main(["digest", "--captures", str(root), "--genes", "short", "--out", str(out)]) == 0
    assert (out / "digest.txt").read_text().count("Policy") == 1


# --------------------------------------------------------------------------- #
# Sets
# --------------------------------------------------------------------------- #
def fake_genes(returns, steps=STEPS):
    return {f"g{i:03d}": {"return": float(r), "episodes": [{"step": np.arange(1, steps + 1)}]}
            for i, r in enumerate(returns)}


def test_sets_are_deterministic_and_disjoint_within_a_tercile():
    rng = np.random.default_rng(9)
    genes = fake_genes(rng.uniform(1000, 5000, 60))
    genes["slow"] = {"return": 400.0, "episodes": [{"step": np.arange(1, 1001)}]}
    genes["short"] = {"return": 4000.0, "episodes": [{"step": np.arange(1, 150)}]}
    first = ad.choose_sets(genes)
    assert first == ad.choose_sets(dict(reversed(list(genes.items()))))  # input order is irrelevant
    assert first != ad.choose_sets(genes, seed=1)
    assert first["walkers"] == 60 and first["not_walking"] == 2
    assert [s["id"] for s in first["sets"]] == [f"{t}-{i}" for t in ad.TERCILES for i in range(4)]
    ordered = [g for _, g in sorted((g["return"], k) for k, g in genes.items()
                                    if k not in ("slow", "short"))]
    for t, tercile in enumerate(ad.TERCILES):
        members = [g for s in first["sets"] if s["tercile"] == tercile for g in s["genes"]]
        assert len(members) == 16 == len(set(members))          # disjoint within the tercile
        assert set(members) <= set(ordered[20 * t:20 * (t + 1)])  # and drawn from it
        assert not any(s["reuses_genes"] for s in first["sets"] if s["tercile"] == tercile)
    chosen = {g for s in first["sets"] for g in s["genes"]}
    assert "slow" not in chosen and "short" not in chosen


def test_sets_reuse_genes_only_when_a_tercile_runs_out():
    sets = ad.choose_sets(fake_genes(np.linspace(1000, 3000, 18)), sets_per_tercile=3, set_size=4)
    for tercile in ad.TERCILES:
        mine = [s for s in sets["sets"] if s["tercile"] == tercile]
        assert all(len(s["genes"]) == 4 == len(set(s["genes"])) for s in mine)
        assert [s["reuses_genes"] for s in mine] == [False, True, True]  # 6 genes: one full set
        assert len({g for s in mine for g in s["genes"]}) == 6          # every gene is used
    tiny = ad.choose_sets(fake_genes([1000, 2000, 3000, 4000, 5000, 6000]), sets_per_tercile=2)
    assert all(len(s["genes"]) == 2 for s in tiny["sets"])
    with pytest.raises(ad.AxisError):
        ad.choose_sets(fake_genes([1500, 2500]))


def test_sets_cli_uses_only_returns_and_lengths(population, tmp_path, monkeypatch):
    root = population[0]
    # The selection must not touch the panel or any measure.
    monkeypatch.setattr(ad, "evaluate_measure", lambda *a, **k: pytest.fail("measure evaluated"))
    monkeypatch.setattr(ad, "PANEL", None)
    assert ad.main(["sets", "--captures", str(root), "--out", str(tmp_path), "--set-size", "3",
                    "--sets-per-tercile", "2", "--seed", "4"]) == 0
    sets = json.loads((tmp_path / "sets.json").read_text())
    assert sets["walkers"] == N_GENES and sets["not_walking"] == 1 and sets["seed"] == 4
    assert len(sets["sets"]) == 6 and all(len(s["genes"]) == 3 for s in sets["sets"])
    assert not any("faller" in s["genes"] for s in sets["sets"])
