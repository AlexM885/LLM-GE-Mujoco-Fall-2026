"""Tests for the behaviour measures every LLM-GE XQC gene logs (sota/XQC/behavior_axes.py).

* the four archive axes are the code of scripts/multiaux/axes_selected.json
  (same AST, same values on synthetic episodes), so the two cannot drift;
* rollout_descriptors records episodes with the same content as
  capture_xqc_rollout.rollout_single_seed (real Walker2d-v5, no GL), and
  averages each measure over seeds and episodes;
* a measure that fails never fails the gene, and the results CSV stays numeric
  and readable by name (train_xqc_gene.py with a stub trainer).

Run from the repo root:
    python -m pytest sota/XQC/tests/test_behavior_axes.py -q
"""

from __future__ import annotations

import ast
import inspect
import json
import math
import os
import sys
import textwrap

import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.dirname(os.path.dirname(XQC_DIR))
sys.path.insert(0, XQC_DIR)
sys.path.insert(0, os.path.join(REPO, "src"))

import axis_discovery as ad  # noqa: E402
import behavior_axes as ba  # noqa: E402
import train_xqc_gene  # noqa: E402

AXES_FILE = os.path.join(REPO, "scripts", "multiaux", "axes_selected.json")
with open(AXES_FILE, encoding="utf-8") as _f:
    SELECTED = {axis["name"]: dict(axis, arm=arm)
                for arm, axes in json.load(_f)["arms"].items() for axis in axes}


def synthetic_episode(seed, steps=400, gait="walk"):
    """An ``ep`` in the states.npz schema with a walking-like contact pattern.

    gait: walk (alternating stance with flight gaps), stand (both feet always
    down), fly (never any contact), hop (one foot only).
    """
    rng = np.random.default_rng(seed)
    t = np.arange(1, steps + 1)
    period = int(rng.integers(30, 70))
    phase = (t % period) / period
    obs = rng.normal(0.0, 0.05, (steps, 17)).astype(np.float32)
    obs[:, 0] += 1.2 + 0.05 * np.sin(2 * np.pi * 2 * phase)
    obs[:, 1] += 0.2 * np.sin(2 * np.pi * phase + rng.uniform(0, 3))
    obs[:, 2] += 0.5 * np.sin(2 * np.pi * phase)
    obs[:, 5] -= 0.5 * np.sin(2 * np.pi * phase)
    obs[:, 3] -= 0.6 + 0.4 * np.sin(2 * np.pi * phase)
    obs[:, 6] -= 0.6 - 0.4 * np.sin(2 * np.pi * phase)
    contact = np.zeros((steps, 2), np.uint8)
    if gait == "walk":
        contact[:, 0] = phase < 0.45
        contact[:, 1] = (phase > 0.5) & (phase < 0.95)
    elif gait == "stand":
        contact[:] = 1
    elif gait == "hop":
        contact[:, 0] = phase < 0.3
    x = np.cumsum(rng.uniform(0.0, 0.02, steps))
    rows = {"obs": list(obs), "action": list(rng.uniform(-1, 1, (steps, 6)).astype(np.float32)),
            "step": list(t), "x_position": list(x), "x_velocity": list(np.diff(x, prepend=0.0) / 0.008),
            "reward": [1.0] * steps, "reward_forward": [0.5] * steps, "reward_ctrl": [-0.001] * steps,
            "reward_survive": [1.0] * steps, "torso_z": list(obs[:, 0].astype(float)),
            "pitch": list(obs[:, 1].astype(float)), "terminated": [0] * (steps - 1) + [1],
            "foot_contact": [list(c) for c in contact]}
    return ba.make_episode(rows, 0.008)


EPISODES = [synthetic_episode(s, steps, gait)
            for s, (steps, gait) in enumerate([(400, "walk"), (1000, "walk"), (250, "walk"), (37, "walk"),
                                               (300, "stand"), (300, "fly"), (300, "hop"), (5, "fly"),
                                               (1, "stand"), (2, "walk"), (9, "hop"), (130, "fly")])]


# --------------------------------------------------------------------------- #
# The four axes are axes_selected.json's code
# --------------------------------------------------------------------------- #
def test_measures_are_the_selected_axes_in_arm_order():
    assert [(name, arm) for name, _, arm in ba.MEASURES] == [(n, a["arm"]) for n, a in SELECTED.items()]
    assert [fn.__name__ for _, fn, _ in ba.MEASURES] == list(SELECTED)


@pytest.mark.parametrize("name, fn, arm", ba.MEASURES)
def test_measure_source_is_the_json_code(name, fn, arm):
    """Same AST as the JSON's ``def measure(ep)`` once the function is renamed."""
    mine = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]
    theirs = ast.parse(SELECTED[name]["code"]).body[0]
    mine.name = theirs.name
    assert ast.dump(mine) == ast.dump(theirs)


@pytest.mark.parametrize("name, fn, arm", ba.MEASURES)
def test_measure_values_match_the_json_code(name, fn, arm):
    compiled = ad.compile_measure(SELECTED[name]["code"])
    finite = 0
    for ep in EPISODES:
        mine, theirs = ad.evaluate_measure(fn, ep), ad.evaluate_measure(compiled, ep)
        assert mine == theirs or (math.isnan(mine) and math.isnan(theirs))
        finite += math.isfinite(mine)
    assert finite >= len(EPISODES) - 2      # the fallbacks cover the odd episodes
    walking = [ad.evaluate_measure(fn, ep) for ep in EPISODES[:3]]
    assert len(set(walking)) == 3           # not a constant


def test_selected_ranges_are_usable_grid_ranges():
    for axis in SELECTED.values():
        assert math.isfinite(axis["lo"]) and math.isfinite(axis["hi"]) and axis["lo"] < axis["hi"]


def test_columns_are_the_four_axes_then_the_panel():
    columns = ba.column_names()
    assert columns[:4] == list(SELECTED)
    assert columns[4:] == ["panel_" + name for name, _ in ad.PANEL] and len(columns) == 16
    values = ba.episode_measures(EPISODES[0])
    assert list(values) == columns and all(math.isfinite(v) for v in values.values())
    for name, fn in ad.PANEL:
        assert values["panel_" + name] == ad.evaluate_measure(fn, EPISODES[0])
    assert ba.supported("Walker2d-v5") and not ba.supported("HalfCheetah-v4")


def test_make_episode_has_the_capture_schema():
    ep = EPISODES[0]
    assert set(ep) == set(ad.STATE_KEYS) | {"dt"}
    assert ep["obs"].dtype == np.float32 and ep["obs"].shape == (400, 17)
    assert ep["action"].dtype == np.float32 and ep["foot_contact"].dtype == np.uint8
    assert ep["foot_contact"].shape == (400, 2) and ep["pitch"].dtype == np.float64
    assert not ep["obs"].flags.writeable


# --------------------------------------------------------------------------- #
# Aggregation and failures
# --------------------------------------------------------------------------- #
def test_aggregate_means_finite_episodes_and_counts_failures():
    columns = ba.column_names()
    per_episode = [{c: 1.0 for c in columns}, {c: 3.0 for c in columns}, {c: 5.0 for c in columns}]
    per_episode[1]["vertical_bounce"] = float("nan")
    for e in per_episode:
        e["panel_pitch_std"] = float("nan")
    per_episode.append({})                    # an episode that could not be built
    means, failures = ba.aggregate(per_episode)
    assert means["stance_knee_crouch"] == 3.0 and means["vertical_bounce"] == 3.0
    assert math.isnan(means["panel_pitch_std"])
    assert failures["vertical_bounce"] == 2 and failures["panel_pitch_std"] == 4
    assert failures["stance_knee_crouch"] == 1 and set(failures) == set(columns)
    assert ba.json_number(means["panel_pitch_std"]) is None and ba.json_number(2) == 2.0
    means, failures = ba.aggregate([{c: 2.0 for c in columns}])
    assert failures == {} and means == {c: 2.0 for c in columns}


def test_measure_rows_never_raises(capsys):
    assert ba.measure_rows({"step": [], "obs": []}, 0.008) == {}
    assert "behaviour measures skipped" in capsys.readouterr().out
    broken = synthetic_episode(0, steps=50)
    rows = {k: list(v) for k, v in broken.items() if k != "dt"}
    rows["obs"] = [np.full(17, np.nan, np.float32)] * 50
    values = ba.measure_rows(rows, 0.008)
    assert math.isnan(values["stance_knee_crouch"]) and math.isnan(values["vertical_bounce"])
    assert math.isfinite(values["panel_pitch_mean"])     # pitch comes from qpos, not obs


# --------------------------------------------------------------------------- #
# rollout_descriptors on the real env, against the capture's states
# --------------------------------------------------------------------------- #
class LinearAgent:
    """Deterministic per-row policy, so batched and single rollouts agree."""

    def __init__(self, scale):
        rng = np.random.default_rng(0)
        self.w = rng.normal(0, 1, (17, 6)) * scale

    def sample_actions(self, observations, temperature=1.0):
        return np.tanh(np.asarray(observations, dtype=np.float64) @ self.w).astype(np.float32)


@pytest.fixture(scope="module")
def walker_rollout():
    pytest.importorskip("mujoco")
    import capture_xqc_rollout as cap
    import llmge_descriptors

    saved = {k: os.environ.pop(k) for k in list(os.environ) if k.startswith("LLMGE_AUX")}
    os.environ.setdefault("MUJOCO_GL", "disable")
    try:
        agent, num_seeds, episodes, seed = LinearAgent(0.05), 2, 2, 42
        desc = llmge_descriptors.rollout_descriptors(agent, "Walker2d-v5", num_seeds, num_episodes=episodes,
                                                     seed=seed)
        captured = []
        for ep in range(episodes):
            for s in range(num_seeds):
                _, summary, _, states, _ = cap.rollout_single_seed(
                    agent, num_seeds, "Walker2d-v5", seed_index=s, episode_index=ep,
                    reset_seed=seed + 1000 * s + ep, max_steps=1000, plan=cap.FramePlan(), render=False)
                captured.append((s, ep, summary, states))
    finally:
        os.environ.update(saved)
    return desc, captured


def test_rollout_descriptors_log_every_measure(walker_rollout):
    desc, _ = walker_rollout
    assert desc["behavior_measure_names"] == ba.column_names()
    assert desc["behavior_measure_failures"] == {}
    for name in ba.column_names():
        assert isinstance(desc[name], float) and math.isfinite(desc[name])
    json.dumps(desc, allow_nan=False)        # descriptors.json stays strict JSON


def test_rollout_descriptors_match_the_capture_states(walker_rollout):
    """Same episodes as capture_xqc_rollout: same foot order, pitch / height
    source, obs, and so the same measure values, averaged over seeds and episodes."""
    desc, captured = walker_rollout
    per_episode = []
    for s, ep, summary, states in captured:
        assert summary["return"] == pytest.approx(desc["returns"][s][ep], rel=1e-9)
        assert states["foot_contact"].mean(axis=0) == pytest.approx(desc["foot_contact"][s][ep])
        episode = {k: states[k] for k in ad.STATE_KEYS}
        episode["dt"] = summary["dt"]
        per_episode.append(ba.episode_measures(episode))
    assert len({len(st["step"]) for _, _, _, st in captured}) > 1     # episodes of different lengths
    for name in ba.column_names():
        expected = float(np.mean([e[name] for e in per_episode]))
        assert desc[name] == pytest.approx(expected, rel=1e-9, abs=1e-12), name
    assert desc["foot_contact_0"] == pytest.approx(np.mean([st["foot_contact"][:, 0].mean()
                                                            for _, _, _, st in captured]))
    assert desc["panel_duty_asymmetry"] != desc["panel_double_support"]


def test_rollout_descriptors_skip_the_measures_off_walker2d():
    pytest.importorskip("mujoco")
    import llmge_descriptors

    class Still:
        def sample_actions(self, observations, temperature=1.0):
            return np.zeros((observations.shape[0], 6), np.float32)

    desc = llmge_descriptors.rollout_descriptors(Still(), "HalfCheetah-v4", 1, num_episodes=1, seed=0)
    assert "behavior_measure_names" not in desc and "stance_knee_crouch" not in desc
    assert "foot_contact_0" in desc


# --------------------------------------------------------------------------- #
# The results CSV (train_xqc_gene.py with a stub trainer)
# --------------------------------------------------------------------------- #
GENE = '''ALGO = "xqc"
def get_architecture_kwargs():
    return dict(hidden_dims_actor=[64, 64])
def get_xqc_kwargs():
    return dict(batch_size=256)
'''


def run_gene(tmp_path, monkeypatch, desc):
    """train_xqc_gene.main with train_xqc.py replaced by a writer of ``desc``."""
    llmge = tmp_path / "llmge"
    (llmge / "models").mkdir(parents=True, exist_ok=True)
    (llmge / "models" / "network_g1.py").write_text(GENE)
    monkeypatch.setattr(train_xqc_gene, "LLMGE_DIR", str(llmge))
    monkeypatch.setenv("XQC_RUNS", str(tmp_path / "runs"))
    monkeypatch.delenv("LLMGE_AUX_LIBRARY", raising=False)

    def fake_run(cmd, **kwargs):
        run_dir = dict(a.split("=", 1) for a in cmd if "=" in a)["run_dir"]
        if desc is not None:
            with open(os.path.join(run_dir, "descriptors.json"), "w") as f:
                json.dump(desc, f)
        return type("Proc", (), {"returncode": 0 if desc is not None else 1})()

    monkeypatch.setattr(train_xqc_gene.subprocess, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["train_xqc_gene.py", "-network", "models.network_g1",
                                      "-env", "Walker2d-v5", "-timesteps", "1000"])
    train_xqc_gene.main()
    lines = (llmge / "results" / "g1_results.csv").read_text().splitlines()
    stats = json.loads((llmge / "stats" / "g1_stats.json").read_text())
    return lines[0].split(","), lines[1].split(","), stats


def base_descriptors():
    return {"mean_return_per_seed": [100.0, 300.0], "actor_params": 1234, "mean_distance": 5.0,
            "mean_control_cost": 0.01, "mean_return_forward": 50.0, "mean_return_ctrl": -1.0,
            "foot_geom_names": ["foot_geom", "foot_left_geom"], "foot_contact_0": 0.4, "foot_contact_1": 0.6}


def test_results_row_carries_every_measure_by_name(tmp_path, monkeypatch):
    desc = base_descriptors()
    columns = ba.column_names()
    desc["behavior_measure_names"] = columns
    desc["behavior_measure_failures"] = {"vertical_bounce": 20}
    desc.update({name: 0.5 + i for i, name in enumerate(columns)})
    desc["vertical_bounce"] = None            # no finite episode
    header, row, stats = run_gene(tmp_path, monkeypatch, desc)
    old = train_xqc_gene.HEADER.split(",")
    assert header == old + columns            # the old columns keep their names and places
    values = [float(v) for v in row]          # run_improved.py converts the whole row
    by_name = dict(zip(header, values))
    assert by_name["mean_reward"] == 200.0 and by_name["foot_contact_1"] == 0.6
    assert by_name["stance_knee_crouch"] == 0.5 and by_name["panel_forward_speed_mean"] == 15.5
    assert math.isnan(by_name["vertical_bounce"])
    assert stats["behavior_measures"]["vertical_bounce"] is None
    assert stats["behavior_measure_failures"] == {"vertical_bounce": 20}
    assert ad.read_results_row(str(tmp_path / "llmge" / "results" / "g1_results.csv"))["mean_reward"] == 200.0


def test_results_row_without_measures_and_failed_row_are_unchanged(tmp_path, monkeypatch):
    header, row, stats = run_gene(tmp_path, monkeypatch, base_descriptors())     # e.g. HalfCheetah
    assert header == train_xqc_gene.HEADER.split(",") and len(row) == 12
    assert "behavior_measures" not in stats
    header, row, stats = run_gene(tmp_path, monkeypatch, None)                   # training failed
    assert header == train_xqc_gene.HEADER.split(",") and float(row[0]) == train_xqc_gene.FAILED
    assert stats["status"] == "failed"
