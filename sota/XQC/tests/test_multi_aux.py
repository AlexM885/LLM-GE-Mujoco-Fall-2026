"""Tests for the multi-component aux reward (xqc/envs/multi_aux.py) and its wiring.

Run from the repo root in the XQC venv:
    python -m pytest sota/XQC/tests -q
"""

from __future__ import annotations

import json
import os
import sys
import time

import gymnasium as gym
import numpy as np
import pytest

XQC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, XQC_DIR)

from xqc.envs import multi_aux as ma  # noqa: E402

LIB_DIR = os.path.join(XQC_DIR, "aux_libraries")
HAND = os.path.join(LIB_DIR, "hand_walker2d.json")
ENV_VARS = (ma.LIBRARY_ENV, ma.WEIGHTS_ENV, ma.MODE_ENV, ma.GAMMA_ENV,
            "LLMGE_AUX_REWARD_CACHE", "LLMGE_AUX_REWARD_LAM")


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    for name in ENV_VARS:
        monkeypatch.delenv(name, raising=False)


def lib(*components, schema=ma.LIBRARY_SCHEMA):
    return {"schema": schema, "components": [
        {"name": n, "code": c} for n, c in components]}


def code(body):
    return "def aux_reward(obs, action, info):\n    return " + body + "\n"


class ScriptedEnv(gym.Env):
    """1-D env: obs[0] = step count / 10, terminates or truncates on a schedule."""

    metadata = {"render_modes": []}

    def __init__(self, length=5, terminate=True):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (2,), np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, (1,), np.float32)
        self.length, self.terminate, self.t = length, terminate, 0

    def _obs(self):
        return np.array([self.t / 10.0, 0.0], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        return self._obs(), {"x_position": 0.0}

    def step(self, action):
        self.t += 1
        done = self.t >= self.length
        return (self._obs(), 1.0, done and self.terminate, done and not self.terminate,
                {"x_position": float(self.t)})


# --------------------------------------------------------------------------- #
# Libraries
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["hand_walker2d", "velocity_walker2d", "dummy_walker2d",
                                  "hand_halfcheetah"])
def test_shipped_libraries_load_as_pbrs(name):
    payload, comps = ma.load_library(os.path.join(LIB_DIR, f"{name}.json"), state_only=True)
    assert payload["schema"] == ma.LIBRARY_SCHEMA
    assert comps and all(callable(c.fn) for c in comps)


def test_shipped_walker_components_are_bounded_and_vary():
    env = gym.make("Walker2d-v5")
    _, comps = ma.load_library(HAND)
    obs, info = env.reset(seed=0)
    values = []
    rng = np.random.default_rng(0)
    for _ in range(300):
        obs, _, term, trunc, info = env.step(rng.uniform(-1, 1, 6))
        values.append(ma.component_values_over(comps, obs, None, info))
        if term or trunc:
            obs, info = env.reset()
    values = np.array(values)
    assert np.isfinite(values).all()
    assert values.min() >= 0.0 and values.max() <= 1.0
    assert (values.std(axis=0) > 1e-3).all(), "every hand component must vary over states"


def test_library_rejections():
    with pytest.raises(ma.LibraryError, match="schema"):
        ma.library_components(lib(("a", code("0.0")), schema="v0"))
    with pytest.raises(ma.LibraryError, match="no components"):
        ma.library_components({"schema": ma.LIBRARY_SCHEMA, "components": []})
    with pytest.raises(ma.LibraryError, match="must match"):
        ma.library_components(lib(("Bad-Name", code("0.0"))))
    with pytest.raises(ma.LibraryError, match="duplicate"):
        ma.library_components(lib(("a", code("0.0")), ("a", code("1.0"))))
    with pytest.raises(ma.LibraryError, match="import|forbidden|exactly one"):
        ma.library_components(lib(("a", "import os\ndef aux_reward(obs, action, info):\n    return 0.0\n")))
    # PBRS potentials must be state-only; bonus mode may read the action.
    action_reader = lib(("effort", code("float(np.sum(np.square(action)))")))
    with pytest.raises(ma.LibraryError, match="state only"):
        ma.library_components(action_reader, state_only=True)
    assert ma.library_components(action_reader, state_only=False)[0].name == "effort"
    too_many = lib(*[(f"c{i}", code("0.0")) for i in range(ma.MAX_COMPONENTS + 1)])
    with pytest.raises(ma.LibraryError, match="max"):
        ma.library_components(too_many)


# --------------------------------------------------------------------------- #
# Weights
# --------------------------------------------------------------------------- #
def test_parse_weights_forms():
    names = ["a", "b", "c"]
    assert ma.parse_weights(None, names).tolist() == [1.0, 1.0, 1.0]
    assert ma.parse_weights("equal", names).tolist() == [1.0, 1.0, 1.0]
    assert np.allclose(ma.parse_weights("equal:6", names), [2.0, 2.0, 2.0])
    assert ma.parse_weights('{"a": 2, "c": 0.5}', names).tolist() == [2.0, 0.0, 0.5]
    per_seed = json.dumps([{"a": 1}, {"b": 3}])
    assert ma.parse_weights(per_seed, names, 0).tolist() == [1.0, 0.0, 0.0]
    assert ma.parse_weights(per_seed, names, 1).tolist() == [0.0, 3.0, 0.0]
    assert ma.parse_weights(per_seed, names, 2).tolist() == [1.0, 0.0, 0.0]  # cycles


@pytest.mark.parametrize("raw,match", [
    ('{"zzz": 1}', "unknown"), ('{"a": -1}', "outside"), ('{"a": 1e9}', "outside"),
    ('{"a": "x"}', "not a number"), ('{"a": true}', "not a number"), ("[]", "empty"),
    ("garbage", "JSON"), ('"str"', "object"), ("equal:abc", "bad weight"),
])
def test_parse_weights_rejects(raw, match):
    with pytest.raises(ma.LibraryError, match=match):
        ma.parse_weights(raw, ["a", "b"])


# --------------------------------------------------------------------------- #
# Wrapper semantics
# --------------------------------------------------------------------------- #
def _wrapper(env, body, weight=2.0, mode="pbrs", gamma=0.9):
    comps = ma.library_components(lib(("p", code(body))), state_only=(mode == "pbrs"))
    return ma.MultiAuxRewardWrapper(env, comps, [weight], mode=mode, gamma=gamma)


def test_pbrs_terms_and_terminal_potential_zero():
    w = _wrapper(ScriptedEnv(length=3, terminate=True), "float(obs[0])")
    w.reset()
    shaped = [w.step(np.zeros(1))[1] for _ in range(3)]
    # Phi(s_t) = t/10, gamma = 0.9, weight 2, Phi(terminal) := 0.
    expected = [1 + 2 * (0.9 * 0.1 - 0.0), 1 + 2 * (0.9 * 0.2 - 0.1), 1 + 2 * (0.9 * 0.0 - 0.2)]
    assert np.allclose(shaped, expected)


def test_pbrs_truncation_keeps_bootstrap_potential():
    w = _wrapper(ScriptedEnv(length=2, terminate=False), "float(obs[0])")
    w.reset()
    shaped = [w.step(np.zeros(1))[1] for _ in range(2)]
    assert np.allclose(shaped, [1 + 2 * 0.09, 1 + 2 * (0.9 * 0.2 - 0.1)])


def test_pbrs_episode_shaping_telescopes():
    # Undiscounted sum of F over an episode ending in termination is -Phi(s_0)
    # when gamma = 1: shaping cannot add return in total, only move it in time.
    w = _wrapper(ScriptedEnv(length=6, terminate=True), "0.3 + float(obs[0])", weight=1.0, gamma=1.0)
    w.reset()
    total = sum(w.step(np.zeros(1))[1] - 1.0 for _ in range(6))
    assert total == pytest.approx(-0.3)


def test_bonus_mode_adds_value_each_step():
    w = _wrapper(ScriptedEnv(length=3), "float(obs[0])", weight=2.0, mode="bonus")
    w.reset()
    shaped = [w.step(np.zeros(1))[1] for _ in range(3)]
    assert np.allclose(shaped, [1.2, 1.4, 1.6])


def test_components_are_clipped_and_failures_shape_nothing():
    w = _wrapper(ScriptedEnv(length=3), "float(obs[0]) * 1000.0", weight=1.0, gamma=1.0)
    w.reset()
    r1 = w.step(np.zeros(1))[1]
    assert r1 == pytest.approx(1.0 + 1.0)   # clipped to 1, prev 0
    w2 = _wrapper(ScriptedEnv(length=3), 'float(info["missing_key"])', weight=5.0)
    w2.reset()
    assert [w2.step(np.zeros(1))[1] for _ in range(3)] == [1.0, 1.0, 1.0]
    assert w2.audit()["components"]["p"]["phi_fail_rate"] == pytest.approx(1.0)


def test_pbrs_rejects_action_reading_component():
    comps = ma.library_components(lib(("e", code("float(action[0])"))), state_only=False)
    with pytest.raises(ma.LibraryError, match="state-only"):
        ma.MultiAuxRewardWrapper(ScriptedEnv(), comps, [1.0], mode="pbrs")


def test_evaluate_components_timeout_gives_nan():
    def slow(obs, action, info):
        time.sleep(0.2)
        return 1.0
    out = ma.evaluate_components([lambda o, a, i: 0.5, slow, lambda o, a, i: 0.7],
                                 None, None, {}, timeout_sec=0.05)
    assert out[0] == 0.5 and np.isnan(out[1]) and np.isnan(out[2])
    # The timer is disarmed afterwards.
    time.sleep(0.1)


def test_audit_reports_activity():
    w = _wrapper(ScriptedEnv(length=4), "float(obs[0])", weight=1.0, mode="bonus")
    w.reset()
    for _ in range(4):
        w.step(np.zeros(1))
    a = w.audit()
    assert a["steps_taken"] == 4 and a["mode"] == "bonus"
    c = a["components"]["p"]
    assert c["weight"] == 1.0 and c["phi_mean"] > 0 and c["shaping_per_step"] > 0


# --------------------------------------------------------------------------- #
# make_env / ParallelEnv wiring
# --------------------------------------------------------------------------- #
def test_make_env_wraps_training_env_only(monkeypatch):
    from xqc.envs.envs import ParallelEnv, make_env
    monkeypatch.setenv(ma.LIBRARY_ENV, HAND)
    monkeypatch.setenv(ma.WEIGHTS_ENV, json.dumps([{"upright": 1.0}, {"upright": 3.0, "forward_speed": 2.0}]))
    train = ParallelEnv(["Walker2d-v5"] * 3, seed=0)
    wrappers = [ma.find_aux_wrapper(e) for e in train.envs]
    assert all(isinstance(w, ma.MultiAuxRewardWrapper) for w in wrappers)
    assert wrappers[0].weights.tolist() == [1.0, 0, 0, 0, 0]
    assert wrappers[1].weights.tolist() == [3.0, 0, 2.0, 0, 0]
    assert wrappers[2].weights.tolist() == [1.0, 0, 0, 0, 0]
    assert wrappers[0].gamma == pytest.approx(0.995)  # XQC's get_discount for 1000-step episodes
    evaluation = ParallelEnv(["Walker2d-v5"] * 2, seed=42, aux_reward=False)
    ma.assert_unshaped(evaluation)
    with pytest.raises(RuntimeError, match="plain reward"):
        ma.assert_unshaped(train)
    assert ma.find_aux_wrapper(make_env("Walker2d-v5", aux_reward=False)) is None


def test_make_env_bad_library_is_an_error(monkeypatch, tmp_path):
    from xqc.envs.envs import make_env
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(lib(("e", code("float(action[0])")))))
    monkeypatch.setenv(ma.LIBRARY_ENV, str(bad))
    with pytest.raises(ma.LibraryError):
        make_env("Walker2d-v5")


def test_library_takes_precedence_over_legacy_cache(monkeypatch, tmp_path):
    from xqc.envs.envs import make_env
    cache = tmp_path / "cache.json"
    cache.write_text(json.dumps({"aux_reward_code": code("1.0"), "lam": 1.0}))
    monkeypatch.setenv("LLMGE_AUX_REWARD_CACHE", str(cache))
    monkeypatch.setenv(ma.LIBRARY_ENV, HAND)
    assert isinstance(ma.find_aux_wrapper(make_env("Walker2d-v5")), ma.MultiAuxRewardWrapper)


def test_shaped_walker_rewards_differ_and_obs_identical(monkeypatch):
    from xqc.envs.envs import make_env
    plain = make_env("Walker2d-v5", aux_reward=False)
    monkeypatch.setenv(ma.LIBRARY_ENV, HAND)
    monkeypatch.setenv(ma.WEIGHTS_ENV, "equal:10")
    shaped = make_env("Walker2d-v5")
    o1, _ = plain.reset(seed=3)
    o2, _ = shaped.reset(seed=3)
    rng = np.random.default_rng(1)
    diffs = []
    for _ in range(50):
        a = rng.uniform(-1, 1, 6)
        p = plain.step(a)
        s = shaped.step(a)
        assert np.array_equal(p[0], s[0]) and p[2] == s[2] and p[3] == s[3]
        diffs.append(s[1] - p[1])
        if p[2] or p[3]:
            break
    assert np.abs(diffs).max() > 0


# --------------------------------------------------------------------------- #
# Eval-time component probes
# --------------------------------------------------------------------------- #
class _RandomAgent:
    def __init__(self, act_dim):
        self.rng = np.random.default_rng(0)
        self.act_dim = act_dim

    def sample_actions(self, obs, temperature=0.0):
        return self.rng.uniform(-1, 1, (obs.shape[0], self.act_dim)).astype(np.float32)


def test_rollout_descriptors_report_component_means(monkeypatch):
    from llmge_descriptors import rollout_descriptors
    monkeypatch.setenv(ma.LIBRARY_ENV, HAND)
    desc = rollout_descriptors(_RandomAgent(6), "Walker2d-v5", num_seeds=2, num_episodes=1, seed=0)
    assert desc["aux_component_names"] == ["upright", "height_margin", "forward_speed",
                                           "leg_alternation", "steady_pitch"]
    for name in desc["aux_component_names"]:
        assert 0.0 <= desc[f"aux_{name}"] <= 1.0
        assert len(desc["aux_component_per_seed"][name]) == 2
    monkeypatch.delenv(ma.LIBRARY_ENV)
    plain = rollout_descriptors(_RandomAgent(6), "Walker2d-v5", num_seeds=1, num_episodes=1, seed=0)
    assert "aux_component_names" not in plain


def test_components_cannot_modify_learner_observation():
    # Static rejection of writes through a subscript/attribute...
    with pytest.raises(ma.LibraryError, match="must not modify"):
        ma.library_components(lib(("w", "def aux_reward(obs, action, info):\n    obs[0] = 9.0\n    return 0.0\n")))
    with pytest.raises(ma.LibraryError, match="must not modify"):
        ma.library_components(lib(("w", "def aux_reward(obs, action, info):\n    info['x_position'] += 1.0\n    return 0.0\n")))
    # ...and defence in depth: components only ever see copies.
    seen = []

    def mutate(obs, action, info):
        obs[0] = 123.0
        info["x_position"] = -1.0
        seen.append(obs is original)
        return 0.5
    original = np.array([1.0, 2.0], dtype=np.float32)
    info = {"x_position": 3.0}
    out = ma.evaluate_components([mutate], original, np.zeros(1), info)
    assert out.tolist() == [0.5] and seen == [False]
    assert original.tolist() == [1.0, 2.0] and info == {"x_position": 3.0}


def test_failed_component_counts_as_zero_potential_and_telescopes():
    # Component fails (NaN) on odd steps: Phi treated as 0 there, so the
    # undiscounted episode sum of F still telescopes to -Phi(s_0).
    body = "float(obs[0]) + 0.3 if obs[0] * 10 % 2 < 1 else float(np.log(-1.0))"
    w = _wrapper(ScriptedEnv(length=6, terminate=True), body, weight=1.0, gamma=1.0)
    w.reset()
    total = sum(w.step(np.zeros(1))[1] - 1.0 for _ in range(6))
    assert total == pytest.approx(-0.3)


def test_resync_recomputes_potential_from_given_state():
    w = _wrapper(ScriptedEnv(length=5), "float(obs[0])", weight=1.0, gamma=1.0)
    w.reset()
    w.resync(np.array([0.4, 0.0], dtype=np.float32), {"x_position": 0.0})
    # Next transition: Phi(s')=0.1 (t=1), prev must be the resynced 0.4.
    assert w.step(np.zeros(1))[1] == pytest.approx(1.0 + (0.1 - 0.4))


def test_late_alarm_never_escapes_evaluate_components():
    # Arm a timer that fires right as components finish; nothing may escape.
    for _ in range(50):
        out = ma.evaluate_components([lambda o, a, i: 0.1] * 3, np.zeros(2), None, {},
                                     timeout_sec=1e-4)
        assert out.shape == (3,)
    time.sleep(0.01)
