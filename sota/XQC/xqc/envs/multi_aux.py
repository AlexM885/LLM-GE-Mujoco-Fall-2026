"""Multi-component auxiliary reward shaping for XQC training envs.

A *library* is a small set of named reward components, each a sandboxed
snippet with the existing aux_reward signature::

    def aux_reward(obs, action, info):
        return <float in [0, 1]>

Components are written once per run (by a VLM, a text-only LLM, or by hand;
see src/aux_library.py and sota/XQC/aux_libraries/) and stay fixed, so a
weight always points at the same formula. Each training env gets a weight
vector over the components; the shaped training reward is

    pbrs  (default):  r' = r + sum_k w_k * (gamma * Phi_k(s') - Phi_k(s))
    bonus:            r' = r + sum_k w_k * Phi_k(s')

PBRS (Ng, Harada & Russell 1999) treats every component as a state
potential. With Phi(terminal) = 0 it leaves the optimal policy of the base
MDP unchanged, so a component cannot create the stand-still / survival traps
that plain bonuses caused on Walker2d and Hopper; it can only change how fast
the agent learns. PBRS components must therefore be state-only: a component
that reads ``action`` is rejected in pbrs mode. ``gamma`` must be the
learner's own discount (make_env passes XQC's get_discount value).

Evaluation never sees this wrapper: train_xqc.py builds its eval env with
aux_reward=False and checks it (assert_unshaped). Fitness is the plain
environment return.

Environment variables (read by xqc.envs.envs.make_env):

    LLMGE_AUX_LIBRARY   path to a library JSON (schema aux-reward-library-v1)
    LLMGE_AUX_WEIGHTS   weights: unset/"equal" -> 1.0 each; "equal:<total>" ->
                        total/K each; a JSON object {name: w}; or a JSON list of
                        such objects, one per vmapped training seed (seed i
                        gets entry i % len), so one XQC job can train several
                        weight vectors side by side
    LLMGE_AUX_MODE      "pbrs" (default) or "bonus"
    LLMGE_AUX_GAMMA     override the discount used by PBRS
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
import signal
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

import gymnasium as gym
import numpy as np

from xqc.envs.aux_reward_sandbox import (
    AuxRewardSandboxError, load_aux_reward, validate_aux_reward_code)

LIBRARY_SCHEMA = "aux-reward-library-v1"
LIBRARY_ENV = "LLMGE_AUX_LIBRARY"
WEIGHTS_ENV = "LLMGE_AUX_WEIGHTS"
MODE_ENV = "LLMGE_AUX_MODE"
GAMMA_ENV = "LLMGE_AUX_GAMMA"

MODES = ("pbrs", "bonus")
#: Every component value is clipped into [-COMPONENT_CLIP, COMPONENT_CLIP].
#: The prompt and the hand libraries ask for [0, 1].
COMPONENT_CLIP = 1.0
#: Largest weight one component may carry. XQC normalises the summed reward
#: by the running scale of the discounted return, so only the ratio between
#: the base reward and sum_k w_k * F_k matters; 100 is far past useful.
MAX_WEIGHT = 100.0
MAX_COMPONENTS = 8
NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,31}$")
#: Time budget for all components of one step together (SIGALRM).
STEP_TIMEOUT_SEC = 0.05


class LibraryError(ValueError):
    """A library file or a weight specification is unusable."""


@dataclass
class Component:
    name: str
    code: str
    fn: Callable[[Any, Any, Mapping[str, Any]], float]
    description: str = ""
    meta: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Validation and loading
# --------------------------------------------------------------------------- #
def reads_name(code: str, name: str) -> bool:
    """Whether the snippet ever reads the variable ``name``."""
    tree = ast.parse(code)
    return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
               for n in ast.walk(tree))


def writes_through_subscript(code: str) -> bool:
    """Whether the snippet assigns into a subscript or attribute (e.g. ``obs[0] = 1``).

    The sandbox allows local assignments, and obs/info are the live objects the
    learner receives, so writing into them would corrupt the observation.
    """
    tree = ast.parse(code)
    for node in ast.walk(tree):
        targets = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AugAssign):
            targets = [node.target]
        for t in targets:
            for sub in ast.walk(t):
                if isinstance(sub, (ast.Subscript, ast.Attribute)) and isinstance(sub.ctx, ast.Store):
                    return True
    return False


def validate_component_spec(spec: Mapping[str, Any], *, state_only: bool) -> tuple[bool, str]:
    """Static check of one component dict ``{name, code, description?}``."""
    if not isinstance(spec, Mapping):
        return False, "component must be an object"
    name = spec.get("name")
    if not isinstance(name, str) or not NAME_RE.match(name):
        return False, f"component name {name!r} must match {NAME_RE.pattern}"
    code = spec.get("code")
    ok, reason = validate_aux_reward_code(code if isinstance(code, str) else "")
    if not ok:
        return False, f"{name}: {reason}"
    if writes_through_subscript(code):
        return False, f"{name}: assigns into a subscript or attribute; components must not modify obs/info"
    if state_only and reads_name(code, "action"):
        return False, (f"{name}: reads `action`; a PBRS potential must depend on the "
                       "state only (obs, info)")
    return True, ""


def library_components(payload: Mapping[str, Any], *, state_only: bool = True) -> list[Component]:
    """Validate a library payload and compile its components (sandboxed)."""
    if not isinstance(payload, Mapping):
        raise LibraryError("library must be a JSON object")
    if payload.get("schema") != LIBRARY_SCHEMA:
        raise LibraryError(f"library schema {payload.get('schema')!r}, expected {LIBRARY_SCHEMA!r}")
    specs = payload.get("components")
    if not isinstance(specs, list) or not specs:
        raise LibraryError("library has no components")
    if len(specs) > MAX_COMPONENTS:
        raise LibraryError(f"library has {len(specs)} components (max {MAX_COMPONENTS})")
    seen: set[str] = set()
    out: list[Component] = []
    for spec in specs:
        ok, reason = validate_component_spec(spec, state_only=state_only)
        if not ok:
            raise LibraryError(reason)
        if spec["name"] in seen:
            raise LibraryError(f"duplicate component name {spec['name']!r}")
        seen.add(spec["name"])
        try:
            fn = load_aux_reward(spec["code"])
        except AuxRewardSandboxError as exc:
            raise LibraryError(f"{spec['name']}: {exc}") from exc
        meta = {k: v for k, v in spec.items() if k not in ("name", "code", "description")}
        out.append(Component(spec["name"], spec["code"], fn, str(spec.get("description", "")), meta))
    return out


def load_library(path: str, *, state_only: bool = True) -> tuple[dict, list[Component]]:
    with open(path, encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload, library_components(payload, state_only=state_only)


def parse_weights(raw: str | None, names: Sequence[str], env_index: int = 0) -> np.ndarray:
    """Weight vector for training env ``env_index`` (see module docstring)."""
    k = len(names)
    text = (raw or "").strip()
    if not text or text == "equal":
        return np.ones(k)
    if text.startswith("equal:"):
        try:
            total = float(text.split(":", 1)[1])
        except ValueError as exc:
            raise LibraryError(f"bad weight spec {text!r}") from exc
        return _check_weights(np.full(k, total / k), names)
    try:
        spec = json.loads(text)
    except json.JSONDecodeError as exc:
        raise LibraryError(f"{WEIGHTS_ENV} is neither 'equal[:total]' nor JSON: {exc}") from exc
    if isinstance(spec, list):
        if not spec:
            raise LibraryError("empty weight list")
        spec = spec[env_index % len(spec)]
    if not isinstance(spec, Mapping):
        raise LibraryError("weights must be a JSON object {component: weight} or a list of them")
    unknown = set(spec) - set(names)
    if unknown:
        raise LibraryError(f"weights name unknown components {sorted(unknown)}; library has {list(names)}")
    w = np.zeros(k)
    for i, name in enumerate(names):
        value = spec.get(name, 0.0)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise LibraryError(f"weight {name}={value!r} is not a number")
        w[i] = float(value)
    return _check_weights(w, names)


def _check_weights(w: np.ndarray, names: Sequence[str]) -> np.ndarray:
    for name, value in zip(names, w):
        if not math.isfinite(value) or value < 0 or value > MAX_WEIGHT:
            raise LibraryError(f"weight {name}={value} outside [0, {MAX_WEIGHT}]")
    return w


# --------------------------------------------------------------------------- #
# Calling the components
# --------------------------------------------------------------------------- #
class _Timeout(Exception):
    pass


def _on_alarm(_signum, _frame):
    raise _Timeout()


def evaluate_components(fns: Sequence[Callable], obs, action, info, *,
                        timeout_sec: float = STEP_TIMEOUT_SEC,
                        clip: float = COMPONENT_CLIP) -> np.ndarray:
    """Call every component once under one shared time budget.

    Returns a float array; a component that raises, times out, or returns a
    non-finite / non-numeric value gives NaN (callers decide what NaN means).
    Finite values are clipped into [-clip, clip].
    """
    out = np.full(len(fns), np.nan)
    # Each component gets its own copies: the learner receives the very same
    # obs/info objects, so a component must not be able to alter them.
    obs_arr = np.asarray(obs) if obs is not None else None

    def run_all():
        for i, fn in enumerate(fns):
            try:
                v = float(fn(None if obs_arr is None else obs_arr.copy(),
                             None if action is None else np.array(action, copy=True),
                             dict(info) if isinstance(info, Mapping) else info))
            except _Timeout:
                raise
            except Exception:  # pylint: disable=broad-except
                continue
            if math.isfinite(v):
                out[i] = min(max(v, -clip), clip)

    if not (timeout_sec and timeout_sec > 0):
        run_all()
        return out
    old = signal.signal(signal.SIGALRM, _on_alarm)
    try:
        signal.setitimer(signal.ITIMER_REAL, max(timeout_sec, 1e-4))
        run_all()
    except _Timeout:
        pass  # components not reached stay NaN
    finally:
        _disarm_alarm(old)
    return out


def _disarm_alarm(old_handler) -> None:
    """Cancel the timer and restore the handler without letting a late alarm escape.

    An alarm that fired just before the cancel is delivered at the next Python
    bytecode, possibly inside this function. Ignoring SIGALRM first means a
    pending delivery runs no handler; the retry covers an alarm landing during
    the first call itself. A _Timeout escaping here would kill the training
    process for all vmapped seeds.
    """
    for _ in range(3):
        try:
            signal.signal(signal.SIGALRM, signal.SIG_IGN)
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, old_handler)
            return
        except _Timeout:
            continue
    return out


# --------------------------------------------------------------------------- #
# Wrapper
# --------------------------------------------------------------------------- #
class MultiAuxRewardWrapper(gym.Wrapper):
    """Add ``sum_k w_k * F_k`` to the step reward (training envs only)."""

    def __init__(self, env: gym.Env, components: Sequence[Component], weights, *,
                 mode: str = "pbrs", gamma: float = 0.99,
                 clip: float = COMPONENT_CLIP, timeout_sec: float = STEP_TIMEOUT_SEC):
        super().__init__(env)
        if mode not in MODES:
            raise LibraryError(f"mode {mode!r}, expected one of {MODES}")
        if not components:
            raise LibraryError("no components")
        if mode == "pbrs":
            readers = [c.name for c in components if reads_name(c.code, "action")]
            if readers:
                raise LibraryError(f"pbrs needs state-only components; {readers} read `action`")
        self.components = list(components)
        self.names = [c.name for c in self.components]
        self._fns = [c.fn for c in self.components]
        self.weights = _check_weights(np.asarray(weights, dtype=float).reshape(-1), self.names)
        if self.weights.shape[0] != len(self.components):
            raise LibraryError(f"{self.weights.shape[0]} weights for {len(self.components)} components")
        self.mode = mode
        self.gamma = float(gamma)
        if self.mode == "pbrs" and not 0.0 < self.gamma <= 1.0:
            raise LibraryError(f"gamma={self.gamma} outside (0, 1]")
        self.clip = float(clip)
        self.timeout_sec = float(timeout_sec)
        k = len(self.components)
        self._prev_phi: np.ndarray | None = None
        # Audit counters; they survive reset() because one wrapper lives for
        # the whole training run.
        self.steps_taken = 0
        self.episodes = 0
        self.phi_sum = np.zeros(k)
        self.phi_sq_sum = np.zeros(k)
        self.phi_count = np.zeros(k)
        self.phi_fail = np.zeros(k)
        self.shaping_sum = np.zeros(k)       # sum of w_k * F_k
        self.shaping_abs_sum = np.zeros(k)
        self.base_reward_sum = 0.0

    def _phi(self, obs, action, info) -> np.ndarray:
        phi = evaluate_components(self._fns, obs, action, info,
                                  timeout_sec=self.timeout_sec, clip=self.clip)
        ok = np.isfinite(phi)
        self.phi_fail += ~ok
        self.phi_count += ok
        self.phi_sum += np.where(ok, phi, 0.0)
        self.phi_sq_sum += np.where(ok, phi * phi, 0.0)
        return phi

    def _potential(self, obs, info) -> np.ndarray:
        """Phi(s) for PBRS: a component that fails at s counts as Phi = 0.

        Mapping failures to the same constant as Phi(terminal) keeps the shaping
        a potential difference (gamma * Phi(s') - Phi(s) telescopes), so policy
        invariance survives an intermittently failing component.
        """
        zero_action = np.zeros(self.action_space.shape, dtype=np.float32)
        phi = self._phi(obs, zero_action, info)
        return np.where(np.isfinite(phi), phi, 0.0)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_phi = self._potential(obs, info) if self.mode == "pbrs" else None
        self.episodes += 1
        return obs, info

    def resync(self, obs, info=None) -> None:
        """Recompute Phi of the current state, e.g. after a checkpoint restore.

        train_xqc.py resets every env before restoring the simulator state, so
        the stored Phi(s) would otherwise belong to a discarded reset state.
        ``info`` defaults to the x_position read from the simulator, the only
        info key Walker2d/HalfCheetah report at reset.
        """
        if self.mode != "pbrs":
            return
        if info is None:
            info = {}
            try:
                info["x_position"] = float(self.env.unwrapped.data.qpos[0])
            except Exception:  # pylint: disable=broad-except
                pass
        self._prev_phi = self._potential(obs, info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if self.mode == "pbrs":
            phi = self._phi(obs, action, info)
            phi_next = np.where(np.isfinite(phi), phi, 0.0)
            prev = self._prev_phi if self._prev_phi is not None else np.zeros_like(phi_next)
            # Phi(terminal) = 0: falling ends the episode, so a potential that
            # pays for being upright cannot turn into a survival bonus.
            f = self.gamma * (np.zeros_like(phi_next) if terminated else phi_next) - prev
            self._prev_phi = phi_next
        else:
            phi = self._phi(obs, action, info)
            f = np.where(np.isfinite(phi), phi, 0.0)
        contrib = self.weights * f
        shaping = float(contrib.sum())
        self.shaping_sum += contrib
        self.shaping_abs_sum += np.abs(contrib)
        self.base_reward_sum += float(reward)
        self.steps_taken += 1
        return obs, float(reward) + shaping, terminated, truncated, info

    def audit(self) -> dict:
        n = np.maximum(self.phi_count, 1)
        mean = self.phi_sum / n
        var = np.maximum(self.phi_sq_sum / n - mean * mean, 0.0)
        steps = max(self.steps_taken, 1)
        return {
            "wrapper": "MultiAuxRewardWrapper",
            "mode": self.mode,
            "gamma": self.gamma,
            "steps_taken": self.steps_taken,
            "episodes": self.episodes,
            "base_reward_per_step": self.base_reward_sum / steps,
            "components": {
                name: {
                    "weight": float(self.weights[i]),
                    "phi_mean": float(mean[i]),
                    "phi_std": float(math.sqrt(var[i])),
                    "phi_fail_rate": float(self.phi_fail[i] / max(self.phi_fail[i] + self.phi_count[i], 1)),
                    "shaping_per_step": float(self.shaping_sum[i] / steps),
                    "abs_shaping_per_step": float(self.shaping_abs_sum[i] / steps),
                }
                for i, name in enumerate(self.names)
            },
        }


def find_aux_wrapper(env):
    """The aux wrapper inside ``env`` (either kind), or None."""
    from xqc.envs.aux_reward_wrapper import AuxRewardWrapper
    e = env
    while e is not None:
        if isinstance(e, (MultiAuxRewardWrapper, AuxRewardWrapper)):
            return e
        e = getattr(e, "env", None)
    return None


def assert_unshaped(parallel_env) -> None:
    """Raise if any env of an evaluation ParallelEnv carries aux shaping."""
    for i, env in enumerate(parallel_env.envs):
        if find_aux_wrapper(env) is not None:
            raise RuntimeError(f"evaluation env {i} is wrapped with aux reward shaping; "
                               "fitness must be measured on the plain reward")


def component_values_over(components: Sequence[Component], obs, action, info) -> np.ndarray:
    """Component values for one (obs, action, info) without shaping (eval probes)."""
    return evaluate_components([c.fn for c in components], obs, action, info)
