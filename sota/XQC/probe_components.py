"""Post-hoc mechanism probe for the multi-aux training screen.

Did shaping with a library change the behaviour its components describe? For
each trained run dir (arms and the unshaped control alike) this rebuilds the
final policy of every inner seed from actor.pkl, rolls each seed out
deterministically (temperature 0) on the UNSHAPED env, and evaluates the
components of EVERY given library on the states visited. Comparing arm and
control on the same component (scripts/multiaux/analyze_screen.py) then shows
whether, say, the arm trained with `leg_alternation` alternates its legs more
than the control does at equal plain return, or not at all.

Writes <run_dir>/probe.json:
  {"schema": "multiaux-probe-v1", "env", "seeds": [inner seed labels],
   "episodes", "reset_seeds", "actor": {path, env_step},
   "returns": [[per episode] per seed], "mean_return_per_seed", "episode_lengths",
   "libraries": {name: {"path", "sha256", "components": {component: [mean per seed]},
                        "fail_rate": {component: [per seed]}}}}
Seed i of the run is the agent XQC labels cfg.seed + i (eval.csv's seed column).
A component's mean is over every post-step state of the seed's E episodes; a
call that raises or returns a non-finite value is a failure, not a 0.

Pairing: episode e of inner seed i resets with seed --reset-seed + 1000 * e + i
in every run, so arm and control seed i start from the same states (common
random numbers). The agent is vmapped over seeds: row i of
agent.sample_actions(obs_batch) is seed i's action, so all seeds step together
through one batched call.

Usage (XQC venv, CPU is enough):
    JAX_PLATFORMS=cpu MUJOCO_GL=disable python probe_components.py RUN_DIR [RUN_DIR ...] \
        --libraries hand=aux_libraries/hand_walker2d.json,velocity=aux_libraries/velocity_walker2d.json
A library given without "name=" is named after its file stem. Run dirs that
already have a probe.json for the same libraries, episodes and actor are
skipped unless --force. Exit code 1 if any run dir failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

SCHEMA = "multiaux-probe-v1"


def parse_libraries(spec: str) -> dict:
    """"a.json,name=b.json" -> {name: path}; names must be unique."""
    out = {}
    for item in (s.strip() for s in spec.split(",")):
        if not item:
            continue
        name, sep, path = item.partition("=")
        if not sep:
            path, name = item, Path(item).stem
        name, path = name.strip(), path.strip()
        if not name or name in out:
            raise SystemExit(f"--libraries: empty or duplicate library name {name!r}")
        if not os.path.isfile(path):
            raise SystemExit(f"--libraries: {path} does not exist")
        out[name] = os.path.abspath(path)
    if not out:
        raise SystemExit("--libraries: no library given")
    return out


def _sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_libraries(paths: dict) -> dict:
    """{name: (path, sha256, [Component])}. Action-reading components are allowed:
    probing reads the action actually taken, it shapes nothing."""
    from xqc.envs.multi_aux import load_library
    return {name: (path, _sha256(path), load_library(path, state_only=False)[1])
            for name, path in paths.items()}


def load_final_agent(run_dir: Path, env_name: str):
    """The run's final policy: actor.pkl, never an older periodic checkpoint.

    capture_xqc_rollout.build_agent_from_run_dir prefers a checkpoint when one
    exists; a screen run with final_checkpoint=false may still hold its last
    periodic one (e.g. step 250k of 300k), so actor.pkl is loaded over it.
    """
    from capture_xqc_rollout import build_agent_from_run_dir

    actor_path = run_dir / "actor.pkl"
    if not actor_path.is_file():
        raise FileNotFoundError(f"{actor_path} missing: the run has not finished (save_actor=true writes it)")
    agent, num_seeds = build_agent_from_run_dir(run_dir, env_name)
    with open(actor_path, "rb") as fh:
        actor = pickle.load(fh)
    agent.actor = agent.actor.replace(params=actor["params"], batch_stats=actor["batch_stats"])
    return agent, num_seeds, {"path": str(actor_path), "env_step": actor.get("env_step")}


def probe_rollouts(agent, num_seeds: int, env_name: str, libraries: dict, episodes: int,
                   reset_seed: int, max_steps: int | None = None) -> dict:
    """Roll out every seed for ``episodes`` episodes; component means per seed."""
    from xqc.envs.envs import make_env
    from xqc.envs.multi_aux import component_values_over

    envs = [make_env(env_name, seed=reset_seed, aux_reward=False) for _ in range(num_seeds)]
    names = list(libraries)
    comps = {n: libraries[n][2] for n in names}
    sums = {n: np.zeros((num_seeds, len(comps[n]))) for n in names}
    oks = {n: np.zeros((num_seeds, len(comps[n]))) for n in names}
    calls = np.zeros(num_seeds)
    returns = np.zeros((num_seeds, episodes))
    lengths = np.zeros((num_seeds, episodes), dtype=int)
    seeds_used = []
    for ep in range(episodes):
        obs = []
        for s, env in enumerate(envs):
            seed = reset_seed + 1000 * ep + s
            seeds_used.append(seed)
            obs.append(env.reset(seed=seed)[0])
        obs = np.stack(obs).astype(np.float32)
        done = np.zeros(num_seeds, dtype=bool)
        while not done.all():
            actions = np.asarray(agent.sample_actions(obs, temperature=0.0))
            for s, env in enumerate(envs):
                if done[s]:
                    continue
                o, r, term, trunc, info = env.step(actions[s])
                obs[s] = o
                returns[s, ep] += float(r)
                lengths[s, ep] += 1
                calls[s] += 1
                for n in names:
                    vals = component_values_over(comps[n], o, actions[s], info)
                    ok = np.isfinite(vals)
                    sums[n][s] += np.where(ok, vals, 0.0)
                    oks[n][s] += ok
                done[s] = bool(term or trunc) or (max_steps is not None and lengths[s, ep] >= max_steps)
    for env in envs:
        env.close()

    out = {}
    for n in names:
        mean = sums[n] / np.maximum(oks[n], 1)
        mean = np.where(oks[n] > 0, mean, np.nan)
        fail = 1.0 - oks[n] / np.maximum(calls, 1)[:, None]
        cnames = [c.name for c in comps[n]]
        out[n] = {
            "path": libraries[n][0], "sha256": libraries[n][1],
            "components": {c: [None if not np.isfinite(v) else float(v) for v in mean[:, k]]
                           for k, c in enumerate(cnames)},
            "fail_rate": {c: [float(v) for v in fail[:, k]] for k, c in enumerate(cnames)},
        }
    return {"returns": returns.tolist(), "mean_return_per_seed": returns.mean(axis=1).tolist(),
            "episode_lengths": lengths.tolist(), "reset_seeds": seeds_used, "libraries": out}


def _up_to_date(path: Path, libraries: dict, episodes: int, reset_seed: int, max_steps, actor) -> bool:
    try:
        with open(path, encoding="utf-8") as fh:
            old = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False
    have = {n: v.get("sha256") for n, v in old.get("libraries", {}).items()}
    want = {n: lib[1] for n, lib in libraries.items()}
    return (old.get("schema") == SCHEMA and have == want and old.get("episodes") == episodes
            and old.get("reset_seed") == reset_seed and old.get("max_steps") == max_steps
            and old.get("actor", {}).get("env_step") == actor.get("env_step"))


def probe_run(run_dir: Path, libraries: dict, episodes: int, reset_seed: int, env_name: str | None,
              max_steps: int | None, force: bool, out_name: str) -> str:
    cfg_path = run_dir / "config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"{cfg_path} missing")
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    trained_on = (cfg.get("env") or {}).get("name")
    env_name = env_name or trained_on
    if not env_name:
        raise ValueError(f"{cfg_path} names no env; pass --env")
    out_path = run_dir / out_name
    actor_meta = {}
    if (run_dir / "actor.pkl").is_file():
        with open(run_dir / "actor.pkl", "rb") as fh:
            actor_meta = {"env_step": pickle.load(fh).get("env_step")}
    if not force and _up_to_date(out_path, libraries, episodes, reset_seed, max_steps, actor_meta):
        return "up to date"
    start = time.time()
    agent, num_seeds, actor = load_final_agent(run_dir, env_name)
    result = probe_rollouts(agent, num_seeds, env_name, libraries, episodes, reset_seed, max_steps)
    first = int(cfg.get("seed", 0))
    record = {"schema": SCHEMA, "run_dir": str(run_dir), "env": env_name,
              "seeds": list(range(first, first + num_seeds)), "episodes": episodes,
              "reset_seed": reset_seed, "max_steps": max_steps, "actor": actor,
              "wall_time_s": round(time.time() - start, 1), **result}
    with open(str(out_path) + ".tmp", "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=2)
    os.replace(str(out_path) + ".tmp", out_path)
    means = np.round(result["mean_return_per_seed"], 1).tolist()
    return f"wrote {out_path.name} ({num_seeds} seeds x {episodes} episodes, returns {means})"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run_dirs", nargs="+")
    p.add_argument("--libraries", required=True, help="comma-separated [name=]path list")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--reset-seed", type=int, default=20_000,
                   help="base reset seed (differs from training's and eval's seeds)")
    p.add_argument("--env", default=None, help="default: the env the run trained on")
    p.add_argument("--max-steps", type=int, default=None,
                   help="cut episodes at this many steps (tests; default: the env's own limit)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--out-name", default="probe.json")
    args = p.parse_args(argv)
    if args.episodes < 1:
        p.error("--episodes must be >= 1")

    libraries = load_libraries(parse_libraries(args.libraries))
    print(f"[probe] libraries: " + ", ".join(f"{n} ({len(v[2])} components)" for n, v in libraries.items()),
          flush=True)
    failed = []
    for raw in args.run_dirs:
        run_dir = Path(raw).resolve()
        try:
            status = probe_run(run_dir, libraries, args.episodes, args.reset_seed, args.env,
                               args.max_steps, args.force, args.out_name)
            print(f"[probe] {run_dir}: {status}", flush=True)
        except Exception as exc:  # pylint: disable=broad-except
            failed.append(str(run_dir))
            print(f"[probe] {run_dir}: FAILED {type(exc).__name__}: {exc}", flush=True)
    if failed:
        print(f"[probe] {len(failed)} run dir(s) failed: {' '.join(failed)}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
