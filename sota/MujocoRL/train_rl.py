import os
import sys
import json
import argparse
import importlib
import gymnasium as gym
import numpy as np
import time
import hashlib
import re
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise
from stable_baselines3.common.utils import set_random_seed
from stable_baselines3.common.callbacks import BaseCallback
from eval import (evaluate_model, evaluation_protocol, make_env, validate_reward_spec,
                  DEFAULT_ENV_ID)

# Failure kinds written to the stats JSON. The uncertain-QD driver uses them
# to tell failures caused by the candidate (no retry; the gene is ineligible)
# from failures caused by the platform (retried with the same seeds). See
# src/uqd/stats.py. The legacy pipeline ignores them and reads the CSV.
CANDIDATE_FAILURE_KINDS = ("gene_build_error", "nonfinite_training", "unclassified_runtime_error")
INFRA_FAILURE_KINDS = ("fitness_spec_mismatch", "resource_error")



class _ProgressPrinter(BaseCallback):
    """Print a timestamped progress line every ``every`` environment steps."""

    def __init__(self, every, total):
        super().__init__()
        self.every, self.total = every, total
        self.t0 = time.time()

    def _on_step(self):
        if self.num_timesteps % self.every == 0:
            elapsed = time.time() - self.t0
            print(f"[progress] {time.strftime('%Y-%m-%d %H:%M:%S')} step {self.num_timesteps}/{self.total} "
                  f"elapsed {elapsed:.0f}s {self.num_timesteps / max(elapsed, 1e-9):.1f} steps/s", flush=True)
        return True

def classify_exception(exc):
    """Best-effort split of training/evaluation exceptions by cause."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if isinstance(exc, (MemoryError, OSError)) or "out of memory" in text or "cuda error" in text:
        return "resource_error"
    if re.search(r"\b(nan|inf|infinity|non-?finite)\b", text):
        return "nonfinite_training"
    return "unclassified_runtime_error"


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_failure_results(gene_id, start_time, message, stats_dir=None, seed=0,
                          failure_kind="unclassified_runtime_error", timesteps=None):
    """Record invalid fitness for generated models that cannot be evaluated."""
    train_time = time.time() - start_time
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{gene_id}_seed{seed}_results.csv"), "w") as f:
        f.write(
            "mean_reward,std_reward,train_time,param_count,mean_distance,mean_control_cost,foot_contact_0,foot_contact_1,mean_return_forward,mean_return_healthy,mean_return_ctrl\n"
        )
        f.write(f"-999999.0,0.0,{train_time},999999999,0.0,0.0,0.0,0.0,0.0,0.0,0.0")

    if stats_dir:
        os.makedirs(stats_dir, exist_ok=True)
        stats_path = os.path.join(stats_dir, f"{gene_id}_seed{seed}_stats.json")
        with open(stats_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "gene_id": gene_id,
                    "seed": seed,
                    "status": "failed",
                    "failure_kind": failure_kind,
                    "failure_class": ("infra_failure" if failure_kind in INFRA_FAILURE_KINDS
                                      else "candidate_failure"),
                    "timesteps": timesteps,
                    "error": message,
                    "train_time_sec": train_time,
                    "mean_reward": -999999.0,
                    "std_reward": 0.0,
                    "param_count": 999999999,
                },
                f,
                indent=2,
            )

    print(f"ERROR evaluating generated model: {message}")
    print(f"Mean reward: -999999.0, Std: 0.0, Time: {train_time:.1f}s")
    print("Job Done")


def main(
    gene_id,
    env_id=DEFAULT_ENV_ID,
    timesteps=500000,
    eval_episodes=None,
    eval_max_steps=None,
    model_dir="sota/MujocoRL/trained_models",
    stats_dir="sota/MujocoRL/stats",
    seed=0,
    eval_seed=None,
    eval_device=None,
):
    start_time = time.time()
    # Evaluation reset seeds are eval_seed + 0..N-1. Defaulting to the training
    # seed reproduces the original protocol exactly.
    if eval_seed is None:
        eval_seed = seed

    try:
        module = importlib.import_module(f"models.network_{gene_id}")
        policy_kwargs = module.get_policy_kwargs()
        td3_kwargs = module.get_td3_kwargs()
    except Exception as e:
        write_failure_results(gene_id, start_time, repr(e), stats_dir, seed=seed,
                              failure_kind="gene_build_error", timesteps=timesteps)
        return

    # Extract the policy class and remove it from policy_kwargs
    # so it doesn't get passed twice to TD3
    policy_class = policy_kwargs.pop("policy_class", "MlpPolicy")

    print(f"Environment: {env_id}")
    env = make_env(env_id)

    # The fitness function is the episode return, so a mis-specified reward
    # silently invalidates every gene. Fail loudly instead.
    problems = validate_reward_spec(env)
    if problems:
        env.close()
        write_failure_results(
            gene_id, start_time,
            "fitness spec mismatch: " + "; ".join(problems), stats_dir, seed=seed,
            failure_kind="fitness_spec_mismatch", timesteps=timesteps)
        return

    # Seed Python's random module, NumPy, and torch (weight init happens when
    # TD3(...) is constructed below, so this must run first), plus the env's
    # own RNGs so the first reset and action-space sampling are reproducible.
    set_random_seed(seed)
    env.reset(seed=seed)
    env.action_space.seed(seed)

    # Generated by Claude
    try:
        # Gaussian exploration noise N(0, sigma_a) added to the deterministic
        # actor's actions while collecting experience (TD3, Alg. 2 line 7).
        exploration_noise = float(td3_kwargs.pop("exploration_noise", 0.1))
        if exploration_noise > 0 and "action_noise" not in td3_kwargs:
            n_actions = env.action_space.shape[-1]
            td3_kwargs["action_noise"] = NormalActionNoise(
                mean=np.zeros(n_actions), sigma=exploration_noise * np.ones(n_actions))

        # For small smoke-test runs, make sure some gradient updates happen;
        # otherwise every step is spent in the random-action warm-up phase.
        if td3_kwargs.get("learning_starts", 100) >= timesteps:
            td3_kwargs["learning_starts"] = max(timesteps // 2, 1)

        model = TD3(
            policy=policy_class,
            env=env,
            policy_kwargs=policy_kwargs,  # remaining kwargs like net_arch
            seed=seed,
            **td3_kwargs
        )
    except Exception as e:
        # If the LLM-generated architecture is broken, write error results and exit
        write_failure_results(gene_id, start_time, repr(e), stats_dir, seed=seed,
                              failure_kind="gene_build_error", timesteps=timesteps)
        env.close()
        return

    # Generated by Claude
    # Count only the actor: it is the controller that gets deployed and that the
    # paper reports sizes for. model.policy also holds the twin critics and all
    # target networks, which would inflate the count several-fold.
    param_count = sum(p.numel() for p in model.actor.parameters())

    # Opt-in timing printout (LLMGE_TRAIN_PROGRESS_EVERY=<steps>): wall-clock time, steps
    # done and steps/s every N steps, so a slow job can be told apart from a stuck one.
    progress_every = int(os.getenv("LLMGE_TRAIN_PROGRESS_EVERY", "0") or 0)
    callback = _ProgressPrinter(progress_every, timesteps) if progress_every > 0 else None
    if callback is not None:
        print(f"[progress] {time.strftime('%Y-%m-%d %H:%M:%S')} start: device={model.device} "
              f"timesteps={timesteps} setup_sec={time.time() - start_time:.1f}", flush=True)

    try:
        model.learn(total_timesteps=timesteps, callback=callback)
        train_wall_sec = time.time() - start_time
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, f"{gene_id}_seed{seed}.zip")
        model.save(model_path)
        checkpoint_sha256 = file_sha256(model_path)

        # The uncertain-QD driver evaluates on a fixed device (CPU) so these
        # episodes and later re-evaluations share one protocol. Unset, the
        # policy stays on its training device as before.
        if eval_device is not None:
            model.policy.to(eval_device)
        policy_device = eval_device if eval_device is not None else str(model.policy.device)

        # Evaluate using eval.py
        if eval_episodes is None:
            num_eval_episodes = 1 if timesteps <= 10000 else 10
        else:
            num_eval_episodes = eval_episodes
        if eval_max_steps is None:
            max_eval_steps = 200 if timesteps <= 10000 else 1000
        else:
            max_eval_steps = eval_max_steps

        eval_start = time.time()
        mean_reward, std_reward, rewards, metrics = evaluate_model(
            model, env, num_episodes=num_eval_episodes, max_steps=max_eval_steps, seed=eval_seed
        )
        eval_wall_sec = time.time() - eval_start
    except Exception as e:
        write_failure_results(gene_id, start_time, repr(e), stats_dir, seed=seed,
                              failure_kind=classify_exception(e), timesteps=timesteps)
        env.close()
        return
    train_time = time.time() - start_time

    # MAP-Elites behaviour descriptors: the proportion of steps each foot spent
    # on the ground (Nilsson & Cully, GECCO '21). See src/cfg/constants_Mujoco.py.
    foot_contact_0 = float(metrics.get("foot_contact_0", 0.0))
    foot_contact_1 = float(metrics.get("foot_contact_1", 0.0))
    # Reported for analysis; no longer used as descriptors.
    mean_distance = float(metrics.get("mean_distance", 0.0))
    mean_control_cost = float(metrics.get("mean_control_cost", 0.0))
    # Fitness decomposition: F = forward + healthy + ctrl (ctrl is negative).
    mean_return_forward = float(metrics.get("mean_return_forward", 0.0))
    mean_return_healthy = float(metrics.get("mean_return_healthy", 0.0))
    mean_return_ctrl = float(metrics.get("mean_return_ctrl", 0.0))

    # Save results under the SOTA_ROOT/results directory (where run_improved.py expects them)
    script_dir = os.path.dirname(os.path.abspath(__file__))
    results_dir = os.path.join(script_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    with open(os.path.join(results_dir, f"{gene_id}_seed{seed}_results.csv"), "w") as f:
        f.write(
            "mean_reward,std_reward,train_time,param_count,mean_distance,mean_control_cost,foot_contact_0,foot_contact_1,mean_return_forward,mean_return_healthy,mean_return_ctrl\n"
        )
        f.write(
            f"{mean_reward},{std_reward},{train_time},{param_count},"
            f"{mean_distance},{mean_control_cost},"
            f"{foot_contact_0},{foot_contact_1},"
            f"{mean_return_forward},{mean_return_healthy},{mean_return_ctrl}"
        )

    os.makedirs(stats_dir, exist_ok=True)
    stats_path = os.path.join(stats_dir, f"{gene_id}_seed{seed}_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "gene_id": gene_id,
                "seed": seed,
                "env_id": env_id,
                "algorithm": "TD3",
                "timesteps": timesteps,
                "num_eval_episodes": num_eval_episodes,
                "max_eval_steps": max_eval_steps,
                "train_time_sec": train_time,
                "mean_reward": mean_reward,
                "std_reward": std_reward,
                "param_count": param_count,
                "mean_distance": mean_distance,
                "mean_control_cost": mean_control_cost,
                "foot_contact_0": foot_contact_0,
                "foot_contact_1": foot_contact_1,
                "foot_geom_names": metrics.get("foot_geom_names", []),
                "mean_return_forward": mean_return_forward,
                "mean_return_healthy": mean_return_healthy,
                "mean_return_ctrl": mean_return_ctrl,
                "reward_decomposition_error": metrics.get("reward_decomposition_error", 0.0),
                "score_band": metrics.get("score_band", ""),
                "model_path": model_path,
                "rewards": rewards,
                "distances": metrics.get("distances", []),
                "control_costs": metrics.get("control_costs", []),
                "foot_contacts_0": metrics.get("foot_contacts_0", []),
                "foot_contacts_1": metrics.get("foot_contacts_1", []),
                # Per-sample bookkeeping for the uncertain-QD driver.
                "status": "ok",
                "eval_seed": eval_seed,
                "eval_seeds": metrics.get("eval_seeds", []),
                "episode_lengths": metrics.get("episode_lengths", []),
                "eval_env_steps": metrics.get("eval_env_steps"),
                "episodes": metrics.get("episodes", []),
                "train_wall_sec": train_wall_sec,
                "eval_wall_sec": eval_wall_sec,
                "checkpoint_sha256": checkpoint_sha256,
                "protocol": evaluation_protocol(env_id, max_eval_steps, policy_device),
            },
            f,
            indent=2,
        )

    print(
        "Mean reward: "
        f"{mean_reward}, Std: {std_reward}, Params: {param_count}, "
        f"Distance: {mean_distance}, CtrlCost: {mean_control_cost}, "
        f"FootContact: ({foot_contact_0:.3f}, {foot_contact_1:.3f}), "
        f"Time: {train_time:.1f}s"
    )
    print(
        f"Fitness F = forward {mean_return_forward:.2f}"
        f" + alive {mean_return_healthy:.2f}"
        f" + ctrl {mean_return_ctrl:.4f}"
        f"  [{metrics.get('score_band', '')}]"
    )
    print(f"Saved model: {model_path}")
    print(f"Saved stats: {stats_path}")
    print("Job Done")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train RL agent with evolved network")
    parser.add_argument("-network", type=str, required=True,
                        help='Module path like "models.network_XXXX"')
    parser.add_argument("-env", type=str, default=DEFAULT_ENV_ID,
                        help="Gymnasium environment id (e.g. Walker2d-v5)")
    parser.add_argument("-timesteps", type=int, default=500000,
                        help="Total training timesteps")
    parser.add_argument("-eval_episodes", type=int, default=None,
                        help="Optional number of evaluation episodes")
    parser.add_argument("-eval_max_steps", type=int, default=None,
                        help="Optional max steps per evaluation episode")
    parser.add_argument("-model_dir", type=str, default="sota/MujocoRL/trained_models",
                        help="Directory to save trained model zip")
    parser.add_argument("-stats_dir", type=str, default="sota/MujocoRL/stats",
                        help="Directory to save evaluation stats json")
    parser.add_argument("-seed", type=int, default=0,
                        help="Random seed for training and evaluation")
    parser.add_argument("-eval_seed", type=int, default=None,
                        help="Base reset seed for evaluation episodes (default: -seed)")
    parser.add_argument("-eval_device", type=str, default=None,
                        help="Move the policy to this device before evaluating (default: training device)")
    args = parser.parse_args()

    # Extract gene_id from module path: "models.network_XXXX" -> "XXXX"
    gene_id = args.network.replace("models.network_", "")

    main(
        gene_id,
        env_id=args.env,
        timesteps=args.timesteps,
        eval_episodes=args.eval_episodes,
        eval_max_steps=args.eval_max_steps,
        model_dir=args.model_dir,
        stats_dir=args.stats_dir,
        seed=args.seed,
        eval_seed=args.eval_seed,
        eval_device=args.eval_device,
    )
