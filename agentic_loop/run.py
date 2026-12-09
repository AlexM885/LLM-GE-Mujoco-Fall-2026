"""Run the agentic multi-island MuJoCo neural-network evolution loop."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import datetime
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import yaml

from agentic_loop.config import AgenticConfig, load_config, to_plain_data
from agentic_loop.evaluate import evaluate_gene
from agentic_loop.local_client import LocalLLMClient, ServerUnavailable
from agentic_loop.validate import ValidationResult, env_dims, extract_gene_code, validate_gene


class BudgetError(RuntimeError):
    """Raised when a candidate proposal or repair would exceed an island budget."""


def _read_source(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read configured source {path}: {exc}") from exc


def _nested_tuple(value):
    if isinstance(value, list):
        return tuple(_nested_tuple(item) for item in value)
    return value


def _robot_task_note(env_id: str) -> str:
    lowered = env_id.lower()
    if "walker2d" in lowered:
        return (
            "Walker2d-v5 is a bipedal walking task that terminates early when the torso "
            "height or angle leaves its healthy range, so staying upright matters as much "
            "as forward speed."
        )
    if "halfcheetah" in lowered:
        return (
            "HalfCheetah-v4 is a planar running task with no early termination: the reward "
            "is forward speed minus a torque cost, so forward speed is critical."
        )
    return f"{env_id} is a MuJoCo continuous-control locomotion benchmark."


def _format_candidate_summary(candidate: dict[str, Any]) -> str:
    fitness = candidate.get("fitness") or {}
    reward = fitness.get("mean_reward")
    dist = fitness.get("mean_distance")
    params = fitness.get("param_count")
    fc0 = fitness.get("foot_contact_0")
    fc1 = fitness.get("foot_contact_1")
    reward_str = "untested" if reward is None else f"{reward:.2f}"
    dist_str = "n/a" if dist is None else f"{dist:.2f}"
    params_str = "unknown" if params is None else f"{int(params):,}"
    contact_str = (
        f"foot_contacts=({fc0:.3f}, {fc1:.3f})"
        if fc0 is not None and fc1 is not None
        else "foot_contacts=n/a"
    )
    return (
        f"mean_reward={reward_str}, mean_distance={dist_str}, "
        f"actor_params={params_str}, {contact_str}"
    )


def _load_rules_text(config: AgenticConfig) -> str:
    obs_dim, act_dim = env_dims(config.evaluation.environment)
    task_note = _robot_task_note(config.evaluation.environment)
    if config.genome.algo == "xqc":
        return (
            f"MuJoCo RL (XQC) full-module rules for {config.evaluation.environment}:\n"
            "1. Return ONE complete, self-contained Python module inside a single ```python ... ``` code block with no prose outside it.\n"
            "2. The module MUST include `ALGO = \"xqc\"` at the top level and define BOTH `get_architecture_kwargs()` and `get_xqc_kwargs()`.\n"
            "3. Do NOT write imports (`import`/`from`), classes, training loops, evaluation loops, file I/O, prints, or dunders (`__`).\n"
            "4. All values in both returned dicts must be plain Python literals: ints, floats, True/False, or lists of ints.\n"
            "5. Allowed keys for `get_architecture_kwargs()`:\n"
            "   - `hidden_dims_critic`: list of 1-8 ints, each in [1, 4096]\n"
            "   - `hidden_dims_actor`: list of 1-8 ints, each in [1, 4096] (smaller = fewer actor parameters)\n"
            "   - `n_critics`: must be exactly 2\n"
            "   - `use_batch_norm`, `use_weight_norm`, `use_layer_norm`, `pre_activation_bn`, `normalize_last_layer`, `skip_connections`: True or False\n"
            "6. Allowed keys for `get_xqc_kwargs()`:\n"
            "   - `actor_lr`, `critic_lr`, `temp_lr`: floats in [1e-6, 1e-2]\n"
            "   - `lr_end`: float in [1e-7, 1e-2]\n"
            "   - `tau`: float in [1e-4, 1.0]\n"
            "   - `policy_delay`: int in [1, 10]\n"
            "   - `init_temperature`: float in [1e-4, 10.0]\n"
            "   - `weight_decay`: float in [0.0, 1.0]\n"
            "   - `batch_size`: int in [16, 2048]\n"
            "   - `updates_per_step`: int in [1, 4]\n"
            f"7. {config.evaluation.environment} has {obs_dim}-D observations and {act_dim}-D actions. {task_note}\n"
            "8. Do not leave ellipses (`...`), placeholders, or TODOs."
        )
    return (
        f"MuJoCo RL (SB3 TD3) full-module rules for {config.evaluation.environment}:\n"
        "1. Return ONE complete, self-contained Python module inside a single ```python ... ``` code block with no prose outside it.\n"
        "2. The module MUST include `import torch.nn as nn` and `from stable_baselines3.td3.policies import TD3Policy`, define `class GenePolicy(TD3Policy)` passing `*args, **kwargs` to `super().__init__(...)`, and define BOTH `get_policy_kwargs()` (returning `{\"policy_class\": GenePolicy}`) and `get_td3_kwargs()`.\n"
        "3. Do NOT override `forward()`, `_predict()`, `make_actor()`, or `make_critic()`, and do not assign `self.actor`/`self.critic`/`self.actor_target`/`self.critic_target` directly.\n"
        "4. Define top-level `HIDDEN_PI`, `HIDDEN_QF`, `ACTIVATION`, and `N_CRITICS` cleanly; keep `get_td3_kwargs()` to valid SB3 TD3 keyword arguments plus optional `exploration_noise`.\n"
        f"5. {config.evaluation.environment} has {obs_dim}-D observations and {act_dim}-D actions. {task_note}\n"
        "6. Do not leave ellipses (`...`), placeholders, or TODOs."
    )


def _make_proposal_prompt(
    config: AgenticConfig,
    strategy: str,
    rules_text: str,
    operation: str,
    parent_a: dict[str, Any],
    parent_b: dict[str, Any] | None,
    inspirations: list[dict[str, Any]],
) -> str:
    algo_label = "XQC (JAX off-policy actor-critic)" if config.genome.algo == "xqc" else "SB3 TD3 (PyTorch actor-critic)"
    budget_notes = [
        f"Environment: {config.evaluation.environment}",
        f"Learner: {algo_label}",
        "Primary objective: maximize mean_reward / running speed while minimizing actor parameter count (param_count).",
    ]
    if config.genome.max_actor_params:
        budget_notes.append(f"Hard limit: estimated actor param_count MUST be <= {config.genome.max_actor_params:,}.")
    if config.genome.algo == "xqc" and config.genome.max_xqc_relative_cost:
        budget_notes.append(
            f"Hard limit: relative training cost MUST be <= {config.genome.max_xqc_relative_cost:.2f}x seed."
        )

    instruction = (
        config.llm.crossover_instruction
        if operation == "crossover"
        else config.llm.mutation_instruction
    )
    chunks = [
        "\n".join(budget_notes),
        strategy.strip(),
        instruction,
        (
            f"Parent A ({parent_a['candidate_id']} | {_format_candidate_summary(parent_a)}):\n"
            f"```python\n{parent_a['code'].strip()}\n```"
        ),
    ]
    if parent_b:
        chunks.append(
            f"Parent B ({parent_b['candidate_id']} | {_format_candidate_summary(parent_b)}):\n"
            f"```python\n{parent_b['code'].strip()}\n```"
        )
    if config.evolution.memory_enabled and inspirations:
        excerpts = []
        for item in inspirations:
            excerpt = item["code"][:config.migration.max_inspiration_code_characters].strip()
            excerpts.append(
                f"Migrant {item['candidate_id']} from {item['island_id']} "
                f"({_format_candidate_summary(item)}):\n```python\n{excerpt}\n```"
            )
        chunks.append("Migrated elite inspirations:\n" + "\n\n".join(excerpts))

    chunks.append(
        "Compliance rules (return the COMPLETE Python file in ONE ```python ... ``` code block, "
        "preserving all required functions/headers):\n" + rules_text.strip()
    )
    return "\n\n".join(chunks)


def _make_repair_prompt(
    config: AgenticConfig,
    rules_text: str,
    broken_code: str,
    error_message: str,
    stage: str,
    log_tail: str | None = None,
) -> str:
    algo_label = "XQC (JAX)" if config.genome.algo == "xqc" else "SB3 TD3 (PyTorch)"
    snippet = (broken_code or "").strip()[:8000]
    parts = [
        f"Your previous {algo_label} neural-network gene for {config.evaluation.environment} "
        f"FAILED at stage '{stage}' and CANNOT be evaluated as written.",
        f"Error:\n{error_message}",
    ]
    if log_tail:
        parts.append(f"Recent training log tail:\n```\n{log_tail[-1500:]}\n```")
    if snippet:
        parts.append(f"Your broken code:\n```python\n{snippet}\n```")
    if config.genome.algo == "xqc":
        parts.append(
            "Required full-module structure (ALL THREE parts must appear in your output):\n"
            "```python\n"
            'ALGO = "xqc"\n\n'
            "def get_architecture_kwargs():\n"
            "    return dict(...)\n\n"
            "def get_xqc_kwargs():\n"
            "    return dict(...)\n"
            "```"
        )
    parts.append(
        "Fix ONLY what is needed so the COMPLETE module passes all compliance checks, stays parameter-efficient, "
        "and trains cleanly on MuJoCo. Return the COMPLETE fixed Python module inside ONE ```python ... ``` code block "
        "with no prose outside it."
    )
    parts.append("Compliance rules:\n" + rules_text.strip())
    return "\n\n".join(parts)


def _mock_code(
    config: AgenticConfig,
    operation: str,
    parent: dict[str, Any],
    rng: random.Random,
) -> str:
    pool = (
        config.genome.mock_xqc_files
        if config.genome.algo == "xqc"
        else config.genome.mock_td3_files
    )
    if not pool:
        source = parent["code"]
    else:
        source_rel = pool[0] if operation == "crossover" else rng.choice(pool)
        source = _read_source(config.repo_root / source_rel)
    return f"```python\n{source.strip()}\n```"


def _add_llm_cost(total: dict[str, Any], delta: dict[str, Any]) -> None:
    total["tokens"] += int(delta.get("tokens", 0))
    total["prompt_tokens_estimate"] += int(delta.get("prompt_tokens_estimate", 0))
    total["completion_tokens_estimate"] += int(delta.get("completion_tokens_estimate", 0))
    total["server_seconds"] += float(delta.get("server_seconds", 0.0))
    total["token_count_is_estimated"] = total["token_count_is_estimated"] or bool(
        delta.get("token_count_is_estimated", False)
    )
    total["server_seconds_is_estimated"] = total["server_seconds_is_estimated"] or bool(
        delta.get("server_seconds_is_estimated", False)
    )
    if delta.get("server_host"):
        total["server_host"] = delta["server_host"]
    if delta.get("batch_size") is not None:
        total["batch_size"] = delta["batch_size"]


def _empty_llm_cost() -> dict[str, Any]:
    return {
        "tokens": 0,
        "prompt_tokens_estimate": 0,
        "completion_tokens_estimate": 0,
        "token_count_is_estimated": False,
        "server_seconds": 0.0,
        "server_seconds_is_estimated": False,
        "batch_size": None,
        "server_host": None,
    }


def _call_llm(
    config: AgenticConfig,
    client: LocalLLMClient | None,
    island,
    operation: str,
    prompt: str,
    parent_a: dict[str, Any],
    rng: random.Random,
    remaining_tokens: int,
    remaining_server_seconds: float,
    remaining_wall_seconds: float,
    state: dict[str, Any],
    run_directory: Path,
) -> tuple[str, dict[str, Any]]:
    if config.llm.backend == "mock" and client is None:
        code = _mock_code(config, operation, parent_a, rng)
        return code, _empty_llm_cost()

    if client is None:
        raise RuntimeError("local_server backend has no configured LLM client.")
    estimate = math.ceil(len(prompt) / config.llm.chars_per_token_estimate) + config.llm.max_new_tokens
    if estimate > remaining_tokens:
        raise BudgetError(
            f"Estimated prompt and output ({estimate} tokens) exceed the "
            f"{remaining_tokens}-token island allowance."
        )

    last_error = None
    deadline = time.monotonic() + min(remaining_server_seconds, remaining_wall_seconds)
    for recovery in range(config.llm.recovery_attempts):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        try:
            return client.generate(
                prompt,
                island.model,
                island.temperature,
                max_elapsed_seconds=remaining,
            )
        except ServerUnavailable as exc:
            last_error = exc
            _persist_state(run_directory, state)
            if recovery + 1 >= config.llm.recovery_attempts:
                break
            print(
                f"LLM server interrupted; checkpoint saved. Recovery "
                f"{recovery + 1}/{config.llm.recovery_attempts}: {exc}",
                flush=True,
            )
            try:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                client.wait_until_healthy(max_wait_seconds=remaining)
            except ServerUnavailable as wait_error:
                last_error = wait_error
    raise ServerUnavailable(
        f"Local LLM recovery attempts exhausted; checkpoint retained. "
        f"{last_error}. Start server.sh first, then resume the job."
    )


def _repair_static_until_valid(
    *,
    initial_reply: str,
    config: AgenticConfig,
    client: LocalLLMClient | None,
    island,
    parent_a: dict[str, Any],
    rng: random.Random,
    rules_text: str,
    remaining_tokens: int,
    remaining_server_seconds: float,
    remaining_wall_seconds: float,
    state: dict[str, Any],
    run_directory: Path,
    llm_cost: dict[str, Any],
    repair_history: list[dict[str, Any]],
) -> ValidationResult:
    """Iteratively repair static/compliance errors instead of discarding the gene."""
    reply = initial_reply
    max_repairs = config.llm.max_static_repairs

    for attempt in range(max_repairs + 1):
        extracted = extract_gene_code(reply, config.repo_root)
        validation = validate_gene(extracted, config)
        if validation.ok:
            if attempt > 0:
                print(
                    f"\t☑ Static compliance repaired after {attempt} repair turn(s) "
                    f"(est_params={validation.estimated_actor_params})",
                    flush=True,
                )
            return validation

        repair_history.append({
            "phase": "static",
            "attempt": attempt,
            "stage": validation.stage,
            "error": validation.error,
        })
        if attempt >= max_repairs:
            return validation

        rem_tokens = remaining_tokens - llm_cost["tokens"]
        rem_server = remaining_server_seconds - llm_cost["server_seconds"]
        if rem_tokens < 1 or rem_server <= 0:
            return validation

        print(
            f"\t↻ Agentic static repair {attempt + 1}/{max_repairs} "
            f"[{validation.stage}]: {validation.error}",
            flush=True,
        )
        repair_prompt = _make_repair_prompt(
            config,
            rules_text=rules_text,
            broken_code=extracted if extracted != "ERROR" else reply,
            error_message=validation.error or "Validation failed.",
            stage=validation.stage or "validation",
        )
        reply, step_cost = _call_llm(
            config,
            client,
            island=island,
            operation="repair",
            prompt=repair_prompt,
            parent_a=parent_a,
            rng=rng,
            remaining_tokens=rem_tokens,
            remaining_server_seconds=rem_server,
            remaining_wall_seconds=remaining_wall_seconds,
            state=state,
            run_directory=run_directory,
        )
        _add_llm_cost(llm_cost, step_cost)

    return ValidationResult(ok=False, code="", error="Exhausted static repairs.", stage="repair")


def _primary_score(candidate: dict[str, Any], config: AgenticConfig) -> float | None:
    fitness = candidate.get("fitness") or {}
    val = fitness.get(config.objectives.primary_fitness)
    if val is None:
        val = fitness.get("mean_reward")
    return None if val is None else float(val)


def _param_cost(candidate: dict[str, Any]) -> float:
    fitness = candidate.get("fitness") or {}
    params = fitness.get("param_count")
    if params is None:
        return float("inf")
    return float(params)


def _pareto_fronts(
    candidates: list[dict[str, Any]],
    island: dict[str, Any],
    config: AgenticConfig,
) -> list[list[dict[str, Any]]]:
    """Rank valid candidates into non-dominated Pareto fronts (max reward, min param_count)."""
    del island  # Signature preserved for compatibility
    remaining = [
        item for item in candidates
        if _primary_score(item, config) is not None
    ]
    if not config.objectives.minimize_param_count:
        ranked = sorted(
            remaining,
            key=lambda item: -(_primary_score(item, config) or float("-inf")),
        )
        return [ranked] if ranked else []

    fronts = []
    while remaining:
        front = []
        for candidate in remaining:
            c_score = _primary_score(candidate, config)
            c_params = _param_cost(candidate)
            is_dominated = any(
                other is not candidate
                and (_primary_score(other, config) or float("-inf")) >= c_score
                and _param_cost(other) <= c_params
                and (
                    (_primary_score(other, config) or float("-inf")) > c_score
                    or _param_cost(other) < c_params
                )
                for other in remaining
            )
            if not is_dominated:
                front.append(candidate)
        if not front:
            break
        fronts.append(sorted(
            front,
            key=lambda item: (
                -(_primary_score(item, config) or float("-inf")),
                _param_cost(item),
            ),
        ))
        front_ids = {item["candidate_id"] for item in front}
        remaining = [item for item in remaining if item["candidate_id"] not in front_ids]
    return fronts


def _select_population(
    candidates: list[dict[str, Any]],
    island: dict[str, Any],
    config: AgenticConfig,
) -> list[dict[str, Any]]:
    valid = [item for item in candidates if _primary_score(item, config) is not None]
    if not valid:
        return []
    fronts = _pareto_fronts(valid, island, config)
    elite_count = max(
        1,
        math.ceil(island["population_size"] * config.evolution.elite_fraction),
    )
    elites = []
    for front in fronts:
        elites.extend(front)
        if len(elites) >= elite_count:
            break
    ranked = sorted(
        valid,
        key=lambda item: (
            -(_primary_score(item, config) or float("-inf")),
            _param_cost(item),
        ),
    )
    for item in ranked:
        if item not in elites:
            elites.append(item)
        if len(elites) >= island["population_size"]:
            break
    return elites[:island["population_size"]]


def _migration_candidates(
    population: list[dict[str, Any]],
    island: dict[str, Any],
    config: AgenticConfig,
) -> list[dict[str, Any]]:
    fronts = _pareto_fronts(population, island, config)
    if not fronts:
        return []
    front_index = 1 if config.migration.selection_rule == "pareto_front_2" else 0
    selected_front = fronts[min(front_index, len(fronts) - 1)]
    return selected_front[:config.migration.number_migrating]


def _git_commit(repo_root: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"Could not read the repository commit hash: {exc}") from exc
    return result.stdout.strip()


def _atomic_json(path: Path, data: dict[str, Any]) -> None:
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf-8")
    temp_path.replace(path)


def _run_directory(config: AgenticConfig) -> Path:
    if config.paths.resume_directory:
        resume_path = Path(config.paths.resume_directory)
        return resume_path if resume_path.is_absolute() else (config.repo_root / resume_path).resolve()
    if config.paths.run_directory:
        run_path = Path(config.paths.run_directory)
        return run_path if run_path.is_absolute() else (config.repo_root / run_path).resolve()
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        run_id = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    elif os.environ.get("SLURM_JOB_ID"):
        run_id = os.environ["SLURM_JOB_ID"]
    else:
        run_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return config.results_directory / config.condition / run_id


def _checkpoint_state(
    config: AgenticConfig,
    run_directory: Path,
    commit: str,
    resume: bool,
) -> dict[str, Any]:
    resolved_config = to_plain_data(config)
    resolved_config["condition"] = config.condition
    config_snapshot = run_directory / "resolved_config.yaml"
    commit_file = run_directory / "git_commit.txt"
    checkpoint_path = run_directory / "checkpoint.json"
    if resume and checkpoint_path.exists():
        existing_config = yaml.safe_load(config_snapshot.read_text(encoding="utf-8"))
        # Server host and resume_directory can legitimately change across chained Slurm jobs
        norm_old = json.loads(json.dumps(existing_config))
        norm_new = json.loads(json.dumps(resolved_config))
        for cfg_dict in (norm_old, norm_new):
            cfg_dict.get("llm", {}).pop("server_host", None)
            cfg_dict.get("paths", {}).pop("resume_directory", None)
        if norm_old != norm_new:
            raise RuntimeError(
                f"Resolved config changed since checkpoint {checkpoint_path}; "
                "use a fresh Slurm job or restore the original config."
            )
        old_commit = commit_file.read_text(encoding="utf-8").strip()
        if old_commit != commit:
            raise RuntimeError("Git commit changed since checkpoint; refusing unsafe resume.")
        return json.loads(checkpoint_path.read_text(encoding="utf-8"))

    run_directory.mkdir(parents=True, exist_ok=True)
    config_snapshot.write_text(yaml.safe_dump(resolved_config, sort_keys=False), encoding="utf-8")
    commit_file.write_text(commit + "\n", encoding="utf-8")
    island_usage = {
        item.id: {
            "tokens": 0,
            "eval_steps": 0,
            "server_seconds": 0.0,
            "wall_clock_seconds": 0.0,
            "static_repairs_succeeded": 0,
            "runtime_repairs_succeeded": 0,
            "status": "running",
        }
        for item in config.active_islands
    }
    return {
        "generation": 0,
        "island_index": 0,
        "candidate_number": 0,
        "populations": {item.id: [] for item in config.active_islands},
        "inspirations": {item.id: [] for item in config.active_islands},
        "island_usage": island_usage,
        "log": {
            "condition": config.condition,
            "algo": config.genome.algo,
            "environment": config.evaluation.environment,
            "git_commit": commit,
            "candidates": [],
            "migrations": [],
            "island_usage": island_usage,
            "completed": False,
        },
    }


def _persist_state(run_directory: Path, state: dict[str, Any]) -> None:
    _atomic_json(run_directory / "checkpoint.json", state)
    _atomic_json(run_directory / "run.json", state["log"])


def _print_resolved_config(config: AgenticConfig) -> None:
    print(
        f"Resolved config (condition={config.condition}):\n"
        + yaml.safe_dump(to_plain_data(config), sort_keys=False),
        flush=True,
    )


def run(
    config: AgenticConfig,
    check_server: bool = False,
    llm_client: LocalLLMClient | None = None,
) -> int:
    _print_resolved_config(config)
    client = llm_client
    if client is None and config.llm.backend == "local_server":
        client = LocalLLMClient(config)
        print(
            "Resolved local LLM host: "
            + (config.llm.server_host.strip() or str(config.hostname_file)),
            flush=True,
        )
        client.wait_until_healthy()
    elif client is None:
        print("LLM health check: skipped (mock backend).", flush=True)
    if check_server:
        print("Compute-node connectivity probe passed.", flush=True)
        return 0

    commit = _git_commit(config.repo_root)
    run_directory = _run_directory(config)
    run_directory.mkdir(parents=True, exist_ok=True)
    state = _checkpoint_state(config, run_directory, commit, resume=True)
    state["log"]["island_usage"] = state["island_usage"]
    _persist_state(run_directory, state)

    strategies = {
        island.id: _read_source(config.repo_root / island.strategy_prompt_file)
        for island in config.active_islands
    }
    seed_code = _read_source(config.seed_network_path)
    rules_text = _load_rules_text(config)

    rngs = {
        island.id: random.Random(config.evolution.random_seed_list[index] % (2**32))
        for index, island in enumerate(config.active_islands)
    }
    rng_states = state.setdefault("rng_states", {})
    for island_id, rng in rngs.items():
        if island_id in rng_states:
            rng.setstate(_nested_tuple(rng_states[island_id]))
        else:
            rng_states[island_id] = rng.getstate()

    scheduled_migrations = {
        max(0, math.floor(fraction * (config.evolution.generations - 1) + 0.5))
        for fraction in config.migration.schedule_fractions
    }

    while state["generation"] < config.evolution.generations:
        generation = state["generation"]
        for island_index in range(state["island_index"], len(config.active_islands)):
            island = config.active_islands[island_index]
            island_id = island.id
            rng = rngs[island_id]
            usage = state["island_usage"][island_id]

            # Step 1: Propose + Agentic Static Repair Loop for this island's cycle
            proposed: list[dict[str, Any]] = []
            for _ in range(config.evolution.candidates_per_cycle):
                remaining_tokens = island.token_allowance - usage["tokens"]
                remaining_steps = island.eval_step_allowance - usage["eval_steps"]
                remaining_server = config.objectives.per_island_budget_server_seconds - usage["server_seconds"]
                remaining_wall = config.objectives.per_island_budget_wall_seconds - usage["wall_clock_seconds"]
                requested_steps = config.evaluation.timesteps * config.evaluation.num_seeds

                if remaining_tokens < 1:
                    usage["status"] = "token_budget_exhausted"
                    break
                if remaining_steps < requested_steps:
                    usage["status"] = "eval_step_budget_exhausted"
                    break
                if remaining_server <= 0:
                    usage["status"] = "server_time_budget_exhausted"
                    break
                if remaining_wall <= 0:
                    usage["status"] = "wall_clock_budget_exhausted"
                    break

                population = state["populations"][island_id]
                migrants = state["inspirations"][island_id]
                parents = list(population)
                if config.migration.show_migrants_as == "parents_and_inspiration":
                    parents.extend(migrants)

                if parents:
                    parent_a = rng.choice(parents)
                else:
                    parent_a = {
                        "candidate_id": f"{island_id}-seed",
                        "island_id": island_id,
                        "code": seed_code,
                        "fitness": {"mean_reward": None, "param_count": None},
                    }
                parent_b = None
                if len(parents) > 1 and rng.random() < config.evolution.crossover_probability:
                    parent_b = rng.choice([item for item in parents if item is not parent_a])
                operation = "crossover" if parent_b else "mutation"

                prompt = _make_proposal_prompt(
                    config,
                    strategy=strategies[island_id],
                    rules_text=rules_text,
                    operation=operation,
                    parent_a=parent_a,
                    parent_b=parent_b,
                    inspirations=migrants,
                )
                state["candidate_number"] += 1
                candidate_id = f"{island_id}-g{generation:03d}-c{state['candidate_number']:06d}"
                started = time.monotonic()
                llm_cost = _empty_llm_cost()
                repair_history: list[dict[str, Any]] = []

                try:
                    raw_reply, initial_cost = _call_llm(
                        config,
                        client,
                        island=island,
                        operation=operation,
                        prompt=prompt,
                        parent_a=parent_a,
                        rng=rng,
                        remaining_tokens=remaining_tokens,
                        remaining_server_seconds=remaining_server,
                        remaining_wall_seconds=remaining_wall,
                        state=state,
                        run_directory=run_directory,
                    )
                    _add_llm_cost(llm_cost, initial_cost)
                    validation = _repair_static_until_valid(
                        initial_reply=raw_reply,
                        config=config,
                        client=client,
                        island=island,
                        parent_a=parent_a,
                        rng=rng,
                        rules_text=rules_text,
                        remaining_tokens=remaining_tokens,
                        remaining_server_seconds=remaining_server,
                        remaining_wall_seconds=max(0.0, remaining_wall - (time.monotonic() - started)),
                        state=state,
                        run_directory=run_directory,
                        llm_cost=llm_cost,
                        repair_history=repair_history,
                    )
                except BudgetError as exc:
                    usage["status"] = "token_budget_exhausted"
                    print(f"{island_id}: {exc}", flush=True)
                    break
                except ServerUnavailable as exc:
                    usage["wall_clock_seconds"] += time.monotonic() - started
                    rng_states[island_id] = rng.getstate()
                    _persist_state(run_directory, state)
                    raise RuntimeError(
                        f"{exc} Resume from {run_directory} after server.sh is ready."
                    ) from exc

                usage["tokens"] += llm_cost["tokens"]
                usage["server_seconds"] += llm_cost["server_seconds"]
                usage["wall_clock_seconds"] += time.monotonic() - started

                if validation.ok and repair_history:
                    usage["static_repairs_succeeded"] += 1

                proposed.append({
                    "candidate_id": candidate_id,
                    "parent_ids": [item["candidate_id"] for item in (parent_a, parent_b) if item],
                    "parent_a": parent_a,
                    "island_id": island_id,
                    "generation": generation,
                    "operation": operation,
                    "model": island.model,
                    "temperature": island.temperature,
                    "validation": validation,
                    "llm_cost": llm_cost,
                    "repair_history": repair_history,
                    "train_seed": config.evolution.random_seed_list[island_index] + state["candidate_number"],
                    "started": started,
                })

            # Step 2: Evaluate all statically compliant candidates concurrently (Slurm sbatch --wait or local)
            compliant = [item for item in proposed if item["validation"].ok]
            eval_results: dict[str, dict[str, Any]] = {}
            if compliant:
                workers = max(1, min(config.evaluation.max_concurrent_evals, len(compliant)))

                def _run_eval(item: dict[str, Any]) -> tuple[str, dict[str, Any]]:
                    res = evaluate_gene(
                        candidate_id=item["candidate_id"],
                        code=item["validation"].code,
                        validation=item["validation"],
                        config=config,
                        run_directory=run_directory,
                        generation=generation,
                        train_seed=item["train_seed"],
                    )
                    return item["candidate_id"], res

                if workers == 1:
                    for item in compliant:
                        cid, res = _run_eval(item)
                        eval_results[cid] = res
                else:
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                        for cid, res in pool.map(_run_eval, compliant):
                            eval_results[cid] = res

            # Step 3: Runtime Agentic Repair Loop for any compliant candidate whose training/eval crashed
            additions: list[dict[str, Any]] = []
            for item in proposed:
                cid = item["candidate_id"]
                validation = item["validation"]
                llm_cost = item["llm_cost"]
                repair_history = item["repair_history"]

                if not validation.ok:
                    result = {
                        "valid": False,
                        "stage": validation.stage,
                        "error": validation.error,
                        "param_count": validation.estimated_actor_params,
                        "relative_cost": validation.relative_cost,
                        "simulator_steps": 0,
                    }
                else:
                    result = eval_results[cid]
                    usage["eval_steps"] += result.get("simulator_steps", 0)

                    for rt_attempt in range(config.llm.max_runtime_repairs):
                        if result.get("valid"):
                            break
                        repair_history.append({
                            "phase": "runtime",
                            "attempt": rt_attempt,
                            "stage": result.get("stage", "runtime"),
                            "error": result.get("error"),
                        })
                        rem_tokens = island.token_allowance - usage["tokens"]
                        rem_steps = island.eval_step_allowance - usage["eval_steps"]
                        rem_server = config.objectives.per_island_budget_server_seconds - usage["server_seconds"]
                        rem_wall = config.objectives.per_island_budget_wall_seconds - usage["wall_clock_seconds"]
                        if (
                            rem_tokens < 1
                            or rem_steps < config.evaluation.timesteps * config.evaluation.num_seeds
                            or rem_server <= 0
                            or rem_wall <= 0
                        ):
                            break

                        print(
                            f"\t↻ Agentic runtime repair {rt_attempt + 1}/{config.llm.max_runtime_repairs} "
                            f"for {cid} [{result.get('stage')}]: {result.get('error')}",
                            flush=True,
                        )
                        rt_prompt = _make_repair_prompt(
                            config,
                            rules_text=rules_text,
                            broken_code=validation.code,
                            error_message=str(result.get("error") or "Runtime failure"),
                            stage=f"runtime:{result.get('stage', 'train')}",
                            log_tail=result.get("log_tail"),
                        )
                        rt_started = time.monotonic()
                        rt_cost = _empty_llm_cost()
                        try:
                            rt_reply, step_cost = _call_llm(
                                config,
                                client,
                                island=island,
                                operation="runtime_repair",
                                prompt=rt_prompt,
                                parent_a=item["parent_a"],
                                rng=rng,
                                remaining_tokens=rem_tokens,
                                remaining_server_seconds=rem_server,
                                remaining_wall_seconds=rem_wall,
                                state=state,
                                run_directory=run_directory,
                            )
                            _add_llm_cost(rt_cost, step_cost)
                            new_validation = _repair_static_until_valid(
                                initial_reply=rt_reply,
                                config=config,
                                client=client,
                                island=island,
                                parent_a=item["parent_a"],
                                rng=rng,
                                rules_text=rules_text,
                                remaining_tokens=rem_tokens,
                                remaining_server_seconds=rem_server,
                                remaining_wall_seconds=max(0.0, rem_wall - (time.monotonic() - rt_started)),
                                state=state,
                                run_directory=run_directory,
                                llm_cost=rt_cost,
                                repair_history=repair_history,
                            )
                        except (BudgetError, ServerUnavailable) as exc:
                            print(f"\t☠ Runtime repair stopped for {cid}: {exc}", flush=True)
                            break

                        _add_llm_cost(llm_cost, rt_cost)
                        usage["tokens"] += rt_cost["tokens"]
                        usage["server_seconds"] += rt_cost["server_seconds"]
                        usage["wall_clock_seconds"] += time.monotonic() - rt_started

                        if not new_validation.ok:
                            validation = new_validation
                            result = {
                                "valid": False,
                                "stage": new_validation.stage,
                                "error": new_validation.error,
                                "param_count": new_validation.estimated_actor_params,
                                "relative_cost": new_validation.relative_cost,
                                "simulator_steps": result.get("simulator_steps", 0),
                            }
                            break

                        validation = new_validation
                        prev_steps = result.get("simulator_steps", 0)
                        result = evaluate_gene(
                            candidate_id=cid,
                            code=validation.code,
                            validation=validation,
                            config=config,
                            run_directory=run_directory,
                            generation=generation,
                            train_seed=item["train_seed"],
                        )
                        usage["eval_steps"] += result.get("simulator_steps", 0)
                        result["simulator_steps"] = prev_steps + result.get("simulator_steps", 0)
                        if result.get("valid"):
                            usage["runtime_repairs_succeeded"] += 1
                            print(
                                f"\t☑ Runtime repair succeeded for {cid}: "
                                f"reward={result.get('mean_reward')}, params={result.get('param_count')}",
                                flush=True,
                            )

                is_valid = bool(result.get("valid"))
                candidate = {
                    "candidate_id": cid,
                    "parent_ids": item["parent_ids"],
                    "island_id": island_id,
                    "generation": generation,
                    "operation": item["operation"],
                    "algo": config.genome.algo,
                    "model": island.model,
                    "temperature": island.temperature,
                    "fitness": {
                        "mean_reward": result.get("mean_reward") if is_valid else None,
                        "std_reward": result.get("std_reward") if is_valid else None,
                        "mean_distance": result.get("mean_distance") if is_valid else None,
                        "mean_return_forward": result.get("mean_return_forward") if is_valid else None,
                        "mean_control_cost": result.get("mean_control_cost") if is_valid else None,
                        "foot_contact_0": result.get("foot_contact_0") if is_valid else None,
                        "foot_contact_1": result.get("foot_contact_1") if is_valid else None,
                        "param_count": result.get("param_count") or validation.estimated_actor_params,
                        "relative_cost": validation.relative_cost,
                    },
                    "cost": {
                        **llm_cost,
                        "eval_steps": result.get("simulator_steps", 0),
                        "train_time_sec": result.get("train_time_sec", 0.0),
                    },
                    "status": "valid" if is_valid else "invalid",
                    "repaired": bool(is_valid and repair_history),
                    "repair_attempts": len(repair_history),
                    "repair_history": repair_history,
                    "error": (
                        None
                        if is_valid
                        else (result.get("error") or "Evaluation failed without a result.")
                    ),
                    "code": validation.code,
                }
                additions.append(candidate)
                state["log"]["candidates"].append(candidate)
                if not is_valid:
                    print(f"{cid}: invalid after {len(repair_history)} repair(s): {candidate['error']}", flush=True)
                else:
                    tag = " [REPAIRED]" if candidate["repaired"] else ""
                    print(
                        f"{cid}{tag}: mean_reward={candidate['fitness']['mean_reward']:.2f}, "
                        f"param_count={candidate['fitness']['param_count']}",
                        flush=True,
                    )

            combined = state["populations"][island_id] + additions
            state["populations"][island_id] = _select_population(
                combined,
                dataclasses.asdict(island),
                config,
            )
            state["island_index"] = island_index + 1
            rng_states[island_id] = rng.getstate()
            _persist_state(run_directory, state)

        if (
            config.migration.enabled
            and len(config.active_islands) > 1
            and generation in scheduled_migrations
        ):
            outgoing = {
                island.id: _migration_candidates(
                    state["populations"][island.id],
                    dataclasses.asdict(island),
                    config,
                )
                for island in config.active_islands
            }
            for source in config.active_islands:
                for target in config.active_islands:
                    if source.id == target.id:
                        continue
                    candidates = outgoing[source.id]
                    if config.evolution.memory_enabled:
                        state["inspirations"][target.id].extend(candidates)
                    state["log"]["migrations"].append({
                        "generation": generation,
                        "from_island": source.id,
                        "to_island": target.id,
                        "selection_rule": config.migration.selection_rule,
                        "candidate_ids": [item["candidate_id"] for item in candidates],
                    })
            print(f"Migration completed after generation {generation}.", flush=True)

        state["generation"] = generation + 1
        state["island_index"] = 0
        _persist_state(run_directory, state)

    for usage in state["island_usage"].values():
        if usage["status"] == "running":
            usage["status"] = "completed"
    state["log"]["completed"] = True
    _persist_state(run_directory, state)
    print(f"Run output: {run_directory}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="YAML config path; defaults to CONFIG.")
    parser.add_argument("--condition", help="Experiment condition; defaults to CONDITION.")
    parser.add_argument(
        "--backend",
        choices=("local_server", "mock"),
        help="Override the configured LLM backend.",
    )
    parser.add_argument(
        "--eval-mode",
        choices=("slurm", "local", "mock"),
        help="Override the configured evaluation mode.",
    )
    parser.add_argument(
        "--check-server",
        action="store_true",
        help="Only check the configured local server; used by Slurm connectivity probe.",
    )
    args = parser.parse_args(argv)
    overrides: dict[str, Any] = {}
    if args.backend:
        overrides.setdefault("llm", {})["backend"] = args.backend
    if args.eval_mode:
        overrides.setdefault("evaluation", {})["mode"] = args.eval_mode
    try:
        config = load_config(
            args.config,
            condition=args.condition,
            overrides=overrides or None,
        )
        return run(config, check_server=args.check_server)
    except (OSError, RuntimeError, ValueError) as exc:
        parser.exit(2, f"agentic loop failed: {exc}\n")


if __name__ == "__main__":
    sys.exit(main())
