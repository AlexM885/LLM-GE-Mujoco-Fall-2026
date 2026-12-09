# Agentic Neural-Network Evolution Loop (`agentic_loop`)

This module implements an **agentic LLM compliance & repair island experiment** on top of the repository's MuJoCo RL codebase (`sota/XQC` and `sota/MujocoRL`).

Instead of generating a candidate neural network once and discarding it when validation or training fails, the LLM operates inside a **multi-turn agentic repair loop**:

1. **Propose**: Mutates or crosses over parent neural-network genes (`XQC` in JAX or `TD3` in SB3) using the parent's source code **and its actual evaluated metrics** (`mean_reward`, `mean_distance`, `param_count`, `foot_contact_0/1`).
2. **Static Compliance & Repair Loop** (`llm.max_static_repairs`):
   - Extracts the code block robustly (`src/mesb_llm_guard.extract_code`).
   - Checks syntax, forbidden patterns, required functions, and exact domain schema/ranges (`sota/XQC/train_xqc_gene.py:gene_values` for XQC; AST/import & kwargs checks for TD3).
   - Enforces optional `max_actor_params` and `max_xqc_relative_cost` limits before allocating GPU jobs.
   - If anything fails, the exact error and broken code are fed back to the LLM to repair in place instead of discarding.
3. **Concurrent GPU Evaluation via Slurm `sbatch --wait`**:
   - Compliant candidates are evaluated concurrently (`evaluation.max_concurrent_evals`) using `scripts/mesb/xqc_gene.sbatch` (`sota/MujocoRL/train_gene_xqc.py`) or `scripts/mesb/td3_gene.sbatch` (`sota/MujocoRL/train_gene.py`).
   - Uses Slurm's native `--wait` completion notification instead of polling loops.
4. **Runtime Repair Loop** (`llm.max_runtime_repairs`):
   - If a training/evaluation job fails at runtime (e.g. NaN, OOM, invalid config interaction), the failure stage and log tail are fed back to the LLM to repair and re-evaluate.
5. **Pareto Selection (`mean_reward` vs. `param_count`)**:
   - Ranks non-dominated models that maximize `mean_reward` while minimizing actor parameter count (`param_count`).

## Configuration & Conditions

All settings live in [`config.yaml`](config.yaml) and are strictly validated by [`config.py`](config.py):

- Default: `algo: xqc`, `environment: Walker2d-v5`, `evaluation.mode: slurm`, 3 islands (`steady`, `efficient`, `explorer`).
- Built-in experiment conditions (`CONDITION=<name>`):
  - `single_island`: 1 island (`steady`) with the agentic repair loop.
  - `halfcheetah`: runs `HalfCheetah-v4` instead of `Walker2d-v5`.
  - `td3`: uses `sota/MujocoRL/network.py` (SB3 TD3) instead of XQC.
  - `low_param_cap`: enforces `max_actor_params: 150000` in the repair loop.
  - `reward_only`: ranks strictly by reward without minimizing `param_count`.

## Running Locally (Mock / Tests)

Run unit and end-to-end agentic repair tests:

```bash
python3 -m unittest discover -s agentic_loop -p "test_*.py" -v
```

Run an offline mock demo:

```bash
AGENTIC_LOOP_LLM_BACKEND=mock AGENTIC_LOOP_EVAL_MODE=mock python3 -m agentic_loop.run --condition single_island
```

## Submitting on PACE-ICE (Recommended One-Shot Launcher)

Run a single command — it creates one dedicated run folder, starts the local LLM server, waits for model loading + queue time, runs the agentic loop on that same server, routes all results and Slurm `.out`/`.err` logs into the run folder, and plots the Pareto front:

```bash
bash agentic_loop/start_experiment.sh [RUN_NAME] [CONDITION] [WALL_TIME]
```

Examples:

```bash
# Single-island XQC on Walker2d-v5 (8h job)
bash agentic_loop/start_experiment.sh walker_exp1 single_island 08:00:00

# HalfCheetah-v4, chained across 2 x 8h jobs with automatic checkpoint resume
CHAIN=2 bash agentic_loop/start_experiment.sh cheetah_exp1 halfcheetah 08:00:00
```

All outputs, checkpoints, genes, eval JSONs, plots, and Slurm `.out`/`.err` logs land in `agentic_loop/runs/<CONDITION>/<RUN_NAME>/` (with Slurm logs under `slurm_logs/`).

(If you already have a separate shared LLM server running via `server.sh`, you can instead run `bash agentic_loop/launch.sh agentic_loop/config.yaml single_island`.)

Plot reward and the Reward-vs-ParamCount Pareto front from any run:

```bash
python3 -m agentic_loop.plot agentic_loop/runs/<condition>/<run_id>/run.json
```
