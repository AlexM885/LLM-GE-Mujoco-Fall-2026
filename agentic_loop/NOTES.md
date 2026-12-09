# Agentic Loop Engineering Notes & Change Reference

Reference guide covering the audit, fixes, architecture, and PACE-ICE execution workflow for the `agentic_loop/` neural-network experiment.

---

## 1. Problems Found in the Initial `agentic_loop/` Implementation

1. **Wrong genome & task domain**:
   - The previous implementation evolved linear/heuristic `act(obs, params)` Python functions under `agentic_loop/controllers/` with Gaussian parameter perturbations instead of MuJoCo neural-network genes used by the repository (`sota/XQC/llmge/network.py` and `sota/MujocoRL/network.py`).
2. **Missing agentic repair loop**:
   - `agentic_loop/run.py` called `_validate_controller` and `evaluate_candidate` once; any validation or runtime failure was marked `status: "invalid"` and discarded rather than fed back to the LLM to repair.
3. **Misaligned Pareto objective**:
   - Selection minimized LLM token/simulator-step/server-second cost instead of actor parameter count (`param_count`).
4. **Evaluator & Slurm blockers**:
   - `agentic_loop/evaluate.py` required `unshare --net` (denied on restricted hosts) and targeted `HalfCheetah-v5` instead of `Walker2d-v5` / `HalfCheetah-v4`.
   - `agentic_loop/config.yaml` hardcoded `cpu_features: cpu-large` and `qos: coe-ice`, which caused Slurm probe failures on PACE-ICE.
   - `agentic_loop/local_client.py` had a bug in `wait_until_healthy` (`first_attempt = False` was set before checking `if remaining <= 0 and not first_attempt`).

---

## 2. Architecture & Key Changes Implemented

### Genome, Validation, and Parameter Efficiency (`agentic_loop/validate.py`)
- **Supported learners**:
  - `xqc` (default): `sota/XQC/llmge/network.py` (`ALGO = "xqc"`, `get_architecture_kwargs()`, `get_xqc_kwargs()`).
  - `td3`: `sota/MujocoRL/network.py` (`GenePolicy(TD3Policy)`, `get_policy_kwargs()`, `get_td3_kwargs()`).
- **Code extraction (`extract_gene_code`)**:
  - Uses `src/mesb_llm_guard.py:extract_code` to skip placeholder blocks (`[modified code]`, `...`) and pick the final usable Python block, with a fallback for valid unfenced Python modules.
- **Compliance checks (`validate_gene`)**:
  - Enforces `code_character_limit`, Python syntax (`ast.parse`), no bare expression statements, `FORBIDDEN_PATTERNS`, and required functions.
  - For XQC, validates keys, types, and bounds using `sota/XQC/train_xqc_gene.py:gene_values` and `relative_cost`.
  - Computes estimated actor parameter count (`estimate_xqc_actor_params` / `estimate_td3_actor_params`) and checks optional `max_actor_params` and `max_xqc_relative_cost` limits before GPU jobs are submitted.

### Multi-Turn Agentic Repair Loop (`agentic_loop/run.py`)
1. **Proposal (`_make_proposal_prompt`)**:
   - Shows the island strategy (`steady.txt`, `efficient.txt`, `explorer.txt`), compliance rules (`templates/Mujoco/XQC_ConstantRules.txt` or `ConstantRules.txt`), parent code, and each parent's evaluated metrics (`mean_reward`, `mean_distance`, `param_count`, `foot_contact_0/1`).
2. **Static Repair Loop (`_repair_static_until_valid`, up to `llm.max_static_repairs`)**:
   - When extraction, syntax, forbidden pattern, interface, schema/range, or parameter/cost cap checks fail, `_make_repair_prompt` sends the exact error, failure stage, broken code, and rules back to the LLM until it passes or exhausts repair attempts.
3. **Concurrent Evaluation (`evaluate_gene`)**:
   - Compliant candidates in a cycle are evaluated concurrently (`evaluation.max_concurrent_evals`) via:
     - `slurm`: `sbatch --wait` (native Slurm completion notification, no polling) calling `scripts/mesb/xqc_gene.sbatch` (`sota/MujocoRL/train_gene_xqc.py`) or `scripts/mesb/td3_gene.sbatch` (`sota/MujocoRL/train_gene.py`).
     - `local`: subprocess execution using `sota/XQC/pace/env.sh` or `sota/MujocoRL/eval_env`.
     - `mock`: deterministic offline evaluation for testing (supports `# MOCK_FAIL_RUNTIME` to exercise runtime repair).
4. **Runtime Repair Loop (up to `llm.max_runtime_repairs`)**:
   - If training/evaluation fails at runtime, the error stage and recent `.out`/`.err` log tail are fed back into the LLM, re-validated statically, and re-evaluated.
5. **Pareto Selection (`_pareto_fronts`)**:
   - Ranks non-dominated candidates maximizing `objectives.primary_fitness` (default `mean_reward`) and minimizing `param_count` when `objectives.minimize_param_count: true`.
6. **Chained Resume Compatibility (`_checkpoint_state`)**:
   - Normalizes out dynamic `llm.server_host` and `paths.resume_directory` when verifying `resolved_config.yaml` on resume so chained jobs scheduled on different compute nodes resume cleanly.

### Configuration & Conditions (`agentic_loop/config.yaml`, `agentic_loop/config.py`)
- Default environment: `Walker2d-v5` (bipedal locomotion); default learner: `xqc`.
- Experiment conditions (`CONDITION=<name>`):
  - `single_island`: 1 active island (`steady`).
  - `halfcheetah`: switches `evaluation.environment` to `HalfCheetah-v4`.
  - `walker2d`: `Walker2d-v5`.
  - `td3`: switches `genome.algo` to `td3` (`timesteps: 500000`, `num_seeds: 1`).
  - `low_param_cap`: sets `genome.max_actor_params: 150000` enforced in the repair loop.
  - `isolated_islands` / `without_memory` / `reward_only`.
- Supported environment overrides:
  - `CONFIG`, `CONDITION`, `AGENTIC_LOOP_LLM_BACKEND`, `AGENTIC_LOOP_EVAL_MODE`, `AGENTIC_LOOP_ALGO`, `AGENTIC_LOOP_ENV`, `AGENTIC_LOOP_SERVER_HOST`, `AGENTIC_LOOP_HEALTH_RETRY_SECONDS`, `LLMGE_PORT`, `LLMGE_HOSTNAME_FILE`, `AGENTIC_LOOP_GENERATIONS`, `AGENTIC_LOOP_RESULTS_DIRECTORY`, `AGENTIC_LOOP_RUN_DIRECTORY`, `AGENTIC_LOOP_RESUME_DIRECTORY`.
- Slurm flags (`_sbatch_flags`, `_check_sinfo`): omit `--constraint` and `--qos` when `cpu_features` / `qos` are empty.

### One-Shot Chained PACE-ICE Launcher
- **`agentic_loop/start_experiment.sh`**:
  - Usage: `bash agentic_loop/start_experiment.sh [RUN_NAME] [CONDITION] [WALL_TIME]`
  - Creates one run folder `agentic_loop/runs/<CONDITION>/<RUN_NAME>/` with `slurm_logs/`.
  - Excludes known broken PACE GPU nodes (`atl1-1-03-014-16-0,atl1-1-03-011-3-0,atl1-1-03-010-25-0`).
  - Submits `agentic_loop/run_all.sbatch` (supports `CHAIN=N` for `afterany` job chaining).
- **`agentic_loop/run_all.sbatch`**:
  - Starts `uvicorn server:app` on the allocated node, waits for `GET /` health check, writes `hostname.log`, runs `python -m agentic_loop.run` on the same node/server, plots `fitness.png` (`agentic_loop/plot.py`), writes `summary.txt`, and shuts down the background LLM server via `trap`.

---

## 3. Run Folder Layout

Every run launched with `start_experiment.sh` (or `AGENTIC_LOOP_RUN_DIRECTORY=<path>`) stores all outputs in one directory:

```text
agentic_loop/runs/<condition>/<run_name>/
├── run.json                  # Full candidate lineage, fitness, param_count, repair history, migrations
├── checkpoint.json           # Resumable state for chained jobs
├── resolved_config.yaml      # Frozen effective config
├── git_commit.txt            # Commit hash at launch
├── run_info.txt              # Submission metadata and Slurm job IDs
├── hostname.log              # Node hostname running this run's LLM server
├── summary.txt               # Best-reward & lowest-param summary generated on exit
├── fitness.png               # Reward-per-generation & Reward-vs-ParamCount Pareto plot
├── genes/                    # Generated candidate .py gene files
├── evals/                    # Per-gene evaluation JSON results
├── logs/                     # Local-mode subprocess logs
├── models/                   # Saved checkpoints / XQC run directories
└── slurm_logs/
    ├── main-<jobid>.out             # Main run_all.sbatch stdout
    ├── main-<jobid>.err             # Main run_all.sbatch Slurm stderr
    ├── llm_server_<jobid>.out       # Uvicorn LLM server stdout
    ├── llm_server_<jobid>.err       # Uvicorn LLM server stderr
    ├── eval_<cid>-<jobid>.out       # Per-gene GPU eval stdout
    └── eval_<cid>-<jobid>.err       # Per-gene GPU eval stderr
```

---

## 4. Files Modified / Added / Removed (All Inside `agentic_loop/`)

- **Added**:
  - `agentic_loop/validate.py`
  - `agentic_loop/start_experiment.sh`
  - `agentic_loop/run_all.sbatch`
  - `agentic_loop/test_agentic_repair.py`
  - `agentic_loop/mock_genes/xqc_compact.py.txt`, `xqc_skip.py.txt`, `td3_compact.py.txt`
  - `agentic_loop/NOTES.md`
- **Updated**:
  - `agentic_loop/config.yaml`, `agentic_loop/config.py`
  - `agentic_loop/run.py`, `agentic_loop/evaluate.py`, `agentic_loop/local_client.py`, `agentic_loop/plot.py`
  - `agentic_loop/prompts/steady.txt`, `efficient.txt`, `explorer.txt`
  - `agentic_loop/launch.sh`, `agentic_loop/run.sbatch`, `agentic_loop/probe.sbatch`
  - `agentic_loop/test_config.py`, `agentic_loop/test_logic.py`
  - `agentic_loop/README.md`, `agentic_loop/Context.txt`
- **Removed**:
  - `agentic_loop/controllers/` (obsolete `act(obs, params)` templates)
- **Tracked repository files outside `agentic_loop/`**: untouched (`git status --short` shows only `?? agentic_loop/`).

---

## 5. Verification Commands & Observed Results

- **Unit & mock end-to-end tests**:
  ```bash
  python3 -m unittest discover -s agentic_loop -p "test_*.py" -v
  ```
  Observed: **16 tests ran in 0.304s, OK** (covers config validation/conditions, Slurm flag emission, XQC/TD3 gene validation, parameter caps, static & runtime repair loops, Pareto ranking, run directory routing, and chained resume).
- **Shell script syntax check**:
  ```bash
  bash -n agentic_loop/start_experiment.sh agentic_loop/run_all.sbatch agentic_loop/launch.sh agentic_loop/run.sbatch agentic_loop/probe.sbatch
  ```
  Observed: exited 0.
- *Note*: Live `sbatch` submission, GPU LLM serving, and MuJoCo/JAX/SB3 training were not run locally on macOS and should be verified on PACE-ICE with `bash agentic_loop/start_experiment.sh`.
