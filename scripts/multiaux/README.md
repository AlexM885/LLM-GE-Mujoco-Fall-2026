# Multi-aux experiment: do the VLM's frames make a better training reward?

A VLM (Gemma-3-27B) watches rollout frames of good and bad Walker2d-v5 parents
and writes a **library** of 3-6 named reward components, each a state potential
`Phi_k(obs, info)` in [0, 1]. XQC trains with `r + sum_k w_k * PBRS(Phi_k)` on
the training env only; every return reported here is the plain env return.
Controls ask whether the frames matter: the same model with blank frames, with
shuffled frames, and with no frames (text), plus a hand-written library, a
forward-velocity-only library and a scale-matched dummy.

This document pre-registers the protocol and the decision rules. Everything
below is decided before any Stage 2 result is seen; the scripts implement it.

## Stages

| stage | what | scripts | output (under `$MULTIAUX_ROOT`) |
|---|---|---|---|
| 1 | library emission ablation: 4 modes x `SAMPLES` libraries from the same parents | `launch_stage1.sh` -> `select_parents.py`, `capture.sbatch`, `emit.sbatch` (-> `analyze_libraries.py`) | `stage1/` |
| 2a | shaping-scale sweep with the hand library, 1 outer seed | `launch_stage2a.sh` -> `train_arm.sbatch`; `analyze_screen.py` | `stage2a/` |
| 2b | main screen: 8 arms x 2 outer seeds x 10 seeds | `launch_stage2b.sh TOTAL` -> `train_arm.sbatch`; `probe.sbatch`; `analyze_screen.py` | `stage2b/` |
| 3 | full LLM-GE loop with per-gene component weights (only if Stage 2b passes) | `launch_stage3.sh` -> `src/make_multiaux_seed.py`, `scripts/llmge_chain.sh` | `$MULTIAUX_REPO/<run>/`, `stage3/jobs.txt` |

Layout: `MULTIAUX_ROOT=/storage/ice1/5/8/nsani3/multiaux` (overridable). Jobs run
the checkout `MULTIAUX_REPO` (default `$MULTIAUX_ROOT/repo`, a clone of branch
`neel/multi-aux-reward`); a launcher run from another checkout warns. Slurm logs:
`$MULTIAUX_ROOT/logs/<job name>-<job id>.out`. Every launcher prints its job ids
and appends them to `$MULTIAUX_ROOT/<stage>/jobs.txt` (with the commit and settings).

## Setup (once, on the login node)

```bash
git clone -b neel/multi-aux-reward <repo url> /storage/ice1/5/8/nsani3/multiaux/repo
cd /storage/ice1/5/8/nsani3/multiaux/repo
# The XQC venv (~/scratch/xqc-baseline/venv) already exists; the observer env
# (src/observer_env) is built by uv inside the emit job.
```

Launchers do not source `sota/XQC/pace/env.sh` in your shell (they use it in
subshells): on the login node it exports `JAX_PLATFORMS=cpu`, which
`sbatch --export=ALL` would otherwise carry into GPU jobs. `train_arm.sbatch`
also unsets it on GPU nodes and its preflight fails when JAX does not see the
allocated GPU.

## Stage 1: library emission ablation

```bash
scripts/multiaux/launch_stage1.sh              # SAMPLES=8 MODEL_ID=google/gemma-3-27b-it by default
```

1. **Parents** (`select_parents.py`, login node): among the trained LLM-GE XQC
   genes in `/storage/ice1/5/8/nsani3/xqc-baseline/runs/llmge/*/` with
   `actor.pkl`, env Walker2d-v5 and the most common training budget: the 2
   highest seed-0 returns (`top`) and the 2 lowest seed-0 returns **above a
   floor of 300** (`bottom`, so the bad parents move and fail visibly instead of
   collapsing at reset). Ties break by gene id. Writes `stage1/parents.{txt,json}`
   and `fitness_map.json`. A relaunch keeps an existing `parents.txt`
   (`RESELECT=1` picks again). Flags: `FLOOR`, `N_TOP`, `N_BOTTOM`, `RUNS_ROOT`.
2. **Captures** (`capture.sbatch`, GPU node for EGL): seed 0 of each parent, 2
   episode, a 16-frame clip from step 400 every 8 steps (about one gait cycle), legs recoloured.
   Finished captures (`manifest.json` + `states.npz`) are kept on relaunch. The
   job fails unless at least 2 top and 2 bottom captures succeed, so the emit job
   (`--dependency=afterok`) never runs on a lopsided contrast.
3. **Emission** (`emit.sbatch`, one H100/H200 job): `src/aux_library.py` writes
   `stage1/libraries/library_<mode>_s<k>.json` for modes visual, blank, shuffled,
   text and k = 0..SAMPLES-1 (temperature 0.7, top-p 0.95, seed `k` in every
   mode, 5 components requested). It refuses to write into a directory that
   already has libraries (move it aside, or `EMIT_EXISTING=keep`).
4. **Analysis** (`analyze_libraries.py`, run by the emit job; rerun by hand with
   `python scripts/multiaux/analyze_libraries.py --library-dir $MULTIAUX_ROOT/stage1/libraries`
   in the XQC venv): `report.md` / `report.json` with, per mode, usable rate,
   valid components per sample, rejection reasons, copy-flag rates
   (`matches_hand`, `matches_legacy_example`), the obs indices and info keys the
   components read, similarity to the hand library; between modes, obs-index
   usage tests and code similarity; and the **picks**.

**Pick rule (pre-registered).** Each mode contributes its sample 0 if usable,
else its lowest-index usable sample. Usable = the emitter marked it usable *and*
it loads as a PBRS library with the training env's own loader
(`xqc/envs/multi_aux.py`). Copy flags and similarity do not enter the rule; a
flagged pick is reported as such. Exit code 2 (and a failed emit job) when a
mode has no usable library.

## Stage 2: training screen

Every run: XQC paper defaults on Walker2d-v5, `NUM_SEEDS=10` seeds trained
together (vmapped) in one job, `MAX_STEPS=300000`, eval every 25,000 steps with
10 deterministic episodes, PBRS with the learner's discount.
`run_dir = $MULTIAUX_ROOT/<stage>/<arm>/seed<OUTER_SEED>`.

**Seeds and pairing.** XQC labels inner seeds `OUTER_SEED + i`, so outer seeds
must be multiples of `NUM_SEEDS` (0, 10, 20, ...); `train_arm.sbatch` and the
launchers refuse anything else. Arms are paired on (outer seed, agent seed):
seed `s` of every arm starts from the same initial networks (common random
numbers). The unit of analysis is that pair.

**Jobs.** `train_arm.sbatch` checkpoints every 50,000 steps (replay buffer
included), forwards Slurm's USR1 to `train_xqc.py` 300 s before the wall limit,
and when the run is not DONE but its checkpoint advanced it resubmits itself
(`RESUBMITS_LEFT`, default 3). No progress = stop and log, never a crash loop.
Each run dir keeps `run.env` (arm settings + git commit; checked on every
restart, so a resumed run can never change library, weights or budget),
`library.json` (the frozen copy training reads), `history.log` and `jobs.txt`.
Once DONE the stale periodic checkpoint is deleted (`actor.pkl` is the final
policy; `KEEP_CHECKPOINTS_AFTER_DONE=1` keeps it). Relaunching a stage reuses
DONE runs and leaves queued or running ones alone.

### Stage 2a: shaping scale

```bash
scripts/multiaux/launch_stage2a.sh
python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/stage2a --control control
```

Arms `control` and `hand_t1`, `hand_t3`, `hand_t10`, `hand_t30`: the hand
library with `WEIGHTS=equal:T` (total weight T split equally over its 5
components). Outer seed 0.

**TOTAL rule (pre-registered).** TOTAL = the T with the highest mean paired AUC
difference vs control (ties: the smaller T), taken even if every T is negative
(the report then says the hand library helped at no scale). The report prints
it; it is provisional until every sweep run is complete.

### Stage 2b: main comparison

```bash
scripts/multiaux/launch_stage2b.sh <TOTAL>
STAGE_ROOT=$MULTIAUX_ROOT/stage2b sbatch scripts/multiaux/probe.sbatch    # after the runs are DONE
python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/stage2b --control control
```

| arm | library | weights |
|---|---|---|
| control | none | - |
| hand | `sota/XQC/aux_libraries/hand_walker2d.json` | `equal:TOTAL` |
| visual, blank, shuffled, text | the Stage 1 picks (`stage1/libraries/report.json`) | `equal:TOTAL` |
| velocity | `velocity_walker2d.json` (forward speed only) | `equal:TOTAL/5` |
| dummy | `dummy_walker2d.json` (task-irrelevant, same range) | `equal:TOTAL/5` |

Outer seeds 10 and 20 (disjoint from Stage 2a's seed 0, which chose TOTAL), so N = 20 pairs per comparison.

**Weight choice.** Library arms carry the same *total* weight TOTAL, split
equally over their components. The single-component controls get the hand
library's *per-component* weight, TOTAL / K_hand (K_hand = 5): "velocity" is
then exactly the hand library's own `forward_speed` term at the scale it has
inside the hand library, and "dummy" is one component of noise at that scale.
Giving them all of TOTAL would make their one component 5 times stronger than
any library component and confound "which component" with "how strong".
`SINGLE_COMPONENT_WEIGHT=total` gives them `equal:TOTAL` instead. A VLM pick
with K != 5 components has per-component weight TOTAL/K; the shaping-scale
table in the report shows the realized scale of every arm.

**Probe.** `probe.sbatch` (CPU) runs `sota/XQC/probe_components.py` on every
finished run: the final actor of each seed is rolled out deterministically on
the *unshaped* env (3 episodes, the same reset seeds for seed `s` in every arm)
and the components of every library the stage trained with are evaluated on
the visited states (`probe.json`).

## Pre-registered analysis and decisions

Primary endpoint: **normalized AUC** of the eval-return curve, i.e. the
trapezoid of return over the eval steps from step 1 to 300,000 divided by the
step span (the mean return over training). PBRS leaves the optimal policy
unchanged, so what shaping can change is how fast XQC learns; the AUC measures
that. Secondary endpoint: return at the final step.

For each comparison (arm vs control, or arm A vs arm B, always paired on
(outer seed, seed)) on the per-pair differences d: mean, 95% percentile
bootstrap CI of the mean (10,000 resamples, fixed RNG), Cohen's
dz = mean(d)/sd(d), two-sided sign-flip permutation p (exact for N <= 22),
wins/N. A comparison **passes** when mean(d) > 0, the CI excludes 0, and p
(Holm-adjusted within its family) < 0.05.

| hypothesis | comparisons (AUC) | family / correction |
|---|---|---|
| H1 the VLM library speeds up learning | visual vs control | single test |
| H2 the frames matter | visual vs blank, visual vs shuffled, visual vs text | Holm over 3; H2 holds only if all 3 pass |
| H3 not just velocity or shaping noise | visual vs velocity, visual vs dummy | Holm over 2; H3 holds only if both pass |

Reading H2's parts: visual beating blank and text but not shuffled means the
frames' content matters but not their order; visual tied with text means the
model writes the same components without seeing anything.

**Stage 3 gate:** H1 and H3 pass for the visual arm. Stage 3 then evolves the
weights of the visual library. `launch_stage3.sh` refuses to start unless
`stage2b/report.json` records the gate as passed (`FORCE_STAGE3=1` overrides
and is logged in the run's `multiaux_stage3.env`).

**Completeness.** Statistics use only complete pairs: both runs have every eval
step of the design grid. The report lists, per arm, missing outer seeds, runs
without `eval.csv` or not DONE, and every incomplete pair with what it misses;
`n` is printed with every statistic. A hypothesis gets a verdict only when every
comparison in it has all 20 pairs complete; until then the report shows the
provisional result and the verdict "not evaluable".

**Reported, not tested** (no decision depends on them):
- visual vs hand, and each library arm (visual, blank, shuffled, text, hand) vs
  velocity and vs dummy;
- the AUC difference vs control per outer seed;
- per-step mean differences;
- shaping scale per arm from `aux_audit.json`:
  sum_k |w_k F_k| per step over |base reward per step| (a control with an
  `aux_audit.json` is flagged: shaping leaked in);
- mechanism: each component's mean on the unshaped probe rollouts, arm minus
  control, paired by seed (did training with `leg_alternation` make the policy
  alternate its legs more?);
- Stage 1: visual vs text and visual vs blank obs-index usage (chi-square on the
  mode x index table, and a permutation p that shuffles whole libraries between
  the two modes; the permutation p is the one to read, since components of one
  library are not independent), copy-flag rates, code similarity.

## Stage 3: LLM-GE with evolved weights

```bash
TOTAL=<TOTAL> scripts/multiaux/launch_stage3.sh <run_name> <n_server_jobs> <n_controller_jobs> [controller_time]
```

Freezes the library (default: the Stage 1 visual pick) as
`<repo>/<run_name>/aux_library.json`, writes the seed gene with
`src/make_multiaux_seed.py --library L --total TOTAL --out <run>/network_multiaux_seed.py`
(equal weights summing to TOTAL: the Stage 2 setting), exports
`LLMGE_MULTI_AUX=1 LLMGE_AUX_LIBRARY LLMGE_AUX_MODE=pbrs LLMGE_SEED_NETWORK
LLMGE_ROBOT=walker2d LLMGE_SEED=xqc USE_LLM_EMITTERS=0 LLMGE_USE_VLM=0
XQC_EVAL_TIMESTEPS=300000 XQC_EVAL_SEEDS=3 LLMGE_MIGRATION_GEN=0
LLMGE_AUX_INIT_TOTAL=TOTAL` (each overridable) and calls
`scripts/llmge_chain.sh`. Relaunching the same run name with another library
is refused.

## Monitoring

```bash
scripts/multiaux/status.sh [HOURS]
```

Queue, Stage 1 progress and picks, every Stage 2 run (last eval step and mean
return, DONE, jobs used, last history line), the Stage 2 sweep choice and gate,
Stage 3 job ids, and Traceback / ERROR / time-limit / OOM lines of the logs
modified in the last HOURS (24). A run that stopped says why in the last
column (`STOPPED: ...`); fix the cause and rerun the stage launcher, which
resumes it from its checkpoint.

## Choices and caveats

- **No seed overlap between 2a and 2b.** Stage 2a chooses TOTAL on outer seed 0;
  Stage 2b uses outer seeds 10 and 20, so the selection cannot carry into the
  main comparison. Overriding OUTER_SEEDS to include 0 would reintroduce it.
- **Shaping audit window.** `aux_audit.json` counts the steps since the run's
  last (re)start, not the whole run.
- **File count.** Scratch is file-count limited: runs write a handful of files
  each, captures one `states.npz` per parent, the probe one JSON per run. The
  observer env's uv cache (`MULTIAUX_UV_CACHE_DIR`, default
  `$MULTIAUX_ROOT/cache/uv`) is the largest consumer; point it at an existing
  uv cache to share one.
- **Determinism.** XQC on GPU is not bitwise reproducible, so a rerun of a run
  is a new sample from the same seed, not a copy.

## Files

| file | role |
|---|---|
| `common.sh` | defaults (`MULTIAUX_ROOT`, `MULTIAUX_REPO`), job submission with DONE / queued / settings checks |
| `select_parents.py` | Stage 1 parent selection (stdlib only) |
| `capture.sbatch` | Stage 1 rollout captures (GPU, EGL) |
| `emit.sbatch` | Stage 1 library emission (Gemma-3-27B) + analysis |
| `analyze_libraries.py` | Stage 1 report and picks |
| `launch_stage1.sh`, `launch_stage2a.sh`, `launch_stage2b.sh`, `launch_stage3.sh` | stage launchers |
| `train_arm.sbatch` | one arm x one outer seed, self-resubmitting |
| `probe.sbatch` | mechanism probe over a stage (`sota/XQC/probe_components.py`) |
| `analyze_screen.py` | Stage 2 paired statistics, decisions, report |
| `status.sh` | one-screen status |

Tests: `sota/XQC/tests/test_multiaux_analysis.py` (XQC venv;
`MULTIAUX_E2E=1` also trains tiny local runs through `train_arm.sbatch`).
