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
| 2b | main screen: 8 arms x 2 outer seeds x 10 seeds, plus `EXTRA_DRAWS` library replicates of visual and text on the first outer seed | `launch_stage2b.sh TOTAL` -> `train_arm.sbatch`; `probe.sbatch`; `analyze_screen.py` | `stage2b/` |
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
# (src/observer_env) is built by uv inside the emit job, from the XQC env's
# existing uv cache (MULTIAUX_UV_CACHE_DIR, default
# /storage/ice1/5/8/nsani3/xqc-baseline/cache/uv).
# Gemma is read offline from MULTIAUX_HF_HOME (default
# /storage/ice1/5/8/nsani3/hf_cache, which has google/gemma-3-27b-it).
```

Launchers do not source `sota/XQC/pace/env.sh` in your shell (they use it in
subshells): on the login node it exports `JAX_PLATFORMS=cpu`, which
`sbatch --export=ALL` would otherwise carry into GPU jobs, and it points
`HF_HOME` at an empty cache (the emit job ignores the shell's `HF_HOME` and
uses `MULTIAUX_HF_HOME`).

**GPU jobs run on NVIDIA nodes only.** JAX here is built for CUDA and silently
runs on the CPU on an AMD node, and EGL rendering needs the NVIDIA driver, so
`train_arm.sbatch` and `capture.sbatch` request `-C nvidia-gpu` (emit asks for
H100/H200). `train_arm.sbatch` unsets a leaked `JAX_PLATFORMS` on a GPU
allocation, and with `REQUIRE_GPU=auto` (default) its preflight requires a JAX
GPU device whenever the Slurm allocation has a GPU (`SLURM_JOB_GPUS`,
`SLURM_GPUS_ON_NODE` or `CUDA_VISIBLE_DEVICES` set) or `nvidia-smi` sees one;
the job fails before training otherwise. A resubmitted job gets the original
`REQUIRE_GPU` (auto stays auto) and resolves it on its own node.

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
2. **Captures** (`capture.sbatch`, NVIDIA GPU node for EGL): seed 0 of each parent, 2
   episode, a 16-frame clip from step 400 every 8 steps (about one gait cycle), legs recoloured.
   Finished captures (`manifest.json` + `states.npz`) are kept on relaunch. The
   job fails unless at least 2 top and 2 bottom captures succeed, so the emit job
   (`--dependency=afterok`, `--kill-on-invalid-dep=yes`: cancelled, not left
   pending, when the capture fails) never runs on a lopsided contrast. The
   launcher refuses to start while an `ma-capture` or `ma-emit` job is queued or
   running.
3. **Emission** (`emit.sbatch`, one H100/H200 job): `src/aux_library.py` writes
   `stage1/libraries/library_<mode>_s<k>.json` for modes visual, blank, shuffled,
   text and k = 0..SAMPLES-1 (temperature 0.7, top-p 0.95, seed `k` in every
   mode, 5 components requested). It refuses to write into a directory that
   already has libraries (move it aside, or `EMIT_EXISTING=keep`). The model
   loads offline (`HF_HUB_OFFLINE=1`) from `HF_HOME=$MULTIAUX_HF_HOME`; the
   launcher (login node) and the job both fail at once when that cache has no
   snapshot `config.json` of `MODEL_ID`.
4. **Analysis** (`analyze_libraries.py`, run by the emit job; rerun by hand with
   `python scripts/multiaux/analyze_libraries.py --library-dir $MULTIAUX_ROOT/stage1/libraries`
   in the XQC venv): `report.md` / `report.json` with, per mode, usable rate,
   valid components per sample, rejection reasons, copy-flag rates
   (`matches_hand`, `matches_legacy_example`), the obs indices and info keys the
   components read, similarity to the hand library; between modes, obs-index
   usage tests and code similarity; the **picks**; and per mode the ordered
   **replicates** (the other usable samples by index, for Stage 2b's
   `EXTRA_DRAWS`).

**Pick rule (pre-registered).** Each mode contributes its sample 0 if usable,
else its lowest-index usable sample. Usable = the emitter marked it usable *and*
it loads as a PBRS library with the training env's own loader
(`xqc/envs/multi_aux.py`). Copy flags and similarity do not enter the rule; a
flagged pick is reported as such. Exit code 2 (and a failed emit job) when a
mode has no usable library.

### Stage 1 with a video-native model

Gemma-3 is an image model: the 16 frames per parent reach it as separate images
with no temporal encoding, so it cannot perceive motion, and its visual, blank
and shuffled libraries came out alike. The same ablation with a model that
encodes frame order (`llava-hf/LLaVA-NeXT-Video-7B-32K-hf`) writes to its own
directory and leaves the Gemma libraries alone:

```bash
# the job loads offline: put a full snapshot of the model into $MULTIAUX_HF_HOME first
MODEL_ID=llava-hf/LLaVA-NeXT-Video-7B-32K-hf OUT_NAME=libraries_video \
    sbatch --export=ALL --output="$MULTIAUX_ROOT/logs/%x-%j.out" scripts/multiaux/emit.sbatch
```

- `INPUT_FORMAT=auto` (default) picks `video` from the model id (or a config
  architecture named `*Video*`); `images` / `video` force it. Every library and
  `summary.json` record `input_format`.
- Video format: one video per parent, placed right after its label
  (`Video 1: parent P1 (top group, eval return ...), 16 frames, env steps 400-520
  every 8 steps`). visual = the parent's frames in order; blank = an all-black
  clip of the same length and size; shuffled = the image path's permutation,
  slot for slot, cut into per-parent clips under unchanged labels
  (`image_order` records what each slot showed); text = no videos. visual,
  blank and shuffled get byte-identical text. The text mode's prompt differs
  from the image format's text mode only in the lines `VIDEOS` / `No videos are
  available ...` (instead of `IMAGES` / `No images ...`). Image-format prompts
  are unchanged.
- The checkpoint's own chat template renders image items only (before all the
  text) and drops video items, so the emitter renders the same `<<SYS>>` /
  `[INST]` format with its own template (`VIDEO_CHAT_TEMPLATE` in
  `src/aux_library.py`), items in order. It refuses to run when the checkpoint
  frames a text-only chat differently, and fails a request unless the prompt has
  one `<video>` per parent right after its label and the tokens hold one run of
  video tokens per clip (144 per frame). `attempt_log[].request` in each
  library records the token counts; `summary.json` `backend_info` the
  transformers version and classes. A visual-mode prompt is about 12k tokens of
  the 32k context.
- Every parent needs the same number of frames (the processors stack the
  clips); the run stops before loading the model otherwise.
- The report is `stage1/libraries_video/report.md`; the Stage 2 launchers keep
  reading `stage1/libraries`. Without `OUT_NAME` the job refuses to write into
  the Gemma directory, and `EMIT_EXISTING=keep` never writes a second model's
  libraries into a directory whose `emit.env` names another `MODEL_ID`.

## VLM perception probe (exploratory, no gate)

Real, blank and shuffled frames gave alike Stage 1 libraries, and the
video-native model could not write the reward code at all, so library writing
mixes perception with coding. The probe tests perception directly: a model sees
**one clip** of a trained Walker2d-v5 policy (16 frames, step 400 every 8 steps,
or the last 16 before a fall; legs red = left, blue = right) with **no telemetry,
fitness, gene id or step number**, and answers a multiple-choice question by
letter. The answer is computed from `states.npz` over exactly the steps the clip
spans (first to last frame step of that episode; flight: the shown frame steps only).

| question | kind | truth |
|---|---|---|
| alternation: legs swing in opposite directions or together | motion | window corr(obs[2], obs[5]) < -0.2 / > 0.2; dropped when ambiguous or when a thigh swings < 0.2 rad peak-to-peak |
| speed: not moving or very slow / moderate / fast | motion | window mean x velocity < 0.5, 0.5-2.5, > 2.5 m/s; dropped at <= -0.5 (moving backward) |
| flight: both feet off the ground in some frame | static | a shown frame's step has every foot out of contact (airborne steps between frames are recorded, not counted) |
| fall: does it fall over | event | terminated within the window or by the next frame step |
| lean: forward / upright / backward | static | window mean obs[1] > 0.25, within 0.25, < -0.25 rad |

Kinds: motion needs the frames' order; static can be answered from single frames
(shuffling should not hurt it); event is the change over the clip.

Conditions per clip, byte-identical text: `real` (frames in order), `shuffled`
(the same frames in a seeded non-identity order, still labelled "in time order";
the permutation is recorded) and `blank` (black frames). Options are shuffled per
(clip, question, seed) and recorded. Gemma gets the frames as images, LLaVA-NeXT-Video
and Perception-LM as one video per prompt through `HFVideoObserver` and its guards.
Perception-LM uses its own chat template, which puts the video before all of the text
(the format it was trained on); the text is the same as for the other models.
`HFVideoObserver` checks at load time that the checkpoint's template renders exactly
like `render_plm_chat()` (a copy of the released template, `PLM_CHAT_TEMPLATE`).

**Pitch sign.** Walker2d-v5's `rooty` axis is +y, so a positive obs[1] tilts the
top of the torso toward +x, the robot's front (the feet point to +x); the frames come
from the model's `track` camera (trackcom, `xyaxes="1 0 0 0 0 1"`), which shows +x on
the right of the image and +z up (and the floor slides left in the captures).
Negative pitch is therefore a **backward** lean: the top Stage 1 parents (mean
pitch about -0.66) lean back. The lean options also name the image side.
`sota/XQC/tests/test_vlm_probe.py` checks this against MuJoCo.

```bash
python3 scripts/multiaux/select_probe_genes.py --out-dir $MULTIAUX_ROOT/probe   # 24 genes, one per return bin
PARENTS_FILE=$MULTIAUX_ROOT/probe/genes.txt CAPTURE_ROOT=$MULTIAUX_ROOT/probe/captures \
    MIN_TOP=0 MIN_BOTTOM=0 sbatch --export=ALL scripts/multiaux/capture.sbatch
MODEL_ID=google/gemma-3-27b-it INPUT_FORMAT=images \
    sbatch -C "gpu-h100|gpu-h200|A100-80GB" --export=ALL scripts/multiaux/probe_vlm.sbatch
MODEL_ID=llava-hf/LLaVA-NeXT-Video-7B-32K-hf INPUT_FORMAT=video VIDEO_TOKENS_PER_FRAME=144 \
    sbatch --export=ALL scripts/multiaux/probe_vlm.sbatch
# Perception-LM is gated: request access on its model page, `hf auth login` once, then
bash scripts/multiaux/download_model.sh facebook/Perception-LM-8B
MODEL_ID=facebook/Perception-LM-8B INPUT_FORMAT=video VIDEO_TOKENS_PER_FRAME=256 \
    sbatch --export=ALL scripts/multiaux/probe_vlm.sbatch
python3 scripts/multiaux/analyze_probe.py $MULTIAUX_ROOT/probe/*.jsonl --out-dir $MULTIAUX_ROOT/probe/report
```

- `select_probe_genes.py`: eligible genes (Walker2d-v5, `actor.pkl`, seed-0 return)
  sorted by return and cut into N equal-count bins; each bin gives its median gene.
- `probe_vlm.sbatch` writes `$MULTIAUX_ROOT/probe/<model-slug>.jsonl` (one record per
  clip x condition x question: shown options, correct letter, truth values, raw reply,
  parsed letter), `<slug>.meta.json` (clips, dropped and skipped ones) and a
  single-model report in `<slug>_report/`. Clips with fewer than 16 frames are skipped:
  their label would give away an early fall. Greedy decoding; the model loads once.
  The default `-C` covers 48 GB GPUs; Gemma-3-27B needs the 80 GB `-C` above (the
  job refuses a smaller GPU).
- `analyze_probe.py`: per model x condition x question, accuracy vs the majority-class
  baseline and chance (exact binomial), real vs shuffled and real vs blank on the same
  clips (exact McNemar), and motion / event / static pooled. Replies are parsed to a
  letter (bare letter, leading letter, "the answer is B", or the one option named in
  words, never a negated one); anything else is unparsed, scored wrong and counted.
  Unadjusted p-values, in-sample baseline: descriptive only. A model that perceives motion should beat the
  baseline on real clips for motion questions and drop on shuffled ones.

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
(`RESUBMITS_LEFT`, default 3). The fallback `max_runtime_s` comes from squeue's
time left, else scontrol's `EndTime`; when neither answers it is left out and
USR1 alone stops the job. No progress = stop and log, never a crash loop.
**`scancel` stops an arm**: the job forwards SIGTERM so training checkpoints,
then logs `STOPPED: SIGTERM ... not resubmitting` and never resubmits (also on
preemption or the hard wall limit); rerun the stage launcher to continue.
Each run dir keeps `run.env` (arm settings + git commit), `library.json` (the
frozen copy training reads), `history.log` and `jobs.txt`. The `run.env`
settings (library sha, weights, mode, budget) are checked before anything
else, by the launcher and again at job start, **DONE or not**: a DONE run
trained with other settings is refused, never reused under the arm's name.
Every restart trains from the frozen `library.json` (its sha must match
`run.env`); a source `LIBRARY` that later moved or changed only gets a warning.
Once DONE the stale periodic checkpoint is deleted (`actor.pkl` is the final
policy; `KEEP_CHECKPOINTS_AFTER_DONE=1` keeps it). Relaunching a stage reuses
DONE runs with matching settings and leaves queued or running ones alone.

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

> **Deviation (see DEVIATIONS.md #1):** Stage 2a found no effect at any strength, and this
> rule picked TOTAL = 1 (shaping ~2% of the base reward). Stage 2b uses TOTAL = 30, the
> strongest strength that did not hurt, approved by Neel before any library arm ran.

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
| dummy | `dummy_walker2d.json` (task-irrelevant, same range, scale-matched: see below) | `equal:TOTAL/5` |
| visual_s*k*, text_s*k* (replicates) | the next `EXTRA_DRAWS` (2) usable Stage 1 libraries of that mode after the pick, by sample index (`report.json` `replicates`); *k* is the library's sample index | `equal:TOTAL` |

Outer seeds 10 and 20 (disjoint from Stage 2a's seed 0, which chose TOTAL), so N = 20 pairs per comparison.
Replicate arms run on the first outer seed only (10 seeds each); they feed the
exploratory H2-library analysis, never a gate. `EXTRA_DRAWS=0` turns them off.

**Dummy scale.** `x_ripple` is `0.5 + 0.5 sin(10 x)` (period ~0.63 m). At ~3 m/s
and dt 0.008 its mean |dPhi| per step is ~0.08, close to the hand library's
mean realized |shaping| per step per unit weight (~0.094, measured on PACE with
`equal:10`). The analysis checks the realized scale anyway (H3 below).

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
| H2 (`H2_picks_differ_single_draws`) the visual pick beats the blank, shuffled and text picks | visual vs blank, visual vs shuffled, visual vs text | Holm over 3; H2 holds only if all 3 pass |
| H3 not just velocity or shaping noise | visual vs velocity, visual vs dummy | Holm over 2; H3 holds only if both pass |

**H2 compares single library draws.** Stage 2b trains one library per mode, so
H2's comparisons are between four particular libraries and their p-values only
reflect RL-seed noise. A PASS or a tie is conditional on those draws and is
**not evidence about the modality on its own**: another draw from the same
mode could rank differently. The library-level evidence is H2-library below.

Reading H2's parts (each conditional on the draws): visual beating blank and
text but not shuffled means real robot frames help, but not which parent/group
or time step each frame is labelled with; visual beating shuffled means the
correct frame-to-label mapping (group attribution and/or order) matters, not
necessarily motion. (`shuffled` permutes the frames across parents and time
under unchanged labels, so it scrambles group attribution as well as order.)

**H3's dummy comparison requires a matched scale.** Per arm, the realized
per-component scale is the mean over seeds of (sum_k `abs_shaping_per_step` / K)
/ |`base_reward_per_step`| from `aux_audit.json`. If the dummy's differs from
the visual arm's by more than a factor of 2 (pre-registered tolerance), or
cannot be computed (no audit), the dummy comparison is "not evaluable (scale
mismatch)" (or "scale unknown") and H3 is not decided, so neither is the gate.

**H2-library (exploratory, not gating).** The library is the unit: for every
library arm (each mode's pick and the visual/text replicates), the mean paired
AUC difference vs control over its seeds on the first outer seed (where the
replicates run). For visual vs text: the difference of the library means, the
SD across draws within each mode, and a permutation test over libraries (exact
over all relabelings; with 3 vs 3 libraries the smallest attainable p is 0.10,
so the report marks it descriptive). Only libraries with all pairs complete
enter it.

**Stage 3 gate:** H1 and H3 pass for the visual arm (H2 and H2-library do not
enter it). Stage 3 then evolves the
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
  sum_k |w_k F_k| per step over |base reward per step|, and per component
  (that sum / K) (a control with an `aux_audit.json` is flagged: shaping
  leaked in);
- per arm, the WEIGHTS of its runs; runs of one arm that disagree on WEIGHTS,
  LIB_SHA, AUX_MODE or MAX_STEPS (`run.env`) are listed as problems;
- H2-library (above);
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
is refused, and so is any relaunch while a job id recorded in
`<run>/chain_jobs.txt` is still queued or running (ids that finished are
ignored; a failing squeue refuses too).

## Monitoring

```bash
scripts/multiaux/status.sh [HOURS]
```

Queue, Stage 1 progress and picks, every Stage 2 run (last eval step and mean
return, DONE, jobs used, last history line), the Stage 2 sweep choice and gate,
Stage 3 job ids, and Traceback / ERROR / time-limit / OOM lines of the logs
modified in the last HOURS (24). A run that stopped says why in the last
column (`STOPPED: ...`, including `STOPPED: SIGTERM` after a scancel); fix the
cause and rerun the stage launcher, which resumes it from its checkpoint.

## Choices and caveats

- **No seed overlap between 2a and 2b.** Stage 2a chooses TOTAL on outer seed 0;
  Stage 2b uses outer seeds 10 and 20, so the selection cannot carry into the
  main comparison. Overriding OUTER_SEEDS to include 0 would reintroduce it.
- **Shaping audit window.** `aux_audit.json` counts the steps since the run's
  last (re)start, not the whole run.
- **File count.** Scratch is file-count limited: runs write a handful of files
  each, captures one `states.npz` per parent, the probe one JSON per run. The
  observer env (torch + transformers) is the largest consumer: its uv cache
  defaults to the XQC env's existing one (`MULTIAUX_UV_CACHE_DIR`, default
  `/storage/ice1/5/8/nsani3/xqc-baseline/cache/uv`, same filesystem, so uv
  hardlinks into the venv); the job warns when that cache does not exist and
  a fresh one gets created.
- **Determinism.** XQC on GPU is not bitwise reproducible, so a rerun of a run
  is a new sample from the same seed, not a copy.

## Files

| file | role |
|---|---|
| `common.sh` | defaults (`MULTIAUX_ROOT`, `MULTIAUX_REPO`), job submission with settings / DONE / queued checks, active-job, GPU-allocation and HF-snapshot helpers |
| `select_parents.py` | Stage 1 parent selection (stdlib only) |
| `capture.sbatch` | Stage 1 rollout captures (GPU, EGL); `CAPTURE_ROOT` and other roles for the probe |
| `emit.sbatch` | Stage 1 library emission (Gemma-3-27B) + analysis |
| `analyze_libraries.py` | Stage 1 report and picks |
| `launch_stage1.sh`, `launch_stage2a.sh`, `launch_stage2b.sh`, `launch_stage3.sh` | stage launchers |
| `train_arm.sbatch` | one arm x one outer seed, self-resubmitting |
| `probe.sbatch` | mechanism probe over a stage (`sota/XQC/probe_components.py`) |
| `analyze_screen.py` | Stage 2 paired statistics, decisions, report |
| `status.sh` | one-screen status |
| `select_probe_genes.py` | perception probe: stratified gene pick (stdlib only) |
| `probe_vlm.sbatch` | perception probe for one model (`src/vlm_probe.py`) + its report |
| `download_model.sh` | download a (gated) model into the shared offline HF cache |
| `analyze_probe.py` | perception probe report across models (stdlib only) |

Tests: `sota/XQC/tests/test_multiaux_analysis.py` (XQC venv;
`MULTIAUX_E2E=1` also trains tiny local runs through `train_arm.sbatch`).
Perception probe: `sota/XQC/tests/test_vlm_probe.py` (mock backend, no torch).
