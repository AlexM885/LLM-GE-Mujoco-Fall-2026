#!/bin/bash
# One arm x one outer seed of the multi-aux training screen (Stage 2): XQC on
# Walker2d-v5, NUM_SEEDS seeds trained together (vmapped) in one process, the
# training env optionally shaped by an aux-reward library. Evaluation (eval.csv,
# descriptors.json) is always the plain env return. Submitted by
# launch_stage2a.sh / launch_stage2b.sh through common.sh:ma_submit_arm, and by
# itself when a run needs another job.
#
#SBATCH --job-name=ma-arm
#SBATCH -p ice-gpu
#SBATCH --gres=gpu:1
#SBATCH -C nvidia-gpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=05:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --output=multiaux-%x-%j.out
#
# NVIDIA nodes only (-C nvidia-gpu): JAX here is built for CUDA and silently
# runs on the CPU on an AMD node.
#
# Environment in (the launchers export these; sbatch --export=ALL passes them on):
#   ARM, STAGE         run_dir = $MULTIAUX_ROOT/$STAGE/$ARM/seed$OUTER_SEED
#   LIBRARY            library JSON, or empty for the unshaped control
#   WEIGHTS            LLMGE_AUX_WEIGHTS spec; if empty, equal:$TOTAL (one of the two
#                      is required with a LIBRARY, so no arm trains at an unintended scale)
#   MODE               pbrs (default) | bonus
#   OUTER_SEED         XQC seed. Inner seeds are OUTER_SEED .. OUTER_SEED+NUM_SEEDS-1
#                      (train_xqc.py: cfg.seed + i), so OUTER_SEED must be a multiple
#                      of NUM_SEEDS or two replicates would share agent seeds
#   NUM_SEEDS (10)  MAX_STEPS (300000)  EVAL_INTERVAL (25000)  EVAL_EPISODES (10)
#   CHECKPOINT_INTERVAL (50000)  ENV_ID (Walker2d-v5)
#   RESUBMITS_LEFT (3) follow-up jobs this run may still submit
#   EXTRA_OVERRIDES    extra Hydra overrides (smoke tests only); part of the run identity
#   KEEP_CHECKPOINTS_AFTER_DONE=1   keep checkpoints/ once DONE (default: delete it;
#                      it holds the replay buffer and the step-250k agent, and
#                      capture/probe tools would load that stale agent instead of
#                      the final actor.pkl)
#   REQUIRE_GPU (auto) 1 = fail unless JAX runs on a GPU device; 0 = no check;
#                      auto = 1 when the Slurm allocation has a GPU (SLURM_JOB_GPUS,
#                      SLURM_GPUS_ON_NODE or CUDA_VISIBLE_DEVICES set) or nvidia-smi
#                      sees one. A resubmitted job gets the value given here (auto
#                      stays auto), not what it resolved to on this node.
#
# Per run dir: run.env (arm settings + git commit, checked on every start, DONE
# or not, so a run never silently changes library, weights or budget),
# library.json (frozen copy of LIBRARY made at the first start; what training
# reads, and what every restart uses: a LIBRARY that later moves or changes only
# gets a warning), history.log, jobs.txt.
#
# Job chain: Slurm sends USR1 300 s before the wall limit; it is forwarded to
# train_xqc.py, which checkpoints and exits 0 (max_runtime_s, from squeue's or
# scontrol's time left, is the fallback; when neither answers it is left out
# and USR1 alone stops the job). If the run is not DONE and its checkpoint
# advanced, the job resubmits itself while RESUBMITS_LEFT > 0. No progress =
# stop and log, never a crash loop. SIGTERM (scancel, preemption, the hard wall
# limit) is forwarded too, so training checkpoints, but the job never resubmits
# after it: scancel stops the arm. Rerun the stage launcher to continue.
set -uo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh" || { echo "cannot source common.sh from $MULTIAUX_REPO" >&2; exit 1; }

: "${ARM:?ARM must be set}" "${STAGE:?STAGE must be set}" "${OUTER_SEED:?OUTER_SEED must be set}"
LIBRARY="${LIBRARY:-}"
WEIGHTS="${WEIGHTS:-}"
MODE="${MODE:-pbrs}"
NUM_SEEDS="${NUM_SEEDS:-10}"
MAX_STEPS="${MAX_STEPS:-300000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-25000}"
EVAL_EPISODES="${EVAL_EPISODES:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50000}"
ENV_ID="${ENV_ID:-Walker2d-v5}"
RESUBMITS_LEFT="${RESUBMITS_LEFT:-3}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
# What the submitter asked for; passed on unchanged when this job resubmits itself.
REQUIRE_GPU_ARG="${REQUIRE_GPU:-auto}"

ma_is_name "$ARM" || ma_die "bad ARM: $ARM"
ma_is_name "$STAGE" || ma_die "bad STAGE: $STAGE"
for v in OUTER_SEED NUM_SEEDS MAX_STEPS EVAL_INTERVAL EVAL_EPISODES CHECKPOINT_INTERVAL RESUBMITS_LEFT; do
    ma_is_uint "${!v}" || ma_die "$v=${!v} is not a non-negative integer"
done
[ "$NUM_SEEDS" -ge 1 ] && [ "$EVAL_INTERVAL" -ge 1 ] && [ "$MAX_STEPS" -ge 1 ] || ma_die "NUM_SEEDS, EVAL_INTERVAL and MAX_STEPS must be >= 1"
if [ $(( OUTER_SEED % NUM_SEEDS )) -ne 0 ]; then
    ma_die "OUTER_SEED=$OUTER_SEED is not a multiple of NUM_SEEDS=$NUM_SEEDS: inner seeds are OUTER_SEED+i, so replicates would share agent seeds"
fi
case "$MODE" in pbrs|bonus) ;; *) ma_die "MODE=$MODE (expected pbrs or bonus)" ;; esac
case "$REQUIRE_GPU_ARG" in auto|0|1) ;; *) ma_die "REQUIRE_GPU=$REQUIRE_GPU_ARG (expected auto, 0 or 1)" ;; esac
RUN_DIR=$(ma_run_dir "$STAGE" "$ARM" "$OUTER_SEED")
JOB_NAME=$(ma_job_name "$STAGE" "$ARM" "$OUTER_SEED")
if [ -n "$LIBRARY" ]; then
    # A started run (run.env written) trains from its frozen copy, so only a first
    # start needs the source.
    [ -f "$LIBRARY" ] || { [ -f "$RUN_DIR/library.json" ] && [ -f "$RUN_DIR/run.env" ]; } \
        || ma_die "LIBRARY=$LIBRARY does not exist"
    if [ -z "$WEIGHTS" ]; then
        [ -n "${TOTAL:-}" ] || ma_die "LIBRARY is set but neither WEIGHTS nor TOTAL is: refusing to guess the shaping scale"
        WEIGHTS="equal:$TOTAL"
    fi
elif [ -n "$WEIGHTS" ]; then
    ma_die "WEIGHTS=$WEIGHTS given without a LIBRARY (a control arm takes neither)"
fi

JOB_ID="${SLURM_JOB_ID:-local}"
mkdir -p "$RUN_DIR" "$MULTIAUX_LOGS"
log() { echo "[arm $(date '+%F %T')] $*"; echo "$(date '+%F %T') job=$JOB_ID $*" >> "$RUN_DIR/history.log"; }
fail() { log "ERROR: $*"; exit 1; }

# Step of the newest checkpoint; 0 when there is none or checkpoints/latest is
# unreadable (an empty step would make the progress test below error out and
# resubmit after a crash).
ckpt_step() {
    local p="$RUN_DIR/checkpoints/latest" step=""
    [ -f "$p" ] && step=$(sed -E 's/step_0*([0-9]+)/\1/' "$p" | tr -d '\n')
    if ma_is_uint "$step"; then echo "$step"; else echo 0; fi
}

# Seconds left in this job's allocation, or nothing when it cannot be told.
# squeue %L first ([D-]HH:MM:SS, MM:SS or SS); then scontrol's EndTime.
remaining_seconds() {
    local left end end_s d=0 h=0 m=0 s=0
    if [ -z "${SLURM_JOB_ID:-}" ]; then echo "${LOCAL_RUNTIME_S:-86400}"; return; fi
    left=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | tr -d ' \n')
    if [[ "$left" =~ ^([0-9]+-)?[0-9]+(:[0-9]+){0,2}$ ]]; then
        if [[ "$left" == *-* ]]; then d=${left%%-*}; left=${left#*-}; fi
        IFS=: read -r -a parts <<< "$left"
        case ${#parts[@]} in
            3) h=${parts[0]}; m=${parts[1]}; s=${parts[2]} ;;
            2) m=${parts[0]}; s=${parts[1]} ;;
            1) s=${parts[0]} ;;
        esac
        echo $(( 10#$d * 86400 + 10#$h * 3600 + 10#$m * 60 + 10#$s ))
        return
    fi
    end=$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | grep -o 'EndTime=[^ ]*' | head -1 | cut -d= -f2)
    if [ -n "$end" ] && end_s=$(date -d "$end" +%s 2>/dev/null); then
        echo $(( end_s - $(date +%s) ))
    fi
}

log "start $JOB_NAME on $(hostname), run_dir=$RUN_DIR, checkpoint step=$(ckpt_step), resubmits left=$RESUBMITS_LEFT"

# ---- run identity (checked before anything else, DONE runs included) --------
LIB_COPY=""
LIB_SHA=""
if [ -n "$LIBRARY" ]; then
    LIB_COPY="$RUN_DIR/library.json"
    if [ -f "$LIB_COPY" ] && [ -f "$RUN_DIR/run.env" ]; then
        # A started run trains with its frozen copy; the identity check below
        # compares the copy's sha with run.env's LIB_SHA. The source only gets a
        # warning when it moved or changed.
        LIB_SHA=$(sha256sum "$LIB_COPY" | cut -d' ' -f1)
        if [ ! -f "$LIBRARY" ]; then
            log "WARNING: $LIBRARY no longer exists; training continues from the frozen copy $LIB_COPY (sha $LIB_SHA)"
        else
            SRC_SHA=$(sha256sum "$LIBRARY" | cut -d' ' -f1)
            [ "$SRC_SHA" = "$LIB_SHA" ] || log "WARNING: $LIBRARY changed since this run started (sha $SRC_SHA, run uses $LIB_SHA); training continues from the frozen copy"
        fi
    else
        # First start (or one that died before writing run.env): freeze the source.
        cp "$LIBRARY" "$LIB_COPY.tmp" && mv "$LIB_COPY.tmp" "$LIB_COPY" || fail "cannot copy $LIBRARY"
        LIB_SHA=$(sha256sum "$LIB_COPY" | cut -d' ' -f1)
    fi
fi

AUX_MODE="${LIBRARY:+$MODE}"   # a control has no shaping mode
IDENTITY=$(
    for k in ARM STAGE ENV_ID LIBRARY LIB_SHA WEIGHTS AUX_MODE OUTER_SEED NUM_SEEDS MAX_STEPS \
             EVAL_INTERVAL EVAL_EPISODES CHECKPOINT_INTERVAL EXTRA_OVERRIDES; do
        printf '%s=%q\n' "$k" "${!k}"
    done
)
GIT_COMMIT=$(git -C "$MULTIAUX_REPO" rev-parse HEAD 2>/dev/null || echo unknown)
GIT_DIRTY=$(git -C "$MULTIAUX_REPO" status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')
if [ -f "$RUN_DIR/run.env" ]; then
    OLD_IDENTITY=$(sed -n '/^# identity begin/,/^# identity end/p' "$RUN_DIR/run.env" | grep -v '^#')
    if [ "$OLD_IDENTITY" != "$IDENTITY" ]; then
        log "run.env identity differs from this job's settings:"
        diff <(echo "$OLD_IDENTITY") <(echo "$IDENTITY") | tee -a "$RUN_DIR/history.log"
        fail "settings changed for an existing run; use a new ARM name or delete $RUN_DIR"
    fi
    OLD_COMMIT=$(sed -n 's/^GIT_COMMIT=//p' "$RUN_DIR/run.env" | head -1)
    [ "$OLD_COMMIT" = "$GIT_COMMIT" ] || log "WARNING: repo is at $GIT_COMMIT, run started at $OLD_COMMIT (code changed mid-run)"
else
    {
        echo "# multi-aux arm settings, written by train_arm.sbatch $(date '+%F %T') job $JOB_ID"
        echo "# identity begin (must match on every restart)"
        echo "$IDENTITY"
        echo "# identity end"
        printf '%s=%q\n' GIT_COMMIT "$GIT_COMMIT" GIT_DIRTY_FILES "$GIT_DIRTY" \
            LIBRARY_COPY "$LIB_COPY" RUN_DIR "$RUN_DIR" JOB_NAME "$JOB_NAME" \
            SEEDS "$OUTER_SEED..$(( OUTER_SEED + NUM_SEEDS - 1 ))"
    } > "$RUN_DIR/run.env.tmp" && mv "$RUN_DIR/run.env.tmp" "$RUN_DIR/run.env"
fi

if [ -f "$RUN_DIR/DONE" ]; then
    log "DONE already present, nothing to do"
    exit 0
fi

# Two jobs writing one run dir would corrupt its checkpoints.
if [ -n "${SLURM_JOB_ID:-}" ]; then
    OTHERS=$(squeue -h -u "$USER" -n "$JOB_NAME" -t RUNNING -o %i 2>/dev/null | grep -vx "$SLURM_JOB_ID" | tr '\n' ' ')
    [ -n "${OTHERS// /}" ] && fail "job(s) $OTHERS already training $RUN_DIR"
fi
log "commit $GIT_COMMIT (dirty files: $GIT_DIRTY) library=${LIBRARY:-none} weights=${WEIGHTS:-none} mode=${AUX_MODE:-none}"

# ---- environment --------------------------------------------------------------
if command -v module >/dev/null 2>&1; then module load cuda 2>/dev/null || true; fi
GPU_VISIBLE=0
nvidia-smi -L >/dev/null 2>&1 && GPU_VISIBLE=1
GPU_ALLOCATED=0
ma_gpu_allocated && GPU_ALLOCATED=1
# A JAX_PLATFORMS=cpu exported on the login node (env.sh does that there) must
# not push a GPU job onto the CPU.
{ [ "$GPU_VISIBLE" = 1 ] || [ "$GPU_ALLOCATED" = 1 ]; } && unset JAX_PLATFORMS
export XQC_REPO="$MULTIAUX_REPO"
set +u
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/sota/XQC/pace/env.sh" || fail "env.sh failed"
set -u
[ -n "${XQC_CODE:-}" ] && [ -f "$XQC_CODE/train_xqc.py" ] || fail "XQC_CODE not set by env.sh"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

# Only this arm's library may shape training; nothing inherited from the shell.
unset LLMGE_AUX_REWARD_CACHE LLMGE_AUX_REWARD_LAM LLMGE_AUX_REWARD_ANNEAL LLMGE_AUX_REWARD_CENTER \
      LLMGE_AUX_REWARD_PBRS LLMGE_AUX_REWARD_PBRS_GAMMA LLMGE_AUX_GAMMA
if [ -n "$LIBRARY" ]; then
    export LLMGE_AUX_LIBRARY="$LIB_COPY" LLMGE_AUX_WEIGHTS="$WEIGHTS" LLMGE_AUX_MODE="$MODE"
else
    unset LLMGE_AUX_LIBRARY LLMGE_AUX_WEIGHTS LLMGE_AUX_MODE
fi
if [ "$REQUIRE_GPU_ARG" = auto ]; then
    REQUIRE_GPU=$(( GPU_ALLOCATED || GPU_VISIBLE ))
else
    REQUIRE_GPU="$REQUIRE_GPU_ARG"
fi
log "REQUIRE_GPU=$REQUIRE_GPU_ARG -> $REQUIRE_GPU (Slurm GPU allocation: $GPU_ALLOCATED, nvidia-smi sees a GPU: $GPU_VISIBLE)"
export NUM_SEEDS REQUIRE_GPU PYTHONUNBUFFERED=1

cd "$XQC_CODE" || fail "cannot cd to $XQC_CODE"
# Preflight: the library loads as the training env will load it, every seed's
# weights parse, and JAX sees the GPU. Seconds, and a misconfigured arm never
# queues for a full allocation only to train unshaped or on the CPU.
python - <<'PY' 2>&1 | tee -a "$RUN_DIR/history.log"
import os, sys
n = int(os.environ["NUM_SEEDS"])
lib = os.environ.get("LLMGE_AUX_LIBRARY")
if lib:
    from xqc.envs import multi_aux as ma
    mode = os.environ["LLMGE_AUX_MODE"]
    _, comps = ma.load_library(lib, state_only=(mode == "pbrs"))
    names = [c.name for c in comps]
    for i in range(n):
        w = ma.parse_weights(os.environ["LLMGE_AUX_WEIGHTS"], names, i)
        print(f"[preflight] seed {i}: " + ", ".join(f"{k}={v:g}" for k, v in zip(names, w))
              + f"  (total {w.sum():g})")
else:
    print("[preflight] control: no aux library")
if os.environ.get("REQUIRE_GPU") == "1":
    import jax
    backend = jax.default_backend()
    gpus = [d for d in jax.devices() if getattr(d, "platform", None) == "gpu"]
    if backend != "gpu" or not gpus:
        sys.exit(f"[preflight] JAX backend is {backend!r} with no GPU device although a GPU was allocated "
                 f"(JAX_PLATFORMS={os.environ.get('JAX_PLATFORMS')!r}; an AMD node or a broken CUDA install?)")
    print(f"[preflight] JAX backend {backend}: {gpus}")
print("[preflight] ok")
PY
[ "${PIPESTATUS[0]}" -eq 0 ] || fail "preflight failed (see above)"

# ---- train ---------------------------------------------------------------------
STEP_BEFORE=$(ckpt_step)
LEFT=$(remaining_seconds)
OVERRIDES=(
    "env=$ENV_ID" "seed=$OUTER_SEED" "num_seeds=$NUM_SEEDS" "max_steps=$MAX_STEPS"
    "eval_interval=$EVAL_INTERVAL" "eval_episodes=$EVAL_EPISODES" "run_dir=$RUN_DIR"
    "checkpoint_interval=$CHECKPOINT_INTERVAL" keep_checkpoints=1 save_replay_buffer=true resume=auto
    final_descriptors=true final_checkpoint=false save_actor=true
)
if [ -n "$LEFT" ]; then
    # Fallback only: stop 120 s before the wall limit even if USR1 never arrives.
    OVERRIDES+=("max_runtime_s=$(( LEFT > 180 ? LEFT - 120 : 60 ))")
else
    log "WARNING: neither squeue nor scontrol gave the time left; no max_runtime_s, relying on USR1 to stop before the wall limit"
fi
read -r -a EXTRA <<< "$EXTRA_OVERRIDES"

# Traps go in before python starts, so no signal can arrive unhandled.
PID=""
GOT_TERM=0
forward() {
    [ "$1" = TERM ] && GOT_TERM=1
    log "received $1, forwarding to python pid ${PID:-<not started>}"
    [ -n "$PID" ] && kill -"$1" "$PID" 2>/dev/null
}
trap 'forward USR1' USR1
trap 'forward TERM' TERM

log "train_xqc.py ${OVERRIDES[*]} ${EXTRA[*]}"
python -u train_xqc.py "${OVERRIDES[@]}" "${EXTRA[@]}" &
PID=$!

# `wait` returns early (status > 128) when a trapped signal arrives; keep
# waiting until the Python process has really exited.
while true; do
    wait "$PID"
    RC=$?
    kill -0 "$PID" 2>/dev/null || break
done
trap - USR1 TERM

STEP_AFTER=$(ckpt_step)
log "python exited rc=$RC, checkpoint step $STEP_BEFORE -> $STEP_AFTER"

if [ -f "$RUN_DIR/DONE" ]; then
    log "run finished"
    if [ "${KEEP_CHECKPOINTS_AFTER_DONE:-0}" != 1 ] && [ -f "$RUN_DIR/actor.pkl" ] && [ -d "$RUN_DIR/checkpoints" ]; then
        rm -rf "$RUN_DIR/checkpoints" && log "deleted checkpoints/ (final policy is actor.pkl)"
    fi
    exit 0
fi

if [ "$GOT_TERM" = 1 ]; then
    # scancel (or preemption, or the hard wall limit) means stop this arm.
    log "STOPPED: SIGTERM at checkpoint step $STEP_AFTER (scancel, preemption or wall limit); not resubmitting; rerun the launcher to continue."
    exit "$(( RC == 0 ? 143 : RC ))"
fi
if [ "$STEP_AFTER" -le "$STEP_BEFORE" ]; then
    log "STOPPED: no progress (rc=$RC, checkpoint still at step $STEP_BEFORE); not resubmitting. Fix the cause, then rerun the stage launcher."
    exit "$(( RC == 0 ? 1 : RC ))"
fi
if [ "$RESUBMITS_LEFT" -le 0 ]; then
    log "STOPPED: not DONE at checkpoint step $STEP_AFTER and no resubmits left; rerun the stage launcher to continue."
    exit 1
fi
if [ -z "${SLURM_JOB_ID:-}" ] || ! command -v sbatch >/dev/null 2>&1; then
    log "not under Slurm: not resubmitting (checkpoint step $STEP_AFTER)"
    exit "$RC"
fi
NEXT_LEFT=$(( RESUBMITS_LEFT - 1 ))
# REQUIRE_GPU goes on as the submitter gave it (auto stays auto): the next job
# may land on another node and must resolve it there.
# shellcheck disable=SC2086
NEXT=$(sbatch --parsable --job-name="$JOB_NAME" --output="$MULTIAUX_LOGS/%x-%j.out" \
        ${MULTIAUX_SBATCH_EXTRA:-} --export=ALL,RESUBMITS_LEFT="$NEXT_LEFT",REQUIRE_GPU="$REQUIRE_GPU_ARG" \
        "$MULTIAUX_REPO/scripts/multiaux/train_arm.sbatch")
if [ $? -ne 0 ] || [ -z "$NEXT" ]; then
    fail "resubmission failed at checkpoint step $STEP_AFTER"
fi
NEXT="${NEXT%%;*}"
echo "$NEXT" >> "$RUN_DIR/jobs.txt"
ma_record_job "$MULTIAUX_ROOT/$STAGE" "$NEXT" "$ARM seed$OUTER_SEED resubmitted by $JOB_ID (resubmits left $NEXT_LEFT)"
log "resubmitted as job $NEXT (resubmits left after it: $NEXT_LEFT), resumes from step $STEP_AFTER"
exit "$RC"
