#!/bin/bash
# One arm of the archive-axes comparison: the plain LLM-GE loop on Walker2d-v5
# with XQC genes (the team's standard seed gene sota/XQC/llmge/network.py, no
# aux reward, no multi-aux weights, no VLM), with the MAP-Elites archive indexed
# by the arm's two axes. Protocol: scripts/multiaux/AXES.md, "Evolution runs".
#
#   scripts/multiaux/launch_axes_run.sh ARM RUN_NAME N_SERVER_JOBS N_CONTROLLER_JOBS [CONTROLLER_TIME]
#
# ARM is an arm of scripts/multiaux/axes_selected.json, or "baseline":
#   baseline   foot_contact_0 x foot_contact_1, both over [0, 1] (today's axes)
#   vlm        stance_knee_crouch x touchdown_foot_placement
#   text       vertical_bounce x torso_pitch_oscillation
# The ranges (lo, hi) of vlm / text come from that file.
#
# WHAT DIFFERS BETWEEN ARMS: only LLMGE_MAP_DESCRIPTORS, i.e. which two results
# columns index the archive and over which range. That changes which genes
# survive as elites and so which parents later generations are drawn from.
# Everything else is the same for every arm: seed gene, prompts, operators,
# LLM, grid resolution, population, generations, training budget and seeds per
# gene, evaluation. Every gene of every arm logs all measures (foot contact,
# the four new axes, the 12 panel_ measures), so afterwards any arm's genes can
# be re-binned on any other arm's axes (src/axis_discovery.py runs).
#
# RUN_NAME is a directory of the repo checkout ($MULTIAUX_REPO/RUN_NAME), as for
# every scripts/llmge_chain.sh run; use one name per arm (and per repetition).
# This script
#   1. reads the arm's axes and builds LLMGE_MAP_DESCRIPTORS="name:lo:hi,name:lo:hi"
#   2. refuses while any job id in RUN/chain_jobs.txt is still queued or running
#   3. writes the settings below to RUN/axes_run.env; a relaunch of an existing
#      RUN_NAME must give exactly the same ones (else: pick a new RUN_NAME)
#   4. exports them and calls scripts/llmge_chain.sh (N_SERVER_JOBS LLM-server
#      jobs of 8 h on 2 GPUs, N_CONTROLLER_JOBS controller jobs on ice-cpu; the
#      controller submits one CPU job per LLM edit and one 1-GPU job per gene)
# All arms can share one LLM server chain (the server is found through the
# checkout's hostname.log): launch the first arm with N_SERVER_JOBS > 0, the
# others with N_SERVER_JOBS=0 and LLMGE_AFTER_SERVER=<first server job id>.
#
# Settings, the same default for every arm (override by exporting; all of them
# are part of the run's identity in axes_run.env):
#   LLMGE_MAP_BINS (10)           bins per axis: 100 cells, so fills are comparable
#                                 at a few hundred genes (the standard grid is 32 x 32)
#   LLMGE_POP_SIZE (10)           genes per generation
#   LLMGE_NUM_GENERATIONS (31)    generation 0 (the seed population) + 30 -> 310 genes
#   MUJOCO_TOTAL_TIMESTEPS (0)    0 = no step budget: the run ends after
#                                 LLMGE_NUM_GENERATIONS (with a budget it would end
#                                 on trained genes instead and ignore the generations)
#   XQC_EVAL_TIMESTEPS (100000)   training steps per gene and seed (run_options.py default)
#   XQC_EVAL_SEEDS (3)            seeds per gene, trained together
#   MUJOCO_EVAL_EPISODES (10)     evaluation episodes per seed
#   USE_LLM_EMITTERS (0)          0 = parents uniform from the archive. With 1 the
#                                 axes are also named in the allocator / directional
#                                 prompts, so arms would differ in their prompts too
#   LLMGE_FIX_CROSSOVER (1)  LLM_MAX_NEW_TOKENS (1648)
# Fixed: LLMGE_ROBOT=walker2d LLMGE_SEED=xqc LLMGE_MIGRATION_GEN=0, no VLM, no
# multi-aux, no Pareto fronts, no sliding boundaries. Seeds: every gene trains with XQC seed 0
# (train_xqc_gene.py) and is evaluated on fixed reset seeds, in every arm. The
# controller's own choices (parents, which operator, LLM sampling) are not
# seeded, and must not be: gene ids are drawn from the same generator, so equal
# seeds would make arms overwrite each other's genes.
# Not part of the identity (may change between relaunches):
#   LLMGE_GENE_TIME (3:00:00)     time limit of a gene job (1:30:00 timed out 8 of 83
#                                 genes in the matched MESB runs)
#   LLMGE_EXCLUDE_NODES, LLMGE_AFTER_SERVER, LLM_SERVER_READY_TIMEOUT   see llmge_chain.sh
#   AXES_FILE                     default $MULTIAUX_REPO/scripts/multiaux/axes_selected.json
#   DRY_RUN=1                     print the settings, write and submit nothing
# Job ids: RUN/chain_jobs.txt (llmge_chain.sh) and $MULTIAUX_ROOT/axes_runs/jobs.txt.
# Progress: scripts/multiaux/axes_status.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

[ $# -ge 4 ] || { sed -n '2,67p' "$0"; exit 1; }
ARM="$1"; RUN_NAME="$2"; N_SERVER="$3"; N_CONTROLLER="$4"; CTIME="${5:-}"
ma_is_name "$ARM" || ma_die "bad arm name: $ARM"
ma_is_name "$RUN_NAME" || ma_die "bad run name: $RUN_NAME"
ma_is_uint "$N_SERVER" && ma_is_uint "$N_CONTROLLER" || ma_die "job counts must be integers"

grep -qs LLMGE_MAP_DESCRIPTORS "$MULTIAUX_REPO/src/cfg/run_options.py" \
    || ma_die "this checkout's controller does not read LLMGE_MAP_DESCRIPTORS; every arm would use foot contact"
[ -f "$MULTIAUX_REPO/sota/XQC/behavior_axes.py" ] \
    || ma_die "sota/XQC/behavior_axes.py missing in $MULTIAUX_REPO: genes would not log the new axes"

AXES_FILE="${AXES_FILE:-$MULTIAUX_REPO/scripts/multiaux/axes_selected.json}"
if [ "$ARM" = baseline ]; then
    DESCRIPTORS="foot_contact_0:0.0:1.0,foot_contact_1:0.0:1.0"
else
    [ -f "$AXES_FILE" ] || ma_die "AXES_FILE=$AXES_FILE does not exist"
    # repr() keeps every digit: the grid must be exactly the file's ranges.
    DESCRIPTORS=$(python3 - "$AXES_FILE" "$ARM" <<'PY'
import json, math, sys
arms = json.load(open(sys.argv[1]))["arms"]
if sys.argv[2] not in arms:
    sys.exit(f"arm {sys.argv[2]!r} is not in {sys.argv[1]} (arms: baseline, {', '.join(arms)})")
axes = arms[sys.argv[2]]
if len(axes) != 2:
    sys.exit(f"arm {sys.argv[2]!r} has {len(axes)} axes, need 2")
for a in axes:
    lo, hi = float(a["lo"]), float(a["hi"])
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
        sys.exit(f"axis {a['name']}: bad range [{lo}, {hi}]")
print(",".join(f"{a['name']}:{float(a['lo'])!r}:{float(a['hi'])!r}" for a in axes))
PY
    ) || ma_die "cannot read the axes of arm $ARM"
fi

# Nothing from this shell may shape a gene's reward, move its training off the
# GPU, or switch the archive type: clear before setting.
unset JAX_PLATFORMS VIRTUAL_ENV LLMGE_ALGO LLMGE_ARCHIVE LLMGE_SEED_NETWORK MUJOCO_ENV_ID \
      LLMGE_AUX_LIBRARY LLMGE_AUX_WEIGHTS LLMGE_AUX_MODE LLMGE_AUX_GAMMA LLMGE_AUX_INIT_TOTAL \
      LLMGE_AUX_WEIGHT_SIGMA LLMGE_AUX_REWARD_CACHE LLMGE_AUX_REWARD_LAM LLMGE_RUN
export LLMGE_ROBOT=walker2d LLMGE_SEED=xqc LLMGE_USE_VLM=0 LLMGE_MULTI_AUX=0 \
       LLMGE_PARETO_FRONT_PER_CELL=0 LLMGE_SLIDING_BOUNDARIES=0
export LLMGE_MAP_DESCRIPTORS="$DESCRIPTORS"
export LLMGE_MAP_BINS="${LLMGE_MAP_BINS:-10}"
export LLMGE_POP_SIZE="${LLMGE_POP_SIZE:-10}"
export LLMGE_NUM_GENERATIONS="${LLMGE_NUM_GENERATIONS:-31}"
export MUJOCO_TOTAL_TIMESTEPS="${MUJOCO_TOTAL_TIMESTEPS:-0}"
export XQC_EVAL_TIMESTEPS="${XQC_EVAL_TIMESTEPS:-100000}" XQC_EVAL_SEEDS="${XQC_EVAL_SEEDS:-3}"
export MUJOCO_EVAL_EPISODES="${MUJOCO_EVAL_EPISODES:-10}"
export USE_LLM_EMITTERS="${USE_LLM_EMITTERS:-0}"
export LLMGE_FIX_CROSSOVER="${LLMGE_FIX_CROSSOVER:-1}"
export LLM_MAX_NEW_TOKENS="${LLM_MAX_NEW_TOKENS:-1648}"
export LLMGE_MIGRATION_GEN=0    # chained controllers resume from checkpoints
export LLMGE_GENE_TIME="${LLMGE_GENE_TIME:-3:00:00}"
IDENTITY_KEYS=(LLMGE_MAP_DESCRIPTORS LLMGE_MAP_BINS LLMGE_POP_SIZE LLMGE_NUM_GENERATIONS
               MUJOCO_TOTAL_TIMESTEPS XQC_EVAL_TIMESTEPS XQC_EVAL_SEEDS MUJOCO_EVAL_EPISODES
               USE_LLM_EMITTERS LLMGE_FIX_CROSSOVER LLM_MAX_NEW_TOKENS LLMGE_MIGRATION_GEN
               LLMGE_ROBOT LLMGE_SEED LLMGE_USE_VLM LLMGE_MULTI_AUX LLMGE_PARETO_FRONT_PER_CELL
               LLMGE_SLIDING_BOUNDARIES)
for k in LLMGE_MAP_BINS LLMGE_POP_SIZE LLMGE_NUM_GENERATIONS MUJOCO_TOTAL_TIMESTEPS \
         XQC_EVAL_TIMESTEPS XQC_EVAL_SEEDS MUJOCO_EVAL_EPISODES; do
    ma_is_uint "${!k}" || ma_die "$k=${!k}: expected a whole number"
done
IDENTITY=$(printf 'ARM=%q\n' "$ARM"; for k in "${IDENTITY_KEYS[@]}"; do printf '%s=%q\n' "$k" "${!k}"; done)
# The controller and the gene jobs must accept these options; fail here, not in the queue.
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import run_options as o; print(o.describe_run_options())' \
    "$MULTIAUX_REPO/src/cfg" >/dev/null || ma_die "src/cfg/run_options.py rejects these settings"

RUN_DIR="$MULTIAUX_REPO/$RUN_NAME"
ENV_FILE="$RUN_DIR/axes_run.env"
if [ -f "$ENV_FILE" ]; then
    OLD=$(sed -n '/^# identity begin/,/^# identity end/p' "$ENV_FILE" | grep -v '^#' || true)
    if [ "$OLD" != "$IDENTITY" ]; then
        diff <(echo "$OLD") <(echo "$IDENTITY") >&2 || true
        ma_die "$RUN_NAME was started with other settings (< $ENV_FILE, > this launch); pick a new RUN_NAME"
    fi
elif [ -e "$RUN_DIR" ] && [ -n "$(ls -A "$RUN_DIR" 2>/dev/null)" ]; then
    ma_die "$RUN_DIR exists and is not an axes run (no axes_run.env); pick a new RUN_NAME"
fi
# Idempotent relaunch: never a second chain while one of this run's jobs lives.
if [ -f "$RUN_DIR/chain_jobs.txt" ]; then
    RECORDED=$(sed -n 's/^\(servers\|controllers\):[[:space:]]*//p' "$RUN_DIR/chain_jobs.txt" | tr -s ' \n' ' ')
    if [ -n "${RECORDED// /}" ]; then
        # shellcheck disable=SC2086
        LIVE=$(ma_still_active $RECORDED) || ma_die "squeue failed: cannot tell whether $RUN_NAME's jobs ($RUN_DIR/chain_jobs.txt) are still running"
        [ -z "$LIVE" ] || ma_die "$RUN_NAME still has queued or running jobs: $LIVE (from $RUN_DIR/chain_jobs.txt); scancel them or wait before relaunching"
    fi
fi

echo "[axes] arm $ARM, run $RUN_NAME: $N_SERVER server job(s), $N_CONTROLLER controller job(s)"
echo "$IDENTITY" | sed 's/^/[axes]   /'
echo "[axes]   LLMGE_GENE_TIME=$LLMGE_GENE_TIME (not part of the identity)"
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[axes] DRY RUN: nothing written, nothing submitted"
    exit 0
fi

mkdir -p "$RUN_DIR" "$MULTIAUX_ROOT/axes_runs"
if [ ! -f "$ENV_FILE" ]; then
    {
        echo "# archive-axes run, written by launch_axes_run.sh $(date '+%F %T')"
        echo "# identity begin (a relaunch of this run name must match)"
        echo "$IDENTITY"
        echo "# identity end"
    } > "$ENV_FILE.tmp" && mv "$ENV_FILE.tmp" "$ENV_FILE"
fi
{
    echo "# launch $(date '+%F %T') commit $(git -C "$MULTIAUX_REPO" rev-parse HEAD) servers=$N_SERVER" \
         "controllers=$N_CONTROLLER controller_time=${CTIME:-default} LLMGE_GENE_TIME=$LLMGE_GENE_TIME" \
         "AXES_FILE=$AXES_FILE LLMGE_AFTER_SERVER=${LLMGE_AFTER_SERVER:-}"
} >> "$ENV_FILE"

OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT
bash "$MULTIAUX_REPO/scripts/llmge_chain.sh" "$RUN_NAME" "$N_SERVER" "$N_CONTROLLER" ${CTIME:+"$CTIME"} | tee "$OUT"
grep -E '^(servers|controllers):' "$OUT" | while read -r line; do
    ma_record_job "$MULTIAUX_ROOT/axes_runs" "-" "$RUN_NAME arm=$ARM $line"
done
echo "[axes] run dir $RUN_DIR; settings in $ENV_FILE; progress: scripts/multiaux/axes_status.sh $RUN_NAME"
