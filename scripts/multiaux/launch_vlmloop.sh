#!/bin/bash
# One arm of the VLM-in-the-loop comparison (scripts/multiaux/VLMLOOP.md): the
# LLM-GE loop on Walker2d-v5 with XQC genes (run_improved.py, the team's seed
# gene sota/XQC/llmge/network.py, foot-contact MAP-Elites archive, no reward
# shaping), with Claude as the LLM through the request spool.
#
#   scripts/multiaux/launch_vlmloop.sh ARM RUN_NAME N_CONTROLLER_JOBS [CONTROLLER_TIME]
#
# ARM:
#   text   gene-scope mutation, no evidence: the model sees the gene's settings only
#   vlm    the same prompt plus evidence about the parent: its learning-curve plot
#          and 16 frames each of its best and worst seed (src/mutation_evidence.py)
# WHAT DIFFERS BETWEEN ARMS: only LLMGE_MUTATION_EVIDENCE. Same model, same
# prompts and rules, same operators (crossover is text-only in both), same
# archive, population, training budget, seeds; every gene job films its best
# and worst seed in both arms (LLMGE_GENE_CAPTURE=1), so jobs cost the same.
#
# FROM_RUN=<run name>: start from that run's generation 0 instead of creating
# one (its checkpoint_gen_0.pkl, global_gen_0.pkl and logs are copied into the
# new run, which then resumes at generation 1). This is how two arms get the
# same starting population. Generation 0 itself has no trained parents, so it
# is created the same way in every arm: launch it once as
#   LLMGE_NUM_GENERATIONS=1 scripts/multiaux/launch_vlmloop.sh text vl_gen0 1
#
# The LLM: no server job. scripts/multiaux/llm_sidecar.py must be running on a
# machine with the claude CLI and ssh access, pointed at LLMGE_LLM_SPOOL
# (default $MULTIAUX_ROOT/spool).
#
# Settings, the same default for every arm (override by exporting; all part of
# the run's identity in RUN/axes_run.env, checked on relaunch):
#   LLMGE_MAP_BINS (10)  LLMGE_POP_SIZE (10)  LLMGE_NUM_GENERATIONS (9: generation 0 + 8)
#   XQC_EVAL_TIMESTEPS (100000)  XQC_EVAL_SEEDS (10)  MUJOCO_EVAL_EPISODES (10)
#   XQC_GENE_EVAL_INTERVAL (12500: points of the learning curves)
#   USE_LLM_EMITTERS (0)  LLMGE_FIX_CROSSOVER (1)  MUJOCO_TOTAL_TIMESTEPS (0)
#   LLMGE_CROSSOVER_PROB (0.35, the team's value; 0 = mutation-only)
#   LLMGE_EVIDENCE_REFERENCE (empty: gene id whose seeds are the grey lines of the evidence plot)
#   LLMGE_EVIDENCE_BELOW (empty: the vlm arm shows evidence only for parents scoring below this return)
#   LLMGE_EVIDENCE_PARTS (plot,frames: what the evidence holds besides the score; default,table = text only)
# Not part of the identity: LLMGE_GENE_TIME (2:30:00), LLMGE_GENE_CONSTRAINT (sbatch -C of the
# gene jobs, e.g. HX00 for the H100/H200 nodes; unset: the template's nvidia-gpu),
# LLMGE_GENE_CPUS (4: cores per gene job; the template asks for 12, which a 10-seed gene does not need),
# LLMGE_EXCLUDE_NODES, DRY_RUN=1.
# Progress: scripts/multiaux/axes_status.sh RUN_NAME.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

[ $# -ge 3 ] || { sed -n '2,36p' "$0"; exit 1; }
ARM="$1"; RUN_NAME="$2"; N_CONTROLLER="$3"; CTIME="${4:-}"
case "$ARM" in text) EVIDENCE=none ;; vlm) EVIDENCE=vlm ;; *) ma_die "ARM must be text or vlm, not $ARM" ;; esac
ma_is_name "$RUN_NAME" || ma_die "bad run name: $RUN_NAME"
ma_is_uint "$N_CONTROLLER" || ma_die "N_CONTROLLER_JOBS must be an integer"
FROM_RUN="${FROM_RUN:-}"
[ -z "$FROM_RUN" ] || ma_is_name "$FROM_RUN" || ma_die "bad FROM_RUN: $FROM_RUN"

grep -qs LLMGE_MUTATION_EVIDENCE "$MULTIAUX_REPO/src/cfg/run_options.py" \
    || ma_die "this checkout's run options do not know LLMGE_MUTATION_EVIDENCE"

unset JAX_PLATFORMS VIRTUAL_ENV LLMGE_ALGO LLMGE_ARCHIVE LLMGE_SEED_NETWORK MUJOCO_ENV_ID \
      LLMGE_AUX_LIBRARY LLMGE_AUX_WEIGHTS LLMGE_AUX_MODE LLMGE_AUX_GAMMA LLMGE_AUX_INIT_TOTAL \
      LLMGE_AUX_WEIGHT_SIGMA LLMGE_AUX_REWARD_CACHE LLMGE_AUX_REWARD_LAM LLMGE_RUN
export LLMGE_ROBOT=walker2d LLMGE_SEED=xqc LLMGE_USE_VLM=0 LLMGE_MULTI_AUX=0 \
       LLMGE_PARETO_FRONT_PER_CELL=0 LLMGE_SLIDING_BOUNDARIES=0
export LLMGE_MAP_DESCRIPTORS="foot_contact_0:0.0:1.0,foot_contact_1:0.0:1.0"
export LLMGE_MAP_BINS="${LLMGE_MAP_BINS:-10}"
export LLMGE_POP_SIZE="${LLMGE_POP_SIZE:-10}"
export LLMGE_NUM_GENERATIONS="${LLMGE_NUM_GENERATIONS:-9}"
export MUJOCO_TOTAL_TIMESTEPS="${MUJOCO_TOTAL_TIMESTEPS:-0}"
export XQC_EVAL_TIMESTEPS="${XQC_EVAL_TIMESTEPS:-100000}" XQC_EVAL_SEEDS="${XQC_EVAL_SEEDS:-10}"
export XQC_GENE_EVAL_INTERVAL="${XQC_GENE_EVAL_INTERVAL:-12500}"
export MUJOCO_EVAL_EPISODES="${MUJOCO_EVAL_EPISODES:-10}"
export USE_LLM_EMITTERS="${USE_LLM_EMITTERS:-0}"
export LLMGE_FIX_CROSSOVER="${LLMGE_FIX_CROSSOVER:-1}"
export LLMGE_CROSSOVER_PROB="${LLMGE_CROSSOVER_PROB:-0.35}"
export LLMGE_MIGRATION_GEN=0
export LLMGE_LLM_SPOOL="${LLMGE_LLM_SPOOL:-$MULTIAUX_ROOT/spool}"
export LLMGE_MUTATION_SCOPE=gene LLMGE_MUTATION_EVIDENCE="$EVIDENCE" LLMGE_GENE_CAPTURE=1
# Gene id whose seeds are drawn in grey in the evidence plot (src/mutation_evidence.py); empty = none.
export LLMGE_EVIDENCE_REFERENCE="${LLMGE_EVIDENCE_REFERENCE:-}"
# Triage: the vlm arm shows evidence only for parents scoring below this return; empty = always.
export LLMGE_EVIDENCE_BELOW="${LLMGE_EVIDENCE_BELOW:-}"
# What the evidence holds besides the score sentence (src/mutation_evidence.py PARTS).
export LLMGE_EVIDENCE_PARTS="${LLMGE_EVIDENCE_PARTS:-plot,frames}"
export LLMGE_GENE_TIME="${LLMGE_GENE_TIME:-2:30:00}"
export LLMGE_GENE_CPUS="${LLMGE_GENE_CPUS:-4}"
IDENTITY_KEYS=(LLMGE_MAP_DESCRIPTORS LLMGE_MAP_BINS LLMGE_POP_SIZE MUJOCO_TOTAL_TIMESTEPS
               XQC_EVAL_TIMESTEPS XQC_EVAL_SEEDS XQC_GENE_EVAL_INTERVAL MUJOCO_EVAL_EPISODES
               USE_LLM_EMITTERS LLMGE_FIX_CROSSOVER LLMGE_CROSSOVER_PROB LLMGE_MIGRATION_GEN LLMGE_ROBOT LLMGE_SEED
               LLMGE_USE_VLM LLMGE_MULTI_AUX LLMGE_PARETO_FRONT_PER_CELL LLMGE_SLIDING_BOUNDARIES
               LLMGE_LLM_SPOOL LLMGE_MUTATION_SCOPE LLMGE_MUTATION_EVIDENCE LLMGE_GENE_CAPTURE
               LLMGE_EVIDENCE_REFERENCE LLMGE_EVIDENCE_BELOW LLMGE_EVIDENCE_PARTS)
for k in LLMGE_MAP_BINS LLMGE_POP_SIZE LLMGE_NUM_GENERATIONS MUJOCO_TOTAL_TIMESTEPS \
         XQC_EVAL_TIMESTEPS XQC_EVAL_SEEDS XQC_GENE_EVAL_INTERVAL MUJOCO_EVAL_EPISODES; do
    ma_is_uint "${!k}" || ma_die "$k=${!k}: expected a whole number"
done
# LLMGE_NUM_GENERATIONS is not part of the identity: a run is extended by
# relaunching it with a larger value.
IDENTITY=$(printf 'ARM=%q\nFROM_RUN=%q\n' "$ARM" "$FROM_RUN"
           for k in "${IDENTITY_KEYS[@]}"; do printf '%s=%q\n' "$k" "${!k}"; done)
python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import run_options as o; print(o.describe_run_options())' \
    "$MULTIAUX_REPO/src/cfg" >/dev/null || ma_die "src/cfg/run_options.py rejects these settings"

RUN_DIR="$MULTIAUX_REPO/$RUN_NAME"
ENV_FILE="$RUN_DIR/axes_run.env"
ISLAND="island_llama3_Mujoco-XQC"
if [ -f "$ENV_FILE" ]; then
    OLD=$(sed -n '/^# identity begin/,/^# identity end/p' "$ENV_FILE" | grep -v '^#' || true)
    if [ "$OLD" != "$IDENTITY" ]; then
        diff <(echo "$OLD") <(echo "$IDENTITY") >&2 || true
        ma_die "$RUN_NAME was started with other settings (< $ENV_FILE, > this launch); pick a new RUN_NAME"
    fi
elif [ -e "$RUN_DIR" ] && [ -n "$(ls -A "$RUN_DIR" 2>/dev/null)" ]; then
    ma_die "$RUN_DIR exists and is not a run of this launcher (no axes_run.env); pick a new RUN_NAME"
fi
if [ -f "$RUN_DIR/chain_jobs.txt" ]; then
    RECORDED=$(sed -n 's/^\(servers\|controllers\):[[:space:]]*//p' "$RUN_DIR/chain_jobs.txt" | tr -s ' \n' ' ')
    if [ -n "${RECORDED// /}" ]; then
        # shellcheck disable=SC2086
        LIVE=$(ma_still_active $RECORDED) || ma_die "squeue failed: cannot tell whether $RUN_NAME's jobs are still running"
        [ -z "$LIVE" ] || ma_die "$RUN_NAME still has queued or running jobs: $LIVE; scancel them or wait before relaunching"
    fi
fi
if [ -n "$FROM_RUN" ] && [ ! -f "$ENV_FILE" ]; then
    SRC="$MULTIAUX_REPO/$FROM_RUN"
    for f in "$SRC/$ISLAND/checkpoint_gen_0.pkl" "$SRC/global_data/global_gen_0.pkl" \
             "$SRC/$ISLAND/gene_log.csv" "$SRC/$ISLAND/archive_log.csv"; do
        [ -f "$f" ] || ma_die "FROM_RUN=$FROM_RUN has no $(basename "$f"): its generation 0 is not finished"
    done
    [ ! -f "$SRC/$ISLAND/checkpoint_gen_1.pkl" ] || ma_die "FROM_RUN=$FROM_RUN went past generation 0; its logs would be copied with later generations"
fi

echo "[vlmloop] arm $ARM, run $RUN_NAME: $N_CONTROLLER controller job(s), generations 0..$((LLMGE_NUM_GENERATIONS - 1))${FROM_RUN:+, generation 0 from $FROM_RUN}"
echo "$IDENTITY" | sed 's/^/[vlmloop]   /'
echo "[vlmloop]   LLMGE_NUM_GENERATIONS=$LLMGE_NUM_GENERATIONS LLMGE_GENE_TIME=$LLMGE_GENE_TIME LLMGE_GENE_CONSTRAINT=${LLMGE_GENE_CONSTRAINT:-} (not part of the identity)"
if [ "${DRY_RUN:-0}" = 1 ]; then
    echo "[vlmloop] DRY RUN: nothing written, nothing submitted"
    exit 0
fi

mkdir -p "$RUN_DIR" "$MULTIAUX_ROOT/vlmloop" "$LLMGE_LLM_SPOOL/requests" "$LLMGE_LLM_SPOOL/responses"
if [ ! -f "$ENV_FILE" ]; then
    if [ -n "$FROM_RUN" ]; then
        mkdir -p "$RUN_DIR/$ISLAND" "$RUN_DIR/global_data"
        cp "$SRC/$ISLAND/checkpoint_gen_0.pkl" "$SRC/$ISLAND/gene_log.csv" "$SRC/$ISLAND/archive_log.csv" "$RUN_DIR/$ISLAND/"
        cp "$SRC/global_data/global_gen_0.pkl" "$RUN_DIR/global_data/"
        echo "[vlmloop] copied generation 0 of $FROM_RUN"
    fi
    {
        echo "# VLM-loop run, written by launch_vlmloop.sh $(date '+%F %T')"
        echo "# identity begin (a relaunch of this run name must match)"
        echo "$IDENTITY"
        echo "# identity end"
    } > "$ENV_FILE.tmp" && mv "$ENV_FILE.tmp" "$ENV_FILE"
fi
echo "# launch $(date '+%F %T') commit $(git -C "$MULTIAUX_REPO" rev-parse HEAD) controllers=$N_CONTROLLER" \
     "controller_time=${CTIME:-default} LLMGE_NUM_GENERATIONS=$LLMGE_NUM_GENERATIONS LLMGE_GENE_TIME=$LLMGE_GENE_TIME" \
     "LLMGE_GENE_CONSTRAINT=${LLMGE_GENE_CONSTRAINT:-}" >> "$ENV_FILE"

OUT=$(mktemp)
trap 'rm -f "$OUT"' EXIT
bash "$MULTIAUX_REPO/scripts/llmge_chain.sh" "$RUN_NAME" 0 "$N_CONTROLLER" ${CTIME:+"$CTIME"} | tee "$OUT"
grep -E '^(servers|controllers):' "$OUT" | while read -r line; do
    ma_record_job "$MULTIAUX_ROOT/vlmloop" "-" "$RUN_NAME arm=$ARM $line"
done
echo "[vlmloop] run dir $RUN_DIR; settings in $ENV_FILE; progress: scripts/multiaux/axes_status.sh $RUN_NAME"
