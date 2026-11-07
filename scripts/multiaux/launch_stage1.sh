#!/bin/bash
# Stage 1 (library emission ablation): select parents, capture their rollouts,
# then emit libraries in four modes and analyze them.
#
#   scripts/multiaux/launch_stage1.sh [--dry-run]   (--dry-run still selects parents, submits nothing)
#
# 1. select_parents.py on the login node -> $MULTIAUX_ROOT/stage1/parents.{txt,json},
#    fitness_map.json (kept on relaunch, so parents never change under a running
#    stage; RESELECT=1 picks again)
# 2. capture.sbatch (GPU, EGL)                        -> stage1/captures/<gene_id>/
# 3. emit.sbatch, --dependency=afterok on the capture -> stage1/libraries/
#                                                        library_*.json, report.{md,json}
#    (--kill-on-invalid-dep=yes: a failed capture cancels the emit job instead
#    of leaving it pending forever)
# Refuses to start while an ma-capture or ma-emit job is queued or running, and
# when the emit job could not load MODEL_ID offline (no snapshot config.json
# under $MULTIAUX_HF_HOME/hub; checked here on the login node, again in the job).
# Environment: RUNS_ROOT (/storage/ice1/5/8/nsani3/xqc-baseline/runs/llmge),
#   FLOOR (300), N_TOP (2), N_BOTTOM (2), plus everything emit.sbatch reads
#   (SAMPLES, MODEL_ID, MULTIAUX_HF_HOME, HF_HUB_OFFLINE, MULTIAUX_UV_CACHE_DIR, ...)
#   and MULTIAUX_ROOT / MULTIAUX_REPO (common.sh).
# Job ids are printed and appended to $MULTIAUX_ROOT/stage1/jobs.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

DRY_RUN=0
[ "${1:-}" = --dry-run ] && DRY_RUN=1
RUNS_ROOT="${RUNS_ROOT:-/storage/ice1/5/8/nsani3/xqc-baseline/runs/llmge}"
FLOOR="${FLOOR:-300}"
N_TOP="${N_TOP:-2}"
N_BOTTOM="${N_BOTTOM:-2}"
STAGE1="$MULTIAUX_ROOT/stage1"
mkdir -p "$STAGE1" "$MULTIAUX_LOGS"

if compgen -G "$STAGE1/libraries/library_*.json" >/dev/null && [ "${EMIT_EXISTING:-refuse}" != keep ]; then
    ma_die "$STAGE1/libraries already has libraries; move it aside (or EMIT_EXISTING=keep) before emitting again"
fi
# A second capture/emit pair would write the same captures and libraries.
for job in ma-capture ma-emit; do
    active=$(ma_active_jobs "$job")
    [ -z "$active" ] || ma_die "$job job(s) $active still queued or running; wait for them or scancel them before relaunching Stage 1"
done
# Same cache and model as the emit job will use (emit.sbatch), checked before
# anything queues.
ma_check_hf_model "${MULTIAUX_HF_HOME:-/storage/ice1/5/8/nsani3/hf_cache}" \
    "${MODEL_ID:-google/gemma-3-27b-it}" "${HF_HUB_OFFLINE:-1}"

if [ -f "$STAGE1/parents.txt" ] && [ "${RESELECT:-0}" != 1 ]; then
    echo "[stage1] keeping existing $STAGE1/parents.txt (RESELECT=1 to pick again):"
    cat "$STAGE1/parents.txt"
else
    ma_in_xqc python "$MULTIAUX_REPO/scripts/multiaux/select_parents.py" --runs-root "$RUNS_ROOT" --env Walker2d-v5 \
        --n-top "$N_TOP" --n-bottom "$N_BOTTOM" --floor "$FLOOR" --out-dir "$STAGE1"
fi

SUBMIT=(sbatch --parsable --export=ALL)
if [ "$DRY_RUN" = 1 ]; then
    echo "[stage1] DRY RUN: ${SUBMIT[*]} --job-name=ma-capture $MULTIAUX_REPO/scripts/multiaux/capture.sbatch"
    echo "[stage1] DRY RUN: ${SUBMIT[*]} --dependency=afterok:<capture> --kill-on-invalid-dep=yes --job-name=ma-emit $MULTIAUX_REPO/scripts/multiaux/emit.sbatch"
    exit 0
fi
CAP=$("${SUBMIT[@]}" --job-name=ma-capture --output="$MULTIAUX_LOGS/%x-%j.out" "$MULTIAUX_REPO/scripts/multiaux/capture.sbatch")
CAP="${CAP%%;*}"
EMIT=$("${SUBMIT[@]}" --dependency="afterok:$CAP" --kill-on-invalid-dep=yes --job-name=ma-emit \
       --output="$MULTIAUX_LOGS/%x-%j.out" "$MULTIAUX_REPO/scripts/multiaux/emit.sbatch")
EMIT="${EMIT%%;*}"
ma_record_job "$STAGE1" "$CAP" "capture parents=$STAGE1/parents.txt commit=$(git -C "$MULTIAUX_REPO" rev-parse --short HEAD)"
ma_record_job "$STAGE1" "$EMIT" "emit (afterok:$CAP) model=${MODEL_ID:-google/gemma-3-27b-it} samples=${SAMPLES:-8}"
echo "[stage1] capture job $CAP, emit job $EMIT (starts after the capture succeeds; cancelled if it fails)"
echo "[stage1] logs: $MULTIAUX_LOGS/ma-capture-$CAP.out, $MULTIAUX_LOGS/ma-emit-$EMIT.out"
echo "[stage1] result: $STAGE1/libraries/report.md (picks for Stage 2 in report.json)"
