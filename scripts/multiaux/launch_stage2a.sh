#!/bin/bash
# Stage 2a: shaping-scale sweep with the hand-written library, one outer seed.
#
#   scripts/multiaux/launch_stage2a.sh [--dry-run]
#
# Arms (each NUM_SEEDS vmapped seeds, XQC paper defaults, Walker2d-v5):
#   control          no library
#   hand_t<T>        sota/XQC/aux_libraries/hand_walker2d.json, WEIGHTS=equal:<T>
#                    (total weight T split equally over its components), T in SWEEP_TOTALS
# The pre-registered choice of TOTAL for Stage 2b is made by analyze_screen.py
# (README.md): the T with the highest mean paired AUC difference vs control.
#
# Environment: OUTER_SEED (0), SWEEP_TOTALS ("1 3 10 30"), NUM_SEEDS (10),
#   MAX_STEPS (300000), EVAL_INTERVAL (25000), MODE (pbrs), RESUBMITS_LEFT (3),
#   MULTIAUX_SBATCH_EXTRA, MULTIAUX_ROOT / MULTIAUX_REPO (common.sh).
# Runs already DONE are reused, runs queued or running are left alone. Job ids are
# printed and appended to $MULTIAUX_ROOT/stage2a/jobs.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

DRY_RUN=0
[ "${1:-}" = --dry-run ] && DRY_RUN=1
STAGE=stage2a
OUTER_SEED="${OUTER_SEED:-0}"
SWEEP_TOTALS="${SWEEP_TOTALS:-1 3 10 30}"
NUM_SEEDS="${NUM_SEEDS:-10}"
MAX_STEPS="${MAX_STEPS:-300000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-25000}"
MODE="${MODE:-pbrs}"
RESUBMITS_LEFT="${RESUBMITS_LEFT:-3}"
export DRY_RUN NUM_SEEDS MAX_STEPS EVAL_INTERVAL MODE RESUBMITS_LEFT
ma_is_uint "$OUTER_SEED" && ma_is_uint "$NUM_SEEDS" || ma_die "OUTER_SEED and NUM_SEEDS must be integers"
[ $(( OUTER_SEED % NUM_SEEDS )) -eq 0 ] || ma_die "OUTER_SEED=$OUTER_SEED must be a multiple of NUM_SEEDS=$NUM_SEEDS"
HAND="$MULTIAUX_REPO/sota/XQC/aux_libraries/hand_walker2d.json"
[ -f "$HAND" ] || ma_die "$HAND missing"

mkdir -p "$MULTIAUX_ROOT/$STAGE"
[ "$DRY_RUN" = 1 ] || echo "# $(date '+%F %T') launch_stage2a commit $(git -C "$MULTIAUX_REPO" rev-parse --short HEAD) outer=$OUTER_SEED totals=$SWEEP_TOTALS steps=$MAX_STEPS" >> "$MULTIAUX_ROOT/$STAGE/jobs.txt"
ma_submit_arm "$STAGE" control "$OUTER_SEED" "" ""
for T in $SWEEP_TOTALS; do
    [[ "$T" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ma_die "bad sweep total $T"
    ma_submit_arm "$STAGE" "hand_t$T" "$OUTER_SEED" "$HAND" "equal:$T"
done
echo "[stage2a] runs under $MULTIAUX_ROOT/$STAGE; when DONE:"
echo "  python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/$STAGE --control control"
