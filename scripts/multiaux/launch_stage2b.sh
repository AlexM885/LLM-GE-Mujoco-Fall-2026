#!/bin/bash
# Stage 2b: the main training screen.
#
#   scripts/multiaux/launch_stage2b.sh TOTAL [--dry-run]
#
# TOTAL is the shaping scale chosen in Stage 2a (analyze_screen.py prints it).
# Arms, each at outer seeds OUTER_SEEDS ("10 20") x NUM_SEEDS vmapped seeds:
#   control    no library
#   hand       hand_walker2d.json                       WEIGHTS=equal:TOTAL
#   visual     Stage 1 pick of the visual mode           WEIGHTS=equal:TOTAL
#   blank, shuffled, text   Stage 1 picks of those modes WEIGHTS=equal:TOTAL
#   velocity   velocity_walker2d.json (forward speed only)
#   dummy      dummy_walker2d.json (task-irrelevant, same range)
# Libraries split TOTAL equally over their components (equal:TOTAL), so every
# library arm carries the same total shaping weight. The single-component
# controls would then put all of TOTAL on one component, K_hand times the
# per-component weight of the hand library; by default
# (SINGLE_COMPONENT_WEIGHT=per_component) each of their components instead gets
# TOTAL / K_hand, the hand library's per-component weight, so "velocity" is the
# hand library's own forward_speed term at the same scale and "dummy" is
# scale-matched noise. SINGLE_COMPONENT_WEIGHT=total gives them equal:TOTAL.
#
# Environment: OUTER_SEEDS ("10 20"; disjoint from Stage 2a's seed 0, which chose TOTAL), ARMS (all of the above), PICKS_REPORT
#   ($MULTIAUX_ROOT/stage1/libraries/report.json), SKIP_MISSING_PICKS=1 (skip a
#   mode without a usable library instead of failing), NUM_SEEDS (10), MAX_STEPS
#   (300000), EVAL_INTERVAL (25000), MODE (pbrs), RESUBMITS_LEFT (3),
#   MULTIAUX_SBATCH_EXTRA, MULTIAUX_ROOT / MULTIAUX_REPO (common.sh).
# Runs already DONE are reused, runs queued or running are left alone. Job ids are
# printed and appended to $MULTIAUX_ROOT/stage2b/jobs.txt.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "$HERE/common.sh"
ma_check_repo
ma_warn_other_checkout "$HERE"

TOTAL="${TOTAL:-}"
DRY_RUN=0
for a in "$@"; do
    if [ "$a" = --dry-run ]; then DRY_RUN=1; else TOTAL="$a"; fi
done
[[ "$TOTAL" =~ ^[0-9]+(\.[0-9]+)?$ ]] || ma_die "usage: launch_stage2b.sh TOTAL [--dry-run]  (TOTAL from the Stage 2a report)"
STAGE=stage2b
OUTER_SEEDS="${OUTER_SEEDS:-10 20}"
ARMS="${ARMS:-control hand velocity dummy visual blank shuffled text}"
PICKS_REPORT="${PICKS_REPORT:-$MULTIAUX_ROOT/stage1/libraries/report.json}"
SINGLE_COMPONENT_WEIGHT="${SINGLE_COMPONENT_WEIGHT:-per_component}"
NUM_SEEDS="${NUM_SEEDS:-10}"
MAX_STEPS="${MAX_STEPS:-300000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-25000}"
MODE="${MODE:-pbrs}"
RESUBMITS_LEFT="${RESUBMITS_LEFT:-3}"
export DRY_RUN NUM_SEEDS MAX_STEPS EVAL_INTERVAL MODE RESUBMITS_LEFT
ma_is_uint "$NUM_SEEDS" || ma_die "NUM_SEEDS must be an integer"
for o in $OUTER_SEEDS; do
    ma_is_uint "$o" && [ $(( o % NUM_SEEDS )) -eq 0 ] \
        || ma_die "outer seed $o must be a multiple of NUM_SEEDS=$NUM_SEEDS (inner seeds are outer + i)"
done
case "$SINGLE_COMPONENT_WEIGHT" in per_component|total) ;; *) ma_die "SINGLE_COMPONENT_WEIGHT=$SINGLE_COMPONENT_WEIGHT (per_component or total)" ;; esac

LIBDIR="$MULTIAUX_REPO/sota/XQC/aux_libraries"
n_components() { python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["components"]))' "$1"; }
K_HAND=$(n_components "$LIBDIR/hand_walker2d.json")
PER_COMPONENT=$(ma_calc "$TOTAL / $K_HAND")

pick_path() {  # mode -> library path from the Stage 1 report, or empty
    python3 - "$PICKS_REPORT" "$1" <<'PY'
import json, sys
pick = (json.load(open(sys.argv[1])).get("picks") or {}).get(sys.argv[2])
print(pick["path"] if pick else "")
PY
}

declare -A LIB WEIGHT
for arm in $ARMS; do
    case "$arm" in
        control) LIB[$arm]=""; WEIGHT[$arm]="" ;;
        hand) LIB[$arm]="$LIBDIR/hand_walker2d.json"; WEIGHT[$arm]="equal:$TOTAL" ;;
        velocity|dummy)
            LIB[$arm]="$LIBDIR/${arm}_walker2d.json"
            if [ "$SINGLE_COMPONENT_WEIGHT" = per_component ]; then
                # equal:X gives X/K to each of K components: X = K * per-component weight.
                WEIGHT[$arm]="equal:$(ma_calc "$PER_COMPONENT * $(n_components "${LIB[$arm]}")")"
            else
                WEIGHT[$arm]="equal:$TOTAL"
            fi ;;
        visual|blank|shuffled|text)
            [ -f "$PICKS_REPORT" ] || ma_die "$PICKS_REPORT missing: Stage 1 has not been analyzed"
            path=$(pick_path "$arm")
            if [ -z "$path" ]; then
                [ "${SKIP_MISSING_PICKS:-0}" = 1 ] || ma_die "Stage 1 has no usable $arm library (report: $PICKS_REPORT); SKIP_MISSING_PICKS=1 to run without that arm"
                echo "WARNING: no usable $arm library; arm $arm SKIPPED" >&2
                continue
            fi
            LIB[$arm]="$path"; WEIGHT[$arm]="equal:$TOTAL" ;;
        *) ma_die "unknown arm $arm" ;;
    esac
done

mkdir -p "$MULTIAUX_ROOT/$STAGE"
[ "$DRY_RUN" = 1 ] || echo "# $(date '+%F %T') launch_stage2b commit $(git -C "$MULTIAUX_REPO" rev-parse --short HEAD) TOTAL=$TOTAL outer=[$OUTER_SEEDS] single_component_weight=$SINGLE_COMPONENT_WEIGHT K_hand=$K_HAND steps=$MAX_STEPS" >> "$MULTIAUX_ROOT/$STAGE/jobs.txt"
echo "[stage2b] TOTAL=$TOTAL (hand per-component weight $PER_COMPONENT), outer seeds $OUTER_SEEDS"
for outer in $OUTER_SEEDS; do
    for arm in $ARMS; do
        [ -n "${LIB[$arm]+set}" ] || continue   # skipped above
        ma_submit_arm "$STAGE" "$arm" "$outer" "${LIB[$arm]}" "${WEIGHT[$arm]}"
    done
done
echo "[stage2b] runs under $MULTIAUX_ROOT/$STAGE; when DONE:"
echo "  STAGE_ROOT=$MULTIAUX_ROOT/$STAGE sbatch scripts/multiaux/probe.sbatch"
echo "  python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/$STAGE --control control"
