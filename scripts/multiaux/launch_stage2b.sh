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
#   dummy      dummy_walker2d.json (task-irrelevant, same range, scale-matched)
# plus library replicates (H2-library, exploratory): EXTRA_DRAWS (2) more Stage 1
# libraries of each of visual and text, the next usable samples by index after
# the pick (report.json "replicates"), as arms <mode>_s<k> (k = the library's
# sample index, so visual_s1 trains library_visual_s1.json), WEIGHTS=equal:TOTAL,
# on the FIRST outer seed only. One library draw per mode cannot say whether a
# difference between modes is the modality or that draw; the replicates give
# the between-draw spread. EXTRA_DRAWS=0 turns them off.
# Libraries split TOTAL equally over their components (equal:TOTAL), so every
# library arm carries the same total shaping weight. The single-component
# controls would then put all of TOTAL on one component, K_hand times the
# per-component weight of the hand library; by default
# (SINGLE_COMPONENT_WEIGHT=per_component) each of their components instead gets
# TOTAL / K_hand, the hand library's per-component weight, so "velocity" is the
# hand library's own forward_speed term at the same scale and "dummy" is
# scale-matched noise. SINGLE_COMPONENT_WEIGHT=total gives them equal:TOTAL.
#
# Environment: OUTER_SEEDS ("10 20"; disjoint from Stage 2a's seed 0, which chose TOTAL), ARMS (all of the above),
#   EXTRA_DRAWS (2; replicates for visual / text when that arm is in ARMS), PICKS_REPORT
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
EXTRA_DRAWS="${EXTRA_DRAWS:-2}"
export DRY_RUN NUM_SEEDS MAX_STEPS EVAL_INTERVAL MODE RESUBMITS_LEFT
ma_is_uint "$NUM_SEEDS" || ma_die "NUM_SEEDS must be an integer"
ma_is_uint "$EXTRA_DRAWS" || ma_die "EXTRA_DRAWS must be a non-negative integer"
read -r FIRST_OUTER _ <<< "$OUTER_SEEDS"
[ -n "${FIRST_OUTER:-}" ] || ma_die "OUTER_SEEDS is empty"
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

replicates() {  # mode n -> "<sample> <path>" lines: the first n replicate libraries
    python3 - "$PICKS_REPORT" "$1" "$2" <<'PY'
import json, sys
rep = json.load(open(sys.argv[1]))
mode, n = sys.argv[2], int(sys.argv[3])
reps = (rep.get("replicates") or {}).get(mode)
if reps is None:  # a report from before analyze_libraries.py listed replicates
    pick = (rep.get("picks") or {}).get(mode) or {}
    reps = sorted((s for s in rep.get("samples") or []
                   if s.get("mode") == mode and s.get("usable") and s.get("sample") != pick.get("sample")),
                  key=lambda s: s["sample"])
for r in reps[:n]:
    print(r["sample"], r["path"])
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

# Library replicates of visual and text (first outer seed only).
REP_ARMS=()
if [ "$EXTRA_DRAWS" -gt 0 ]; then
    for mode in visual text; do
        [[ " $ARMS " == *" $mode "* ]] && [ -n "${LIB[$mode]+set}" ] || continue
        n=0
        while read -r sample path; do
            [ -n "${sample:-}" ] || continue
            arm="${mode}_s${sample}"
            ma_is_name "$arm" || ma_die "bad replicate arm name $arm"
            LIB[$arm]="$path"; WEIGHT[$arm]="equal:$TOTAL"; REP_ARMS+=("$arm"); n=$(( n + 1 ))
        done < <(replicates "$mode" "$EXTRA_DRAWS")
        [ "$n" -ge "$EXTRA_DRAWS" ] \
            || echo "WARNING: Stage 1 has only $n usable $mode libraries besides the pick (EXTRA_DRAWS=$EXTRA_DRAWS)" >&2
    done
fi

mkdir -p "$MULTIAUX_ROOT/$STAGE"
[ "$DRY_RUN" = 1 ] || echo "# $(date '+%F %T') launch_stage2b commit $(git -C "$MULTIAUX_REPO" rev-parse --short HEAD) TOTAL=$TOTAL outer=[$OUTER_SEEDS] single_component_weight=$SINGLE_COMPONENT_WEIGHT K_hand=$K_HAND steps=$MAX_STEPS extra_draws=$EXTRA_DRAWS replicates=[${REP_ARMS[*]:-}] on outer $FIRST_OUTER" >> "$MULTIAUX_ROOT/$STAGE/jobs.txt"
echo "[stage2b] TOTAL=$TOTAL (hand per-component weight $PER_COMPONENT), outer seeds $OUTER_SEEDS"
for outer in $OUTER_SEEDS; do
    for arm in $ARMS; do
        [ -n "${LIB[$arm]+set}" ] || continue   # skipped above
        ma_submit_arm "$STAGE" "$arm" "$outer" "${LIB[$arm]}" "${WEIGHT[$arm]}"
    done
done
if [ "${#REP_ARMS[@]}" -gt 0 ]; then
    echo "[stage2b] library replicates (H2-library, exploratory) on outer seed $FIRST_OUTER: ${REP_ARMS[*]}"
    for arm in "${REP_ARMS[@]}"; do
        ma_submit_arm "$STAGE" "$arm" "$FIRST_OUTER" "${LIB[$arm]}" "${WEIGHT[$arm]}"
    done
fi
echo "[stage2b] runs under $MULTIAUX_ROOT/$STAGE; when DONE:"
echo "  STAGE_ROOT=$MULTIAUX_ROOT/$STAGE sbatch scripts/multiaux/probe.sbatch"
echo "  python scripts/multiaux/analyze_screen.py --stage-root $MULTIAUX_ROOT/$STAGE --control control"
