#!/bin/bash
# Mechanism probe for a finished Stage 2 screen: sota/XQC/probe_components.py on
# every run dir of STAGE_ROOT that has its final actor.pkl, with every library
# the stage trained with (each arm's frozen library.json, named after the arm;
# arms sharing one library file are probed once, under the first arm's name).
# Writes probe.json into each run dir; analyze_screen.py picks them up.
#
#   STAGE_ROOT=$MULTIAUX_ROOT/stage2b sbatch scripts/multiaux/probe.sbatch
#
#SBATCH --job-name=ma-probe
#SBATCH -p ice-cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=multiaux-%x-%j.out
#
# Environment in: STAGE_ROOT (required), EPISODES (3), FORCE (1 = recompute
#   existing probe.json), EXTRA_LIBRARIES ("name=path,..." probed as well, e.g. a
#   library no arm trained with), MULTIAUX_ROOT / MULTIAUX_REPO (common.sh).
set -uo pipefail

MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
# shellcheck disable=SC1091
source "$MULTIAUX_REPO/scripts/multiaux/common.sh" || { echo "cannot source common.sh" >&2; exit 1; }
ma_check_repo
: "${STAGE_ROOT:?STAGE_ROOT must be set, e.g. \$MULTIAUX_ROOT/stage2b}"
[ -d "$STAGE_ROOT" ] || ma_die "STAGE_ROOT=$STAGE_ROOT does not exist"
EPISODES="${EPISODES:-3}"

LIBS=()
declare -A SEEN_SHA=()
for arm_dir in "$STAGE_ROOT"/*/; do
    arm=$(basename "$arm_dir")
    lib=$(ls "$arm_dir"seed*/library.json 2>/dev/null | head -1)
    [ -n "$lib" ] || continue
    sha=$(sha256sum "$lib" | cut -d' ' -f1)
    if [ -n "${SEEN_SHA[$sha]:-}" ]; then
        echo "[probe] $arm trained with the same library as ${SEEN_SHA[$sha]}; probed once"
        continue
    fi
    SEEN_SHA[$sha]="$arm"
    LIBS+=("$arm=$lib")
done
[ -n "${EXTRA_LIBRARIES:-}" ] && LIBS+=("$EXTRA_LIBRARIES")
[ "${#LIBS[@]}" -gt 0 ] || ma_die "no library.json under $STAGE_ROOT/*/seed*/ and no EXTRA_LIBRARIES"
LIB_SPEC=$(IFS=,; echo "${LIBS[*]}")

RUNS=()
for run in "$STAGE_ROOT"/*/seed*/; do
    if [ -f "$run/actor.pkl" ]; then RUNS+=("${run%/}")
    else echo "[probe] $run has no actor.pkl yet (not finished), skipped"; fi
done
[ "${#RUNS[@]}" -gt 0 ] || ma_die "no finished run under $STAGE_ROOT"

# CPU job: no GPU, no rendering.
export JAX_PLATFORMS=cpu MUJOCO_GL=disable PYTHONUNBUFFERED=1
echo "[probe] $(hostname) job ${SLURM_JOB_ID:-local}: ${#RUNS[@]} runs, libraries $LIB_SPEC"
FORCE_ARG=()
[ "${FORCE:-0}" = 1 ] && FORCE_ARG=(--force)
ma_in_xqc python "$MULTIAUX_REPO/sota/XQC/probe_components.py" "${RUNS[@]}" \
    --libraries "$LIB_SPEC" --episodes "$EPISODES" "${FORCE_ARG[@]}"
